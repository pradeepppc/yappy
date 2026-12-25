use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use yappy_core::audio::{load_audio_16k_bounded, CaptureEvent, MicCapture};
use yappy_core::models::{ensure_moonshine_model, ensure_silero_vad};
use yappy_core::moonshine::MoonshineTranscriber;
use yappy_core::text::{post_process, Vocab};
use yappy_core::vad::{segment_audio, EndpointConfig, EndpointDetector, SileroVad, Vad};
use yappy_core::{format_srt, ModelKind, Result, TranscriptSegment, Transcriber, TARGET_SAMPLE_RATE};

const PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_MCP_LINE_BYTES: usize = 1024 * 1024; // 1 MiB cap per JSON-RPC frame
const MAX_AUDIO_FILE_BYTES: u64 = 500 * 1024 * 1024; // 500 MiB safety cap
const DEFAULT_LISTEN_TIMEOUT_MS: u64 = 30_000;
const MAX_LISTEN_TIMEOUT_MS: u64 = 600_000; // 10 minutes max

pub struct McpConfig {
    pub model: ModelKind,
    pub offline: bool,
    pub threads: usize,
    pub silence_ms: u64,
    pub vad_threshold: f32,
    pub clean: bool,
    pub vocab: Vocab,
}

struct McpState {
    cfg: McpConfig,
    transcriber: Option<MoonshineTranscriber>,
    vad: Option<SileroVad>,
}

impl McpState {
    fn new(cfg: McpConfig) -> Self {
        Self {
            cfg,
            transcriber: None,
            vad: None,
        }
    }

    fn ensure_transcriber(&mut self) -> Result<()> {
        if self.transcriber.is_none() {
            let paths = ensure_moonshine_model(self.cfg.model, self.cfg.offline)?;
            let loaded = MoonshineTranscriber::load(self.cfg.model, &paths, self.cfg.threads)?;
            self.transcriber = Some(loaded);
        }
        Ok(())
    }

    fn ensure_vad(&mut self) -> Result<()> {
        if self.vad.is_none() {
            let vad_path = ensure_silero_vad(self.cfg.offline)?;
            self.vad = Some(SileroVad::from_file(&vad_path)?);
        }
        Ok(())
    }
}

enum StdinMsg {
    Line(String),
    InvalidUtf8(String),
    LineTooLong,
    IoError(String),
    Eof,
}

/// Run a stdio JSON-RPC 2.0 MCP server exposing `listen` and `transcribe_file`.
pub fn run_stdio(cfg: McpConfig, interrupted: Arc<AtomicBool>) -> Result<()> {
    let mut state = McpState::new(cfg);
    let (tx, rx) = mpsc::sync_channel::<StdinMsg>(16);

    // Read stdin on a dedicated thread with bounded line length so Ctrl+C wakes the main loop cleanly.
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = io::BufReader::new(stdin.lock());
        let mut buf = Vec::with_capacity(4096);

        loop {
            buf.clear();
            let mut limited = (&mut reader).take((MAX_MCP_LINE_BYTES + 1) as u64);
            match limited.read_until(b'\n', &mut buf) {
                Ok(0) => {
                    let _ = tx.send(StdinMsg::Eof);
                    break;
                }
                Ok(_) => {
                    if buf.len() > MAX_MCP_LINE_BYTES {
                        // Drain remainder of oversized line with zero heap allocation,
                        // only if we haven't already reached '\n'.
                        if buf.last() != Some(&b'\n') {
                            loop {
                                let avail = match reader.fill_buf() {
                                    Ok([]) | Err(_) => break,
                                    Ok(b) => b,
                                };
                                if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                                    reader.consume(pos + 1);
                                    break;
                                }
                                let n = avail.len();
                                reader.consume(n);
                            }
                        }
                        if tx.send(StdinMsg::LineTooLong).is_err() {
                            break;
                        }
                        continue;
                    }
                    let owned = std::mem::take(&mut buf);
                    match String::from_utf8(owned) {
                        Ok(s) => {
                            if tx.send(StdinMsg::Line(s)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            if tx.send(StdinMsg::InvalidUtf8(e.to_string())).is_err() {
                                break;
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = tx.send(StdinMsg::IoError(e.to_string()));
                    break;
                }
            }
        }
    });

    let mut stdout = io::stdout().lock();
    while !interrupted.load(Ordering::SeqCst) {
        let msg = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        let resp = match msg {
            StdinMsg::Eof => break,
            StdinMsg::IoError(e) => {
                return Err(yappy_core::Error::Io(io::Error::other(format!(
                    "stdin read failed: {e}"
                ))));
            }
            StdinMsg::LineTooLong => Some(jsonrpc_error(
                Value::Null,
                -32700,
                "JSON-RPC frame exceeds 1 MiB limit",
            )),
            StdinMsg::InvalidUtf8(e) => Some(jsonrpc_error(
                Value::Null,
                -32700,
                &format!("invalid UTF-8 in request: {e}"),
            )),
            StdinMsg::Line(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    handle_line(&mut state, trimmed, &interrupted)
                }
            }
        };

        if let Some(resp) = resp {
            let encoded = serde_json::to_string(&resp)
                .map_err(|e| yappy_core::Error::Inference(format!("JSON encode failed: {e}")))?;
            writeln!(stdout, "{encoded}")?;
            stdout.flush()?;
        }
    }

    Ok(())
}

fn is_valid_mcp_id(v: &Value) -> bool {
    v.is_string() || v.is_i64() || v.is_u64()
}

fn handle_line(state: &mut McpState, line: &str, interrupted: &Arc<AtomicBool>) -> Option<Value> {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(err) => {
            return Some(jsonrpc_error(Value::Null, -32700, &format!("parse error: {err}")));
        }
    };

    let Some(obj) = req.as_object() else {
        return Some(jsonrpc_error(
            Value::Null,
            -32600,
            "invalid request: expected JSON object",
        ));
    };

    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        let id = obj
            .get("id")
            .filter(|v| is_valid_mcp_id(v))
            .cloned()
            .unwrap_or(Value::Null);
        return Some(jsonrpc_error(id, -32600, "invalid request: jsonrpc must be '2.0'"));
    }

    // Validate `id`: absent means notification; present must be string or integer (not null/float/bool).
    let id = match obj.get("id") {
        None => None,
        Some(v) if is_valid_mcp_id(v) => Some(v.clone()),
        Some(_) => {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "invalid request: 'id' must be a string or integer",
            ));
        }
    };

    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return Some(jsonrpc_error(
            id.unwrap_or(Value::Null),
            -32600,
            "invalid request: missing string 'method'",
        ));
    };

    // Notifications (no `id`) receive no response.
    let id = id?;

    let params = match obj.get("params") {
        None | Some(Value::Null) => json!({}),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => {
            return Some(jsonrpc_error(id, -32602, "invalid params: expected JSON object"));
        }
    };

    match method {
        "initialize" => Some(jsonrpc_ok(
            id,
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "yappy",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
        )),
        "ping" => Some(jsonrpc_ok(id, json!({}))),
        "tools/list" => Some(jsonrpc_ok(
            id,
            json!({
                "tools": [
                    {
                        "name": "transcribe_file",
                        "description": "Transcribe a local audio or video file (WAV, MP3, OGG, FLAC, M4A, MP4) offline on CPU. Configured custom vocabulary always applies.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string", "description": "Path to a local audio or video file." },
                                "segments": { "type": "boolean", "description": "Split into VAD-segmented timestamped utterances." },
                                "srt": { "type": "boolean", "description": "Return SubRip (.srt) subtitles." },
                                "clean": { "type": "boolean", "description": format!("Strip spoken fillers (default: {}).", state.cfg.clean) }
                            },
                            "required": ["path"]
                        }
                    },
                    {
                        "name": "listen",
                        "description": "Capture a single spoken utterance from the local microphone and transcribe it offline on CPU. Configured custom vocabulary always applies.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "silence_ms": { "type": "integer", "description": format!("Trailing silence in ms before stopping (default: {}).", state.cfg.silence_ms) },
                                "vad_threshold": { "type": "number", "description": format!("Silero VAD probability threshold 0.0-1.0 (default: {}).", state.cfg.vad_threshold) },
                                "timeout_ms": { "type": "integer", "description": format!("Maximum wait time in ms before stopping (default: {DEFAULT_LISTEN_TIMEOUT_MS}).") },
                                "clean": { "type": "boolean", "description": format!("Strip spoken fillers (default: {}).", state.cfg.clean) }
                            }
                        }
                    }
                ]
            }),
        )),
        "tools/call" => {
            let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(id, -32602, "missing required string param 'name'"));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) if v.is_object() => v.clone(),
                Some(_) => {
                    return Some(jsonrpc_error(
                        id,
                        -32602,
                        "invalid params: 'arguments' must be a JSON object",
                    ));
                }
            };
            match tool_name {
                "transcribe_file" => Some(call_transcribe_file(state, id, &args)),
                "listen" => Some(call_listen(state, id, &args, interrupted)),
                other => Some(jsonrpc_error(
                    id,
                    -32602,
                    &format!("unknown tool '{other}'"),
                )),
            }
        }
        other => Some(jsonrpc_error(
            id,
            -32601,
            &format!("method not found: '{other}'"),
        )),
    }
}

fn opt_bool(args: &Value, key: &str, default: bool) -> std::result::Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("argument '{key}' must be a boolean")),
    }
}

fn opt_u64(args: &Value, key: &str, default: u64) -> std::result::Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
    }
}

fn opt_f32(args: &Value, key: &str, default: f32) -> std::result::Result<f32, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .map(|n| n as f32)
            .ok_or_else(|| format!("argument '{key}' must be a number")),
    }
}

fn call_transcribe_file(state: &mut McpState, id: Value, args: &Value) -> Value {
    let Some(path_str) = args.get("path").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "missing required string argument 'path'");
    };
    let segments = match opt_bool(args, "segments", false) {
        Ok(v) => v,
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };
    let as_srt = match opt_bool(args, "srt", false) {
        Ok(v) => v,
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };
    let clean = match opt_bool(args, "clean", state.cfg.clean) {
        Ok(v) => v,
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };

    let res: Result<String> = (|| {
        let path = PathBuf::from(path_str);
        let meta = fs::metadata(&path)?;
        if !meta.is_file() {
            return Err(yappy_core::Error::Audio(format!(
                "'{}' is not a regular file",
                path.display()
            )));
        }
        if meta.len() > MAX_AUDIO_FILE_BYTES {
            return Err(yappy_core::Error::Audio(format!(
                "'{}' exceeds maximum file size ({MAX_AUDIO_FILE_BYTES} bytes)",
                path.display()
            )));
        }

        let max_samples = 3600usize * TARGET_SAMPLE_RATE as usize; // 1 hour max decoded PCM
        let samples = load_audio_16k_bounded(&path, max_samples)?;

        if segments || as_srt {
            state.ensure_vad()?;
            let ep_cfg = EndpointConfig {
                threshold: state.cfg.vad_threshold,
                silence_ms: state.cfg.silence_ms,
                ..EndpointConfig::default()
            };
            let vad = state.vad.as_mut().unwrap();
            vad.reset();
            let speech = segment_audio(&samples, vad, ep_cfg)?;
            if speech.is_empty() {
                return Ok(if as_srt { String::new() } else { "[]".to_string() });
            }

            state.ensure_transcriber()?;
            let t = state.transcriber.as_mut().unwrap();
            let mut out_segs = Vec::new();
            for s in speech {
                let start = Instant::now();
                let raw = t.transcribe(&s.samples)?;
                let text = post_process(&raw, clean, &state.cfg.vocab);
                let inference_ms = start.elapsed().as_millis() as u64;
                if !text.is_empty() {
                    out_segs.push(TranscriptSegment {
                        text,
                        start_ms: s.start_ms,
                        end_ms: s.end_ms,
                        model: t.model_name().to_string(),
                        inference_ms,
                    });
                }
            }
            if as_srt {
                return Ok(format_srt(&out_segs));
            }
            return serde_json::to_string(&out_segs)
                .map_err(|e| yappy_core::Error::Inference(e.to_string()));
        }

        let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
        state.ensure_transcriber()?;
        let t = state.transcriber.as_mut().unwrap();
        let start = Instant::now();
        let raw = t.transcribe(&samples)?;
        let text = post_process(&raw, clean, &state.cfg.vocab);
        let inference_ms = start.elapsed().as_millis() as u64;
        let seg = TranscriptSegment {
            text,
            start_ms: 0,
            end_ms: duration_ms,
            model: t.model_name().to_string(),
            inference_ms,
        };
        serde_json::to_string(&seg).map_err(|e| yappy_core::Error::Inference(e.to_string()))
    })();

    tool_result(id, res)
}

fn call_listen(
    state: &mut McpState,
    id: Value,
    args: &Value,
    interrupted: &Arc<AtomicBool>,
) -> Value {
    let silence_ms = match opt_u64(args, "silence_ms", state.cfg.silence_ms) {
        Ok(v) => v,
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };
    let timeout_ms = match opt_u64(args, "timeout_ms", DEFAULT_LISTEN_TIMEOUT_MS) {
        Ok(v) if (1..=MAX_LISTEN_TIMEOUT_MS).contains(&v) => v,
        Ok(_) => {
            return jsonrpc_error(
                id,
                -32602,
                &format!("argument 'timeout_ms' must be between 1 and {MAX_LISTEN_TIMEOUT_MS}"),
            );
        }
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };
    let vad_threshold = match opt_f32(args, "vad_threshold", state.cfg.vad_threshold) {
        Ok(v) if v.is_finite() && (0.0..=1.0).contains(&v) => v,
        Ok(_) => return jsonrpc_error(id, -32602, "vad_threshold must be between 0.0 and 1.0"),
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };
    let clean = match opt_bool(args, "clean", state.cfg.clean) {
        Ok(v) => v,
        Err(msg) => return jsonrpc_error(id, -32602, &msg),
    };

    let res: Result<String> = (|| {
        state.ensure_vad()?;
        state.ensure_transcriber()?;

        let vad = state.vad.as_mut().unwrap();
        vad.reset();
        let mut detector = EndpointDetector::new(
            vad,
            EndpointConfig {
                threshold: vad_threshold,
                silence_ms,
                ..EndpointConfig::default()
            },
        );
        let mut mic = MicCapture::start()?;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);

        let mut captured = None;
        while !interrupted.load(Ordering::SeqCst) && Instant::now() < deadline {
            match mic.recv_timeout(Duration::from_millis(50)) {
                CaptureEvent::Chunk(chunk) => {
                    let segs = detector.push_samples(&chunk)?;
                    if let Some(first) = segs.into_iter().next() {
                        captured = Some(first);
                        break;
                    }
                }
                CaptureEvent::Timeout => continue,
                CaptureEvent::Closed => break,
            }
        }
        drop(mic);

        if interrupted.load(Ordering::SeqCst) {
            return Err(yappy_core::Error::Audio("listen interrupted".into()));
        }

        if captured.is_none() {
            captured = detector.flush();
        }

        let t = state.transcriber.as_mut().unwrap();
        let out = match captured {
            Some(seg) => {
                let start = Instant::now();
                let raw = t.transcribe(&seg.samples)?;
                let text = post_process(&raw, clean, &state.cfg.vocab);
                let inference_ms = start.elapsed().as_millis() as u64;
                TranscriptSegment {
                    text,
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    model: t.model_name().to_string(),
                    inference_ms,
                }
            }
            None => TranscriptSegment {
                text: String::new(),
                start_ms: 0,
                end_ms: 0,
                model: t.model_name().to_string(),
                inference_ms: 0,
            },
        };
        serde_json::to_string(&out).map_err(|e| yappy_core::Error::Inference(e.to_string()))
    })();

    tool_result(id, res)
}

fn tool_result(id: Value, res: Result<String>) -> Value {
    match res {
        Ok(text) => jsonrpc_ok(
            id,
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }),
        ),
        Err(err) => jsonrpc_ok(
            id,
            json!({
                "content": [{ "type": "text", "text": err.to_string() }],
                "isError": true
            }),
        ),
    }
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> McpState {
        McpState::new(McpConfig {
            model: ModelKind::Tiny,
            offline: true,
            threads: 1,
            silence_ms: 700,
            vad_threshold: 0.5,
            clean: false,
            vocab: Vocab::default(),
        })
    }

    #[test]
    fn mcp_initialize_ping_tools_list_and_strict_jsonrpc_validation() {
        let mut state = test_state();
        let flag = Arc::new(AtomicBool::new(false));

        let init = handle_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
            &flag,
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "yappy");
        assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSION);

        let ping = handle_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":"p1","method":"ping"}"#,
            &flag,
        )
        .unwrap();
        assert_eq!(ping["id"], "p1");
        assert!(ping["result"].is_object());

        // Notifications must return None.
        assert!(handle_line(
            &mut state,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &flag,
        )
        .is_none());

        let tools = handle_line(
            &mut state,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            &flag,
        )
        .unwrap();
        assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 2);

        // Strict JSON-RPC 2.0 / MCP rejections:
        assert_eq!(
            handle_line(&mut state, "[]", &flag).unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(
            handle_line(&mut state, r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#, &flag)
                .unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(
            handle_line(&mut state, r#"{"jsonrpc":"1.0","id":3,"method":"ping"}"#, &flag)
                .unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(
            handle_line(&mut state, r#"{"jsonrpc":"2.0","id":4}"#, &flag).unwrap()["error"]["code"],
            -32600
        );
        assert_eq!(
            handle_line(&mut state, r#"{"jsonrpc":"2.0","id":5,"method":"nope"}"#, &flag)
                .unwrap()["error"]["code"],
            -32601
        );
        assert_eq!(
            handle_line(
                &mut state,
                r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"transcribe_file","arguments":{"path":"a.wav","segments":"yes"}}}"#,
                &flag
            )
            .unwrap()["error"]["code"],
            -32602
        );
        assert_eq!(
            handle_line(
                &mut state,
                r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"listen","arguments":{"vad_threshold":1.5}}}"#,
                &flag
            )
            .unwrap()["error"]["code"],
            -32602
        );
        assert_eq!(
            handle_line(&mut state, "{not json", &flag).unwrap()["error"]["code"],
            -32700
        );
    }
}
