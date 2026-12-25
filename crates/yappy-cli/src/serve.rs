use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use yappy_core::audio::load_audio_16k_bounded;
use yappy_core::models::{ensure_moonshine_model, ensure_silero_vad};
use yappy_core::moonshine::MoonshineTranscriber;
use yappy_core::text::{post_process, Vocab};
use yappy_core::vad::{segment_audio, EndpointConfig, SileroVad, Vad};
use yappy_core::{
    format_srt, Error, ModelKind, Result, TranscriptSegment, Transcriber, TARGET_SAMPLE_RATE,
};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: u64 = 25 * 1024 * 1024; // 25 MiB per request
const MAX_DECODED_SECONDS: usize = 600; // 10 minutes max decoded PCM per request
const MAX_DECODED_SAMPLES: usize = MAX_DECODED_SECONDS * TARGET_SAMPLE_RATE as usize;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

const HEADER_DEADLINE: Duration = Duration::from_secs(5);
const BODY_DEADLINE: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const IO_SLICE: Duration = Duration::from_millis(200);

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub allow_remote: bool,
    pub model: ModelKind,
    pub offline: bool,
    pub threads: usize,
    pub silence_ms: u64,
    pub vad_threshold: f32,
    pub clean: bool,
    pub vocab: Vocab,
}

#[derive(Clone, Copy)]
struct Deadlines {
    header: Duration,
    body: Duration,
}

impl Default for Deadlines {
    fn default() -> Self {
        Self {
            header: HEADER_DEADLINE,
            body: BODY_DEADLINE,
        }
    }
}

struct ServerState<T: Transcriber> {
    cfg: ServeConfig,
    is_loopback: bool,
    transcriber: T,
    vad: Option<SileroVad>,
}

impl<T: Transcriber> ServerState<T> {
    fn ensure_vad(&mut self) -> Result<&mut SileroVad> {
        if self.vad.is_none() {
            let vad_path = ensure_silero_vad(self.cfg.offline)?;
            self.vad = Some(SileroVad::from_file(&vad_path)?);
        }
        Ok(self.vad.as_mut().unwrap())
    }
}

/// Bind a TCP listener, supporting IPv4, bare or bracketed IPv6, and hostnames,
/// and rejecting non-loopback binds unless `allow_remote` is explicitly enabled.
fn bind_listener(host: &str, port: u16, allow_remote: bool) -> Result<(TcpListener, SocketAddr)> {
    let bare_host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    let listener = TcpListener::bind((bare_host, port)).map_err(|e| {
        Error::Io(io::Error::new(
            e.kind(),
            format!("failed binding {host}:{port}: {e}"),
        ))
    })?;
    let local_addr = listener.local_addr()?;
    if !local_addr.ip().is_loopback() && !allow_remote {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing to bind non-loopback address {local_addr} without --allow-remote"
            ),
        )));
    }
    Ok((listener, local_addr))
}

/// Start a warm local HTTP server keeping Moonshine loaded in RAM for fast repeated transcription.
pub fn run_server(cfg: ServeConfig, interrupted: Arc<AtomicBool>) -> Result<()> {
    let paths = ensure_moonshine_model(cfg.model, cfg.offline)?;
    let transcriber = MoonshineTranscriber::load(cfg.model, &paths, cfg.threads)?;

    // Eagerly warm Silero VAD at startup so the first ?segments=1 / ?srt=1 request
    // never stalls mid-request downloading weights. In --offline mode, tolerate missing
    // VAD so non-segmented POST /transcribe still works.
    let vad = match ensure_silero_vad(cfg.offline) {
        Ok(vad_path) => match SileroVad::from_file(&vad_path) {
            Ok(v) => Some(v),
            Err(err) => {
                eprintln!("yappy: warning: failed loading Silero VAD at startup: {err}");
                None
            }
        },
        Err(err) if cfg.offline => {
            eprintln!(
                "yappy: note: Silero VAD not cached ({err}); ?segments=1 and ?srt=1 will be unavailable"
            );
            None
        }
        Err(err) => return Err(err),
    };

    let (listener, local_addr) = bind_listener(&cfg.host, cfg.port, cfg.allow_remote)?;
    let is_loopback = local_addr.ip().is_loopback();
    if !is_loopback {
        eprintln!(
            "yappy: WARNING: serving unauthenticated plaintext HTTP on non-loopback address {local_addr}"
        );
    }
    listener.set_nonblocking(true)?;

    eprintln!(
        "yappy: serving {} on http://{} (Ctrl+C to stop)",
        transcriber.model_name(),
        local_addr
    );

    let mut state = ServerState {
        cfg,
        is_loopback,
        transcriber,
        vad,
    };

    serve_accept_loop(&listener, &mut state, &interrupted, Deadlines::default())
}

fn serve_accept_loop<T: Transcriber>(
    listener: &TcpListener,
    state: &mut ServerState<T>,
    interrupted: &Arc<AtomicBool>,
    deadlines: Deadlines,
) -> Result<()> {
    while !interrupted.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                if let Err(err) = stream.set_nonblocking(false) {
                    eprintln!("yappy: failed configuring client socket: {err}");
                    continue;
                }
                if let Err(err) = stream.set_write_timeout(Some(WRITE_TIMEOUT)) {
                    eprintln!("yappy: failed setting write timeout: {err}");
                    continue;
                }
                if let Err(err) = handle_connection(stream, state, interrupted, deadlines) {
                    if !is_client_disconnect(&err) {
                        eprintln!("yappy: request error: {err}");
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                eprintln!("yappy: accept error: {err}");
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    Ok(())
}

fn is_client_disconnect(err: &Error) -> bool {
    matches!(
        err,
        Error::Io(io_err)
            if matches!(
                io_err.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
            )
    )
}

struct RequestHead {
    method: String,
    path: String,
    query: HashMap<String, String>,
    content_length: Option<u64>,
    content_type: Option<String>,
    expect: Option<String>,
    host: Option<String>,
    origin: Option<String>,
    sec_fetch_site: Option<String>,
}

enum HeadError {
    EmptyEof,
    Interrupted,
    Http(u16, &'static str),
}

fn handle_connection<T: Transcriber>(
    stream: TcpStream,
    state: &mut ServerState<T>,
    interrupted: &AtomicBool,
    deadlines: Deadlines,
) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let head = match read_request_head(&mut reader, interrupted, deadlines.header) {
        Ok(h) => h,
        Err(HeadError::EmptyEof | HeadError::Interrupted) => return Ok(()),
        Err(HeadError::Http(status, msg)) => {
            return write_json_response(
                reader.get_mut(),
                status,
                &json!({ "error": msg }).to_string(),
            );
        }
    };

    if state.is_loopback {
        if let Some(ref host) = head.host {
            if !is_allowed_loopback_host(host) {
                return write_json_response(
                    reader.get_mut(),
                    403,
                    r#"{"error":"forbidden Host header"}"#,
                );
            }
        }
        if head.origin.is_some() {
            return write_json_response(
                reader.get_mut(),
                403,
                r#"{"error":"cross-origin requests are not allowed"}"#,
            );
        }
        if head
            .sec_fetch_site
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("cross-site"))
        {
            return write_json_response(
                reader.get_mut(),
                403,
                r#"{"error":"cross-site requests are not allowed"}"#,
            );
        }
    }

    match (head.method.as_str(), head.path.as_str()) {
        ("GET" | "HEAD", "/health") => {
            if head.content_length.unwrap_or(0) > 0 {
                return write_json_response(
                    reader.get_mut(),
                    400,
                    r#"{"error":"GET /health must not include a request body"}"#,
                );
            }
            let body = json!({
                "status": "ok",
                "model": state.transcriber.model_name(),
                "version": env!("CARGO_PKG_VERSION"),
            })
            .to_string();
            let send_body = head.method == "GET";
            write_response_inner(
                reader.get_mut(),
                200,
                "application/json",
                &body,
                send_body,
            )
        }
        ("POST", "/transcribe") => {
            handle_transcribe(&mut reader, &head, state, interrupted, deadlines.body)
        }
        (_, "/health") | (_, "/transcribe") => write_json_response(
            reader.get_mut(),
            405,
            r#"{"error":"method not allowed"}"#,
        ),
        _ => write_json_response(reader.get_mut(), 404, r#"{"error":"not found"}"#),
    }
}

fn handle_transcribe<T: Transcriber>(
    reader: &mut BufReader<TcpStream>,
    head: &RequestHead,
    state: &mut ServerState<T>,
    interrupted: &AtomicBool,
    body_deadline: Duration,
) -> Result<()> {
    let segments = match parse_bool_query(head.query.get("segments").map(String::as_str), false) {
        Ok(v) => v,
        Err((status, msg)) => {
            return write_json_response(
                reader.get_mut(),
                status,
                &json!({ "error": msg }).to_string(),
            );
        }
    };
    let as_srt = match parse_bool_query(head.query.get("srt").map(String::as_str), false) {
        Ok(v) => v,
        Err((status, msg)) => {
            return write_json_response(
                reader.get_mut(),
                status,
                &json!({ "error": msg }).to_string(),
            );
        }
    };
    let clean = match parse_bool_query(
        head.query.get("clean").map(String::as_str),
        state.cfg.clean,
    ) {
        Ok(v) => v,
        Err((status, msg)) => {
            return write_json_response(
                reader.get_mut(),
                status,
                &json!({ "error": msg }).to_string(),
            );
        }
    };

    let content_length = head.content_length.unwrap_or(0);
    if content_length == 0 {
        return write_json_response(reader.get_mut(), 400, r#"{"error":"empty request body"}"#);
    }
    if content_length > MAX_BODY_BYTES {
        return write_json_response(
            reader.get_mut(),
            413,
            r#"{"error":"payload too large (max 25 MiB)"}"#,
        );
    }

    if let Some(ref expect) = head.expect {
        if expect.eq_ignore_ascii_case("100-continue") {
            let stream = reader.get_mut();
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            stream.flush()?;
        } else {
            return write_json_response(
                reader.get_mut(),
                417,
                r#"{"error":"unsupported Expect header"}"#,
            );
        }
    }

    let ext = infer_extension(
        head.query.get("ext").map(String::as_str),
        head.content_type.as_deref(),
    );

    let mut tmp = match tempfile::Builder::new()
        .prefix("yappy-req-")
        .suffix(&format!(".{ext}"))
        .tempfile()
    {
        Ok(f) => f,
        Err(err) => {
            eprintln!("yappy: failed creating temp file: {err}");
            return write_json_response(
                reader.get_mut(),
                500,
                r#"{"error":"internal server error"}"#,
            );
        }
    };

    if let Err(err) = stream_body_to_file(
        reader,
        &mut tmp,
        content_length,
        interrupted,
        body_deadline,
    ) {
        drop(tmp);
        return match err {
            BodyError::Interrupted => Ok(()),
            BodyError::Http(status, msg) => write_json_response(
                reader.get_mut(),
                status,
                &json!({ "error": msg }).to_string(),
            ),
            BodyError::DiskIo(io_err) => {
                eprintln!("yappy: failed writing request temp file: {io_err}");
                write_json_response(
                    reader.get_mut(),
                    500,
                    r#"{"error":"internal server error"}"#,
                )
            }
        };
    }

    let decode_result = load_audio_16k_bounded(tmp.path(), MAX_DECODED_SAMPLES);
    // Immediately unlink the temporary audio file before running VAD/inference.
    drop(tmp);

    let samples = match decode_result {
        Ok(s) => s,
        Err(Error::AudioTooLong { max_seconds }) => {
            return write_json_response(
                reader.get_mut(),
                413,
                &json!({
                    "error": format!("audio exceeds maximum allowed duration ({max_seconds}s)")
                })
                .to_string(),
            );
        }
        Err(err) => {
            eprintln!("yappy: audio decode error: {err}");
            return write_json_response(
                reader.get_mut(),
                400,
                r#"{"error":"failed to decode audio payload"}"#,
            );
        }
    };

    if segments || as_srt {
        let ep_cfg = EndpointConfig {
            threshold: state.cfg.vad_threshold,
            silence_ms: state.cfg.silence_ms,
            ..EndpointConfig::default()
        };
        let vad = match state.ensure_vad() {
            Ok(v) => v,
            Err(err) => {
                eprintln!("yappy: VAD load error: {err}");
                return write_json_response(
                    reader.get_mut(),
                    500,
                    r#"{"error":"VAD model unavailable"}"#,
                );
            }
        };
        vad.reset();
        let speech = match segment_audio(&samples, vad, ep_cfg) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("yappy: VAD segmentation error: {err}");
                return write_json_response(
                    reader.get_mut(),
                    500,
                    r#"{"error":"speech segmentation failed"}"#,
                );
            }
        };

        let mut results = Vec::new();
        for s in speech {
            let start = Instant::now();
            let raw = match state.transcriber.transcribe(&s.samples) {
                Ok(t) => t,
                Err(err) => {
                    eprintln!("yappy: transcription error: {err}");
                    return write_json_response(
                        reader.get_mut(),
                        500,
                        r#"{"error":"transcription failed"}"#,
                    );
                }
            };
            let text = post_process(&raw, clean, &state.cfg.vocab);
            let inference_ms = start.elapsed().as_millis() as u64;
            if !text.is_empty() {
                results.push(TranscriptSegment {
                    text,
                    start_ms: s.start_ms,
                    end_ms: s.end_ms,
                    model: state.transcriber.model_name().to_string(),
                    inference_ms,
                });
            }
        }

        if as_srt {
            return write_response_inner(
                reader.get_mut(),
                200,
                "text/plain; charset=utf-8",
                &format_srt(&results),
                true,
            );
        }
        let body = match serde_json::to_string(&results) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("yappy: JSON encode error: {err}");
                return write_json_response(
                    reader.get_mut(),
                    500,
                    r#"{"error":"internal server error"}"#,
                );
            }
        };
        return write_json_response(reader.get_mut(), 200, &body);
    }

    let duration_ms = ((samples.len() as u64) * 1000) / TARGET_SAMPLE_RATE as u64;
    let start = Instant::now();
    let raw = match state.transcriber.transcribe(&samples) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("yappy: transcription error: {err}");
            return write_json_response(
                reader.get_mut(),
                500,
                r#"{"error":"transcription failed"}"#,
            );
        }
    };
    let text = post_process(&raw, clean, &state.cfg.vocab);
    let inference_ms = start.elapsed().as_millis() as u64;
    let seg = TranscriptSegment {
        text,
        start_ms: 0,
        end_ms: duration_ms,
        model: state.transcriber.model_name().to_string(),
        inference_ms,
    };
    let body = match serde_json::to_string(&seg) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("yappy: JSON encode error: {err}");
            return write_json_response(
                reader.get_mut(),
                500,
                r#"{"error":"internal server error"}"#,
            );
        }
    };
    write_json_response(reader.get_mut(), 200, &body)
}

enum BodyError {
    Interrupted,
    Http(u16, &'static str),
    DiskIo(io::Error),
}

fn stream_body_to_file(
    reader: &mut BufReader<TcpStream>,
    dst: &mut impl Write,
    content_length: u64,
    interrupted: &AtomicBool,
    body_deadline: Duration,
) -> std::result::Result<(), BodyError> {
    let deadline = Instant::now() + body_deadline;
    let mut remaining = content_length;
    let mut buf = [0u8; STREAM_CHUNK_BYTES];

    while remaining > 0 {
        if interrupted.load(Ordering::SeqCst) {
            return Err(BodyError::Interrupted);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(BodyError::Http(408, "request body timed out"));
        }
        let slice = (deadline - now).min(IO_SLICE);
        if reader.get_mut().set_read_timeout(Some(slice)).is_err() {
            return Err(BodyError::Http(500, "internal socket error"));
        }

        let want = (remaining as usize).min(buf.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => return Err(BodyError::Http(400, "incomplete request body")),
            Ok(n) => {
                dst.write_all(&buf[..n]).map_err(BodyError::DiskIo)?;
                remaining -= n as u64;
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => return Err(BodyError::Http(400, "failed reading request body")),
        }
    }

    dst.flush().map_err(BodyError::DiskIo)?;
    Ok(())
}

fn read_crlf_line_bounded(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    deadline: Instant,
    interrupted: &AtomicBool,
) -> std::result::Result<(Vec<u8>, usize), HeadError> {
    let mut line = Vec::new();
    let mut total_read = 0usize;

    loop {
        if interrupted.load(Ordering::SeqCst) {
            return Err(HeadError::Interrupted);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(HeadError::Http(408, "request headers timed out"));
        }
        let slice = (deadline - now).min(IO_SLICE);
        if reader.get_mut().set_read_timeout(Some(slice)).is_err() {
            return Err(HeadError::Http(500, "internal socket error"));
        }

        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => return Err(HeadError::Http(400, "failed reading request headers")),
        };

        if available.is_empty() {
            if total_read == 0 {
                return Err(HeadError::EmptyEof);
            }
            return Err(HeadError::Http(400, "incomplete request headers"));
        }

        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = match newline_pos {
            Some(pos) => pos + 1,
            None => available.len(),
        };

        if total_read + take > max_bytes {
            return Err(HeadError::Http(431, "request headers too large"));
        }

        line.extend_from_slice(&available[..take]);
        total_read += take;
        reader.consume(take);

        if newline_pos.is_some() {
            break;
        }
    }

    if !line.ends_with(b"\r\n") {
        return Err(HeadError::Http(400, "header lines must terminate with CRLF"));
    }
    line.truncate(line.len() - 2);

    if line.iter().any(|&b| b == b'\r' || b == 0) {
        return Err(HeadError::Http(400, "invalid control byte in headers"));
    }

    Ok((line, total_read))
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn read_request_head(
    reader: &mut BufReader<TcpStream>,
    interrupted: &AtomicBool,
    header_deadline: Duration,
) -> std::result::Result<RequestHead, HeadError> {
    let deadline = Instant::now() + header_deadline;
    let mut header_bytes = 0usize;

    let (req_line_bytes, n) =
        read_crlf_line_bounded(reader, MAX_HEADER_BYTES, deadline, interrupted)?;
    header_bytes += n;

    let req_line = std::str::from_utf8(&req_line_bytes)
        .map_err(|_| HeadError::Http(400, "non-UTF-8 request line"))?;
    let mut parts = req_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(HeadError::Http(400, "malformed request line"));
    };

    if method.is_empty() || !method.bytes().all(is_tchar) {
        return Err(HeadError::Http(400, "invalid HTTP method"));
    }
    if !target.starts_with('/') || target.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(HeadError::Http(400, "invalid request target"));
    }
    let is_http_11 = match version {
        "HTTP/1.1" => true,
        "HTTP/1.0" => false,
        v if v.starts_with("HTTP/") => {
            return Err(HeadError::Http(505, "HTTP version not supported"));
        }
        _ => return Err(HeadError::Http(400, "invalid HTTP version")),
    };

    let (path, query) = split_path_and_query(target);

    let mut content_length: Option<u64> = None;
    let mut has_transfer_encoding = false;
    let mut content_type: Option<String> = None;
    let mut expect: Option<String> = None;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;

    loop {
        let budget = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        if budget == 0 {
            return Err(HeadError::Http(431, "request headers too large"));
        }
        let (line_bytes, read) = match read_crlf_line_bounded(reader, budget, deadline, interrupted)
        {
            Ok(v) => v,
            Err(HeadError::EmptyEof) => {
                return Err(HeadError::Http(400, "incomplete request headers"));
            }
            Err(err) => return Err(err),
        };
        header_bytes += read;

        if line_bytes.is_empty() {
            break;
        }
        if matches!(line_bytes[0], b' ' | b'\t') {
            return Err(HeadError::Http(400, "obsolete header folding not supported"));
        }

        let Some(colon) = line_bytes.iter().position(|&b| b == b':') else {
            return Err(HeadError::Http(400, "malformed header line"));
        };
        let name_bytes = &line_bytes[..colon];
        let val_bytes = &line_bytes[colon + 1..];

        if name_bytes.is_empty() || !name_bytes.iter().all(|&b| is_tchar(b)) {
            return Err(HeadError::Http(400, "invalid header name"));
        }
        if val_bytes
            .iter()
            .any(|&b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(HeadError::Http(400, "invalid header value"));
        }
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| HeadError::Http(400, "invalid header name"))?
            .to_ascii_lowercase();
        let val = std::str::from_utf8(val_bytes)
            .map_err(|_| HeadError::Http(400, "non-UTF-8 header value"))?
            .trim_matches([' ', '\t']);

        match name.as_str() {
            "host" => {
                if host.is_some() {
                    return Err(HeadError::Http(400, "duplicate Host header"));
                }
                host = Some(val.to_string());
            }
            "content-length" => {
                if content_length.is_some() {
                    return Err(HeadError::Http(400, "duplicate Content-Length header"));
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(HeadError::Http(400, "invalid Content-Length header"));
                }
                let parsed = val
                    .parse::<u64>()
                    .map_err(|_| HeadError::Http(400, "invalid Content-Length header"))?;
                content_length = Some(parsed);
            }
            "transfer-encoding" => {
                has_transfer_encoding = true;
            }
            "content-type" => {
                content_type = Some(val.to_string());
            }
            "expect" => {
                if expect.is_some() {
                    return Err(HeadError::Http(400, "duplicate Expect header"));
                }
                expect = Some(val.to_string());
            }
            "origin" => {
                origin = Some(val.to_string());
            }
            "sec-fetch-site"
                if val.eq_ignore_ascii_case("cross-site") || sec_fetch_site.is_none() =>
            {
                sec_fetch_site = Some(val.to_string());
            }
            _ => {}
        }
    }

    if is_http_11 && host.is_none() {
        return Err(HeadError::Http(400, "missing Host header"));
    }
    if has_transfer_encoding && content_length.is_some() {
        return Err(HeadError::Http(
            400,
            "conflicting Transfer-Encoding and Content-Length headers",
        ));
    }
    if has_transfer_encoding {
        return Err(HeadError::Http(
            501,
            "Transfer-Encoding not supported; send Content-Length",
        ));
    }

    Ok(RequestHead {
        method: method.to_string(),
        path,
        query,
        content_length,
        content_type,
        expect,
        host,
        origin,
        sec_fetch_site,
    })
}

fn is_allowed_loopback_host(raw_host: &str) -> bool {
    let host_only = if let Some(rest) = raw_host.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty()
            && !after
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            return false;
        }
        addr
    } else if let Some((h, port)) = raw_host.split_once(':') {
        if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        raw_host
    };

    matches!(
        host_only.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

fn split_path_and_query(raw: &str) -> (String, HashMap<String, String>) {
    let no_frag = raw.split_once('#').map_or(raw, |(before, _)| before);
    let mut query = HashMap::new();
    let Some((path, qs)) = no_frag.split_once('?') else {
        return (no_frag.to_string(), query);
    };
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if !k.is_empty() {
                query.insert(k.to_ascii_lowercase(), v.to_string());
            }
        } else if !pair.is_empty() {
            query.insert(pair.to_ascii_lowercase(), "true".to_string());
        }
    }
    (path.to_string(), query)
}

fn parse_bool_query(
    val: Option<&str>,
    default: bool,
) -> std::result::Result<bool, (u16, &'static str)> {
    match val.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(default),
        Some("1" | "true" | "yes") => Ok(true),
        Some("0" | "false" | "no") => Ok(false),
        Some(_) => Err((400, "invalid boolean query parameter (expected true/false/1/0)")),
    }
}

fn infer_extension(ext_param: Option<&str>, content_type: Option<&str>) -> &'static str {
    if let Some(ext) = ext_param {
        match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "wav" => return "wav",
            "mp3" => return "mp3",
            "ogg" => return "ogg",
            "flac" => return "flac",
            "m4a" => return "m4a",
            "mp4" => return "mp4",
            _ => {}
        }
    }
    if let Some(ct) = content_type {
        let ct = ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match ct.as_str() {
            "audio/mpeg" | "audio/mp3" => return "mp3",
            "audio/ogg" | "application/ogg" => return "ogg",
            "audio/flac" | "audio/x-flac" => return "flac",
            "audio/mp4" | "audio/x-m4a" | "audio/aac" => return "m4a",
            "video/mp4" => return "mp4",
            _ => {}
        }
    }
    "wav"
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        417 => "Expectation Failed",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

fn write_json_response(stream: &mut TcpStream, status: u16, body: &str) -> Result<()> {
    write_response_inner(stream, status, "application/json", body, true)
}

fn write_response_inner(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    send_body: bool,
) -> Result<()> {
    let reason = status_reason(status);
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if send_body {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()?;
    let _ = stream.shutdown(Shutdown::Write);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeTranscriber(&'static str);

    impl Transcriber for FakeTranscriber {
        fn transcribe(&mut self, _samples_16k: &[f32]) -> Result<String> {
            Ok(self.0.to_string())
        }

        fn model_name(&self) -> &'static str {
            "fake-tiny"
        }
    }

    fn test_state(transcript: &'static str) -> ServerState<FakeTranscriber> {
        ServerState {
            cfg: ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                allow_remote: false,
                model: ModelKind::Tiny,
                offline: true,
                threads: 1,
                silence_ms: 700,
                vad_threshold: 0.5,
                clean: false,
                vocab: Vocab::default(),
            },
            is_loopback: true,
            transcriber: FakeTranscriber(transcript),
            vad: None,
        }
    }

    fn make_wav_bytes(samples: &[i16]) -> Vec<u8> {
        let mut cursor = io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for &s in samples {
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        cursor.into_inner()
    }

    fn roundtrip(raw_req: &[u8], state: &mut ServerState<FakeTranscriber>) -> String {
        roundtrip_with_deadlines(raw_req, state, Deadlines::default())
    }

    fn roundtrip_with_deadlines(
        raw_req: &[u8],
        state: &mut ServerState<FakeTranscriber>,
        deadlines: Deadlines,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let req_bytes = raw_req.to_vec();

        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&req_bytes).unwrap();
            s.flush().unwrap();
            let _ = s.shutdown(Shutdown::Write);
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            resp
        });

        let (server_stream, _) = listener.accept().unwrap();
        let interrupted = AtomicBool::new(false);
        let _ = handle_connection(server_stream, state, &interrupted, deadlines);
        client.join().unwrap()
    }

    #[test]
    fn query_and_extension_parsing_work() {
        let (path, q) = split_path_and_query("/transcribe?srt=1&clean=false&segments&ext=m4a#frag");
        assert_eq!(path, "/transcribe");
        assert!(parse_bool_query(q.get("srt").map(String::as_str), false).unwrap());
        assert!(!parse_bool_query(q.get("clean").map(String::as_str), true).unwrap());
        assert!(parse_bool_query(q.get("segments").map(String::as_str), false).unwrap());
        assert!(!parse_bool_query(None, false).unwrap());
        assert!(parse_bool_query(Some("maybe"), false).is_err());

        assert_eq!(
            infer_extension(q.get("ext").map(String::as_str), None),
            "m4a"
        );
        assert_eq!(
            infer_extension(Some("unknown"), Some("audio/mpeg; charset=binary")),
            "mp3"
        );
        assert_eq!(infer_extension(None, Some("video/mp4")), "mp4");
        assert_eq!(infer_extension(Some("../../etc/passwd"), None), "wav");
    }

    #[test]
    fn health_head_routing_and_transcribe_work() {
        let mut state = test_state("um hello world");

        let resp = roundtrip(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1:8787\r\n\r\n", &mut state);
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp}");
        assert!(resp.contains("Cache-Control: no-store"));
        assert!(resp.contains("X-Content-Type-Options: nosniff"));
        assert!(resp.contains(r#""model":"fake-tiny""#));

        let head = roundtrip(b"HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &mut state);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "got: {head}");
        assert!(head.ends_with("\r\n\r\n"));

        let not_found = roundtrip(
            b"GET /nope HTTP/1.1\r\nHost: localhost\r\nContent-Length: 26214400\r\n\r\n",
            &mut state,
        );
        assert!(not_found.starts_with("HTTP/1.1 404 Not Found\r\n"));

        let bad_method = roundtrip(
            b"GET /transcribe HTTP/1.1\r\nHost: localhost\r\n\r\n",
            &mut state,
        );
        assert!(bad_method.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));

        // Valid WAV transcription with ?clean=1
        let wav = make_wav_bytes(&vec![0i16; 1600]);
        let mut req = format!(
            "POST /transcribe?clean=1 HTTP/1.1\r\nHost: localhost:8787\r\nContent-Length: {}\r\n\r\n",
            wav.len()
        )
        .into_bytes();
        req.extend_from_slice(&wav);
        let ok = roundtrip(&req, &mut state);
        assert!(ok.starts_with("HTTP/1.1 200 OK\r\n"), "got: {ok}");
        assert!(ok.contains(r#""text":"hello world""#), "got: {ok}");

        // Invalid boolean query parameter -> 400
        let bad_q = roundtrip(
            b"POST /transcribe?segments=maybe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\ntest",
            &mut state,
        );
        assert!(bad_q.starts_with("HTTP/1.1 400 Bad Request\r\n"));

        // Corrupt audio -> sanitized 400 (no temp file path leaked)
        let corrupt = roundtrip(
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 8\r\n\r\nnotaudio",
            &mut state,
        );
        assert!(corrupt.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(!corrupt.contains("yappy-req-"), "leaked temp path: {corrupt}");
    }

    #[test]
    fn http_smuggling_and_malformed_requests_are_rejected() {
        let mut state = test_state("ok");

        let bad_400_cases: &[&[u8]] = &[
            // Duplicate Content-Length
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\nhello",
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\nhello",
            // Signed / non-digit Content-Length
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello",
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n",
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n",
            // TE + CL conflict
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello",
            // Whitespace before colon
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length : 0\r\n\r\n",
            // obs-fold
            b"GET /health HTTP/1.1\r\nHost: localhost\r\n folded: value\r\n\r\n",
            // Colon-less header
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nBadHeaderLine\r\n\r\n",
            // Missing Host on HTTP/1.1
            b"GET /health HTTP/1.1\r\n\r\n",
            // Duplicate Host
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nHost: localhost\r\n\r\n",
            // Bare LF instead of CRLF
            b"GET /health HTTP/1.1\nHost: localhost\n\n",
            // Missing HTTP version / trailing tokens
            b"GET /health\r\nHost: localhost\r\n\r\n",
            b"GET /health HTTP/1.1 EXTRA\r\nHost: localhost\r\n\r\n",
            // EOF before blank line
            b"GET /health HTTP/1.1\r\nHost: localhost\r\n",
            // Empty POST body
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
            // Truncated body
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Length: 10\r\n\r\nabc",
        ];

        for case in bad_400_cases {
            let resp = roundtrip(case, &mut state);
            assert!(
                resp.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "expected 400 for {:?}, got: {resp}",
                String::from_utf8_lossy(case)
            );
        }

        // Any Transfer-Encoding alone -> 501
        for te in [
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: identity\r\n\r\n".as_slice(),
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n".as_slice(),
        ] {
            let resp = roundtrip(te, &mut state);
            assert!(resp.starts_with("HTTP/1.1 501 Not Implemented\r\n"), "got: {resp}");
        }

        // Unsupported HTTP version -> 505
        let ver = roundtrip(b"GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n", &mut state);
        assert!(ver.starts_with("HTTP/1.1 505 HTTP Version Not Supported\r\n"));

        // Oversized headers -> 431
        let big_hdr = format!(
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Big: {}\r\n\r\n",
            "a".repeat(MAX_HEADER_BYTES + 64)
        );
        let resp_431 = roundtrip(big_hdr.as_bytes(), &mut state);
        assert!(resp_431.starts_with("HTTP/1.1 431 Request Header Fields Too Large\r\n"));

        // Oversized payload -> 413 without allocating or sending 100 Continue
        let big_body = format!(
            "POST /transcribe HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let resp_413 = roundtrip(big_body.as_bytes(), &mut state);
        assert!(resp_413.starts_with("HTTP/1.1 413 Payload Too Large\r\n"));
        assert!(!resp_413.contains("100 Continue"));

        // 0-byte EOF closes quietly with empty response
        let empty = roundtrip(b"", &mut state);
        assert!(empty.is_empty(), "expected empty response on 0-byte EOF, got: {empty}");
    }

    #[test]
    fn host_and_origin_guards_block_rebinding_and_cross_origin() {
        let mut state = test_state("ok");

        let rebind = roundtrip(
            b"GET /health HTTP/1.1\r\nHost: evil.example:8787\r\n\r\n",
            &mut state,
        );
        assert!(rebind.starts_with("HTTP/1.1 403 Forbidden\r\n"));

        let ipv6_ok = roundtrip(
            b"GET /health HTTP/1.1\r\nHost: [::1]:8787\r\n\r\n",
            &mut state,
        );
        assert!(ipv6_ok.starts_with("HTTP/1.1 200 OK\r\n"));

        let cross_origin = roundtrip(
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nContent-Length: 4\r\n\r\ntest",
            &mut state,
        );
        assert!(cross_origin.starts_with("HTTP/1.1 403 Forbidden\r\n"));

        let cross_site = roundtrip(
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nSec-Fetch-Site: cross-site\r\n\r\n",
            &mut state,
        );
        assert!(cross_site.starts_with("HTTP/1.1 403 Forbidden\r\n"));
    }

    #[test]
    fn expect_100_continue_and_invalid_expect() {
        let mut state = test_state("hello continue");
        let wav = make_wav_bytes(&vec![0i16; 1600]);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let wav_clone = wav.clone();

        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let head = format!(
                "POST /transcribe HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
                wav_clone.len()
            );
            s.write_all(head.as_bytes()).unwrap();
            s.flush().unwrap();

            let mut cont = [0u8; 25];
            s.read_exact(&mut cont).unwrap();
            assert_eq!(&cont, b"HTTP/1.1 100 Continue\r\n\r\n");

            s.write_all(&wav_clone).unwrap();
            s.flush().unwrap();

            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        });

        let (server_stream, _) = listener.accept().unwrap();
        let interrupted = AtomicBool::new(false);
        handle_connection(server_stream, &mut state, &interrupted, Deadlines::default()).unwrap();
        let resp = client.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "got: {resp}");
        assert!(resp.contains("hello continue"));

        // Invalid Expect -> 417
        let bad_exp = roundtrip(
            b"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nExpect: something-else\r\nContent-Length: 4\r\n\r\ntest",
            &mut state,
        );
        assert!(bad_exp.starts_with("HTTP/1.1 417 Expectation Failed\r\n"));
    }

    #[test]
    fn slowloris_hits_overall_header_deadline_408() {
        let mut state = test_state("ok");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
            s.flush().unwrap();
            let mut resp = String::new();
            let _ = s.read_to_string(&mut resp);
            resp
        });

        let (server_stream, _) = listener.accept().unwrap();
        let interrupted = AtomicBool::new(false);
        let fast_deadlines = Deadlines {
            header: Duration::from_millis(250),
            body: Duration::from_millis(250),
        };
        handle_connection(server_stream, &mut state, &interrupted, fast_deadlines).unwrap();
        let resp = client.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 408 Request Timeout\r\n"), "got: {resp}");
    }

    #[test]
    fn bind_listener_supports_ipv6_and_blocks_non_loopback_without_opt_in() {
        let (_l4, addr4) = bind_listener("127.0.0.1", 0, false).unwrap();
        assert!(addr4.ip().is_loopback());

        // IPv6 loopback (both bare and bracketed) if host supports IPv6.
        if let Ok((_l6, addr6)) = bind_listener("::1", 0, false) {
            assert!(addr6.ip().is_loopback());
            let (_l6b, addr6b) = bind_listener("[::1]", 0, false).unwrap();
            assert!(addr6b.ip().is_loopback());
        }

        // Non-loopback bind refused without allow_remote.
        let err = bind_listener("0.0.0.0", 0, false).unwrap_err();
        assert!(err.to_string().contains("--allow-remote"));
    }

    #[test]
    fn serve_accept_loop_shuts_down_promptly_even_with_idle_client() {
        let (listener, addr) = bind_listener("127.0.0.1", 0, false).unwrap();
        listener.set_nonblocking(true).unwrap();

        let interrupted = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&interrupted);
        let server = std::thread::spawn(move || {
            let mut state = test_state("ok");
            serve_accept_loop(&listener, &mut state, &flag, Deadlines::default()).unwrap();
        });

        // Hold an idle connection open, then trigger interrupt.
        let _idle = TcpStream::connect(addr).unwrap();
        std::thread::sleep(Duration::from_millis(80));
        let start = Instant::now();
        interrupted.store(true, Ordering::SeqCst);
        server.join().unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "server took too long to exit on interrupt: {:?}",
            start.elapsed()
        );
    }
}
