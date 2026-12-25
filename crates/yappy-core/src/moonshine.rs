use std::borrow::Cow;
use std::collections::HashMap;

use ndarray::{Array1, Array2, Array4, ArrayD};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{TensorRef, Value, ValueType};
use tokenizers::Tokenizer;

use crate::models::MoonshineModelPaths;
use crate::{Error, ModelKind, Result, Transcriber, TARGET_SAMPLE_RATE};

const BOS_TOKEN_ID: i64 = 1;
const EOS_TOKEN_ID: i64 = 2;

/// Maximum audio chunk length (12 s) fed into a single encoder pass to keep
/// peak RAM low on CPU-only laptops and stay well within Moonshine's token cap.
pub const MAX_SINGLE_PASS_SECONDS: usize = 12;

/// Metadata for a single `past_key_values.*` input tensor in the merged Moonshine decoder.
#[derive(Debug, Clone)]
struct KvInputSpec {
    input_name: String,
    output_name: String,
    is_encoder: bool,
    num_heads: usize,
    head_dim: usize,
}

/// CPU-only Moonshine speech-to-text transcriber backed by ONNX Runtime.
pub struct MoonshineTranscriber {
    kind: ModelKind,
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    encoder_input_name: String,
    decoder_has_use_cache: bool,
    kv_specs: Vec<KvInputSpec>,
}

impl MoonshineTranscriber {
    pub fn load(kind: ModelKind, paths: &MoonshineModelPaths, threads: usize) -> Result<Self> {
        let threads = threads.max(1);
        let env = crate::ort_env()?;

        let encoder = Session::builder(&env)
            .map_err(|e| Error::Inference(format!("ORT builder error: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(|e| Error::Inference(format!("ORT opt level error: {e}")))?
            .with_memory_pattern(false)
            .map_err(|e| Error::Inference(format!("ORT memory pattern error: {e}")))?
            .with_intra_threads(threads)
            .map_err(|e| Error::Inference(format!("ORT thread error: {e}")))?
            .commit_from_file(&paths.encoder)
            .map_err(|e| {
                Error::Model(format!(
                    "failed loading Moonshine encoder '{}': {e}",
                    paths.encoder.display()
                ))
            })?;

        let decoder = Session::builder(&env)
            .map_err(|e| Error::Inference(format!("ORT builder error: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(|e| Error::Inference(format!("ORT opt level error: {e}")))?
            .with_memory_pattern(false)
            .map_err(|e| Error::Inference(format!("ORT memory pattern error: {e}")))?
            .with_intra_threads(threads)
            .map_err(|e| Error::Inference(format!("ORT thread error: {e}")))?
            .commit_from_file(&paths.decoder)
            .map_err(|e| {
                Error::Model(format!(
                    "failed loading Moonshine decoder '{}': {e}",
                    paths.decoder.display()
                ))
            })?;

        let tokenizer = Tokenizer::from_file(&paths.tokenizer).map_err(|e| {
            Error::Model(format!(
                "failed loading tokenizer '{}': {e}",
                paths.tokenizer.display()
            ))
        })?;

        let encoder_input_name = encoder
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input_values".to_string());

        let decoder_has_use_cache = decoder
            .inputs()
            .iter()
            .any(|i| i.name() == "use_cache_branch");

        // Fallback head geometry when ONNX exports mark dimensions symbolically (-1).
        let (default_heads, default_head_dim) = match kind {
            ModelKind::Tiny => (8usize, 36usize),
            ModelKind::Base => (8usize, 52usize),
        };

        let mut kv_specs = Vec::new();
        for inp in decoder.inputs() {
            if let Some(suffix) = inp.name().strip_prefix("past_key_values.") {
                let (num_heads, head_dim) = match inp.dtype() {
                    ValueType::Tensor { shape, .. } if shape.len() == 4 => {
                        let h = if shape[1] > 0 {
                            shape[1] as usize
                        } else {
                            default_heads
                        };
                        let d = if shape[3] > 0 {
                            shape[3] as usize
                        } else {
                            default_head_dim
                        };
                        (h, d)
                    }
                    _ => (default_heads, default_head_dim),
                };
                kv_specs.push(KvInputSpec {
                    input_name: inp.name().to_string(),
                    output_name: format!("present.{suffix}"),
                    is_encoder: suffix.contains(".encoder."),
                    num_heads,
                    head_dim,
                });
            }
        }

        Ok(Self {
            kind,
            encoder,
            decoder,
            tokenizer,
            encoder_input_name,
            decoder_has_use_cache,
            kv_specs,
        })
    }

    fn run_encoder(&mut self, samples_16k: &[f32]) -> Result<ArrayD<f32>> {
        let audio = Array2::from_shape_vec((1, samples_16k.len()), samples_16k.to_vec())
            .map_err(|e| Error::Inference(format!("encoder input shape error: {e}")))?;
        let audio_val = Value::from_array(audio).map_err(|e| Error::Inference(e.to_string()))?;

        let feed: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![(
            Cow::Borrowed(self.encoder_input_name.as_str()),
            audio_val.into(),
        )];

        let outputs = self
            .encoder
            .run(feed)
            .map_err(|e| Error::Inference(format!("Moonshine encoder failed: {e}")))?;

        let first = outputs
            .iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| Error::Inference("Moonshine encoder returned no outputs".into()))?;

        let hidden = first
            .try_extract_array::<f32>()
            .map_err(|e| Error::Inference(format!("failed extracting encoder output: {e}")))?
            .to_owned();

        Ok(hidden)
    }

    fn decode_greedy(&mut self, encoder_hidden: &ArrayD<f32>, max_tokens: usize) -> Result<Vec<u32>> {
        let mut kv_cache: HashMap<String, ArrayD<f32>> = self
            .kv_specs
            .iter()
            .map(|spec| {
                let empty = Array4::<f32>::zeros((1, spec.num_heads, 0, spec.head_dim)).into_dyn();
                (spec.input_name.clone(), empty)
            })
            .collect();

        let mut tokens: Vec<i64> = vec![BOS_TOKEN_ID];
        let mut generated: Vec<u32> = Vec::new();

        for step in 0..max_tokens {
            let use_cache = self.decoder_has_use_cache && step > 0;
            let input_ids = if use_cache {
                Array2::from_shape_vec((1, 1), vec![*tokens.last().unwrap()])
            } else {
                Array2::from_shape_vec((1, tokens.len()), tokens.clone())
            }
            .map_err(|e| Error::Inference(format!("decoder input_ids shape error: {e}")))?;

            let mut feed: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(self.kv_specs.len() + 3);
            feed.push((
                Cow::Borrowed("input_ids"),
                Value::from_array(input_ids)
                    .map_err(|e| Error::Inference(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                TensorRef::from_array_view(encoder_hidden.view())
                    .map_err(|e| Error::Inference(e.to_string()))?
                    .into(),
            ));

            if self.decoder_has_use_cache {
                let flag = Array1::from_vec(vec![use_cache]);
                feed.push((
                    Cow::Borrowed("use_cache_branch"),
                    Value::from_array(flag)
                        .map_err(|e| Error::Inference(e.to_string()))?
                        .into(),
                ));
            }

            // Borrow KV tensors directly from `kv_cache` without cloning.
            for spec in &self.kv_specs {
                let tensor = kv_cache.get(&spec.input_name).ok_or_else(|| {
                    Error::Inference(format!("missing KV cache entry '{}'", spec.input_name))
                })?;
                feed.push((
                    Cow::Borrowed(spec.input_name.as_str()),
                    TensorRef::from_array_view(tensor.view())
                        .map_err(|e| Error::Inference(e.to_string()))?
                        .into(),
                ));
            }

            let outputs = self.decoder.run(feed).map_err(|e| {
                Error::Inference(format!("Moonshine decoder step {step} failed: {e}"))
            })?;

            let logits_val = outputs
                .get("logits")
                .ok_or_else(|| Error::Inference("Moonshine decoder missing 'logits' output".into()))?;
            let logits = logits_val
                .try_extract_array::<f32>()
                .map_err(|e| Error::Inference(format!("failed extracting decoder logits: {e}")))?;

            let next_token = argmax_last_step(&logits)?;
            if next_token == EOS_TOKEN_ID {
                break;
            }

            tokens.push(next_token);
            generated.push(next_token as u32);

            // Only retain KV caches when the merged decoder actually uses them.
            // Cross-attention (`.encoder.`) caches are computed once on step 0 and must
            // NOT be overwritten on subsequent steps, where Optimum returns dummy tensors.
            if self.decoder_has_use_cache {
                let mut updates: Vec<(String, ArrayD<f32>)> = Vec::with_capacity(self.kv_specs.len());
                for spec in &self.kv_specs {
                    if use_cache && spec.is_encoder {
                        continue;
                    }
                    if let Some(val) = outputs.get(&spec.output_name) {
                        let arr = val
                            .try_extract_array::<f32>()
                            .map_err(|e| Error::Inference(format!("KV extract error: {e}")))?
                            .to_owned();
                        if arr.ndim() == 4 && arr.shape()[0] > 0 && arr.shape()[2] > 0 {
                            updates.push((spec.input_name.clone(), arr));
                        }
                    }
                }
                drop(outputs);
                for (k, v) in updates {
                    kv_cache.insert(k, v);
                }
            }
        }

        Ok(generated)
    }

    fn transcribe_single_window(&mut self, samples_16k: &[f32]) -> Result<String> {
        // Ignore sub-10ms slices that cannot hold intelligible speech.
        if samples_16k.len() < (TARGET_SAMPLE_RATE as usize / 100) {
            return Ok(String::new());
        }

        let duration_sec = samples_16k.len() as f32 / TARGET_SAMPLE_RATE as f32;
        // Moonshine heuristic: cap at ~6 tokens/sec to prevent repetition loops on noise.
        let max_tokens = (duration_sec * 6.0).ceil().clamp(16.0, 448.0) as usize;

        let hidden = self.run_encoder(samples_16k)?;
        let token_ids = self.decode_greedy(&hidden, max_tokens)?;
        let text = self
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| Error::Inference(format!("tokenizer decode failed: {e}")))?;

        Ok(text.trim().to_string())
    }
}

impl Transcriber for MoonshineTranscriber {
    fn model_name(&self) -> &str {
        self.kind.display_name()
    }

    fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String> {
        let max_chunk_samples = MAX_SINGLE_PASS_SECONDS * TARGET_SAMPLE_RATE as usize;
        if samples_16k.len() <= max_chunk_samples {
            return self.transcribe_single_window(samples_16k);
        }

        // Chunk long recordings into bounded windows so memory stays within budget
        // and transcripts aren't truncated at 448 tokens.
        let mut parts = Vec::new();
        for chunk in samples_16k.chunks(max_chunk_samples) {
            let text = self.transcribe_single_window(chunk)?;
            if !text.is_empty() {
                parts.push(text);
            }
        }
        Ok(parts.join(" "))
    }
}

/// Find the argmax token index in the last sequence position of a `[1, seq_len, vocab]` logits tensor.
fn argmax_last_step(logits: &ndarray::ArrayViewD<'_, f32>) -> Result<i64> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0 {
        return Err(Error::Inference(format!(
            "unexpected decoder logits shape: {shape:?}"
        )));
    }
    let last_step = shape[1] - 1;
    let vocab_size = shape[2];

    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for v in 0..vocab_size {
        let val = logits[[0, last_step, v]];
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(v);
        }
    }

    best_idx
        .map(|i| i as i64)
        .ok_or_else(|| Error::Inference("decoder produced all-NaN logits".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};

    #[test]
    fn argmax_picks_highest_logit_at_last_step() {
        let mut arr = Array3::<f32>::zeros((1, 2, 5));
        arr[[0, 0, 4]] = 10.0;
        arr[[0, 1, 3]] = 4.2;
        arr[[0, 1, 1]] = 2.0;
        let dyn_arr = arr.into_dyn();
        assert_eq!(argmax_last_step(&dyn_arr.view()).unwrap(), 3);
    }

    #[test]
    fn argmax_handles_all_negative_logits_and_rejects_nan_or_bad_shape() {
        let mut neg = Array3::<f32>::from_elem((1, 1, 3), -10.0);
        neg[[0, 0, 2]] = -1.5;
        assert_eq!(argmax_last_step(&neg.into_dyn().view()).unwrap(), 2);

        let nans = Array3::<f32>::from_elem((1, 1, 3), f32::NAN);
        assert!(argmax_last_step(&nans.into_dyn().view()).is_err());

        let bad_shape = Array2::<f32>::zeros((1, 5));
        assert!(argmax_last_step(&bad_shape.into_dyn().view()).is_err());
    }

    #[test]
    fn model_kind_parse_accepts_aliases_and_rejects_unknown() {
        assert_eq!(ModelKind::parse("tiny").unwrap(), ModelKind::Tiny);
        assert_eq!(ModelKind::parse("moonshine-base").unwrap(), ModelKind::Base);
        assert!(ModelKind::parse("large").is_err());
    }
}
