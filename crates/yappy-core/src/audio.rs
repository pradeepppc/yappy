use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::{Error, Result, TARGET_SAMPLE_RATE};

/// Load any supported audio or video file (WAV, MP3, OGG Vorbis, FLAC, M4A/MP4 AAC),
/// mix down to mono, and resample to 16 kHz `f32` PCM.
pub fn load_audio_16k(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    load_audio_16k_inner(path.as_ref(), None)
}

/// Load any supported audio or video file, enforcing a hard upper bound on the
/// decoded 16 kHz sample count to prevent memory/CPU exhaustion from compressed
/// audio bombs (e.g., tiny FLAC/OGG/M4A files expanding to hours of silence).
pub fn load_audio_16k_bounded(path: impl AsRef<Path>, max_samples: usize) -> Result<Vec<f32>> {
    load_audio_16k_inner(path.as_ref(), Some(max_samples))
}

fn audio_too_long_err(max_samples: usize) -> Error {
    Error::AudioTooLong {
        max_seconds: (max_samples / TARGET_SAMPLE_RATE as usize).max(1),
    }
}

fn load_audio_16k_inner(path: &Path, max_samples: Option<usize>) -> Result<Vec<f32>> {
    let is_wav = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));

    if is_wav {
        match load_wav_16k_inner(path, max_samples) {
            Ok(samples) => return Ok(samples),
            Err(err @ Error::AudioTooLong { .. }) => return Err(err),
            Err(err @ Error::Audio(_))
                if err.to_string().contains("unsupported WAV channel count")
                    || err.to_string().contains("WAV file reports 0")
                    || err.to_string().contains("WAV file reports unsupported sample rate") =>
            {
                return Err(err);
            }
            Err(_) => {}
        }
    }

    load_with_symphonia_16k_inner(path, max_samples)
}

fn load_with_symphonia_16k_inner(path: &Path, max_samples: Option<usize>) -> Result<Vec<f32>> {
    let file = File::open(path)
        .map_err(|e| Error::Audio(format!("failed to open audio '{}': {e}", path.display())))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| Error::Audio(format!("unsupported or invalid audio '{}': {e}", path.display())))?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::Audio(format!("no decodable audio track in '{}'", path.display())))?;

    if let (Some(cap), Some(n_frames), Some(rate)) = (
        max_samples,
        track.codec_params.n_frames,
        track.codec_params.sample_rate,
    ) {
        if rate > 0 {
            let est_16k = ((n_frames as u128) * (TARGET_SAMPLE_RATE as u128)) / (rate as u128);
            if est_16k > cap as u128 {
                return Err(audio_too_long_err(cap));
            }
        }
    }

    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| Error::Audio(format!("failed creating decoder for '{}': {e}", path.display())))?;

    let mut out_16k = Vec::new();
    let mut resampler: Option<StreamingResampler> = None;
    let mut last_rate: Option<u32> = None;
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    const MAX_PACKETS: usize = 200_000;
    const MAX_RESETS: usize = 64;
    const MAX_CONSECUTIVE_DECODE_ERRORS: usize = 1_000;
    let mut packet_count: usize = 0;
    let mut reset_count: usize = 0;
    let mut consecutive_decode_errors: usize = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                reset_count += 1;
                if reset_count > MAX_RESETS {
                    return Err(Error::Audio(format!(
                        "audio '{}' exceeded maximum decoder resets",
                        path.display()
                    )));
                }
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(Error::Audio(format!(
                    "failed reading packet from '{}': {e}",
                    path.display()
                )));
            }
        };

        packet_count += 1;
        if packet_count > MAX_PACKETS {
            return Err(Error::Audio(format!(
                "audio '{}' exceeded maximum packet limit",
                path.display()
            )));
        }

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => {
                consecutive_decode_errors = 0;
                d
            }
            Err(SymphoniaError::DecodeError(_)) => {
                consecutive_decode_errors += 1;
                if consecutive_decode_errors > MAX_CONSECUTIVE_DECODE_ERRORS {
                    return Err(Error::Audio(format!(
                        "audio '{}' exceeded maximum consecutive decode errors",
                        path.display()
                    )));
                }
                continue;
            }
            Err(e) => {
                return Err(Error::Audio(format!(
                    "failed decoding audio '{}': {e}",
                    path.display()
                )));
            }
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        if channels > 64 {
            return Err(Error::Audio(format!(
                "unsupported audio channel count: {channels}"
            )));
        }
        let rate = spec.rate;
        if !(1_000..=384_000).contains(&rate) {
            return Err(Error::Audio(format!(
                "audio '{}' reported unsupported sample rate: {rate} Hz",
                path.display()
            )));
        }

        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if buf.capacity() < decoded.capacity() * channels {
            *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        buf.copy_interleaved_ref(decoded);

        let sanitized: Vec<f32> = buf
            .samples()
            .iter()
            .map(|&v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
            .collect();
        let mono = downmix_to_mono(&sanitized, channels);
        if let Some(cap) = max_samples {
            let est = ((mono.len() as u128) * (TARGET_SAMPLE_RATE as u128)) / (rate as u128);
            if (out_16k.len() as u128).saturating_add(est) > cap as u128 {
                return Err(audio_too_long_err(cap));
            }
        }
        if last_rate != Some(rate) {
            resampler = Some(StreamingResampler::new(rate, TARGET_SAMPLE_RATE));
            last_rate = Some(rate);
        }
        if let Some(rs) = resampler.as_mut() {
            out_16k.extend(rs.process(&mono));
            if let Some(cap) = max_samples {
                if out_16k.len() > cap {
                    return Err(audio_too_long_err(cap));
                }
            }
        }
    }

    Ok(out_16k)
}

/// Load a WAV file from disk, mix down to mono, and resample to 16 kHz `f32` PCM.
pub fn load_wav_16k(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    load_wav_16k_inner(path.as_ref(), None)
}

fn load_wav_16k_inner(path: &Path, max_samples: Option<usize>) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| Error::Audio(format!("failed to open WAV '{}': {e}", path.display())))?;
    let spec = reader.spec();

    if spec.channels == 0 {
        return Err(Error::Audio("WAV file reports 0 channels".into()));
    }
    if spec.channels > 64 {
        return Err(Error::Audio(format!(
            "unsupported WAV channel count: {}",
            spec.channels
        )));
    }
    if !(1_000..=384_000).contains(&spec.sample_rate) {
        return Err(Error::Audio(format!(
            "WAV file reports unsupported sample rate: {} Hz",
            spec.sample_rate
        )));
    }

    if let Some(cap) = max_samples {
        let est_16k =
            ((reader.duration() as u128) * (TARGET_SAMPLE_RATE as u128)) / (spec.sample_rate as u128);
        if est_16k > cap as u128 {
            return Err(audio_too_long_err(cap));
        }
    }

    let channels = spec.channels as usize;
    let chunk_frames = (4096 / channels).max(1);
    let chunk_samples = chunk_frames * channels;
    let mut out_16k = Vec::new();
    let mut resampler = StreamingResampler::new(spec.sample_rate, TARGET_SAMPLE_RATE);

    let mut process_chunk = |buf: &mut Vec<f32>| -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let mono = downmix_to_mono(buf, channels);
        buf.clear();
        if spec.sample_rate == TARGET_SAMPLE_RATE {
            out_16k.extend(mono);
        } else {
            out_16k.extend(resampler.process(&mono));
        }
        if let Some(cap) = max_samples {
            if out_16k.len() > cap {
                return Err(audio_too_long_err(cap));
            }
        }
        Ok(())
    };

    let mut chunk = Vec::with_capacity(chunk_samples);
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => {
            for s in reader.samples::<f32>() {
                let v = s.map_err(|e| Error::Audio(format!("failed reading f32 samples: {e}")))?;
                chunk.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
                if chunk.len() >= chunk_samples {
                    process_chunk(&mut chunk)?;
                }
            }
        }
        (hound::SampleFormat::Int, 8) => {
            for s in reader.samples::<i8>() {
                let v = s.map_err(|e| Error::Audio(format!("failed reading i8 samples: {e}")))?;
                chunk.push((v as f32 / 128.0).clamp(-1.0, 1.0));
                if chunk.len() >= chunk_samples {
                    process_chunk(&mut chunk)?;
                }
            }
        }
        (hound::SampleFormat::Int, 16) => {
            for s in reader.samples::<i16>() {
                let v = s.map_err(|e| Error::Audio(format!("failed reading i16 samples: {e}")))?;
                chunk.push((v as f32 / 32768.0).clamp(-1.0, 1.0));
                if chunk.len() >= chunk_samples {
                    process_chunk(&mut chunk)?;
                }
            }
        }
        (hound::SampleFormat::Int, 24) => {
            let scale = (1u32 << 23) as f32;
            for s in reader.samples::<i32>() {
                let v = s.map_err(|e| Error::Audio(format!("failed reading i24 samples: {e}")))?;
                chunk.push((v as f32 / scale).clamp(-1.0, 1.0));
                if chunk.len() >= chunk_samples {
                    process_chunk(&mut chunk)?;
                }
            }
        }
        (hound::SampleFormat::Int, 32) => {
            let scale = (1u64 << 31) as f32;
            for s in reader.samples::<i32>() {
                let v = s.map_err(|e| Error::Audio(format!("failed reading i32 samples: {e}")))?;
                chunk.push((v as f32 / scale).clamp(-1.0, 1.0));
                if chunk.len() >= chunk_samples {
                    process_chunk(&mut chunk)?;
                }
            }
        }
        (fmt, bits) => {
            return Err(Error::Audio(format!(
                "unsupported WAV format: {fmt:?} {bits}-bit"
            )));
        }
    }
    process_chunk(&mut chunk)?;

    Ok(out_16k)
}

/// Mix interleaved multi-channel audio down to mono by averaging channels.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() * inv)
        .collect()
}

/// Linearly resample an entire mono `f32` buffer from `from_rate` to `to_rate`.
pub fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return input.to_vec();
    }

    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;

        let s0 = input[idx.min(input.len() - 1)];
        let s1 = input[(idx + 1).min(input.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }

    out
}

/// Stateful linear resampler with a 1-pole low-pass anti-aliasing pre-filter
/// when downsampling. Preserves fractional phase and filter state across chunks.
pub struct StreamingResampler {
    ratio: f64,
    phase: f64,
    prev_sample: Option<f32>,
    lp_alpha: Option<f32>,
    lp_state: Option<f32>,
}

impl StreamingResampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Self {
        let ratio = if from_rate == 0 || to_rate == 0 {
            1.0
        } else {
            from_rate as f64 / to_rate as f64
        };
        // When downsampling, apply a gentle 1-pole low-pass filter near Nyquist (0.45 * to_rate)
        // to attenuate high-frequency aliasing into the 16 kHz speech band.
        let lp_alpha = if from_rate > to_rate && to_rate > 0 {
            let cutoff = 0.45 * to_rate as f64;
            let rc = 1.0 / (2.0 * std::f64::consts::PI * cutoff);
            let dt = 1.0 / from_rate as f64;
            Some((dt / (rc + dt)) as f32)
        } else {
            None
        };
        Self {
            ratio,
            phase: 0.0,
            prev_sample: None,
            lp_alpha,
            lp_state: None,
        }
    }

    /// Process the next chunk of mono samples and return resampled output.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if (self.ratio - 1.0).abs() < f64::EPSILON {
            self.prev_sample = input.last().copied();
            return input.to_vec();
        }

        let filtered_buf: Vec<f32>;
        let src: &[f32] = if let Some(alpha) = self.lp_alpha {
            let mut state = self.lp_state.unwrap_or(input[0]);
            filtered_buf = input
                .iter()
                .map(|&x| {
                    state += alpha * (x - state);
                    state
                })
                .collect();
            self.lp_state = Some(state);
            &filtered_buf
        } else {
            input
        };

        let estimated = ((src.len() as f64) / self.ratio).ceil() as usize + 2;
        let mut out = Vec::with_capacity(estimated);

        let mut pos = self.phase;
        let len = src.len() as f64;

        while pos < len {
            let idx = pos.floor() as isize;
            let frac = (pos - idx as f64) as f32;

            let s0 = if idx < 0 {
                self.prev_sample.unwrap_or(src[0])
            } else {
                src[idx as usize]
            };
            let s1_idx = idx + 1;
            let s1 = if (s1_idx as usize) < src.len() {
                src[s1_idx as usize]
            } else {
                break;
            };

            out.push(s0 + (s1 - s0) * frac);
            pos += self.ratio;
        }

        self.phase = pos - len;
        self.prev_sample = src.last().copied();
        out
    }
}

/// Result of polling a live microphone capture stream.
pub enum CaptureEvent {
    Chunk(Vec<f32>),
    Timeout,
    Closed,
}

/// Handle to an active microphone stream. Dropping it stops capture cleanly.
///
/// The real-time `cpal` audio callback only pushes `f32` samples into a lock-free
/// ring buffer (zero heap allocations, zero blocking). Downmixing and stateful
/// resampling happen on the consumer side in `recv_timeout`.
pub struct MicCapture {
    _stream: cpal::Stream,
    consumer: HeapCons<f32>,
    channels: usize,
    resampler: StreamingResampler,
    closed: Arc<AtomicBool>,
    leftover: Vec<f32>,
}

impl MicCapture {
    /// Start capturing from the system default input device, emitting 16 kHz mono chunks.
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| Error::Audio("no default microphone found".into()))?;

        let config = device
            .default_input_config()
            .map_err(|e| Error::Audio(format!("failed to query mic config: {e}")))?;

        let sample_rate = config.sample_rate().0;
        let channels = (config.channels() as usize).max(1);

        // ~4 seconds of raw interleaved hardware audio in a lock-free SPSC ring buffer.
        let rb_capacity = (sample_rate as usize) * channels * 4;
        let rb = HeapRb::<f32>::new(rb_capacity.max(16_384));
        let (producer, consumer) = rb.split();

        let closed = Arc::new(AtomicBool::new(false));
        let closed_cb = Arc::clone(&closed);
        let err_fn = move |err| {
            eprintln!("yappy: audio stream error: {err}");
            closed_cb.store(true, Ordering::SeqCst);
        };

        let stream_config: cpal::StreamConfig = config.clone().into();
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => build_stream::<f32>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::F64 => build_stream::<f64>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::I8 => build_stream::<i8>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::U8 => build_stream::<u8>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::I16 => build_stream::<i16>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::U16 => build_stream::<u16>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::I32 => build_stream::<i32>(&device, &stream_config, channels, producer, err_fn)?,
            cpal::SampleFormat::U32 => build_stream::<u32>(&device, &stream_config, channels, producer, err_fn)?,
            other => {
                return Err(Error::Audio(format!(
                    "unsupported microphone sample format: {other:?}"
                )));
            }
        };

        stream
            .play()
            .map_err(|e| Error::Audio(format!("failed to start mic stream: {e}")))?;

        Ok(Self {
            _stream: stream,
            consumer,
            channels,
            resampler: StreamingResampler::new(sample_rate, TARGET_SAMPLE_RATE),
            closed,
            leftover: Vec::new(),
        })
    }

    /// Wait up to `timeout` for the next 16 kHz mono PCM chunk.
    pub fn recv_timeout(&mut self, timeout: Duration) -> CaptureEvent {
        let deadline = Instant::now() + timeout;

        loop {
            let available = self.consumer.occupied_len();
            if available >= self.channels {
                let mut raw = std::mem::take(&mut self.leftover);
                let prev_len = raw.len();
                raw.resize(prev_len + available, 0.0);
                let read = self.consumer.pop_slice(&mut raw[prev_len..]);
                raw.truncate(prev_len + read);

                let usable = (raw.len() / self.channels) * self.channels;
                if usable < raw.len() {
                    self.leftover.extend_from_slice(&raw[usable..]);
                    raw.truncate(usable);
                }

                let mono = downmix_to_mono(&raw, self.channels);
                let resampled = self.resampler.process(&mono);
                if !resampled.is_empty() {
                    return CaptureEvent::Chunk(resampled);
                }
            }

            if self.closed.load(Ordering::SeqCst) {
                return CaptureEvent::Closed;
            }
            if Instant::now() >= deadline {
                return CaptureEvent::Timeout;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    mut producer: HeapProd<f32>,
    err_fn: impl FnMut(cpal::StreamError) + Send + 'static,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + cpal::Sample,
    f32: cpal::FromSample<T>,
{
    let channels = channels.max(1);
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                // Only push complete interleaved frames so ring-buffer overflow
                // can never shift multi-channel alignment.
                let vacant_frames = producer.vacant_len() / channels;
                let max_samples = (vacant_frames * channels).min((data.len() / channels) * channels);
                for &sample in &data[..max_samples] {
                    let s = cpal::Sample::to_sample::<f32>(sample);
                    if producer.try_push(s).is_err() {
                        break;
                    }
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| Error::Audio(format!("failed to build mic stream: {e}")))?;

    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_averages_stereo_channels() {
        let stereo = vec![1.0, -1.0, 0.5, 0.5, 0.2, 0.8];
        let mono = downmix_to_mono(&stereo, 2);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.0).abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
        assert!((mono[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn resample_edge_cases() {
        assert!(resample_linear(&[], 48_000, 16_000).is_empty());
        assert!(resample_linear(&[0.5], 0, 16_000).is_empty());
        assert!(resample_linear(&[0.5], 48_000, 0).is_empty());
        assert_eq!(resample_linear(&[0.25], 48_000, 16_000), vec![0.25]);

        // Upsampling 8 kHz -> 16 kHz doubles length
        let up = resample_linear(&[0.0, 1.0, 0.0, -1.0], 8_000, 16_000);
        assert_eq!(up.len(), 8);

        // Non-integer ratio 44.1 kHz -> 16 kHz
        let input = vec![0.25f32; 44_100];
        let out = resample_linear(&input, 44_100, 16_000);
        assert_eq!(out.len(), 16_000);
    }

    #[test]
    fn streaming_resampler_preserves_phase_across_chunks_44100_to_16000() {
        // 1 second of 440 Hz sine at 44.1 kHz fed in small irregular chunks.
        let total_in = 44_100usize;
        let full: Vec<f32> = (0..total_in)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin())
            .collect();

        let mut resampler = StreamingResampler::new(44_100, 16_000);
        let mut streamed = Vec::new();
        for chunk in full.chunks(512) {
            streamed.extend(resampler.process(chunk));
        }

        // Should be within 2 samples of 16,000 samples (no drift).
        assert!((streamed.len() as isize - 16_000).abs() <= 2);
        // Comparing against a single-shot StreamingResampler verifies zero chunk-boundary drift.
        let mut single_shot = StreamingResampler::new(44_100, 16_000);
        let batch = single_shot.process(&full);
        let max_diff = streamed
            .iter()
            .zip(batch.iter())
            .take(15_900)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max phase diff was {max_diff}");
    }

    #[test]
    fn load_wav_roundtrip_16bit_stereo_and_i16_min_clamped() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("test.wav");

        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 32_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        for _ in 0..1600 {
            writer.write_sample(16384i16).unwrap();
            writer.write_sample(16384i16).unwrap();
        }
        for _ in 0..1600 {
            writer.write_sample(i16::MIN).unwrap();
            writer.write_sample(i16::MIN).unwrap();
        }
        writer.finalize().unwrap();

        let samples = load_wav_16k(&wav_path).unwrap();
        assert_eq!(samples.len(), 1600);
        assert!((samples[0] - 0.5).abs() < 1e-3);
        assert!(samples.iter().all(|&s| (-1.0..=1.0).contains(&s)));
    }

    #[test]
    fn load_wav_f32_sanitizes_nan_and_8bit_works() {
        let dir = tempfile::tempdir().unwrap();

        let f32_path = dir.path().join("f32.wav");
        let spec_f32 = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&f32_path, spec_f32).unwrap();
        w.write_sample(f32::NAN).unwrap();
        w.write_sample(2.5f32).unwrap();
        w.finalize().unwrap();
        let out = load_wav_16k(&f32_path).unwrap();
        assert_eq!(out, vec![0.0, 1.0]);

        let i8_path = dir.path().join("i8.wav");
        let spec_i8 = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 8,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w8 = hound::WavWriter::create(&i8_path, spec_i8).unwrap();
        w8.write_sample(64i8).unwrap();
        w8.finalize().unwrap();
        let out8 = load_wav_16k(&i8_path).unwrap();
        assert!((out8[0] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn load_audio_16k_bounded_rejects_oversized_duration() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("long.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&wav_path, spec).unwrap();
        for _ in 0..32_000 {
            w.write_sample(0i16).unwrap();
        }
        w.finalize().unwrap();

        assert!(load_audio_16k_bounded(&wav_path, 32_000).is_ok());
        let err = load_audio_16k_bounded(&wav_path, 16_000).unwrap_err();
        assert!(matches!(err, Error::AudioTooLong { max_seconds: 1 }));
    }

    #[test]
    fn load_audio_rejects_absurd_wav_channel_count_without_oom() {
        let dir = tempfile::tempdir().unwrap();
        let wav_path = dir.path().join("many_channels.wav");
        let spec = hound::WavSpec {
            channels: 1024,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        writer.finalize().unwrap();

        let err = load_audio_16k_bounded(&wav_path, 16_000).unwrap_err();
        assert!(matches!(err, Error::Audio(_)), "unexpected err: {err:?}");
    }
}
