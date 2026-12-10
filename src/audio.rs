//! Lock-free CoreAudio microphone capture with warm-mic pre-roll & fast 16kHz resampling.
//!
//! The CoreAudio RT callback NEVER allocates and NEVER acquires a mutex:
//! it mixes to mono f32, pushes into a lock-free SPSC ring buffer, and updates
//! the pill's atomic RMS level directly.

use crate::config::AudioConfig;
use crate::ffi::ff_overlay_push_level;
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    match host.input_devices() {
        Ok(devs) => devs.filter_map(|d| d.name().ok()).collect(),
        Err(_) => vec![],
    }
}

fn pick_device(name_substr: &str) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if !name_substr.trim().is_empty() {
        let needle = name_substr.trim().to_lowercase();
        if let Ok(devs) = host.input_devices() {
            for dev in devs {
                if let Ok(n) = dev.name() {
                    if n.to_lowercase().contains(&needle) {
                        info!("audio input device: {n}");
                        return Ok(dev);
                    }
                }
            }
        }
        warn!("audio device '{name_substr}' not found; falling back to system default");
    }
    host.default_input_device()
        .context("no default CoreAudio input device")
}

/// Fast streaming resampler from hardware rate (e.g. 48kHz / 44.1kHz / 24kHz) -> 16kHz mono f32.
/// For the common 48kHz -> 16kHz case, uses an exact 3:1 anti-aliased boxcar average (zero drift).
pub struct Resampler {
    in_rate: u32,
    out_rate: u32,
    frac: f64,
    prev: f32,
    rem: Vec<f32>,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate,
            out_rate,
            frac: 0.0,
            prev: 0.0,
            rem: Vec::with_capacity(8),
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if self.in_rate == self.out_rate {
            out.extend_from_slice(input);
            return;
        }
        // Fast exact integer decimation (48kHz -> 16kHz = 3, 32kHz -> 16kHz = 2, 96kHz -> 16kHz = 6)
        if self.in_rate > self.out_rate && self.in_rate % self.out_rate == 0 {
            let factor = (self.in_rate / self.out_rate) as usize;
            self.rem.extend_from_slice(input);
            let complete = (self.rem.len() / factor) * factor;
            out.reserve(complete / factor);
            let inv = 1.0f32 / (factor as f32);
            for chunk in self.rem[..complete].chunks_exact(factor) {
                let sum: f32 = chunk.iter().sum();
                out.push(sum * inv);
            }
            let leftover = self.rem.len() - complete;
            if leftover > 0 {
                self.rem.copy_within(complete.., 0);
            }
            self.rem.truncate(leftover);
            return;
        }

        // General linear resampler (e.g., 44.1kHz -> 16kHz)
        let ratio = (self.in_rate as f64) / (self.out_rate as f64);
        out.reserve(((input.len() as f64) / ratio) as usize + 2);
        let mut idx = self.frac;
        while idx < input.len() as f64 {
            let i0 = idx.floor() as isize;
            let t = (idx - (i0 as f64)) as f32;
            let s0 = if i0 < 0 { self.prev } else { input[i0 as usize] };
            let s1 = if (i0 + 1) as usize >= input.len() {
                s0
            } else {
                input[(i0 + 1) as usize]
            };
            out.push(s0 + (s1 - s0) * t);
            idx += ratio;
        }
        self.prev = *input.last().unwrap_or(&0.0);
        self.frac = idx - (input.len() as f64);
    }
}

/// Owned exclusively by the single-owner Engine thread!
pub struct AudioCapture {
    cfg: AudioConfig,
    stream: Option<cpal::Stream>,
    cons: Option<HeapCons<f32>>,
    resampler: Option<Resampler>,
    hw_rate: u32,
    active_flag: Arc<AtomicBool>,
    recording: bool,
    preroll: VecDeque<f32>,
    preroll_max: usize,
    last_stop_at: Option<Instant>,
    scratch_hw: Vec<f32>,
    scratch_16k: Vec<f32>,
}

impl AudioCapture {
    pub fn new(cfg: AudioConfig) -> Self {
        let preroll_max = (TARGET_SAMPLE_RATE as usize * cfg.preroll_ms as usize) / 1000;
        Self {
            cfg,
            stream: None,
            cons: None,
            resampler: None,
            hw_rate: TARGET_SAMPLE_RATE,
            active_flag: Arc::new(AtomicBool::new(false)),
            recording: false,
            preroll: VecDeque::with_capacity(preroll_max + 2048),
            preroll_max,
            last_stop_at: None,
            scratch_hw: Vec::with_capacity(4096),
            scratch_16k: Vec::with_capacity(2048),
        }
    }

    pub fn update_config(&mut self, cfg: AudioConfig) {
        let device_changed = self.cfg.device_name != cfg.device_name;
        self.cfg = cfg;
        self.preroll_max = (TARGET_SAMPLE_RATE as usize * self.cfg.preroll_ms as usize) / 1000;
        if device_changed {
            self.close_stream();
        }
    }

    fn ensure_stream(&mut self) -> Result<()> {
        if self.stream.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        let dev = pick_device(&self.cfg.device_name)?;
        let supported = dev
            .default_input_config()
            .context("reading default input stream config")?;
        let hw_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();

        // 2 seconds of lock-free ring buffer at hardware rate (never overflows between 15ms polls)
        let rb = HeapRb::<f32>::new((hw_rate as usize) * 2);
        let (mut prod, cons) = rb.split();
        let active_flag = Arc::clone(&self.active_flag);

        let err_fn = |err| warn!("CoreAudio stream error: {err}");

        let stream = match sample_format {
            cpal::SampleFormat::F32 => dev.build_input_stream(
                &config,
                move |data: &[f32], _| push_mono_f32(data, channels, &mut prod, &active_flag),
                err_fn,
                None,
            )?,
            cpal::SampleFormat::I16 => dev.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    push_mono_mapped(data, channels, |s| (s as f32) / 32768.0, &mut prod, &active_flag)
                },
                err_fn,
                None,
            )?,
            cpal::SampleFormat::U16 => dev.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    push_mono_mapped(
                        data,
                        channels,
                        |s| ((s as f32) / 32768.0) - 1.0,
                        &mut prod,
                        &active_flag,
                    )
                },
                err_fn,
                None,
            )?,
            other => anyhow::bail!("unsupported CoreAudio sample format: {other:?}"),
        };

        stream.play()?;
        info!(
            "CoreAudio opened in {:.1}ms ({}Hz x{} -> {}Hz)",
            t0.elapsed().as_secs_f64() * 1000.0,
            hw_rate,
            channels,
            TARGET_SAMPLE_RATE
        );
        self.stream = Some(stream);
        self.cons = Some(cons);
        self.hw_rate = hw_rate;
        self.resampler = Some(Resampler::new(hw_rate, TARGET_SAMPLE_RATE));
        Ok(())
    }

    /// Start capturing; returns any warm pre-roll samples immediately (0ms open when warm!).
    pub fn start_recording(&mut self) -> Result<Vec<f32>> {
        let was_warm = self.stream.is_some();
        self.ensure_stream()?;
        if was_warm {
            // Drain latest warm audio into preroll before switching to recording
            self.drain_into_preroll();
        } else {
            self.preroll.clear();
        }
        self.recording = true;
        self.active_flag.store(true, Ordering::Relaxed);
        let initial: Vec<f32> = self.preroll.drain(..).collect();
        Ok(initial)
    }

    /// Drain newly captured 16kHz f32 samples into `out`. Non-blocking.
    pub fn poll_samples(&mut self, out: &mut Vec<f32>) {
        self.drain_raw_to_16k();
        if self.recording {
            out.extend_from_slice(&self.scratch_16k);
        } else if self.stream.is_some() {
            for &s in &self.scratch_16k {
                self.preroll.push_back(s);
            }
            while self.preroll.len() > self.preroll_max {
                self.preroll.pop_front();
            }
        }
        self.scratch_16k.clear();
    }

    fn drain_into_preroll(&mut self) {
        self.drain_raw_to_16k();
        for &s in &self.scratch_16k {
            self.preroll.push_back(s);
        }
        while self.preroll.len() > self.preroll_max {
            self.preroll.pop_front();
        }
        self.scratch_16k.clear();
    }

    fn drain_raw_to_16k(&mut self) {
        self.scratch_hw.clear();
        self.scratch_16k.clear();
        if let Some(cons) = self.cons.as_mut() {
            let avail = cons.occupied_len();
            if avail == 0 {
                return;
            }
            let take = avail.min(16_384);
            self.scratch_hw.resize(take, 0.0);
            let n = cons.pop_slice(&mut self.scratch_hw);
            self.scratch_hw.truncate(n);
            if let Some(rs) = self.resampler.as_mut() {
                rs.process(&self.scratch_hw, &mut self.scratch_16k);
            }
        }
    }

    /// Stop recording WITHOUT closing CoreAudio (instant 0ms return; stays warm for `keep_warm_seconds`).
    pub fn stop_recording(&mut self, final_chunk: &mut Vec<f32>) {
        self.poll_samples(final_chunk);
        self.recording = false;
        self.active_flag.store(false, Ordering::Relaxed);
        self.last_stop_at = Some(Instant::now());
    }

    /// Close stream if idle past `keep_warm_seconds` so the orange macOS mic dot turns off.
    pub fn maybe_close_idle(&mut self) {
        if self.recording || self.stream.is_none() {
            return;
        }
        // Keep draining preroll so ring buffer stays fresh while warm
        self.drain_into_preroll();
        if let Some(stopped) = self.last_stop_at {
            if stopped.elapsed() >= Duration::from_secs_f64(self.cfg.keep_warm_seconds.max(0.0)) {
                debug!("closing warm mic stream after idle timeout");
                self.close_stream();
            }
        }
    }

    pub fn close_stream(&mut self) {
        self.recording = false;
        self.active_flag.store(false, Ordering::Relaxed);
        self.stream = None;
        self.cons = None;
        self.resampler = None;
        self.preroll.clear();
        self.last_stop_at = None;
    }
}

#[inline]
fn push_mono_f32(
    data: &[f32],
    channels: usize,
    prod: &mut HeapProd<f32>,
    active: &AtomicBool,
) {
    let mut sum_sq = 0.0f32;
    let mut n = 0usize;
    if channels == 1 {
        let _ = prod.push_slice(data);
        for &s in data {
            sum_sq += s * s;
        }
        n = data.len();
    } else {
        let inv = 1.0f32 / (channels as f32);
        for frame in data.chunks_exact(channels) {
            let m: f32 = frame.iter().sum::<f32>() * inv;
            let _ = prod.try_push(m);
            sum_sq += m * m;
            n += 1;
        }
    }
    if n > 0 && active.load(Ordering::Relaxed) {
        let rms = (sum_sq / (n as f32)).sqrt();
        unsafe { ff_overlay_push_level((rms * 7.5).min(1.0)) };
    }
}

#[inline]
fn push_mono_mapped<T: Copy>(
    data: &[T],
    channels: usize,
    to_f32: impl Fn(T) -> f32,
    prod: &mut HeapProd<f32>,
    active: &AtomicBool,
) {
    let mut sum_sq = 0.0f32;
    let mut n = 0usize;
    let inv = 1.0f32 / (channels as f32);
    for frame in data.chunks_exact(channels) {
        let mut sum = 0.0f32;
        for &s in frame {
            sum += to_f32(s);
        }
        let m = sum * inv;
        let _ = prod.try_push(m);
        sum_sq += m * m;
        n += 1;
    }
    if n > 0 && active.load(Ordering::Relaxed) {
        let rms = (sum_sq / (n as f32)).sqrt();
        unsafe { ff_overlay_push_level((rms * 7.5).min(1.0)) };
    }
}

/// Read a WAV file as 16kHz mono f32 samples (resamples automatically if needed).
pub fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("opening wav {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().filter_map(|s| s.ok()).collect(),
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .filter_map(|s| s.ok())
                .map(|s| (s as f32) / max)
                .collect()
        }
    };
    let mono: Vec<f32> = if channels <= 1 {
        raw
    } else {
        let inv = 1.0 / (channels as f32);
        raw.chunks_exact(channels)
            .map(|c| c.iter().sum::<f32>() * inv)
            .collect()
    };
    if spec.sample_rate == TARGET_SAMPLE_RATE {
        return Ok(mono);
    }
    let mut rs = Resampler::new(spec.sample_rate, TARGET_SAMPLE_RATE);
    let mut out = Vec::new();
    rs.process(&mono, &mut out);
    Ok(out)
}

/// Simple ultra-fast energy VAD used for clause-level background chunking.
pub struct ClauseVad {
    energy_threshold: f32,
    pause_samples: usize,
    min_speech_samples: usize,
    heard_speech: bool,
    speech_samples: usize,
    silence_samples: usize,
}

impl ClauseVad {
    pub fn new(energy_threshold: f32, pause_ms: u32) -> Self {
        Self {
            energy_threshold,
            pause_samples: (TARGET_SAMPLE_RATE as usize * pause_ms as usize) / 1000,
            min_speech_samples: (TARGET_SAMPLE_RATE as usize * 900) / 1000, // >= 0.9s before splitting a clause
            heard_speech: false,
            speech_samples: 0,
            silence_samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.heard_speech = false;
        self.speech_samples = 0;
        self.silence_samples = 0;
    }

    /// Feed a new chunk of 16kHz audio. Returns true if a natural clause pause was just reached.
    pub fn push_and_check_pause(&mut self, samples: &[f32]) -> bool {
        if samples.is_empty() {
            return false;
        }
        // Check in 20ms (320-sample) frames
        let mut boundary = false;
        for frame in samples.chunks(320) {
            let sum_sq: f32 = frame.iter().map(|s| s * s).sum();
            let rms = (sum_sq / (frame.len() as f32)).sqrt();
            if rms >= self.energy_threshold {
                self.heard_speech = true;
                self.speech_samples += frame.len();
                self.silence_samples = 0;
            } else if self.heard_speech {
                self.silence_samples += frame.len();
                if self.speech_samples >= self.min_speech_samples
                    && self.silence_samples >= self.pause_samples
                {
                    boundary = true;
                    self.heard_speech = false;
                    self.speech_samples = 0;
                    self.silence_samples = 0;
                }
            }
        }
        boundary
    }
}
