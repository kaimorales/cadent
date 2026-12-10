//! NVIDIA Parakeet Realtime EOU 120M cache-aware streaming ASR backend (via parakeet-rs).
//!
//! 120M parameters (~483 MB on disk), 160ms streaming chunks (2560 samples @ 16kHz).
//! Processes every 160ms frame incrementally while the user speaks, keeping a persistent
//! FastConformer encoder cache + RNNT LSTM state so release-to-text only flushes the final
//! ~160-320ms tail.

use crate::asr::{AsrBackend, AsrOutput, shared_ort_env};
use anyhow::Result;
use parakeet_rs::{ExecutionConfig, ExecutionProvider, ParakeetEOU, ParakeetEOUHandle};
use std::path::Path;
use std::time::Instant;
use tracing::{info, warn};

const CHUNK_SAMPLES: usize = 2560; // 160ms @ 16kHz

pub struct ParakeetEouBackend {
    handle: ParakeetEOUHandle,
    stream: ParakeetEOU,
    pending: Vec<f32>,
    transcript: String,
    total_samples: usize,
}

impl ParakeetEouBackend {
    pub fn load(model_dir: &Path, threads: usize) -> Result<Self> {
        if !model_dir.exists() {
            anyhow::bail!("Parakeet EOU model directory not found: {}", model_dir.display());
        }
        let t0 = Instant::now();
        let env = shared_ort_env()?;
        let exec = ExecutionConfig::new()
            .with_environment(env)
            .with_execution_provider(ExecutionProvider::Cpu)
            .with_intra_threads(threads.max(1))
            .with_inter_threads(1);

        let handle = ParakeetEOUHandle::from_pretrained(model_dir, Some(exec))
            .map_err(|e| anyhow::anyhow!("loading ParakeetEOU from {}: {e}", model_dir.display()))?;

        // Warm up ONNX threadpool & encoder/decoder sessions
        let mut warm = ParakeetEOU::from_shared(&handle);
        let _ = warm.transcribe(&vec![0.0f32; 16000], false);
        let _ = warm.transcribe(&vec![0.0f32; CHUNK_SAMPLES], false);

        info!(
            "Parakeet EOU 120M loaded & warmed in {:.0}ms (threads={})",
            t0.elapsed().as_secs_f64() * 1000.0,
            threads
        );

        let stream = ParakeetEOU::from_shared(&handle);
        Ok(Self {
            handle,
            stream,
            pending: Vec::with_capacity(CHUNK_SAMPLES * 2),
            transcript: String::with_capacity(256),
            total_samples: 0,
        })
    }

    fn feed_chunk(&mut self, chunk: &[f32]) {
        match self.stream.transcribe(chunk, false) {
            Ok(piece) => {
                if !piece.is_empty() {
                    self.transcript.push_str(&piece);
                }
            }
            Err(e) => warn!("ParakeetEOU chunk error: {e}"),
        }
    }

    fn clean_transcript(raw: &str) -> String {
        raw.replace('\u{2581}', " ")
            .replace("[EOU]", "")
            .replace("<EOU>", "")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl AsrBackend for ParakeetEouBackend {
    fn name(&self) -> &'static str {
        "parakeet-eou"
    }

    fn start_session(&mut self, _context_hints: &[String], _await_context: bool) -> Result<()> {
        self.stream = ParakeetEOU::from_shared(&self.handle);
        self.pending.clear();
        self.transcript.clear();
        self.total_samples = 0;
        // Pre-seed the 1.0s minimum rolling mel context with silence so the very first spoken
        // 160ms chunk gets full pre-encode left context immediately.
        let _ = self.stream.transcribe(&vec![0.0f32; 16000], false);
        Ok(())
    }

    fn apply_context(&mut self, _context_hints: &[String]) {}

    fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        self.total_samples += samples_16k.len();
        self.pending.extend_from_slice(samples_16k);
        while self.pending.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK_SAMPLES).collect();
            self.feed_chunk(&chunk);
        }
    }

    fn current_partial(&self) -> Option<String> {
        if self.transcript.is_empty() {
            None
        } else {
            Some(Self::clean_transcript(&self.transcript))
        }
    }

    fn finish_session(&mut self) -> Result<AsrOutput> {
        let t0 = Instant::now();
        if self.total_samples < 1600 {
            self.pending.clear();
            self.transcript.clear();
            return Ok(AsrOutput {
                text: String::new(),
                finalize_ms: t0.elapsed().as_secs_f64() * 1000.0,
                engine: "parakeet-eou".into(),
                silent: true,
            });
        }

        // Flush partial tail padded to 160ms + 2 trailing 160ms silence chunks so the
        // streaming Conformer emits any buffered final syllables.
        if !self.pending.is_empty() {
            let mut last = std::mem::take(&mut self.pending);
            last.resize(CHUNK_SAMPLES, 0.0);
            self.feed_chunk(&last);
        }
        let silence = [0.0f32; CHUNK_SAMPLES];
        self.feed_chunk(&silence);
        self.feed_chunk(&silence);

        let text = Self::clean_transcript(&self.transcript);
        let finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.transcript.clear();

        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms,
            engine: "parakeet-eou".into(),
        })
    }

    fn cancel_session(&mut self) {
        self.pending.clear();
        self.transcript.clear();
        self.total_samples = 0;
    }

    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        context_hints: &[String],
    ) -> Result<AsrOutput> {
        let t0 = Instant::now();
        self.start_session(context_hints, false)?;
        for chunk in samples_16k.chunks(CHUNK_SAMPLES) {
            self.push_audio(chunk);
        }
        let mut out = self.finish_session()?;
        out.finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }
}
