//! NVIDIA Nemotron 0.6B Cache-Aware Streaming ASR backend (via parakeet-rs).
//!
//! Processes 560ms audio chunks incrementally with persistent FastConformer encoder & RNNT
//! LSTM caches *while the user speaks*, so release-to-text only pays for flushing the final
//! partial chunk (~20–60 ms even on a 60-second dictation!).

use crate::asr::{AsrBackend, AsrOutput, shared_ort_env};
use anyhow::Result;
use parakeet_rs::{ExecutionConfig, ExecutionProvider, Nemotron, NemotronMode};
use std::path::Path;
use std::time::Instant;
use tracing::{info, warn};

pub struct NemotronStreamingBackend {
    nemotron: Nemotron,
    chunk_samples: usize,
    total_samples: usize,
}

impl NemotronStreamingBackend {
    pub fn load(model_dir: &Path, threads: usize, locale: &str) -> Result<Self> {
        if !model_dir.exists() {
            anyhow::bail!("Nemotron model directory not found: {}", model_dir.display());
        }
        let t0 = Instant::now();
        let env = shared_ort_env()?;
        let exec = ExecutionConfig::new()
            .with_environment(env)
            .with_execution_provider(ExecutionProvider::Cpu)
            .with_intra_threads(threads.max(1))
            .with_inter_threads(1);

        let mut nemotron = Nemotron::from_pretrained(model_dir, Some(exec))
            .map_err(|e| anyhow::anyhow!("loading Nemotron from {}: {e}", model_dir.display()))?;

        if nemotron.mode() == NemotronMode::Multilingual {
            let lang = if locale.is_empty() { "en-US" } else { locale };
            if let Err(e) = nemotron.set_target_lang(lang) {
                warn!("Nemotron target lang '{lang}' rejected ({e}), using en-US");
                let _ = nemotron.set_target_lang("en-US");
            }
        }
        let chunk_samples = nemotron.chunk_samples();
        // Warm up encoder/decoder ONNX sessions with one silent chunk
        let _ = nemotron.transcribe_chunk(&vec![0.0f32; chunk_samples]);
        nemotron.reset();

        info!(
            "Nemotron streaming ({:?}) loaded & warmed in {:.0}ms (chunk={} samples / {:.0}ms, threads={})",
            nemotron.mode(),
            t0.elapsed().as_secs_f64() * 1000.0,
            chunk_samples,
            chunk_samples as f64 / 16.0,
            threads
        );

        Ok(Self {
            nemotron,
            chunk_samples,
            total_samples: 0,
        })
    }
}

impl AsrBackend for NemotronStreamingBackend {
    fn name(&self) -> &'static str {
        "nemotron"
    }

    fn start_session(&mut self, _context_hints: &[String], _await_context: bool) -> Result<()> {
        self.nemotron.reset();
        self.total_samples = 0;
        Ok(())
    }

    fn apply_context(&mut self, _context_hints: &[String]) {}

    fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        self.total_samples += samples_16k.len();
        if let Err(e) = self.nemotron.transcribe_chunk(samples_16k) {
            warn!("Nemotron stream chunk error: {e}");
        }
    }

    fn current_partial(&self) -> Option<String> {
        let t = self.nemotron.get_transcript();
        if t.is_empty() { None } else { Some(t) }
    }

    fn finish_session(&mut self) -> Result<AsrOutput> {
        let t0 = Instant::now();
        if self.total_samples < 1600 {
            self.nemotron.reset();
            return Ok(AsrOutput {
                text: String::new(),
                finalize_ms: t0.elapsed().as_secs_f64() * 1000.0,
                engine: "nemotron".into(),
                silent: true,
            });
        }
        // Flush any remaining <560ms tail inside Nemotron's internal buffer with one silent chunk
        let pad = vec![0.0f32; self.chunk_samples];
        let _ = self.nemotron.transcribe_chunk(&pad);
        let text = self.nemotron.get_transcript().trim().to_string();
        let finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.nemotron.reset();

        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms,
            engine: "nemotron".into(),
        })
    }

    fn cancel_session(&mut self) {
        self.nemotron.reset();
        self.total_samples = 0;
    }

    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        _context_hints: &[String],
    ) -> Result<AsrOutput> {
        let t0 = Instant::now();
        let text = self
            .nemotron
            .transcribe_audio(samples_16k)
            .map_err(|e| anyhow::anyhow!("Nemotron batch transcribe failed: {e}"))?
            .trim()
            .to_string();
        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms: t0.elapsed().as_secs_f64() * 1000.0,
            engine: "nemotron".into(),
        })
    }
}
