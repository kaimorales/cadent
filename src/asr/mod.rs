pub mod apple;
pub mod coreml_nemotron;
pub mod eou;
pub mod nemotron;
pub mod parakeet;

use crate::config::{AsrConfig, resolve_model_path};
use anyhow::Result;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct AsrOutput {
    pub text: String,
    pub finalize_ms: f64,
    pub engine: String,
    pub silent: bool,
}

pub trait AsrBackend: Send {
    fn name(&self) -> &'static str;
    fn start_session(&mut self, context_hints: &[String], await_context: bool) -> Result<()>;
    fn apply_context(&mut self, context_hints: &[String]);
    fn push_audio(&mut self, samples_16k: &[f32]);
    /// Live partial transcript accumulated while speaking (for streaming sentence-pipelined LLM).
    fn current_partial(&self) -> Option<String> {
        None
    }
    /// Benchmark/test helper: wait for async clauses dispatched during simulated speech
    /// to complete before timing `finish_session()` (no-op for synchronous engines).
    fn wait_background_work(&mut self) {}
    fn finish_session(&mut self) -> Result<AsrOutput>;
    fn cancel_session(&mut self);
    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        context_hints: &[String],
    ) -> Result<AsrOutput>;
}

static ORT_ENV: OnceLock<parakeet_rs::ort::environment::Environment> = OnceLock::new();

pub fn shared_ort_env() -> Result<parakeet_rs::ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = parakeet_rs::ort::init()
        .with_name("cadent")
        .build()
        .map_err(|e| anyhow::anyhow!("ORT init failed: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(env)
}

pub fn build_asr_backend(cfg: &AsrConfig, sample_rate: u32) -> Result<Box<dyn AsrBackend>> {
    match cfg.engine.to_lowercase().as_str() {
        "parakeet" | "parakeet-tdt" => {
            let dir = resolve_model_path(&cfg.parakeet_model_dir);
            let eng = parakeet::ParakeetTdtBackend::load(
                &dir,
                cfg.threads,
                cfg.vad_clause_streaming,
                cfg.vad_energy_threshold,
                cfg.vad_pause_ms,
            )?;
            Ok(Box::new(eng))
        }
        "nemotron-ane" | "coreml" | "ane" => {
            let dir = resolve_model_path(&cfg.coreml_nemotron_dir);
            if dir.exists() {
                let eng = coreml_nemotron::CoreMlNemotronBackend::load(&dir)?;
                Ok(Box::new(eng))
            } else {
                let onnx_dir = resolve_model_path(&cfg.nemotron_model_dir);
                tracing::warn!(
                    "CoreML ANE model missing at {}; falling back to ONNX Nemotron at {}",
                    dir.display(),
                    onnx_dir.display()
                );
                let eng =
                    nemotron::NemotronStreamingBackend::load(&onnx_dir, cfg.threads, &cfg.locale)?;
                Ok(Box::new(eng))
            }
        }
        "nemotron" | "nemotron-streaming" => {
            let dir = resolve_model_path(&cfg.nemotron_model_dir);
            let eng = nemotron::NemotronStreamingBackend::load(&dir, cfg.threads, &cfg.locale)?;
            Ok(Box::new(eng))
        }
        "parakeet-eou" | "eou" => {
            let dir = resolve_model_path(&cfg.eou_model_dir);
            let eng = eou::ParakeetEouBackend::load(&dir, cfg.threads)?;
            Ok(Box::new(eng))
        }
        "apple" => {
            let eng = apple::AppleSpeechBackend::new(&cfg.locale, sample_rate)?;
            Ok(Box::new(eng))
        }
        other => anyhow::bail!(
            "unknown ASR engine '{other}' (expected nemotron-ane, nemotron, parakeet, parakeet-eou, apple)"
        ),
    }
}
