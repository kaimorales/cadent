//! Native Apple Neural Engine (ANE) Streaming ASR backend:
//! NVIDIA Nemotron Speech Streaming 0.6B CoreML INT8 (160ms chunks).
//!
//! Runs strictly on CPU+ANE (`MLComputeUnitsCPUAndNeuralEngine`) via pure Objective-C
//! `CoreML.framework` + Accelerate `vDSP` O(1) incremental Mel STFT — zero Swift,
//! zero ONNX Runtime, and 0% Metal GPU contention so the Metal GPU stays 100% free
//! for concurrent speculative LLM execution!

use crate::asr::{AsrBackend, AsrOutput};
use crate::ffi::{
    FFCoreMLNemotron, ff_coreml_nemotron_create, ff_coreml_nemotron_destroy,
    ff_coreml_nemotron_finish, ff_coreml_nemotron_get_partial, ff_coreml_nemotron_push_pcm,
    ff_coreml_nemotron_reset, ff_coreml_nemotron_set_context, take_c_string, to_cstring,
};
use anyhow::Result;
use std::path::Path;
use std::time::Instant;
use tracing::info;

pub struct CoreMlNemotronBackend {
    ptr: *mut FFCoreMLNemotron,
}

unsafe impl Send for CoreMlNemotronBackend {}

impl CoreMlNemotronBackend {
    pub fn load(model_dir: &Path) -> Result<Self> {
        if !model_dir.exists() {
            anyhow::bail!("CoreML Nemotron directory not found: {}", model_dir.display());
        }
        let t0 = Instant::now();
        let cdir = to_cstring(&model_dir.to_string_lossy());
        let ptr = unsafe { ff_coreml_nemotron_create(cdir.as_ptr()) };
        if ptr.is_null() {
            anyhow::bail!("failed to load CoreML ANE Nemotron from {}", model_dir.display());
        }
        info!(
            "CoreML ANE Nemotron 0.6B INT8 (160ms) loaded & warmed in {:.0}ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(Self { ptr })
    }
}

impl AsrBackend for CoreMlNemotronBackend {
    fn name(&self) -> &'static str {
        "nemotron-ane"
    }

    fn start_session(&mut self, context_hints: &[String], _await_context: bool) -> Result<()> {
        unsafe { ff_coreml_nemotron_reset(self.ptr) };
        if context_hints.is_empty() {
            unsafe { ff_coreml_nemotron_set_context(self.ptr, std::ptr::null(), 0) };
        } else {
            self.apply_context(context_hints);
        }
        Ok(())
    }

    fn apply_context(&mut self, context_hints: &[String]) {
        if context_hints.is_empty() {
            return;
        }
        let cstrs: Vec<std::ffi::CString> = context_hints
            .iter()
            .take(64)
            .map(|s| to_cstring(s))
            .collect();
        let ptrs: Vec<*const std::os::raw::c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
        unsafe {
            ff_coreml_nemotron_set_context(self.ptr, ptrs.as_ptr(), ptrs.len() as i32);
        }
    }

    fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        unsafe {
            ff_coreml_nemotron_push_pcm(self.ptr, samples_16k.as_ptr(), samples_16k.len() as i32)
        };
    }

    fn current_partial(&self) -> Option<String> {
        unsafe { take_c_string(ff_coreml_nemotron_get_partial(self.ptr)) }
    }

    fn finish_session(&mut self) -> Result<AsrOutput> {
        let mut fin_ms = 0.0f64;
        let text = unsafe { take_c_string(ff_coreml_nemotron_finish(self.ptr, &mut fin_ms)) }
            .unwrap_or_default();
        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms: fin_ms,
            engine: "nemotron-ane".into(),
        })
    }

    fn cancel_session(&mut self) {
        unsafe { ff_coreml_nemotron_reset(self.ptr) };
    }

    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        context_hints: &[String],
    ) -> Result<AsrOutput> {
        let t0 = Instant::now();
        self.start_session(context_hints, false)?;
        for chunk in samples_16k.chunks(2560) {
            self.push_audio(chunk);
        }
        let mut out = self.finish_session()?;
        out.finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }
}

impl Drop for CoreMlNemotronBackend {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ff_coreml_nemotron_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
