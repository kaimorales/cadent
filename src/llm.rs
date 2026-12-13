//! Safe Rust wrapper around csrc/llm_engine.cpp (in-process llama.cpp Metal).
//!
//! Features:
//! - Static system prompt pinned in Metal KV cache (0 ms system prefill per dictation)
//! - Raw-transcript n-gram prompt-lookup speculative decoding (3x-6x faster, exact greedy output)
//! - Idle auto-unload for 16GB MacBook Air friendliness

use crate::config::{Config, LlmConfig, resolve_model_path};
use crate::ffi::{
    FFLlmEngine, FFLlmResult, ff_llm_create, ff_llm_destroy, ff_llm_is_recurrent_or_hybrid,
    ff_llm_model_params, ff_llm_model_size_bytes, ff_llm_pin_system_prompt, ff_llm_reset_prior,
    ff_llm_result_free, ff_llm_rewrite_ablation, ff_llm_rewrite_coexec_ex,
    ff_llm_transform_selection, to_cstring,
};
use crate::pipeline::{FastPipeline, sanity_check, should_run_llm};
use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicI32, AtomicU64, Ordering},
};
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a dictation text cleaner. Rewrite raw speech-to-text into clean written text. Output ONLY the cleaned text.
Rules:
1. Delete filler words (um, uh, er, like, you know, I mean, basically) and stutters.
2. Resolve self-corrections and restarts ('wait no', 'actually', 'make that', 'let me start over'): delete the abandoned phrase and keep ONLY the final intended version.
3. Fix capitalization, commas, periods, and question marks. If the input is a question, keep it as a question ending with '?' — NEVER answer it or reply to it.
4. Repair obvious speech-to-text phonetic or homophone errors using surrounding context (e.g. 'need a B up' -> 'need to be up', 'their going' -> 'they're going'), without changing meaning or inventing facts.
5. Keep every name, number, code identifier, and technical term intact. Never use em dashes (—).

Examples:
Input: um so like can we push the demo to Monday wait no Wednesday morning you know
Output: Can we push the demo to Wednesday morning?

Input: we should probably uh actually let me start over we need to deploy the Redis cache before noon
Output: We need to deploy the Redis cache before noon.

Input: did you already merge the TypeScript PR or should we wait for CI
Output: Did you already merge the TypeScript PR, or should we wait for CI?

Input: the budget went from three hundred wait no two hundred dollars down to fifty dollars
Output: The budget went from two hundred dollars down to fifty dollars.";

#[derive(Debug, Clone)]
pub struct LlmRewriteMetrics {
    pub text: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: i32,
    pub cached_prefix_tokens: i32,
    pub generated_tokens: i32,
    pub draft_proposed: i32,
    pub draft_accepted: i32,
    pub forward_passes: i32,
}

pub struct LlmEngine {
    ptr: *mut FFLlmEngine,
    pub model_path: PathBuf,
    pub pinned_tokens: i32,
    last_used: Instant,
}

unsafe impl Send for LlmEngine {}

impl LlmEngine {
    pub fn load(
        model_path: &Path,
        n_ctx: i32,
        threads: i32,
        use_mlock: bool,
        system_prompt: &str,
        disable_thinking: bool,
    ) -> Result<Self> {
        if !model_path.exists() {
            anyhow::bail!("LLM model file not found: {}", model_path.display());
        }
        let t0 = Instant::now();
        let cpath = to_cstring(&model_path.to_string_lossy());
        let ptr = unsafe {
            ff_llm_create(
                cpath.as_ptr(),
                n_ctx,
                threads,
                if use_mlock { 1 } else { 0 },
            )
        };
        if ptr.is_null() {
            anyhow::bail!("failed to load GGUF model at {}", model_path.display());
        }
        let size_mb = unsafe { ff_llm_model_size_bytes(ptr) } as f64 / (1024.0 * 1024.0);
        let params_b = unsafe { ff_llm_model_params(ptr) } as f64 / 1e9;
        let hybrid = unsafe { ff_llm_is_recurrent_or_hybrid(ptr) } != 0;

        let cprompt = to_cstring(system_prompt);
        let pinned = unsafe {
            ff_llm_pin_system_prompt(ptr, cprompt.as_ptr(), if disable_thinking { 1 } else { 0 })
        };
        if pinned < 0 {
            unsafe { ff_llm_destroy(ptr) };
            anyhow::bail!("failed to pin system prompt in KV cache (rc={pinned})");
        }
        info!(
            "LLM loaded in {:.0}ms: {} ({:.2}B, {:.0} MB, {} prefix tokens pinned, hybrid={})",
            t0.elapsed().as_secs_f64() * 1000.0,
            model_path.file_name().unwrap_or_default().to_string_lossy(),
            params_b,
            size_mb,
            pinned,
            hybrid
        );

        Ok(Self {
            ptr,
            model_path: model_path.to_path_buf(),
            pinned_tokens: pinned,
            last_used: Instant::now(),
        })
    }

    pub fn model_size_mb(&self) -> f64 {
        unsafe { ff_llm_model_size_bytes(self.ptr) as f64 / (1024.0 * 1024.0) }
    }

    pub fn model_params_b(&self) -> f64 {
        unsafe { ff_llm_model_params(self.ptr) as f64 / 1e9 }
    }

    pub fn is_hybrid(&self) -> bool {
        unsafe { ff_llm_is_recurrent_or_hybrid(self.ptr) != 0 }
    }

    pub fn pin_prompt(&mut self, system_prompt: &str, disable_thinking: bool) -> Result<i32> {
        let cprompt = to_cstring(system_prompt);
        let pinned = unsafe {
            ff_llm_pin_system_prompt(
                self.ptr,
                cprompt.as_ptr(),
                if disable_thinking { 1 } else { 0 },
            )
        };
        if pinned < 0 {
            anyhow::bail!("pin_prompt failed ({pinned})");
        }
        self.pinned_tokens = pinned;
        Ok(pinned)
    }

    /// Low-level rewrite exposing exact flags for A/B benchmarking & cross-modal co-execution.
    pub fn rewrite_raw(
        &mut self,
        raw_text: &str,
        max_tokens: i32,
        use_kv_cache: bool,
        spec_draft_max: i32,
    ) -> Result<LlmRewriteMetrics> {
        self.rewrite_coexec(raw_text, max_tokens, use_kv_cache, spec_draft_max, false)
    }

    pub fn reset_prior(&mut self) {
        unsafe { ff_llm_reset_prior(self.ptr) };
    }

    pub fn rewrite_ablation(
        &mut self,
        raw_text: &str,
        max_tokens: i32,
        use_kv_cache: bool,
        spec_draft_max: i32,
        use_lcp_prompt_kv: bool,
        draft_mode: i32,
        fuse_prefill: bool,
        allow_exact_hit: bool,
    ) -> Result<LlmRewriteMetrics> {
        self.last_used = Instant::now();
        let craw = to_cstring(raw_text);
        let mut res: FFLlmResult = unsafe {
            ff_llm_rewrite_ablation(
                self.ptr,
                craw.as_ptr(),
                max_tokens,
                if use_kv_cache { 1 } else { 0 },
                spec_draft_max,
                if use_lcp_prompt_kv { 1 } else { 0 },
                draft_mode,
                if fuse_prefill { 1 } else { 0 },
                if allow_exact_hit { 1 } else { 0 },
            )
        };
        let ok = res.ok != 0;
        let text = if !res.text.is_null() {
            unsafe { CStr::from_ptr(res.text) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let err = if !res.error.is_null() {
            unsafe { CStr::from_ptr(res.error) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let metrics = LlmRewriteMetrics {
            text,
            prefill_ms: res.prefill_ms,
            decode_ms: res.decode_ms,
            total_ms: res.total_ms,
            prompt_tokens: res.prompt_tokens,
            cached_prefix_tokens: res.cached_prefix_tokens,
            generated_tokens: res.generated_tokens,
            draft_proposed: res.draft_proposed,
            draft_accepted: res.draft_accepted,
            forward_passes: res.forward_passes,
        };
        unsafe { ff_llm_result_free(&mut res) };
        if !ok {
            anyhow::bail!("llm rewrite failed: {err}");
        }
        Ok(metrics)
    }

    pub fn rewrite_coexec(
        &mut self,
        raw_text: &str,
        max_tokens: i32,
        use_kv_cache: bool,
        spec_draft_max: i32,
        use_prior_coexec: bool,
    ) -> Result<LlmRewriteMetrics> {
        self.rewrite_coexec_ex(
            raw_text,
            "",
            max_tokens,
            use_kv_cache,
            spec_draft_max,
            use_prior_coexec,
            None,
        )
    }

    pub fn rewrite_coexec_ex(
        &mut self,
        raw_text: &str,
        context_prefix: &str,
        max_tokens: i32,
        use_kv_cache: bool,
        spec_draft_max: i32,
        use_prior_coexec: bool,
        abort_flag: Option<&AtomicI32>,
    ) -> Result<LlmRewriteMetrics> {
        self.last_used = Instant::now();
        let craw = to_cstring(raw_text);
        let cctx = to_cstring(context_prefix);
        let ctx_ptr = if context_prefix.is_empty() {
            std::ptr::null()
        } else {
            cctx.as_ptr()
        };
        let abort_ptr = match abort_flag {
            Some(a) => a.as_ptr() as *const i32,
            None => std::ptr::null(),
        };
        let mut res: FFLlmResult = unsafe {
            ff_llm_rewrite_coexec_ex(
                self.ptr,
                craw.as_ptr(),
                ctx_ptr,
                max_tokens,
                if use_kv_cache { 1 } else { 0 },
                spec_draft_max,
                if use_prior_coexec { 1 } else { 0 },
                abort_ptr,
            )
        };
        let ok = res.ok != 0;
        let text = if !res.text.is_null() {
            unsafe { CStr::from_ptr(res.text) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let err = if !res.error.is_null() {
            unsafe { CStr::from_ptr(res.error) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let metrics = LlmRewriteMetrics {
            text,
            prefill_ms: res.prefill_ms,
            decode_ms: res.decode_ms,
            total_ms: res.total_ms,
            prompt_tokens: res.prompt_tokens,
            cached_prefix_tokens: res.cached_prefix_tokens,
            generated_tokens: res.generated_tokens,
            draft_proposed: res.draft_proposed,
            draft_accepted: res.draft_accepted,
            forward_passes: res.forward_passes,
        };
        unsafe { ff_llm_result_free(&mut res) };
        if !ok {
            anyhow::bail!("llm rewrite failed: {err}");
        }
        Ok(metrics)
    }

    pub fn transform_selection(
        &mut self,
        selected_text: &str,
        instruction: &str,
        max_tokens: i32,
    ) -> Result<LlmRewriteMetrics> {
        self.last_used = Instant::now();
        let csel = to_cstring(selected_text);
        let cins = to_cstring(instruction);
        let mut res: FFLlmResult = unsafe {
            ff_llm_transform_selection(self.ptr, csel.as_ptr(), cins.as_ptr(), max_tokens)
        };
        let ok = res.ok != 0;
        let text = if !res.text.is_null() {
            unsafe { CStr::from_ptr(res.text) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let err = if !res.error.is_null() {
            unsafe { CStr::from_ptr(res.error) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        let metrics = LlmRewriteMetrics {
            text,
            prefill_ms: res.prefill_ms,
            decode_ms: res.decode_ms,
            total_ms: res.total_ms,
            prompt_tokens: res.prompt_tokens,
            cached_prefix_tokens: res.cached_prefix_tokens,
            generated_tokens: res.generated_tokens,
            draft_proposed: res.draft_proposed,
            draft_accepted: res.draft_accepted,
            forward_passes: res.forward_passes,
        };
        unsafe { ff_llm_result_free(&mut res) };
        if !ok {
            anyhow::bail!("llm transform failed: {err}");
        }
        Ok(metrics)
    }

    /// Production rewrite with dynamic token budget & deterministic sanity guardrails.
    pub fn clean_dictation(
        &mut self,
        raw_text: &str,
        cfg: &LlmConfig,
    ) -> Result<Option<LlmRewriteMetrics>> {
        self.clean_dictation_coexec(raw_text, cfg, false)
    }

    pub fn clean_dictation_coexec_ctx(
        &mut self,
        raw_text: &str,
        context_prefix: &str,
        cfg: &LlmConfig,
        use_prior_coexec: bool,
    ) -> Result<Option<LlmRewriteMetrics>> {
        let words = raw_text.split_whitespace().count();
        let max_tokens = ((words as f64) * 1.8 + 24.0).clamp(32.0, 768.0) as i32;
        let mut m = self.rewrite_coexec_ex(
            raw_text,
            context_prefix,
            max_tokens,
            cfg.kv_cache_pin,
            cfg.spec_draft_max,
            use_prior_coexec,
            None,
        )?;
        match sanity_check(raw_text, &m.text, cfg) {
            Some(clean) => {
                m.text = clean;
                Ok(Some(m))
            }
            None => {
                warn!("LLM output failed sanity check (kept deterministic text): {:?}", m.text);
                Ok(None)
            }
        }
    }

    pub fn clean_dictation_coexec(
        &mut self,
        raw_text: &str,
        cfg: &LlmConfig,
        use_prior_coexec: bool,
    ) -> Result<Option<LlmRewriteMetrics>> {
        self.clean_dictation_coexec_ctx(raw_text, "", cfg, use_prior_coexec)
    }

    pub fn idle_for(&self) -> Duration {
        self.last_used.elapsed()
    }
}

impl Drop for LlmEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ff_llm_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub fn build_system_prompt(cfg: &Config) -> String {
    let mut header = "\
You are a dictation text cleaner. Rewrite raw speech-to-text into clean written text. Output ONLY the cleaned text.
Rules:
1. Delete filler words (um, uh, er, like, you know, I mean, basically) and stutters.
2. Resolve self-corrections and restarts ('wait no', 'actually', 'make that', 'let me start over'): delete the abandoned phrase and keep ONLY the final intended version.
3. Fix capitalization, commas, periods, and question marks. If the input is a question, keep it as a question ending with '?' — NEVER answer it or reply to it.
4. Keep every name, number, code identifier, and technical term intact. Never use em dashes (—)."
        .to_string();

    let extra = cfg.style.rules.trim();
    if !extra.is_empty() {
        header.push_str("\n5. User style preference: ");
        header.push_str(extra);
    }
    let known = cfg.known_terms();
    if !known.is_empty() {
        header.push_str("\nPreferred spellings (preserve exactly): ");
        header.push_str(&known.join(", "));
    }

    header.push_str(
        "\n\nExamples:
Input: um so like can we push the demo to Monday wait no Wednesday morning you know
Output: Can we push the demo to Wednesday morning?

Input: we should probably uh actually let me start over we need to deploy the Redis cache before noon
Output: We need to deploy the Redis cache before noon.

Input: did you already merge the TypeScript PR or should we wait for CI
Output: Did you already merge the TypeScript PR, or should we wait for CI?

Input: the budget went from three hundred wait no two hundred dollars down to fifty dollars
Output: The budget went from two hundred dollars down to fifty dollars.",
    );
    header
}

/// Manages lazy load + idle unload of the in-process Metal LLM.
pub struct LlmManager {
    engine: Option<LlmEngine>,
    system_prompt: String,
    cfg: LlmConfig,
}

impl LlmManager {
    pub fn new(cfg: &Config) -> Self {
        Self {
            engine: None,
            system_prompt: build_system_prompt(cfg),
            cfg: cfg.llm.clone(),
        }
    }

    pub fn update_config(&mut self, cfg: &Config) {
        let new_prompt = build_system_prompt(cfg);
        let new_path = resolve_model_path(&cfg.llm.model_path);
        let model_changed = self
            .engine
            .as_ref()
            .is_some_and(|e| e.model_path != new_path);
        let prompt_changed = new_prompt != self.system_prompt
            || cfg.llm.disable_thinking != self.cfg.disable_thinking;
        self.cfg = cfg.llm.clone();
        self.system_prompt = new_prompt;
        if !self.cfg.enabled || model_changed {
            self.engine = None;
        } else if prompt_changed {
            if let Some(eng) = self.engine.as_mut() {
                if let Err(e) = eng.pin_prompt(&self.system_prompt, self.cfg.disable_thinking) {
                    warn!("could not re-pin system prompt: {e}");
                }
            }
        }
    }

    pub fn ensure_loaded(&mut self) -> Result<&mut LlmEngine> {
        if self.engine.is_none() {
            let path = resolve_model_path(&self.cfg.model_path);
            let eng = LlmEngine::load(
                &path,
                self.cfg.n_ctx,
                self.cfg.threads,
                self.cfg.use_mlock,
                &self.system_prompt,
                self.cfg.disable_thinking,
            )
            .with_context(|| format!("loading LLM from {}", path.display()))?;
            self.engine = Some(eng);
        }
        Ok(self.engine.as_mut().unwrap())
    }

    pub fn maybe_unload_idle(&mut self) {
        if self.cfg.idle_unload_s == 0 {
            return;
        }
        if let Some(eng) = &self.engine {
            if eng.idle_for() >= Duration::from_secs(self.cfg.idle_unload_s) {
                info!("unloading idle LLM to free memory for 16GB+ Macs");
                self.engine = None;
            }
        }
    }

    pub fn clean(&mut self, raw_text: &str, context_prefix: &str) -> Result<Option<LlmRewriteMetrics>> {
        let cfg = self.cfg.clone();
        let eng = self.ensure_loaded()?;
        eng.clean_dictation_coexec_ctx(raw_text, context_prefix, &cfg, false)
    }

    pub fn clean_coexec(
        &mut self,
        raw_text: &str,
        context_prefix: &str,
    ) -> Result<Option<LlmRewriteMetrics>> {
        let cfg = self.cfg.clone();
        let eng = self.ensure_loaded()?;
        eng.clean_dictation_coexec_ctx(raw_text, context_prefix, &cfg, true)
    }

    /// Speculative pre-generation while speaking: warms LCP Metal KV prefix + pre-cleaned
    /// output draft without noisy intermediate sanity_check logs (CleanSync enforces guardrails).
    /// Checks `abort_flag` between forward passes so key-up CleanSync NEVER waits behind stale pregen!
    pub fn pregen_coexec(
        &mut self,
        raw_text: &str,
        context_prefix: &str,
        abort_flag: &AtomicI32,
    ) -> Result<f64> {
        if abort_flag.load(Ordering::Relaxed) != 0 {
            return Ok(0.0);
        }
        let cfg = self.cfg.clone();
        let eng = self.ensure_loaded()?;
        let words = raw_text.split_whitespace().count();
        let max_tokens = ((words as f64) * 1.8 + 24.0).clamp(32.0, 768.0) as i32;
        let m = eng.rewrite_coexec_ex(
            raw_text,
            context_prefix,
            max_tokens,
            cfg.kv_cache_pin,
            cfg.spec_draft_max,
            true,
            Some(abort_flag),
        )?;
        Ok(m.total_ms)
    }

    pub fn transform_selection(
        &mut self,
        selected_text: &str,
        instruction: &str,
    ) -> Result<LlmRewriteMetrics> {
        let eng = self.ensure_loaded()?;
        let words = selected_text.split_whitespace().count();
        let max_tokens = ((words as f64) * 2.2 + 64.0).clamp(64.0, 768.0) as i32;
        eng.transform_selection(selected_text, instruction, max_tokens)
    }

    pub fn reset_prior(&mut self) {
        if let Some(eng) = self.engine.as_mut() {
            eng.reset_prior();
        }
    }
}

// =========================================================================
// Streaming Sentence-Pipelined Metal LLM Worker (Zero-Wait Long Dictations)
// =========================================================================

fn contains_restart_phrase(s: &str) -> bool {
    crate::pipeline::has_self_correction_or_restart(s)
}

/// Find the byte end of the next stabilized completed sentence in `text[from_byte..]`.
/// Requires >= 4 words in the completed sentence AND >= 4 trailing words after it so
/// streaming ASR has moved well past the boundary and will not revise the sentence.
fn find_stabilized_sentence_end(text: &str, from_byte: usize) -> Option<usize> {
    if from_byte >= text.len() || !text.is_char_boundary(from_byte) {
        return None;
    }
    let slice = &text[from_byte..];
    let bytes = slice.as_bytes();
    for i in 0..bytes.len() {
        let b = bytes[i];
        if (b == b'.' || b == b'?' || b == b'!')
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_whitespace()
        {
            let sent = slice[..=i].trim();
            let rest = slice[i + 1..].trim();
            if sent.split_whitespace().count() >= 4
                && rest.split_whitespace().count() >= 4
                && !contains_restart_phrase(sent)
                && !contains_restart_phrase(rest)
            {
                return Some(from_byte + i + 1);
            }
        }
    }
    None
}

enum PipeJob {
    CleanBg {
        session_id: u64,
        seq: usize,
        prepared: String,
        context_prefix: String,
    },
    /// Intra-sentence Cross-Modal Co-Execution: pre-populates Metal KV prefix + pre-generates
    /// cleaned output draft on the idle GPU while the user is still speaking!
    SpecPreGen {
        session_id: u64,
        prepared: String,
        context_prefix: String,
    },
    CleanSync {
        prepared: String,
        context_prefix: String,
        use_coexec: bool,
        reply: Sender<Result<Option<LlmRewriteMetrics>>>,
    },
    TransformSelection {
        selected_text: String,
        instruction: String,
        reply: Sender<Result<LlmRewriteMetrics>>,
    },
    ResetPrior,
    SyncBarrier {
        reply: Sender<()>,
    },
    EnsureLoaded {
        reply: Sender<Result<()>>,
    },
    UpdateConfig(Box<Config>),
    MaybeUnloadIdle,
    Shutdown,
}

struct PipeDone {
    session_id: u64,
    seq: usize,
    cleaned: String,
    llm_ms: f64,
    used_llm: bool,
}

/// Runs Metal GPU sentence reformatting in parallel with CPU ONNX streaming ASR.
/// On multi-sentence dictations, earlier sentences are ALREADY cleaned before key-up!
pub struct StreamingLlmPipeline {
    cfg: LlmConfig,
    tx: Sender<PipeJob>,
    done_rx: Receiver<PipeDone>,
    worker: Option<std::thread::JoinHandle<()>>,
    session_id: u64,
    next_seq: usize,
    pending_bg: usize,
    dispatched_prefix: String,
    session_context_prefix: String,
    last_spec_tail_words: usize,
    last_spec_tail: String,
    last_seen_tail: String,
    stable_polls: usize,
    completed_bg: Vec<(usize, String, bool)>,
    spec_cadence_words: usize,
    spec_pause_trigger: bool,
    bg_gpu_us: Arc<AtomicU64>,
    bg_gpu_calls: Arc<AtomicU64>,
    abort_pregen: Arc<AtomicI32>,
}

impl StreamingLlmPipeline {
    pub fn new(cfg: &Config) -> Self {
        let (tx, rx) = unbounded::<PipeJob>();
        let (done_tx, done_rx) = unbounded::<PipeDone>();
        let init_cfg = cfg.clone();
        let llm_cfg = cfg.llm.clone();
        let bg_gpu_us = Arc::new(AtomicU64::new(0));
        let bg_gpu_calls = Arc::new(AtomicU64::new(0));
        let abort_pregen = Arc::new(AtomicI32::new(0));
        let bg_us_w = Arc::clone(&bg_gpu_us);
        let bg_calls_w = Arc::clone(&bg_gpu_calls);
        let abort_w = Arc::clone(&abort_pregen);

        let worker = std::thread::Builder::new()
            .name("ff-llm-pipe".into())
            .spawn(move || {
                let mut mgr = LlmManager::new(&init_cfg);
                let run_non_pregen = |mgr: &mut LlmManager,
                                      job: PipeJob,
                                      done_tx: &Sender<PipeDone>,
                                      bg_us_w: &Arc<AtomicU64>,
                                      bg_calls_w: &Arc<AtomicU64>,
                                      abort_w: &Arc<AtomicI32>|
                 -> bool {
                    match job {
                        PipeJob::CleanBg {
                            session_id,
                            seq,
                            prepared,
                            context_prefix,
                        } => {
                            let t_bg = Instant::now();
                            let res = mgr.clean(&prepared, &context_prefix);
                            bg_us_w.fetch_add(t_bg.elapsed().as_micros() as u64, Ordering::Relaxed);
                            bg_calls_w.fetch_add(1, Ordering::Relaxed);
                            let (cleaned, llm_ms, used_llm) = match res {
                                Ok(Some(m)) => (m.text, m.total_ms, true),
                                Ok(None) => (prepared, 0.0, false),
                                Err(e) => {
                                    warn!("bg LLM sentence clean failed: {e}");
                                    (prepared, 0.0, false)
                                }
                            };
                            let _ = done_tx.send(PipeDone {
                                session_id,
                                seq,
                                cleaned,
                                llm_ms,
                                used_llm,
                            });
                        }
                        PipeJob::CleanSync {
                            prepared,
                            context_prefix,
                            use_coexec,
                            reply,
                        } => {
                            abort_w.store(0, Ordering::Relaxed);
                            let r = if use_coexec {
                                mgr.clean_coexec(&prepared, &context_prefix)
                            } else {
                                mgr.clean(&prepared, &context_prefix)
                            };
                            let _ = reply.send(r);
                        }
                        PipeJob::TransformSelection {
                            selected_text,
                            instruction,
                            reply,
                        } => {
                            abort_w.store(0, Ordering::Relaxed);
                            let r = mgr.transform_selection(&selected_text, &instruction);
                            let _ = reply.send(r);
                        }
                        PipeJob::ResetPrior => {
                            abort_w.store(0, Ordering::Relaxed);
                            mgr.reset_prior();
                        }
                        PipeJob::SyncBarrier { reply } => {
                            let _ = reply.send(());
                        }
                        PipeJob::EnsureLoaded { reply } => {
                            let _ = reply.send(mgr.ensure_loaded().map(|_| ()));
                        }
                        PipeJob::UpdateConfig(new_cfg) => {
                            mgr.update_config(&new_cfg);
                        }
                        PipeJob::MaybeUnloadIdle => {
                            mgr.maybe_unload_idle();
                        }
                        PipeJob::Shutdown => return false,
                        PipeJob::SpecPreGen { .. } => {}
                    }
                    true
                };

                while let Ok(job) = rx.recv() {
                    match job {
                        PipeJob::SpecPreGen {
                            mut session_id,
                            mut prepared,
                            mut context_prefix,
                        } => {
                            // Coalesce stale speculative partials: if newer SpecPreGen arrived,
                            // skip straight to the freshest partial! If CleanSync is already waiting,
                            // drop the stale SpecPreGen immediately!
                            let mut next_other: Option<PipeJob> = None;
                            while let Ok(peek) = rx.try_recv() {
                                match peek {
                                    PipeJob::SpecPreGen {
                                        session_id: s2,
                                        prepared: p2,
                                        context_prefix: c2,
                                    } => {
                                        session_id = s2;
                                        prepared = p2;
                                        context_prefix = c2;
                                    }
                                    other => {
                                        next_other = Some(other);
                                        break;
                                    }
                                }
                            }
                            let _ = session_id;
                            let preempted = matches!(
                                next_other,
                                Some(PipeJob::CleanSync { .. })
                                    | Some(PipeJob::TransformSelection { .. })
                                    | Some(PipeJob::Shutdown)
                                    | Some(PipeJob::ResetPrior)
                            ) || abort_w.load(Ordering::Relaxed) != 0;

                            if !preempted {
                                if let Ok(ms) = mgr.pregen_coexec(&prepared, &context_prefix, &abort_w) {
                                    if ms > 0.0 {
                                        bg_us_w.fetch_add((ms * 1000.0) as u64, Ordering::Relaxed);
                                        bg_calls_w.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            if let Some(other) = next_other {
                                if !run_non_pregen(&mut mgr, other, &done_tx, &bg_us_w, &bg_calls_w, &abort_w) {
                                    break;
                                }
                            }
                        }
                        other => {
                            if !run_non_pregen(&mut mgr, other, &done_tx, &bg_us_w, &bg_calls_w, &abort_w) {
                                break;
                            }
                        }
                    }
                }
            })
            .expect("spawning ff-llm-pipe worker");

        Self {
            cfg: llm_cfg,
            tx,
            done_rx,
            worker: Some(worker),
            session_id: 0,
            next_seq: 0,
            pending_bg: 0,
            dispatched_prefix: String::new(),
            session_context_prefix: String::new(),
            last_spec_tail_words: 0,
            last_spec_tail: String::new(),
            last_seen_tail: String::new(),
            stable_polls: 0,
            completed_bg: Vec::new(),
            spec_cadence_words: 2,
            spec_pause_trigger: true,
            bg_gpu_us,
            bg_gpu_calls,
            abort_pregen,
        }
    }

    pub fn set_spec_policy(&mut self, cadence_words: usize, pause_trigger: bool) {
        self.spec_cadence_words = cadence_words;
        self.spec_pause_trigger = pause_trigger;
    }

    pub fn session_bg_gpu_stats(&self) -> (f64, u64) {
        let ms = self.bg_gpu_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let calls = self.bg_gpu_calls.load(Ordering::Relaxed);
        (ms, calls)
    }

    pub fn is_model_available(&self) -> bool {
        resolve_model_path(&self.cfg.model_path).exists()
    }

    pub fn ensure_loaded(&self) -> Result<()> {
        let (tx, rx) = bounded(1);
        let _ = self.tx.send(PipeJob::EnsureLoaded { reply: tx });
        rx.recv().unwrap_or(Ok(()))
    }

    pub fn update_config(&mut self, cfg: &Config) {
        self.cfg = cfg.llm.clone();
        let _ = self.tx.send(PipeJob::UpdateConfig(Box::new(cfg.clone())));
    }

    pub fn maybe_unload_idle(&self) {
        let _ = self.tx.send(PipeJob::MaybeUnloadIdle);
    }

    fn drain_stale(&self) {
        while self.done_rx.try_recv().is_ok() {}
    }

    fn harvest_nonblocking(&mut self) {
        while let Ok(d) = self.done_rx.try_recv() {
            if d.session_id == self.session_id {
                debug!(
                    "pipelined LLM sentence #{} ready in {:.1}ms (llm={})",
                    d.seq, d.llm_ms, d.used_llm
                );
                self.completed_bg.push((d.seq, d.cleaned, d.used_llm));
                self.pending_bg = self.pending_bg.saturating_sub(1);
            }
        }
    }

    #[allow(dead_code)]
    pub fn set_session_context(&mut self, context_prefix: String) {
        self.session_context_prefix = context_prefix;
    }

    pub fn start_session(&mut self) {
        self.session_id += 1;
        self.next_seq = 0;
        self.pending_bg = 0;
        self.dispatched_prefix.clear();
        self.session_context_prefix.clear();
        self.last_spec_tail_words = 0;
        self.last_spec_tail.clear();
        self.last_seen_tail.clear();
        self.stable_polls = 0;
        self.completed_bg.clear();
        self.bg_gpu_us.store(0, Ordering::Relaxed);
        self.bg_gpu_calls.store(0, Ordering::Relaxed);
        self.abort_pregen.store(0, Ordering::Relaxed);
        self.drain_stale();
        let _ = self.tx.send(PipeJob::ResetPrior);
    }

    pub fn cancel_session(&mut self) {
        self.session_id += 1;
        self.next_seq = 0;
        self.pending_bg = 0;
        self.dispatched_prefix.clear();
        self.session_context_prefix.clear();
        self.last_spec_tail_words = 0;
        self.last_spec_tail.clear();
        self.last_seen_tail.clear();
        self.stable_polls = 0;
        self.completed_bg.clear();
        self.bg_gpu_us.store(0, Ordering::Relaxed);
        self.bg_gpu_calls.store(0, Ordering::Relaxed);
        self.abort_pregen.store(1, Ordering::Relaxed);
        self.drain_stale();
        let _ = self.tx.send(PipeJob::ResetPrior);
    }

    /// Inspect live streaming ASR transcript:
    /// 1. Dispatch any newly stabilized completed sentence to Metal GPU (inter-sentence pipeline)
    /// 2. Dispatch intra-sentence speculative pre-generation to idle Metal GPU as the live tail grows
    ///    so LCP KV cache + pre-cleaned output draft are ALREADY hot before key-up!
    pub fn poll_partial(&mut self, partial_raw: &str, pipeline: &FastPipeline, known: &[String]) {
        self.harvest_nonblocking();
        if !self.cfg.enabled || !self.is_model_available() {
            return;
        }
        // Verify existing dispatched prefix still matches the live transcript
        if !self.dispatched_prefix.is_empty() && !partial_raw.starts_with(&self.dispatched_prefix) {
            return;
        }
        while let Some(end_idx) = find_stabilized_sentence_end(partial_raw, self.dispatched_prefix.len()) {
            let raw_sent = partial_raw[self.dispatched_prefix.len()..end_idx].trim();
            self.dispatched_prefix.clear();
            self.dispatched_prefix.push_str(&partial_raw[..end_idx]);
            self.last_spec_tail_words = 0;
            self.last_spec_tail.clear();
            self.last_seen_tail.clear();
            self.stable_polls = 0;

            let prepared = pipeline.prepare(raw_sent, known);
            if prepared.is_empty() {
                continue;
            }
            let seq = self.next_seq;
            self.next_seq += 1;

            if should_run_llm(&prepared, &self.cfg) {
                self.pending_bg += 1;
                let _ = self.tx.send(PipeJob::CleanBg {
                    session_id: self.session_id,
                    seq,
                    prepared,
                    context_prefix: self.session_context_prefix.clone(),
                });
            } else {
                self.completed_bg.push((seq, prepared, false));
            }
        }

        // Intra-sentence Cross-Modal Co-Execution: speculatively pre-generate cleaned output
        // on the idle Metal GPU every 2 new words OR immediately on 1 stable 160ms chunk
        // (natural end-of-speech pause -> 0.00ms Exact Anticipatory Cache Hit at key-up!).
        let live_tail = partial_raw[self.dispatched_prefix.len()..].trim();
        if live_tail == self.last_seen_tail {
            self.stable_polls = self.stable_polls.saturating_add(1);
        } else {
            self.last_seen_tail.clear();
            self.last_seen_tail.push_str(live_tail);
            self.stable_polls = 0;
        }
        let wc = live_tail.split_whitespace().count();
        let grew_enough =
            self.spec_cadence_words > 0 && wc >= self.last_spec_tail_words + self.spec_cadence_words;
        let paused_with_delta =
            self.spec_pause_trigger && self.stable_polls >= 1 && live_tail != self.last_spec_tail;
        let punct_boundary = self.spec_pause_trigger
            && live_tail != self.last_spec_tail
            && live_tail.ends_with(['.', '?', '!']);
        if wc >= self.cfg.min_words.max(5) && (grew_enough || paused_with_delta || punct_boundary) {
            let prep_tail = pipeline.prepare(live_tail, known);
            if !prep_tail.is_empty() && should_run_llm(&prep_tail, &self.cfg) {
                self.last_spec_tail_words = wc;
                self.last_spec_tail = live_tail.to_string();
                let _ = self.tx.send(PipeJob::SpecPreGen {
                    session_id: self.session_id,
                    prepared: prep_tail,
                    context_prefix: self.session_context_prefix.clone(),
                });
            }
        }
    }

    /// Benchmark helper: wait for background sentences AND in-flight speculative pre-gen
    /// dispatched during simulated speech to finish before timing key-up latency.
    pub fn wait_background_work(&mut self) {
        let sid = self.session_id;
        while self.pending_bg > 0 {
            match self.done_rx.recv() {
                Ok(d) => {
                    if d.session_id == sid {
                        self.completed_bg.push((d.seq, d.cleaned, d.used_llm));
                        self.pending_bg -= 1;
                    }
                }
                Err(_) => break,
            }
        }
        let (tx, rx) = bounded(1);
        let _ = self.tx.send(PipeJob::SyncBarrier { reply: tx });
        let _ = rx.recv();
    }

    fn clean_sync(&self, prepared: &str, use_coexec: bool) -> Result<Option<LlmRewriteMetrics>> {
        // Immediately preempt any stale in-flight SpecPreGen so key-up never stalls behind it!
        self.abort_pregen.store(1, Ordering::Relaxed);
        let (tx, rx) = bounded(1);
        let _ = self.tx.send(PipeJob::CleanSync {
            prepared: prepared.to_string(),
            context_prefix: self.session_context_prefix.clone(),
            use_coexec,
            reply: tx,
        });
        rx.recv().unwrap_or(Ok(None))
    }

    pub fn transform_selection(
        &self,
        selected_text: &str,
        instruction: &str,
    ) -> Result<LlmRewriteMetrics> {
        self.abort_pregen.store(1, Ordering::Relaxed);
        let (tx, rx) = bounded(1);
        let _ = self.tx.send(PipeJob::TransformSelection {
            selected_text: selected_text.to_string(),
            instruction: instruction.to_string(),
            reply: tx,
        });
        rx.recv()
            .unwrap_or_else(|_| Err(anyhow::anyhow!("llm worker stopped")))
    }

    /// Finalize cleaning at key-up. Reuses already-cleaned background sentences when the
    /// final transcript extends the stabilized prefix cleanly, cleaning ONLY the final tail!
    /// Returns `(cleaned_text, keyup_llm_ms, used_llm, pipelined_sentences)`.
    pub fn finish_clean(
        &mut self,
        final_raw: &str,
        pipeline: &FastPipeline,
        known: &[String],
    ) -> Result<(String, f64, bool, usize)> {
        self.harvest_nonblocking();

        let can_reuse = !self.dispatched_prefix.is_empty()
            && final_raw.len() >= self.dispatched_prefix.len()
            && final_raw.is_char_boundary(self.dispatched_prefix.len())
            && &final_raw[..self.dispatched_prefix.len()] == self.dispatched_prefix
            && !contains_restart_phrase(&final_raw[self.dispatched_prefix.len()..]);

        if can_reuse {
            let t_llm = Instant::now();
            self.wait_background_work();
            let mut parts = std::mem::take(&mut self.completed_bg);
            parts.sort_by_key(|(seq, _, _)| *seq);
            let piped_count = parts.len();
            let mut used_any = parts.iter().any(|(_, _, u)| *u);

            let tail_raw = final_raw[self.dispatched_prefix.len()..].trim();
            let tail_prep = pipeline.prepare(tail_raw, known);
            let mut joined: Vec<String> = parts.into_iter().map(|(_, s, _)| s).collect();
            let mut tail_llm_ms = 0.0;

            if !tail_prep.is_empty() {
                if self.cfg.enabled && self.is_model_available() && should_run_llm(&tail_prep, &self.cfg) {
                    match self.clean_sync(&tail_prep, true) {
                        Ok(Some(m)) => {
                            tail_llm_ms = m.total_ms;
                            used_any = true;
                            joined.push(m.text);
                        }
                        Ok(None) => joined.push(tail_prep),
                        Err(e) => {
                            warn!("tail LLM clean failed: {e}");
                            joined.push(tail_prep);
                        }
                    }
                } else {
                    joined.push(tail_prep);
                }
            }
            let wall_ms = t_llm.elapsed().as_secs_f64() * 1000.0;
            return Ok((joined.join(" ").trim().to_string(), tail_llm_ms.max(wall_ms), used_any, piped_count));
        }

        // Single-sentence path (still uses LCP KV-prefix reuse + Output-Space Speculative Verification!)
        let prepared = pipeline.prepare(final_raw, known);
        if prepared.is_empty() {
            return Ok((String::new(), 0.0, false, 0));
        }
        if self.cfg.enabled && self.is_model_available() && should_run_llm(&prepared, &self.cfg) {
            match self.clean_sync(&prepared, true) {
                Ok(Some(m)) => Ok((m.text, m.total_ms, true, 0)),
                Ok(None) => Ok((prepared, 0.0, false, 0)),
                Err(e) => {
                    warn!("LLM cleanup skipped: {e}");
                    Ok((prepared, 0.0, false, 0))
                }
            }
        } else {
            Ok((prepared, 0.0, false, 0))
        }
    }
    pub fn shutdown(&mut self) {
        let _ = self.tx.send(PipeJob::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for StreamingLlmPipeline {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentence_pipeline_does_not_split_across_comma_self_correction() {
        let correction =
            "okay, let's push to main branch. And wait, no, actually let's push to dev branch.";
        assert_eq!(find_stabilized_sentence_end(correction, 0), None);

        let normal = "We shipped the release yesterday. Now let's monitor the error rate closely.";
        assert!(find_stabilized_sentence_end(normal, 0).is_some());
    }
}
