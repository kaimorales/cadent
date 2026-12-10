//! NVIDIA Parakeet TDT 0.6B v3 INT8 backend with VAD Clause-Level Background Streaming!
//!
//! How VAD clause streaming crushes tail latency on long dictations:
//! - While the user is still holding the hotkey, an energy VAD watches for brief natural pauses
//!   (~320ms after >= 0.9s of speech).
//! - Each completed clause is immediately dispatched to a dedicated worker thread holding the
//!   loaded ParakeetTDT model so it transcribes in parallel while the user keeps speaking.
//! - On key-up, only the final short tail clause (typically 0.5–2.5s) remains -> ~35–90ms!

use crate::asr::{AsrBackend, AsrOutput, shared_ort_env};
use crate::audio::{ClauseVad, TARGET_SAMPLE_RATE};
use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, Sender, unbounded};
use parakeet_rs::{ExecutionConfig, ExecutionProvider, ParakeetTDT, TimestampMode, Transcriber};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::{debug, info, warn};

enum ClauseJob {
    Transcribe {
        session_id: u64,
        seq: usize,
        samples: Vec<f32>,
    },
    Shutdown,
}

struct ClauseDone {
    session_id: u64,
    seq: usize,
    text: String,
}

pub struct ParakeetTdtBackend {
    model: Arc<Mutex<ParakeetTDT>>,
    vad_enabled: bool,
    vad: ClauseVad,
    session_id: u64,
    clause_seq: usize,
    pending_clauses: usize,
    completed_clauses: Vec<(usize, String)>,
    current_clause: Vec<f32>,
    job_tx: Sender<ClauseJob>,
    done_rx: Receiver<ClauseDone>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ParakeetTdtBackend {
    pub fn load(
        model_dir: &Path,
        threads: usize,
        vad_enabled: bool,
        vad_threshold: f32,
        vad_pause_ms: u32,
    ) -> Result<Self> {
        if !model_dir.exists() {
            anyhow::bail!("Parakeet TDT model directory not found: {}", model_dir.display());
        }
        let t0 = Instant::now();
        let env = shared_ort_env()?;
        let exec = ExecutionConfig::new()
            .with_environment(env)
            .with_execution_provider(ExecutionProvider::Cpu)
            .with_intra_threads(threads.max(1))
            .with_inter_threads(1);

        let mut tdt = ParakeetTDT::from_pretrained(model_dir, Some(exec))
            .map_err(|e| anyhow::anyhow!("loading ParakeetTDT from {}: {e}", model_dir.display()))?;

        // Warm up ONNX threadpool & memory arena with 0.4s silence so first real press is instant
        let _ = tdt.transcribe_samples(vec![0.0f32; 6400], TARGET_SAMPLE_RATE, 1, None);
        info!(
            "Parakeet TDT loaded & warmed in {:.0}ms (threads={}, vad_streaming={})",
            t0.elapsed().as_secs_f64() * 1000.0,
            threads,
            vad_enabled
        );

        let model = Arc::new(Mutex::new(tdt));
        let (job_tx, job_rx) = unbounded::<ClauseJob>();
        let (done_tx, done_rx) = unbounded::<ClauseDone>();

        let worker_model = Arc::clone(&model);
        let worker = std::thread::Builder::new()
            .name("ff-parakeet-vad".into())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    match job {
                        ClauseJob::Shutdown => break,
                        ClauseJob::Transcribe {
                            session_id,
                            seq,
                            samples,
                        } => {
                            let text = if samples.len() >= 1600 {
                                match worker_model.lock() {
                                    Ok(mut m) => m
                                        .transcribe_samples(
                                            samples,
                                            TARGET_SAMPLE_RATE,
                                            1,
                                            Some(TimestampMode::Tokens),
                                        )
                                        .map(|r| r.text.trim().to_string())
                                        .unwrap_or_default(),
                                    Err(_) => String::new(),
                                }
                            } else {
                                String::new()
                            };
                            let _ = done_tx.send(ClauseDone {
                                session_id,
                                seq,
                                text,
                            });
                        }
                    }
                }
            })
            .context("spawning Parakeet VAD worker")?;

        Ok(Self {
            model,
            vad_enabled,
            vad: ClauseVad::new(vad_threshold, vad_pause_ms),
            session_id: 0,
            clause_seq: 0,
            pending_clauses: 0,
            completed_clauses: Vec::new(),
            current_clause: Vec::with_capacity(TARGET_SAMPLE_RATE as usize * 8),
            job_tx,
            done_rx,
            worker: Some(worker),
        })
    }

    fn drain_stale(&self) {
        while self.done_rx.try_recv().is_ok() {}
    }

    fn energy_is_speech(samples: &[f32]) -> bool {
        if samples.len() < 1600 {
            return false;
        }
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &s in samples {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += s * s;
        }
        let rms = (sum_sq / (samples.len() as f32)).sqrt();
        peak > 0.008 && rms > 0.0025
    }
}

impl AsrBackend for ParakeetTdtBackend {
    fn name(&self) -> &'static str {
        "parakeet"
    }

    fn start_session(&mut self, _context_hints: &[String], _await_context: bool) -> Result<()> {
        self.session_id += 1;
        self.clause_seq = 0;
        self.pending_clauses = 0;
        self.completed_clauses.clear();
        self.current_clause.clear();
        self.vad.reset();
        self.drain_stale();
        Ok(())
    }

    fn apply_context(&mut self, _context_hints: &[String]) {}

    fn push_audio(&mut self, samples_16k: &[f32]) {
        if samples_16k.is_empty() {
            return;
        }
        // Harvest any already-finished background clauses non-blockingly
        while let Ok(done) = self.done_rx.try_recv() {
            if done.session_id == self.session_id {
                if !done.text.is_empty() {
                    self.completed_clauses.push((done.seq, done.text));
                }
                self.pending_clauses = self.pending_clauses.saturating_sub(1);
            }
        }
        self.current_clause.extend_from_slice(samples_16k);
        if self.vad_enabled && self.vad.push_and_check_pause(samples_16k) {
            let chunk = std::mem::take(&mut self.current_clause);
            if Self::energy_is_speech(&chunk) {
                let seq = self.clause_seq;
                self.clause_seq += 1;
                self.pending_clauses += 1;
                debug!(
                    "Parakeet VAD clause #{seq} dispatched ({:.2}s)",
                    chunk.len() as f64 / TARGET_SAMPLE_RATE as f64
                );
                let _ = self.job_tx.send(ClauseJob::Transcribe {
                    session_id: self.session_id,
                    seq,
                    samples: chunk,
                });
            }
        }
    }

    fn current_partial(&self) -> Option<String> {
        if self.completed_clauses.is_empty() {
            return None;
        }
        let mut parts = self.completed_clauses.clone();
        parts.sort_by_key(|(seq, _)| *seq);
        let joined: Vec<String> = parts.into_iter().map(|(_, t)| t).collect();
        Some(joined.join(" "))
    }

    fn wait_background_work(&mut self) {
        let sid = self.session_id;
        while self.pending_clauses > 0 {
            match self.done_rx.recv() {
                Ok(done) => {
                    if done.session_id == sid {
                        if !done.text.is_empty() {
                            self.completed_clauses.push((done.seq, done.text));
                        }
                        self.pending_clauses -= 1;
                    }
                }
                Err(_) => break,
            }
        }
    }

    fn finish_session(&mut self) -> Result<AsrOutput> {
        let t0 = Instant::now();
        let tail = std::mem::take(&mut self.current_clause);
        let sid = self.session_id;

        // Collect any background clauses already completed + still in-flight
        let mut parts: Vec<(usize, String)> = std::mem::take(&mut self.completed_clauses);
        let mut remaining = self.pending_clauses;
        self.pending_clauses = 0;

        // Transcribe final tail directly (once worker finishes any in-flight clause)
        let tail_text = if Self::energy_is_speech(&tail) {
            match self.model.lock() {
                Ok(mut m) => m
                    .transcribe_samples(tail, TARGET_SAMPLE_RATE, 1, Some(TimestampMode::Tokens))
                    .map(|r| r.text.trim().to_string())
                    .unwrap_or_else(|e| {
                        warn!("Parakeet tail decode error: {e}");
                        String::new()
                    }),
                Err(_) => String::new(),
            }
        } else {
            String::new()
        };

        while remaining > 0 {
            match self.done_rx.recv() {
                Ok(done) => {
                    if done.session_id == sid {
                        if !done.text.is_empty() {
                            parts.push((done.seq, done.text));
                        }
                        remaining -= 1;
                    }
                }
                Err(_) => break,
            }
        }
        parts.sort_by_key(|(seq, _)| *seq);

        let mut joined: Vec<String> = parts.into_iter().map(|(_, t)| t).collect();
        if !tail_text.is_empty() {
            joined.push(tail_text);
        }
        let text = joined.join(" ").trim().to_string();
        let finalize_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms,
            engine: "parakeet".into(),
        })
    }

    fn cancel_session(&mut self) {
        self.session_id += 1;
        self.current_clause.clear();
        self.completed_clauses.clear();
        self.pending_clauses = 0;
        self.vad.reset();
        self.drain_stale();
    }

    fn transcribe_batch(
        &mut self,
        samples_16k: &[f32],
        _context_hints: &[String],
    ) -> Result<AsrOutput> {
        let t0 = Instant::now();
        if !Self::energy_is_speech(samples_16k) {
            return Ok(AsrOutput {
                text: String::new(),
                finalize_ms: t0.elapsed().as_secs_f64() * 1000.0,
                engine: "parakeet".into(),
                silent: true,
            });
        }
        let mut m = self
            .model
            .lock()
            .map_err(|_| anyhow::anyhow!("Parakeet model mutex poisoned"))?;
        let res = m
            .transcribe_samples(
                samples_16k.to_vec(),
                TARGET_SAMPLE_RATE,
                1,
                Some(TimestampMode::Tokens),
            )
            .map_err(|e| anyhow::anyhow!("Parakeet transcribe failed: {e}"))?;
        let text = res.text.trim().to_string();
        Ok(AsrOutput {
            silent: text.is_empty(),
            text,
            finalize_ms: t0.elapsed().as_secs_f64() * 1000.0,
            engine: "parakeet".into(),
        })
    }
}

impl Drop for ParakeetTdtBackend {
    fn drop(&mut self) {
        let _ = self.job_tx.send(ClauseJob::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
