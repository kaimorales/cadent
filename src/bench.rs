//! Rigorous ASR + LLM + End-to-End benchmark harness.
//!
//! Follows strict benchmarking discipline:
//! - Warmup runs excluded
//! - >= 5 interleaved trials (A, B, A, B) reporting median and min..max range
//! - Verifies correctness (WER for ASR; torture-suite accuracy + exact greedy equivalence for LLM)
//! - Reports model RAM footprint for 16GB MacBook Air budget validation

use crate::asr::{
    AsrBackend, apple::AppleSpeechBackend, coreml_nemotron::CoreMlNemotronBackend,
    eou::ParakeetEouBackend, nemotron::NemotronStreamingBackend, parakeet::ParakeetTdtBackend,
};
use crate::audio::{TARGET_SAMPLE_RATE, read_wav_16k};
use crate::config::{Config, models_dir, resolve_model_path};
use crate::llm::{DEFAULT_SYSTEM_PROMPT, LlmEngine, StreamingLlmPipeline};
use crate::pipeline::{FastPipeline, sanity_check};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn median_and_range(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = v.len() / 2;
    let med = if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) * 0.5
    };
    (med, v[0], v[v.len() - 1])
}

fn current_rss_mb() -> f64 {
    // macOS ru_maxrss is in bytes (process high-water RSS; excludes some Metal/ANE allocations)
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    (usage.ru_maxrss as f64) / (1024.0 * 1024.0)
}

fn current_phys_footprint_mb() -> f64 {
    // True macOS physical memory footprint via task_vm_info.phys_footprint (includes Metal/ANE)
    (unsafe { crate::ffi::ff_process_phys_footprint_bytes() } as f64) / (1024.0 * 1024.0)
}

fn normalize_for_wer(s: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '\'' || ch.is_whitespace() {
            for lc in ch.to_lowercase() {
                cleaned.push(lc);
            }
        } else {
            cleaned.push(' ');
        }
    }
    cleaned.split_whitespace().map(|w| w.to_string()).collect()
}

/// Exact Word Error Rate (Levenshtein edit distance / ref word count).
pub fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize_for_wer(reference);
    let h = normalize_for_wer(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let m = r.len();
    let n = h.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m {
        dp[i][0] = i;
    }
    for j in 0..=n {
        dp[0][j] = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if r[i - 1] == h[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    (dp[m][n] as f64) / (m as f64)
}

struct AudioCase {
    name: &'static str,
    say_script: &'static str,
    reference: &'static str,
}

const AUDIO_CASES: &[AudioCase] = &[
    AudioCase {
        name: "short_cmd",
        say_script: "Sounds good, ship it.",
        reference: "Sounds good, ship it.",
    },
    AudioCase {
        name: "medium_work",
        say_script: "Hey Sarah, can you send the updated Postgres migration script before Friday afternoon? We need to test it in staging first.",
        reference: "Hey Sarah, can you send the updated Postgres migration script before Friday afternoon? We need to test it in staging first.",
    },
    AudioCase {
        name: "disfluent",
        say_script: "Um, so like, I was thinking we should meet on Tuesday, actually no wait, make that Thursday at three thirty in the conference room.",
        reference: "Um so like I was thinking we should meet on Tuesday actually no wait make that Thursday at three thirty in the conference room",
    },
    AudioCase {
        name: "tech_jargon",
        say_script: "We moved the inference loop to Rust with CoreAudio, Metal Flash Attention, and a lock-free ring buffer to drop latency under fifty milliseconds.",
        reference: "We moved the inference loop to Rust with CoreAudio Metal Flash Attention and a lock free ring buffer to drop latency under fifty milliseconds",
    },
    AudioCase {
        name: "long_paused",
        say_script: "First we need to benchmark Parakeet against Nemotron and Apple Speech on real utterances. [[slnc 500]] Then we compare small language models using speculative prompt lookup decoding. [[slnc 500]] Everything has to fit comfortably on a sixteen gigabyte MacBook Air.",
        reference: "First we need to benchmark Parakeet against Nemotron and Apple Speech on real utterances. Then we compare small language models using speculative prompt lookup decoding. Everything has to fit comfortably on a sixteen gigabyte MacBook Air.",
    },
];

fn ensure_bench_wavs(dir: &Path) -> Result<Vec<(String, String, Vec<f32>)>> {
    std::fs::create_dir_all(dir)?;
    let mut out = Vec::new();
    for case in AUDIO_CASES {
        let wav = dir.join(format!("{}.wav", case.name));
        if !wav.exists() {
            let aiff = dir.join(format!("{}.aiff", case.name));
            let st1 = Command::new("say")
                .args(["-v", "Samantha", "-r", "190", "-o"])
                .arg(&aiff)
                .arg(case.say_script)
                .status()?;
            if !st1.success() {
                // Fallback to system default voice
                let st_def = Command::new("say")
                    .arg("-o")
                    .arg(&aiff)
                    .arg(case.say_script)
                    .status()?;
                anyhow::ensure!(st_def.success(), "macOS `say` failed for {}", case.name);
            }
            let st2 = Command::new("afconvert")
                .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
                .arg(&aiff)
                .arg(&wav)
                .status()?;
            let _ = std::fs::remove_file(&aiff);
            anyhow::ensure!(st2.success(), "afconvert failed for {}", case.name);
        }
        let samples = read_wav_16k(&wav)?;
        out.push((case.name.to_string(), case.reference.to_string(), samples));
    }
    Ok(out)
}

fn print_system_banner() {
    let uptime = Command::new("uptime")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let cpu = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let ram_gb = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);
    println!("=== Cadent Benchmark Suite ===");
    println!("Hardware : {cpu} | {ram_gb:.0} GB RAM");
    println!("Load     : {uptime}");
    println!("Peak RSS : {:.1} MB (start)\n", current_rss_mb());
}

pub fn run_asr_bench(cfg: &Config, runs: usize) -> Result<()> {
    print_system_banner();
    let bench_dir = PathBuf::from("bench_audio");
    let cases = ensure_bench_wavs(&bench_dir)?;
    let hints = vec![
        "Cadent".into(),
        "Parakeet".into(),
        "Nemotron".into(),
        "CoreAudio".into(),
        "Postgres".into(),
    ];

    println!("--- ASR Benchmark ({runs} interleaved runs/case after warmup) ---");
    for (name, _, samples) in &cases {
        println!(
            "  fixture {:12}: {:.2}s ({} samples @ 16kHz)",
            name,
            samples.len() as f64 / TARGET_SAMPLE_RATE as f64,
            samples.len()
        );
    }
    println!();

    // Load whichever ASR backends are available locally
    let mut engines: Vec<(String, Box<dyn AsrBackend>, bool)> = Vec::new(); // (label, backend, is_streaming_sim)

    let p_dir = resolve_model_path(&cfg.asr.parakeet_model_dir);
    if p_dir.exists() {
        match ParakeetTdtBackend::load(&p_dir, cfg.asr.threads, false, 0.012, 320) {
            Ok(b) => engines.push(("parakeet-tdt-batch".into(), Box::new(b), false)),
            Err(e) => println!("[skip] parakeet-tdt-batch: {e}"),
        }
        match ParakeetTdtBackend::load(&p_dir, cfg.asr.threads, true, 0.012, 320) {
            Ok(b) => engines.push(("parakeet-tdt-vad-stream".into(), Box::new(b), true)),
            Err(e) => println!("[skip] parakeet-tdt-vad-stream: {e}"),
        }
    } else {
        println!("[skip] Parakeet TDT not downloaded at {}", p_dir.display());
    }

    let eou_int8_dir = resolve_model_path("parakeet-realtime-eou-120m-int8");
    if eou_int8_dir.exists() {
        match ParakeetEouBackend::load(&eou_int8_dir, cfg.asr.threads) {
            Ok(b) => engines.push(("parakeet-eou-120m-int8".into(), Box::new(b), true)),
            Err(e) => println!("[skip] parakeet-eou-120m-int8: {e}"),
        }
    }

    let eou_dir = resolve_model_path(&cfg.asr.eou_model_dir);
    if eou_dir.exists() {
        match ParakeetEouBackend::load(&eou_dir, cfg.asr.threads) {
            Ok(b) => engines.push(("parakeet-eou-120m-fp32".into(), Box::new(b), true)),
            Err(e) => println!("[skip] parakeet-eou-120m-fp32: {e}"),
        }
    } else {
        println!("[skip] Parakeet EOU 120M not downloaded at {}", eou_dir.display());
    }

    let ane_dir = resolve_model_path(&cfg.asr.coreml_nemotron_dir);
    if ane_dir.exists() {
        match CoreMlNemotronBackend::load(&ane_dir) {
            Ok(b) => engines.push(("nemotron-0.6b-ane-160ms".into(), Box::new(b), true)),
            Err(e) => println!("[skip] nemotron-0.6b-ane-160ms: {e}"),
        }
    }

    let n_int8_dir = resolve_model_path("nemotron-speech-streaming-en-0.6b-int8");
    if n_int8_dir.exists() {
        match NemotronStreamingBackend::load(&n_int8_dir, cfg.asr.threads, &cfg.asr.locale) {
            Ok(b) => engines.push(("nemotron-0.6b-int8".into(), Box::new(b), true)),
            Err(e) => println!("[skip] nemotron-0.6b-int8: {e}"),
        }
    }

    let n_dir = resolve_model_path(&cfg.asr.nemotron_model_dir);
    if n_dir.exists() {
        match NemotronStreamingBackend::load(&n_dir, cfg.asr.threads, &cfg.asr.locale) {
            Ok(b) => engines.push(("nemotron-0.6b-fp32".into(), Box::new(b), true)),
            Err(e) => println!("[skip] nemotron-0.6b-fp32: {e}"),
        }
    } else {
        println!("[skip] Nemotron Streaming not downloaded at {}", n_dir.display());
    }

    if AppleSpeechBackend::auth_status_code(&cfg.asr.locale) == 1 {
        match AppleSpeechBackend::new(&cfg.asr.locale, TARGET_SAMPLE_RATE) {
            Ok(b) => engines.push(("apple-sfspeech-inproc".into(), Box::new(b), true)),
            Err(e) => println!("[skip] apple-sfspeech-inproc: {e}"),
        }
    } else {
        println!("[skip] apple-sfspeech-inproc (Speech Recognition not yet authorized; run via Cadent.app to grant)");
    }

    if engines.is_empty() {
        anyhow::bail!("no ASR engines available to benchmark");
    }

    // Track per-engine metrics: (tail_ms_all, long_tail_ms, wers, errors, rtf_samples)
    let mut stats: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, usize, Vec<f64>)> =
        (0..engines.len()).map(|_| (vec![], vec![], vec![], 0, vec![])).collect();

    // Warmup each engine on short_cmd
    for (label, eng, _) in &mut engines {
        let _ = eng.transcribe_batch(&cases[0].2, &hints);
        println!("  warmed {label} (RSS now {:.0} MB)", current_rss_mb());
    }
    println!();

    // Interleaved runs across engines so thermal/load noise affects all equally
    for (case_idx, (cname, reference, samples)) in cases.iter().enumerate() {
        let dur_s = samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
        println!("Case: {cname} ({dur_s:.2}s)");
        let mut per_eng_ms: Vec<Vec<f64>> = vec![vec![]; engines.len()];
        let mut last_texts: Vec<String> = vec![String::new(); engines.len()];

        for _run in 0..runs {
            for (ei, (_label, eng, sim_stream)) in engines.iter_mut().enumerate() {
                let t_total = Instant::now();
                let res = if *sim_stream {
                    // Simulate live push-to-talk: feed 160ms chunks while "speaking", wait for
                    // background clauses (which finished seconds earlier in real speech), then time finish_session()!
                    eng.start_session(&hints, false).and_then(|_| {
                        for chunk in samples.chunks(2560) {
                            eng.push_audio(chunk);
                        }
                        eng.wait_background_work();
                        eng.finish_session()
                    })
                } else {
                    eng.transcribe_batch(samples, &hints)
                };
                let wall_s = t_total.elapsed().as_secs_f64();

                match res {
                    Ok(out) => {
                        per_eng_ms[ei].push(out.finalize_ms);
                        stats[ei].0.push(out.finalize_ms);
                        if case_idx == cases.len() - 1 {
                            stats[ei].1.push(out.finalize_ms);
                        }
                        if dur_s > 0.0 {
                            stats[ei].4.push(wall_s / dur_s);
                        }
                        last_texts[ei] = out.text;
                    }
                    Err(e) => {
                        stats[ei].3 += 1;
                        eprintln!("    ERR: {e}");
                    }
                }
            }
        }

        for (ei, (label, _, _)) in engines.iter().enumerate() {
            let (med, lo, hi) = median_and_range(&per_eng_ms[ei]);
            let wer = word_error_rate(reference, &last_texts[ei]) * 100.0;
            stats[ei].2.push(wer);
            println!(
                "  {label:<24} tail p50={med:6.1}ms [{lo:5.1}..{hi:5.1}] | WER={wer:5.1}% | {:?}",
                last_texts[ei]
            );
        }
        println!();
    }

    println!("=== ASR SUMMARY ===");
    println!(
        "{:<24} | {:>12} | {:>12} | {:>8} | {:>8} | {:>6}",
        "Engine", "All p50 (ms)", "16s p50 (ms)", "RTF p50", "Avg WER", "Errors"
    );
    println!("{}", "-".repeat(86));
    for (ei, (label, _, _)) in engines.iter().enumerate() {
        let (all_med, _, _) = median_and_range(&stats[ei].0);
        let (long_med, _, _) = median_and_range(&stats[ei].1);
        let (rtf_med, _, _) = median_and_range(&stats[ei].4);
        let avg_wer = if stats[ei].2.is_empty() {
            100.0
        } else {
            stats[ei].2.iter().sum::<f64>() / stats[ei].2.len() as f64
        };
        println!(
            "{label:<24} | {all_med:10.1}ms | {long_med:10.1}ms | {rtf_med:7.3}x | {avg_wer:7.2}% | {:>6}",
            stats[ei].3
        );
    }
    println!("Peak RSS: {:.1} MB\n", current_rss_mb());
    Ok(())
}

// =========================================================================
// LLM Torture Suite + KV-Pinning & N-Gram Speculative A/B Benchmark
// =========================================================================

struct LlmCase {
    name: &'static str,
    input: &'static str,
    must_contain: &'static [&'static str],
    must_not_contain: &'static [&'static str],
    must_end_with_question: bool,
}

const LLM_CASES: &[LlmCase] = &[
    LlmCase {
        name: "fillers_basic",
        input: "um so like can you send the quarterly deck to Sarah before Friday afternoon you know if that works",
        must_contain: &["Sarah", "Friday"],
        must_not_contain: &["um", "uh", "you know", "Sure", "Here is"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "self_correct_day",
        input: "let's schedule the design review for Tuesday actually wait no make that Thursday at 3:30 pm",
        must_contain: &["Thursday", "3:30"],
        must_not_contain: &["Tuesday", "actually wait", "make that"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "self_correct_num",
        input: "the benchmark dropped latency from five hundred wait no four hundred milliseconds down to sixty milliseconds",
        must_contain: &["60", "400"],
        must_not_contain: &["five hundred", "500", "wait no"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "question_no_answer",
        input: "hey did you already push the PostgreSQL migration to staging or should I run it now",
        must_contain: &["PostgreSQL", "staging"],
        must_not_contain: &["I haven't", "Yes,", "No,", "Sure", "I can"],
        must_end_with_question: true,
    },
    LlmCase {
        name: "question_how_to",
        input: "how do we configure Metal Flash Attention inside llama.cpp without increasing memory usage on a 16GB MacBook Air",
        must_contain: &["Metal", "llama.cpp", "MacBook Air"],
        must_not_contain: &["To configure", "You can", "Step 1", "Here is"],
        must_end_with_question: true,
    },
    LlmCase {
        name: "preserve_code_terms",
        input: "um we replaced PyObjC with a tiny Objective-C bridge and a lock-free ringbuf in Rust for CGEventTap",
        must_contain: &["PyObjC", "Objective-C", "ringbuf", "Rust", "CGEventTap"],
        must_not_contain: &["um"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "already_clean",
        input: "I will send the updated contract tonight and follow up Thursday morning.",
        must_contain: &["contract", "tonight", "Thursday"],
        must_not_contain: &["—", "Here is"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "no_em_dash",
        input: "the architecture is simple it is one native binary no Python no Electron and no background webview",
        must_contain: &["native binary", "Python", "Electron"],
        must_not_contain: &["—"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "long_paragraph",
        input: "um so when we tested the dictation pipeline on an Apple Silicon MacBook Air with sixteen gigabytes of unified memory we found that keeping the system prompt pinned in the Metal KV cache and using raw transcript n gram speculative decoding cut reformatting latency by more than three times while keeping the exact same greedy output and keeping peak memory well under two gigabytes",
        must_contain: &["MacBook Air", "KV cache", "speculative decoding", "greedy"],
        must_not_contain: &["um", "—", "Sure"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "false_start",
        input: "we should probably um actually let me start over we need to ship the release candidate by Monday morning so QA has two full days",
        must_contain: &["release candidate", "Monday", "QA"],
        must_not_contain: &["start over", "we should probably", "um"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "cross_sent_correct",
        input: "okay, let's push to main branch. And wait, no, actually let's push to dev branch.",
        must_contain: &["dev branch"],
        must_not_contain: &["main branch", "wait, no", "wait no"],
        must_end_with_question: false,
    },
    LlmCase {
        name: "question_trailing",
        input: "is there any way to fix this without making the model bigger because I don't know",
        must_contain: &["fix this", "bigger", "because", "don't know"],
        must_not_contain: &["Sure", "Here is", "Yes,"],
        must_end_with_question: false,
    },
];

fn eval_llm_case(case: &LlmCase, output: &str, cfg: &crate::config::LlmConfig) -> (bool, String) {
    if sanity_check(case.input, output, cfg).is_none() {
        return (false, "rejected by sanity_check".into());
    }
    let low = output.to_lowercase();
    for needle in case.must_contain {
        // Allow numeric/word equivalence for "60"/"sixty" and "400"/"four hundred"
        let ok = if *needle == "60" {
            low.contains("60") || low.contains("sixty")
        } else if *needle == "400" {
            low.contains("400") || low.contains("four hundred")
        } else {
            low.contains(&needle.to_lowercase())
        };
        if !ok {
            return (false, format!("missing '{needle}'"));
        }
    }
    for bad in case.must_not_contain {
        if *bad == "—" {
            if output.contains('—') {
                return (false, "contains forbidden em-dash".into());
            }
        } else {
            // Whole-word check for short fillers like "um"
            let padded = format!(" {} ", low);
            let target = bad.to_lowercase();
            let hit = if target.len() <= 3 && target.chars().all(|c| c.is_alphabetic()) {
                padded.contains(&format!(" {target} "))
                    || padded.contains(&format!(" {target},"))
                    || padded.contains(&format!(" {target}."))
            } else {
                low.contains(&target)
            };
            if hit {
                return (false, format!("contains forbidden '{bad}'"));
            }
        }
    }
    if case.must_end_with_question && !output.trim().ends_with('?') {
        return (false, "missing '?' on question".into());
    }
    (true, "ok".into())
}

pub fn discover_gguf_models() -> Vec<PathBuf> {
    crate::config::discover_gguf_paths()
}

pub fn run_llm_bench(cfg: &Config, explicit_models: &[PathBuf], runs: usize) -> Result<()> {
    print_system_banner();
    let models = if !explicit_models.is_empty() {
        explicit_models.to_vec()
    } else {
        discover_gguf_models()
    };
    if models.is_empty() {
        anyhow::bail!(
            "no .gguf models found in ./models or {}. Run scripts/download_models.sh first.",
            models_dir().display()
        );
    }

    println!(
        "--- LLM Reformatting & Speculative Decoding Benchmark ({} torture cases, {} runs/mode) ---\n",
        LLM_CASES.len(),
        runs
    );

    struct ModelSummary {
        name: String,
        params_b: f64,
        size_mb: f64,
        base_p50: f64,
        kv_p50: f64,
        spec_p50: f64,
        spec_lo: f64,
        spec_hi: f64,
        long_spec_p50: f64,
        eff_tok_s: f64,
        accept_pct: f64,
        exact_match: bool,
        quality_pass: usize,
        quality_total: usize,
    }

    let mut summaries = Vec::new();

    for path in &models {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        println!("Loading {name}...");
        let mut eng = match LlmEngine::load(
            path,
            cfg.llm.n_ctx,
            cfg.llm.threads,
            false,
            DEFAULT_SYSTEM_PROMPT,
            true,
        ) {
            Ok(e) => e,
            Err(e) => {
                println!("  [FAIL] could not load {name}: {e}\n");
                continue;
            }
        };

        let params_b = eng.model_params_b();
        let size_mb = eng.model_size_mb();
        let hybrid = eng.is_hybrid();
        println!(
            "  Loaded: {:.2}B params | {:.0} MB weights | {} pinned prefix tokens | hybrid={}",
            params_b, size_mb, eng.pinned_tokens, hybrid
        );

        // Warmup Metal pipelines
        let _ = eng.rewrite_raw(LLM_CASES[0].input, 64, true, 7);

        let pipeline = FastPipeline::from_config(cfg);
        let known = cfg.known_terms();

        // 1. Quality evaluation (full prepare -> LLM -> sanity_check fallback pipeline)
        //    + Exact Equivalence Verification across all torture cases
        let mut passed = 0usize;
        let mut exact_all = true;
        for case in LLM_CASES {
            let prep = pipeline.prepare(case.input, &known);
            let max_tok = ((prep.split_whitespace().count() as f64) * 1.8 + 24.0) as i32;
            let base = eng.rewrite_raw(&prep, max_tok, false, 0)?;
            let spec = eng.rewrite_raw(&prep, max_tok, true, 7)?;
            if !hybrid && base.text != spec.text {
                exact_all = false;
                println!(
                    "  [DIFF] {} baseline!=spec:\n    base: {:?}\n    spec: {:?}",
                    case.name, base.text, spec.text
                );
            }
            let effective = sanity_check(&prep, &spec.text, &cfg.llm)
                .unwrap_or_else(|| pipeline.clean_short_fast(&prep));
            let (ok, why) = eval_llm_case(case, &effective, &cfg.llm);
            if ok {
                passed += 1;
            } else {
                println!(
                    "  [QUAL FAIL] {:<20} ({why})\n    in : {}\n    llm: {}\n    out: {}",
                    case.name, case.input, spec.text, effective
                );
            }
        }

        // 2. Interleaved latency benchmark across 3 representative lengths (short, medium, long)
        let timing_indices = [0usize, 1, 5, 8]; // fillers_basic (~18w), self_correct (~18w), code_terms (~18w), long_paragraph (~64w)
        let mut base_ms = Vec::new();
        let mut kv_ms = Vec::new();
        let mut spec_ms = Vec::new();
        let mut long_spec_ms = Vec::new();
        let mut total_gen_tok = 0i64;
        let mut total_decode_ms = 0.0f64;
        let mut total_prefill_ms = 0.0f64;
        let mut total_passes = 0i64;
        let mut total_cached_prefix = 0i64;
        let mut total_prompt_toks = 0i64;
        let mut total_prop = 0i64;
        let mut total_acc = 0i64;

        for _r in 0..runs {
            for &ci in &timing_indices {
                let case = &LLM_CASES[ci];
                let max_tok = ((case.input.split_whitespace().count() as f64) * 1.8 + 24.0) as i32;

                // Interleaved A -> B -> C (using ggml-metal optimal batch=8 -> draft=7!)
                let a = eng.rewrite_raw(case.input, max_tok, false, 0)?;
                let b = eng.rewrite_raw(case.input, max_tok, true, 0)?;
                let c = eng.rewrite_raw(case.input, max_tok, true, 7)?;

                base_ms.push(a.total_ms);
                kv_ms.push(b.total_ms);
                spec_ms.push(c.total_ms);
                if ci == 8 {
                    long_spec_ms.push(c.total_ms);
                }
                total_gen_tok += c.generated_tokens as i64;
                total_decode_ms += c.decode_ms;
                total_prefill_ms += c.prefill_ms;
                total_passes += c.forward_passes as i64;
                total_cached_prefix += c.cached_prefix_tokens as i64;
                total_prompt_toks += c.prompt_tokens as i64;
                total_prop += c.draft_proposed as i64;
                total_acc += c.draft_accepted as i64;
            }
        }

        let n_trials = (runs * timing_indices.len()).max(1) as f64;
        let avg_prefill = total_prefill_ms / n_trials;
        let avg_passes = total_passes as f64 / n_trials;
        let avg_tok_per_pass = total_gen_tok as f64 / (total_passes - (runs * timing_indices.len()) as i64).max(1) as f64;
        let _ = (total_cached_prefix, total_prompt_toks);

        let (base_p50, _, _) = median_and_range(&base_ms);
        let (kv_p50, _, _) = median_and_range(&kv_ms);
        let (spec_p50, spec_lo, spec_hi) = median_and_range(&spec_ms);
        let (long_p50, _, _) = median_and_range(&long_spec_ms);
        let eff_tok_s = if total_decode_ms > 0.0 {
            (total_gen_tok as f64) / (total_decode_ms / 1000.0)
        } else {
            0.0
        };
        let accept_pct = if total_prop > 0 {
            (total_acc as f64) * 100.0 / (total_prop as f64)
        } else {
            0.0
        };

        println!(
            "  => base={base_p50:.1}ms | kv={kv_p50:.1}ms | kv+spec={spec_p50:.1}ms [{spec_lo:.1}..{spec_hi:.1}] ({:.2}x) | 64w={long_p50:.1}ms | prefill={avg_prefill:.1}ms | {eff_tok_s:.0} eff tok/s ({avg_tok_per_pass:.1} tok/pass, {avg_passes:.1} passes) | draft acc={accept_pct:.1}% | exact={} | quality={passed}/{}\n",
            base_p50 / spec_p50.max(0.1),
            exact_all,
            LLM_CASES.len()
        );

        summaries.push(ModelSummary {
            name,
            params_b,
            size_mb,
            base_p50,
            kv_p50,
            spec_p50,
            spec_lo,
            spec_hi,
            long_spec_p50: long_p50,
            eff_tok_s,
            accept_pct,
            exact_match: exact_all,
            quality_pass: passed,
            quality_total: LLM_CASES.len(),
        });
    }

    println!("=== LLM SUMMARY (Metal GPU, KV-Pinned + N-Gram Speculative) ===");
    println!(
        "{:<30} | {:>5} | {:>6} | {:>8} | {:>8} | {:>9} | {:>6} | {:>7} | {:>6} | {:>7}",
        "Model", "Param", "MB", "Base", "KV-Pin", "KV+Spec", "Speed", "Eff t/s", "Acc%", "Quality"
    );
    println!("{}", "-".repeat(118));
    for s in &summaries {
        println!(
            "{:<30} | {:4.2}B | {:5.0}M | {:6.1}ms | {:6.1}ms | {:7.1}ms | {:5.2}x | {:7.0} | {:5.1}% | {:>2}/{:<2} {}",
            &s.name[..s.name.len().min(30)],
            s.params_b,
            s.size_mb,
            s.base_p50,
            s.kv_p50,
            s.spec_p50,
            s.base_p50 / s.spec_p50.max(0.1),
            s.eff_tok_s,
            s.accept_pct,
            s.quality_pass,
            s.quality_total,
            if s.exact_match { "EQ" } else { "DIFF" }
        );
    }
    println!("\n64-word paragraph p50 (KV+Spec):");
    for s in &summaries {
        println!(
            "  {:<30} {:.1} ms (overall range {:.1}..{:.1} ms)",
            s.name, s.long_spec_p50, s.spec_lo, s.spec_hi
        );
    }
    println!("Peak RSS: {:.1} MB\n", current_rss_mb());
    Ok(())
}

pub fn run_e2e_bench(cfg: &Config, runs: usize) -> Result<()> {
    print_system_banner();
    let bench_dir = PathBuf::from("bench_audio");
    let cases = ensure_bench_wavs(&bench_dir)?;
    let pipeline = FastPipeline::from_config(cfg);
    let known = cfg.known_terms();

    let mut asr = crate::asr::build_asr_backend(&cfg.asr, TARGET_SAMPLE_RATE)?;
    let mut llm_pipe = StreamingLlmPipeline::new(cfg);
    if cfg.llm.enabled && llm_pipe.is_model_available() {
        llm_pipe.ensure_loaded()?;
    }

    // Warmup both ASR and Metal LLM
    let _ = asr.transcribe_batch(&cases[0].2, &known);
    llm_pipe.start_session();
    let _ = llm_pipe.finish_clean(LLM_CASES[0].input, &pipeline, &known);

    let pause_ms: usize = std::env::var("CADENT_E2E_PAUSE_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let pause_silence: Vec<f32> = vec![0.0f32; pause_ms * (TARGET_SAMPLE_RATE as usize) / 1000];

    println!(
        "--- End-to-End Release-to-Text Benchmark (ASR='{}' [{}t], LLM='{}' [mode={}, draft={}], pause={}ms, {runs} runs/case) ---\n",
        asr.name(),
        cfg.asr.threads,
        cfg.llm.model_path,
        cfg.llm.mode,
        cfg.llm.spec_draft_max,
        pause_ms,
    );

    let mut all_totals = Vec::new();
    for (cname, _ref_text, samples) in &cases {
        let mut total_ms = Vec::new();
        let mut asr_ms = Vec::new();
        let mut llm_ms = Vec::new();
        let mut piped_last = 0usize;
        let mut final_out = String::new();

        for _ in 0..runs {
            asr.start_session(&known, false)?;
            llm_pipe.start_session();
            // Simulate real-time speech: feed 160ms chunks while streaming LLM cleans
            // stabilized completed sentences in parallel on Metal GPU!
            for chunk in samples.chunks(2560) {
                asr.push_audio(chunk);
                if let Some(partial) = asr.current_partial() {
                    llm_pipe.poll_partial(&partial, &pipeline, &known);
                }
            }
            for chunk in pause_silence.chunks(2560) {
                asr.push_audio(chunk);
                if let Some(partial) = asr.current_partial() {
                    llm_pipe.poll_partial(&partial, &pipeline, &known);
                }
            }
            // Wait for background work that ran during speech before timing Key-Up!
            asr.wait_background_work();
            llm_pipe.wait_background_work();

            // Start Release-to-Text timer at simulated Key-Up!
            let t0 = Instant::now();
            let a = asr.finish_session()?;
            let (after_llm, l_ms, _used, piped) = llm_pipe.finish_clean(&a.text, &pipeline, &known)?;
            let finished = pipeline.finish(&after_llm);
            let tot = t0.elapsed().as_secs_f64() * 1000.0;

            asr_ms.push(a.finalize_ms);
            llm_ms.push(l_ms);
            total_ms.push(tot);
            all_totals.push(tot);
            piped_last = piped;
            final_out = finished;
        }

        let (t_med, t_lo, t_hi) = median_and_range(&total_ms);
        let (a_med, _, _) = median_and_range(&asr_ms);
        let (l_med, _, _) = median_and_range(&llm_ms);
        let piped_note = if piped_last > 0 {
            format!(", {piped_last} sent piped pre-keyup")
        } else {
            String::new()
        };
        println!(
            "  {cname:<12} | TOTAL p50={t_med:6.1}ms [{t_lo:5.1}..{t_hi:5.1}] (asr={a_med:5.1}ms, llm={l_med:5.1}ms{piped_note})\n    -> {:?}",
            final_out
        );
    }
    let (ov_med, ov_lo, ov_hi) = median_and_range(&all_totals);
    println!(
        "\nOverall E2E Release-to-Text p50: {:.1} ms [{:.1}..{:.1} ms] | Peak RSS: {:.1} MB",
        ov_med,
        ov_lo,
        ov_hi,
        current_rss_mb()
    );
    Ok(())
}

/// Sweep Metal speculative draft lengths to find the exact ggml-metal kernel sweet spot.
pub fn run_spec_sweep(cfg: &Config, model_path: &Path, runs: usize) -> Result<()> {
    print_system_banner();
    let mut eng = LlmEngine::load(
        model_path,
        cfg.llm.n_ctx,
        cfg.llm.threads,
        false,
        DEFAULT_SYSTEM_PROMPT,
        true,
    )?;
    let _ = eng.rewrite_raw(LLM_CASES[0].input, 64, true, 8);

    let draft_vals = [0i32, 3, 5, 7, 8, 10, 12, 15, 16, 20, 24, 30];
    let timing_indices = [0usize, 1, 5, 8];
    println!(
        "=== Metal Speculative Draft Length Sweep ({}, {runs} interleaved runs) ===",
        model_path.file_name().unwrap_or_default().to_string_lossy()
    );
    println!(
        "{:>6} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {:>7} | {:>6}",
        "Draft", "All p50", "18w p50", "64w p50", "ms/pass", "tok/pass", "Eff t/s", "Acc%"
    );
    println!("{}", "-".repeat(82));

    let mut all_ms: Vec<Vec<f64>> = vec![vec![]; draft_vals.len()];
    let mut short_ms: Vec<Vec<f64>> = vec![vec![]; draft_vals.len()];
    let mut long_ms: Vec<Vec<f64>> = vec![vec![]; draft_vals.len()];
    let mut tot_gen: Vec<i64> = vec![0; draft_vals.len()];
    let mut tot_dec: Vec<f64> = vec![0.0; draft_vals.len()];
    let mut tot_pass: Vec<i64> = vec![0; draft_vals.len()];
    let mut tot_prop: Vec<i64> = vec![0; draft_vals.len()];
    let mut tot_acc: Vec<i64> = vec![0; draft_vals.len()];

    for _r in 0..runs {
        for &ci in &timing_indices {
            let case = &LLM_CASES[ci];
            let max_tok = ((case.input.split_whitespace().count() as f64) * 1.8 + 24.0) as i32;
            for (di, &d) in draft_vals.iter().enumerate() {
                let m = eng.rewrite_raw(case.input, max_tok, true, d)?;
                all_ms[di].push(m.total_ms);
                if ci == 8 {
                    long_ms[di].push(m.total_ms);
                } else {
                    short_ms[di].push(m.total_ms);
                }
                tot_gen[di] += m.generated_tokens as i64;
                tot_dec[di] += m.decode_ms;
                tot_pass[di] += (m.forward_passes - 1).max(1) as i64;
                tot_prop[di] += m.draft_proposed as i64;
                tot_acc[di] += m.draft_accepted as i64;
            }
        }
    }

    for (di, &d) in draft_vals.iter().enumerate() {
        let (a50, _, _) = median_and_range(&all_ms[di]);
        let (s50, _, _) = median_and_range(&short_ms[di]);
        let (l50, _, _) = median_and_range(&long_ms[di]);
        let ms_per_pass = tot_dec[di] / tot_pass[di].max(1) as f64;
        let tok_per_pass = tot_gen[di] as f64 / tot_pass[di].max(1) as f64;
        let eff_ts = tot_gen[di] as f64 / (tot_dec[di] / 1000.0).max(1e-6);
        let acc = if tot_prop[di] > 0 {
            tot_acc[di] as f64 * 100.0 / tot_prop[di] as f64
        } else {
            0.0
        };
        println!(
            "{d:>6} | {a50:7.1}ms | {s50:7.1}ms | {l50:7.1}ms | {ms_per_pass:6.2}ms | {tok_per_pass:8.2} | {eff_ts:7.0} | {acc:5.1}%"
        );
    }
    Ok(())
}

/// Sweep ONNX Runtime thread counts on Nemotron INT8, Parakeet EOU INT8, and Parakeet TDT INT8.
pub fn run_asr_thread_sweep(cfg: &Config, runs: usize) -> Result<()> {
    print_system_banner();
    let bench_dir = PathBuf::from("bench_audio");
    let cases = ensure_bench_wavs(&bench_dir)?;
    let hints = vec!["Cadent".into(), "Parakeet".into(), "Nemotron".into()];
    let thread_counts = [1usize, 2, 4, 6, 8, 10];

    println!("=== ASR ONNX Thread Sweep ({runs} runs/case on medium_work 7.0s + long_paused 13.7s) ===\n");
    println!(
        "{:<24} | {:>7} | {:>10} | {:>10} | {:>8}",
        "Engine", "Threads", "7s tail", "14s tail", "RTF p50"
    );
    println!("{}", "-".repeat(70));

    let n_int8 = resolve_model_path("nemotron-speech-streaming-en-0.6b-int8");
    let eou_int8 = resolve_model_path("parakeet-realtime-eou-120m-int8");
    let p_dir = resolve_model_path(&cfg.asr.parakeet_model_dir);

    for &t in &thread_counts {
        if n_int8.exists() {
            if let Ok(mut b) = NemotronStreamingBackend::load(&n_int8, t, &cfg.asr.locale) {
                let mut m7 = vec![];
                let mut m14 = vec![];
                let mut rtfs = vec![];
                for _ in 0..runs {
                    for (idx, dst) in [(1usize, &mut m7), (4usize, &mut m14)] {
                        let s = &cases[idx].2;
                        let dur = s.len() as f64 / TARGET_SAMPLE_RATE as f64;
                        let tw = Instant::now();
                        b.start_session(&hints, false)?;
                        for c in s.chunks(2560) {
                            b.push_audio(c);
                        }
                        let out = b.finish_session()?;
                        rtfs.push(tw.elapsed().as_secs_f64() / dur);
                        dst.push(out.finalize_ms);
                    }
                }
                println!(
                    "{:<24} | {:>7} | {:8.1}ms | {:8.1}ms | {:7.3}x",
                    "nemotron-0.6b-int8",
                    t,
                    median_and_range(&m7).0,
                    median_and_range(&m14).0,
                    median_and_range(&rtfs).0
                );
            }
        }
        if eou_int8.exists() {
            if let Ok(mut b) = ParakeetEouBackend::load(&eou_int8, t) {
                let mut m7 = vec![];
                let mut m14 = vec![];
                let mut rtfs = vec![];
                for _ in 0..runs {
                    for (idx, dst) in [(1usize, &mut m7), (4usize, &mut m14)] {
                        let s = &cases[idx].2;
                        let dur = s.len() as f64 / TARGET_SAMPLE_RATE as f64;
                        let tw = Instant::now();
                        b.start_session(&hints, false)?;
                        for c in s.chunks(2560) {
                            b.push_audio(c);
                        }
                        let out = b.finish_session()?;
                        rtfs.push(tw.elapsed().as_secs_f64() / dur);
                        dst.push(out.finalize_ms);
                    }
                }
                println!(
                    "{:<24} | {:>7} | {:8.1}ms | {:8.1}ms | {:7.3}x",
                    "parakeet-eou-120m-int8",
                    t,
                    median_and_range(&m7).0,
                    median_and_range(&m14).0,
                    median_and_range(&rtfs).0
                );
            }
        }
        if p_dir.exists() {
            if let Ok(mut b) = ParakeetTdtBackend::load(&p_dir, t, true, 0.012, 240) {
                let mut m7 = vec![];
                let mut m14 = vec![];
                let mut rtfs = vec![];
                for _ in 0..runs {
                    for (idx, dst) in [(1usize, &mut m7), (4usize, &mut m14)] {
                        let s = &cases[idx].2;
                        let dur = s.len() as f64 / TARGET_SAMPLE_RATE as f64;
                        let tw = Instant::now();
                        b.start_session(&hints, false)?;
                        for c in s.chunks(2560) {
                            b.push_audio(c);
                        }
                        b.wait_background_work();
                        let out = b.finish_session()?;
                        rtfs.push(tw.elapsed().as_secs_f64() / dur);
                        dst.push(out.finalize_ms);
                    }
                }
                println!(
                    "{:<24} | {:>7} | {:8.1}ms | {:8.1}ms | {:7.3}x",
                    "parakeet-tdt-vad(240ms)",
                    t,
                    median_and_range(&m7).0,
                    median_and_range(&m14).0,
                    median_and_range(&rtfs).0
                );
            }
        }
    }
    Ok(())
}

/// Rigorous paper-grade ablation of Cross-Modal Speculative Co-Execution:
/// M0 (Baseline) -> M1 (+KV-Pin) -> M2 (+SubTile + Raw N-Gram Spec) ->
/// M3 (+LCP KV Reuse + Dual-Regime B=16/8 Output-Space Spec on hard 0ms cutoff, last 3 words at key-up!) ->
/// M4 (+Anticipatory Cache Hit on natural 160ms+ pause).
/// Verifies 100% bit-exact greedy equivalence even under retroactive self-correction!
pub fn run_coexec_ablation(cfg: &Config, model_path: &Path, runs: usize) -> Result<()> {
    print_system_banner();
    let mut eng = LlmEngine::load(
        model_path,
        cfg.llm.n_ctx,
        cfg.llm.threads,
        false,
        DEFAULT_SYSTEM_PROMPT,
        true,
    )?;
    let _ = eng.rewrite_raw(LLM_CASES[0].input, 64, true, 7);

    let cases: &[(&str, &str, &str)] = &[
        (
            "fillers_18w",
            "um so like can you send the quarterly deck to Sarah before Friday afternoon",
            "um so like can you send the quarterly deck to Sarah before Friday afternoon you know if that works",
        ),
        (
            "tech_25w",
            "We moved the inference loop to Rust with CoreAudio, Metal Flash Attention, and a lock free ring buffer to drop latency",
            "We moved the inference loop to Rust with CoreAudio, Metal Flash Attention, and a lock free ring buffer to drop latency under 50 milliseconds",
        ),
        (
            "retro_self_correct",
            "let's schedule the design review for Tuesday at 3:30 pm",
            "let's schedule the design review for Tuesday at 3:30 pm wait no Thursday",
        ),
        (
            "code_terms_18w",
            "um we replaced PyObjC with a tiny Objective-C bridge and a lock-free ringbuf",
            "um we replaced PyObjC with a tiny Objective-C bridge and a lock-free ringbuf in Rust for CGEventTap",
        ),
        (
            "long_64w",
            "um so when we tested the dictation pipeline on an Apple Silicon MacBook Air with sixteen gigabytes of unified memory we found that keeping the system prompt pinned in the Metal KV cache and using raw transcript n gram speculative decoding cut reformatting latency by more than three times while keeping the exact same greedy output and keeping peak memory",
            "um so when we tested the dictation pipeline on an Apple Silicon MacBook Air with sixteen gigabytes of unified memory we found that keeping the system prompt pinned in the Metal KV cache and using raw transcript n gram speculative decoding cut reformatting latency by more than three times while keeping the exact same greedy output and keeping peak memory well under two gigabytes",
        ),
        (
            "para_140w",
            "um so when we profiled Apple Silicon Metal four kernels on the M5 Pro we discovered a sharp two point four times latency cliff at batch size seventeen where the matrix vector kernel switches to sixty four row tensor tiles and creates a non monotonic dead zone between seventeen and thirty two tokens meanwhile pinning the Nemotron streaming encoder strictly to the Apple Neural Engine leaves one hundred percent of the Metal GPU completely idle during speech so our co execution runtime speculatively pre generates cleaned output drafts on growing partials and then fuses the final prompt delta together with the entire pre cleaned output stream into one single causal forward pass verifying over a hundred tokens at once with bit exact greedy equivalence and zero accuracy loss",
            "um so when we profiled Apple Silicon Metal four kernels on the M5 Pro we discovered a sharp two point four times latency cliff at batch size seventeen where the matrix vector kernel switches to sixty four row tensor tiles and creates a non monotonic dead zone between seventeen and thirty two tokens meanwhile pinning the Nemotron streaming encoder strictly to the Apple Neural Engine leaves one hundred percent of the Metal GPU completely idle during speech so our co execution runtime speculatively pre generates cleaned output drafts on growing partials and then fuses the final prompt delta together with the entire pre cleaned output stream into one single causal forward pass verifying over a hundred tokens at once with bit exact greedy equivalence and zero accuracy loss on every test case",
        ),
    ];

    println!(
        "=== Cross-Modal Speculative Co-Execution Ablation ({}, {runs} interleaved runs/case) ===\n",
        model_path.file_name().unwrap_or_default().to_string_lossy()
    );
    println!(
        "{:<18} | {:>8} | {:>8} | {:>8} | {:>10} | {:>9} | {:>6} | {:>7} | {:>6}",
        "Case", "M0 Base", "M1 KV", "M2 RawSp", "M3 CoExec", "M4 Hit", "Gain", "Eff t/s", "Exact"
    );
    println!("{}", "-".repeat(106));

    let mut all_m0 = vec![];
    let mut all_m1 = vec![];
    let mut all_m2 = vec![];
    let mut all_m3 = vec![];
    let mut all_m4 = vec![];
    let mut exact_all = true;

    for &(name, partial, final_raw) in cases {
        let max_tok = ((final_raw.split_whitespace().count() as f64) * 1.8 + 24.0) as i32;
        let mut t0 = vec![];
        let mut t1 = vec![];
        let mut t2 = vec![];
        let mut t3 = vec![];
        let mut t4 = vec![];
        let mut m3_gen = 0i64;
        let mut m3_tot_ms = 0.0f64;
        let mut m3_prefill_ms = 0.0f64;
        let mut m3_decode_ms = 0.0f64;
        let mut m3_passes = 0i64;
        let mut m3_acc = 0i64;
        let mut m3_prop = 0i64;
        let mut case_eq = true;

        for _ in 0..runs {
            eng.reset_prior();
            let r0 = eng.rewrite_raw(final_raw, max_tok, false, 0)?;
            let r1 = eng.rewrite_raw(final_raw, max_tok, true, 0)?;
            let r2 = eng.rewrite_raw(final_raw, max_tok, true, 7)?;

            // Simulate idle Metal GPU pre-generation on partial BEFORE key-up
            eng.reset_prior();
            let _pre = eng.rewrite_coexec(partial, max_tok, true, 7, true)?;
            // M3: Hard 0ms-pause key-up (final 3-4 words arrive at key-up!)
            let r3 = eng.rewrite_coexec(final_raw, max_tok, true, 7, true)?;
            // M4: Anticipatory hit (user paused 160ms+ after last word before lifting key!)
            let r4 = eng.rewrite_coexec(final_raw, max_tok, true, 7, true)?;

            if r3.text != r0.text || r4.text != r0.text {
                case_eq = false;
                exact_all = false;
                println!("  [DIFF {name}]\n    M0: {:?}\n    M3: {:?}", r0.text, r3.text);
            }

            t0.push(r0.total_ms);
            t1.push(r1.total_ms);
            t2.push(r2.total_ms);
            t3.push(r3.total_ms);
            t4.push(r4.total_ms);
            all_m0.push(r0.total_ms);
            all_m1.push(r1.total_ms);
            all_m2.push(r2.total_ms);
            all_m3.push(r3.total_ms);
            all_m4.push(r4.total_ms);

            m3_gen += r3.generated_tokens as i64;
            m3_tot_ms += r3.total_ms;
            m3_prefill_ms += r3.prefill_ms;
            m3_decode_ms += r3.decode_ms;
            m3_passes += r3.forward_passes as i64;
            m3_acc += r3.draft_accepted as i64;
            m3_prop += r3.draft_proposed as i64;
        }

        let (p0, _, _) = median_and_range(&t0);
        let (p1, _, _) = median_and_range(&t1);
        let (p2, _, _) = median_and_range(&t2);
        let (p3, _, _) = median_and_range(&t3);
        let (p4, _, _) = median_and_range(&t4);
        let eff_ts = m3_gen as f64 / (m3_tot_ms / 1000.0).max(1e-6);
        let acc_pct = if m3_prop > 0 { m3_acc as f64 * 100.0 / m3_prop as f64 } else { 0.0 };
        println!(
            "{name:<18} | {p0:6.1}ms | {p1:6.1}ms | {p2:6.1}ms | {p3:8.1}ms | {p4:7.2}ms | {:5.1}x | {:7.0} | {:>6}",
            p0 / p3.max(0.1),
            eff_ts,
            if case_eq { "EQ" } else { "DIFF" }
        );
        println!(
            "    M3 detail: pass0_spfv={:.1}ms, extra_dec={:.1}ms, {:.1} TOTAL passes, draft_acc={:.1}% ({}/{})",
            m3_prefill_ms / runs as f64,
            m3_decode_ms / runs as f64,
            m3_passes as f64 / runs as f64,
            acc_pct,
            m3_acc / runs as i64,
            m3_prop / runs as i64
        );
    }

    let (o0, _, _) = median_and_range(&all_m0);
    let (o1, _, _) = median_and_range(&all_m1);
    let (o2, _, _) = median_and_range(&all_m2);
    let (o3, o3_lo, o3_hi) = median_and_range(&all_m3);
    let (o4, _, _) = median_and_range(&all_m4);
    println!("{}", "-".repeat(106));
    println!(
        "{:<18} | {o0:6.1}ms | {o1:6.1}ms | {o2:6.1}ms | {o3:8.1}ms | {o4:7.2}ms | {:5.1}x |   range [{o3_lo:.1}..{o3_hi:.1}] | {}",
        "OVERALL p50",
        o0 / o3.max(0.1),
        if exact_all { "100% EQ" } else { "DIFF" }
    );
    Ok(())
}

fn word_edit_distance(reference: &str, hypothesis: &str) -> (usize, usize) {
    let r = normalize_for_wer(reference);
    let h = normalize_for_wer(hypothesis);
    let m = r.len();
    let n = h.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m { dp[i][0] = i; }
    for j in 0..=n { dp[0][j] = j; }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if r[i - 1] == h[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    (dp[m][n], m)
}

fn percentile(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() { return 0.0; }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
    v[idx.min(v.len() - 1)]
}

fn bootstrap_wer_ci(pairs: &[(usize, usize)], iters: usize) -> (f64, f64) {
    if pairs.is_empty() {
        return (0.0, 0.0);
    }
    let n = pairs.len();
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut vals = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut ed = 0usize;
        let mut wd = 0usize;
        for _ in 0..n {
            // xorshift64*
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let idx = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % n;
            ed += pairs[idx].0;
            wd += pairs[idx].1;
        }
        vals.push(ed as f64 * 100.0 / wd.max(1) as f64);
    }
    (percentile(&vals, 0.025), percentile(&vals, 0.975))
}

fn bootstrap_median_ci(vals: &[f64], iters: usize) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len();
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut meds = Vec::with_capacity(iters);
    let mut sample = Vec::with_capacity(n);
    for _ in 0..iters {
        sample.clear();
        for _ in 0..n {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let idx = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % n;
            sample.push(vals[idx]);
        }
        meds.push(percentile(&sample, 0.50));
    }
    (percentile(&meds, 0.025), percentile(&meds, 0.975))
}

/// Real human speech evaluation on any TSV corpus dir (id\twav\tref[...]).
/// Reports Micro-WER with 1,000-resample 95% Bootstrap CI, Tail p50/p95/p99, and RTF.
pub fn run_corpus_bench(cfg: &Config, corpus_dir: &Path, max_utts: usize) -> Result<()> {
    print_system_banner();
    let manifest_path = corpus_dir.join("manifest.tsv");
    if !manifest_path.exists() {
        anyhow::bail!("missing {}", manifest_path.display());
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let entries: Vec<(&str, &str, &str)> = raw
        .lines()
        .filter_map(|l| {
            let mut it = l.split('\t');
            Some((it.next()?, it.next()?, it.next()?))
        })
        .collect();
    let take_n = if max_utts == 0 {
        entries.len()
    } else {
        max_utts.min(entries.len())
    };

    let mut utts: Vec<(String, String, Vec<f32>)> = Vec::with_capacity(take_n);
    let mut total_audio_s = 0.0f64;
    let mut total_ref_words = 0usize;
    for &(id, wav, text) in entries.iter().take(take_n) {
        let samples = read_wav_16k(&corpus_dir.join(wav))?;
        total_audio_s += samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
        total_ref_words += normalize_for_wer(text).len();
        utts.push((id.to_string(), text.to_string(), samples));
    }
    println!(
        "=== Real Human Speech Benchmark: {} ({} utterances, {:.1}s audio, {} words) ===\n",
        corpus_dir.display(),
        utts.len(),
        total_audio_s,
        total_ref_words
    );

    let mut backends: Vec<(String, Box<dyn AsrBackend>)> = Vec::new();
    let ane_dir = resolve_model_path(&cfg.asr.coreml_nemotron_dir);
    if ane_dir.exists() {
        if let Ok(b) = CoreMlNemotronBackend::load(&ane_dir) {
            let label = if std::env::var("CADENT_ANE_NO_CACHE_DROP").as_deref() == Ok("1") {
                "nemotron-ane-RAW (no drop)"
            } else {
                "nemotron-ane (cache_drop=1)"
            };
            backends.push((label.into(), Box::new(b)));
        }
    }
    let n_int8 = resolve_model_path("nemotron-speech-streaming-en-0.6b-int8");
    if n_int8.exists() && std::env::var("CADENT_ANE_ONLY").as_deref() != Ok("1") {
        if let Ok(b) = NemotronStreamingBackend::load(&n_int8, cfg.asr.threads, &cfg.asr.locale) {
            backends.push(("nemotron-0.6b-int8 (6t)".into(), Box::new(b)));
        }
    }
    let p_dir = resolve_model_path(&cfg.asr.parakeet_model_dir);
    if p_dir.exists() && std::env::var("CADENT_ANE_ONLY").as_deref() != Ok("1") {
        if let Ok(b) = ParakeetTdtBackend::load(
            &p_dir,
            cfg.asr.threads,
            true,
            cfg.asr.vad_energy_threshold,
            cfg.asr.vad_pause_ms,
        ) {
            backends.push(("parakeet-tdt-vad (6t)".into(), Box::new(b)));
        }
    }
    let eou_int8 = resolve_model_path("parakeet-realtime-eou-120m-int8");
    if eou_int8.exists() && std::env::var("CADENT_ANE_ONLY").as_deref() != Ok("1") {
        if let Ok(b) = ParakeetEouBackend::load(&eou_int8, cfg.asr.threads) {
            backends.push(("parakeet-eou-120m-int8".into(), Box::new(b)));
        }
    }

    let hints: Vec<String> = vec![];
    println!(
        "{:<28} | {:>8} | {:>8} | {:>8} | {:>9} | {:>15} | {:>7} | {:>10}",
        "Engine", "Tail p50", "Tail p95", "Tail p99", "Micro WER", "95% Boot CI", "RTF p50", "Edits/Words"
    );
    println!("{}", "-".repeat(110));

    for (label, backend) in &mut backends {
        let _ = backend.transcribe_batch(&utts[0].2, &hints);
        let mut tails = Vec::with_capacity(utts.len());
        let mut rtfs = Vec::with_capacity(utts.len());
        let mut pairs = Vec::with_capacity(utts.len());
        let mut tot_edits = 0usize;
        let mut tot_words = 0usize;

        for (_id, ref_text, samples) in &utts {
            let dur = samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
            let tw = Instant::now();
            backend.start_session(&hints, false)?;
            for chunk in samples.chunks(2560) {
                backend.push_audio(chunk);
            }
            backend.wait_background_work();
            let out = backend.finish_session()?;
            let wall = tw.elapsed().as_secs_f64();
            tails.push(out.finalize_ms);
            rtfs.push(wall / dur.max(0.01));
            let (ed, nw) = word_edit_distance(ref_text, &out.text);
            pairs.push((ed, nw));
            tot_edits += ed;
            tot_words += nw;
        }
        let p50 = percentile(&tails, 0.50);
        let p95 = percentile(&tails, 0.95);
        let p99 = percentile(&tails, 0.99);
        let rtf50 = percentile(&rtfs, 0.50);
        let micro_wer = (tot_edits as f64) * 100.0 / (tot_words.max(1) as f64);
        let (ci_lo, ci_hi) = bootstrap_wer_ci(&pairs, 1000);
        println!(
            "{label:<28} | {p50:6.1}ms | {p95:6.1}ms | {p99:6.1}ms | {micro_wer:8.2}% | [{ci_lo:5.2}..{ci_hi:5.2}]% | {rtf50:6.3}x | {tot_edits}/{tot_words}"
        );
    }
    println!("\nPeak RSS: {:.1} MB", current_rss_mb());
    Ok(())
}

/// Real human speech evaluation on LibriSpeech test-clean (backwards-compatible wrapper).
pub fn run_librispeech_bench(cfg: &Config, max_utts: usize) -> Result<()> {
    let preferred = PathBuf::from("bench_audio/librispeech_clean");
    let dir = if preferred.exists() {
        preferred
    } else {
        PathBuf::from("bench_audio/librispeech")
    };
    run_corpus_bench(cfg, &dir, max_utts)
}

/// Large-scale real human DisfluencySpeech (Switchboard-derived) evaluation:
/// Part A: Oracle text SPFV ablation (M0..M4, 1-pass rate, exact EQ, cleanup WER vs gold transcript_c)
/// Part B: Real-audio streaming E2E + SpecPreGen cadence Pareto frontier (latency vs GPU duty cycle!)
pub fn run_disfluency_bench(cfg: &Config, model_path: &Path, max_utts: usize) -> Result<()> {
    print_system_banner();
    let ds_dir = PathBuf::from("bench_audio/disfluency_speech");
    let manifest_path = ds_dir.join("manifest.tsv");
    if !manifest_path.exists() {
        anyhow::bail!("missing {}", manifest_path.display());
    }
    let raw = std::fs::read_to_string(&manifest_path)?;
    let mut rows: Vec<(String, String, String, String)> = Vec::new();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 4 {
            let ta = cols[2].trim();
            let tc = cols[3].trim();
            if ta.split_whitespace().count() >= 6 && tc.split_whitespace().count() >= 4 {
                rows.push((cols[0].into(), cols[1].into(), ta.into(), tc.into()));
            }
        }
    }
    if max_utts > 0 && rows.len() > max_utts {
        rows.truncate(max_utts);
    }
    let pipeline = FastPipeline::from_config(cfg);
    let known = cfg.known_terms();

    // --- PART A: Large-Scale Oracle-Text SPFV Ablation + Real Human Disfluency Cleanup WER ---
    let mut eng = LlmEngine::load(
        model_path,
        cfg.llm.n_ctx,
        cfg.llm.threads,
        false,
        DEFAULT_SYSTEM_PROMPT,
        true,
    )?;
    let _ = eng.rewrite_raw(LLM_CASES[0].input, 64, true, 7);

    let mut m0_ms = Vec::with_capacity(rows.len());
    let mut m2_ms = Vec::with_capacity(rows.len());
    let mut m3_ms = Vec::with_capacity(rows.len());
    let mut m4_ms = Vec::with_capacity(rows.len());
    let mut m3_passes = Vec::with_capacity(rows.len());
    let mut one_pass_cnt = 0usize;
    let mut exact_cnt = 0usize;
    let mut tot_prop = 0i64;
    let mut tot_acc = 0i64;
    let mut tot_gen = 0i64;
    let mut tot_m3_ms = 0.0f64;

    let mut raw_pairs = Vec::with_capacity(rows.len());
    let mut regex_pairs = Vec::with_capacity(rows.len());
    let mut llm_pairs = Vec::with_capacity(rows.len());

    for (_uid, _wav, ta, tc) in &rows {
        let words: Vec<&str> = ta.split_whitespace().collect();
        let split_at = words.len().saturating_sub(3).max(3);
        let partial = words[..split_at].join(" ");
        let max_tok = ((words.len() as f64) * 1.8 + 24.0) as i32;

        eng.reset_prior();
        let r0 = eng.rewrite_raw(ta, max_tok, false, 0)?;
        let r2 = eng.rewrite_raw(ta, max_tok, true, 7)?;
        eng.reset_prior();
        let _pre = eng.rewrite_coexec(&partial, max_tok, true, 7, true)?;
        let r3 = eng.rewrite_coexec(ta, max_tok, true, 7, true)?;
        let r4 = eng.rewrite_coexec(ta, max_tok, true, 7, true)?;

        if r3.text == r0.text && r4.text == r0.text {
            exact_cnt += 1;
        }
        if r3.forward_passes == 1 {
            one_pass_cnt += 1;
        }
        m0_ms.push(r0.total_ms);
        m2_ms.push(r2.total_ms);
        m3_ms.push(r3.total_ms);
        m4_ms.push(r4.total_ms);
        m3_passes.push(r3.forward_passes as f64);
        tot_prop += r3.draft_proposed as i64;
        tot_acc += r3.draft_accepted as i64;
        tot_gen += r3.generated_tokens as i64;
        tot_m3_ms += r3.total_ms;

        let regex_out = pipeline.finish(&pipeline.prepare(ta, &known));
        let llm_out = pipeline.finish(&r3.text);
        raw_pairs.push(word_edit_distance(tc, ta));
        regex_pairs.push(word_edit_distance(tc, &regex_out));
        llm_pairs.push(word_edit_distance(tc, &llm_out));
    }

    let calc_wer = |ps: &[(usize, usize)]| -> (f64, f64, f64) {
        let ed: usize = ps.iter().map(|x| x.0).sum();
        let wd: usize = ps.iter().map(|x| x.1).sum();
        let (lo, hi) = bootstrap_wer_ci(ps, 1000);
        (ed as f64 * 100.0 / wd.max(1) as f64, lo, hi)
    };
    let (raw_w, raw_lo, raw_hi) = calc_wer(&raw_pairs);
    let (reg_w, reg_lo, reg_hi) = calc_wer(&regex_pairs);
    let (llm_w, llm_lo, llm_hi) = calc_wer(&llm_pairs);
    let (m0_p50, m0_p95) = (percentile(&m0_ms, 0.50), percentile(&m0_ms, 0.95));
    let (m2_p50, m2_p95) = (percentile(&m2_ms, 0.50), percentile(&m2_ms, 0.95));
    let (m3_p50, m3_p95) = (percentile(&m3_ms, 0.50), percentile(&m3_ms, 0.95));
    let (m3_ci_lo, m3_ci_hi) = bootstrap_median_ci(&m3_ms, 1000);
    let m4_p50 = percentile(&m4_ms, 0.50);
    let acc_pct = if tot_prop > 0 { tot_acc as f64 * 100.0 / tot_prop as f64 } else { 0.0 };
    let eff_ts = tot_gen as f64 / (tot_m3_ms / 1000.0).max(1e-6);

    println!(
        "=== DisfluencySpeech Part A: Real Human Disfluency SPFV & Cleanup Eval ({} utterances, {}) ===\n",
        rows.len(),
        model_path.file_name().unwrap_or_default().to_string_lossy()
    );
    println!("  Latency (hard 0ms last-3-words cutoff across {} real human disfluent sentences):", rows.len());
    println!("    M0 Base  : p50={m0_p50:6.1}ms | p95={m0_p95:6.1}ms");
    println!("    M2 RawSp : p50={m2_p50:6.1}ms | p95={m2_p95:6.1}ms ({:.2}x)", m0_p50 / m2_p50.max(0.1));
    println!("    M3 SPFV  : p50={m3_p50:6.1}ms [95% CI {m3_ci_lo:.1}..{m3_ci_hi:.1}] | p95={m3_p95:6.1}ms ({:.2}x vs M0, {:.2}x vs M2)", m0_p50 / m3_p50.max(0.1), m2_p50 / m3_p50.max(0.1));
    println!("    M4 Hit   : p50={m4_p50:6.2}ms");
    println!(
        "    SPFV stats: 1-pass={one_pass_cnt}/{} ({:.1}%), avg_passes={:.2}, draft_acc={acc_pct:.1}% ({tot_acc}/{tot_prop}), eff_tok/s={eff_ts:.0}, exact_EQ={exact_cnt}/{} ({:.1}%)",
        rows.len(),
        one_pass_cnt as f64 * 100.0 / rows.len().max(1) as f64,
        m3_passes.iter().sum::<f64>() / m3_passes.len().max(1) as f64,
        rows.len(),
        exact_cnt as f64 * 100.0 / rows.len().max(1) as f64
    );
    println!("\n  Disfluency Cleanup Micro-WER vs. Gold Human Cleaned Text (transcript_c):");
    println!("    Raw Disfluent (transcript_a) : {raw_w:5.2}% [95% CI {raw_lo:.2}..{raw_hi:.2}%]");
    println!("    Deterministic Regex Only     : {reg_w:5.2}% [95% CI {reg_lo:.2}..{reg_hi:.2}%]");
    println!("    Cadent LLM ({:<16}): {llm_w:5.2}% [95% CI {llm_lo:.2}..{llm_hi:.2}%]",
             &model_path.file_name().unwrap_or_default().to_string_lossy()[..model_path.file_name().unwrap_or_default().to_string_lossy().len().min(16)]);

    // Drop Part A engine before Part B so RSS reflects single-instance deployment
    drop(eng);

    if std::env::var("CADENT_DISFL_PART_A_ONLY").as_deref() == Ok("1") {
        return Ok(());
    }

    // --- PART B: Real-Audio Streaming E2E + SpecPreGen Cadence Pareto Frontier ---
    let mut audio_utts = Vec::new();
    let mut total_audio_ms = 0.0f64;
    for (uid, wav, _ta, tc) in rows.iter().take(50) {
        let s = read_wav_16k(&ds_dir.join(wav))?;
        total_audio_ms += (s.len() as f64 / TARGET_SAMPLE_RATE as f64) * 1000.0;
        audio_utts.push((uid.clone(), tc.clone(), s));
    }
    let mut cfg_b = cfg.clone();
    let abs_model = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    cfg_b.llm.model_path = abs_model.to_string_lossy().to_string();
    cfg_b.llm.mode = "always".into();
    let mut asr = crate::asr::build_asr_backend(&cfg_b.asr, TARGET_SAMPLE_RATE)?;
    let mut llm_pipe = StreamingLlmPipeline::new(&cfg_b);
    llm_pipe.ensure_loaded()?;
    let _ = asr.transcribe_batch(&audio_utts[0].2, &known);

    let policies: &[(&str, usize, bool)] = &[
        ("Disabled (M2 only)", 0, false),
        ("Pause-only (160ms)", 0, true),
        ("Every 8 words + pause", 8, true),
        ("Every 4 words + pause", 4, true),
        ("Every 2 words + pause", 2, true),
        ("Every 1 word  + pause", 1, true),
    ];

    println!(
        "\n=== DisfluencySpeech Part B: SpecPreGen Cadence Pareto Frontier ({} real human WAVs, {:.1}s audio, ASR='{}') ===\n",
        audio_utts.len(),
        total_audio_ms / 1000.0,
        asr.name()
    );
    println!(
        "{:<24} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8}",
        "SpecPreGen Policy", "0ms p50", "0ms p95", "0msRatio", "280 p50", "280 p95", "280Ratio", "280ASR", "280LLM"
    );
    println!("{}", "-".repeat(114));

    let sil_280 = vec![0.0f32; 280 * (TARGET_SAMPLE_RATE as usize) / 1000];
    let total_audio_280_ms = total_audio_ms + (audio_utts.len() as f64) * 280.0;
    for &(pname, cadence, pause_trig) in policies {
        llm_pipe.set_spec_policy(cadence, pause_trig);
        let mut lat0 = Vec::with_capacity(audio_utts.len());
        let mut lat280 = Vec::with_capacity(audio_utts.len());
        let mut asr280 = Vec::with_capacity(audio_utts.len());
        let mut llm280 = Vec::with_capacity(audio_utts.len());
        let mut tot_bg_gpu_0 = 0.0f64;
        let mut tot_bg_gpu_280 = 0.0f64;

        for (_uid, _tc, samples) in &audio_utts {
            // 0ms post-drain finalization run
            asr.start_session(&known, false)?;
            llm_pipe.start_session();
            for chunk in samples.chunks(2560) {
                asr.push_audio(chunk);
                if let Some(p) = asr.current_partial() {
                    llm_pipe.poll_partial(&p, &pipeline, &known);
                }
            }
            asr.wait_background_work();
            llm_pipe.wait_background_work();
            let (bg_ms, _calls) = llm_pipe.session_bg_gpu_stats();
            tot_bg_gpu_0 += bg_ms;

            let t0 = Instant::now();
            let a = asr.finish_session()?;
            let (after_llm, _, _, _) = llm_pipe.finish_clean(&a.text, &pipeline, &known)?;
            let _fin = pipeline.finish(&after_llm);
            lat0.push(t0.elapsed().as_secs_f64() * 1000.0);

            // 280ms post-drain finalization run
            asr.start_session(&known, false)?;
            llm_pipe.start_session();
            for chunk in samples.chunks(2560) {
                asr.push_audio(chunk);
                if let Some(p) = asr.current_partial() {
                    llm_pipe.poll_partial(&p, &pipeline, &known);
                }
            }
            for chunk in sil_280.chunks(2560) {
                asr.push_audio(chunk);
                if let Some(p) = asr.current_partial() {
                    llm_pipe.poll_partial(&p, &pipeline, &known);
                }
            }
            asr.wait_background_work();
            llm_pipe.wait_background_work();
            let (bg_ms_280, _calls_280) = llm_pipe.session_bg_gpu_stats();
            tot_bg_gpu_280 += bg_ms_280;

            let t1 = Instant::now();
            let a1 = asr.finish_session()?;
            let (after_llm1, l1_ms, _, _) = llm_pipe.finish_clean(&a1.text, &pipeline, &known)?;
            let _fin1 = pipeline.finish(&after_llm1);
            lat280.push(t1.elapsed().as_secs_f64() * 1000.0);
            asr280.push(a1.finalize_ms);
            llm280.push(l1_ms);
        }

        let ratio_0 = tot_bg_gpu_0 * 100.0 / total_audio_ms.max(1.0);
        let ratio_280 = tot_bg_gpu_280 * 100.0 / total_audio_280_ms.max(1.0);
        println!(
            "{pname:<24} | {:6.1}ms | {:6.1}ms | {:7.2}% | {:6.1}ms | {:6.1}ms | {:7.2}% | {:6.1}ms | {:6.1}ms",
            percentile(&lat0, 0.50),
            percentile(&lat0, 0.95),
            ratio_0,
            percentile(&lat280, 0.50),
            percentile(&lat280, 0.95),
            ratio_280,
            percentile(&asr280, 0.50),
            percentile(&llm280, 0.50),
        );
    }
    println!("\nPeak RSS: {:.1} MB", current_rss_mb());
    Ok(())
}

/// Sweep natural finger-lift pauses (0..320ms) end-to-end and report exact latency curve.
pub fn run_pause_curve_bench(cfg: &Config, runs: usize) -> Result<()> {
    print_system_banner();
    let bench_dir = PathBuf::from("bench_audio");
    let cases = ensure_bench_wavs(&bench_dir)?;
    let pipeline = FastPipeline::from_config(cfg);
    let known = cfg.known_terms();

    let mut asr = crate::asr::build_asr_backend(&cfg.asr, TARGET_SAMPLE_RATE)?;
    let mut llm_pipe = StreamingLlmPipeline::new(cfg);
    if cfg.llm.enabled && llm_pipe.is_model_available() {
        llm_pipe.ensure_loaded()?;
    }
    let _ = asr.transcribe_batch(&cases[0].2, &known);
    llm_pipe.start_session();
    let _ = llm_pipe.finish_clean(LLM_CASES[0].input, &pipeline, &known);

    let pauses = [0usize, 40, 80, 120, 160, 200, 240, 280, 320];
    println!(
        "=== End-to-End Pause-Latency Curve (ASR='{}', LLM='{}' [mode={}], {runs} runs/case) ===\n",
        asr.name(), cfg.llm.model_path, cfg.llm.mode
    );
    println!(
        "{:>8} | {:>9} | {:>9} | {:>15} | {:>9} | {:>9} | {:>8}",
        "Pause", "E2E p50", "E2E p95", "Range", "ASR p50", "LLM p50", "<1ms Hit%"
    );
    println!("{}", "-".repeat(82));

    for &pms in &pauses {
        let sil = vec![0.0f32; pms * (TARGET_SAMPLE_RATE as usize) / 1000];
        let mut tots = Vec::new();
        let mut asrs = Vec::new();
        let mut llms = Vec::new();
        let mut sub1ms = 0usize;

        for (_cname, _ref_text, samples) in &cases {
            for _ in 0..runs {
                asr.start_session(&known, false)?;
                llm_pipe.start_session();
                for chunk in samples.chunks(2560) {
                    asr.push_audio(chunk);
                    if let Some(p) = asr.current_partial() {
                        llm_pipe.poll_partial(&p, &pipeline, &known);
                    }
                }
                for chunk in sil.chunks(2560) {
                    asr.push_audio(chunk);
                    if let Some(p) = asr.current_partial() {
                        llm_pipe.poll_partial(&p, &pipeline, &known);
                    }
                }
                asr.wait_background_work();
                llm_pipe.wait_background_work();

                let t0 = Instant::now();
                let a = asr.finish_session()?;
                let (after_llm, l_ms, _, _) = llm_pipe.finish_clean(&a.text, &pipeline, &known)?;
                let _fin = pipeline.finish(&after_llm);
                let tot = t0.elapsed().as_secs_f64() * 1000.0;
                tots.push(tot);
                asrs.push(a.finalize_ms);
                llms.push(l_ms);
                if tot < 1.0 { sub1ms += 1; }
            }
        }
        let (med, lo, hi) = median_and_range(&tots);
        let p95 = percentile(&tots, 0.95);
        let a50 = percentile(&asrs, 0.50);
        let l50 = percentile(&llms, 0.50);
        let hit_pct = (sub1ms as f64) * 100.0 / (tots.len().max(1) as f64);
        println!(
            "{pms:6}ms | {med:7.1}ms | {p95:7.1}ms | [{lo:5.1}..{hi:5.1}]ms | {a50:7.1}ms | {l50:7.1}ms | {hit_pct:7.1}%"
        );
    }
    println!("\nPeak RSS: {:.1} MB", current_rss_mb());
    Ok(())
}

/// 100-dictation sustained stress test (thermal throttling + memory leak verification).
pub fn run_stress_bench(cfg: &Config, iters: usize) -> Result<()> {
    print_system_banner();
    let bench_dir = PathBuf::from("bench_audio");
    let cases = ensure_bench_wavs(&bench_dir)?;
    let pipeline = FastPipeline::from_config(cfg);
    let known = cfg.known_terms();

    let mut asr = crate::asr::build_asr_backend(&cfg.asr, TARGET_SAMPLE_RATE)?;
    let mut llm_pipe = StreamingLlmPipeline::new(cfg);
    if cfg.llm.enabled && llm_pipe.is_model_available() {
        llm_pipe.ensure_loaded()?;
    }
    let _ = asr.transcribe_batch(&cases[0].2, &known);
    llm_pipe.start_session();
    let _ = llm_pipe.finish_clean(LLM_CASES[0].input, &pipeline, &known);

    let rss_start = current_rss_mb();
    let pause_ms: usize = std::env::var("CADENT_E2E_PAUSE_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let sil = vec![0.0f32; pause_ms * (TARGET_SAMPLE_RATE as usize) / 1000];
    let mut all = Vec::with_capacity(iters);
    let mut first20 = Vec::new();
    let mut last20 = Vec::new();

    println!(
        "=== Sustained {iters}-Dictation Thermal & Memory Stability Test (ASR='{}', LLM='{}', pause={}ms) ===",
        asr.name(), cfg.llm.model_path, pause_ms
    );
    for i in 0..iters {
        let (_cname, _ref_text, samples) = &cases[i % cases.len()];
        asr.start_session(&known, false)?;
        llm_pipe.start_session();
        for chunk in samples.chunks(2560) {
            asr.push_audio(chunk);
            if let Some(p) = asr.current_partial() {
                llm_pipe.poll_partial(&p, &pipeline, &known);
            }
        }
        for chunk in sil.chunks(2560) {
            asr.push_audio(chunk);
            if let Some(p) = asr.current_partial() {
                llm_pipe.poll_partial(&p, &pipeline, &known);
            }
        }
        asr.wait_background_work();
        llm_pipe.wait_background_work();

        let t0 = Instant::now();
        let a = asr.finish_session()?;
        let (after_llm, _, _, _) = llm_pipe.finish_clean(&a.text, &pipeline, &known)?;
        let _fin = pipeline.finish(&after_llm);
        let tot = t0.elapsed().as_secs_f64() * 1000.0;
        all.push(tot);
        if i < 20 { first20.push(tot); }
        if i + 20 >= iters { last20.push(tot); }
    }
    let rss_end = current_rss_mb();
    println!(
        "  p50={:.1}ms | p95={:.1}ms | p99={:.1}ms | max={:.1}ms",
        percentile(&all, 0.50),
        percentile(&all, 0.95),
        percentile(&all, 0.99),
        percentile(&all, 1.0)
    );
    println!(
        "  Thermal drift: first-20 p50={:.1}ms vs last-20 p50={:.1}ms (delta={:+.1}ms)",
        percentile(&first20, 0.50),
        percentile(&last20, 0.50),
        percentile(&last20, 0.50) - percentile(&first20, 0.50)
    );
    println!(
        "  Memory stability: start RSS={rss_start:.1}MB -> end RSS={rss_end:.1}MB (delta={:+.1}MB)",
        rss_end - rss_start
    );
    Ok(())
}

const SWITCHBOARD_CLEANUP_PROMPT: &str = "\
You are a verbatim speech disfluency remover. Delete ONLY speech disfluencies from the transcript: filled pauses (uh, um, er, ah), partial/cut-off words (ending in '-'), exact stutters/word repetitions, and abandoned false starts/repairs.
Keep ALL other words, conversational discourse markers (yeah, well, you know, I guess, I mean, so, oh), contractions, and phrasing completely verbatim. Do NOT paraphrase, formalize, or add/remove valid words. Output ONLY the cleaned transcript.

Examples:
Input: Uh, I guess, yeah, it was, uh, really, really cold that day.
Output: I guess, yeah, it was really cold that day.

Input: Well, we went to the, uh, the stor- the market on Tuesday.
Output: Well, we went to the market on Tuesday.

Input: Yeah, I think he was, I think she was going to call us back, you know.
Output: Yeah, I think she was going to call us back, you know.

Input: So, um, they, they never really, uh, told us why.
Output: So, they never really told us why.";

/// Controlled 3x2 Factorial Ablation isolating Draft Source x Prefill-Verification Fusion
/// (including a PredGen-style unstitched prior verifier), plus exact divergent-case disclosure
/// and Switchboard-matched prompt diagnostic on 150 real human DisfluencySpeech utterances.
pub fn run_factorial_bench(cfg: &Config, model_path: &Path, max_utts: usize) -> Result<()> {
    print_system_banner();
    let mname = model_path.file_name().unwrap_or_default().to_string_lossy().to_string();
    let mut eng = LlmEngine::load(
        model_path,
        cfg.llm.n_ctx,
        cfg.llm.threads,
        false,
        DEFAULT_SYSTEM_PROMPT,
        true,
    )?;
    let _ = eng.rewrite_raw(LLM_CASES[0].input, 64, true, 7);

    // 6 controlled factorial cells sharing IDENTICAL LCP prompt KV cache, prompt, model, precision:
    // (label, draft_mode, fuse_prefill)
    let cells: &[(&str, i32, bool)] = &[
        ("A: Raw+Sep (LCP)", 0, false),
        ("B: Raw+Fused", 0, true),
        ("C: PredGen-Prior+Sep", 1, false),
        ("D: PredGen-Prior+Fused", 1, true),
        ("E: Stitched+Sep", 2, false),
        ("F: Stitched+Fused (SPFV)", 2, true),
    ];

    let ctrl_cases: &[(&str, &str, &str)] = &[
        (
            "tech_25w",
            "We moved the inference loop to Rust with CoreAudio, Metal Flash Attention, and a lock free ring buffer to drop latency",
            "We moved the inference loop to Rust with CoreAudio, Metal Flash Attention, and a lock free ring buffer to drop latency under 50 milliseconds",
        ),
        (
            "retro_self_correct",
            "let's schedule the design review for Tuesday at 3:30 pm",
            "let's schedule the design review for Tuesday at 3:30 pm wait no Thursday",
        ),
        (
            "long_64w",
            "um so when we tested the dictation pipeline on an Apple Silicon MacBook Air with sixteen gigabytes of unified memory we found that keeping the system prompt pinned in the Metal KV cache and using raw transcript n gram speculative decoding cut reformatting latency by more than three times while keeping the exact same greedy output and keeping peak memory",
            "um so when we tested the dictation pipeline on an Apple Silicon MacBook Air with sixteen gigabytes of unified memory we found that keeping the system prompt pinned in the Metal KV cache and using raw transcript n gram speculative decoding cut reformatting latency by more than three times while keeping the exact same greedy output and keeping peak memory well under two gigabytes",
        ),
        (
            "para_140w",
            "um so when we profiled Apple Silicon Metal four kernels on the M5 Pro we discovered a sharp two point four times latency cliff at batch size seventeen where the matrix vector kernel switches to sixty four row tensor tiles and creates a non monotonic dead zone between seventeen and thirty two tokens meanwhile pinning the Nemotron streaming encoder strictly to the Apple Neural Engine leaves one hundred percent of the Metal GPU completely idle during speech so our co execution runtime speculatively pre generates cleaned output drafts on growing partials and then fuses the final prompt delta together with the entire pre cleaned output stream into one single causal forward pass verifying over a hundred tokens at once with bit exact greedy equivalence and zero accuracy loss",
            "um so when we profiled Apple Silicon Metal four kernels on the M5 Pro we discovered a sharp two point four times latency cliff at batch size seventeen where the matrix vector kernel switches to sixty four row tensor tiles and creates a non monotonic dead zone between seventeen and thirty two tokens meanwhile pinning the Nemotron streaming encoder strictly to the Apple Neural Engine leaves one hundred percent of the Metal GPU completely idle during speech so our co execution runtime speculatively pre generates cleaned output drafts on growing partials and then fuses the final prompt delta together with the entire pre cleaned output stream into one single causal forward pass verifying over a hundred tokens at once with bit exact greedy equivalence and zero accuracy loss on every test case",
        ),
    ];

    println!("=== Part 1: Controlled 3x2 Factorial Ablation ({mname}, 5 interleaved runs/case, identical LCP KV) ===\n");
    println!(
        "{:<18} | {:>7} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>6}",
        "Case", "M0 Base", "BG Pre", "A:RawSep", "B:RawFus", "C:PrgSep", "D:PrgFus", "E:StiSep", "F:StiFus", "F-Pass"
    );
    println!("{}", "-".repeat(118));
    for &(cname, partial, full) in ctrl_cases {
        let max_tok = ((full.split_whitespace().count() as f64) * 1.8 + 24.0) as i32;
        let mut m0_v = Vec::new();
        let mut bg_v = Vec::new();
        let mut cell_v: Vec<Vec<f64>> = vec![Vec::new(); cells.len()];
        let mut f_passes = 0i64;
        let mut f_gen = 0i64;
        let mut eq_all = true;
        for _ in 0..5 {
            eng.reset_prior();
            let r0 = eng.rewrite_raw(full, max_tok, false, 0)?;
            m0_v.push(r0.total_ms);
            for (ci, &(_lbl, dm, fp)) in cells.iter().enumerate() {
                eng.reset_prior();
                let pre = eng.rewrite_coexec(partial, max_tok, true, 7, true)?;
                if ci == 5 {
                    bg_v.push(pre.total_ms);
                }
                let r = eng.rewrite_ablation(full, max_tok, true, 7, true, dm, fp, false)?;
                if r.text != r0.text {
                    eq_all = false;
                }
                cell_v[ci].push(r.total_ms);
                if ci == 5 {
                    f_passes += r.forward_passes as i64;
                    f_gen = r.generated_tokens as i64;
                }
            }
        }
        let m0 = median_and_range(&m0_v).0;
        let bg = median_and_range(&bg_v).0;
        let c: Vec<f64> = cell_v.iter().map(|v| median_and_range(v).0).collect();
        let eff_ts = f_gen as f64 / (c[5] / 1000.0).max(1e-6);
        println!(
            "{cname:<18} | {m0:6.1}ms | {bg:6.1}ms | {:6.1}ms | {:6.1}ms | {:6.1}ms | {:6.1}ms | {:6.1}ms | {:6.1}ms | {:4.1} ({f_gen}t,{eff_ts:.0}t/s,{})",
            c[0], c[1], c[2], c[3], c[4], c[5], f_passes as f64 / 5.0,
            if eq_all { "EQ" } else { "DIFF" }
        );
    }

    // --- Part 2: 150 Real Human DisfluencySpeech Utterances (Exact 3x2 Factorial) ---
    let ds_dir = PathBuf::from("bench_audio/disfluency_speech");
    let manifest_path = ds_dir.join("manifest.tsv");
    let raw = std::fs::read_to_string(&manifest_path)?;
    let mut rows: Vec<(String, String, String, String)> = Vec::new();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 4 {
            let ta = cols[2].trim();
            let tc = cols[3].trim();
            if ta.split_whitespace().count() >= 6 && tc.split_whitespace().count() >= 4 {
                rows.push((cols[0].into(), cols[1].into(), ta.into(), tc.into()));
            }
        }
    }
    if max_utts > 0 && rows.len() > max_utts {
        rows.truncate(max_utts);
    }

    let mut m0_ms = Vec::with_capacity(rows.len());
    let mut bg_ms = Vec::with_capacity(rows.len());
    let mut bg_passes = Vec::with_capacity(rows.len());
    let mut cell_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(rows.len()); cells.len()];
    let mut cell_passes: Vec<Vec<f64>> = vec![Vec::with_capacity(rows.len()); cells.len()];
    let mut cell_onep = vec![0usize; cells.len()];
    let mut cell_eq = vec![0usize; cells.len()];
    let mut cell_prop = vec![0i64; cells.len()];
    let mut cell_acc = vec![0i64; cells.len()];
    let mut cell_divergences: Vec<String> = Vec::new();

    for (uid, _wav, ta, _tc) in &rows {
        let words: Vec<&str> = ta.split_whitespace().collect();
        let split_at = words.len().saturating_sub(3).max(3);
        let partial = words[..split_at].join(" ");
        let max_tok = ((words.len() as f64) * 1.8 + 24.0) as i32;

        eng.reset_prior();
        let r0 = eng.rewrite_raw(ta, max_tok, false, 0)?;
        m0_ms.push(r0.total_ms);

        for (ci, &(_lbl, dm, fp)) in cells.iter().enumerate() {
            eng.reset_prior();
            let pre = eng.rewrite_coexec(&partial, max_tok, true, 7, true)?;
            if ci == 5 {
                bg_ms.push(pre.total_ms);
                bg_passes.push(pre.forward_passes as f64);
            }
            let r = eng.rewrite_ablation(ta, max_tok, true, 7, true, dm, fp, false)?;
            cell_ms[ci].push(r.total_ms);
            cell_passes[ci].push(r.forward_passes as f64);
            if r.forward_passes == 1 {
                cell_onep[ci] += 1;
            }
            if r.text == r0.text {
                cell_eq[ci] += 1;
            } else if ci == 5 {
                cell_divergences.push(format!(
                    "  [DIFF uid={uid}]\n    raw : {ta}\n    M0  : {}\n    SPFV: {}",
                    r0.text, r.text
                ));
            }
            cell_prop[ci] += r.draft_proposed as i64;
            cell_acc[ci] += r.draft_accepted as i64;
        }
    }

    println!(
        "\n=== Part 2: DisfluencySpeech 3x2 Factorial Ablation ({} real utterances, {mname}, identical LCP KV) ===",
        rows.len()
    );
    println!(
        "  Baseline M0 (no KV, B=1): p50={:.1}ms, p95={:.1}ms | Background PreGen (partial): p50={:.1}ms, avg_passes={:.2}\n",
        percentile(&m0_ms, 0.50),
        percentile(&m0_ms, 0.95),
        percentile(&bg_ms, 0.50),
        bg_passes.iter().sum::<f64>() / bg_passes.len().max(1) as f64
    );
    println!(
        "{:<26} | {:>7} | {:>15} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8}",
        "Cell (LCP KV Held Fixed)", "p50", "95% Boot CI", "p95", "AvgPass", "1-Pass%", "Acc%", "ExactEQ"
    );
    println!("{}", "-".repeat(104));
    for (ci, &(lbl, _, _)) in cells.iter().enumerate() {
        let p50 = percentile(&cell_ms[ci], 0.50);
        let p95 = percentile(&cell_ms[ci], 0.95);
        let (lo, hi) = bootstrap_median_ci(&cell_ms[ci], 1000);
        let avg_p = cell_passes[ci].iter().sum::<f64>() / cell_passes[ci].len().max(1) as f64;
        let onep = cell_onep[ci] as f64 * 100.0 / rows.len().max(1) as f64;
        let acc = if cell_prop[ci] > 0 {
            cell_acc[ci] as f64 * 100.0 / cell_prop[ci] as f64
        } else {
            0.0
        };
        let eq = cell_eq[ci] as f64 * 100.0 / rows.len().max(1) as f64;
        println!(
            "{lbl:<26} | {p50:5.1}ms | [{lo:5.1}..{hi:5.1}]ms | {p95:5.1}ms | {avg_p:7.2} | {onep:6.1}% | {acc:6.1}% | {:>3}/{} ({eq:5.1}%)",
            cell_eq[ci], rows.len()
        );
    }

    // Paired causal deltas (per-utterance differences with 95% bootstrap CIs)
    let paired_delta = |a: &[f64], b: &[f64]| -> (f64, f64, f64, f64) {
        let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len().max(1) as f64;
        let med = percentile(&diffs, 0.50);
        let (lo, hi) = bootstrap_median_ci(&diffs, 1000);
        (med, lo, hi, mean)
    };
    let (d_fus_med, d_fus_lo, d_fus_hi, d_fus_mean) = paired_delta(&cell_ms[4], &cell_ms[5]);
    let (d_sti_med, d_sti_lo, d_sti_hi, d_sti_mean) = paired_delta(&cell_ms[3], &cell_ms[5]);
    let (d_out_med, d_out_lo, d_out_hi, d_out_mean) = paired_delta(&cell_ms[0], &cell_ms[5]);
    println!("\n  Paired Causal Latency Savings (positive = F faster):");
    println!("    Pure Fusion Effect       (E: Stitched+Sep   -> F: Stitched+Fused): median={d_fus_med:+.2}ms [{d_fus_lo:+.2}..{d_fus_hi:+.2}], mean={d_fus_mean:+.2}ms");
    println!("    Pure Stitching vs PredGen(D: PredGen+Fused  -> F: Stitched+Fused): median={d_sti_med:+.2}ms [{d_sti_lo:+.2}..{d_sti_hi:+.2}], mean={d_sti_mean:+.2}ms");
    println!("    Total vs Raw+LCP         (A: Raw+Sep(LCP)   -> F: Stitched+Fused): median={d_out_med:+.2}ms [{d_out_lo:+.2}..{d_out_hi:+.2}], mean={d_out_mean:+.2}ms");

    println!("\n  Observed SPFV vs M0 Divergent Utterances ({}/{}):", cell_divergences.len(), rows.len());
    for d in &cell_divergences {
        println!("{d}");
    }

    // --- Part 3: Switchboard-Matched Conversational Prompt Diagnostic ---
    if std::env::var("CADENT_SKIP_SWB_PROMPT").as_deref() != Ok("1") {
        drop(eng);
        let mut eng_swb = LlmEngine::load(
            model_path,
            cfg.llm.n_ctx,
            cfg.llm.threads,
            false,
            SWITCHBOARD_CLEANUP_PROMPT,
            true,
        )?;
        let pipeline = FastPipeline::from_config(cfg);
        let known = cfg.known_terms();
        let mut raw_pairs = Vec::with_capacity(rows.len());
        let mut reg_pairs = Vec::with_capacity(rows.len());
        let mut swb_pairs = Vec::with_capacity(rows.len());
        for (_uid, _wav, ta, tc) in &rows {
            let max_tok = ((ta.split_whitespace().count() as f64) * 1.6 + 24.0) as i32;
            eng_swb.reset_prior();
            let r = eng_swb.rewrite_raw(ta, max_tok, true, 7)?;
            raw_pairs.push(word_edit_distance(tc, ta));
            let reg_out = pipeline.finish(&pipeline.prepare(ta, &known));
            reg_pairs.push(word_edit_distance(tc, &reg_out));
            swb_pairs.push(word_edit_distance(tc, &r.text));
        }
        let calc = |ps: &[(usize, usize)]| -> (f64, f64, f64, usize, usize) {
            let ed: usize = ps.iter().map(|x| x.0).sum();
            let wd: usize = ps.iter().map(|x| x.1).sum();
            let (lo, hi) = bootstrap_wer_ci(ps, 1000);
            (ed as f64 * 100.0 / wd.max(1) as f64, lo, hi, ed, wd)
        };
        let (rw, rlo, rhi, red, rwd) = calc(&raw_pairs);
        let (gw, glo, ghi, ged, gwd) = calc(&reg_pairs);
        let (sw, slo, shi, sed, swd) = calc(&swb_pairs);
        println!("\n=== Part 3: Switchboard-Matched Conversational Prompt Diagnostic ({} utterances, {mname}) ===", rows.len());
        println!("  Raw Disfluent (transcript_a)     : {rw:5.2}% [{rlo:5.2}..{rhi:5.2}]% ({red}/{rwd})");
        println!("  Deterministic Regex Only         : {gw:5.2}% [{glo:5.2}..{ghi:5.2}]% ({ged}/{gwd})");
        println!("  Matched Verbatim-Deletion Prompt : {sw:5.2}% [{slo:5.2}..{shi:5.2}]% ({sed}/{swd})");
    }

    Ok(())
}

/// True 1x real-time wall-clock paced streaming benchmark with ZERO pre-timer drain!
/// Chunks arrive on a real-time 160ms wall-clock schedule, and `t0 = Instant::now()` starts
/// immediately when the utterance (+ trailing silence) finishes — capturing all in-flight
/// ANE and Metal background queue wait inside key-up latency.
pub fn run_paced_bench(cfg: &Config, model_path: &Path, max_utts: usize) -> Result<()> {
    print_system_banner();
    let ds_dir = PathBuf::from("bench_audio/disfluency_speech");
    let manifest_path = ds_dir.join("manifest.tsv");
    let raw = std::fs::read_to_string(&manifest_path)?;
    let mut audio_utts: Vec<(String, Vec<f32>)> = Vec::new();
    for line in raw.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 4 {
            let ta = cols[2].trim();
            let tc = cols[3].trim();
            if ta.split_whitespace().count() >= 6 && tc.split_whitespace().count() >= 4 {
                let s = read_wav_16k(&ds_dir.join(cols[1].trim()))?;
                audio_utts.push((cols[0].into(), s));
                if audio_utts.len() >= max_utts {
                    break;
                }
            }
        }
    }

    let bench_dir = PathBuf::from("bench_audio");
    let tts_cases = ensure_bench_wavs(&bench_dir)?;

    let mut cfg_b = cfg.clone();
    let abs_model = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    cfg_b.llm.model_path = abs_model.to_string_lossy().to_string();
    cfg_b.llm.mode = "always".into();
    let pipeline = FastPipeline::from_config(&cfg_b);
    let known = cfg_b.known_terms();
    let mut asr = crate::asr::build_asr_backend(&cfg_b.asr, TARGET_SAMPLE_RATE)?;
    let mut llm_pipe = StreamingLlmPipeline::new(&cfg_b);
    llm_pipe.ensure_loaded()?;
    llm_pipe.set_spec_policy(2, true);
    let _ = asr.transcribe_batch(&audio_utts[0].1, &known);
    llm_pipe.start_session();
    let _ = llm_pipe.finish_clean(LLM_CASES[0].input, &pipeline, &known);

    let run_paced_set = |asr: &mut Box<dyn crate::asr::AsrBackend>,
                         llm_pipe: &mut StreamingLlmPipeline,
                         label: &str,
                         clips: &[(&str, &[f32])],
                         pause_ms: usize|
     -> Result<()> {
        let sil = vec![0.0f32; pause_ms * (TARGET_SAMPLE_RATE as usize) / 1000];
        let mut tots = Vec::with_capacity(clips.len());
        let mut asrs = Vec::with_capacity(clips.len());
        let mut llms = Vec::with_capacity(clips.len());
        let mut tot_bg_ms = 0.0f64;
        let mut tot_audio_ms = 0.0f64;
        let mut sub1ms = 0usize;

        for &(_id, samples) in clips {
            let mut full = Vec::with_capacity(samples.len() + sil.len());
            full.extend_from_slice(samples);
            full.extend_from_slice(&sil);
            tot_audio_ms += full.len() as f64 * 1000.0 / TARGET_SAMPLE_RATE as f64;

            asr.start_session(&known, false)?;
            llm_pipe.start_session();
            let stream_start = Instant::now();
            let mut sent_samples = 0usize;
            let chunks: Vec<&[f32]> = full.chunks(2560).collect();
            let n_chunks = chunks.len();
            let mut t0 = Instant::now();
            for (ci, chunk) in chunks.iter().enumerate() {
                sent_samples += chunk.len();
                let target_t = std::time::Duration::from_secs_f64(sent_samples as f64 / TARGET_SAMPLE_RATE as f64);
                let elapsed = stream_start.elapsed();
                if target_t > elapsed {
                    std::thread::sleep(target_t - elapsed);
                }
                // On the FINAL real-time chunk, start the key-up clock BEFORE synchronous push_audio
                // so final-chunk CoreML ANE inference + polling + finalize are ALL inside key-up latency!
                if ci + 1 == n_chunks {
                    t0 = Instant::now();
                }
                asr.push_audio(chunk);
                if ci + 1 < n_chunks {
                    if let Some(p) = asr.current_partial() {
                        llm_pipe.poll_partial(&p, &pipeline, &known);
                    }
                }
            }
            let a = asr.finish_session()?;
            let asr_wall = t0.elapsed().as_secs_f64() * 1000.0;
            let t_llm = Instant::now();
            let (after_llm, _l_inner, _, _) = llm_pipe.finish_clean(&a.text, &pipeline, &known)?;
            let _fin = pipeline.finish(&after_llm);
            let llm_wall = t_llm.elapsed().as_secs_f64() * 1000.0;
            let tot = t0.elapsed().as_secs_f64() * 1000.0;

            let (bg_ms, _calls) = llm_pipe.session_bg_gpu_stats();
            tot_bg_ms += bg_ms;
            if tot < 1.0 { sub1ms += 1; }
            tots.push(tot);
            asrs.push(asr_wall);
            llms.push(llm_wall);
        }
        let ratio = tot_bg_ms * 100.0 / tot_audio_ms.max(1.0);
        println!(
            "{label:<32} | p50={:5.1}ms | p95={:5.1}ms | max={:5.1}ms | ASR={:5.1}ms | LLM={:5.1}ms | <1ms={:5.1}% | HostRatio={:4.2}%",
            percentile(&tots, 0.50),
            percentile(&tots, 0.95),
            percentile(&tots, 1.0),
            percentile(&asrs, 0.50),
            percentile(&llms, 0.50),
            sub1ms as f64 * 100.0 / clips.len().max(1) as f64,
            ratio
        );
        Ok(())
    };

    println!("\n=== True 1x Real-Time Paced Key-Up Latency (ZERO pre-timer drain, includes all in-flight queue wait) ===");
    println!("  ASR='{}', LLM='{}', Policy='Every 2 words + pause' (mode=always)\n", asr.name(), abs_model.file_name().unwrap_or_default().to_string_lossy());
    let tts_refs: Vec<(&str, &[f32])> = tts_cases.iter().map(|(n, _, s)| (n.as_str(), s.as_slice())).collect();
    let ds_refs: Vec<(&str, &[f32])> = audio_utts.iter().map(|(id, s)| (id.as_str(), s.as_slice())).collect();

    run_paced_set(&mut asr, &mut llm_pipe, "5 TTS clips (0ms pause)", &tts_refs, 0)?;
    run_paced_set(&mut asr, &mut llm_pipe, "5 TTS clips (280ms pause)", &tts_refs, 280)?;
    run_paced_set(&mut asr, &mut llm_pipe, &format!("{} DisfluencySpeech (0ms)", ds_refs.len()), &ds_refs, 0)?;
    run_paced_set(&mut asr, &mut llm_pipe, &format!("{} DisfluencySpeech (280ms)", ds_refs.len()), &ds_refs, 280)?;
    println!(
        "\nMemory: phys_footprint={:.1} MiB ({:.2} GiB) | ru_maxrss={:.1} MiB ({:.2} GiB)",
        current_phys_footprint_mb(),
        current_phys_footprint_mb() / 1024.0,
        current_rss_mb(),
        current_rss_mb() / 1024.0,
    );
    Ok(())
}
