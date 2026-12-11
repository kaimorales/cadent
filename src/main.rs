mod asr;
mod audio;
mod bench;
mod config;
mod context;
mod engine;
mod ffi;
mod history;
mod hotkey;
mod inject;
mod llm;
mod models;
mod pipeline;

use crate::config::{Config, models_dir, resolve_model_path};
use anyhow::Result;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

fn print_usage() {
    println!(
        "Cadent — Local macOS push-to-talk dictation (Rust + C++/Metal + ObjC)

USAGE:
  cadent                    Launch menu bar daemon (opens Workbench window when opened as .app)
  cadent app                Launch daemon and open the Workbench window immediately
  cadent run [--window|--background]
                            Launch daemon with explicit Workbench window behavior
  cadent stats              Print dictation statistics (WPM, latency p50/p95, streak, top apps)
  cadent history [query]    List recent dictation history (optional search query)
  cadent doctor             Check permissions, audio devices, ASR & LLM models
  cadent devices            List CoreAudio input devices
  cadent once <file.wav>    Transcribe + clean one WAV file and print timings
  cadent bench [paced|factorial|disfluency|corpus|asr|llm|coexec|stress|e2e] [runs] [model.gguf ...]
                            Run local ASR, LLM, and real-time latency benchmarks"
    );
}

fn doctor(cfg: &Config, cfg_path: &std::path::Path) -> i32 {
    println!("Cadent — doctor\n");
    let mut ok = true;
    let mut check = |label: &str, pass: bool, detail: &str| {
        ok = ok && pass;
        println!(
            "  [{}] {:<28} {}",
            if pass { " ok " } else { "FAIL" },
            label,
            detail
        );
    };

    check("config.toml", cfg_path.exists(), &cfg_path.display().to_string());

    let ax = hotkey::HotkeyHandle::check_accessibility();
    check(
        "Accessibility permission",
        ax,
        if ax {
            "granted (CGEventTap ready)"
        } else {
            "missing -> System Settings > Privacy & Security > Accessibility"
        },
    );

    let devs = audio::list_input_devices();
    check(
        "CoreAudio input devices",
        !devs.is_empty(),
        &format!("{} found ({})", devs.len(), devs.first().cloned().unwrap_or_default()),
    );

    let p_dir = resolve_model_path(&cfg.asr.parakeet_model_dir);
    check(
        "Parakeet TDT 0.6B v3 INT8",
        p_dir.exists(),
        &p_dir.display().to_string(),
    );

    let eou_dir = resolve_model_path(&cfg.asr.eou_model_dir);
    check(
        "Parakeet EOU 120M Stream",
        eou_dir.exists(),
        &eou_dir.display().to_string(),
    );

    let n_dir = resolve_model_path(&cfg.asr.nemotron_model_dir);
    check(
        "Nemotron Streaming 0.6B",
        n_dir.exists(),
        &n_dir.display().to_string(),
    );

    let ane_dir = resolve_model_path(&cfg.asr.coreml_nemotron_dir);
    check(
        "Nemotron CoreML ANE 0.6B",
        ane_dir.exists(),
        &ane_dir.display().to_string(),
    );

    let apple_st = asr::apple::AppleSpeechBackend::auth_status_code(&cfg.asr.locale);
    let apple_msg = match apple_st {
        1 => "authorized + on-device ready",
        0 => "notDetermined (will prompt on first use)",
        -1 => "denied in System Settings > Privacy & Security > Speech Recognition",
        _ => "on-device unsupported for locale",
    };
    check("Apple SFSpeechRecognizer", apple_st >= 0, apple_msg);

    let llm_path = resolve_model_path(&cfg.llm.model_path);
    check(
        "LLM GGUF (Metal llama.cpp)",
        llm_path.exists(),
        &llm_path.display().to_string(),
    );

    let ggufs = bench::discover_gguf_models();
    println!(
        "\n  Discovered {} GGUF model(s) in {} / ./models",
        ggufs.len(),
        models_dir().display()
    );
    for g in ggufs {
        println!("    - {}", g.display());
    }

    println!(
        "\n{}",
        if ok {
            "All checks passed. Run `cadent` to start."
        } else {
            "Some optional or required items above need attention."
        }
    );
    if ok { 0 } else { 1 }
}

fn cmd_once(cfg: &Config, wav_path: &PathBuf) -> Result<()> {
    let samples = audio::read_wav_16k(wav_path)?;
    let known = cfg.known_terms();
    let pipeline = pipeline::FastPipeline::from_config(cfg);

    let mut asr = asr::build_asr_backend(&cfg.asr, audio::TARGET_SAMPLE_RATE)?;
    let asr_out = asr.transcribe_batch(&samples, &known)?;
    let prepared = pipeline.prepare(&asr_out.text, &known);

    let mut llm_ms = 0.0;
    let after_llm = if pipeline::should_run_llm(&prepared, &cfg.llm) {
        let model_path = resolve_model_path(&cfg.llm.model_path);
        if model_path.exists() {
            let mut l = llm::LlmEngine::load(
                &model_path,
                cfg.llm.n_ctx,
                cfg.llm.threads,
                false,
                &llm::build_system_prompt(cfg),
                cfg.llm.disable_thinking,
            )?;
            if let Some(m) = l.clean_dictation(&prepared, &cfg.llm)? {
                llm_ms = m.total_ms;
                m.text
            } else {
                prepared.clone()
            }
        } else {
            prepared.clone()
        }
    } else {
        prepared.clone()
    };
    let final_text = pipeline.finish(&after_llm);

    println!("engine : {}", asr_out.engine);
    println!("asr_ms : {:.1} ms", asr_out.finalize_ms);
    println!("llm_ms : {:.1} ms", llm_ms);
    println!("raw    : {}", asr_out.text);
    println!("final  : {}", final_text);
    Ok(())
}

fn init_logging(to_file: bool) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("cadent=info,ort=warn,parakeet_rs=warn"));
    if to_file {
        let dir = config::data_dir();
        let _ = std::fs::create_dir_all(&dir);
        let log_path = dir.join("cadent.log");
        if let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
        {
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_target(false)
                .with_ansi(false)
                .with_writer(std::sync::Mutex::new(file))
                .init();
            return;
        }
    }
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("run");
    // When launched via Finder / `open Cadent.app` (not attached to a TTY), write to cadent.log
    let is_tty = unsafe { libc::isatty(libc::STDERR_FILENO) != 0 };
    init_logging((cmd == "run" || cmd == "app") && !is_tty);

    let (cfg, cfg_path) = Config::load_or_create()?;

    match cmd {
        "app" => engine::run_app(cfg, cfg_path, true),
        "run" => {
            let has_window = args.iter().any(|a| a == "--window");
            let has_bg = args.iter().any(|a| a == "--background");
            let open_window = has_window || (!is_tty && !has_bg);
            engine::run_app(cfg, cfg_path, open_window)
        }
        "stats" => {
            let db_path = config::data_dir().join("cadent.db");
            let h = history::History::open(&db_path)?;
            let s = h.detailed_stats();
            println!("Cadent — Statistics ({})\n", db_path.display());
            println!("  Dictations     : {} ({} transforms, {} day streak)", s.sessions, s.transforms, s.streak_days);
            println!("  Words          : {} total ({} today, {} last 7d)", s.total_words, s.words_today, s.words_7d);
            println!("  Speaking speed : {:.0} wpm ({:.1} min saved vs 45 wpm typing)", s.avg_wpm, s.time_saved_min);
            println!("  Key-up latency : p50 {:.1} ms | p95 {:.1} ms | avg {:.1} ms", s.p50_latency_ms, s.p95_latency_ms, s.avg_latency_ms);
            println!("  Breakdown      : ASR {:.1} ms | LLM {:.1} ms ({:.0}% used) | Insert {:.1} ms", s.avg_asr_ms, s.avg_llm_ms, s.llm_used_pct, s.avg_inject_ms);
            if !s.top_apps.is_empty() {
                println!("\n  Top apps:");
                for a in &s.top_apps {
                    println!("    {:<20} {:>6} words  ({:>4} dictations, avg {:.0} ms)", a.app, a.words, a.sessions, a.avg_ms);
                }
            }
            Ok(())
        }
        "history" => {
            let db_path = config::data_dir().join("cadent.db");
            let h = history::History::open(&db_path)?;
            let q = args.get(1).map(|s| s.as_str()).unwrap_or("");
            let rows = h.list_recent(q, "", 25);
            if rows.is_empty() {
                println!("No dictation history found.");
            } else {
                for r in rows {
                    let tag = if r.mode == "transform" { " [edit]" } else { "" };
                    println!("[{}] ({}{}, {}w, {:.0}ms) {}", r.ts, r.app, tag, r.words, r.total_ms, r.final_text);
                }
            }
            Ok(())
        }
        "doctor" => std::process::exit(doctor(&cfg, &cfg_path)),
        "devices" => {
            println!("CoreAudio input devices:");
            for (i, d) in audio::list_input_devices().iter().enumerate() {
                println!("  [{i}] {d}");
            }
            Ok(())
        }
        "once" => {
            let path = args
                .get(1)
                .map(PathBuf::from)
                .ok_or_else(|| anyhow::anyhow!("usage: cadent once <file.wav>"))?;
            cmd_once(&cfg, &path)
        }
        "bench" => {
            let sub = args.get(1).map(|s| s.as_str()).unwrap_or("all");
            let mut runs = 5usize;
            let mut explicit_models = Vec::new();
            for a in args.iter().skip(2) {
                if let Ok(n) = a.parse::<usize>() {
                    runs = n.max(1);
                } else {
                    explicit_models.push(PathBuf::from(a));
                }
            }
            match sub {
                "asr" => bench::run_asr_bench(&cfg, runs),
                "asr-sweep" => bench::run_asr_thread_sweep(&cfg, runs),
                "llm" => bench::run_llm_bench(&cfg, &explicit_models, runs),
                "spec-sweep" => {
                    let m = explicit_models
                        .first()
                        .cloned()
                        .unwrap_or_else(|| resolve_model_path(&cfg.llm.model_path));
                    bench::run_spec_sweep(&cfg, &m, runs)
                }
                "coexec" => {
                    let m = explicit_models
                        .first()
                        .cloned()
                        .unwrap_or_else(|| resolve_model_path(&cfg.llm.model_path));
                    bench::run_coexec_ablation(&cfg, &m, runs)
                }
                "librispeech" => {
                    let max_utts = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(200);
                    bench::run_librispeech_bench(&cfg, max_utts)
                }
                "corpus" => {
                    let dir = args
                        .get(2)
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("bench_audio/librispeech_clean"));
                    let max_utts = args.get(3).and_then(|s| s.parse::<usize>().ok()).unwrap_or(200);
                    bench::run_corpus_bench(&cfg, &dir, max_utts)
                }
                "disfluency" => {
                    let max_utts = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(150);
                    let m = explicit_models
                        .first()
                        .cloned()
                        .unwrap_or_else(|| resolve_model_path(&cfg.llm.model_path));
                    bench::run_disfluency_bench(&cfg, &m, max_utts)
                }
                "factorial" => {
                    let max_utts = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(150);
                    let m = explicit_models
                        .first()
                        .cloned()
                        .unwrap_or_else(|| resolve_model_path(&cfg.llm.model_path));
                    bench::run_factorial_bench(&cfg, &m, max_utts)
                }
                "paced" => {
                    let max_utts = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(15);
                    let m = explicit_models
                        .first()
                        .cloned()
                        .unwrap_or_else(|| resolve_model_path(&cfg.llm.model_path));
                    bench::run_paced_bench(&cfg, &m, max_utts)
                }
                "pause-curve" => bench::run_pause_curve_bench(&cfg, runs),
                "stress" => {
                    let iters = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(100);
                    bench::run_stress_bench(&cfg, iters)
                }
                "e2e" => bench::run_e2e_bench(&cfg, runs),
                "all" => {
                    let _ = bench::run_asr_bench(&cfg, runs);
                    let _ = bench::run_llm_bench(&cfg, &explicit_models, runs);
                    bench::run_e2e_bench(&cfg, runs)
                }
                _ => {
                    print_usage();
                    Ok(())
                }
            }
        }
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            eprintln!("unknown command: {other}\n");
            print_usage();
            std::process::exit(2);
        }
    }
}
