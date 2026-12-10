//! Curated local model catalog & resumable background downloader.
//!
//! Uses macOS's built-in `/usr/bin/curl` with atomic `.part` renames so downloads resume cleanly,
//! never corrupt partial weights, and add zero extra Rust crate bloat.

use crate::config::{models_dir, resolve_model_path};
use anyhow::{Context, Result, bail};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct DownloadOutcome {
    pub preset_id: String,
    pub label: String,
    pub activate_asr: Option<String>,
    pub activate_llm: Option<String>,
}

const NEMOTRON_ANE_BASE: &str =
    "https://huggingface.co/aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8/resolve/main";

const NEMOTRON_ANE_FILES: &[&str] = &[
    "config.json",
    "vocab.json",
    "encoder.mlmodelc/coremldata.bin",
    "encoder.mlmodelc/model.mil",
    "encoder.mlmodelc/analytics/coremldata.bin",
    "encoder.mlmodelc/weights/weight.bin",
    "decoder.mlmodelc/coremldata.bin",
    "decoder.mlmodelc/model.mil",
    "decoder.mlmodelc/analytics/coremldata.bin",
    "decoder.mlmodelc/weights/weight.bin",
    "joint.mlmodelc/coremldata.bin",
    "joint.mlmodelc/model.mil",
    "joint.mlmodelc/analytics/coremldata.bin",
    "joint.mlmodelc/weights/weight.bin",
];

const NEMOTRON_ONNX_BASE: &str =
    "https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int8/resolve/main";

const QWEN_15B_Q4_URL: &str =
    "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
const QWEN_15B_Q8_URL: &str =
    "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q8_0.gguf";
const QWEN_05B_Q4_URL: &str =
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf";

pub const RECOMMENDED_LLM: &str = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
pub const TURBO_LLM: &str = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
pub const Q8_LLM: &str = "Qwen2.5-1.5B-Instruct-Q8_0.gguf";

pub fn is_preset_installed(preset_id: &str) -> bool {
    match preset_id {
        "recommended" => {
            resolve_model_path("nemotron-coreml-int8/encoder.mlmodelc/weights/weight.bin").exists()
                && resolve_model_path(RECOMMENDED_LLM).exists()
        }
        "llm-turbo" => resolve_model_path(TURBO_LLM).exists(),
        "llm-q8" => resolve_model_path(Q8_LLM).exists(),
        "asr-onnx" => {
            resolve_model_path("nemotron-speech-streaming-en-0.6b-int8/encoder.onnx").exists()
                && resolve_model_path("nemotron-speech-streaming-en-0.6b-int8/decoder_joint.onnx")
                    .exists()
        }
        _ => false,
    }
}

/// Bitmask of installed curated presets for Menu Bar checkmarks:
/// bit 0 = recommended, bit 1 = llm-turbo, bit 2 = llm-q8, bit 3 = asr-onnx.
pub fn installed_presets_mask() -> i32 {
    let mut m = 0;
    if is_preset_installed("recommended") {
        m |= 1 << 0;
    }
    if is_preset_installed("llm-turbo") {
        m |= 1 << 1;
    }
    if is_preset_installed("llm-q8") {
        m |= 1 << 2;
    }
    if is_preset_installed("asr-onnx") {
        m |= 1 << 3;
    }
    m
}

fn fetch_file(url: &str, dest: &PathBuf) -> Result<()> {
    if dest.exists() && fs::metadata(dest).map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create dir {}", parent.display()))?;
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let status = Command::new("/usr/bin/curl")
        .args([
            "-fSL",
            "-C",
            "-",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "-o",
        ])
        .arg(&part)
        .arg(url)
        .status()
        .context("failed to run /usr/bin/curl")?;
    if !status.success() {
        bail!("curl failed ({status}) fetching {url}");
    }
    fs::rename(&part, dest)
        .with_context(|| format!("rename {} -> {}", part.display(), dest.display()))?;
    Ok(())
}

/// Download a curated preset into `models_dir()`, reporting step progress via `on_progress`.
pub fn download_preset<F>(preset_id: &str, mut on_progress: F) -> Result<DownloadOutcome>
where
    F: FnMut(String),
{
    let root = models_dir();
    fs::create_dir_all(&root).with_context(|| format!("create models dir {}", root.display()))?;

    let (label, items, activate_asr, activate_llm): (
        &str,
        Vec<(String, PathBuf)>,
        Option<String>,
        Option<String>,
    ) = match preset_id {
        "recommended" => {
            let mut list: Vec<(String, PathBuf)> = NEMOTRON_ANE_FILES
                .iter()
                .map(|f| {
                    (
                        format!("{NEMOTRON_ANE_BASE}/{f}"),
                        root.join("nemotron-coreml-int8").join(f),
                    )
                })
                .collect();
            list.push((QWEN_15B_Q4_URL.into(), root.join(RECOMMENDED_LLM)));
            (
                "Recommended stack",
                list,
                Some("nemotron-ane".into()),
                Some(RECOMMENDED_LLM.into()),
            )
        }
        "llm-turbo" => (
            "Qwen2.5 0.5B (463 MB)",
            vec![(QWEN_05B_Q4_URL.into(), root.join(TURBO_LLM))],
            None,
            Some(TURBO_LLM.into()),
        ),
        "llm-q8" => (
            "Qwen2.5 1.5B Q8 (1.56 GB)",
            vec![(QWEN_15B_Q8_URL.into(), root.join(Q8_LLM))],
            None,
            Some(Q8_LLM.into()),
        ),
        "asr-onnx" => {
            let dir = root.join("nemotron-speech-streaming-en-0.6b-int8");
            (
                "Nemotron 0.6B ONNX",
                vec![
                    (format!("{NEMOTRON_ONNX_BASE}/encoder.onnx"), dir.join("encoder.onnx")),
                    (
                        format!("{NEMOTRON_ONNX_BASE}/decoder_joint.onnx"),
                        dir.join("decoder_joint.onnx"),
                    ),
                    (
                        format!("{NEMOTRON_ONNX_BASE}/tokenizer.model"),
                        dir.join("tokenizer.model"),
                    ),
                ],
                Some("nemotron".into()),
                None,
            )
        }
        other => bail!("unknown model preset: {other}"),
    };

    let total = items.len();
    for (idx, (url, dest)) in items.iter().enumerate() {
        on_progress(format!("Downloading {label} ({}/{total})…", idx + 1));
        fetch_file(url, dest)?;
    }

    Ok(DownloadOutcome {
        preset_id: preset_id.to_string(),
        label: label.to_string(),
        activate_asr,
        activate_llm,
    })
}
