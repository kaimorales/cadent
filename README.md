<div align="center">

# Cadent

**An ultrafast, 100% local dictation tool for Mac.**

Built in **Rust**, **C++/Metal**, and thin **Objective-C** — zero Swift, zero Python, zero Electron, zero cloud.

[![macOS 14+](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-0d1117?style=flat-square&logo=apple&logoColor=white)](#quick-start)
[![Rust + C++/Metal](https://img.shields.io/badge/stack-Rust%20%2B%20C%2B%2B%2FMetal%20%2B%20ObjC-1f6feb?style=flat-square)](#how-cadent-improves-these-models)
[![100% Offline](https://img.shields.io/badge/privacy-100%25%20local%20%26%20offline-2ea043?style=flat-square)](#features)
[![License: MIT](https://img.shields.io/badge/license-MIT-8b949e?style=flat-square)](LICENSE)

</div>

---

Hold `Fn` (or `Right Option`), talk naturally with filler words or mid-sentence changes, and release:

> **You say:** *"um so let's push the design review to Tuesday wait no make it Thursday at three thirty pm"*
>
> **~64 ms later at your cursor:** `Let's push the design review to Thursday at 3:30 PM.`

No network round-trips, no subscription, and no local HTTP server overhead — CoreML streaming ASR runs on the **Apple Neural Engine** while `llama.cpp` runs **in-process on Metal**.

| **63.5 ms** *(23.8 ms on pause)* | **2.9× fewer ASR errors** | **Up to 24× faster LLM** | **291 MiB** dirty RAM |
| :---: | :---: | :---: | :---: |
| 1× real-time paced key-up compute | Runtime CoreML cache fix | Fused speculative Metal decode | 16 GB MacBook Air friendly |

---

## Quick Start

**Requirements:** Apple Silicon Mac (M1–M5, 16 GB+ RAM), macOS 14+, [Rust](https://rustup.rs/), and [Homebrew](https://brew.sh/).

```bash
git clone https://github.com/kaimorales/cadent.git
cd cadent

# 1. Install llama.cpp (Metal backend)
brew install llama.cpp

# 2. Download models (~1.54 GB: CoreML Nemotron 0.6B + Qwen2.5-1.5B-Q4_K_M)
#    Pass --turbo for a smaller ~1.07 GB stack (Qwen2.5-0.5B)
./scripts/download_models.sh

# 3. Build & ad-hoc codesign Cadent.app (no Xcode project required)
./scripts/build_app.sh

# 4. Launch
open Cadent.app
```

Grant **Microphone** and **Accessibility** permissions when prompted (**System Settings → Privacy & Security**). Hold `Fn` or `Right Option` to dictate, or double-tap to latch hands-free mode. Verify your setup anytime with `./target/release/cadent doctor`.

---

## How Cadent Improves These Models

Off-the-shelf local dictation pipelines are either slow (600–4,800 ms per utterance over HTTP to Ollama/`llama-server`) or inaccurate on low-latency streaming exports. Cadent fixes both at the systems level.

### 1. Fixing Streaming CoreML ASR — `2.9×` Fewer Word Errors

We wanted streaming ASR (`aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8`, 160 ms chunks) pinned to the Apple Neural Engine so it never fights the LLM for the GPU. Out of the box, it ran in ~10 ms per chunk — **but its accuracy was broken (`12.44%` clean / `24.32%` other WER)**.

Inspecting `encoder.mlmodelc/model.mil` showed why: every 2-frame audio chunk emits 2 committed frames plus 1 right-context lookahead frame, and the exported graph appends **all 3 frames** to the FastConformer caches without NeMo's `cache_drop_size=1` drop. Without retraining or re-exporting, [`objc/coreml_asr.m`](objc/coreml_asr.m) slices the FP16 `MLMultiArray` ping-pong caches at the Objective-C boundary (`old[2:] ++ cur[0:2]`), eliminating **962 word errors across 400 LibriSpeech utterances**.

<p align="center">
  <img src="assets/chart-asr-wer.svg" alt="CoreML Streaming ASR Word Error Rate Improvement" width="100%" />
</p>

### 2. Speculative Local LLM Editing — Up to `16×–24×` Faster on Metal

Because the Metal GPU sits mostly idle while you speak, Cadent adapts **PredGen**-style input-time speculative verification ([Li & Grover, COLM 2025](https://arxiv.org/abs/2506.15556)) in [`csrc/llm_engine.cpp`](csrc/llm_engine.cpp):

- Background calls clean growing partials during speech and warm a **Longest Common Prefix (LCP) KV cache**.
- At key-up, Cadent trims trailing punctuation, stitches newly spoken tail words onto the cleaned draft, and fuses `[Δprompt, draft]` into a **single causal forward pass** — with exact greedy rollback whenever you self-correct mid-sentence.

<p align="center">
  <img src="assets/chart-llm-speedup.svg" alt="Local LLM Rewrite Latency Speedup on Apple Silicon Metal" width="100%" />
</p>

### 3. Apple Silicon Hardware Tuning — Dodging the `ggml-metal` Cliff & GPU Contention

Profiling `llama.cpp`'s Metal backend across `B = 1..256` ([`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp)) uncovered a sharp **+138% dispatch cliff at `B = 16 → 17`** (`11.85 → 28.24 ms` on `Qwen2.5-1.5B-Q4_K_M`), followed by a nearly flat plateau through `B = 128` (`+111` tokens for just `+6.73 ms`). Cadent's scheduler avoids `B ∈ [17, 32]` and fuses larger verifications up to `B = 256`.

At the same time, benchmarking concurrent CoreML + Metal execution ([`tools/bench_contention.mm`](tools/bench_contention.mm)) showed that running ASR on GPU (`CPUAndGPU`) slows ASR by **+81.5%** and concurrent Metal LLM passes by **+16.4–17.7%**. Pinning ASR to `CPUAndNeuralEngine` drops contention to **+7.2% ASR** and **+2.8–6.3% LLM**.

<p align="center">
  <img src="assets/chart-metal-hardware.svg" alt="Apple Silicon Hardware Findings: Metal Dispatch Cliff and ANE Isolation" width="100%" />
</p>

---

## End-to-End Benchmarks

Measured on an **Apple M5 Pro (48 GB)** running macOS 27.2 and Homebrew `llama.cpp` 1.1.1 (build 12977), with `Nemotron 0.6B` CoreML INT8 + `Qwen2.5-1.5B-Q4_K_M`:

| Benchmark | Result | Details |
| --- | --- | --- |
| **1× real-time paced key-up** *(real speech)* | **78.6 ms → 63.5 ms** p50 | 15 `DisfluencySpeech` clips at 0 ms → 280 ms pause (`153.3 → 105.1 ms` p95) |
| **1× real-time paced key-up** *(clean dictation)* | **70.5 ms → 23.8 ms** p50 | 5 macOS `say` clips at 0 ms → 280 ms pause (`0.2 ms` LLM exact hit at 280 ms) |
| **Post-drain finalization** *(50 real clips)* | **37.0 ms → 10.4 ms** p50 | `DisfluencySpeech`, 0 ms → 280 ms pause (`4.5%` host-timed background LLM ratio) |
| **ASR — CoreML ANE** *(default, 160 ms)* | **4.23%** clean / **9.92%** other | 400 LibriSpeech utts (7 speakers), `15 ms` p99 tail, `0.072×` RTF |
| **ASR — ONNX CPU** *(accuracy mode, 560 ms)* | **2.25%** clean / **5.57%** other | Same 400 LibriSpeech utts, `32 ms` p50 tail (one-line switch in `config.toml`) |
| **Memory footprint** | **1.20 GiB** RSS / **291 MiB** dirty | `~1.54 GB` weights on disk (GGUF weights read-only `mmap`'d) |

*Key-up timings start before synchronous final-chunk ASR ingestion (zero pre-timer drain) and exclude macOS `AXSelectedText` caret insertion (~1–3 ms).*

---

## Features

- **Zero-touch insertion** — writes straight into the focused text field via macOS Accessibility (`AXSelectedText`) with automatic multi-type clipboard fallback and restore.
- **Native macOS feel** — lightweight menu bar icon and minimal floating audio waveform pill built directly on AppKit (no webviews, no Electron).
- **16 GB Mac friendly** — automatic idle LLM unload frees GPU/unified memory after inactivity.
- **Hot-reloadable `config.toml`** — copy [`config.example.toml`](config.example.toml) to `~/Library/Application Support/cadent/config.toml` (or `./config.toml`) and click **Menu Bar → Reload Config** to live-edit:
  - **ASR engine:** `"nemotron-ane"` (fastest tail), `"nemotron"` (560 ms ONNX CPU, lowest WER), `"parakeet"`, `"parakeet-eou"`, or `"apple"`.
  - **LLM & style:** swap GGUF models, pick `"formal"` / `"casual"` / `"very_casual"` presets, or toggle `"auto"` smart gate vs `"always"`.
  - **Dictionary & snippets:** single-pass Aho-Corasick spelling corrections (`[[dictionary]]`) and spoken phrase expansions (`[snippets]`).

---

## CLI & Reproducible Benchmarks

```bash
cadent                              # Launch menu bar app + floating pill
cadent doctor                       # Check permissions, mic, ASR & LLM models
cadent once clip.wav                # Transcribe + clean a single WAV file
cadent bench paced 15 <model.gguf>  # 1x real-time paced key-up latency + phys_footprint
cadent bench corpus <dir> 200       # LibriSpeech WER + 95% bootstrap CI + p99 tail
cadent bench factorial 150 <gguf>   # 3x2 speculation ablation matrix
```

Standalone hardware profilers for reproducing the `ggml-metal` curve and ANE/GPU contention numbers live in [`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp) and [`tools/bench_contention.mm`](tools/bench_contention.mm) (compile commands are at the top of each file).

## License

[MIT](LICENSE)
