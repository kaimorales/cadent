<div align="center">

<img src="assets/cadent-icon.svg" alt="Cadent icon" width="76" height="76" />

# Cadent

An ultrafast, 100% local dictation tool for Mac.

Rust, C++/Metal, and thin Objective-C. Zero Swift, zero Python, zero Electron, zero cloud.

[![Download v0.2.0](https://img.shields.io/badge/download-v0.2.0%20arm64-f54e00?style=flat-square&logo=apple&logoColor=edecec)](https://github.com/kaimorales/cadent/releases/latest)
[![macOS 14+](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-14120b?style=flat-square)](#quick-start)
[![Stack](https://img.shields.io/badge/stack-Rust%20%2B%20C%2B%2B%2FMetal%20%2B%20ObjC-26251e?style=flat-square)](#how-cadent-improves-these-models)
[![Offline](https://img.shields.io/badge/runtime-100%25%20local-34785c?style=flat-square)](#features)
[![License: MIT](https://img.shields.io/badge/license-MIT-26251e?style=flat-square)](LICENSE)

</div>

---

Hold your chosen key (or press once in toggle mode), speak naturally with fillers or mid-sentence corrections, and cleaned text inserts straight at your cursor.

> **Spoken:** *"um so let's push the design review to Tuesday wait no make it Thursday at three thirty pm"*
>
> **Inserted (~64 ms after key-up):** `Let's push the design review to Thursday at 3:30 PM.`

CoreML streaming speech recognition runs on the Apple Neural Engine while `llama.cpp` runs in-process on Metal — no network requests and no local HTTP server.

| **63.5 ms** *(23.8 ms on pause)* | **2.9× fewer ASR errors** | **Up to 24× faster LLM** | **291 MiB** dirty RAM |
| :---: | :---: | :---: | :---: |
| 1× real-time paced key-up compute | Runtime CoreML cache fix | Fused speculative Metal decode | Runs on 16 GB MacBook Air |

---

## Quick start

### Download (Apple Silicon, macOS 14+)

No Homebrew, Xcode, or Rust required. `Cadent.app` bundles `llama.cpp` and its Metal/CPU/BLAS backends directly.

1. Download **[Cadent-v0.2.0-arm64.zip](https://github.com/kaimorales/cadent/releases/download/v0.2.0/Cadent-v0.2.0-arm64.zip)** from [Releases](https://github.com/kaimorales/cadent/releases/latest), unzip it, and move `Cadent.app` to `/Applications`.
2. Because `v0.2.0` is ad-hoc signed (not Apple-notarized), clear the download quarantine flag once before first launch:

```bash
xattr -cr /Applications/Cadent.app
open /Applications/Cadent.app
```

3. Open the menu bar icon → **Models** → **Download recommended stack (~1.5 GB)** to fetch `Nemotron 0.6B CoreML` + `Qwen2.5-1.5B-Q4_K_M` into `~/Library/Application Support/cadent/models` (or pick the smaller `0.5B` / higher-precision `Q8_0` presets, or drop any `.gguf` into that folder).

### Build from source

**Requirements:** Apple Silicon Mac (16 GB+ RAM), macOS 14+, [Rust](https://rustup.rs/), and [Homebrew](https://brew.sh/).

```bash
git clone https://github.com/kaimorales/cadent.git
cd cadent

# 1. Install llama.cpp (Metal backend)
brew install llama.cpp

# 2. Download models (~1.54 GB: CoreML Nemotron 0.6B + Qwen2.5-1.5B-Q4_K_M)
#    Pass --turbo for a smaller ~1.07 GB stack (Qwen2.5-0.5B)
./scripts/download_models.sh

# 3. Build and bundle a self-contained Cadent.app
./scripts/build_app.sh

# 4. Launch
open Cadent.app
```

### Permissions and trigger setup

Grant **Microphone** and **Accessibility** permissions when prompted (**System Settings → Privacy & Security**). From the menu bar you can pick any **Trigger key** (`Option + Space`, `Fn`, `Right Option`, `Left Option`, `Right Command`, `Right Control`, `F18`, `F19`, or **Record custom key…** for any modifier, shortcut combo, or side mouse button) and switch between **Push to talk** (hold to speak) and **Toggle (mute / unmute)** (press to start, press again to stop).

Verify your local setup anytime with `/Applications/Cadent.app/Contents/MacOS/cadent doctor`.

---

## How Cadent improves these models

Standard local dictation stacks either stall behind HTTP round-trips to Ollama/`llama-server` (600–4,800 ms per utterance) or lose accuracy on low-latency streaming exports. Cadent fixes both at the systems layer.

### 1. Streaming CoreML ASR — 2.9× fewer word errors

Pinning streaming ASR (`aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8`, 160 ms chunks) to the Apple Neural Engine keeps it off the Metal GPU, running in ~10 ms per chunk. Out of the box, however, its LibriSpeech micro-WER is `12.44%` clean and `24.32%` other.

Inspecting `encoder.mlmodelc/model.mil` showed why: each 2-frame audio chunk emits 2 committed frames plus 1 right-context lookahead frame, and the exported graph appends all 3 frames to the FastConformer caches without NeMo's `cache_drop_size=1` drop. Without retraining or re-exporting, [`objc/coreml_asr.m`](objc/coreml_asr.m) slices the FP16 `MLMultiArray` ping-pong caches at the Objective-C boundary (`old[2:] ++ cur[0:2]`), eliminating **962 word errors across 400 LibriSpeech utterances**.

<p align="center">
  <img src="assets/chart-asr-wer.svg" alt="CoreML streaming ASR word error rate before and after cache_drop_size=1" width="100%" />
</p>

### 2. Speculative local LLM editing — up to 24× faster on Metal

While you speak, the Metal GPU sits mostly idle. Cadent adapts **PredGen**-style input-time speculative verification ([Li & Grover, COLM 2025](https://arxiv.org/abs/2506.15556)) in [`csrc/llm_engine.cpp`](csrc/llm_engine.cpp):

- Background calls clean growing partials during speech and warm a Longest Common Prefix (LCP) KV cache.
- At key-up, Cadent trims trailing punctuation, stitches newly spoken tail tokens onto the cleaned draft, and fuses `[Δprompt, draft]` into a single causal forward pass with greedy rollback on mid-sentence corrections.

<p align="center">
  <img src="assets/chart-llm-speedup.svg" alt="Local LLM rewrite latency speedup on Apple Silicon Metal" width="100%" />
</p>

### 3. Apple Silicon hardware profile — `ggml-metal` cliff and ANE isolation

Profiling `llama.cpp`'s Metal backend across `B = 1..256` ([`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp)) revealed a `+138%` dispatch cliff at `B = 16 → 17` (`11.85 → 28.24 ms` on `Qwen2.5-1.5B-Q4_K_M`), followed by a flat plateau through `B = 128` (`+111` tokens for `+6.73 ms`). Cadent's scheduler avoids `B ∈ [17, 32]` and fuses larger passes up to `B = 256`.

Concurrent hardware profiling ([`tools/bench_contention.mm`](tools/bench_contention.mm)) showed that running CoreML ASR on GPU (`CPUAndGPU`) slows ASR by `+81.5%` and Metal LLM passes by `+16.4–17.7%`. Pinning ASR to `CPUAndNeuralEngine` drops contention to `+7.2%` ASR and `+2.8–6.3%` LLM.

<p align="center">
  <img src="assets/chart-metal-hardware.svg" alt="Apple Silicon hardware profiling: ggml-metal dispatch cliff and ANE isolation" width="100%" />
</p>

---

## End-to-end benchmarks

Measured on an **Apple M5 Pro (48 GB)** running macOS 27.2 and Homebrew `llama.cpp` 1.1.1 (build 12977), with `Nemotron 0.6B` CoreML INT8 + `Qwen2.5-1.5B-Q4_K_M`:

| Benchmark | Result | Details |
| --- | --- | --- |
| **1× real-time paced key-up** *(real speech)* | **78.6 ms → 63.5 ms** p50 | 15 `DisfluencySpeech` clips at 0 ms → 280 ms pause (`153.3 → 105.1 ms` p95) |
| **1× real-time paced key-up** *(clean dictation)* | **70.5 ms → 23.8 ms** p50 | 5 macOS `say` clips at 0 ms → 280 ms pause (`0.2 ms` LLM exact hit at 280 ms) |
| **Post-drain finalization** *(50 real clips)* | **37.0 ms → 10.4 ms** p50 | `DisfluencySpeech`, 0 ms → 280 ms pause (`4.5%` host-timed background LLM ratio) |
| **ASR — CoreML ANE** *(default, 160 ms)* | **4.23%** clean / **9.92%** other | 400 LibriSpeech utts (7 speakers), `15 ms` p99 tail, `0.072×` RTF |
| **ASR — ONNX CPU** *(accuracy mode, 560 ms)* | **2.25%** clean / **5.57%** other | Same 400 LibriSpeech utts, `32 ms` p50 tail (switchable in `config.toml`) |
| **Memory footprint** | **1.20 GiB** RSS / **291 MiB** dirty | `~1.54 GB` weights on disk (GGUF weights read-only `mmap`'d) |

*Key-up timings start before synchronous final-chunk ASR ingestion (zero pre-timer drain) and exclude macOS `AXSelectedText` caret insertion (~1–3 ms).*

---

## Features

- **Native Workbench desktop app** — open from the menu bar, Dock, or `cadent app` to inspect live dictation statistics (words, WPM, time saved vs. 45 WPM typing, p50/p95 latency, proportional ASR/LLM/Insert breakdown, 14-day activity chart, top apps), searchable dictation history (final text vs. raw speech transcript, app filter, copy, delete, JSON export), live custom dictionary & voice snippets editor, and engine/trigger settings. Shortcuts: `Cmd+1..4` switch tabs, `Cmd+F` focuses history search.
- **Edit by voice (selected-text transform)** — highlight text in any app, hold your trigger key, and say an instruction (*"make this concise"*, *"turn this into bullet points"*, *"fix grammar"*, *"translate to Spanish"*) to rewrite the selection in place using the already-loaded local Metal LLM.
- **Per-app adaptive profiles & code mode** — automatically adapts formatting to the active app: spoken symbol/code formatting in IDEs and terminals (*"engine dot rs"* → `engine.rs`, *"dash dash release"* → `--release`), casual tone in Slack/Messages/Discord, and formal prose in Mail/Docs.
- **Screen-context hotword biasing & exact identifier matching** — reads visible identifiers from the focused window and biases both CoreML RNN-T decoding (non-blank BPE prefix trie) and post-ASR exact casing (`"core audio"` → `CoreAudio`, `"handle hot key"` → `handle_hotkey`) alongside custom dictionary entries.
- **Live HUD streaming preview** — flat 4px warm-dark AppKit HUD with live RMS audio bars, elapsed time, and an optional quiet single-line streaming transcript strip while speaking.
- **Flexible trigger keys and modes** — switch live between **Push to talk** (hold to speak; double-tap to latch hands-free) and **Toggle** (press to start, press again to stop). Bind any modifier, function key, custom shortcut, or side mouse button.
- **Instant auto-paste and clipboard fallback** — replaces selected text or inserts at the caret in ~0.5–1.5 ms via direct `AXSelectedText` (native controls) or zero-sleep `Cmd+V` with background clipboard pre-snapshotting (browsers, Electron, terminals). If no text field is focused, the transcript copies automatically to your clipboard.
- **16 GB Mac friendly & model-agnostic** — automatic idle LLM unload frees unified memory after inactivity. Drop any `llama.cpp`-compatible `.gguf` into `models/` and switch live, or 1-click download curated presets directly from the app.

---

## CLI and reproducible benchmarks

```bash
cadent                              # Launch menu bar app (opens Workbench window via .app)
cadent app                          # Launch daemon and open the Workbench window immediately
cadent stats                        # Print local dictation stats (WPM, p50/p95, top apps)
cadent history [query]              # Search recent dictation history from cadent.db
cadent doctor                       # Check permissions, mic, ASR & LLM models
cadent once clip.wav                # Transcribe + clean a single WAV file
cadent bench paced 15 <model.gguf>  # 1x real-time paced key-up latency + phys_footprint
cadent bench corpus <dir> 200       # LibriSpeech WER + 95% bootstrap CI + p99 tail
cadent bench factorial 150 <gguf>   # 3x2 speculation ablation matrix
```

Standalone hardware profilers for the `ggml-metal` curve and ANE/GPU contention measurements live in [`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp) and [`tools/bench_contention.mm`](tools/bench_contention.mm) (build instructions at the top of each file).

## License

[MIT](LICENSE)
