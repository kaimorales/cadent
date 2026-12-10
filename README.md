# Cadent

100% local, low-latency push-to-talk voice dictation for Apple Silicon macOS — built in **Rust**, **C++/Metal**, and thin **Objective-C** (zero Swift, zero Python, zero Electron).

Hold `Fn` (or `Right Option`), speak naturally with filler words or mid-sentence corrections (*"Tuesday, wait no, Thursday"*), release, and cleaned text lands straight at your cursor.

## Features

- **Completely offline** — no cloud APIs, no telemetry, and no local HTTP servers (`llama.cpp` runs in-process on Metal).
- **Fast on Apple Silicon** — streaming CoreML speech recognition on the Neural Engine paired with speculative KV-cached LLM editing on the Metal GPU.
- **16 GB Mac friendly** — ~1.54 GB models on disk (~1.07 GB with `--turbo`), `1.20 GiB` process RSS (`291 MiB` dirty `phys_footprint`), automatic idle LLM unload.
- **Native macOS UI** — lightweight menu bar icon, floating waveform pill, direct Accessibility (`AXSelectedText`) insertion with clipboard fallback.
- **Hot-reloadable config** — customize hotkeys, ASR/LLM models, writing style, custom dictionary spellings, and voice snippets in `config.toml`.

## Quick Start

**Requirements:** Apple Silicon Mac, macOS 14+, [Rust](https://rustup.rs/), and [Homebrew](https://brew.sh/).

```bash
git clone https://github.com/kaimorales/cadent.git
cd cadent

# 1. Install llama.cpp (Metal backend)
brew install llama.cpp

# 2. Download default models (~1.54 GB: CoreML Nemotron 0.6B + Qwen2.5-1.5B-Q4_K_M)
#    Or pass --turbo for a smaller ~1.07 GB stack (Qwen2.5-0.5B)
./scripts/download_models.sh

# 3. Build and ad-hoc codesign Cadent.app
./scripts/build_app.sh

# 4. Launch
open Cadent.app
```

When prompted, grant **Microphone** and **Accessibility** permissions in **System Settings → Privacy & Security**. Hold `Fn` or `Right Option` to dictate, or double-tap to latch hands-free mode.

To verify your setup from the terminal:

```bash
./target/release/cadent doctor
```

## Performance

Measured on an **Apple M5 Pro (48 GB)** running macOS 27.2 and Homebrew `llama.cpp` 1.1.1 (build 12977), with `Nemotron 0.6B` CoreML INT8 + `Qwen2.5-1.5B-Q4_K_M`:

| Metric | Result | Notes |
| --- | --- | --- |
| **Key-up compute latency** (1× paced, real speech) | **78.6 ms → 63.5 ms** p50 | 15 `DisfluencySpeech` clips at 0 ms → 280 ms trailing pause (`153.3 → 105.1 ms` p95) |
| **Key-up compute latency** (1× paced, synthetic) | **70.5 ms → 23.8 ms** p50 | 5 macOS `say` clips at 0 ms → 280 ms pause (`0.2 ms` LLM exact hit at 280 ms) |
| **Post-drain finalization** (50 real clips) | **37.0 ms → 10.4 ms** p50 | `DisfluencySpeech`, 0 ms → 280 ms pause (`4.5%` host-timed background LLM ratio) |
| **ASR accuracy — CoreML ANE** (160 ms chunks) | **4.23%** clean / **9.92%** other | 400 LibriSpeech utts (7 speakers), `15 ms` p99 tail, `0.072×` RTF |
| **ASR accuracy — ONNX CPU** (560 ms chunks) | **2.25%** clean / **5.57%** other | Same 400 LibriSpeech utts, `32 ms` p50 tail (switchable in `config.toml`) |
| **Memory footprint** | **1.20 GiB** RSS / **291 MiB** dirty | `~1.54 GB` weights on disk (GGUF weights read-only `mmap`'d) |

*Note: Key-up timings start before synchronous final-chunk ASR ingestion (zero pre-timer drain) and exclude macOS `AXSelectedText` caret insertion (~1–3 ms).*

## How It Works

1. **CoreML streaming cache repair (`cache_drop_size=1`)** — The compiled [`aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8`](https://huggingface.co/aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8) encoder appends all 3 frames per 2-frame audio chunk without dropping the right-context lookahead frame. Slicing the FP16 ping-pong `MLMultiArray` caches at the Objective-C boundary drops LibriSpeech micro-WER from `12.44% → 4.23%` (`test-clean`) and `24.32% → 9.92%` (`test-other`) without re-exporting.
2. **Disjoint ANE + Metal execution** — Pinning CoreML ASR to `CPUAndNeuralEngine` avoids GPU contention with the Metal LLM (`CPUAndGPU` slows ASR by `+81.5%` and concurrent LLM passes by `+16–18%` in [`tools/bench_contention.mm`](tools/bench_contention.mm)).
3. **Input-time speculative editing** — Adapts **PredGen**-style speculative verification ([Li & Grover, COLM 2025](https://arxiv.org/abs/2506.15556)) to warm an LCP KV cache during speech and fuse `[Δprompt, draft]` into one causal verification pass with greedy rollback on self-corrections. Profiling `ggml-metal` ([`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp)) uncovered a `+138%` dispatch cliff at `B = 16 → 17` (`11.85 → 28.24 ms`), so Cadent's scheduler avoids `B ∈ [17, 32]` and fuses larger passes up to `B = 256`.

## Configuration

Copy [`config.example.toml`](config.example.toml) to `~/Library/Application Support/cadent/config.toml` (or `./config.toml`) and click **Menu Bar → Reload Config** to apply changes live:

- **ASR backend (`[asr].engine`)**: `"nemotron-ane"` (fastest tail, default), `"nemotron"` (560 ms ONNX CPU, highest accuracy), `"parakeet"`, `"parakeet-eou"`, or `"apple"`.
- **LLM cleanup (`[llm]`)**: switch GGUF models, toggle `"auto"` smart gate vs `"always"`, or disable idle unloading.
- **Style, dictionary & snippets**: set `[style].preset` (`"formal"`, `"casual"`, `"very_casual"`), add `[[dictionary]]` spelling corrections, or define `[snippets]` voice expansions.

## CLI & Benchmarks

```bash
cadent                              # Launch menu bar app + floating pill
cadent doctor                       # Check permissions, mic, ASR & LLM models
cadent once clip.wav                # Transcribe + clean a single WAV file
cadent bench paced 15 <model.gguf>  # 1x real-time paced key-up latency + phys_footprint
cadent bench corpus <dir> 200       # LibriSpeech WER + 95% bootstrap CI + p99 tail
cadent bench factorial 150 <gguf>   # 3x2 speculation ablation matrix
```

Standalone hardware microbenchmarks for reproducing the `ggml-metal` batch-size curve (`B = 1..256`) and ANE/GPU contention measurements live in [`tools/profile_metal_256.cpp`](tools/profile_metal_256.cpp) and [`tools/bench_contention.mm`](tools/bench_contention.mm) (build commands are at the top of each file).

## License

[MIT](LICENSE)
