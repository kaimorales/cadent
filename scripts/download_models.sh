#!/usr/bin/env bash
set -euo pipefail

# Download Cadent ASR & LLM models into ./models (or $CADENT_MODELS).
# Usage:
#   ./scripts/download_models.sh              # Default CoreML + Qwen2.5-1.5B-Q4_K_M stack (~1.54 GB on disk)
#   ./scripts/download_models.sh --turbo      # Lightweight CoreML + Qwen2.5-0.5B stack (~1.07 GB on disk)
#   ./scripts/download_models.sh --bench-all  # Full ASR + LLM benchmark matrix

MODELS_DIR="${CADENT_MODELS:-$(cd "$(dirname "$0")/.." && pwd)/models}"
mkdir -p "$MODELS_DIR"

dl() {
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" && -s "$dest" ]]; then
    echo "  [cached] $dest"
    return 0
  fi
  echo "  [fetch]  $dest"
  local tmp="${dest}.part"
  curl -fSL -C - --retry 3 --retry-delay 2 -o "$tmp" "$url"
  mv "$tmp" "$dest"
}

MODE="${1:-default}"
echo "Target models dir: $MODELS_DIR (mode: $MODE)"

# --- Default ASR: CoreML Nemotron Speech Streaming 0.6B INT8 (~607 MB on disk, 160ms chunks) ---
echo "==> Nemotron Speech Streaming EN 0.6B CoreML INT8 (CPUAndNeuralEngine, 160ms streaming)"
NEM_ANE="https://huggingface.co/aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8/resolve/main"
for f in \
  config.json vocab.json \
  encoder.mlmodelc/coremldata.bin encoder.mlmodelc/model.mil encoder.mlmodelc/analytics/coremldata.bin encoder.mlmodelc/weights/weight.bin \
  decoder.mlmodelc/coremldata.bin decoder.mlmodelc/model.mil decoder.mlmodelc/analytics/coremldata.bin decoder.mlmodelc/weights/weight.bin \
  joint.mlmodelc/coremldata.bin   joint.mlmodelc/model.mil   joint.mlmodelc/analytics/coremldata.bin   joint.mlmodelc/weights/weight.bin; do
  dl "$NEM_ANE/$f" "$MODELS_DIR/nemotron-coreml-int8/$f"
done

if [[ "$MODE" == "--turbo" ]]; then
  echo "==> Turbo LLM: Qwen2.5-0.5B-Instruct Q4_K_M (~463 MiB tensors)"
  dl "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
     "$MODELS_DIR/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
  echo "Done! Turbo stack ready in $MODELS_DIR"
  exit 0
fi

# --- Default LLM: Qwen2.5-1.5B-Instruct Q4_K_M (~935 MiB tensors) ---
echo "==> Default LLM: Qwen2.5-1.5B-Instruct Q4_K_M (~935 MiB tensors)"
dl "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" \
   "$MODELS_DIR/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"

if [[ "$MODE" == "--bench-all" ]]; then
  echo "==> Nemotron Speech Streaming EN 0.6B ONNX INT8 (~891 MB, 32ms O(1) CPU fallback)"
  NEM_INT8="https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int8/resolve/main"
  dl "$NEM_INT8/encoder.onnx"       "$MODELS_DIR/nemotron-speech-streaming-en-0.6b-int8/encoder.onnx"
  dl "$NEM_INT8/decoder_joint.onnx" "$MODELS_DIR/nemotron-speech-streaming-en-0.6b-int8/decoder_joint.onnx"
  dl "$NEM_INT8/tokenizer.model"    "$MODELS_DIR/nemotron-speech-streaming-en-0.6b-int8/tokenizer.model"
  echo "==> Parakeet TDT 0.6B v3 INT8 (~670 MB)"
  PARAKEET_BASE="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main"
  dl "$PARAKEET_BASE/encoder-model.int8.onnx"       "$MODELS_DIR/parakeet-tdt-0.6b-v3-int8/encoder-model.int8.onnx"
  dl "$PARAKEET_BASE/decoder_joint-model.int8.onnx" "$MODELS_DIR/parakeet-tdt-0.6b-v3-int8/decoder_joint-model.int8.onnx"
  dl "$PARAKEET_BASE/vocab.txt"                     "$MODELS_DIR/parakeet-tdt-0.6b-v3-int8/vocab.txt"

  echo "==> Parakeet Realtime EOU 120M INT8 (~138 MB, 29ms O(1))"
  EOU_INT8="https://huggingface.co/tteokl/parakeet-eou-120m-int8-onnx/resolve/main"
  dl "$EOU_INT8/encoder.int8.onnx"       "$MODELS_DIR/parakeet-realtime-eou-120m-int8/encoder.onnx"
  dl "$EOU_INT8/decoder_joint.int8.onnx" "$MODELS_DIR/parakeet-realtime-eou-120m-int8/decoder_joint.onnx"
  dl "$EOU_INT8/tokenizer.json"          "$MODELS_DIR/parakeet-realtime-eou-120m-int8/tokenizer.json"

  echo "==> Parakeet Realtime EOU 120M FP32 (~483 MB)"
  EOU_BASE="https://huggingface.co/altunenes/parakeet-rs/resolve/main/realtime_eou_120m-v1-onnx"
  dl "$EOU_BASE/encoder.onnx"       "$MODELS_DIR/parakeet-realtime-eou-120m/encoder.onnx"
  dl "$EOU_BASE/decoder_joint.onnx" "$MODELS_DIR/parakeet-realtime-eou-120m/decoder_joint.onnx"
  dl "$EOU_BASE/tokenizer.json"     "$MODELS_DIR/parakeet-realtime-eou-120m/tokenizer.json"

  echo "==> Nemotron Speech Streaming EN 0.6B FP32 (~2.5 GB)"
  NEM_BASE="https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-speech-streaming-en-0.6b"
  dl "$NEM_BASE/encoder.onnx"       "$MODELS_DIR/nemotron-speech-streaming-en-0.6b/encoder.onnx"
  dl "$NEM_BASE/encoder.onnx.data"  "$MODELS_DIR/nemotron-speech-streaming-en-0.6b/encoder.onnx.data"
  dl "$NEM_BASE/decoder_joint.onnx" "$MODELS_DIR/nemotron-speech-streaming-en-0.6b/decoder_joint.onnx"
  dl "$NEM_BASE/tokenizer.model"    "$MODELS_DIR/nemotron-speech-streaming-en-0.6b/tokenizer.model"

  echo "==> Full Benchmark LLM Matrix (0.5B - 3B, all 16GB MacBook Air compatible)"
  dl "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
     "$MODELS_DIR/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
  dl "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf" \
     "$MODELS_DIR/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
  dl "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf" \
     "$MODELS_DIR/Qwen3-0.6B-Q4_K_M.gguf"
  dl "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf" \
     "$MODELS_DIR/Qwen3-1.7B-Q4_K_M.gguf"
  dl "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf" \
     "$MODELS_DIR/Qwen3.5-0.8B-Q4_K_M.gguf"
  dl "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf" \
     "$MODELS_DIR/Qwen3.5-2B-Q4_K_M.gguf"
  dl "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf" \
     "$MODELS_DIR/gemma-3-1b-it-Q4_K_M.gguf"
  dl "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf" \
     "$MODELS_DIR/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
fi

echo "Done! Models ready in $MODELS_DIR"
ls -lh "$MODELS_DIR"
