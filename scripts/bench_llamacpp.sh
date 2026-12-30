#!/usr/bin/env bash
# Head-to-head benchmark template against llama.cpp (AVX-512 native build)
set -euo pipefail

LLAMA_BIN="${LLAMA_BIN:-./llama.cpp/build/bin}"
GGUF_PATH="${1:-models/Qwen2.5-1.5B-Instruct-IQ2_M.gguf}"
WIKITEXT2_TXT="${2:-data/wikitext2_test.txt}"
THREADS="${THREADS:-2}"

if [ ! -x "$LLAMA_BIN/llama-bench" ]; then
    echo "Error: $LLAMA_BIN/llama-bench not found. Build llama.cpp with:"
    echo "  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON && cmake --build build -j"
    exit 1
fi

echo "[1/3] llama-bench (-t $THREADS -p 64 -n 64 -r 3)"
/usr/bin/time -v "$LLAMA_BIN/llama-bench" -m "$GGUF_PATH" -t "$THREADS" -p 64 -n 64 -r 3 -o json

echo "[2/3] llama-bench (-t $THREADS -p 512 -n 128 -r 2)"
/usr/bin/time -v "$LLAMA_BIN/llama-bench" -m "$GGUF_PATH" -t "$THREADS" -p 512 -n 128 -r 2 -o json

if [ -f "$WIKITEXT2_TXT" ]; then
    echo "[3/3] llama-perplexity (-t $THREADS -c 512 --chunks 32)"
    /usr/bin/time -v "$LLAMA_BIN/llama-perplexity" -m "$GGUF_PATH" -f "$WIKITEXT2_TXT" -t "$THREADS" -c 512 --chunks 32
fi
