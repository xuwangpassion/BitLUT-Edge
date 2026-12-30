#!/usr/bin/env bash
# End-to-end build, quantization, and benchmark script for BitLUT-Edge (v4.1 layout)
set -euo pipefail

MODEL_DIR="${BITLUT_MODEL_DIR:-models/Qwen2.5-1.5B-Instruct}"
DATA_DIR="${BITLUT_DATA_DIR:-data}"
BLUT_OUT="exports/qwen2.5_1.5b_bitlut_v4.blut"
THREADS="${THREADS:-2}"

echo "[1/3] Building pure C++17 AVX-512 engine (./bitlut_cli)..."
make clean && make

if [ ! -f "$BLUT_OUT" ]; then
    echo "[2/3] Running layer-by-layer streaming quantization -> $BLUT_OUT..."
    mkdir -p exports
    BITLUT_MODEL_DIR="$MODEL_DIR" BITLUT_DATA_DIR="$DATA_DIR" \
        PYTHONPATH=. python3 src/stream_quantize_1.5b_v4.py
else
    echo "[2/3] Found existing $BLUT_OUT, skipping quantization."
fi

echo "[3/3] Running Prefill + Decode & 8-way concurrency benchmarks (@ ${THREADS}T)..."
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=true \
    ./bitlut_cli --model "$BLUT_OUT" --threads "$THREADS" --bench --prompt-len 64 --gen-len 64
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=true \
    ./bitlut_cli --model "$BLUT_OUT" --threads "$THREADS" --concurrent 8 --prompt-len 64 --gen-len 64
