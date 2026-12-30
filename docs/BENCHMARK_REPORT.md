# BitLUT-Edge v4.0 x86 AVX-512 Benchmark Report

> **Version note:** This report covers the **v4.0 AVX-512 engine** on x86_64 and remains the reference for the `.blut` v4 quantization format and PPL/speed methodology. The v4.1 release adds macOS Apple Silicon packaging (ARM NEON + OpenMP) and the local assistant / Friends Circle product layer; measured Apple M2 numbers are summarized in the main [README](../README.md#measured-performance).

> **Scope**: BitLUT-Edge v4.0 is a **2/3/4-bit mixed-precision T-MAC LUT inference engine** in pure C++17 + AVX-512 (`Qwen2.5-1.5B-Instruct`: 571.88 MiB, 5.15× vs FP16 / 10.30× vs FP32; lightweight v3.1: 548.11 MiB, 5.37× vs FP16). All performance numbers in this report are **real measured wall-clock values** with zero extrapolation.

---

## 1. Hardware & Test Environment

| Component | Specification |
|---|---|
| **CPU** | Intel(R) Xeon(R) 6985P-C (x86_64, 2 physical cores, `AVX-512F / BW / VL / VNNI / AVX2 / FMA / F16C`) |
| **Memory** | 7.8 GiB RAM (0 Swap), pure CPU execution, strict `VmRSS < 5.0 GB` budget |
| **Compiler** | `g++ 12.2.0` (`-O3 -std=c++17 -march=native -fopenmp -funroll-loops -fno-math-errno -fno-trapping-math -flto`) |
| **`llama.cpp` Baseline** | Built from latest `ggml-org/llama.cpp` source (`-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`, AVX-512) |
| **Benchmarks** | WikiText-2 (`wikitext-2-raw-v1` test split, 32 chunks × 512 context = 16,352 tokens); ARC-Easy (250 questions) |

---

## 2. Head-to-Head Comparison (`Qwen2.5-1.5B-Instruct`, 2 Physical Cores, `-t 2`)

| Engine / Quantization | Size (MiB) | Compression (vs FP16) | WikiText-2 PPL *(Half-Window)* | WikiText-2 PPL *(Full-Window)* | ARC-Easy (250 Qs) | 2T Prefill `pp64` (tok/s) | 2T Decode `tg64` (tok/s) | Peak `VmHWM` (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch BF16 (Original) | 2,944.44 | 1.00× | — | 11.5355 | 69.60% (174/250) | 55.79 | 4.36 | 3,557.62 |
| PyTorch Dynamic INT8 | — | — | — | — | — | 32.09 | 1.87 | 4,285.47 |
| Naive RTN 2-bit | ~440 | ~6.7× | — | 735,195.65 | Collapsed | — | — | — |
| **BitLUT-Edge v3.1** (2/3/4-bit) | **548.11** | **5.37×** | — | 17.0036 | **63.20%** *(90.80% ret.)* | 39.01 | **32.67** | **554.60** |
| **BitLUT-Edge v4.0** (ActOrder + Batch-Prefill) | **571.88** | **5.15×** | **12.3331** | **16.5456** | — | **112.74*** | **19.36*** | **589.10** |
| `llama.cpp` `IQ2_M` (AVX-512) | 573.21 | 5.14× | 13.1312 ± 0.39 | — | — | 126.01 *(pp512: 152.64)* | 8.60 *(tg128: 7.98)* | 650.93 |
| `llama.cpp` `Q2_K` (AVX-512) | 644.97 | 4.57× | 12.1387 ± 0.36 | — | — | 94.20 *(pp512: 102.75)* | 12.92 *(tg128: 13.27)* | 987.94 |
| `llama.cpp` `IQ3_XS` (AVX-512) | 697.80 | 4.22× | 10.1907 ± 0.30 | — | — | **133.27** *(pp512: 168.11)* | 5.95 *(tg128: 5.95)* | 775.62 |

> `*` **Measurement Notes**:
> 1. **Half-Window vs Full-Window PPL**: `llama-perplexity -c 512 --chunks 32` evaluates NLL only over the second half (256 tokens) of each 512-token chunk. BitLUT-Edge v4.0's native C++ `--ppl` evaluator reports both full-window (`16.5456`) and exact half-window (`12.3331`) PPL on the exact same 32 chunks, beating `llama.cpp IQ2_M` (`13.1312`) by `-0.80 PPL` at a smaller disk footprint (`571.88 MiB` vs `573.21 MiB`).
> 2. **v4.0 Wall-Clock Host Contention**: During the v4.0 wall-clock benchmark window, an external container sibling process consumed ~0.8 of the 2 physical cores. Even under contention, v4.0's L1-resident Batched LUT-GEMM Prefill achieved **112.74 tok/s** (TTFT 567.7 ms, 5.82×–8.06× its concurrent Decode rate vs 1.19× in v3.1) and **19.36 tok/s** Decode (2.25× `IQ2_M`).
> 3. **Single-Process 8-Way Concurrency**: BitLUT-Edge v4.0 ran 8 independent concurrent sessions sharing `mmap` weights with zero OOM at `VmRSS = 575.2 MB` / `VmHWM = 611.7 MB`.

---

## 3. `Qwen2.5-0.5B-Instruct` Evolution & Hadamard Rotation Ablation

| Version / Method | Size (MiB) | Compression (vs FP16) | WikiText-2 PPL (Full-Window) | ARC-Easy (250 Qs) | 2T Decode (tok/s) | `VmHWM` (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Original FP32 | 942.32 *(FP16)* | 1.00× | 17.6520 | 54.00% | 6.94 | 3,502.29 |
| BitLUT v2.1 (No Hadamard) | 153.56 | 6.14× | 78.1058 | 31.20% | 61.66 | 156.30 |
| Ablation: + Hadamard (Pure 2-bit) | ~154 | ~6.1× | 54.1578 *(-30.7%)* | — | — | — |
| **BitLUT v3.0/v3.1** | **168.04** | **5.61×** | **29.9056** | **45.20%** *(83.7% ret.)* | **96.69** | **171.50** |

---

## 4. Verbatim 128-Token Generation Verification (`Qwen2.5-1.5B-Instruct`)

Full verbatim outputs are stored in `results/gen_compare_1.5b_v40.json`:
- **Math (Chickens & Rabbits)**: v4.0 (`--rep-penalty 1.0`) completely eliminates v3.1's Chinese character drift, cleanly formulating `1. x + y = 35` and `2. 2x + 4y`.
- **Code (Python QuickSort)**: v4.0 restores the proper `if len(arr) <= 1: return arr` base case and clean Python syntax.
- **Science QA (Rayleigh Scattering & Sunsets)**: v4.0 eliminates v3.0's greedy repetition loop even at `--rep-penalty 1.0`, producing fluent Chinese prose explaining shorter-wavelength blue light scattering in the atmosphere.
