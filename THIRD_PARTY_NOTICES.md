# Third-Party Notices

BitLUT-Edge's own source code and documentation are licensed under the MIT License (see `LICENSE`). The project also uses, references, or redistributes the following third-party works. Keep this file and the license texts in `licenses/` with any redistributed source or binary build.

## 1. Qwen2.5 models and tokenizer

- **Works:** `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (model weights, tokenizer files and configuration).
- **Copyright:** © 2024 Alibaba Cloud.
- **License:** Apache License 2.0 — full text in [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt).
- **Sources:** <https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>, <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>.
- **What is distributed:**
  - In this repository: `models/Qwen2.5-1.5B-Instruct/tokenizer.json` (unmodified Qwen2.5 tokenizer JSON).
  - In release builds (DMG / exported weights): the quantized BitLUT weight files `qwen2.5_1.5b_bitlut_v4.blut` and `qwen2.5_0.5b_bitlut_v3.blut`, which are derivative works produced by quantizing the models above, and the tokenizer JSON. Original FP16/BF16 weights are not committed to git.
- **Changes:** The weights were quantized to a custom mixed 2/3/4-bit `.blut` format (Hadamard rotation + ActOrder GPTQ). Qwen2.5 is a trademark of its respective owner; this project is not affiliated with or endorsed by Alibaba Cloud.

## 2. LLVM OpenMP runtime (`vendor/libomp/`)

- **Files:** `vendor/libomp/libomp.dylib`, `vendor/libomp/omp.h`, `vendor/libomp/README.txt`.
- **Source:** LLVM `openmp` project runtime, as shipped in the PyTorch macOS arm64 wheel; the install name has been rewritten to `@rpath/libomp.dylib` and the dylib ad-hoc signed for this project. `omp.h` is the LLVM OpenMP header.
- **License:** Apache License v2.0 with LLVM Exceptions — full text in [`vendor/libomp/LICENSE.TXT`](vendor/libomp/LICENSE.TXT) and [`licenses/LLVM-OpenMP-LICENSE.TXT`](licenses/LLVM-OpenMP-LICENSE.TXT).
- **Copyright:** © The LLVM Project contributors.

## 3. CPython 3.12 standalone runtime (`vendor/python/`, release builds only)

- **Files:** Not tracked in git (excluded by `.gitignore`); copied into the built `.app` / web bundle under `Resources/python/` or `python/`.
- **Description:** An unmodified CPython 3.12 standalone runtime for macOS arm64 (python-build-standalone layout). The project servers and UI use only the Python standard library.
- **License:** Python Software Foundation License Version 2 — full text in [`licenses/Python-3.12-LICENSE.txt`](licenses/Python-3.12-LICENSE.txt) (also shipped inside the runtime as `lib/python3.12/LICENSE.txt`). Third-party libraries included inside the standalone runtime (e.g. OpenSSL, SQLite, libffi, zlib) remain under their respective licenses, listed in the runtime's own license files.

## 4. Benchmark datasets and baselines (not redistributed)

- **WikiText-2** (`wikitext-2-raw-v1`) and **ARC-Easy** are used only for local evaluation. They are not committed to this repository. See the dataset pages for their respective licenses and citation requirements.
- **`llama.cpp`** / **GGUF** quantized models are used only as an external benchmark baseline, built separately. No `llama.cpp` source or binaries are included. `llama.cpp` is MIT-licensed.
- **PyTorch, Transformers, safetensors, datasets, NumPy, pandas, pyarrow, huggingface-hub** are development/quantization dependencies listed in `requirements.txt`; none are bundled in the repository or runtime releases. Each remains under its own license.

## 5. Design inspiration

- The three-layer Mem-OS memory model in `app/mem_os.py` mirrors the behaviour of the original **BitLUT-Chat** `memory_manager.hpp` prototype by the project author. No third-party code is included from that prototype beyond the author's own work.

## 6. UI and assets

- The web UI (`app/index.html`) is a single self-contained file with no external JavaScript or CSS dependencies; icons are inline SVG.
- `packaging/icon.icns` and the screenshots in `docs/assets/` are original project assets.

---

For questions about licensing, please open an issue in this repository.
