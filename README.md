# BitLUT-Edge v4.1

**A self-contained local AI assistant and "Friends Circle" with a three-layer Mem-OS memory, powered by a custom 2/3/4-bit T-MAC lookup-table inference engine. Runs fully offline on Apple Silicon CPUs.**

[English](README.md) | [中文文档](README_ZH.md) | [x86 AVX-512 Benchmark Report](docs/BENCHMARK_REPORT.md)

BitLUT-Edge packs **Qwen2.5-0.5B-Instruct** and **Qwen2.5-1.5B-Instruct** into compact mixed-precision `.blut` weights (168 MiB / 572 MiB), runs them on the CPU with a dependency-free C++17 engine (ARM NEON + OpenMP on Apple Silicon, AVX-512 T-MAC kernels on x86_64), and serves a single-file web UI from a Python standard-library HTTP server. The macOS `.app` bundles the engine, both models, tokenizer, Python 3.12 runtime and OpenMP runtime — no Python install, no `pip`, no network required.

![BitLUT-Edge assistant](docs/assets/screenshot-assistant.jpg)

![BitLUT-Edge Friends Circle and Mem-OS](docs/assets/screenshot-friends.jpg)

---

## Highlights

- **Custom CPU inference engine (`src/bitlut_engine.cpp`)** — 2/3/4-bit mixed-precision T-MAC lookup-table GEMV/GEMM, Block-128 randomized Hadamard rotation + FWHT, ActOrder GPTQ quantization, `mmap`-shared `.blut` weights; ARM NEON path for Apple Silicon and AVX-512 path for x86_64.
- **Two models, one app** — switch between **0.5B** (fast, low memory) and **1.5B** (stronger) at runtime.
- **Local AI assistant** — streaming SSE output, stop generation, auto/manual context control (256–4096), max generation length, repetition penalty, CPU thread selection, TTFT/Decode readouts.
- **Friends Circle (好友圈) with Mem-OS** — five default personas plus custom profession friends, direct friend chat, WeChat auxiliary reply suggestions with multiple candidates, and a three-layer memory per contact:
  1. **Core profile** — nickname, profession, personality, reply habits, taboos, long-term facts.
  2. **Emotional state** — current mood, recent topic, intimacy score (0–100).
  3. **Episodic timeline** — timestamped events with importance and decay.
  Memory updates automatically after conversations and can be consolidated manually.
- **Quality guardrails for tiny models** — low-information message gating, degenerate-output detection and deterministic persona-aware fallbacks so the 0.5B model still produces usable friend replies.
- **Privacy by default** — the server binds only to `127.0.0.1`; chats and memories stay in `~/Library/Application Support/BitLUT-Edge/`; the signed `.app` bundle is never written to at runtime; no telemetry.
- **Genuinely self-contained macOS app** — bundled Python 3.12 runtime, tokenizer, both quantized weights, `libomp.dylib` and a native Cocoa launcher; builds a drag-to-install DMG with `make dmg`.

---

## Measured performance

### Apple Silicon (local Apple M2, 8 GB RAM, 4 threads)

`./bitlut_cli --model exports/<weight>.blut --threads 4 --bench --prompt-len 64 --gen-len 64`:

| Model | Weight size | Prefill `pp64` | TTFT | Decode `tg64` |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (`.blut` v4) | 571.9 MiB | 69.1 tok/s | 927 ms | 18.0 tok/s |
| Qwen2.5-0.5B-Instruct (`.blut` v3) | 168.0 MiB | 262.2 tok/s | 244 ms | 56.0 tok/s |

Medians of 4 runs (1.5B) and 3 runs (0.5B) on a fanless Apple M2 CPU with no GPU/Metal acceleration; numbers vary with thermal and background load. End-to-end chat TTFT is higher because it includes tokenization and the prompt/system-message overhead.

### x86_64 AVX-512 (v4.0 engine reference)

The full report and raw JSON are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) and `results/`. Headline numbers for Qwen2.5-1.5B-Instruct on a 2-physical-core Intel Xeon 6985P-C (AVX-512, 2 threads):

| Engine / quantization | Size (MiB) | WikiText-2 PPL (half-window) | Prefill `pp64` (tok/s) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| **BitLUT-Edge v4.0** (2/3/4-bit) | **571.9** | **12.33** | 112.7* | **19.36*** |
| `llama.cpp` `IQ2_M` | 573.2 | 13.13 | 126.0 | 8.60 |
| `llama.cpp` `Q2_K` | 645.0 | 12.14 | 94.2 | 12.92 |
| PyTorch BF16 baseline | 2,944.4 | 11.54 (full-window) | 55.8 | 4.36 |

\* Measured while the shared host had ~0.8 core of external background load; see the report for methodology.

---

## Quick start

### 1. End users (macOS Apple Silicon)

Download **`BitLUT-Edge-4.1-macOS-arm64.dmg`** from the [Releases](../../releases) page, open it and drag **BitLUT 对话.app** into *Applications*.

- Requirements: Apple Silicon Mac (M1–M4 or newer), macOS 12+.
- The app is **ad-hoc signed** (no paid Apple Developer ID), so on first launch use **right-click → Open**, or *System Settings → Privacy & Security → Open Anyway*.
- Launching starts a local server on `127.0.0.1:8765` (next free port if busy) and opens the UI in your browser. Use **退出** in the top-right corner to stop it.
- Everything runs offline. Friend memories are saved under `~/Library/Application Support/BitLUT-Edge/memory/`; logs go to `~/Library/Logs/BitLUT/bitlut-chat.log`.

### 2. Run from source

The repository contains the server, UI, engine source, packaging scripts, the tokenizer (`models/Qwen2.5-1.5B-Instruct/tokenizer.json`) and the OpenMP runtime, but **not** the large `.blut` weights or the standalone Python runtime. Put the quantized weights into `exports/` (download them from Releases, or quantize them yourself — see below).

```bash
# Compile bitlut_cli: Apple Silicon (clang + NEON + OpenMP) or x86_64 (g++ + AVX-512)
make

# Run the server directly with your system Python 3 (standard library only)
python3 app/server.py --no-open \
  --cli ./bitlut_cli \
  --tokenizer models/Qwen2.5-1.5B-Instruct/tokenizer.json \
  --html app/index.html \
  --models-dir exports --install-dir exports \
  --data-dir "$HOME/Library/Application Support/BitLUT-Edge"
# open http://127.0.0.1:8765/
```

Expected weight files in `exports/`:

| File | SHA-256 |
|---|---|
| `qwen2.5_1.5b_bitlut_v4.blut` | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

(Also listed in [`SHA256SUMS.txt`](SHA256SUMS.txt).)

### 3. Build the macOS app and DMG

Self-contained packaging needs three untracked artifacts in place first:

1. `exports/qwen2.5_1.5b_bitlut_v4.blut` and `exports/qwen2.5_0.5b_bitlut_v3.blut` (above).
2. `vendor/python/` — an arm64 CPython 3.12 standalone runtime (for example from [python-build-standalone](https://github.com/astral-sh/python-build-standalone)); `vendor/python/bin/python3` must exist.
3. `bitlut_cli` built on the target Mac with `make`.

```bash
make app    # builds "BitLUT 对话.app" at the repo root
make dmg    # builds dist/BitLUT-Edge-4.1-macOS-arm64.dmg
make web    # optional: dist/BitLUT-Edge-Web/ (double-click BitLUT-Edge.command)
```

`make app` compiles the Cocoa launcher (`packaging/BitLUTLauncher.m`), copies the server/UI/tokenizer/weights/runtime into the bundle, ad-hoc signs it, and verifies that key resources exist. The DMG script stages the app with an `Applications` symlink.

---

## How it works

```
┌──────────────────────────── Browser (single HTML file, no CDN) ───────────────────────────┐
│  app/index.html  · 智能助手 (SSE chat)  · 好友圈 (direct chat + WeChat suggestions)  · Mem-OS │
└───────────────────────────────────────┬────────────────────────────────────────────────────┘
                                        │ HTTP / SSE on 127.0.0.1
┌───────────────────────────────────────▼────────────────────────────────────────────────────┐
│ app/server.py — Python standard library HTTP server                                         │
│  • /api/chat SSE bridge + stop/setup/shutdown      • /v1/* Friends Circle & Mem-OS APIs     │
│  • prompt budgeting, low-info gate, reply quality checks, 0.5B deterministic fallback       │
│  • app/bitlut_tokenizer.py (pure-Python Qwen2.5 tokenizer)   app/mem_os.py (JSON memory)     │
└───────────────────────────────────────┬────────────────────────────────────────────────────┘
                                        │ --stream subprocess (token-by-token)
┌───────────────────────────────────────▼────────────────────────────────────────────────────┐
│ bitlut_cli — C++17 CPU inference engine (src/bitlut_engine.cpp)                             │
│  • 2/3/4-bit T-MAC LUT GEMV/GEMM · INT16 bit-plane fusion · NEON / AVX-512                  │
│  • Block-128 Hadamard rotation + online FWHT · mmap .blut weights · FP16 KV cache           │
└────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Repository layout

```
app/                  server.py, mem_os.py, bitlut_tokenizer.py, setup_weights.py, index.html
src/                  bitlut_engine.cpp + quantization / evaluation Python scripts
packaging/            launcher.sh, BitLUTLauncher.m, Info.plist, icon.icns
scripts/              build_app.sh, build_dmg.sh, build_web.sh, benchmark & download helpers
launchers/            web edition launcher and README
vendor/libomp/        LLVM OpenMP runtime + omp.h + license (macOS arm64)
models/Qwen2.5-1.5B-Instruct/tokenizer.json   Qwen2.5 tokenizer (tracked)
docs/                 BENCHMARK_REPORT.md, screenshots
results/              raw benchmark JSON
licenses/             third-party license texts
tests/                stdlib unit + server smoke tests
```

### Friends Circle and Mem-OS

- Five default friends are seeded on first run (`laochen`, `linxia`, `zhouyisheng`, `aze`, `xiaoman`); users can add custom friends with any profession.
- **Direct chat** (`/v1/chat/send`) generates an in-character friend reply using the selected model, the friend's profile and the retrieved Mem-OS memory.
- **WeChat auxiliary suggestions** (`/v1/chat/suggest`) produce up to 3 candidate replies in different styles for the user to copy.
- A **low-information gate** skips replying to messages like "嗯"/"哈哈"/"ok" where a reply would be noise.
- For the 0.5B model, replies that are too short, repetitive or poorly aligned with the incoming message are rejected and replaced by a deterministic persona-aware fallback (`fallback: true`), so the tiny model never blocks the UI with garbage.
- Memory is stored as one JSON file per contact in `<data-dir>/memory/<contact_id>.json`. `POST /v1/memory/consolidate` runs an optional LLM-assisted summary pass; automatic consolidation also runs after conversations.

### HTTP API (selected)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, version, busy flag, model availability |
| `GET` | `/api/models` | Engine/model status and detected weights |
| `POST` | `/api/chat` | SSE stream: `pre`, `token`, `done`, `error` |
| `POST` | `/api/stop` | Stop the running generation |
| `POST` | `/api/setup` | Scan Downloads/Desktop and install split weight archives |
| `POST` | `/api/shutdown` | Stop engine and exit the server |
| `GET` | `/v1/contacts`, `/v1/memory?contact_id=…`, `/v1/sessions` | Friends Circle state |
| `POST` | `/v1/contact/create`, `/v1/contact/delete`, `/v1/memory/update` | Manage friends and memory |
| `POST` | `/v1/chat/send`, `/v1/chat/suggest`, `/v1/memory/consolidate` | Chat, reply suggestions, memory consolidation |
| `DELETE` | `/v1/contact/delete` | Delete a friend and their memory |

All POST/DELETE requests require a same-origin `Origin` header (`http://127.0.0.1:<port>` / `http://localhost:<port>`). There is no authentication: the server is designed for a single local user and binds to loopback only.

---

## Quantizing weights yourself

Quantization scripts are in `src/` and require PyTorch + Transformers (`requirements.txt`). The quantizers stream the model layer by layer, so peak memory stays low on CPU-only machines.

```bash
pip install -r requirements.txt

# 1.5B → exports/qwen2.5_1.5b_bitlut_v4.blut (571.9 MiB)
# Download Qwen/Qwen2.5-1.5B-Instruct to models/Qwen2.5-1.5B-Instruct
# and wikitext-2-raw-v1 to data/wikitext2/wikitext-2-raw-v1/
BITLUT_MODEL_DIR=models/Qwen2.5-1.5B-Instruct BITLUT_DATA_DIR=data \
  PYTHONPATH=. python3 src/stream_quantize_1.5b_v4.py

# 0.5B → exports/qwen2.5_0.5b_bitlut_v3.blut (168.0 MiB)
PYTHONPATH=. python3 src/quantize_bitlut_v3.py \
  --model-dir models/Qwen2.5-0.5B-Instruct \
  --out-blut exports/qwen2.5_0.5b_bitlut_v3.blut \
  --out-json results/quant_0.5b_v3.json --policy mixed --dtype bf16 --skip-arc
```

Evaluation helpers: `src/eval_blut_v3.py`, `src/eval_baselines.py`, `src/quantize_bitlut.py`. Benchmark scripts assume an external `llama.cpp` build for the baseline (`scripts/bench_llamacpp.sh`); `llama.cpp` is not bundled.

Run tests with:

```bash
python3 -B -m unittest discover -s tests -v
```

---

## Privacy, limitations and security notes

- **Loopback only, no auth.** Intended for one local user. Do not expose the port to a network or reverse proxy it without adding authentication.
- **Data locations.** Friend memories live in `~/Library/Application Support/BitLUT-Edge/memory/` by default (override with `--data-dir` or `BITLUT_DATA_DIR`). Runtime logs are written to `~/Library/Logs/BitLUT/bitlut-chat.log`.
- **Signed bundle is read-only at runtime.** The launcher exports `PYTHONDONTWRITEBYTECODE=1` and never writes into the `.app`; the ad-hoc `.app` and DMG are not notarized.
- **Small models.** 0.5B/1.5B models are compact and can produce errors or bland answers; the Friends Circle has explicit quality guardrails and fallbacks, but treat generated content accordingly.
- **Single-machine scope.** The self-contained packaging scripts target macOS 12+ on Apple Silicon. The engine and server can be built/run on other platforms, but the `.app`/DMG scripts are macOS-specific.
- The **component wizard** scans Downloads/Desktop/App directories for split weight archives and installs them into the user data directory; it never downloads anything by itself. HTTP access to the internet is limited to a help link the user may click.

---

## License

- **Project code and documentation:** [MIT License](LICENSE) © 2026 xuwangpassion.
- **Quantized Qwen2.5 weights, tokenizer and third-party components:** see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).
  - Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct © Alibaba Cloud — Apache License 2.0.
  - LLVM OpenMP runtime (`vendor/libomp/`) — Apache License 2.0 with LLVM exceptions.
  - CPython 3.12 runtime bundled in release binaries — PSF License 2.0 (see `licenses/Python-3.12-LICENSE.txt`).

Pre-quantized weights and the macOS DMG are distributed via GitHub Releases rather than committed to git. If you redistribute builds, keep the license texts and notices with them.

## Acknowledgements

- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) by Alibaba Cloud for the base models and tokenizer.
- The LLVM project for the OpenMP runtime.
- The BitLUT-Chat Mem-OS prototype (`memory_manager.hpp`) whose three-layer memory model inspired `app/mem_os.py`.
- `llama.cpp` and WikiText-2 / ARC-Easy as external benchmark baselines.
