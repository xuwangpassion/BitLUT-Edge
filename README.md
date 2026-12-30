<p align="center">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge">
    <img src="docs/assets/banner-en.png" alt="BitLUT-Edge v4.1 — Local AI Assistant · Friends Circle · Mem-OS" width="100%">
  </a>
</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-v4.1-6366f1?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square">
  <img alt="platform" src="https://img.shields.io/badge/platform-macOS%2012%2B%20%C2%B7%20Apple%20Silicon-111827?style=flat-square&logo=apple&logoColor=white">
  <img alt="engine" src="https://img.shields.io/badge/engine-NEON%20%2B%20OpenMP%20%7C%20AVX--512-0ea5e9?style=flat-square">
  <img alt="runtime" src="https://img.shields.io/badge/runtime-Python%203.12%20stdlib-3776AB?style=flat-square&logo=python&logoColor=white">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/xuwangpassion/BitLUT-Edge/actions/workflows/tests.yml/badge.svg"></a>
</p>

<h3 align="center">Your private, fully offline AI assistant &amp; Friends Circle —<br>running entirely on your CPU.</h3>

<p align="center">
  <a href="README.md">English</a> · <a href="README_ZH.md">简体中文</a> · <a href="docs/BENCHMARK_REPORT.md">Benchmark Report</a> · <a href="https://github.com/xuwangpassion/BitLUT-Edge/releases">Releases</a>
</p>

<p align="center">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge/releases"><img src="https://img.shields.io/badge/Download-BitLUT--Edge%20v4.1%20for%20macOS-6366f1?style=for-the-badge&logo=apple&logoColor=white" alt="Download for macOS"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Read-Benchmark%20Report-0f172a?style=for-the-badge" alt="Benchmark Report"></a>
</p>

---

**BitLUT-Edge** packs **Qwen2.5-0.5B-Instruct** and **Qwen2.5-1.5B-Instruct** into compact mixed-precision `.blut` weights (168 MiB / 572 MiB), runs them on the CPU with a zero-dependency C++17 inference engine (ARM NEON + OpenMP on Apple Silicon, AVX-512 on x86_64), and serves a single-file web UI from a Python standard-library HTTP server. The macOS `.app` bundles the engine, both models, tokenizer, Python 3.12 runtime and OpenMP runtime — **no Python install, no `pip`, no network required**.

**One app, two models, zero cloud.** Switch between speed (0.5B) and quality (1.5B) at runtime; chat with a local assistant, or talk to five built-in friends whose three-layer Mem-OS memory grows with every conversation. Everything listens on `127.0.0.1` only, and nothing leaves your Mac.

## Contents

| | |
|---|---|
| [Screenshots](#screenshots) | [At a glance](#at-a-glance) |
| [Highlights](#highlights) | [Measured performance](#measured-performance) |
| [Quick start](#quick-start) | [How it works](#how-it-works) |
| [Friends Circle and Mem-OS](#friends-circle-and-mem-os) | [HTTP API](#http-api) |
| [Quantizing weights yourself](#quantizing-weights-yourself) | [Privacy, limitations and security](#privacy-limitations-and-security) |
| [Releases and download](#releases-and-download) | [License](#license) |
| [Acknowledgements](#acknowledgements) | |

## Screenshots

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/screenshot-assistant.jpg" alt="BitLUT-Edge local assistant" width="100%"><br>
      <sub><b>Local assistant</b> — SSE streaming, 0.5B/1.5B switching, context controls, live TTFT and decode speed.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/screenshot-friends.jpg" alt="BitLUT-Edge Friends Circle and Mem-OS" width="100%"><br>
      <sub><b>Friends Circle + Mem-OS</b> — five default personas, custom friends, direct chat and three-layer memory cards.</sub>
    </td>
  </tr>
</table>

> The UI opens uncluttered: the **Settings / Context** bar and the **component wizard** are collapsed on first load and can be opened from the top bar whenever you need them.

---

## At a glance

| | |
|---|---|
| **Inference engine** | Zero-dependency C++17 · mixed 2/3/4-bit T-MAC lookup-table GEMV/GEMM · Block-128 Hadamard rotation + online FWHT · `mmap`-shared weights |
| **CPU backends** | ARM NEON + OpenMP on Apple Silicon · AVX-512 on x86_64 |
| **Models** | Qwen2.5-0.5B-Instruct (168.0 MiB) and Qwen2.5-1.5B-Instruct (571.9 MiB), pre-quantized `.blut` |
| **Server** | Python 3.12 standard library only — no `pip`, no framework, loopback-only |
| **Interface** | Single-file `app/index.html`, no CDN and no build step: Assistant + Friends Circle + Mem-OS panels |
| **Memory** | Three-layer Mem-OS per friend (profile · emotional state · episodic timeline), stored as plain JSON |
| **Privacy** | `127.0.0.1` only · zero telemetry · the signed `.app` is never written to at runtime |
| **Packaging** | Apple Silicon arm64 · macOS 12+ · self-contained `.app` + drag-to-install DMG |

---

## Highlights

- **Custom CPU inference engine** (`src/bitlut_engine.cpp`) — 2/3/4-bit mixed-precision T-MAC lookup-table GEMV/GEMM, INT16 bit-plane fusion, Block-128 randomized Hadamard rotation with online FWHT, ActOrder GPTQ quantization, and `mmap`-shared `.blut` weights with an FP16 KV cache.
- **Two models, one app** — **1.5B** is selected by default for better answers; switch to **0.5B** at any time for fast, low-memory replies.
- **Local AI assistant** — streaming SSE output, stop generation, automatic or manual context (256–4096), max generation length, repetition penalty, CPU thread selection, and live TTFT / Decode readouts.
- **Friends Circle (好友圈) with Mem-OS** — five default personas plus custom friends with any profession, direct in-character chat, WeChat auxiliary reply suggestions with up to three candidates, and an independent three-layer memory per contact:
  1. **Core profile** — nickname, profession, personality, reply habits, taboos, long-term facts.
  2. **Emotional state** — current mood, recent topic, intimacy score (0–100).
  3. **Episodic timeline** — timestamped events with importance and decay.
- **Automatic memory care** — meaningful information is distilled after conversations, and `POST /v1/memory/consolidate` triggers a manual model-assisted consolidation pass.
- **Quality guardrails for tiny models** — low-information message gating, degenerate-output detection, and deterministic persona-aware fallbacks (`fallback: true`) keep the 0.5B model pleasant and useful.
- **Calm, private UI** — starts with the AI assistant front and center; settings and the component wizard stay out of the way until clicked. The server binds to `127.0.0.1` and sends no telemetry.
- **Genuinely self-contained macOS app** — bundles Python 3.12, tokenizer, both quantized models, `libomp.dylib` and a native Cocoa launcher; `make dmg` produces the drag-to-install disk image.

---

## Measured performance

### Apple Silicon — Apple M2, 8 GB RAM, 4 threads, CPU only

`./bitlut_cli --model exports/<weights>.blut --threads 4 --bench --prompt-len 64 --gen-len 64`:

| Model | Weight size | Prefill `pp64` | TTFT | Decode `tg64` |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (`.blut` v4) | 571.9 MiB | 69.1 tok/s | 927 ms | 18.0 tok/s |
| Qwen2.5-0.5B-Instruct (`.blut` v3) | 168.0 MiB | 262.2 tok/s | 244 ms | 56.0 tok/s |

> Medians of 4 runs (1.5B) and 3 runs (0.5B) on a fanless Apple M2 CPU with no GPU/Metal acceleration. Numbers vary with thermal and background load. End-to-end chat TTFT is slightly higher because it includes tokenization and the prompt/system-message overhead.

### x86_64 AVX-512 — v4.0 engine reference

The full report and raw JSON are in [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) and `results/`. Headline numbers for Qwen2.5-1.5B-Instruct on a 2-physical-core Intel Xeon 6985P-C (AVX-512, 2 threads):

| Engine / quantization | Size (MiB) | WikiText-2 PPL (half-window) | Prefill `pp64` (tok/s) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| **BitLUT-Edge v4.0** (2/3/4-bit) | **571.9** | **12.33** | 112.7* | **19.36*** |
| `llama.cpp` `IQ2_M` | 573.2 | 13.13 | 126.0 | 8.60 |
| `llama.cpp` `Q2_K` | 645.0 | 12.14 | 94.2 | 12.92 |
| PyTorch BF16 baseline | 2,944.4 | 11.54 (full-window) | 55.8 | 4.36 |

\* Measured while the shared host had roughly 0.8 core of external background load; see the report for methodology.

**In short:** the 2/3/4-bit `.blut` recipe stays within ~0.8 PPL of BF16 at **5.15× smaller size**, while decoding **~4.4× faster** than the BF16 PyTorch baseline on the same CPU.

---

## Quick start

| I want to… | Go to |
|---|---|
| Install and use the app | [1. End users (macOS Apple Silicon)](#1-end-users-macos-apple-silicon) |
| Run from source | [2. Run from source](#2-run-from-source) |
| Build the `.app` and DMG | [3. Build the macOS app and DMG](#3-build-the-macos-app-and-dmg) |

### 1. End users (macOS Apple Silicon)

Download **`BitLUT-Edge-4.1-macOS-arm64.dmg`** from the [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases) page, open it, and drag **BitLUT 对话.app** into *Applications*.

- **Requirements:** Apple Silicon Mac (M1–M4 or newer), macOS 12+.
- **First launch:** the app is **ad-hoc signed** (no paid Apple Developer ID), so use **right-click → Open**, or go to *System Settings → Privacy & Security → Open Anyway*.
- **Everyday use:** launching starts a local server on `127.0.0.1:8765` (next free port if busy) and opens the UI in your browser. Use **退出** in the top-right corner to stop it.
- **Offline and local:** both models are inside the app. Friend memories live in `~/Library/Application Support/BitLUT-Edge/memory/`; logs go to `~/Library/Logs/BitLUT/bitlut-chat.log`.
- **Clean first screen:** the Settings / Context panel and component wizard stay collapsed until you click them.

### 2. Run from source

The repository contains the server, UI, engine source, packaging scripts, tokenizer (`models/Qwen2.5-1.5B-Instruct/tokenizer.json`) and the OpenMP runtime, but **not** the large `.blut` weights or the standalone Python runtime. Put the quantized weights into `exports/` first (download them from Releases, or quantize them yourself — see [below](#quantizing-weights-yourself)).

```bash
# 1. Compile bitlut_cli — Apple Silicon: clang + NEON + OpenMP; x86_64: g++ + AVX-512
make

# 2. Run the server directly with your system Python 3 (standard library only)
python3 app/server.py --no-open \
  --cli ./bitlut_cli \
  --tokenizer models/Qwen2.5-1.5B-Instruct/tokenizer.json \
  --html app/index.html \
  --models-dir exports --install-dir exports \
  --data-dir "$HOME/Library/Application Support/BitLUT-Edge"
# Then open http://127.0.0.1:8765/
```

Expected files in `exports/`:

| File | Size | SHA-256 |
|---|---:|---|
| `qwen2.5_1.5b_bitlut_v4.blut` | 571.9 MiB | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | 168.0 MiB | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

The same checksums are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt).

### 3. Build the macOS app and DMG

Self-contained packaging expects three untracked prerequisites in place:

1. `exports/qwen2.5_1.5b_bitlut_v4.blut` and `exports/qwen2.5_0.5b_bitlut_v3.blut` (above).
2. `vendor/python/` — an arm64 CPython 3.12 standalone runtime (for example from [python-build-standalone](https://github.com/astral-sh/python-build-standalone)); `vendor/python/bin/python3` must exist.
3. `bitlut_cli` built on the target Mac with `make`.

```bash
make app    # builds "BitLUT 对话.app" at the repository root
make dmg    # builds dist/BitLUT-Edge-4.1-macOS-arm64.dmg
make web    # optional: dist/BitLUT-Edge-Web/ (double-click BitLUT-Edge.command to launch)
```

`make app` compiles the Cocoa launcher (`packaging/BitLUTLauncher.m`), copies the server, UI, tokenizer, weights and runtime into the bundle, ad-hoc signs it, and verifies that key resources exist. `make dmg` stages the app with an `Applications` symlink for drag-to-install.

---

## How it works

```mermaid
flowchart TB
    subgraph UI["Browser · app/index.html — single file, no CDN"]
        direction LR
        U1["Assistant · SSE streaming"]
        U2["Friends Circle · direct chat + suggestions"]
        U3["Mem-OS memory panel"]
    end

    subgraph SRV["app/server.py — Python 3.12 standard library"]
        direction LR
        S1["/api/* · SSE bridge, stop, setup, shutdown"]
        S2["/v1/* · Friends Circle and Mem-OS APIs"]
        S3["Prompt budgeting · low-info gate<br/>reply quality checks · 0.5B fallback"]
        S4["bitlut_tokenizer.py<br/>pure-Python Qwen2.5 tokenizer"]
        S5["mem_os.py<br/>JSON memory per contact"]
        S1 --- S3
        S2 --- S3
        S3 --- S4
        S2 --- S5
    end

    subgraph ENG["bitlut_cli — C++17 CPU inference engine"]
        direction LR
        E1["2/3/4-bit T-MAC LUT GEMV/GEMM<br/>INT16 fused 2-step kernels"]
        E2["Block-128 Hadamard + online FWHT<br/>ARM NEON / AVX-512 · OpenMP"]
        E3["mmap .blut weights<br/>FP16 KV cache"]
        E1 --- E2 --- E3
    end

    W[("qwen2.5_0.5b_bitlut_v3.blut · 168 MiB<br/>qwen2.5_1.5b_bitlut_v4.blut · 572 MiB")]

    UI -->|"HTTP / SSE · 127.0.0.1 only"| SRV
    SRV -->|"--stream subprocess · token by token"| ENG
    ENG ---|"mmap"| W
```

<details>
<summary>ASCII architecture diagram</summary>

```text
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

</details>

### Repository layout

| Path | Contents |
|---|---|
| `app/` | `server.py`, `mem_os.py`, `bitlut_tokenizer.py`, `setup_weights.py`, `index.html` |
| `src/` | `bitlut_engine.cpp` plus quantization and evaluation Python scripts |
| `packaging/` | `launcher.sh`, `BitLUTLauncher.m`, `Info.plist`, `icon.icns` |
| `scripts/` | `build_app.sh`, `build_dmg.sh`, `build_web.sh`, benchmark and download helpers |
| `launchers/` | Web-edition launchers (`BitLUT-Edge.command`, `start_web.sh`) and README |
| `vendor/libomp/` | LLVM OpenMP runtime, `omp.h` and license (macOS arm64) |
| `models/Qwen2.5-1.5B-Instruct/tokenizer.json` | Qwen2.5 tokenizer (tracked in git) |
| `docs/` | Benchmark report, README banners and screenshots |
| `results/` | Raw benchmark JSON |
| `licenses/` | Full third-party license texts |
| `tests/` | Standard-library unit tests and server smoke tests |

---

## Friends Circle and Mem-OS

The Friends Circle is a local cast of personas you can chat with one-to-one — each with a persistent, structured memory. Five default friends are seeded on first run:

| Contact ID | Persona | Profession | Vibe |
|---|---|---|---|
| `laochen` | 老陈 (Lao Chen) | Backend engineer | Rational, dry-humored, code-obsessed |
| `linxia` | 林夏 (Lin Xia) | Independent visual designer | Night-owl creative |
| `zhouyisheng` | 周医生 (Dr. Zhou) | Hospital resident doctor | Busy, tired, caring |
| `aze` | 阿泽 (A Ze) | Secondary-market researcher | Focused, data-driven |
| `xiaoman` | 小满 (Xiao Man) | Community café owner | Warm and cheerful |

You can also add custom friends with any profession. Every friend has an independent **three-layer Mem-OS** memory:

| Layer | What it captures |
|---|---|
| **L1 · Core profile** | Nickname, profession, status, personality, reply habits, how you met, taboos, long-term facts |
| **L2 · Emotional state** | Current mood, recent topic, intimacy score (0–100) |
| **L3 · Episodic timeline** | Timestamped events with importance and time decay, so older memories fade naturally |

How a reply is produced:

1. **Low-information gate** — messages like “嗯”, “哈哈” or “ok” that do not need an answer return `should_reply: false` instead of generating noise.
2. **Persona + memory card** — the prompt is budgeted to fit the local context window and combines the friend's profile, mood, intimacy, facts and active episodes.
3. **Generation** — `POST /v1/chat/send` (direct chat) or `POST /v1/chat/suggest` (up to 3 WeChat reply candidates in different styles).
4. **Quality inspection** — for the 0.5B model, replies that are too short, repetitive or poorly aligned with the incoming message are replaced by a deterministic persona-aware fallback (`fallback: true`).
5. **Memory consolidation** — meaningful details are merged automatically after conversations; `POST /v1/memory/consolidate` runs a manual, model-assisted summary pass.

Memory is stored as one readable JSON file per contact in `<data-dir>/memory/<contact_id>.json`.

---

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, version, busy flag, model availability |
| `GET` | `/api/models` | Engine/model status and detected weights |
| `POST` | `/api/chat` | SSE stream with `pre`, `token`, `done`, `error` events |
| `POST` | `/api/stop` | Stop the running generation |
| `POST` | `/api/setup` | Scan Downloads/Desktop and install split weight archives |
| `POST` | `/api/shutdown` | Stop the engine and exit the server |
| `GET` | `/v1/contacts`, `/v1/memory?contact_id=…`, `/v1/sessions` | Friends Circle state |
| `POST` | `/v1/contact/create`, `/v1/contact/delete`, `/v1/memory/update` | Manage friends and memory |
| `POST` | `/v1/chat/send`, `/v1/chat/suggest`, `/v1/memory/consolidate` | Chat, reply suggestions, memory consolidation |
| `DELETE` | `/v1/contact/delete` | Delete a friend and their memory |

- All `POST`/`DELETE` requests must carry a same-origin `Origin` header (`http://127.0.0.1:<port>` / `http://localhost:<port>`); cross-origin requests are rejected with `403`.
- There is no authentication: the server is designed for a single local user and listens on loopback only.
- SSE `/api/chat` may emit `pre` (prefill progress) events, zero or more `token` events, and ends with `done` or `error`.

---

## Quantizing weights yourself

Quantization scripts live in `src/` and require PyTorch + Transformers (`requirements.txt`). The quantizers stream the model layer by layer, so peak memory stays low even on CPU-only machines.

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

Evaluation helpers: `src/eval_blut_v3.py`, `src/eval_baselines.py`, `src/quantize_bitlut.py`. The benchmark script assumes an external `llama.cpp` build for the baseline (`scripts/bench_llamacpp.sh`); `llama.cpp` is not bundled.

Run the test suite (standard library only, 9 tests, also run in CI):

```bash
python3 -B -m unittest discover -s tests -v
```

The tests start the server on an ephemeral port with a temporary data directory, so they never touch your real friend memories.

---

## Privacy, limitations and security

> **No accounts. No telemetry. No cloud.** Every request is served from `127.0.0.1`; the only outgoing link in the UI is a help link you choose to click.

- **Loopback only, no auth** — intended for one local user. Do not expose the port to a network or reverse-proxy it without adding authentication.
- **Data locations** — friend memories live in `~/Library/Application Support/BitLUT-Edge/memory/` by default (override with `--data-dir` or `BITLUT_DATA_DIR`); runtime logs go to `~/Library/Logs/BitLUT/bitlut-chat.log`.
- **Signed bundle stays untouched at runtime** — the launcher sets `PYTHONDONTWRITEBYTECODE=1` and writes no `.pyc` files or user data into the `.app`. The ad-hoc `.app` and DMG are not notarized by Apple.
- **Small-model caveats** — 0.5B/1.5B models are compact and can produce errors or bland answers; the Friends Circle has explicit quality guardrails and fallbacks, but always treat generated content with judgement.
- **Platform scope** — the self-contained packaging scripts target macOS 12+ on Apple Silicon. The engine and server can be built and run on other platforms, but the `.app`/DMG scripts are macOS-specific.
- **Component wizard** — only scans Downloads/Desktop/App directories for split weight archives and installs them into the user data directory. It never downloads anything by itself.

---

## Releases and download

Build artifacts live on the [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases) page rather than in git (the repository itself is about 9 MB):

| Asset | Size | SHA-256 |
|---|---:|---|
| `BitLUT-Edge-4.1-macOS-arm64.dmg` | 753 MB (789,475,167 bytes) | `d7ee4c657b1c43ac8fb1810f2c57bdb1c423899aede33e95e21c1bbb5996cb34` |
| `qwen2.5_1.5b_bitlut_v4.blut` | 571.9 MiB | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | 168.0 MiB | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

Verify a download with:

```bash
shasum -a 256 BitLUT-Edge-4.1-macOS-arm64.dmg
```

The DMG is ad-hoc signed and not notarized — see [Quick start](#quick-start) for first-launch instructions.

---

## License

| Component | License | Where |
|---|---|---|
| BitLUT-Edge code and documentation | MIT © 2026 xuwangpassion | [`LICENSE`](LICENSE) |
| Qwen2.5-0.5B/1.5B-Instruct weights, tokenizer and config | Apache License 2.0 © Alibaba Cloud | [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| LLVM OpenMP runtime (`vendor/libomp/`) | Apache License 2.0 with LLVM exceptions | [`licenses/LLVM-OpenMP-LICENSE.TXT`](licenses/LLVM-OpenMP-LICENSE.TXT) |
| CPython 3.12 runtime (bundled in release builds) | PSF License 2.0 | [`licenses/Python-3.12-LICENSE.txt`](licenses/Python-3.12-LICENSE.txt) |

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full attribution and redistribution notes. If you redistribute the app, DMG or quantized weights, keep the license texts and notices with them.

---

## Acknowledgements

- [Qwen2.5](https://github.com/QwenLM/Qwen2.5) by Alibaba Cloud for the base models and tokenizer.
- The LLVM project for the OpenMP runtime.
- The BitLUT-Chat Mem-OS prototype (`memory_manager.hpp`), whose three-layer memory model inspired `app/mem_os.py`.
- `llama.cpp`, WikiText-2 and ARC-Easy as external evaluation baselines.

<p align="center"><sub>Built for private, local AI · If BitLUT-Edge is useful to you, a ⭐ on <a href="https://github.com/xuwangpassion/BitLUT-Edge">GitHub</a> helps.</sub></p>
