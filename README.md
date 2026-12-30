<img src="docs/assets/cover-en.svg" width="100%" alt="BitLUT-Edge · Qwen2.5 · CPU">

**BitLUT-Edge v4.1** runs Qwen2.5-Instruct on the CPU using a C++17 lookup-table engine. The macOS app includes both models, the tokenizer and the runtime. Open it to chat offline without installing Python.

[Download for Apple Silicon](https://github.com/xuwangpassion/BitLUT-Edge/releases) · [Quick start](#quick-start) · [Performance](#measured-performance) · [Engine](#how-it-works) · [简体中文](README_ZH.md)

## Quick start

### Install on Apple Silicon

Download **`BitLUT-Edge-4.1-macOS-arm64.dmg`** from the [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases) page, open it, and drag **BitLUT 对话.app** into *Applications*.

- **Requirements:** Apple Silicon Mac (M1–M4 or newer), macOS 12+.
- **First launch:** the app is **ad-hoc signed** (no paid Apple Developer ID), so use **right-click → Open**, or go to *System Settings → Privacy & Security → Open Anyway*.
- **Everyday use:** launching starts a local server on `127.0.0.1:8765` (next free port if busy) and opens the UI in your browser. Use **退出** in the top-right corner to stop it.

<details>
<summary>Run from source</summary>

The repository contains the server, UI, engine source, packaging scripts, tokenizer (`models/Qwen2.5-1.5B-Instruct/tokenizer.json`) and the OpenMP runtime, but **not** the large `.blut` weights or the standalone Python runtime. Put the quantized weights into `exports/` first (download them from [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases), or quantize them yourself — see [below](#quantizing-weights-yourself)).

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

[SHA256SUMS.txt](SHA256SUMS.txt)

</details>

<details>
<summary>Build the macOS app and DMG</summary>

Self-contained packaging expects three untracked prerequisites in place:

1. `exports/qwen2.5_1.5b_bitlut_v4.blut` and `exports/qwen2.5_0.5b_bitlut_v3.blut`.
2. `vendor/python/` — an arm64 CPython 3.12 standalone runtime (for example from [python-build-standalone](https://github.com/astral-sh/python-build-standalone)); `vendor/python/bin/python3` must exist.
3. `bitlut_cli` built on the target Mac with `make`.

```bash
make app    # builds "BitLUT 对话.app" at the repository root
make dmg    # builds dist/BitLUT-Edge-4.1-macOS-arm64.dmg
make web    # optional: dist/BitLUT-Edge-Web/ (double-click BitLUT-Edge.command to launch)
```

`make app` compiles the Cocoa launcher (`packaging/BitLUTLauncher.m`), copies the server, UI, tokenizer, weights and runtime into the bundle, ad-hoc signs it, and verifies that key resources exist. `make dmg` stages the app with an `Applications` symlink for drag-to-install.

</details>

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

## How it works

<img src="docs/assets/pipeline-en.svg" width="100%" alt="Offline quantization → .blut → CPU lookup → chat">

The [1.5B quantizer](src/stream_quantize_1.5b_v4.py) applies blockwise Hadamard rotation and activation-ordered GPTQ offline. The [C++ engine](src/bitlut_engine.cpp) maps the packed weights into memory and uses 2-, 3- and 4-bit lookup kernels on ARM NEON or x86 AVX-512.

The [local server](app/server.py) tokenizes the prompt, sends it to the engine and streams the reply to the browser over SSE. For contact chats, [Mem-OS](app/mem_os.py) adds the contact’s profile and recent events to the prompt.

<details>
<summary>Repository layout</summary>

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

</details>

## Measured performance

### Apple Silicon — Apple M2, 8 GB RAM, 4 threads, CPU only

Choose **0.5B** for faster replies and smaller weights. **1.5B** fits in a 572 MiB weight file. These are file sizes, not total RAM usage.

| Model | Weight size | Prefill `pp64` | TTFT | Decode `tg64` |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct (`.blut` v4) | 571.9 MiB | 69.1 tok/s | 927 ms | 18.0 tok/s |
| Qwen2.5-0.5B-Instruct (`.blut` v3) | 168.0 MiB | 262.2 tok/s | 244 ms | 56.0 tok/s |

> Medians of 4 runs (1.5B) and 3 runs (0.5B) on a fanless Apple M2 CPU with no GPU/Metal acceleration. Numbers vary with thermal and background load. End-to-end chat TTFT is slightly higher because it includes tokenization and the prompt/system-message overhead.

<details>
<summary>Benchmark command</summary>

```bash
./bitlut_cli --model exports/qwen2.5_1.5b_bitlut_v4.blut --threads 4 --bench --prompt-len 64 --gen-len 64
```

</details>

### x86_64 AVX-512 — v4.0 engine reference

<img src="docs/assets/xeon-en.svg" width="100%" alt="Xeon 6985P-C, 2 threads. Prefill and decode rates for Qwen2.5-1.5B">

BitLUT decoded at **19.36 tok/s** versus **8.60** for IQ2_M at a similar weight size. IQ2_M processed the prompt faster (126.01 vs 112.74 tok/s). An unrelated workload used about 0.8 CPU core during the BitLUT run. Each chart uses its own scale.

| Weights | MiB | Half-window PPL ↓ | Full-window PPL ↓ |
|---|---:|---:|---:|
| BitLUT v4.0 | 571.9 | 12.33 | 16.55 |
| llama.cpp IQ2_M | 573.2 | 13.13 | — |
| llama.cpp Q2_K | 645.0 | 12.14 | — |
| PyTorch BF16 | 2,944.4 | — | 11.54 |

Compare WikiText-2 perplexity within a column only. Lower is better. A dash indicates an unreported value. [Methodology](docs/BENCHMARK_REPORT.md) · [Raw results](results/)

## Friends Circle and Mem-OS

The Friends Circle is a local cast of personas you can chat with one-to-one — each with a persistent, structured memory. Five default friends are seeded on first run:

<details>
<summary>Default contacts</summary>

| Contact ID | Persona | Profession | Vibe |
|---|---|---|---|
| `laochen` | 老陈 (Lao Chen) | Backend engineer | Rational, dry-humored, code-obsessed |
| `linxia` | 林夏 (Lin Xia) | Independent visual designer | Night-owl creative |
| `zhouyisheng` | 周医生 (Dr. Zhou) | Hospital resident doctor | Busy, tired, caring |
| `aze` | 阿泽 (A Ze) | Secondary-market researcher | Focused, data-driven |
| `xiaoman` | 小满 (Xiao Man) | Community café owner | Warm and cheerful |

</details>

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

## Privacy, limitations and security

> **No accounts. No telemetry. No cloud.** Every request is served from `127.0.0.1`; the only outgoing link in the UI is a help link you choose to click.

- **Loopback only, no auth** — intended for one local user. Do not expose the port to a network or reverse-proxy it without adding authentication.
- **Data locations** — friend memories live in `~/Library/Application Support/BitLUT-Edge/memory/` by default (override with `--data-dir` or `BITLUT_DATA_DIR`); runtime logs go to `~/Library/Logs/BitLUT/bitlut-chat.log`.
- **Signed bundle stays untouched at runtime** — the launcher sets `PYTHONDONTWRITEBYTECODE=1` and writes no `.pyc` files or user data into the `.app`. The ad-hoc `.app` and DMG are not notarized by Apple.
- **Small-model caveats** — 0.5B/1.5B models are compact and can produce errors or bland answers; the Friends Circle has explicit quality guardrails and fallbacks, but always treat generated content with judgement.
- **Platform scope** — the self-contained packaging scripts target macOS 12+ on Apple Silicon. The engine and server can be built and run on other platforms, but the `.app`/DMG scripts are macOS-specific.
- **Component wizard** — only scans Downloads/Desktop/App directories for split weight archives and installs them into the user data directory. It never downloads anything by itself.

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

<details>
<summary>HTTP API</summary>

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

</details>

## Quantizing weights yourself

Quantization requires PyTorch and Transformers. Skip this step if you downloaded the weights.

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
