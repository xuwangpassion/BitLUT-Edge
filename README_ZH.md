# BitLUT-Edge v4.1

**完全离线的本地 AI 智能助手 + 带三层 Mem-OS 记忆的「好友圈」，由自研 2/3/4-bit T-MAC 查表推理引擎驱动，可在 Apple Silicon CPU 上纯本地运行。**

[English](README.md) | [中文文档](README_ZH.md) | [x86 AVX-512 评测报告](docs/BENCHMARK_REPORT.md)

BitLUT-Edge 将 **Qwen2.5-0.5B-Instruct** 与 **Qwen2.5-1.5B-Instruct** 量化为紧凑的混合精度 `.blut` 权重（168 MiB / 572 MiB），通过零第三方依赖的 C++17 引擎在 CPU 上推理（Apple Silicon 使用 ARM NEON + OpenMP，x86_64 使用 AVX-512 T-MAC 内核），再由纯 Python 标准库服务端提供单文件网页界面。macOS `.app` 内置引擎、两个模型、分词器、Python 3.12 运行时与 OpenMP 运行时——无需安装 Python、无需 `pip`、无需联网。

![BitLUT-Edge 智能助手](docs/assets/screenshot-assistant.jpg)

![BitLUT-Edge 好友圈与 Mem-OS](docs/assets/screenshot-friends.jpg)

---

## 核心特性

- **自研 CPU 推理引擎（`src/bitlut_engine.cpp`）**：2/3/4-bit 混合精度 T-MAC 查表 GEMV/GEMM、Block-128 随机正交 Hadamard 旋转 + 在线 FWHT、ActOrder GPTQ 量化、`mmap` 共享 `.blut` 权重；Apple Silicon 走 ARM NEON 路径，x86_64 走 AVX-512 路径。
- **双模型随时切换**：**0.5B**（极速、低内存）与 **1.5B**（更强）均在本地运行。
- **本地智能助手**：SSE 流式输出、停止生成、上下文自动/手动（256–4096）、最大生成长度、重复惩罚、CPU 线程数、TTFT/Decode 速度显示。
- **好友圈 + Mem-OS**：5 位默认好友与自定义职业好友、好友直聊、微信辅助多条候选回复，以及每位好友独立的三层记忆：
  1. **核心档案**：昵称、职业、性格、回复习惯、雷区、长期事实；
  2. **情绪状态**：当前情绪、最近话题、亲密度（0–100）；
  3. **情节时间线**：带重要度与衰减的时间戳事件。
  对话后自动沉淀记忆，也支持手动「立即整理记忆」。
- **小模型质量兜底**：低信息消息门控、退化重复检测，以及确定性人设兜底（`fallback: true`），让 0.5B 也能稳定地聊得下去。
- **默认隐私优先**：服务只监听 `127.0.0.1`；聊天记忆保存在 `~/Library/Application Support/BitLUT-Edge/`；运行时不向已签名的 `.app` 包内写文件；无任何遥测。
- **真正自包含的 macOS 应用**：内置 Python 3.12 独立运行时、分词器、两个量化模型、`libomp.dylib` 与原生 Cocoa 启动器；`make dmg` 即可生成可拖拽安装的 DMG。

---

## 实测性能

### Apple Silicon（本机 Apple M2，8 GB 内存，4 线程）

`./bitlut_cli --model exports/<权重>.blut --threads 4 --bench --prompt-len 64 --gen-len 64`：

| 模型 | 权重体积 | Prefill `pp64` | TTFT | Decode `tg64` |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct（`.blut` v4） | 571.9 MiB | 69.1 tok/s | 927 ms | 18.0 tok/s |
| Qwen2.5-0.5B-Instruct（`.blut` v3） | 168.0 MiB | 262.2 tok/s | 244 ms | 56.0 tok/s |

以上是引擎内置 benchmark 在无风扇 Apple M2 CPU 上的中位数（1.5B 测 4 次、0.5B 测 3 次），未使用 GPU/Metal 加速；实际数值会随温度和后台负载波动。网页端到端聊天首字还会包含分词和系统提示词开销，因此会略高于上表。

### x86_64 AVX-512（v4.0 引擎参考数据）

完整报告与原始 JSON 见 [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) 和 `results/`。Qwen2.5-1.5B-Instruct 在 2 物理核 Intel Xeon 6985P-C（AVX-512，2 线程）上的主要结果：

| 引擎 / 量化 | 体积 (MiB) | WikiText-2 PPL（半窗口同口径） | Prefill `pp64` (tok/s) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| **BitLUT-Edge v4.0**（2/3/4-bit） | **571.9** | **12.33** | 112.7* | **19.36*** |
| `llama.cpp` `IQ2_M` | 573.2 | 13.13 | 126.0 | 8.60 |
| `llama.cpp` `Q2_K` | 645.0 | 12.14 | 94.2 | 12.92 |
| PyTorch BF16 基线 | 2,944.4 | 11.54（全窗口） | 55.8 | 4.36 |

\* 测速期间共享宿主机约有 0.8 核的外部后台负载；详细测量方法见报告。

---

## 快速开始

### 1. 直接使用（macOS Apple Silicon）

从 [Releases](../../releases) 下载 **`BitLUT-Edge-4.1-macOS-arm64.dmg`**，打开后把 **BitLUT 对话.app** 拖入「应用程序」。

- 系统要求：Apple Silicon Mac（M1–M4 或更新），macOS 12+。
- 应用为 **ad-hoc 签名**（没有付费 Apple Developer ID），首次打开请 **右键 → 打开**，或到「系统设置 → 隐私与安全性 → 仍要打开」。
- 打开后自动启动本地服务 `127.0.0.1:8765`（被占用时自动顺延）并在浏览器打开页面；点击右上角「退出」即可停止。
- 全离线运行。好友记忆保存在 `~/Library/Application Support/BitLUT-Edge/memory/`，日志位于 `~/Library/Logs/BitLUT/bitlut-chat.log`。

### 2. 从源码运行

仓库包含服务端、网页 UI、引擎源码、打包脚本、分词器（`models/Qwen2.5-1.5B-Instruct/tokenizer.json`）与 OpenMP 运行时，但**不包含**较大的 `.blut` 权重与独立 Python 运行时。请先把量化权重放入 `exports/`（可从 Releases 下载，或按下方步骤自行量化）。

```bash
# 编译 bitlut_cli：Apple Silicon（clang + NEON + OpenMP）或 x86_64（g++ + AVX-512）
make

# 用系统 Python 3 直接启动（仅标准库）
python3 app/server.py --no-open \
  --cli ./bitlut_cli \
  --tokenizer models/Qwen2.5-1.5B-Instruct/tokenizer.json \
  --html app/index.html \
  --models-dir exports --install-dir exports \
  --data-dir "$HOME/Library/Application Support/BitLUT-Edge"
# 浏览器打开 http://127.0.0.1:8765/
```

`exports/` 下需要的权重文件：

| 文件 | SHA-256 |
|---|---|
| `qwen2.5_1.5b_bitlut_v4.blut` | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

（同时列在 [`SHA256SUMS.txt`](SHA256SUMS.txt) 中。）

### 3. 构建 macOS App 与 DMG

自包含打包需要先准备好三个不入库的产物：

1. `exports/qwen2.5_1.5b_bitlut_v4.blut` 与 `exports/qwen2.5_0.5b_bitlut_v3.blut`（见上表）。
2. `vendor/python/`：arm64 的 CPython 3.12 独立运行时（例如来自 [python-build-standalone](https://github.com/astral-sh/python-build-standalone)），确保 `vendor/python/bin/python3` 存在。
3. 在目标 Mac 上执行 `make` 生成的 `bitlut_cli`。

```bash
make app    # 在仓库根目录生成「BitLUT 对话.app」
make dmg    # 生成 dist/BitLUT-Edge-4.1-macOS-arm64.dmg
make web    # 可选：dist/BitLUT-Edge-Web/（双击 BitLUT-Edge.command 启动）
```

`make app` 会编译 Cocoa 启动外壳（`packaging/BitLUTLauncher.m`），复制服务端/UI/分词器/权重/运行时到应用包内，做 ad-hoc 签名并自检关键文件。DMG 脚本会加入 `Applications` 软链接便于拖拽安装。

---

## 工作原理

```
┌──────────────────────────── 浏览器（单文件 HTML，无任何 CDN）─────────────────────────────┐
│  app/index.html  · 智能助手（SSE 对话） · 好友圈（直聊 + 微信辅助） · Mem-OS 记忆面板        │
└───────────────────────────────────────┬──────────────────────────────────────────────────┘
                                        │ 本机 HTTP / SSE（仅 127.0.0.1）
┌───────────────────────────────────────▼──────────────────────────────────────────────────┐
│ app/server.py —— 纯 Python 标准库 HTTP 服务                                              │
│  • /api/chat SSE 桥接、停止/组件向导/退出        • /v1/* 好友圈与 Mem-OS 接口             │
│  • 提示词预算、低信息门控、回复质量检查、0.5B 确定性兜底                                  │
│  • app/bitlut_tokenizer.py（纯 Python Qwen2.5 分词器）  app/mem_os.py（JSON 记忆存储）    │
└───────────────────────────────────────┬──────────────────────────────────────────────────┘
                                        │ --stream 子进程（逐 token 输出）
┌───────────────────────────────────────▼──────────────────────────────────────────────────┐
│ bitlut_cli —— C++17 CPU 推理引擎（src/bitlut_engine.cpp）                                 │
│  • 2/3/4-bit T-MAC 查表 GEMV/GEMM · INT16 位平面融合 · NEON / AVX-512                     │
│  • Block-128 Hadamard 旋转 + 在线 FWHT · mmap .blut 权重 · FP16 KV Cache                  │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

### 目录结构

```
app/                  server.py、mem_os.py、bitlut_tokenizer.py、setup_weights.py、index.html
src/                  bitlut_engine.cpp 以及量化 / 评测 Python 脚本
packaging/            launcher.sh、BitLUTLauncher.m、Info.plist、icon.icns
scripts/              build_app.sh、build_dmg.sh、build_web.sh、评测与下载辅助脚本
launchers/            网页版启动器与说明
vendor/libomp/        LLVM OpenMP 运行时 + omp.h + 许可证（macOS arm64）
models/Qwen2.5-1.5B-Instruct/tokenizer.json   Qwen2.5 分词器（入库）
docs/                 BENCHMARK_REPORT.md、界面截图
results/              原始评测 JSON
licenses/             第三方许可证全文
tests/                标准库单元测试与服务端冒烟测试
```

### 好友圈与 Mem-OS

- 首次运行会初始化 5 位默认好友（`laochen`、`linxia`、`zhouyisheng`、`aze`、`xiaoman`），也可以添加任意职业的自定义好友。
- **好友直聊**（`/v1/chat/send`）：结合所选模型、好友人设与 Mem-OS 记忆生成符合人设的回复。
- **微信辅助**（`/v1/chat/suggest`）：按不同风格生成最多 3 条候选回复，用户可复制后自行发送。
- **低信息门控**：对「嗯」「哈哈」「ok」这类没必要接话的消息返回 `should_reply: false`，避免制造噪音。
- **0.5B 兜底**：当小模型输出过短、退化重复或与输入不相关时，改用确定性人设回复（`fallback: true`），保证界面不出现乱码式回答。
- 记忆按好友保存为 `<data-dir>/memory/<contact_id>.json`。`POST /v1/memory/consolidate` 可触发模型辅助的摘要整理；对话后也会自动整理。

### HTTP 接口（节选）

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 存活检查、版本、busy 状态、模型可用性 |
| `GET` | `/api/models` | 引擎/模型状态与权重检测 |
| `POST` | `/api/chat` | SSE 流：`pre`、`token`、`done`、`error` |
| `POST` | `/api/stop` | 停止当前生成 |
| `POST` | `/api/setup` | 扫描下载/桌面中的权重分卷并合并安装 |
| `POST` | `/api/shutdown` | 停止引擎并退出服务 |
| `GET` | `/v1/contacts`、`/v1/memory?contact_id=…`、`/v1/sessions` | 好友圈状态 |
| `POST` | `/v1/contact/create`、`/v1/contact/delete`、`/v1/memory/update` | 增删好友与更新记忆 |
| `POST` | `/v1/chat/send`、`/v1/chat/suggest`、`/v1/memory/consolidate` | 直聊、候选回复、记忆整理 |
| `DELETE` | `/v1/contact/delete` | 删除好友及其记忆 |

所有 POST/DELETE 都校验同源 `Origin`（`http://127.0.0.1:<port>` / `http://localhost:<port>`）。服务没有鉴权，面向本机单用户，只监听回环地址。

---

## 自行量化权重

量化脚本位于 `src/`，依赖 PyTorch + Transformers（见 `requirements.txt`）。量化器逐层流式处理，在纯 CPU 小内存机器上也不会 OOM。

```bash
pip install -r requirements.txt

# 1.5B → exports/qwen2.5_1.5b_bitlut_v4.blut（571.9 MiB）
# 将 Qwen/Qwen2.5-1.5B-Instruct 下载到 models/Qwen2.5-1.5B-Instruct
# 将 wikitext-2-raw-v1 放到 data/wikitext2/wikitext-2-raw-v1/
BITLUT_MODEL_DIR=models/Qwen2.5-1.5B-Instruct BITLUT_DATA_DIR=data \
  PYTHONPATH=. python3 src/stream_quantize_1.5b_v4.py

# 0.5B → exports/qwen2.5_0.5b_bitlut_v3.blut（168.0 MiB）
PYTHONPATH=. python3 src/quantize_bitlut_v3.py \
  --model-dir models/Qwen2.5-0.5B-Instruct \
  --out-blut exports/qwen2.5_0.5b_bitlut_v3.blut \
  --out-json results/quant_0.5b_v3.json --policy mixed --dtype bf16 --skip-arc
```

评测脚本：`src/eval_blut_v3.py`、`src/eval_baselines.py`、`src/quantize_bitlut.py`。`llama.cpp` 仅作为外部对比基线（`scripts/bench_llamacpp.sh`），不随仓库分发。

运行测试：

```bash
python3 -B -m unittest discover -s tests -v
```

---

## 隐私、限制与安全说明

- **仅回环监听，无鉴权**：面向本机单用户设计，请不要把端口暴露到公网或经反向代理转发而不加鉴权。
- **数据位置**：好友记忆默认保存在 `~/Library/Application Support/BitLUT-Edge/memory/`（可用 `--data-dir` 或 `BITLUT_DATA_DIR` 覆盖）；运行日志位于 `~/Library/Logs/BitLUT/bitlut-chat.log`。
- **运行时不写应用包**：启动器设置 `PYTHONDONTWRITEBYTECODE=1`，不向 `.app` 内写入 `.pyc` 或用户数据；ad-hoc 签名应用与 DMG 未经过 Apple 公证。
- **小模型限制**：0.5B/1.5B 模型体积小，可能生成不准确或平淡的内容；好友圈有多重质量兜底，但仍请自行判断生成结果。
- **平台范围**：自包含打包脚本仅面向 macOS 12+ Apple Silicon；引擎与服务端可在其他平台编译/运行，但 `.app`/DMG 脚本仅适用于 macOS。
- **组件向导**：只扫描下载/桌面/应用目录中的分卷压缩包并安装到用户数据目录，不会自行联网下载文件。界面上唯一的对外链接由用户主动点击打开。

---

## 开源协议

- **项目代码与文档**：[MIT License](LICENSE) © 2026 xuwangpassion。
- **Qwen2.5 量化权重、分词器及第三方组件**：详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [`licenses/`](licenses/)。
  - Qwen2.5-0.5B-Instruct / Qwen2.5-1.5B-Instruct © 阿里巴巴通义千问，Apache License 2.0。
  - LLVM OpenMP 运行时（`vendor/libomp/`）— Apache License 2.0 with LLVM exceptions。
  - 发布包内置的 CPython 3.12 运行时 — PSF License 2.0（见 `licenses/Python-3.12-LICENSE.txt`）。

预量化权重与 macOS DMG 通过 GitHub Releases 分发，不进入 git 仓库。再分发构建产物时请保留许可证与声明文件。

## 致谢

- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)（阿里巴巴通义千问）提供基础模型与分词器。
- LLVM 项目提供 OpenMP 运行时。
- BitLUT-Chat 的 Mem-OS 原型（`memory_manager.hpp`）启发了 `app/mem_os.py` 的三层记忆设计。
- `llama.cpp`、WikiText-2、ARC-Easy 作为外部评测基线。
