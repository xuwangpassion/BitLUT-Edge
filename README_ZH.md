<p align="center">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge">
    <img src="docs/assets/banner-zh.png" alt="BitLUT-Edge v4.1 — 本地 AI 智能助手 · 好友圈 · Mem-OS" width="100%">
  </a>
</p>

<p align="center">
  <img alt="版本" src="https://img.shields.io/badge/version-v4.1-6366f1?style=flat-square">
  <img alt="许可证" src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square">
  <img alt="平台" src="https://img.shields.io/badge/platform-macOS%2012%2B%20%C2%B7%20Apple%20Silicon-111827?style=flat-square&logo=apple&logoColor=white">
  <img alt="引擎" src="https://img.shields.io/badge/engine-NEON%20%2B%20OpenMP%20%7C%20AVX--512-0ea5e9?style=flat-square">
  <img alt="运行时" src="https://img.shields.io/badge/runtime-Python%203.12%20stdlib-3776AB?style=flat-square&logo=python&logoColor=white">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/xuwangpassion/BitLUT-Edge/actions/workflows/tests.yml/badge.svg"></a>
</p>

<h3 align="center">你的私有、完全离线的 AI 智能助手与好友圈——<br>全部在你的 CPU 上运行。</h3>

<p align="center">
  <a href="README.md">English</a> · <a href="README_ZH.md">简体中文</a> · <a href="docs/BENCHMARK_REPORT.md">评测报告</a> · <a href="https://github.com/xuwangpassion/BitLUT-Edge/releases">Releases</a>
</p>

<p align="center">
  <a href="https://github.com/xuwangpassion/BitLUT-Edge/releases"><img src="https://img.shields.io/badge/Download-BitLUT--Edge%20v4.1%20for%20macOS-6366f1?style=for-the-badge&logo=apple&logoColor=white" alt="下载 macOS 版"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Read-Benchmark%20Report-0f172a?style=for-the-badge" alt="评测报告"></a>
</p>

---

**BitLUT-Edge** 将 **Qwen2.5-0.5B-Instruct** 与 **Qwen2.5-1.5B-Instruct** 量化为紧凑的混合精度 `.blut` 权重（168 MiB / 572 MiB），通过零第三方依赖的 C++17 推理引擎在 CPU 上运行（Apple Silicon 使用 ARM NEON + OpenMP，x86_64 使用 AVX-512），并由纯 Python 标准库 HTTP 服务端提供单文件网页界面。macOS `.app` 内置引擎、两个模型、分词器、Python 3.12 运行时与 OpenMP 运行时——**无需安装 Python、无需 `pip`、无需联网**。

**一个应用、两个模型、零云端依赖。** 运行时随时在速度（0.5B）与质量（1.5B）之间切换；既可以和本地智能助手对话，也可以和 5 位内置好友聊天——每位好友都拥有随对话不断成长的三层 Mem-OS 记忆。所有服务只监听 `127.0.0.1`，任何数据都不会离开你的 Mac。

## 目录

| | |
|---|---|
| [界面截图](#界面截图) | [一眼看懂](#一眼看懂) |
| [核心特性](#核心特性) | [实测性能](#实测性能) |
| [快速开始](#快速开始) | [工作原理](#工作原理) |
| [好友圈与 Mem-OS](#好友圈与-mem-os) | [HTTP 接口](#http-接口) |
| [自行量化权重](#自行量化权重) | [隐私与安全说明](#隐私与安全说明) |
| [下载与发布](#下载与发布) | [开源协议](#开源协议) |
| [致谢](#致谢) | |

## 界面截图

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/screenshot-assistant.jpg" alt="BitLUT-Edge 本地智能助手" width="100%"><br>
      <sub><b>本地智能助手</b> — SSE 流式输出、0.5B/1.5B 随时切换、上下文控制、实时 TTFT 与生成速度。</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/screenshot-friends.jpg" alt="BitLUT-Edge 好友圈与 Mem-OS" width="100%"><br>
      <sub><b>好友圈 + Mem-OS</b> — 5 位默认好友、自定义职业好友、好友直聊与三层记忆卡片。</sub>
    </td>
  </tr>
</table>

> 界面默认保持清爽：**「设置 / 上下文」** 面板与 **「组件向导」** 在首次加载时均为收起状态，需要时点击顶部按钮即可展开。

---

## 一眼看懂

| | |
|---|---|
| **推理引擎** | 零第三方依赖的 C++17 · 2/3/4-bit 混合精度 T-MAC 查表 GEMV/GEMM · Block-128 Hadamard 旋转 + 在线 FWHT · `mmap` 共享权重 |
| **CPU 后端** | Apple Silicon：ARM NEON + OpenMP · x86_64：AVX-512 |
| **模型** | Qwen2.5-0.5B-Instruct（168.0 MiB）与 Qwen2.5-1.5B-Instruct（571.9 MiB）预量化 `.blut` |
| **服务端** | 仅用 Python 3.12 标准库——无需 `pip`、无框架、仅监听回环地址 |
| **界面** | 单文件 `app/index.html`，无 CDN、无需构建：智能助手 + 好友圈 + Mem-OS 面板 |
| **记忆** | 每位好友独立的三层 Mem-OS（核心档案 · 情绪状态 · 情节时间线），纯 JSON 存储 |
| **隐私** | 仅 `127.0.0.1` · 零遥测 · 运行时不向已签名 `.app` 写入任何文件 |
| **打包** | Apple Silicon arm64 · macOS 12+ · 自包含 `.app` + 拖拽安装 DMG |

---

## 核心特性

- **自研 CPU 推理引擎**（`src/bitlut_engine.cpp`）：2/3/4-bit 混合精度 T-MAC 查表 GEMV/GEMM、INT16 位平面融合、Block-128 随机正交 Hadamard 旋转 + 在线 FWHT、ActOrder GPTQ 量化，以及 `mmap` 共享 `.blut` 权重与 FP16 KV Cache。
- **双模型随时切换**：默认选择 **1.5B** 获得更好的回答质量；也可随时切到 **0.5B**，换取更快的响应与更低的内存占用。
- **本地智能助手**：SSE 流式输出、停止生成、上下文自动/手动（256–4096）、最大生成长度、重复惩罚、CPU 线程数选择，以及实时 TTFT / Decode 速度显示。
- **好友圈 + Mem-OS**：5 位默认角色与任意职业的自定义好友、符合人设的好友直聊、最多 3 条候选的微信辅助回复，以及每位好友独立的三层记忆：
  1. **核心档案**：昵称、职业、当前状态、性格、回复习惯、认识背景、雷区、长期事实；
  2. **情绪状态**：当前情绪、最近话题、亲密度（0–100）；
  3. **情节时间线**：带时间戳、重要度与时间衰减的事件。
- **自动记忆养护**：对话后有价值的信息会自动沉淀；`POST /v1/memory/consolidate` 可触发模型辅助的手动整理。
- **小模型质量兜底**：低信息消息门控、退化重复检测，以及确定性人设兜底（`fallback: true`），让 0.5B 也能稳定、自然地聊下去。
- **清爽且私密的界面**：启动后直接呈现智能助手，设置与组件向导默认收起；服务只监听 `127.0.0.1`，不发送任何遥测。
- **真正自包含的 macOS 应用**：内置 Python 3.12、分词器、两个量化模型、`libomp.dylib` 与原生 Cocoa 启动器；`make dmg` 即可生成可拖拽安装的 DMG。

---

## 实测性能

### Apple Silicon —— Apple M2，8 GB 内存，4 线程，纯 CPU

`./bitlut_cli --model exports/<权重>.blut --threads 4 --bench --prompt-len 64 --gen-len 64`：

| 模型 | 权重体积 | Prefill `pp64` | TTFT | Decode `tg64` |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct（`.blut` v4） | 571.9 MiB | 69.1 tok/s | 927 ms | 18.0 tok/s |
| Qwen2.5-0.5B-Instruct（`.blut` v3） | 168.0 MiB | 262.2 tok/s | 244 ms | 56.0 tok/s |

> 以上是引擎内置 benchmark 在无风扇 Apple M2 CPU 上的中位数（1.5B 测 4 次、0.5B 测 3 次），未使用 GPU/Metal 加速；实际数值会随温度和后台负载波动。网页端到端聊天首字还会包含分词和系统提示词开销，因此会略高于上表。

### x86_64 AVX-512 —— v4.0 引擎参考数据

完整报告与原始 JSON 见 [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) 和 `results/`。Qwen2.5-1.5B-Instruct 在 2 物理核 Intel Xeon 6985P-C（AVX-512，2 线程）上的主要结果：

| 引擎 / 量化 | 体积 (MiB) | WikiText-2 PPL（半窗口同口径） | Prefill `pp64` (tok/s) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| **BitLUT-Edge v4.0**（2/3/4-bit） | **571.9** | **12.33** | 112.7* | **19.36*** |
| `llama.cpp` `IQ2_M` | 573.2 | 13.13 | 126.0 | 8.60 |
| `llama.cpp` `Q2_K` | 645.0 | 12.14 | 94.2 | 12.92 |
| PyTorch BF16 基线 | 2,944.4 | 11.54（全窗口） | 55.8 | 4.36 |

\* 测速期间共享宿主机约有 0.8 核的外部后台负载；详细测量方法见报告。

**一句话总结：** 2/3/4-bit `.blut` 方案在体积缩小 **5.15 倍** 的同时，WikiText-2 PPL 仅比 BF16 高约 0.8；在同一 CPU 上解码速度约为 BF16 PyTorch 基线的 **4.4 倍**。

---

## 快速开始

| 我想要… | 前往 |
|---|---|
| 安装并使用应用 | [1. 直接使用（macOS Apple Silicon）](#1-直接使用macos-apple-silicon) |
| 从源码运行 | [2. 从源码运行](#2-从源码运行) |
| 构建 `.app` 与 DMG | [3. 构建 macOS App 与 DMG](#3-构建-macos-app-与-dmg) |

### 1. 直接使用（macOS Apple Silicon）

从 [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases) 下载 **`BitLUT-Edge-4.1-macOS-arm64.dmg`**，打开后把 **BitLUT 对话.app** 拖入「应用程序」。

- **系统要求**：Apple Silicon Mac（M1–M4 或更新），macOS 12+。
- **首次打开**：应用为 **ad-hoc 签名**（没有付费 Apple Developer ID），请 **右键 → 打开**，或到「系统设置 → 隐私与安全性 → 仍要打开」。
- **日常使用**：打开后自动启动本地服务 `127.0.0.1:8765`（被占用时自动顺延）并在浏览器打开页面；点击右上角「退出」即可停止。
- **离线与本地**：两个模型都内置在 App 内；好友记忆保存在 `~/Library/Application Support/BitLUT-Edge/memory/`，日志位于 `~/Library/Logs/BitLUT/bitlut-chat.log`。
- **清爽首屏**：「设置 / 上下文」面板与组件向导默认收起，点击顶部按钮才会展开。

### 2. 从源码运行

仓库包含服务端、网页 UI、引擎源码、打包脚本、分词器（`models/Qwen2.5-1.5B-Instruct/tokenizer.json`）与 OpenMP 运行时，但**不包含**较大的 `.blut` 权重与独立 Python 运行时。请先把量化权重放入 `exports/`（可从 Releases 下载，或按下方步骤自行量化）。

```bash
# 1. 编译 bitlut_cli —— Apple Silicon：clang + NEON + OpenMP；x86_64：g++ + AVX-512
make

# 2. 用系统 Python 3 直接启动（仅标准库）
python3 app/server.py --no-open \
  --cli ./bitlut_cli \
  --tokenizer models/Qwen2.5-1.5B-Instruct/tokenizer.json \
  --html app/index.html \
  --models-dir exports --install-dir exports \
  --data-dir "$HOME/Library/Application Support/BitLUT-Edge"
# 浏览器打开 http://127.0.0.1:8765/
```

`exports/` 下需要的权重文件：

| 文件 | 体积 | SHA-256 |
|---|---:|---|
| `qwen2.5_1.5b_bitlut_v4.blut` | 571.9 MiB | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | 168.0 MiB | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

同样的校验值也列在 [`SHA256SUMS.txt`](SHA256SUMS.txt) 中。

### 3. 构建 macOS App 与 DMG

自包含打包需要先准备好三个不入库的前置产物：

1. `exports/qwen2.5_1.5b_bitlut_v4.blut` 与 `exports/qwen2.5_0.5b_bitlut_v3.blut`（见上表）。
2. `vendor/python/`：arm64 的 CPython 3.12 独立运行时（例如来自 [python-build-standalone](https://github.com/astral-sh/python-build-standalone)），确保 `vendor/python/bin/python3` 存在。
3. 在目标 Mac 上执行 `make` 生成的 `bitlut_cli`。

```bash
make app    # 在仓库根目录生成「BitLUT 对话.app」
make dmg    # 生成 dist/BitLUT-Edge-4.1-macOS-arm64.dmg
make web    # 可选：dist/BitLUT-Edge-Web/（双击 BitLUT-Edge.command 启动）
```

`make app` 会编译 Cocoa 启动外壳（`packaging/BitLUTLauncher.m`），把服务端、UI、分词器、权重与运行时复制进应用包，做 ad-hoc 签名并自检关键文件。`make dmg` 会加入 `Applications` 软链接，便于拖拽安装。

---

## 工作原理

```mermaid
flowchart TB
    subgraph UI["浏览器 · app/index.html — 单文件，无 CDN"]
        direction LR
        U1["智能助手 · SSE 流式输出"]
        U2["好友圈 · 直聊 + 候选回复"]
        U3["Mem-OS 记忆面板"]
    end

    subgraph SRV["app/server.py — Python 3.12 标准库"]
        direction LR
        S1["/api/* · SSE 桥接、停止、组件向导、退出"]
        S2["/v1/* · 好友圈与 Mem-OS 接口"]
        S3["提示词预算 · 低信息门控<br/>回复质量检查 · 0.5B 兜底"]
        S4["bitlut_tokenizer.py<br/>纯 Python Qwen2.5 分词器"]
        S5["mem_os.py<br/>每位好友独立 JSON 记忆"]
        S1 --- S3
        S2 --- S3
        S3 --- S4
        S2 --- S5
    end

    subgraph ENG["bitlut_cli — C++17 CPU 推理引擎"]
        direction LR
        E1["2/3/4-bit T-MAC 查表 GEMV/GEMM<br/>INT16 融合两步内核"]
        E2["Block-128 Hadamard + 在线 FWHT<br/>ARM NEON / AVX-512 · OpenMP"]
        E3["mmap .blut 权重<br/>FP16 KV Cache"]
        E1 --- E2 --- E3
    end

    W[("qwen2.5_0.5b_bitlut_v3.blut · 168 MiB<br/>qwen2.5_1.5b_bitlut_v4.blut · 572 MiB")]

    UI -->|"HTTP / SSE · 仅 127.0.0.1"| SRV
    SRV -->|"--stream 子进程 · 逐 token 输出"| ENG
    ENG ---|"mmap"| W
```

<details>
<summary>ASCII 架构图</summary>

```text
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

</details>

### 目录结构

| 路径 | 内容 |
|---|---|
| `app/` | `server.py`、`mem_os.py`、`bitlut_tokenizer.py`、`setup_weights.py`、`index.html` |
| `src/` | `bitlut_engine.cpp` 以及量化 / 评测 Python 脚本 |
| `packaging/` | `launcher.sh`、`BitLUTLauncher.m`、`Info.plist`、`icon.icns` |
| `scripts/` | `build_app.sh`、`build_dmg.sh`、`build_web.sh`、评测与下载辅助脚本 |
| `launchers/` | 网页版启动器（`BitLUT-Edge.command`、`start_web.sh`）与说明 |
| `vendor/libomp/` | LLVM OpenMP 运行时、`omp.h` 与许可证（macOS arm64） |
| `models/Qwen2.5-1.5B-Instruct/tokenizer.json` | Qwen2.5 分词器（入库） |
| `docs/` | 评测报告、README 横幅与界面截图 |
| `results/` | 原始评测 JSON |
| `licenses/` | 第三方许可证全文 |
| `tests/` | 标准库单元测试与服务端冒烟测试 |

---

## 好友圈与 Mem-OS

好友圈是一组可以一对一聊天的本地角色，每位角色都拥有持久化、结构化的记忆。首次运行会初始化 5 位默认好友：

| 联系人 ID | 好友 | 职业 | 气质 |
|---|---|---|---|
| `laochen` | 老陈 | 后端程序员 | 理性、毒舌但靠谱、爱聊代码 |
| `linxia` | 林夏 | 独立视觉设计师 | 熬夜改稿的夜猫子 |
| `zhouyisheng` | 周医生 | 三甲医院住院医 | 忙碌、疲惫、温柔 |
| `aze` | 阿泽 | 二级市场研究员 | 专注、数据驱动 |
| `xiaoman` | 小满 | 社区咖啡馆主理人 | 温暖、开朗 |

也可以添加任意职业的自定义好友。每位好友都有独立的**三层 Mem-OS** 记忆：

| 层级 | 记录内容 |
|---|---|
| **L1 · 核心档案** | 昵称、职业、当前状态、性格、回复习惯、认识背景、雷区、长期事实 |
| **L2 · 情绪状态** | 当前情绪、最近话题、亲密度（0–100） |
| **L3 · 情节时间线** | 带时间戳、重要度与时间衰减的事件，旧记忆会自然淡化 |

一条好友回复的生成流程：

1. **低信息门控** —— 「嗯」「哈哈」「ok」这类没必要接话的消息会返回 `should_reply: false`，不生成噪音。
2. **人设 + 记忆卡** —— 在上下文预算内组合好友档案、情绪、亲密度、长期事实与活跃情节。
3. **生成** —— `POST /v1/chat/send`（好友直聊）或 `POST /v1/chat/suggest`（最多 3 条不同风格的微信候选回复）。
4. **质量检查** —— 0.5B 模型输出如果过短、退化重复或与输入不相关，会被替换为确定性的人设兜底回复（`fallback: true`）。
5. **记忆整理** —— 对话后自动沉淀有价值的信息；`POST /v1/memory/consolidate` 可触发模型辅助的手动摘要整理。

记忆按好友保存为可读的 JSON 文件：`<data-dir>/memory/<contact_id>.json`。

---

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 存活检查、版本、busy 状态、模型可用性 |
| `GET` | `/api/models` | 引擎/模型状态与权重检测 |
| `POST` | `/api/chat` | SSE 流，事件类型：`pre`、`token`、`done`、`error` |
| `POST` | `/api/stop` | 停止当前生成 |
| `POST` | `/api/setup` | 扫描下载/桌面中的权重分卷并合并安装 |
| `POST` | `/api/shutdown` | 停止引擎并退出服务 |
| `GET` | `/v1/contacts`、`/v1/memory?contact_id=…`、`/v1/sessions` | 好友圈状态 |
| `POST` | `/v1/contact/create`、`/v1/contact/delete`、`/v1/memory/update` | 增删好友与更新记忆 |
| `POST` | `/v1/chat/send`、`/v1/chat/suggest`、`/v1/memory/consolidate` | 直聊、候选回复、记忆整理 |
| `DELETE` | `/v1/contact/delete` | 删除好友及其记忆 |

- 所有 `POST` / `DELETE` 请求都必须携带同源 `Origin`（`http://127.0.0.1:<port>` / `http://localhost:<port>`）；跨源请求会返回 `403`。
- 服务没有鉴权，面向本机单用户设计，只监听回环地址。
- SSE `/api/chat` 可能发送 `pre`（prefill 进度）事件、零个或多个 `token` 事件，并以 `done` 或 `error` 结束。

---

## 自行量化权重

量化脚本位于 `src/`，依赖 PyTorch + Transformers（见 `requirements.txt`）。量化器逐层流式处理，在纯 CPU 的小内存机器上也不会 OOM。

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

运行测试（仅标准库，共 9 项，CI 也会执行）：

```bash
python3 -B -m unittest discover -s tests -v
```

测试使用临时数据目录并在随机端口启动服务，绝不会触碰你的真实好友记忆。

---

## 隐私与安全说明

> **无账号、无遥测、无云端。** 所有请求都由 `127.0.0.1` 提供；界面中唯一的对外链接需要你主动点击。

- **仅回环监听，无鉴权** —— 面向本机单用户设计，请不要把端口暴露到公网，或经反向代理转发而不加鉴权。
- **数据位置** —— 好友记忆默认保存在 `~/Library/Application Support/BitLUT-Edge/memory/`（可用 `--data-dir` 或 `BITLUT_DATA_DIR` 覆盖）；运行日志位于 `~/Library/Logs/BitLUT/bitlut-chat.log`。
- **运行时不写应用包** —— 启动器设置 `PYTHONDONTWRITEBYTECODE=1`，不会向 `.app` 写入 `.pyc` 或用户数据。ad-hoc 签名的 `.app` 与 DMG 未经过 Apple 公证。
- **小模型限制** —— 0.5B/1.5B 模型体积小，可能生成不准确或平淡的内容；好友圈有多重质量兜底，但仍请自行判断生成结果。
- **平台范围** —— 自包含打包脚本仅面向 macOS 12+ Apple Silicon；引擎与服务端可在其他平台编译/运行，但 `.app` / DMG 脚本仅适用于 macOS。
- **组件向导** —— 只扫描下载 / 桌面 / 应用目录中的分卷压缩包并安装到用户数据目录，不会自行联网下载文件。

---

## 下载与发布

构建产物通过 [Releases](https://github.com/xuwangpassion/BitLUT-Edge/releases) 分发，不进入 git 仓库（源码仓库本身约 9 MB）：

| 文件 | 体积 | SHA-256 |
|---|---:|---|
| `BitLUT-Edge-4.1-macOS-arm64.dmg` | 753 MB（789,475,167 字节） | `d7ee4c657b1c43ac8fb1810f2c57bdb1c423899aede33e95e21c1bbb5996cb34` |
| `qwen2.5_1.5b_bitlut_v4.blut` | 571.9 MiB | `f637e558a199b38f3c13ca66f02d8c9e1b883e20a7a065fe377422107836d709` |
| `qwen2.5_0.5b_bitlut_v3.blut` | 168.0 MiB | `b77e66479e6cfcd8daf406a7216cc51e857ebb3ad8e5414ba0dc3b43addbe60f` |

校验下载文件：

```bash
shasum -a 256 BitLUT-Edge-4.1-macOS-arm64.dmg
```

DMG 为 ad-hoc 签名、未公证，首次打开方式见[快速开始](#快速开始)。

---

## 开源协议

| 组件 | 许可证 | 位置 |
|---|---|---|
| BitLUT-Edge 代码与文档 | MIT © 2026 xuwangpassion | [`LICENSE`](LICENSE) |
| Qwen2.5-0.5B/1.5B-Instruct 权重、分词器与配置 | Apache License 2.0 © 阿里巴巴通义千问 | [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) |
| LLVM OpenMP 运行时（`vendor/libomp/`） | Apache License 2.0 with LLVM exceptions | [`licenses/LLVM-OpenMP-LICENSE.TXT`](licenses/LLVM-OpenMP-LICENSE.TXT) |
| CPython 3.12 运行时（随发布包内置） | PSF License 2.0 | [`licenses/Python-3.12-LICENSE.txt`](licenses/Python-3.12-LICENSE.txt) |

完整归属与再分发说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。再分发应用、DMG 或量化权重时，请保留许可证与声明文件。

---

## 致谢

- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)（阿里巴巴通义千问）提供基础模型与分词器。
- LLVM 项目提供 OpenMP 运行时。
- BitLUT-Chat 的 Mem-OS 原型（`memory_manager.hpp`）启发了 `app/mem_os.py` 的三层记忆设计。
- `llama.cpp`、WikiText-2、ARC-Easy 作为外部评测基线。

<p align="center"><sub>为私有、本地 AI 而打造 · 如果 BitLUT-Edge 对你有帮助，欢迎在 <a href="https://github.com/xuwangpassion/BitLUT-Edge">GitHub</a> 点一个 ⭐</sub></p>
