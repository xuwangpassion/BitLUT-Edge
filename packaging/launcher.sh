#!/bin/bash
# BitLUT 对话 (v4.1) - 自包含 macOS 启动器
#
# 双击 .app 即可：
#   1. 若本地服务已在运行，直接用浏览器打开聊天页面；
#   2. 否则用 App 内置的独立 Python 3 运行时启动内置服务（无第三方依赖），再打开页面。
#
# 所有依赖（推理引擎、分词器、模型权重、Python 运行时、网页）都在本 .app 包内，可随意移动/拖入「应用程序」。

set -u

# 绝不向 .app 包内写入 .pyc：保持已签名的应用包内容不被改动（否则会破坏签名校验）
export PYTHONDONTWRITEBYTECODE=1

# 本脚本位于 .app/Contents/Resources/launcher.sh，由原生外壳 Contents/MacOS/BitLUT 调用
RES_DIR="$(cd "$(dirname "$0")" && pwd)"
CONTENTS_DIR="$(dirname "$RES_DIR")"
MACOS_DIR="$CONTENTS_DIR/MacOS"
APP_DIR="$RES_DIR/app"
CLI="$MACOS_DIR/bitlut_cli"
OMP_LIB="$MACOS_DIR/libomp.dylib"
BUNDLE_NAME="BitLUT 对话"

BLUT15_NAME="qwen2.5_1.5b_bitlut_v4.blut"
BLUT05_NAME="qwen2.5_0.5b_bitlut_v3.blut"
PORT_START="${BITLUT_PORT:-8765}"
PORT_TRIES=12

LOG_DIR="$HOME/Library/Logs/BitLUT"
if ! mkdir -p "$LOG_DIR" 2>/dev/null; then
  LOG_DIR="${TMPDIR:-/tmp}"
fi
LOG_FILE="$LOG_DIR/bitlut-chat.log"

# 用户自行安装的额外模型（如 0.5B）放在这里，不修改已签名的 .app 包内容
DATA_DIR="$HOME/Library/Application Support/BitLUT-Edge"
USER_MODELS="$DATA_DIR/models"
if ! mkdir -p "$USER_MODELS" 2>/dev/null; then
  USER_MODELS="$LOG_DIR/models"
  mkdir -p "$USER_MODELS" 2>/dev/null || true
fi

notify_error() {
  echo "[BitLUT] $1" >&2
  if [ -z "${BITLUT_NO_DIALOG:-}" ]; then
    local esc
    esc="$(printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
    /usr/bin/osascript -e "display alert \"${BUNDLE_NAME}\" message \"${esc}\" as critical" >/dev/null 2>&1 || true
  fi
}

health_has_app() {
  local body
  body="$(/usr/bin/curl -s --max-time 1 "http://127.0.0.1:$1/api/health" 2>/dev/null)" || return 1
  case "$body" in
    *'"app": "bitlut"'*|*'"app":"bitlut"'*) return 0 ;;
    *) return 1 ;;
  esac
}

find_running_port() {
  local i p
  i=0
  while [ "$i" -lt "$PORT_TRIES" ]; do
    p=$((PORT_START + i))
    if health_has_app "$p"; then
      echo "$p"
      return 0
    fi
    i=$((i + 1))
  done
  return 1
}

open_existing() {
  if [ -z "${BITLUT_NO_BROWSER:-}" ]; then
    /usr/bin/open "http://127.0.0.1:$1/"
  fi
}

# --- 已有实例在运行？直接打开页面 ------------------------------------------
EXISTING_PORT="$(find_running_port || true)"
if [ -n "$EXISTING_PORT" ]; then
  open_existing "$EXISTING_PORT"
  exit 0
fi

# --- 启动互斥锁：避免快速连点/同时双击启动出两个实例 ------------------------
LOCK_DIR="${TMPDIR:-/tmp}/bitlut-edge-start.lock"
LOCK_HELD=0
acquire_lock() {
  local i=0 owner
  while [ "$i" -lt 150 ]; do
    if mkdir "$LOCK_DIR" 2>/dev/null; then
      echo "$$" > "$LOCK_DIR/pid" 2>/dev/null || true
      LOCK_HELD=1
      return 0
    fi
    owner="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
    if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
      rm -rf "$LOCK_DIR" 2>/dev/null || true
      continue
    fi
    sleep 0.2
    i=$((i + 1))
  done
  return 1
}
release_lock() {
  if [ "$LOCK_HELD" = "1" ]; then
    rm -rf "$LOCK_DIR" 2>/dev/null || true
    LOCK_HELD=0
  fi
}

if ! acquire_lock; then
  # 等不到锁：再检查一次是否已有实例
  EXISTING_PORT="$(find_running_port || true)"
  if [ -n "$EXISTING_PORT" ]; then
    open_existing "$EXISTING_PORT"
    exit 0
  fi
  notify_error "另一个 BitLUT 启动流程正在进行中，请稍候再试。"
  exit 1
fi

# 拿到锁后重查：可能上一个启动流程刚把服务拉起来
EXISTING_PORT="$(find_running_port || true)"
if [ -n "$EXISTING_PORT" ]; then
  release_lock
  open_existing "$EXISTING_PORT"
  exit 0
fi

# --- 查找可用的 Python 3（只用标准库） -------------------------------------
python_works() {
  [ -n "$1" ] && [ -x "$1" ] || return 1
  "$1" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1
}

find_python() {
  local c
  # 优先使用 App 内置的独立 Python 运行时（随包分发，新电脑无需安装 Python）
  if python_works "$RES_DIR/python/bin/python3"; then
    echo "$RES_DIR/python/bin/python3"
    return 0
  fi
  for c in \
    "${BITLUT_PYTHON:-}" \
    /Library/Frameworks/Python.framework/Versions/*/bin/python3 \
    /opt/homebrew/bin/python3 \
    /usr/local/bin/python3 \
    /opt/homebrew/opt/python@3.13/bin/python3 \
    /opt/homebrew/opt/python@3.12/bin/python3 \
    /opt/homebrew/opt/python@3.11/bin/python3; do
    if python_works "$c"; then
      echo "$c"
      return 0
    fi
  done
  # /usr/bin/python3 在未安装命令行工具时会弹安装提示，先确认已安装再尝试
  if [ -x /Library/Developer/CommandLineTools/usr/bin/python3 ] || /usr/bin/xcode-select -p >/dev/null 2>&1; then
    if python_works "/usr/bin/python3"; then
      echo "/usr/bin/python3"
      return 0
    fi
  fi
  c="$(command -v python3 2>/dev/null || true)"
  if python_works "$c"; then
    echo "$c"
    return 0
  fi
  return 1
}

PY="$(find_python || true)"
if [ -z "$PY" ]; then
  release_lock
  notify_error "未找到 Python 3（需要 3.8 或更新版本）。

请安装 Python 3 后重新打开本应用：
https://www.python.org/downloads/macos/"
  exit 1
fi

# --- 检查内置资源 -----------------------------------------------------------
for f in "$APP_DIR/server.py" "$APP_DIR/mem_os.py" "$APP_DIR/bitlut_tokenizer.py" "$APP_DIR/setup_weights.py" \
         "$APP_DIR/index.html" "$APP_DIR/tokenizer.json" "$APP_DIR/$BLUT15_NAME" "$APP_DIR/$BLUT05_NAME" \
         "$CLI" "$OMP_LIB"; do
  if [ ! -f "$f" ]; then
    release_lock
    notify_error "应用包不完整，缺少文件：$(basename "$f")
请重新从项目目录执行 scripts/build_app.sh 构建。"
    exit 1
  fi
done
if [ ! -x "$CLI" ]; then
  chmod +x "$CLI" 2>/dev/null || true
fi
if [ ! -x "$CLI" ]; then
  notify_error "推理引擎 bitlut_cli 无法执行（缺少执行权限）。"
  exit 1
fi

# 日志过大时清空，避免无限增长
if [ -f "$LOG_FILE" ]; then
  LOG_SIZE="$(/usr/bin/stat -f%z "$LOG_FILE" 2>/dev/null || echo 0)"
  if [ "$LOG_SIZE" -gt 2097152 ]; then
    : > "$LOG_FILE" 2>/dev/null || true
  fi
fi

export OMP_WAIT_POLICY=ACTIVE
export OMP_PROC_BIND=true
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

echo "===== $(date '+%Y-%m-%d %H:%M:%S') launch ($PY) =====" >> "$LOG_FILE" 2>/dev/null || true

"$PY" -B -u "$APP_DIR/server.py" --no-open \
  --port "$PORT_START" --port-tries "$PORT_TRIES" \
  --cli "$CLI" \
  --tokenizer "$APP_DIR/tokenizer.json" \
  --html "$APP_DIR/index.html" \
  --models-dir "$USER_MODELS" \
  --models-dir "$APP_DIR" \
  --install-dir "$USER_MODELS" \
  --data-dir "$DATA_DIR" >> "$LOG_FILE" 2>&1 &
SRV_PID=$!

cleanup() {
  release_lock
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  exit 0
}
trap cleanup TERM INT HUP

# 等待服务就绪（最多约 40 秒；首次从 DMG/下载目录启动时系统检查可能较慢）
PORT=""
i=0
while [ "$i" -lt 160 ]; do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    break
  fi
  PORT="$(find_running_port || true)"
  if [ -n "$PORT" ]; then
    break
  fi
  sleep 0.25
  i=$((i + 1))
done
release_lock

if [ -z "$PORT" ]; then
  DETAIL="$(tail -n 6 "$LOG_FILE" 2>/dev/null || true)"
  notify_error "本地服务启动失败。
日志：$LOG_FILE
${DETAIL}"
  cleanup
fi

if [ -z "${BITLUT_NO_BROWSER:-}" ]; then
  /usr/bin/open "http://127.0.0.1:$PORT/"
fi

# 保持运行，直到页面里点击「退出」按钮或进程被结束
wait "$SRV_PID"
exit 0
