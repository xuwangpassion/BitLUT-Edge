#!/bin/bash
# BitLUT-Edge v4.1 网页版一键启动脚本（macOS Apple Silicon）
#
# 用法：
#   - 双击同目录的「BitLUT-Edge.command」，或在终端执行 ./start_web.sh
#   - 启动后自动打开 http://127.0.0.1:<端口>/（默认 8765，被占用时自动顺延）
#   - 在页面右上角点击「退出」，或在此终端按 Ctrl+C 即可关闭本地服务
#
# 纯标准库 Python 3 + 内置 bitlut_cli + 内置 0.5B/1.5B 权重，无需 pip/venv/联网。

set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PORT_START="${BITLUT_PORT:-8765}"
PORT_TRIES=12
BLUT15_NAME="qwen2.5_1.5b_bitlut_v4.blut"
BLUT05_NAME="qwen2.5_0.5b_bitlut_v3.blut"
DATA_DIR="${BITLUT_DATA_DIR:-$HOME/Library/Application Support/BitLUT-Edge}"

notify() {
  echo "[BitLUT-Edge] $*"
}

notify_error() {
  echo "[BitLUT-Edge] 错误：$*" >&2
  if [ -z "${BITLUT_NO_DIALOG:-}" ] && [ -t 2 ]; then
    local esc
    esc="$(printf '%s' "$*" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
    /usr/bin/osascript -e "display alert \"BitLUT-Edge 网页版\" message \"${esc}\" as critical" >/dev/null 2>&1 || true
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

# --- 已有实例在运行？直接打开页面（单实例） ---------------------------------
EXISTING_PORT="$(find_running_port || true)"
if [ -n "$EXISTING_PORT" ]; then
  notify "检测到 BitLUT-Edge 已在运行，直接打开页面：http://127.0.0.1:$EXISTING_PORT/"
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
  EXISTING_PORT="$(find_running_port || true)"
  if [ -n "$EXISTING_PORT" ]; then
    open_existing "$EXISTING_PORT"
    exit 0
  fi
  notify_error "另一个 BitLUT 启动流程正在进行中，请稍候再试。"
  exit 1
fi

EXISTING_PORT="$(find_running_port || true)"
if [ -n "$EXISTING_PORT" ]; then
  release_lock
  notify "检测到 BitLUT-Edge 已在运行，直接打开页面：http://127.0.0.1:$EXISTING_PORT/"
  open_existing "$EXISTING_PORT"
  exit 0
fi

# --- 查找可用的 Python 3（只用标准库） --------------------------------------
python_works() {
  [ -n "$1" ] && [ -x "$1" ] || return 1
  "$1" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1
}

find_python() {
  local c
  # 优先使用随包内置的独立 Python 运行时（新电脑无需安装 Python）
  if python_works "$ROOT/python/bin/python3"; then
    echo "$ROOT/python/bin/python3"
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
请安装 Python 3 后重试：https://www.python.org/downloads/macos/"
  exit 1
fi

# --- 检查内置文件 -----------------------------------------------------------
for f in "$ROOT/app/server.py" "$ROOT/app/mem_os.py" "$ROOT/app/bitlut_tokenizer.py" "$ROOT/app/setup_weights.py" \
         "$ROOT/app/index.html" "$ROOT/models/Qwen2.5-1.5B-Instruct/tokenizer.json" \
         "$ROOT/exports/$BLUT15_NAME" "$ROOT/exports/$BLUT05_NAME" "$ROOT/bitlut_cli"; do
  if [ ! -f "$f" ]; then
    release_lock
    notify_error "文件不完整，缺少：${f#$ROOT/}
请重新获取完整的 BitLUT-Edge-Web 文件夹。"
    exit 1
  fi
done
if [ ! -x "$ROOT/bitlut_cli" ]; then
  chmod +x "$ROOT/bitlut_cli" 2>/dev/null || true
fi
if [ ! -x "$ROOT/bitlut_cli" ]; then
  release_lock
  notify_error "推理引擎 bitlut_cli 无法执行（缺少执行权限）。"
  exit 1
fi

export OMP_WAIT_POLICY=ACTIVE
export OMP_PROC_BIND=true
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

notify "使用 Python：$PY"
notify "正在启动本地服务（关闭：页面右上角「退出」或本终端 Ctrl+C）…"

SRV_PID=""
cleanup() {
  release_lock
  if [ -n "$SRV_PID" ]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  exit 0
}
trap cleanup TERM INT HUP

# 服务在后台启动，脚本等它就绪并释放启动锁后保持等待（Ctrl+C / 关终端 / 页面「退出」都会干净结束）
mkdir -p "$DATA_DIR" 2>/dev/null || true
PYTHONDONTWRITEBYTECODE=1 "$PY" -B -u "$ROOT/app/server.py" \
  --port "$PORT_START" --port-tries "$PORT_TRIES" --data-dir "$DATA_DIR" &
SRV_PID=$!

# 等待服务就绪（最多约 40 秒；首次启动/系统安全检查可能较慢）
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
  notify_error "本地服务启动失败，请查看上方日志输出。"
  cleanup
fi

wait "$SRV_PID"
STATUS=$?
# 页面点击「退出」导致服务正常结束后，释放锁并退出
release_lock
exit "$STATUS"
