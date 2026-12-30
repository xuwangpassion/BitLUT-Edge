#!/bin/bash
# 构建自包含的 macOS 应用：BitLUT 对话.app (v4.1)
#
# 用法:  ./scripts/build_app.sh [输出 .app 路径]
# 产物:  默认输出项目根目录下的 "BitLUT 对话.app"（可双击运行，也可直接拖入「应用程序」）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP_NAME="BitLUT 对话.app"
APP="${1:-$ROOT/$APP_NAME}"
APP_NAME="$(basename "$APP")"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
APP_RES="$RES/app"

CLI_SRC="$ROOT/bitlut_cli"
TOK_SRC="$ROOT/models/Qwen2.5-1.5B-Instruct/tokenizer.json"
BLUT15_SRC="$ROOT/exports/qwen2.5_1.5b_bitlut_v4.blut"
BLUT05_SRC="$ROOT/exports/qwen2.5_0.5b_bitlut_v3.blut"
PY_SRC="$ROOT/vendor/python"
OMP_SRC="$ROOT/vendor/libomp/libomp.dylib"

for f in "$CLI_SRC" "$TOK_SRC" "$BLUT15_SRC" "$BLUT05_SRC" \
         "$ROOT/app/server.py" "$ROOT/app/mem_os.py" "$ROOT/app/bitlut_tokenizer.py" \
         "$ROOT/app/setup_weights.py" "$ROOT/app/index.html" "$OMP_SRC" \
         "$PY_SRC/bin/python3" \
         "$ROOT/packaging/BitLUTLauncher.m" \
         "$ROOT/packaging/launcher.sh" "$ROOT/packaging/Info.plist" "$ROOT/packaging/icon.icns"; do
  if [ ! -f "$f" ]; then
    echo "缺少构建所需文件: $f" >&2
    if [ "$f" = "$CLI_SRC" ]; then
      echo "请先在项目目录运行 make 编译引擎。" >&2
    fi
    exit 1
  fi
done

echo "构建 $APP_NAME ..."
rm -rf "$APP"
mkdir -p "$MACOS" "$APP_RES"

cp "$ROOT/packaging/Info.plist" "$APP/Contents/Info.plist"
cp "$ROOT/packaging/launcher.sh" "$RES/launcher.sh"
cp "$CLI_SRC" "$MACOS/bitlut_cli"
# LLVM OpenMP 运行时（bitlut_cli 通过 @rpath 加载，必须与可执行文件同目录）
cp "$OMP_SRC" "$MACOS/libomp.dylib"
cp "$ROOT/packaging/icon.icns" "$RES/icon.icns"

# 原生 Cocoa 启动外壳（真正的 Mach-O 应用入口，Finder/LaunchServices 正常响应）
if ! command -v clang >/dev/null 2>&1; then
  echo "缺少 clang，无法编译原生启动器（请先安装 Xcode 命令行工具）" >&2
  exit 1
fi
clang -fobjc-arc -O2 -mmacosx-version-min=12.0 -Wno-deprecated-declarations \
  -framework Cocoa "$ROOT/packaging/BitLUTLauncher.m" -o "$MACOS/BitLUT"

# 运行时脚本（纯 Python 标准库）
cp "$ROOT/app/server.py" "$APP_RES/server.py"
cp "$ROOT/app/mem_os.py" "$APP_RES/mem_os.py"
cp "$ROOT/app/bitlut_tokenizer.py" "$APP_RES/bitlut_tokenizer.py"
cp "$ROOT/app/setup_weights.py" "$APP_RES/setup_weights.py"
cp "$ROOT/app/index.html" "$APP_RES/index.html"
cp "$TOK_SRC" "$APP_RES/tokenizer.json"
cp "$BLUT15_SRC" "$APP_RES/$(basename "$BLUT15_SRC")"
cp "$BLUT05_SRC" "$APP_RES/$(basename "$BLUT05_SRC")"

# 内置独立 Python 运行时（python-build-standalone，arm64 / macOS 11+）
ditto "$PY_SRC" "$RES/python"
find "$RES/python" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true

chmod +x "$MACOS/BitLUT" "$MACOS/bitlut_cli" "$MACOS/libomp.dylib" "$RES/launcher.sh" \
         "$RES/python/bin/python3" "$RES/python/bin/python3.12" 2>/dev/null || true
xattr -cr "$APP" 2>/dev/null || true

# Ad-hoc 签名，让 macOS 把整个 .app 当作一个完整的本地应用
if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - "$MACOS/libomp.dylib" >/dev/null 2>&1 || true
  codesign --force --sign - "$MACOS/bitlut_cli" >/dev/null 2>&1 || true
  codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || echo "提示：ad-hoc 签名失败（不影响本机使用）" >&2
fi

# 构建后自检：关键资源齐全
for f in "$MACOS/BitLUT" "$MACOS/bitlut_cli" "$MACOS/libomp.dylib" \
         "$APP_RES/server.py" "$APP_RES/mem_os.py" "$APP_RES/index.html" \
         "$APP_RES/tokenizer.json" "$APP_RES/$(basename "$BLUT15_SRC")" "$APP_RES/$(basename "$BLUT05_SRC")"; do
  if [ ! -f "$f" ]; then
    echo "构建产物缺少文件: $f" >&2
    exit 1
  fi
done

echo "完成: $APP"
du -sh "$APP"
