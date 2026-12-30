#!/bin/bash
# 构建免安装的 BitLUT-Edge 网页版目录（含双击启动 .command 与内置权重）
#
# 用法:  ./scripts/build_web.sh [输出目录]
# 默认输出: dist/BitLUT-Edge-Web
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dist/BitLUT-Edge-Web}"

cd "$ROOT"

CLI_SRC="$ROOT/bitlut_cli"
TOK_SRC="$ROOT/models/Qwen2.5-1.5B-Instruct/tokenizer.json"
BLUT15_SRC="$ROOT/exports/qwen2.5_1.5b_bitlut_v4.blut"
BLUT05_SRC="$ROOT/exports/qwen2.5_0.5b_bitlut_v3.blut"
PY_SRC="$ROOT/vendor/python"

for f in "$CLI_SRC" "$TOK_SRC" "$BLUT15_SRC" "$BLUT05_SRC" \
         "$ROOT/app/server.py" "$ROOT/app/mem_os.py" "$ROOT/app/bitlut_tokenizer.py" \
         "$ROOT/app/setup_weights.py" "$ROOT/app/index.html" \
         "$PY_SRC/bin/python3" \
         "$ROOT/launchers/BitLUT-Edge.command" "$ROOT/launchers/start_web.sh" \
         "$ROOT/launchers/README_WEB.txt"; do
  if [ ! -f "$f" ]; then
    echo "缺少构建所需文件: $f" >&2
    exit 1
  fi
done

clone_file() {
  # APFS 上优先用写时复制，避免额外占用磁盘；失败则退回普通拷贝
  cp -c "$1" "$2" 2>/dev/null || cp "$1" "$2"
}

echo "构建网页版: $OUT"
rm -rf "$OUT"
mkdir -p "$OUT/app" "$OUT/exports" "$OUT/models/Qwen2.5-1.5B-Instruct"

cp "$ROOT/app/server.py" "$OUT/app/server.py"
cp "$ROOT/app/mem_os.py" "$OUT/app/mem_os.py"
cp "$ROOT/app/bitlut_tokenizer.py" "$OUT/app/bitlut_tokenizer.py"
cp "$ROOT/app/setup_weights.py" "$OUT/app/setup_weights.py"
cp "$ROOT/app/index.html" "$OUT/app/index.html"
clone_file "$CLI_SRC" "$OUT/bitlut_cli"
clone_file "$TOK_SRC" "$OUT/models/Qwen2.5-1.5B-Instruct/tokenizer.json"
clone_file "$BLUT15_SRC" "$OUT/exports/$(basename "$BLUT15_SRC")"
clone_file "$BLUT05_SRC" "$OUT/exports/$(basename "$BLUT05_SRC")"

# 内置独立 Python 运行时（新电脑无需安装 Python）
ditto "$PY_SRC" "$OUT/python"
find "$OUT/python" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true

cp "$ROOT/launchers/start_web.sh" "$OUT/start_web.sh"
cp "$ROOT/launchers/BitLUT-Edge.command" "$OUT/BitLUT-Edge.command"
cp "$ROOT/launchers/README_WEB.txt" "$OUT/使用说明.txt"

chmod +x "$OUT/bitlut_cli" "$OUT/start_web.sh" "$OUT/BitLUT-Edge.command" \
         "$OUT/python/bin/python3" "$OUT/python/bin/python3.12" 2>/dev/null || true
xattr -cr "$OUT" 2>/dev/null || true

echo "完成: $OUT"
du -sh "$OUT"
