#!/bin/bash
# 把已构建的「BitLUT 对话.app」打包成可直接拖拽安装的 macOS DMG
#
# 用法:  ./scripts/build_dmg.sh [输出路径] [已构建的 .app 路径]
# 默认输出: dist/BitLUT-Edge-4.1-macOS-arm64.dmg
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="${2:-$ROOT/BitLUT 对话.app}"
OUT="${1:-$ROOT/dist/BitLUT-Edge-4.1-macOS-arm64.dmg}"
VOL_NAME="BitLUT-Edge 4.1"

if [ ! -d "$APP" ]; then
  echo "未找到 $APP，请先执行 ./scripts/build_app.sh 或 make app" >&2
  exit 1
fi
if [ "$(uname -s)" != "Darwin" ]; then
  echo "DMG 仅可在 macOS 上构建" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT")"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/bitlut-dmg.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

echo "准备 DMG 内容 ..."
ditto "$APP" "$STAGE/$(basename "$APP")"
ln -s /Applications "$STAGE/Applications"
xattr -cr "$STAGE" 2>/dev/null || true

echo "生成压缩镜像: $OUT"
rm -f "$OUT"
hdiutil create \
  -volname "$VOL_NAME" \
  -srcfolder "$STAGE" \
  -ov -format UDZO \
  "$OUT" >/dev/null

echo "完成: $OUT"
ls -lh "$OUT"
