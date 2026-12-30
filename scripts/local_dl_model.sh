#!/usr/bin/env bash
# Parallel range downloader for Qwen2.5-1.5B-Instruct weights via ModelScope
# Usage: ./scripts/local_dl_model.sh [output_dir]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/models/Qwen2.5-1.5B-Instruct}"
BASE="https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master"
TOTAL=3087467144
NCHUNK=128
mkdir -p "$OUT_DIR/.chunks"
cd "$OUT_DIR" || exit 1

for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt; do
  [ -s "$f" ] || curl -sL --retry 3 -m 60 -o "$f" "$BASE/$f"
done
ls -la

CHUNK=$(( (TOTAL + NCHUNK - 1) / NCHUNK ))
for ((i=0; i<NCHUNK; i++)); do
  s=$(( i * CHUNK )); e=$(( s + CHUNK - 1 )); [ $e -ge $TOTAL ] && e=$((TOTAL - 1))
  want=$(( e - s + 1 ))
  part="$OUT_DIR/.chunks/part_$(printf %02d $i)"
  (
    have=0; [ -f "$part" ] && have=$(stat -f%z "$part")
    tries=0
    while [ "$have" -lt "$want" ] && [ "$tries" -lt 20 ]; do
      curl -sL --retry 2 -m 1800 -r $((s + have))-$e "$BASE/model.safetensors" >> "$part"
      have=$(stat -f%z "$part")
      tries=$((tries + 1))
    done
  ) &
  # limit parallelism to 128 (all chunks at once)
  if (( (i + 1) % 128 == 0 )); then wait; fi
done
wait

cat "$OUT_DIR/.chunks"/part_* > "$OUT_DIR/model.safetensors"
SIZE=$(stat -f%z "$OUT_DIR/model.safetensors")
echo "downloaded size=$SIZE expected=$TOTAL"
if [ "$SIZE" -eq "$TOTAL" ]; then
  rm -rf "$OUT_DIR/.chunks"
  echo "DOWNLOAD_OK"
else
  echo "DOWNLOAD_MISMATCH"
fi
