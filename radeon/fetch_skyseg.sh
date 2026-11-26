#!/bin/bash
# Sky segmentation model used by the reconstruction mask step.
set -euo pipefail
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=$PROJ/HY-World-2.0/skyseg.onnx
curl -L --retry 3 --retry-delay 2 -o "$OUT.partial" \
  "${HF_ENDPOINT:-https://hf-mirror.com}/JianyuanWang/skyseg/resolve/main/skyseg.onnx"
mv "$OUT.partial" "$OUT"
ls -l "$OUT"
