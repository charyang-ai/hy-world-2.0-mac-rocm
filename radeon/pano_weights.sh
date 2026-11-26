#!/bin/bash
# Panorama weights: the Qwen-Image-Edit-2509 base is about 54 GB and the HY-Pano-2.0 folder
# now also carries the HunyuanImage-3.0 backend (158 GB in all). Set WEIGHTS_DIR to put
# weights/ on a bigger disk; the Qwen path only reads pytorch_lora_weights.safetensors.
set -euo pipefail
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
if [[ -n "${WEIGHTS_DIR:-}" && ! -L "$PROJ/weights" ]]; then
  mkdir -p "$(dirname "$WEIGHTS_DIR")"
  if [[ -d "$PROJ/weights" ]]; then
    mv "$PROJ/weights" "$WEIGHTS_DIR"
  fi
  mkdir -p "$WEIGHTS_DIR"
  ln -s "$WEIGHTS_DIR" "$PROJ/weights"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
cd "$PROJ"
echo "==== $(date -Is) pano weights start ===="
venv/bin/python download_weights.py --workers 16
echo "==== $(date -Is) pano weights done ===="
du -sh weights/*
