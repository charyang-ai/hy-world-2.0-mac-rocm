#!/bin/bash
# Panorama split over two and then four W7900s (the pipeline needs about 59 GiB, so one
# 48 GB card cannot hold it without CPU offload), plus three cards with VAE tiling off.
# PAIR, QUAD and TRIO pick the visible GPUs.
set -u
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-$PROJ/outputs/pano_multi}
mkdir -p "$OUT"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MIOPEN_USER_DB_PATH=$HOME/.cache/miopen MIOPEN_CUSTOM_CACHE_DIR=$HOME/.cache/miopen
export MIOPEN_FIND_MODE=FAST
IMG=${IMG:-$PROJ/HY-World-2.0/examples/worldrecon/realistic/Landmark/frame_0000.png}
PY=$PROJ/venv/bin/python
T=$PROJ/radeon/pano_multi_test.py

run() {
  local devs=$1 n=$2 w=$3 h=$4 steps=$5 tag=$6
  shift 6
  HIP_VISIBLE_DEVICES=$devs CUDA_VISIBLE_DEVICES=$devs \
    "$PY" -u "$T" --gpus "$n" --image "$IMG" --width "$w" --height "$h" --steps "$steps" \
    --out "$OUT/$tag.png" "$@" > "$OUT/$tag.log" 2>&1
  echo "$tag rc=$? $(grep REPORT "$OUT/$tag.log")" | tee -a "$OUT/summary.txt"
}

: > "$OUT/summary.txt"
echo "input $IMG" | tee -a "$OUT/summary.txt"
run "${PAIR:-0,1}" 2 1024 512 20 g2_1024x512_s20
run "${PAIR:-0,1}" 2 1952 960 40 g2_1952x960_s40
run "${QUAD:-0,1,2,3}" 4 1952 960 40 g4_1952x960_s40
run "${TRIO:-0,1,2}" 3 1952 960 40 g3_1952x960_s40_notile --no-vae-tiling
echo PANO_DONE | tee -a "$OUT/summary.txt"
