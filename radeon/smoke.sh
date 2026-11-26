#!/bin/bash
# scripts/doctor.py and WorldMirror on the bundled Desk scene, on one GPU (GPU=index).
# The demo photos come with upstream's examples/ (not redistributed here).
set -u
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-$PROJ/outputs}
export HIP_VISIBLE_DEVICES=${GPU:-0} CUDA_VISIBLE_DEVICES=${GPU:-0}
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MIOPEN_USER_DB_PATH=$HOME/.cache/miopen MIOPEN_CUSTOM_CACHE_DIR=$HOME/.cache/miopen
# The first resolution otherwise spends minutes in MIOpen's exhaustive search.
export MIOPEN_FIND_MODE=FAST
mkdir -p "$HOME/.cache/miopen" "$OUT"
PY=$PROJ/venv/bin/python

cd "$PROJ"
"$PY" scripts/doctor.py > "$OUT/doctor.txt" 2>&1
echo "DOCTOR_EXIT:$?" >> "$OUT/doctor.txt"

cd "$PROJ/HY-World-2.0"
"$PY" -u -m hyworld2.worldrecon.pipeline \
  --input_path examples/worldrecon/realistic/Desk \
  --pretrained_model_name_or_path "$PROJ/weights" \
  --strict_output_path "$OUT/smoke_desk" \
  --enable_bf16 --target_size 518 --no_interactive --log_time \
  > "$OUT/smoke_recon.log" 2>&1
echo "RECON_EXIT:$?" >> "$OUT/smoke_recon.log"
tail -n 20 "$OUT/smoke_recon.log"
