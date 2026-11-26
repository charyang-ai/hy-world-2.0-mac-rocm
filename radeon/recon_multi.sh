#!/bin/bash
# WorldMirror sequence parallel on 1, 2 and 4 GPUs over RCCL (Park_Stone, 32 photos).
# Each configuration runs twice; the second run is the warm-cache number. GPUS lists four
# visible GPU indices.
set -u
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${OUT:-$PROJ/outputs/multi_gpu}
read -r G0 G1 G2 G3 <<< "$(echo "${GPUS:-4,5,6,7}" | tr ',' ' ')"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export MIOPEN_USER_DB_PATH=$HOME/.cache/miopen MIOPEN_CUSTOM_CACHE_DIR=$HOME/.cache/miopen
export MIOPEN_FIND_MODE=FAST
SCENE=examples/worldrecon/realistic/Park_Stone
mkdir -p "$OUT"
cd "$PROJ/HY-World-2.0"

run() {
  local n=$1 devs=$2 tag=$3
  export HIP_VISIBLE_DEVICES=$devs CUDA_VISIBLE_DEVICES=$devs
  local args=(--input_path "$SCENE" --pretrained_model_name_or_path "$PROJ/weights"
              --strict_output_path "$OUT/park_stone_${n}gpu" --enable_bf16
              --target_size 952 --no_interactive --log_time)
  local log="$OUT/park_stone_${n}gpu_${tag}.log"
  local t0 t1 rc
  t0=$(date +%s.%N)
  if [[ $n -eq 1 ]]; then
    ../venv/bin/python -u -m hyworld2.worldrecon.pipeline "${args[@]}" > "$log" 2>&1
  else
    ../venv/bin/torchrun --standalone --nproc_per_node="$n" -m hyworld2.worldrecon.pipeline "${args[@]}" > "$log" 2>&1
  fi
  rc=$?
  t1=$(date +%s.%N)
  echo "n=$n tag=$tag rc=$rc wall=$(echo "$t1 - $t0" | bc)s" | tee -a "$OUT/summary.txt"
}

: > "$OUT/summary.txt"
for tag in cold warm; do
  run 1 "$G0" "$tag"
  run 2 "$G0,$G1" "$tag"
  run 4 "$G0,$G1,$G2,$G3" "$tag"
done
echo MULTI_DONE | tee -a "$OUT/summary.txt"
