#!/bin/bash
# Install the port into a venv on a gfx1100 host with a ROCm 7.x runtime (here ROCm 7.2.4).
# Not scripts/install.sh --install-torch: that path picks the pytorch.org ROCm 6.4 wheels
# for gfx1100, which segfault on a 7.x runtime.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
PROJ=${PROJ:-$(cd "$(dirname "$0")/.." && pwd)}
LOG=${LOG:-$PROJ/install.log}
exec > >(tee -a "$LOG") 2>&1

echo "==== $(date -Is) install start ===="
apt-get update -qq || true
apt-get install -y python3.12-venv python3-pip

if [[ ! -x "$PROJ/venv/bin/python" ]]; then
  python3 -m venv "$PROJ/venv"
fi
PY="$PROJ/venv/bin/python"
"$PY" -m pip install -U pip setuptools wheel

echo "==== torch (ROCm 7.2 index, not rocm6.4) ===="
"$PY" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2

echo "==== port dependencies ===="
"$PY" -m pip install -r "$PROJ/HY-World-2.0/requirements-rocm.txt"
# diffusers 0.39 dropped txt_seq_lens from QwenImageTransformer2DModel.forward, which the
# panorama pipeline still passes; 0.36.0 is the version verified here.
"$PY" -m pip install "diffusers==0.36.0"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
echo "==== reconstruction weights ($HF_ENDPOINT) ===="
cd "$PROJ"
"$PY" download_weights.py --recon-only

"$PY" - <<'PY'
import json, torch
d = {"version": torch.__version__, "hip": torch.version.hip, "count": torch.cuda.device_count()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    d.update(name=p.name, arch=getattr(p, "gcnArchName", None), total_gb=round(p.total_memory / 1024**3, 2))
print(json.dumps(d, indent=2))
PY
echo "==== $(date -Is) install done ===="
