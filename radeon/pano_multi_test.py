"""Panorama (HY-Pano 2.0 on Qwen-Image-Edit-2509) split over N visible GPUs, with a JSON report.

    HIP_VISIBLE_DEVICES=0,1 venv/bin/python radeon/pano_multi_test.py --gpus 2 --image photo.png --out pano.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "HY-World-2.0" / "hyworld2" / "panogen"))
sys.path.insert(0, str(PROJ / "HY-World-2.0"))
from hyworld2 import compat  # noqa: E402,F401
import torch  # noqa: E402
from pipeline_with_qwen_image import HunyuanPanoPipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=1952)
ap.add_argument("--height", type=int, default=960)
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--prompt", default="")
ap.add_argument("--no-vae-tiling", action="store_true")
args = ap.parse_args()

weights = PROJ / "weights"
t0 = time.perf_counter()
pipe = HunyuanPanoPipeline.from_pretrained(
    str(weights / "Qwen-Image-Edit-2509"), lora_path=str(weights),
    lora_subfolder="HY-Pano-2.0", gpus=args.gpus,
    vae_tiling=False if args.no_vae_tiling else None)
load_s = time.perf_counter() - t0
for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)

t0 = time.perf_counter()
img = pipe(args.image, prompt=args.prompt, height=args.height, width=args.width,
           num_inference_steps=args.steps, seed=42)
gen_s = time.perf_counter() - t0
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
img.save(args.out)

report = {
    "gpus": args.gpus,
    "size": [args.width, args.height],
    "steps": args.steps,
    "vae_tiling": not args.no_vae_tiling,
    "load_s": round(load_s, 1),
    "generate_s": round(gen_s, 1),
    "s_per_step": round(gen_s / args.steps, 2),
    "peak_gib": [round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                 for i in range(torch.cuda.device_count())],
    "out": args.out,
}
print("REPORT " + json.dumps(report), flush=True)
Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=2))
