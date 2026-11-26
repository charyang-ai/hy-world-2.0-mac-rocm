# HY-World 2.0 on AMD Radeon Pro W7900

[Tencent HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) running on AMD Radeon Pro W7900D GPUs (gfx1100, 48 GB) with ROCm 7.2. This repository is [Vladimir Talyzin's hy-world-2.0-mac-rocm](https://github.com/VladimirTalyzin/hy-world-2.0-mac-rocm) at `a2f11ac`, the port that brings HY-World 2.0 to ROCm and Apple Silicon (verified on a Radeon 8060S, Strix Halo gfx1151, under Windows, and for reconstruction on an Apple M4 Pro), with one commit on top: an install path for a ROCm 7.x runtime, and the panorama pipeline split over several 48 GB cards. His README is kept as [`UPSTREAM_README.md`](UPSTREAM_README.md); the port's own engineering notes are in `HY-World-2.0/ROCM_PORT.md`.

Not affiliated with, endorsed by or sponsored by Tencent or by Vladimir Talyzin. See [Licenses](#licenses); the Tencent licence does not apply in the European Union, the United Kingdom or South Korea.

## What was verified

| | |
| --- | --- |
| GPUs | AMD Radeon Pro W7900D (gfx1100, 48 GB); one card unless a table says otherwise |
| Software | Ubuntu 24.04, ROCm 7.2.4 runtime, Python 3.12.3 venv, `torch 2.14.1+rocm7.2` from the pytorch.org ROCm 7.2 index, `diffusers 0.36.0` |

**Health check and reconstruction, one card.** `scripts/doctor.py` reports gfx1100, bf16, AOTriton SDPA and a correct GPU matmul ([`results/doctor.txt`](results/doctor.txt)). WorldMirror 2.0 on the bundled Desk scene (2 photos, `--target_size 518`, bf16, `MIOPEN_FIND_MODE=FAST`): model ready in 11.3 s, inference 4.05 s, 334,365 Gaussians after voxel pruning ([`results/smoke_recon.log`](results/smoke_recon.log); depth, normals and camera parameters in [`results/smoke_desk/`](results/smoke_desk/); the PLY files are left out for size).

**Panorama, two to four cards.** HY-Pano 2.0 (a LoRA on Qwen-Image-Edit-2509), the upstream Landmark photo, 1952×960, 40 steps, seed 42 ([`results/pano_multi/`](results/pano_multi/)):

| Cards | Layout | s / step | Generate | Peak GiB per card |
| --- | --- | ---: | ---: | --- |
| 2 | text encoder + VAE on card 0, transformer on card 1 | 13.15 | 526 s | 18.7 / 40.1 |
| 3 | plus a transformer copy for the CFG negative pass, untiled VAE decode | 6.86 | 275 s | 24.9 / 40.1 / 40.1 |
| 4 | CFG parallel, tiled VAE decode (card 3 left unused) | 6.77 | 271 s | 18.7 / 40.1 / 40.1 / 0 |

The 2-card and 4-card images are byte-identical (same SHA-256), so running the negative pass on the copy does not change the result; model loading takes 36 to 58 s. Vladimir's README reports about 25 minutes (about 38 s per step) for the same setting on the Radeon 8060S. The tiled VAE decode, the port's default on ROCm, leaves a regular grid of blue dots in flat sky ([`sky_tiled_vs_untiled.jpg`](results/pano_multi/sky_tiled_vs_untiled.jpg)); split over discrete cards the decode has a card of its own, so tiling is now off there.

**Reconstruction over several cards.** `torchrun` sequence parallel works over RCCL, but on Park_Stone (32 photos, adaptive 504 px, warm cache) it is slower, not faster ([`results/recon_multi_gpu/`](results/recon_multi_gpu/)):

| Cards | Inference | Case total | Peak GiB per rank |
| --- | ---: | ---: | --- |
| 1 | 8.44 s | 25.0 s | not logged in single-GPU mode |
| 2 | 10.26 s | 27.2 s | 16.0 |
| 4 | 11.19 s | 28.8 s | 15.0 |

Communication over PCIe costs more than the split saves, and every rank holds the full model. Use one card for reconstruction.

## Why the panorama uses more than one card

Everything above runs on one W7900 except the panorama. With the LoRA the transformer is 38.8 GiB and its card peaks at 40.1 GiB at 1952×960; the text encoder and VAE peak at 18.7 GiB (24.9 GiB with the untiled decode). That is about 59 GiB, more than one 48 GB card. The port's model CPU offload, written for unified memory, is the single-card alternative and was not measured here. Two cards hold the pipeline; a third holds a second transformer copy so the conditional and unconditional passes of true CFG run at the same time, which halves the time per step; a fourth adds nothing in this layout.

## What changed

- **Install.** `scripts/install.sh --install-torch` installs the pytorch.org ROCm 6.4 wheels for gfx1100, which segfault on a ROCm 7.x runtime. `radeon/install.sh` takes torch from the ROCm 7.2 index instead. `requirements-rocm.txt` allows `diffusers>=0.36`, which resolves to 0.39, and 0.39 removed `txt_seq_lens` from `QwenImageTransformer2DModel.forward`, so the panorama fails on its first denoising step; the script pins 0.36.0.
- **Panorama on several cards** (`hyworld2/panogen/pipeline_with_qwen_image.py`, `qwen_image/pipeline_qwen_pano.py`). `gpus=` / `--gpus` / `$HYWORLD_PANO_GPUS` put the text encoder and VAE on cuda:0 and cut the transformer at block boundaries over the other cards with accelerate hooks, after the LoRA is loaded (diffusers treats an accelerate hook it finds at LoRA-load time as CPU offload). With 3 or more cards a deep copy of the transformer goes on its own card and a worker thread runs the CFG negative pass on it (`HYWORLD_PANO_CFG_PARALLEL=0` turns that off). VAE decode tiling defaults to off when split.

## Reproduce

The scripts use upstream's example photos under `HY-World-2.0/examples/`, which the port does not redistribute; copy them from [Tencent-Hunyuan/HY-World-2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0). Weights download from Hugging Face (`HF_ENDPOINT` defaults to hf-mirror.com, which is what this host could reach). The host is shared, so check `rocm-smi --showmemuse` and pick idle cards.

```bash
git clone https://github.com/charyang-ai/hy-world-2.0-mac-rocm && cd hy-world-2.0-mac-rocm
sudo bash radeon/install.sh            # venv, torch for ROCm 7.2, port deps, diffusers 0.36.0, WorldMirror weights
bash radeon/fetch_skyseg.sh            # sky mask model
GPU=0 bash radeon/smoke.sh             # doctor + Desk reconstruction on one card
WEIGHTS_DIR=/data/hyworld-weights bash radeon/pano_weights.sh   # panorama weights, 158 GB with the HunyuanImage-3.0 backend
PAIR=0,1 TRIO=0,1,2 QUAD=0,1,2,3 bash radeon/pano_multi.sh      # the panorama table
GPUS=4,5,6,7 bash radeon/recon_multi.sh                         # the reconstruction table
```

A panorama from the command line on three cards, and the web UI with the panorama tab (bind it to localhost and tunnel it on a shared machine):

```bash
cd HY-World-2.0
HIP_VISIBLE_DEVICES=0,1,2 CUDA_VISIBLE_DEVICES=0,1,2 ./scripts/run_panogen.sh /abs/path/photo.jpg --gpus 3 --save /tmp/pano.png
cd .. && HYWORLD_PANO_GPUS=3 HIP_VISIBLE_DEVICES=0,1,2 CUDA_VISIBLE_DEVICES=0,1,2 ./launch.sh --no-browser
```

## Not covered

`gsplat` was not built, so the fly-through video of a reconstruction is unavailable (feed-forward reconstruction does not need it). World generation (WorldStereo video to 3DGS) and the HunyuanImage-3.0 panorama backend were not run.

## Licenses

- Upstream Tencent HY-World 2.0 code, the modifications to it (listed in [`NOTICE`](NOTICE), and marked at the top of the two files changed here), the model weights and any Output, including the panorama images and reconstructions in `results/`: TENCENT HY-WORLD 2.0 COMMUNITY LICENSE AGREEMENT ([`LICENSE`](LICENSE)). Note its Territory clause (not the EU, the UK or South Korea), its Acceptable Use Policy and its rule against using Outputs to improve other AI models.
- Vladimir Talyzin's wrapper code: MIT ([`LICENSE-WRAPPERS`](LICENSE-WRAPPERS)).
- `radeon/`: MIT ([`radeon/LICENSE`](radeon/LICENSE)).

No model weights are redistributed.
