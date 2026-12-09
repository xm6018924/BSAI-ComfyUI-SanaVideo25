# BSAI-ComfyUI-SanaVideo25

**中文** → [README.md](README.md)

ComfyUI custom nodes for NVIDIA **SANA-Video 2.5** (16B, joint audio-video generation in a single forward pass), BSAI edition. Runs end-to-end on a 24GB consumer GPU.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![ComfyUI](https://img.shields.io/badge/ComfyUI-custom--node-green)
![VRAM](https://img.shields.io/badge/VRAM-24GB%20tested-orange)

---

## Why this repo exists

Upstream (NVlabs / Efficient-Large-Model) only ships the `diffusion/` training + inference code — **there are no ComfyUI nodes**. As of 2026-12, no community plugin exists either: ComfyUI core does not support SANA-Video, and `ComfyUI_ExtraModels` only covers the SANA **image** line (Sana / SanaSprint), which is an unrelated model family.

So this is a hand-written port: sparsely vendoring the required upstream inference modules → replacing `mmcv.Registry` with a local registry → dropping the mmcv dependency → wrapping everything into 8 BSAI-style nodes → adding block swapping and tiled VAE decoding for 24GB cards.

## What the model is

One forward pass produces video *and* audio latents: a 14.3B video tower plus a 2.6B audio stream, aligned through layer-wise cross-modal interaction (lip sync, foley, music). Text conditioning concatenates hidden states from layers 6/12/18/24/30/36 of Qwen3-VL-4B-Instruct — 15360 dims × up to 1024 tokens.

| Item | Spec |
| --- | --- |
| Parameters | 16.92B (40 video + 40 audio layers, hybrid linear / softmax attention, `linear×3 + softmax×1` × 10) |
| Output | 1344×768 @24fps, 5 / 10 / 15s, 32kHz stereo |
| Weights | `SANA_Video_2.5.safetensors` 31.5GB (bf16) / `_fewstep` same size |
| Sampling | fewstep 4 · 8 steps; base 30 steps with CFG (≈2.9× slower) |
| Text encoder | Qwen3-VL-4B-Instruct, 8.27GB (two shards) |
| VAE | LTX-2.5 video VAE 1.35GB + MiniMax-H3 audio VAE 0.56GB |
| License | Code Apache-2.0; model weights follow their upstream licenses |

## Nodes

All registered under the `BSAI/SanaVideo25` category. The graph is a straight line:

`Loader → Prompt Builder → Text Encode → AV Sampler → Video Decode / Audio Decode → Save mp4`

| Node | Purpose | Key I/O |
| --- | --- | --- |
| **Loader** | Loads the 16B checkpoint, selects fewstep / base and offload strategy | `ckpt` `mode` `offload` `dtype` → `SANA25_MODEL` |
| **Unload** | Frees the model, text encoder and VAEs, then `empty_cache()` | — |
| **Prompt Builder** | Assembles the official three-section prompt | `description` `soundscape` `music` → `STRING` |
| **Text Encode** | Multi-layer hidden-state concatenation via Qwen3-VL | `prompt` `max_length` `keep_loaded` → `SANA25_COND` |
| **AV Sampler** | Joint denoising; one forward yields both video and audio latents | `duration` `width` `height` `steps` `seed` → `SANA25_LATENT` |
| **Video Decode** | LTX-2.5 VAE with tiled decoding and seam overlap | `tile_frames` `overlap` → `IMAGE` `fps` |
| **Audio Decode** | MiniMax-H3 audio VAE | `subfolder` → `AUDIO` |
| **Save mp4** | Muxes audio + video, renders an inline player on the node | `filename_prefix` `crf` → `video_path` |

`Save mp4` returns `ui.images + animated=(True,)` — the same protocol as ComfyUI core's `SaveVideo` — so the clip is playable right on the node, no digging through the output folder. `filename_prefix` accepts subdirectories such as `video/xxx`; both the written file and the preview carry the subfolder.

## Install

### 1) Clone into custom_nodes

```bash
cd <ComfyUI>/custom_nodes
git clone https://github.com/xm6018924/BSAI-ComfyUI-SanaVideo25.git
```

### 2) Download weights (pick one)

**A. ModelScope direct links + aria2 (recommended; 114–125MB/s measured from mainland China)**

```powershell
cd <ComfyUI>/custom_nodes/BSAI-ComfyUI-SanaVideo25
.\scripts\fetch_direct.ps1              # fewstep set ≈ 42GB
.\scripts\fetch_direct.ps1 -WithBase    # plus the 31.5GB base model, ≈ 73GB total
```

**B. HuggingFace mirror**

```bash
python scripts/download_models.py             # fewstep set ≈ 42GB
python scripts/download_models.py --with-base # adds the base model
```

Neither script hardcodes a drive letter: `fetch_direct.ps1` walks up three levels from `$PSScriptRoot`, `download_models.py` uses `parents[3]`, so the plugin works wherever it is installed. Direct HuggingFace access is unreliable from mainland China (hf-mirror is frequently throttled to ~0.2MB/s) — if it stalls, use option A.

### 3) Weight directory layout (complete manifest)

Dropdowns are populated by scanning `folder_paths.models_dir`, and all defaults are relative strings — no code changes when you move drives, rename folders or switch machines. **The root folder must be named `sana_video25`.** All 19 files are listed below; everything is required except the one marked ○:

```
ComfyUI/models/sana_video25/                                  19 files / 73.26 GB
├── config.json                                                   544 B   upstream model config; not read by these nodes, kept for reference
├── checkpoints/
│   ├── SANA_Video_2.5_fewstep.safetensors                     31.55 GB  *required  4/8-step distilled
│   └── SANA_Video_2.5.safetensors                             31.51 GB  ○optional  base model for 30 steps
├── text_encoder/                                               8.28 GB  *required  Qwen3-VL-4B-Instruct
│   ├── model-00001-of-00002.safetensors                        4.63 GB
│   ├── model-00002-of-00002.safetensors                        3.64 GB
│   ├── model.safetensors.index.json                            64.7 KB  key index for the two shards
│   ├── tokenizer.json                                          7.03 MB
│   ├── vocab.json                                              2.78 MB
│   ├── merges.txt                                              1.67 MB
│   ├── tokenizer_config.json                                   10.9 KB
│   ├── chat_template.json                                       5.5 KB
│   ├── generation_config.json                                    269 B
│   ├── preprocessor_config.json                                  390 B
│   └── video_preprocessor_config.json                            385 B  missing either preprocessor makes Text Encode raise FileNotFoundError
├── vae/LTX-2.5/vae/                                            1.35 GB  *required  video VAE
│   ├── diffusion_pytorch_model.safetensors                      1.35 GB
│   └── config.json                                              1.5 KB
└── audio_vae/MiniMax-H3/audio_vae/                             0.56 GB  *required  audio VAE
    ├── diffusion_pytorch_model.safetensors                      0.56 GB
    └── config.json                                              2.3 KB
```

Two install sizes:

| Setup | Contents | Size | Files |
| --- | --- | --- | --- |
| Minimum working set | fewstep + text encoder + both VAEs | **41.75 GB** | 18 |
| Full | adds the base checkpoint (30-step quality runs) | **73.26 GB** | 19 |

Where each folder comes from, if you prefer downloading by hand:

| Local path | HuggingFace repo | Sub-path pulled |
| --- | --- | --- |
| `config.json`, `checkpoints/`, `text_encoder/` | `Efficient-Large-Model/SANA-Video_2.5` | `config.json`, `checkpoints/*`, `text_encoder/*` |
| `vae/LTX-2.5/` | `Efficient-Large-Model/LTX-2.3-Diffusers` | `vae/*` |
| `audio_vae/MiniMax-H3/` | `MiniMaxAI/MiniMax-H3` (**on ModelScope it is `MiniMax/MiniMax-H3`** — dropping the `AI` yields a 404) | `audio_vae/*` |

ModelScope direct-link format: `https://www.modelscope.cn/models/<repo>/resolve/master/<path>`. `scripts/fetch_direct.ps1` already hardcodes these links (add `-WithBase` for the base checkpoint) and `scripts/download_models.py` uses HF `allow_patterns`; both resume, so re-running never re-downloads finished files.

### 4) Restart ComfyUI

The nodes show up under `BSAI/SanaVideo25`. **Any edit to a `.py` file requires a full restart** — hot reload does not re-import this package.

### 5) Self-check (optional but recommended)

```bash
python scripts/check_setup.py          # infers the ComfyUI root when installed in custom_nodes
```

It prints dependency versions, the size of all 7 weight files, the I/O signature of all 8 nodes and the resolved relative paths — anything missing is listed explicitly.

## Three example workflows

Drop any of these from `example_workflows/` into ComfyUI:

| File | Settings | Measured | Purpose |
| --- | --- | --- | --- |
| `BSAI_SanaVideo25_T2AV_FewStep_Fast.json` | 3s · 640×384 · 4 steps · 256 tokens | ≈ 2 min | **Start here** to validate the pipeline |
| `BSAI_SanaVideo25_T2AV_FewStep.json` | 5s · 1344×768 · 8 steps · 1024 tokens | ≈ 10 min | Everyday production |
| `BSAI_SanaVideo25_T2AV_Base30.json` | 5s · 1344×768 · base 30 steps (CFG×2) | ≈ 1 hour | Only when quality matters |

Reference timings (RTX 5090 Laptop 24GB / torch 2.11 cu130 / sm_120): 10s · 1344×768 takes **5m15s at 8 steps, 2m15s at 4 steps**, plus ~30s of tiled VAE decoding. At the same seed, 8 steps is visibly sharper than 4 (edges, fabric texture, neon lettering), while 4 steps looks soft and hands tend to smear — so 4 steps is for drafts only.

## Killing ghosting on base 30 steps (new in v0.1.1)

The upstream base preset is `video_cfg=6.0`, `video_cfg_rescale=0.7`, `eta=0.6`. On a 24GB card at 30 steps this readily produces **structural ghosting**: one hand growing two drumsticks, stick bodies blurring into mush, an orange smear over the whole hand — present from frame 0 all the way to the end. It is not a VAE tiling seam (a seam flickers for a single frame); it is CFG over-guidance in latent space, and it reproduces across seeds.

So the sampler exposes the three knobs:

| Parameter | Default | Effect |
| --- | --- | --- |
| `cfg_video` | 6.0 | Video CFG strength. Dropping to 3.5–4.5 is the single most effective anti-ghosting move |
| `cfg_rescale` | 0.7 | CFG rescale factor. Raise to 1.0 at low CFG to keep contrast and detail |
| `eta` | 0.6 | Per-step re-noise ratio. Lowering it (0.1–0.2) visibly reduces soft/smeared motion edges |

A/B at identical prompt, seed, 640×384 / 2s / 30 steps:

| Setting | Hands |
| --- | --- |
| Upstream `6.0 / 0.7 / 0.6` | Two forked sticks in the left hand, soft and smeared |
| Anti-ghost `4.0 / 1.0 / 0.15` | One crisp stick per hand, sharp mallet heads, stable at frames 0/16/32 |

`example_workflows/BSAI_SanaVideo25_T2AV_Base30.json` already ships with `4.0 / 1.0 / 0.15`. For an exact upstream reproduction set them back to `6.0 / 0.7 / 0.6`; a middle ground is `5.0 / 0.9 / 0.3`.

## Three-section prompt format

Filling only the first section is equivalent to the upstream "fast" mode:

```
integrated_multimodal_description: [Shot 1] Live-action, cinematic, ... (visuals, action, camera, dialogue inside <d>[English] ...</d>)
overall_soundscape: ... (ambience, action sounds, object sounds)
non_diegetic_music: ... (score; write N/A if none)
```

Wrap dialogue in `<d>[English] ...</d>`: the model aligns lip motion to English phonemes, so Chinese dialogue comes out with an English accent. That is the training distribution, not a bug in these nodes.

## VRAM strategy

Upstream figures (1344×768): 45GB for 5s in full bf16, 119GB for 15s, and 19–59GB just for video VAE decoding. On 24GB you must save memory on both fronts:

- **16B block swapping**: `offload=block_swap` keeps the 40 block groups in system RAM, moves them to CUDA layer by layer, then moves them back. Steady-state VRAM is about 2–3GB. It also works on a 24GB card that holds the whole model, just slower.
- **Tiled VAE decoding**: `tile_frames=2` decodes 2 latent frames (16 pixel frames) at a time with 1 frame of overlap to hide seams.

Additionally, the text encoder and the main model are never resident together (`keep_loaded=false` frees the encoder right after encoding), and the video VAE is unloaded before audio decoding.

**Tier hand-off (fixed in v0.1.1)**: base and fewstep are two full weight sets. Earlier builds kept both sets' non-block parameters resident after a tier switch (the log showed fewstep reporting "56 resident tensors / 1.2 GB", i.e. doubled), which was harmless for short clips but OOM-killed a 10s · 1344×768 job. Now only one set may sit on the GPU: loading a new tier calls `park()` on the previous one (log line: "已让位：N 个张量回内存，当前显存占用 X GB"), the switched run produces bit-identical output to a clean single-tier run, and VRAM drops back to 0.6GB.

Measured peak: **6.5GB VRAM** for a single 1344×768 / 5s forward pass. Loading 2506 tensors takes 3s; safetensors is mmap-backed, so process RSS is only ~1.4GB — the 31GB checkpoint is never copied into RAM.

## Parameter cheatsheet

| Node | Parameter | Recommendation |
| --- | --- | --- |
| Loader | `mode` | `auto` (picks fewstep if the filename says so); switch to `base` for quality |
| Loader | `offload` | `block_swap` on 24GB; `full` needs 48GB+ |
| Text Encode | `max_length` | 256 for drafts, 1024 for final (max 1024) |
| Text Encode | `keep_loaded` | Only for back-to-back runs; unloading is cheaper for a single clip |
| AV Sampler | `steps` | `0` = auto (8 for fewstep, 30 for base). fewstep only supports 4 or 8 — other values are clamped automatically without error |
| AV Sampler | `cfg_video` | base only. Default 6.0 (upstream); drop to 4.0 if you see ghosting |
| AV Sampler | `cfg_rescale` | Default 0.7; use 1.0 together with low CFG |
| AV Sampler | `eta` | Default 0.6; drop to 0.15 when hands or motion smear |
| Video Decode | `tile_frames` | 2 on 24GB; 0 = whole clip at once (needs 40GB+) |
| Save mp4 | `crf` | 18 default; 20 shrinks the file ~30% with no visible difference |

## Known limitations

- `offload=full` OOMs on 24GB (45GB of weights); it is meant for 48GB+ cards.
- base with 30 steps and CFG means 60 forward passes — about an hour for 5s at 1344×768. Reserve it for final renders.
- **fewstep only supports 4 or 8 steps**: other values do not error; they are clamped (≤6 → 4, otherwise 8) and logged. For higher quality you must switch to the base model.
- Cost per step is not linear in resolution: 640×384 runs at 14s/step while 1344×768/5s has ~10× the tokens and takes 60s/step. Do not extrapolate from small sizes.
- Tiled decoding hides seams with 1 frame of overlap; extreme motion can still produce a single-frame jump at a tile boundary.
- On Windows `.pin_memory()` is effectively a no-op for small tensors and block swapping is already PCIe-bound, so no pinned-memory optimization for now.
- Audio latent length is tied to `duration` (`duration*40` frames); changing duration requires re-sampling, not zero-padding.

## Repository layout

```
BSAI-ComfyUI-SanaVideo25/
├── __init__.py                 # exports the 8 nodes
├── nodes.py                    # node definitions, relative path resolution
├── sana25_runtime.py           # engine: loading / block swap / sampling / step clamping
├── sana25_vae.py               # tiled video VAE, audio VAE, mp4 muxing
├── sana25_prompt.py            # three-section prompt assembly
├── vendor/sana_upstream/       # upstream inference code (sparse vendor, de-mmcv'd)
├── scripts/
│   ├── fetch_direct.ps1        # ModelScope direct links + aria2
│   └── download_models.py      # HuggingFace mirror snapshot_download
├── example_workflows/          # three ready-to-run workflows
└── docs/DESIGN.md              # port design notes
```

## Credits and license

- Model and upstream code: [Efficient-Large-Model/SANA-Video_2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5), [NVlabs/Sana](https://github.com/NVlabs/Sana) (Apache-2.0)
- Video VAE: [LTX-2.5](https://huggingface.co/Efficient-Large-Model/LTX-2.3-Diffusers)
- Audio VAE: [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- Text encoder: Qwen3-VL-4B-Instruct

This repository's code is Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). `vendor/sana_upstream/` is a sparse copy of upstream code, copyright NVIDIA and the original authors, also Apache-2.0. Model weights are not included; downloading and commercial use are governed by each upstream license.