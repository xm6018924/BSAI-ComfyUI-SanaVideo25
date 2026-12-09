"""把 SANA-Video 2.5 的四件套拉到 ComfyUI/models/sana_video25。

国内直连 HuggingFace 不通，默认走 hf-mirror。用法：

    python scripts/download_models.py            # fewstep + 文本编码器 + 两条 VAE（约 45GB）
    python scripts/download_models.py --with-base  # 再加 base 全量模型（+34GB）
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download  # noqa: E402

ROOT = Path(__file__).resolve().parents[3] / "models" / "sana_video25"

REPO = "Efficient-Large-Model/SANA-Video_2.5"
LTX = "Efficient-Large-Model/LTX-2.3-Diffusers"
AUDIO = "MiniMaxAI/MiniMax-H3"


def pull(repo: str, allow: list[str], local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo,
        allow_patterns=allow,
        local_dir=str(local_dir),
        max_workers=4,
        endpoint=os.environ["HF_ENDPOINT"],
        etag_timeout=30,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-base", action="store_true", help="同时下载 34GB 的 base 模型")
    args = ap.parse_args()

    ckpts = ["checkpoints/SANA_Video_2.5_fewstep.safetensors", "config.json", "*.md"]
    if args.with_base:
        ckpts.append("checkpoints/SANA_Video_2.5.safetensors")
    pull(REPO, ckpts, ROOT)

    pull(REPO, ["text_encoder/*"], ROOT)
    pull(LTX, ["vae/*", "model_index.json"], ROOT / "vae" / "LTX-2.5")
    pull(AUDIO, ["audio_vae/*"], ROOT / "audio_vae" / "MiniMax-H3")

    print("\n完成。目录结构应如下：")
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.stat().st_size > 1024 * 1024:
            print(f"  {p.relative_to(ROOT)}  {p.stat().st_size/1024**3:.2f} GB")


if __name__ == "__main__":
    main()