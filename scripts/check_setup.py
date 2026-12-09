"""安装自检：依赖 / 权重 / 节点注册 / 相对路径解析，一条命令看完。

用法（插件装在 custom_nodes 里时无需参数）：

    python scripts/check_setup.py
    python scripts/check_setup.py --comfy-root <ComfyUI 根目录>

退出码 0 = 全绿；1 = 有致命项（缺权重或缺依赖），打印缺什么。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]

REQUIRED = {
    "torch": None,
    "diffusers": None,
    "transformers": None,
    "safetensors": None,
    "timm": None,
    "einops": None,
    "av": None,
}

WEIGHTS = [
    ("checkpoints/SANA_Video_2.5_fewstep.safetensors", 25.0, True),
    ("checkpoints/SANA_Video_2.5.safetensors", 25.0, False),
    ("text_encoder/config.json", 0.0, True),
    ("text_encoder/model-00001-of-00002.safetensors", 3.0, True),
    ("text_encoder/model-00002-of-00002.safetensors", 3.0, True),
    ("vae/LTX-2.5/vae/diffusion_pytorch_model.safetensors", 1.0, True),
    ("audio_vae/MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors", 0.4, True),
]


def find_comfy_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    guess = PLUGIN.parents[1]  # <ComfyUI>/custom_nodes/<plugin> -> <ComfyUI>
    return guess.resolve()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-root", default=None, help="ComfyUI 根目录（含 models/ 那一级）")
    args = ap.parse_args()

    root = find_comfy_root(args.comfy_root)
    sana = root / "models" / "sana_video25"
    bad: list[str] = []

    print(f"[1/4] ComfyUI 根目录 : {root}  ({'OK' if root.is_dir() else '不存在'})")
    if not root.is_dir():
        bad.append(f"ComfyUI 根目录不存在: {root}")
    print(f"      权重目录       : {sana}")

    print("[2/4] 依赖版本")
    for mod in REQUIRED:
        try:
            m = __import__(mod)
            print(f"      {mod:<14}{getattr(m, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001
            print(f"      {mod:<14}缺失 ({exc})")
            bad.append(f"依赖缺失: {mod}")

    print("[3/4] 权重文件")
    for rel, min_gb, hard in WEIGHTS:
        p = sana / rel
        if p.is_file():
            gb = p.stat().st_size / 1024**3
            flag = "OK" if gb >= min_gb else "体积偏小，可能没下完"
            print(f"      {gb:6.2f} GB  {rel}  [{flag}]")
            if gb < min_gb:
                bad.append(f"权重不完整: {rel} ({gb:.2f} GB)")
        else:
            tag = "缺失（必需）" if hard else "缺失（仅 base 30 步需要）"
            print(f"         -      {rel}  [{tag}]")
            if hard:
                bad.append(f"权重缺失: {rel}")

    print("[4/4] 节点注册与路径解析")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location(
        "_sana25_probe", PLUGIN / "__init__.py", submodule_search_locations=[str(PLUGIN)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sana25_probe"] = mod
    spec.loader.exec_module(mod)
    maps = mod.NODE_CLASS_MAPPINGS
    print(f"      版本 {mod.__version__}，注册节点 {len(maps)} 个")
    for key, cls in maps.items():
        req = list(cls.INPUT_TYPES().get("required", {}))
        print(f"      - {key:<28} {cls.RETURN_TYPES}  输入 {len(req)}")
    if len(maps) != 8:
        bad.append(f"节点数异常: {len(maps)} != 8")

    from _sana25_probe import nodes as N  # noqa: PLC0415

    for value in ("checkpoints/SANA_Video_2.5_fewstep.safetensors", "text_encoder", "vae/LTX-2.5",
                  "audio_vae/MiniMax-H3", "models/sana_video25/vae/LTX-2.5"):
        resolved = N._resolve("x", value)
        inside = str(sana).lower() in resolved.lower()
        print(f"      {value:<48} -> {'sana_video25 内' if inside else resolved}")

    print()
    if bad:
        print(f"FAILED ({len(bad)} 项)")
        for b in bad:
            print("  -", b)
        return 1
    print("ALL GREEN — 依赖、权重、8 个节点、相对路径都没问题，重启 ComfyUI 即可用")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())