"""BSAI-ComfyUI-SanaVideo25 — NVIDIA SANA-Video 2.5 (16B 音画同步) 的 ComfyUI 本地节点包。

官方只提供 diffusion/ 训练+推理代码，没有 ComfyUI 节点；本包把推理链路
（14.3B 视频塔 + 2.6B 音频流 + LTX-2.5 视频 VAE + MiniMax-H3 音频 VAE）
封装成 BSAI 风格节点，并针对 24GB 消费级显卡加了分块换入/换出与 VAE 分段解码。
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__version__ = "0.1.0"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]