"""提示词：SANA-Video 2.5 要求三段式结构（描述 / 环境声 / 配乐）。"""

from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PLUGIN_DIR / "vendor" / "sana_upstream"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))


def build_prompt(description: str, soundscape: str = "", music: str = "") -> str:
    """把三个输入框拼成官方要求的结构化提示词。

    只填描述时等价于官方的 fast 模式（纯文本进描述段）。
    """
    from diffusion.utils.av_prompt import format_av_prompt

    fields = {"integrated_multimodal_description": description}
    if soundscape and soundscape.strip():
        fields["overall_soundscape"] = soundscape
    if music and music.strip():
        fields["non_diegetic_music"] = music
    return format_av_prompt(fields)


def is_structured(prompt: str) -> bool:
    from diffusion.utils.av_prompt import parse_av_prompt

    return parse_av_prompt(prompt) is not None


def rewrite_system_prompt() -> str:
    from diffusion.utils.av_prompt import REWRITE_SYSTEM_PROMPT

    return REWRITE_SYSTEM_PROMPT