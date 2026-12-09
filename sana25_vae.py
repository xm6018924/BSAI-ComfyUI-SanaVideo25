"""SANA-Video 2.5 的两条解码链：LTX-2.5 视频 VAE、MiniMax-H3 音频 VAE，以及 mp4 封装。

官方在 1344x768 / 5s 下视频解码要 ~19GB、15s 要 ~59GB，所以这里必须分段解码。
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch

_VENDOR = Path(__file__).resolve().parent / "vendor" / "sana_upstream"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _log(msg: str) -> None:
    print(f"[BSAI/SanaVideo25] {msg}", flush=True)


class VideoVAE:
    """LTX-2.5 卷积解码器（Diffusers 格式，权重与 LTX 2.3 VAE 相同）。"""

    def __init__(self, model_path: str, device: torch.device, dtype: str = "bfloat16"):
        from diffusers.models.autoencoders import AutoencoderKLLTX2Video

        dtype_ = _DTYPES.get(dtype, torch.bfloat16)
        config = AutoencoderKLLTX2Video.load_config(model_path, subfolder="vae")
        overrides = {}
        if "upsample_type" not in config and "decoder_upsample_type" in config:
            # 官方 decoder 构造时把该序列反了一次
            overrides["upsample_type"] = tuple(reversed(config["decoder_upsample_type"]))
        _log(f"加载 LTX-2.5 视频 VAE: {model_path}")
        self.vae = (
            AutoencoderKLLTX2Video.from_pretrained(
                model_path, subfolder="vae", torch_dtype=dtype_, **overrides
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.device = device
        self.dtype = dtype_

    def close(self) -> None:
        del self.vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _decode_chunk(self, latent: torch.Tensor) -> torch.Tensor:
        vae = self.vae
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
        z = (latent * std / vae.config.scaling_factor + mean).to(vae.dtype)
        return vae.decode(z, temb=None, return_dict=False)[0]

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, tile_frames: int = 2, overlap: int = 1) -> torch.Tensor:
        """latent (1,128,T,h,w) -> 帧 (T',3,H,W) in [0,1]。

        tile_frames: 一次解码几个 latent 帧（1 个 latent 帧 = 8 个像素帧）。
        overlap: 相邻块重叠的 latent 帧数，解码后丢弃重叠部分避免接缝。
        """
        latent = latent.to(self.device, self.dtype)
        total = latent.shape[2]
        if total <= tile_frames + overlap:
            frames = self._decode_chunk(latent)[0]
            return _to_01(frames)

        pieces = []
        start = 0
        while start < total:
            end = min(start + tile_frames + overlap, total)
            chunk = latent[:, :, start:end]
            frames = self._decode_chunk(chunk)[0]  # (C, T, H, W)
            if pieces:
                # 因果解码：每块输出从起始 latent 的第 0 帧开始，
                # 与上一块重叠 (overlap-1)*8+1 帧，丢掉即无重复
                frames = frames[:, (overlap - 1) * 8 + 1 :]
            pieces.append(frames.float().cpu())
            _log(f"视频 VAE 分段解码 {start + 1}-{end}/{total} latent 帧")
            if end >= total:
                break
            start = end - overlap
        return _to_01(torch.cat(pieces, dim=1))


def _to_01(frames: torch.Tensor) -> torch.Tensor:
    """(C,T,H,W) in [-1,1] -> (T,H,W,C) in [0,1]。"""
    frames = frames.float().add(1).div(2).clamp(0, 1)
    if frames.shape[0] == 3:
        frames = frames.permute(1, 2, 3, 0)
    return frames


class AudioVAE:
    """MiniMax-H3 的 32 kHz 波形 VAE，左右声道各 32 通道，拼成 64 通道 token。"""

    sample_rate = 32000

    def __init__(self, model_path: str, subfolder: str = "audio_vae", device: torch.device = None):
        from diffusion.model.audio_vae import StereoAudioVAE

        _log(f"加载 MiniMax-H3 音频 VAE: {model_path}/{subfolder}")
        self.vae = StereoAudioVAE.from_pretrained(model_path, subfolder=subfolder, device=device or "cpu")

    def close(self) -> None:
        del self.vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, num_samples: int) -> torch.Tensor:
        """(1,T,64) -> (1,2,S) float32。"""
        # 采样结果回来是 CPU 张量，VAE 可能在显卡上，先对齐设备
        dev = self.vae.mean.device
        latents = latents.to(dev)
        waveform = self.vae.decode(latents, num_samples)[0].cpu().float()
        return waveform


def save_mp4(
    path: str,
    frames: torch.Tensor,
    waveform: torch.Tensor,
    fps: int = 24,
    sample_rate: int = 32000,
    crf: int = 18,
) -> str:
    """frames (T,H,W,3) in [0,1] + waveform (2,S) -> H.264 + AAC 的 mp4。"""
    import av

    frames_u8 = (frames.clamp(0, 1) * 255).byte().contiguous()
    height, width = frames_u8.shape[1], frames_u8.shape[2]

    container = av.open(path, mode="w")
    try:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        vstream.options = {"crf": str(crf), "preset": "medium"}

        audio_np = waveform.detach().cpu().numpy()
        if audio_np.ndim == 1:
            audio_np = audio_np[None, :]
        audio_np = np.ascontiguousarray(audio_np.astype(np.float32).T)
        astream = container.add_stream("aac", rate=sample_rate)
        astream.layout = "stereo" if audio_np.shape[1] == 2 else "mono"

        for frame in frames_u8:
            vframe = av.VideoFrame.from_ndarray(frame.numpy(), format="rgb24")
            for packet in vstream.encode(vframe):
                container.mux(packet)

        chunk = 1024
        for i in range(0, audio_np.shape[0], chunk):
            aframe = av.AudioFrame.from_ndarray(
                audio_np[i : i + chunk].T.copy(), format="fltp", layout=astream.layout.name
            )
            aframe.sample_rate = sample_rate
            aframe.pts = i
            for packet in astream.encode(aframe):
                container.mux(packet)

        for packet in vstream.encode():
            container.mux(packet)
        for packet in astream.encode():
            container.mux(packet)
    finally:
        container.close()
    _log(f"已写出 {path}")
    return path