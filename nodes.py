"""ComfyUI 节点：SANA-Video 2.5 本地推理。"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import torch

from .sana25_prompt import build_prompt, is_structured
from .sana25_runtime import SanaVideo25Engine, fewstep_steps
from .sana25_vae import AudioVAE, VideoVAE, save_mp4

CATEGORY = "BSAI/SanaVideo25"

try:  # 在 ComfyUI 进程里可用；单独 import 时降级
    import folder_paths
    from comfy.utils import ProgressBar
except Exception:  # pragma: no cover
    folder_paths = None
    ProgressBar = None

SANA_DIR = "sana_video25"


def _sana_root() -> Path:
    if folder_paths is not None:
        return Path(folder_paths.models_dir) / SANA_DIR
    return Path.cwd() / "models" / SANA_DIR


def _list_files(sub: str, exts: tuple[str, ...]) -> list[str]:
    root = _sana_root() / sub
    if not root.exists():
        return []
    out = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            out.append(str(path.relative_to(_sana_root())).replace("\\", "/"))
    return out


def _resolve(sub: str, value: str) -> str:
    """路径一律相对 ComfyUI/models/sana_video25 解析；绝对路径原样返回（兼容外部挂载）。"""
    if not value:
        return ""
    p = Path(value)
    if p.is_absolute():
        return str(p)
    parts = list(p.parts)
    # 兼容手写成 models/sana_video25/... 或 sana_video25/... 的老值
    if len(parts) > 1 and parts[0] == "models" and parts[1] == SANA_DIR:
        parts = parts[2:]
    elif parts and parts[0] == SANA_DIR:
        parts = parts[1:]
    return str(_sana_root().joinpath(*parts))


def _fallback_ckpts() -> list[str]:
    """没有按推荐目录摆放时，去 models/diffusion_models 里找。"""
    if folder_paths is None:
        return []
    try:
        return [
            n for n in folder_paths.get_filename_list("diffusion_models")
            if "sana" in n.lower() and "video" in n.lower()
        ]
    except Exception:
        return []


# --------------------------------------------------------------------- 模型加载


class BSAISanaVideo25Loader:
    @classmethod
    def INPUT_TYPES(cls):
        ckpts = _list_files("checkpoints", (".safetensors",)) or _fallback_ckpts()
        return {
            "required": {
                "ckpt": (ckpts or ["把 SANA_Video_2.5_fewstep.safetensors 放到 models/sana_video25/checkpoints"],),
                "mode": (["auto", "fewstep", "base"], {"default": "auto"}),
                "offload": (["block_swap", "full"], {"default": "block_swap"}),
                "dtype": (["bfloat16", "float32"], {"default": "bfloat16"}),
            }
        }

    RETURN_TYPES = ("SANA25_MODEL",)
    RETURN_NAMES = ("sana25",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, ckpt, mode, offload, dtype):
        path = _resolve("checkpoints", ckpt)
        if not os.path.exists(path):
            # 允许 ckpt 直接是 diffusion_models 里的文件名
            if folder_paths is not None:
                alt = folder_paths.get_full_path("diffusion_models", ckpt)
                if alt and os.path.exists(alt):
                    path = alt
        fewstep = mode == "fewstep" or (mode == "auto" and "fewstep" in os.path.basename(path).lower())
        engine = SanaVideo25Engine.get(path, fewstep, offload, dtype)
        engine.ensure_model()
        return (engine,)


class BSAISanaVideo25Unload:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self):
        SanaVideo25Engine.unload_all()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[BSAI/SanaVideo25] 已释放 16B 权重与文本编码器")
        return {}


# --------------------------------------------------------------------- 文本编码


_TEXT_CACHE: dict[str, object] = {}


class BSAISanaVideo25TextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        encoders = _list_files("text_encoder", (".safetensors", ".json", ".txt"))
        hints = sorted({str(Path(p).parts[0]) for p in encoders}) if encoders else []
        return {
            "required": {
                "sana25": ("SANA25_MODEL",),
                "text_encoder_dir": (hints or ["text_encoder"], {
                    "tooltip": "Qwen3-VL-4B-Instruct 的 HF 目录（含 config.json）",
                }),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "max_length": ("INT", {"default": 1024, "min": 64, "max": 1024, "step": 64}),
                "keep_loaded": ("BOOLEAN", {"default": False,
                                            "tooltip": "常驻可省一次 8GB 装载；显存紧就关掉"}),
            }
        }

    RETURN_TYPES = ("SANA25_COND",)
    RETURN_NAMES = ("cond",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY

    def encode(self, sana25, text_encoder_dir, prompt, max_length, keep_loaded):
        engine: SanaVideo25Engine = sana25
        if not prompt.strip():
            raise ValueError("提示词为空")
        path = _resolve("text_encoder", text_encoder_dir)
        if not os.path.exists(os.path.join(path, "config.json")):
            raise FileNotFoundError(f"找不到 Qwen3-VL 文本编码器目录: {path}")

        text, mask = engine.encode_text(prompt, path, max_length)
        null_text = null_mask = None
        if not engine.fewstep:
            null_text, null_mask = engine.encode_empty(path, max_length)
        else:
            # fewstep 不做 CFG，空特征只为对上游签名
            null_text, null_mask = text, mask

        if not keep_loaded:
            engine.release_text_encoder()

        return ({"text": text, "mask": mask, "null_text": null_text, "null_mask": null_mask, "prompt": prompt},)


class BSAISanaVideo25PromptBuilder:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "description": ("STRING", {"multiline": True, "default": "[Shot 1] Live-action, cinematic, "}),
                "soundscape": ("STRING", {"multiline": True, "default": ""}),
                "music": ("STRING", {"multiline": True, "default": "N/A"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, description, soundscape, music):
        return (build_prompt(description, soundscape, music),)


# --------------------------------------------------------------------- 采样


class BSAISanaVideo25Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sana25": ("SANA25_MODEL",),
                "cond": ("SANA25_COND",),
                "duration": ([5, 10, 15], {"default": 5}),
                "width": ("INT", {"default": 1344, "min": 256, "max": 1344, "step": 32}),
                "height": ("INT", {"default": 768, "min": 256, "max": 768, "step": 32}),
                "fps": (["24"], {"default": "24"}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 40,
                                  "tooltip": "0=自动（fewstep 走 8 步，base 走 30 步）。fewstep 只支持 4/8 步，填其它值会自动夹取（<=6 当 4 步，其余当 8 步），不会报错"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**31 - 1}),
                "cfg_video": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.1,
                                        "tooltip": "base 档主 CFG，官方 6.0。鼓槌/手指出现重影、双影就降到 3.5~4.5；fewstep 不读这个值"}),
                "cfg_rescale": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "CFG 方差重标定，官方 0.7。提到 1.0 = 关掉重标定，低 CFG 出片对比更实"}),
                "eta": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "每步重加噪强度，官方 0.6。细长物体发虚发软就降到 0.1~0.2，0 为完全确定性"}),
            }
        }

    RETURN_TYPES = ("SANA25_LATENT",)
    RETURN_NAMES = ("latents",)
    FUNCTION = "sample"
    CATEGORY = CATEGORY

    def sample(self, sana25, cond, duration, width, height, fps, steps, seed,
               cfg_video=6.0, cfg_rescale=0.7, eta=0.6):
        engine: SanaVideo25Engine = sana25
        # fewstep 只认 4/8，先夹取，进度条按真实前向次数走，避免填 16 就报错
        n_steps = fewstep_steps(steps) if engine.fewstep else int(steps or 30)
        expected = n_steps if engine.fewstep else n_steps * 2
        bar = ProgressBar(expected) if ProgressBar else None

        video, audio = engine.sample(
            cond["text"], cond["mask"], cond["null_text"], cond["null_mask"],
            duration=int(duration), height=int(height), width=int(width), fps=int(fps),
            steps=n_steps, seed=int(seed),
            cfg_video=float(cfg_video), cfg_rescale=float(cfg_rescale), eta=float(eta),
            progress=(bar.update if bar is not None else None),
        )
        return ({"video": video, "audio": audio, "fps": int(fps),
                 "duration": int(duration), "prompt": cond.get("prompt", "")},)


# --------------------------------------------------------------------- 解码


class BSAISanaVideo25DecodeVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latents": ("SANA25_LATENT",),
                "vae_dir": ("STRING", {"default": "vae/LTX-2.5",
                                       "tooltip": "相对 models/sana_video25 的目录"}),
                "tile_frames": ("INT", {"default": 2, "min": 0, "max": 16,
                                        "tooltip": "0=整段解码（>40GB 显存），1 latent 帧=8 像素帧"}),
                "overlap": ("INT", {"default": 1, "min": 0, "max": 4}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("frames", "fps")
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, latents, vae_dir, tile_frames, overlap):
        path = _resolve("vae", vae_dir)
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到 LTX-2.5 VAE 目录: {path}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vae = VideoVAE(path, device, "bfloat16")
        try:
            frames = vae.decode(latents["video"], tile_frames=tile_frames or latents["video"].shape[2],
                                overlap=overlap)
        finally:
            vae.close()
        return (frames, latents["fps"])


class BSAISanaVideo25DecodeAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latents": ("SANA25_LATENT",),
                "audio_vae_dir": ("STRING", {"default": "audio_vae/MiniMax-H3",
                                              "tooltip": "相对 models/sana_video25 的目录"}),
                "subfolder": ("STRING", {"default": "audio_vae"}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "decode"
    CATEGORY = CATEGORY

    def decode(self, latents, audio_vae_dir, subfolder):
        path = _resolve("audio_vae", audio_vae_dir)
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到 MiniMax-H3 音频 VAE 目录: {path}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vae = AudioVAE(path, subfolder=subfolder, device=device)
        try:
            waveform = vae.decode(latents["audio"], latents["duration"] * vae.sample_rate)
        finally:
            vae.close()
        return ({"waveform": waveform[None], "sample_rate": vae.sample_rate},)


class BSAISanaVideo25SaveAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "audio": ("AUDIO",),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
                "filename_prefix": ("STRING", {"default": "BSAI_SanaVideo25"}),
                "crf": ("INT", {"default": 18, "min": 8, "max": 32}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "save"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def save(self, frames, audio, fps, filename_prefix, crf):
        # 目录一律取自 ComfyUI 的 output 设置，支持 filename_prefix 里带子目录
        height, width = int(frames.shape[1]), int(frames.shape[2])
        if folder_paths is not None:
            full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix, folder_paths.get_output_directory(), width, height
            )
        else:  # 脱离 ComfyUI 单独调用时退回 cwd/output
            full_output_folder = str(Path.cwd() / "output")
            os.makedirs(full_output_folder, exist_ok=True)
            filename = Path(filename_prefix).name or "BSAI_SanaVideo25"
            counter, subfolder = 1, ""
        file = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(full_output_folder, file)

        waveform = audio["waveform"][0] if audio["waveform"].ndim == 3 else audio["waveform"]
        save_mp4(path, frames, waveform, fps=fps, sample_rate=audio["sample_rate"], crf=crf)

        # 关键：ui.images + animated=True 才会在节点上渲染视频播放器（与核心 SaveVideo 同协议）
        return {
            "ui": {
                "images": [{"filename": file, "subfolder": subfolder, "type": "output"}],
                "animated": (True,),
            },
            "result": (path,),
        }


NODE_CLASS_MAPPINGS = {
    "BSAISanaVideo25Loader": BSAISanaVideo25Loader,
    "BSAISanaVideo25Unload": BSAISanaVideo25Unload,
    "BSAISanaVideo25PromptBuilder": BSAISanaVideo25PromptBuilder,
    "BSAISanaVideo25TextEncode": BSAISanaVideo25TextEncode,
    "BSAISanaVideo25Sampler": BSAISanaVideo25Sampler,
    "BSAISanaVideo25DecodeVideo": BSAISanaVideo25DecodeVideo,
    "BSAISanaVideo25DecodeAudio": BSAISanaVideo25DecodeAudio,
    "BSAISanaVideo25SaveAV": BSAISanaVideo25SaveAV,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAISanaVideo25Loader": "BSAI SANA-Video 2.5 模型加载",
    "BSAISanaVideo25Unload": "BSAI SANA-Video 2.5 卸载显存",
    "BSAISanaVideo25PromptBuilder": "BSAI SANA-Video 2.5 提示词构建",
    "BSAISanaVideo25TextEncode": "BSAI SANA-Video 2.5 文本编码",
    "BSAISanaVideo25Sampler": "BSAI SANA-Video 2.5 音画采样",
    "BSAISanaVideo25DecodeVideo": "BSAI SANA-Video 2.5 视频解码",
    "BSAISanaVideo25DecodeAudio": "BSAI SANA-Video 2.5 音频解码",
    "BSAISanaVideo25SaveAV": "BSAI SANA-Video 2.5 存 mp4",
}