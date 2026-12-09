"""SANA-Video 2.5 推理运行时：权重装载、分块换入、双流采样、文本编码。

只做推理。训练相关代码（FSDP、LoRA、数据管线）没有进 vendor，减少依赖面。
"""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent
VENDOR_DIR = PLUGIN_DIR / "vendor" / "sana_upstream"


def _ensure_vendor_on_path() -> None:
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


_ensure_vendor_on_path()

import torch  # noqa: E402  (vendor path must be set first)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _log(msg: str) -> None:
    print(f"[BSAI/SanaVideo25] {msg}", flush=True)


def fewstep_steps(steps) -> int:
    """fewstep 只认 4 / 8 步；其它值就近夹取并提示，绝不因此中断任务。

    <=6 当 4 步，其余当 8 步（8 是官方默认档）。
    """
    try:
        n = int(steps) if steps else 8
    except (TypeError, ValueError):
        n = 8
    clamped = 4 if n <= 6 else 8
    if n not in (4, 8):
        _log(f"fewstep 只支持 4/8 步，已把 {n} 步自动夹到 {clamped} 步")
    return clamped


# --------------------------------------------------------------------------- offload

_BLOCK_PATCH_FLAG = "_bsai_block_swap"
# 这两组参数留在内存里，靠 _layer 换入；显存常驻的只有 embedding / 时间步 / 收尾层
_BLOCK_PREFIXES = ("video.blocks.", "audio.blocks.")


def _install_block_swap(model, device: torch.device) -> None:
    """让 40 组 (视频块, 音频块) 按需进出显存。

    官方 forward 是自写的逐层循环（SanaVideo25Model._layer），accelerate 的
    hook 挂不上，所以这里直接包一层：进层前 .to(cuda)，出层后 .to(cpu)。
    """
    if getattr(model, _BLOCK_PATCH_FLAG, False):
        return

    from diffusion.model.nets.sana_video25 import SanaVideo25Model

    # 类级只打一次补丁：base 与 fewstep 两套权重共用同一个 _layer。
    # 重复包会把 swapped 套在 swapped 里，同一层被搬两次、清理两次，
    # 异步回搬时会撞出 cudaErrorAlreadyMapped。
    if getattr(SanaVideo25Model, _BLOCK_PATCH_FLAG, False):
        setattr(model, _BLOCK_PATCH_FLAG, True)
        return

    # _layer 在类里是 @staticmethod，属性访问会被解包成普通函数，
    # 必须从 __dict__ 里取原始 descriptor 才能拿到 __func__
    raw = SanaVideo25Model.__dict__.get("_layer")
    original = raw.__func__ if isinstance(raw, staticmethod) else getattr(SanaVideo25Model, "_layer")

    def swapped(attn_res, block, audio_block, *args, **kwargs):
        block.to(device, non_blocking=True)
        audio_block.to(device, non_blocking=True)
        try:
            return original(attn_res, block, audio_block, *args, **kwargs)
        finally:
            # 出层回搬失败多数是显存已经被吃干净（长时长 + 高分辨率）。
            # 这里绝不能让清理异常盖掉真正的报错，否则日志里只剩一句看不懂的
            # CUDA error；先清缓存再走一次，仍失败就记一笔继续（异常会由上层抛出）。
            try:
                # 回搬必须同步完成：non_blocking 的 CPU 拷贝会占着 staging buffer，
                # 大块（每层约 0.8GB）叠十几层就把显存和 pinned 池一起吃掉
                block.to("cpu")
                audio_block.to("cpu")
            except Exception as exc:  # noqa: BLE001
                _log(f"出层回搬失败（{type(exc).__name__}: {str(exc)[:60]}），清缓存后重试一次")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    block.to("cpu")
                    audio_block.to("cpu")
                except Exception as exc2:  # noqa: BLE001
                    _log(f"仍失败，该层留在显存: {type(exc2).__name__}")

    SanaVideo25Model._layer = staticmethod(swapped)
    setattr(SanaVideo25Model, _BLOCK_PATCH_FLAG, True)
    setattr(model, _BLOCK_PATCH_FLAG, True)
    _log("block_swap 已启用（40 组层按需进出显存）")


# --------------------------------------------------------------------------- engine


class SanaVideo25Engine:
    """一个进程内只保留一份 16B 权重，但可以同时缓存「base」和「fewstep」两套。

    两套权重都常驻内存时，谁在算谁上显存：切档时把上一套的非 block 张量退回内存
    （``park()``），否则 24GB 卡上 10s/1344×768 这种大活会因为多占几百兆直接 OOM。
    """

    _cache: dict[str, "SanaVideo25Engine"] = {}
    _active: "SanaVideo25Engine | None" = None

    def __init__(self, ckpt_path: str, fewstep: bool, offload: str, dtype: str = "bfloat16"):
        self.ckpt_path = ckpt_path
        self.fewstep = bool(fewstep)
        self.offload = offload
        self.dtype = _DTYPES.get(dtype, torch.bfloat16)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._text_encoder = None
        self._text_encoder_path = None

    # ---- 生命周期
    @classmethod
    def get(cls, ckpt_path: str, fewstep: bool, offload: str, dtype: str = "bfloat16") -> "SanaVideo25Engine":
        key = f"{ckpt_path}|{int(fewstep)}|{offload}|{dtype}"
        engine = cls._cache.get(key)
        if engine is None:
            engine = cls(ckpt_path, fewstep, offload, dtype)
            cls._cache[key] = engine
        return engine

    @classmethod
    def unload_all(cls) -> None:
        for engine in list(cls._cache.values()):
            engine.close()
        cls._cache.clear()

    def close(self) -> None:
        self.release_text_encoder()
        if self.model is not None:
            self.model.to("cpu")
            del self.model
            self.model = None
        if SanaVideo25Engine._active is self:
            SanaVideo25Engine._active = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def park(self) -> None:
        """把这一套退回内存，给另一套让出显存（权重不重新读盘）。"""
        if self.model is None:
            return
        self.release_text_encoder()
        moved = 0
        for name, param in self.model.named_parameters():
            if name.startswith(_BLOCK_PREFIXES):
                continue
            if param.device.type != "cpu":
                param.data = param.data.to("cpu")
                moved += 1
        for name, buf in list(self.model.named_buffers()):
            if name.startswith(_BLOCK_PREFIXES) or buf.device.type == "cpu":
                continue
            parts = name.split(".")
            parent = self.model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            parent._buffers[parts[-1]] = buf.to("cpu")
        if SanaVideo25Engine._active is self:
            SanaVideo25Engine._active = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log(f"已让位：{moved} 个张量回内存，当前显存占用 {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    def _activate(self) -> None:
        """确保当前这套在显存里、其它套已让位。"""
        prev = SanaVideo25Engine._active
        if prev is self:
            return
        if prev is not None:
            prev.park()
        self._place(self.model)
        SanaVideo25Engine._active = self

    # ---- 权重
    def ensure_model(self):
        if self.model is not None:
            self._activate()
            return self.model

        from accelerate import init_empty_weights
        from safetensors import safe_open

        from diffusion.model.nets.sana_video25 import SanaVideo25, enable_fewstep

        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"SANA-Video 2.5 权重不存在: {self.ckpt_path}")

        _log(f"构建 16.92B 骨架（meta）: fewstep={self.fewstep}")
        with init_empty_weights():
            model = SanaVideo25()
        if self.fewstep:
            enable_fewstep(model)

        _log(f"装载权重 {self.ckpt_path}")
        with safe_open(self.ckpt_path, framework="pt", device="cpu") as f:
            file_keys = set(f.keys())
            expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
            missing = expected - file_keys
            unexpected = file_keys - expected
            if missing:
                raise RuntimeError(f"权重缺键 {len(missing)} 个，例如 {sorted(missing)[:3]}")
            if unexpected:
                _log(f"忽略多余键 {len(unexpected)} 个，例如 {sorted(unexpected)[:3]}")
            # meta 参数不能直接 .data = tensor（新版 torch 会报 incompatible tensor type），
            # 必须走 load_state_dict(assign=True) 才能把 meta 换成实体张量
            state = {name: f.get_tensor(name) for name in expected}

        if self.dtype != torch.bfloat16:
            state = {k: v.to(self.dtype) for k, v in state.items()}
        model.load_state_dict(state, strict=True, assign=True)
        del state
        _log(f"权重装载完成: {len(expected)} 个张量, dtype={self.dtype}")

        prev = SanaVideo25Engine._active
        if prev is not None and prev is not self:
            _log("切档：上一套权重让位回内存")
            prev.park()

        self._place(model)
        model.eval().requires_grad_(False)
        self.model = model
        SanaVideo25Engine._active = self
        return model

    def _place(self, model) -> None:
        """把非 block 部分放上显存；block 留在内存里等 _layer 换入。"""
        if self.offload == "none" or self.device.type != "cuda":
            model.to(self.device, self.dtype)
            _log(f"全量驻显存: {torch.cuda.memory_allocated()/1024**3:.1f} GB")
            return

        if self.offload != "block_swap":
            raise ValueError(f"未知 offload 模式: {self.offload}")

        keep_cpu = _BLOCK_PREFIXES
        moved = 0
        for name, param in model.named_parameters():
            if name.startswith(keep_cpu):
                # 34GB 全 pin 会在 Windows 上锁死内存配额，这里留在可分页内存
                continue
            if param.device.type == "cuda":
                continue
            param.data = param.data.to(self.device, self.dtype, non_blocking=True)
            moved += 1
        for name, buf in list(model.named_buffers()):
            if name.startswith(keep_cpu) or buf.device.type == "cuda":
                continue
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            parent._buffers[parts[-1]] = buf.to(self.device, self.dtype)
        _install_block_swap(model, self.device)
        torch.cuda.synchronize()
        _log(
            f"分块模式: 常驻 {moved} 个张量 / {torch.cuda.memory_allocated()/1024**3:.1f} GB，"
            f"40 组 block 常驻内存"
        )

    # ---- 文本编码
    def encode_text(self, prompt: str, text_encoder_path: str, max_length: int = 1024):
        from diffusion.model.qwen.qwen3_vl_text import Qwen3VLTextEncoder

        if self._text_encoder is None or self._text_encoder_path != text_encoder_path:
            self.release_text_encoder()
            _log(f"加载 Qwen3-VL-4B 文本编码器: {text_encoder_path}")
            self._text_encoder = Qwen3VLTextEncoder(
                text_encoder_path, max_length=max_length, device=self.device
            )
            self._text_encoder_path = text_encoder_path

        return self._text_encoder(prompt)

    def encode_empty(self, text_encoder_path: str, max_length: int = 1024):
        """CFG 用的空提示词特征（fewstep 模型不需要）。"""
        return self.encode_text("", text_encoder_path, max_length)

    def release_text_encoder(self) -> None:
        if self._text_encoder is not None:
            del self._text_encoder
            self._text_encoder = None
            self._text_encoder_path = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- 采样
    @torch.no_grad()
    def sample(
        self,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        null_text: torch.Tensor | None,
        null_mask: torch.Tensor | None,
        duration: int = 5,
        height: int = 768,
        width: int = 1344,
        fps: int = 24,
        steps: int | None = None,
        seed: int = 0,
        cfg_video: float = 6.0,
        cfg_rescale: float = 0.7,
        eta: float = 0.6,
        progress=None,
    ):
        from diffusion.scheduler.sana_video25_sampler import (
            AVSamplerConfig,
            FewStepSamplerConfig,
            initial_noise,
            sample_av,
            sample_av_fewstep,
        )

        model = self.ensure_model()
        if height % 32 or width % 32:
            raise ValueError("SANA-Video 2.5 要求高宽都是 32 的倍数")

        video_shape = (1, 128, duration * fps // 8 + 1, height // 32, width // 32)
        audio_shape = (1, duration * 40, 64)
        video, audio = initial_noise(video_shape, audio_shape, seed, self.device)
        _log(
            f"采样: {duration}s {width}x{height}@{fps}fps, latent={tuple(video_shape)}, "
            f"audio={tuple(audio_shape)}, mode={'fewstep' if self.fewstep else 'base'}"
        )

        # 官方采样器没有回调，靠包一层 forward 计数驱动 ComfyUI 进度条
        original_forward = model.forward
        counter = {"n": 0}

        def counted_forward(*args, **kwargs):
            counter["n"] += 1
            if progress is not None:
                try:
                    progress(counter["n"])
                except Exception:
                    pass
            return original_forward(*args, **kwargs)

        model.forward = counted_forward
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if self.fewstep:
                    # 官方 fewstep 采样器只接受 4 或 8 步，这里自动夹取而不是报错中断任务
                    n = fewstep_steps(steps)
                    cfg = FewStepSamplerConfig(steps=n)
                    video, audio = sample_av_fewstep(model, video, audio, text, text_mask, fps, cfg, seed)
                else:
                    if null_text is None:
                        raise ValueError("base 模型需要空提示词特征做 CFG")
                    cfg = AVSamplerConfig(
                        steps=int(steps) if steps else AVSamplerConfig().steps,
                        video_cfg=cfg_video,
                        video_cfg_high_noise=min(cfg_video, 3.0) if cfg_video >= 3.0 else max(1.0, cfg_video - 1.0),
                        video_cfg_rescale=cfg_rescale,
                        eta=eta,
                    )
                    _log(f"base CFG: video={cfg.video_cfg} 高噪={cfg.video_cfg_high_noise} "
                         f"rescale={cfg.video_cfg_rescale} eta={cfg.eta} steps={cfg.steps}")
                    video, audio = sample_av(
                        model, video, audio, text, text_mask, null_text, null_mask, fps, cfg, seed
                    )
        finally:
            model.forward = original_forward
        _log(f"采样完成：{counter['n']} 次前向")
        return video.float().cpu(), audio.float().cpu()