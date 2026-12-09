"""Inference-only replacement for diffusion/model/builder.py.

The upstream module also pulls in the training dataset stack (webdataset, mmcv,
dc_ae, wan ...).  ComfyUI only needs the model registry here; the VAEs are loaded
by BSAI's own runtime.
"""

from diffusion.model.registry import MODELS  # noqa: F401

__all__ = ["MODELS"]
