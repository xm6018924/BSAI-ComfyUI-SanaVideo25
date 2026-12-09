# 移植设计说明

## 为什么自己写

- 官方 NVlabs/Sana 只提供 `diffusion/` 训练+推理代码 + 单文件脚本，无 ComfyUI 节点
- city96/ComfyUI_ExtraModels 里只有 SANA 图像线（Sana/SanaSprint 的 DiT 与 LinearAttention）
- ComfyUI 原生 changelog 至今没有 SANA-Video 条目；comfyui-wiki 也标注 SANA-Video 2.0 无节点包
- 2.5 的音频流、双 VAE、AV 采样器都是 2026-12 新增，社区还来不及包

## vendor 边界

从 `NVlabs/Sana` 只拷推理必需文件（Apache-2.0）：

```
diffusion/model/nets/{sana_blocks, sana_video2, sana_video2_blocks, sana_video25}.py
diffusion/model/{norms, utils, act, registry, builder}.py
diffusion/model/qwen/qwen3_vl_text.py
diffusion/model/audio_vae/*
diffusion/scheduler/sana_video25_sampler.py
diffusion/utils/{dist_utils, logger, import_utils, av_prompt}.py
sana/tools/*
```

刻意**不**拷：`diffusion/model/nets/__init__.py`（会拉起 GDN/WM 分支 → fla + triton 内核）、`diffusion/__init__.py`（拉起 dpm_solver 全链）、`builder.py` 原文（导入 webdataset 训练数据栈）。

### 打的补丁（scripts/build_vendor.py 可复现）

| 文件 | 改动 | 原因 |
| --- | --- | --- |
| `diffusion/model/registry.py` | 用 40 行自写 Registry 顶掉 `mmcv.Registry` | 本机 mmcv 2.x 没有 Registry |
| `diffusion/model/builder.py` | 降级成只导出 `MODELS` | 原文导入 SanaZipDataset / dc_ae / wan2_2 |
| `diffusion/utils/dist_utils.py` | `get_dist_info` 本地实现，`mmcv.dump/load/mkdir` 换 torch/os | 同上 |
| `diffusion/utils/logger.py` | `logger_initialized = {}` | 同上 |
| 各 `__init__.py` | 清空 | 阻断 fla / triton 内核依赖 |

## 显存策略

16.92B bf16 = 34GB，24GB 卡必然要拆。选择逐层换入而不是 fp8：

- 混合线性注意力里有 gated linear attn 的 recurrent state，fp8 反量化路径要么改内核要么掉精度；bf16 换入只花 PCIe 带宽
- 官方 `SanaVideo25Model.forward` 是自写逐层循环（`_layer` 静态方法），accelerate 的 sequential hook 挂不上，所以直接包 `_layer`：进层 `.to(cuda)`，出层 `.to("cpu")`
- 单层 14.3B/40 ≈ 358M ≈ 0.72GB，40 层一轮 ≈ 28GB PCIe；fewstep 8 步 ≈ 230GB ≈ 10s（PCIe4 x16 实测区）

VAE 侧：LTX-2.5 解码 5s 要 19GB、15s 要 59GB（官方测数），按 latent 帧切块 + 1 帧重叠，块内整段解码。

## 采样接口

直接复用官方 `diffusion/scheduler/sana_video25_sampler.py`：

- `initial_noise(video_shape, audio_shape, seed, device)`
- `sample_av_fewstep(model, video, audio, text, mask, fps, FewStepSamplerConfig, seed)`
- `sample_av(model, video, audio, text, mask, null_text, null_mask, fps, AVSamplerConfig, seed)`

latent 形状按官方：视频 `(1,128,duration*fps//8+1,H//32,W//32)`，音频 `(1,duration*40,64)`。

## 待办

1. fewstep 4 步 5s 真机冒烟，记录峰值显存与实际耗时
2. 分段 VAE 接缝对齐官方整段解码（PSNR/帧差）
3. 音频采样率与 `StereoAudioVAE.decode(num_samples)` 的边界核对
4. 是否值得上 fp8（MXFP8）需要先量出 block_swap 的真实耗时占比
5. 多段拼接（15s 一次出不完时按最后一帧续接）