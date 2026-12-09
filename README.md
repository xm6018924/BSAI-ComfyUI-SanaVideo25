# BSAI-ComfyUI-SanaVideo25

**English** → [README_EN.md](README_EN.md)

NVIDIA **SANA-Video 2.5**（16B，一次前向同时出画面和声音）的 ComfyUI 本地节点包，BSAI 版。24GB 消费级显卡能跑通出片。

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![ComfyUI](https://img.shields.io/badge/ComfyUI-custom--node-green)
![VRAM](https://img.shields.io/badge/VRAM-24GB%20tested-orange)

---

## 为什么有这个仓库

官方（NVlabs / Efficient-Large-Model）只放出了 `diffusion/` 训练+推理代码，**没有 ComfyUI 节点**。社区到 2026-12 为止也没有可用插件：ComfyUI 原生没接 SANA-Video，`ComfyUI_ExtraModels` 只覆盖 SANA **图像**线（Sana / SanaSprint），跟音画同步的视频模型不是一回事。

所以这套是本仓库自研移植：稀疏 vendor 官方推理必需代码 → 自写 Registry 顶掉 `mmcv.Registry` → 去掉 mmcv 依赖 → 封装成 8 个 BSAI 风格节点 → 针对 24GB 卡加分块换入和 VAE 分段解码。

## 它是什么

一次前向同时生成视频帧和音频 latent：14.3B 视频塔 + 2.6B 音频流，靠逐层跨模态交互对齐口型 / 音效 / 配乐。文本侧取 Qwen3-VL-4B-Instruct 第 6/12/18/24/30/36 层隐状态拼接，15360 维 × 最多 1024 token。

| 项 | 规格 |
| --- | --- |
| 参数 | 16.92B（视频 40 层 + 音频 40 层，混合线性 / softmax 注意力，`linear×3 + softmax×1` × 10） |
| 输出 | 1344×768 @24fps，5 / 10 / 15s，32kHz 立体声 |
| 权重 | `SANA_Video_2.5.safetensors` 31.5GB (bf16) / `_fewstep` 同尺寸 |
| 采步 | fewstep 4 · 8 步；base 30 步带 CFG（吃 2.9× 时延） |
| 文本编码器 | Qwen3-VL-4B-Instruct，8.27GB（两 shard） |
| VAE | LTX-2.5 视频 VAE 1.35GB + MiniMax-H3 音频 VAE 0.56GB |
| 许可 | 代码 Apache-2.0；模型权重遵循各自上游许可 |

## 节点

全部在 `BSAI/SanaVideo25` 分类下，串法就是一条直线：

`模型加载 → 提示词构建 → 文本编码 → 音画采样 → 视频解码 / 音频解码 → 存 mp4`

| 节点 | 作用 | 关键输入 → 输出 |
| --- | --- | --- |
| **模型加载** | 装载 16B 权重，选择 fewstep / base 与卸载策略 | `ckpt` `mode` `offload` `dtype` → `SANA25_MODEL` |
| **卸载显存** | 一次性释放权重 + 文本编码器 + VAE，并 `empty_cache()` | — |
| **提示词构建** | 拼官方三段式提示词 | `description` `soundscape` `music` → `STRING` |
| **文本编码** | Qwen3-VL 多阶段隐状态拼接 | `prompt` `max_length` `keep_loaded` → `SANA25_COND` |
| **音画采样** | 联合去噪，一次前向出 video + audio latent | `duration` `width` `height` `steps` `seed` → `SANA25_LATENT` |
| **视频解码** | LTX-2.5 VAE 分段解码，带接缝重叠 | `tile_frames` `overlap` → `IMAGE` `fps` |
| **音频解码** | MiniMax-H3 音频 VAE | `subfolder` → `AUDIO` |
| **存 mp4** | 音视频封装 + 节点内播放器预览 | `filename_prefix` `crf` → `video_path` |

「存 mp4」返回 `ui.images + animated=(True,)`（与 ComfyUI 核心 `SaveVideo` 同协议），跑完直接在节点上看片，不用去 output 文件夹翻。`filename_prefix` 支持 `video/xxx` 子目录写法，落盘与预览都会带 subfolder。

## 安装

### 1) 克隆到 custom_nodes

```bash
cd <ComfyUI>/custom_nodes
git clone https://github.com/xm6018924/BSAI-ComfyUI-SanaVideo25.git
```

### 2) 下权重（二选一）

**A. 魔搭直链 + aria2（推荐，国内实测 114–125MB/s）**

```powershell
cd <ComfyUI>/custom_nodes/BSAI-ComfyUI-SanaVideo25
.\scripts\fetch_direct.ps1              # fewstep 全套 ≈ 42GB
.\scripts\fetch_direct.ps1 -WithBase    # 再加 base 31.5GB，共 ≈ 73GB
```

**B. HuggingFace 镜像**

```bash
python scripts/download_models.py             # fewstep 全套 ≈ 42GB
python scripts/download_models.py --with-base # 追加 base
```

两个脚本都不写死盘符：`fetch_direct.ps1` 用 `$PSScriptRoot` 往上推三级，`download_models.py` 用 `parents[3]`，插件目录放哪都能跑。HF 官方直连在国内基本拉不动（hf-mirror 也常被限流到 0.2MB/s 级别），卡住了就换 A 方案。

### 3) 权重目录结构（全量清单）

节点下拉框由 `folder_paths.models_dir` 扫描生成，默认值全是相对串，换盘、改名、搬机器都不用改代码。**根目录名必须是 `sana_video25`**，下面是全部 19 个文件，一个都不能少（标 ○ 的除外）：

```
ComfyUI/models/sana_video25/                                  19 files / 73.26 GB
├── config.json                                                   544 B   上游仓库的模型配置；节点不读它，留着备查
├── checkpoints/
│   ├── SANA_Video_2.5_fewstep.safetensors                     31.55 GB  ★必需  4·8 步蒸馏权重
│   └── SANA_Video_2.5.safetensors                             31.51 GB  ○可选  base 30 步权重
├── text_encoder/                                               8.28 GB  ★必需  Qwen3-VL-4B-Instruct
│   ├── model-00001-of-00002.safetensors                        4.63 GB
│   ├── model-00002-of-00002.safetensors                        3.64 GB
│   ├── model.safetensors.index.json                            64.7 KB  两 shard 的键索引
│   ├── tokenizer.json                                          7.03 MB
│   ├── vocab.json                                              2.78 MB
│   ├── merges.txt                                              1.67 MB
│   ├── tokenizer_config.json                                   10.9 KB
│   ├── chat_template.json                                       5.5 KB
│   ├── generation_config.json                                    269 B
│   ├── preprocessor_config.json                                  390 B
│   └── video_preprocessor_config.json                            385 B  两个 preprocessor 缺一个，文本编码节点就报 FileNotFoundError
├── vae/LTX-2.5/vae/                                            1.35 GB  ★必需  视频 VAE
│   ├── diffusion_pytorch_model.safetensors                      1.35 GB
│   └── config.json                                              1.5 KB
└── audio_vae/MiniMax-H3/audio_vae/                             0.56 GB  ★必需  音频 VAE
    ├── diffusion_pytorch_model.safetensors                      0.56 GB
    └── config.json                                              2.3 KB
```

两种装法对应的体积：

| 方案 | 含哪些 | 体积 | 文件数 |
| --- | --- | --- | --- |
| 最小可用 | fewstep + 文本编码器 + 两条 VAE | **41.75 GB** | 18 |
| 全量 | 再加 base 权重（跑 30 步提质） | **73.26 GB** | 19 |

各目录的上游出处，手动下也照这个对应：

| 本地目录 | HuggingFace 仓库 | 拉的子路径 |
| --- | --- | --- |
| `config.json`、`checkpoints/`、`text_encoder/` | `Efficient-Large-Model/SANA-Video_2.5` | `config.json`、`checkpoints/*`、`text_encoder/*` |
| `vae/LTX-2.5/` | `Efficient-Large-Model/LTX-2.3-Diffusers` | `vae/*` |
| `audio_vae/MiniMax-H3/` | `MiniMaxAI/MiniMax-H3`（**魔搭上叫 `MiniMax/MiniMax-H3`**，少个 AI 会 404） | `audio_vae/*` |

魔搭直链格式：`https://www.modelscope.cn/models/<repo>/resolve/master/<path>`。`scripts/fetch_direct.ps1` 已把上表文件全部写成直链（base 要加 `-WithBase`），`scripts/download_models.py` 用 `allow_patterns` 走 HF 镜像；两者都是断点续传，重复跑不会重下已完成的文件。

### 4) 重启 ComfyUI

节点出现在 `BSAI/SanaVideo25` 分类下。**改了插件里的 `.py` 必须重启才生效**，热重载不会重导入本包。

### 5) 自检（可选但建议）

```bash
python scripts/check_setup.py          # 装在 custom_nodes 里时自动推断路径
```

会逐项打印依赖版本、7 个权重文件的体积、8 个节点的输入输出签名、相对路径解析结果，缺什么直接列出来。

## 三档工作流

`example_workflows/` 里三个，直接拖进 ComfyUI：

| 文件 | 参数 | 本机实测耗时 | 用途 |
| --- | --- | --- | --- |
| `BSAI_SanaVideo25_T2AV_FewStep_Fast.json` | 3s · 640×384 · 4 步 · 文本 256 | ≈ 2 分钟 | **先跑这个**验证链路 |
| `BSAI_SanaVideo25_T2AV_FewStep.json` | 5s · 1344×768 · 8 步 · 文本 1024 | ≈ 10 分钟 | 日常出片 |
| `BSAI_SanaVideo25_T2AV_Base30.json` | 5s · 1344×768 · base 30 步（CFG×2） | ≈ 1 小时 | 要画质才用 |

实测参照（RTX 5090 Laptop 24GB / torch 2.11 cu130 / sm_120）：用户本机 10s · 1344×768，**8 步 5 分 15 秒、4 步 2 分 15 秒**，VAE 分段解码约 30s。同一 seed 下 8 步比 4 步明显更锐（边缘、纹理、霓虹字都清楚），4 步整体发软、手部容易糊——所以 4 步只适合草稿。

## base 30 步去鬼影（v0.1.1 新增）

官方 base 预设是 `video_cfg=6.0`、`video_cfg_rescale=0.7`、`eta=0.6`。在 24GB 卡上跑 30 步，很容易出**结构性重影**：典型表现是一只手伸出两根鼓槌、槌体糊成一团发软、手部整片拖影，从第 0 帧一直延续到片尾。这不是 VAE 分段解码的接缝问题（接缝只会在拼接帧闪一下），而是 latent 阶段 CFG 过强导致的结构歧义，调 seed 复现率很高。

因此采样节点把三个量放出来了，直接可调：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `cfg_video` | 6.0 | 视频 CFG 强度。降到 3.5–4.5 是去重影最有效的一档 |
| `cfg_rescale` | 0.7 | CFG 重标定系数。低 CFG 时提到 1.0 保住对比和细节 |
| `eta` | 0.6 | 每步回加噪比例。降低（0.1–0.2）能明显减少运动边缘发糊 |

同 prompt、同 seed 的 A/B（640×384 / 2s / 30 步）：

| 档位 | 手部表现 |
| --- | --- |
| 官方 `6.0 / 0.7 / 0.6` | 左手两根分叉鼓槌，槌体软、有拖影 |
| 去鬼影 `4.0 / 1.0 / 0.15` | 每只手一根清晰鼓槌，槌头轮廓锐利，第 0/16/32 帧全程稳定 |

`example_workflows/BSAI_SanaVideo25_T2AV_Base30.json` 已按去鬼影档落好（4.0 / 1.0 / 0.15）。想完全复刻官方效果，把三个值调回 6.0 / 0.7 / 0.6 即可；只想去重影又怕画面变平，可以折中 `cfg_video=5.0 / rescale=0.9 / eta=0.3`。

## 提示词三段式

只填第一段等于官方 fast 模式：

```
integrated_multimodal_description: [Shot 1] Live-action, cinematic, ...（画面、动作、运镜、对白 <d>[English] ...</d>）
overall_soundscape: ...（环境声、动作声、物体声）
non_diegetic_music: ...（配乐，没有就写 N/A）
```

对白用 `<d>[English] ...</d>` 包住，模型按英文发音对齐口型；中文对白会被读成英文腔，这是官方训练分布决定的，不是节点问题。

## 显存怎么分配

官方数字（1344×768）：5s 全量 bf16 要 45GB，15s 要 119GB，光视频 VAE 解码就要 19–59GB。24GB 卡必须两条路同时省：

- **16B 分块换入**：`offload=block_swap` 把 40 组 block 留在内存，逐层 `.to(cuda)` 算完回搬，常驻显存约 2–3GB。GPU 常驻 24GB 也能开，只是慢。
- **VAE 分段解码**：`tile_frames=2` 一次解 2 个 latent 帧（16 像素帧），重叠 1 帧去接缝。

另外：文本编码器和主模型不同时驻留（`keep_loaded=false` 编完即卸），音频 VAE 解码前先卸载视频 VAE。

**切档让位（v0.1.1 修复）**：base 和 fewstep 是两套完整权重，早期版本切换档位时两套的非 block 参数会同时留在显存里（日志里能看到 fewstep 报"常驻 56 张量 / 1.2 GB"这种翻倍值），单档跑没问题，一跑 10s · 1344×768 这种大活就 OOM。现在同一时刻只允许一套上显存：装载新档时上一套会 `park()` 回内存（日志打印"已让位：N 个张量回内存，当前显存占用 X GB"），切换后输出与单独跑该档完全一致，显存回落到 0.6GB。

实测峰值：1344×768 / 5s 单次前向峰值显存 **6.5GB**；装载 2506 个张量只要 3s，safetensors 走 mmap，进程 RSS 约 1.4GB，不吃 31GB 内存。

## 参数速查

| 节点 | 参数 | 建议 |
| --- | --- | --- |
| 模型加载 | `mode` | `auto`（文件名带 fewstep 就自动选）；跑画质切 `base` |
| 模型加载 | `offload` | 24GB 用 `block_swap`；`full` 需要 48GB+ |
| 文本编码 | `max_length` | 草稿 256，正式 1024（上限 1024） |
| 文本编码 | `keep_loaded` | 连跑多条才开；单条跑完就卸更省显存 |
| 音画采样 | `steps` | `0` = 自动（fewstep 8 / base 30）。fewstep 只支持 4 或 8，填其它值自动夹取，不报错 |
| 音画采样 | `cfg_video` | base 档才有意义。默认 6.0（官方），出鬼影降到 4.0 |
| 音画采样 | `cfg_rescale` | 默认 0.7；低 CFG 时配 1.0 |
| 音画采样 | `eta` | 默认 0.6；手部/运动发糊降到 0.15 |
| 视频解码 | `tile_frames` | 24GB 用 2；0 = 整段解码（40GB+ 显存才敢） |
| 存 mp4 | `crf` | 18 默认；20 体积小 30%，肉眼几乎无差 |

## 已知限制

- `offload=full` 在 24GB 上会 OOM（45GB 权重），只为 48GB+ 卡准备。
- base 30 步带 CFG = 60 次前向，5s/1344×768 约 1 小时，只建议最终出片时用。
- **fewstep 只认 4 或 8 步**：填其它值不会报错，自动夹取（≤6 当 4 步，其余当 8 步）并写日志；想要更高质量只能换 base 模型。
- 分辨率每涨一档耗时不成线性：640×384 是 14s/步，1344×768/5s 的 token 量约 10 倍，单步 60s，别拿小图外推。
- 分段 VAE 解码靠 1 帧重叠掩盖接缝，极端运动镜头仍可能有一帧跳变。
- Windows 下 `.pin_memory()` 对小张量几乎无效，block_swap 的 PCIe 吞吐已够，暂不做 pinned 优化。
- 音频 latent 长度跟 `duration` 强绑定（`duration*40` 帧），改时长必须重采样，不能只补零。

## 目录结构

```
BSAI-ComfyUI-SanaVideo25/
├── __init__.py                 # 导出 8 个节点
├── nodes.py                    # 节点定义、相对路径解析
├── sana25_runtime.py           # 引擎：装载 / 分块换入 / 采样 / fewstep 夹取
├── sana25_vae.py               # 视频 VAE 分段解码、音频 VAE、mp4 封装
├── sana25_prompt.py            # 三段式提示词拼装
├── vendor/sana_upstream/       # 官方推理代码（稀疏 vendor，去 mmcv 化）
├── scripts/
│   ├── fetch_direct.ps1        # 魔搭直链 + aria2
│   └── download_models.py      # HF 镜像 snapshot_download
├── example_workflows/          # 三个开箱工作流
└── docs/DESIGN.md              # 移植设计说明
```

## 致谢与许可

- 模型与官方代码：[Efficient-Large-Model/SANA-Video_2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5)、[NVlabs/Sana](https://github.com/NVlabs/Sana)（Apache-2.0）
- 视频 VAE：[LTX-2.5](https://huggingface.co/Efficient-Large-Model/LTX-2.3-Diffusers)
- 音频 VAE：[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- 文本编码器：Qwen3-VL-4B-Instruct

本仓库代码 Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。`vendor/sana_upstream/` 为上游代码的稀疏拷贝，版权归 NVIDIA 及原作者，同样遵循 Apache-2.0。模型权重不在本仓库内，下载与商用请遵守各自上游许可。