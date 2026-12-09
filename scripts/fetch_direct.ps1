# 直链下载 SANA-Video 2.5 四件套（魔搭源，全相对路径，插件目录放到哪都能跑）
# 用法：右键“使用 PowerShell 运行”，或在 ComfyUI 根目录执行 scripts\fetch_direct.ps1
#       .\scripts\fetch_direct.ps1 -WithBase      # 额外再拉 31.5GB 的 base 模型（跑 30 步用）
param([switch]$WithBase)
$ErrorActionPreference = "Continue"

# 本脚本位于 <ComfyUI>\custom_nodes\<插件名>\scripts\，向上三级回到 ComfyUI 根
$ComfyRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
$ROOT = Join-Path $ComfyRoot "models\sana_video25"
$BASE = "https://www.modelscope.cn/models"

$aria = (Get-Command aria2c -ErrorAction SilentlyContinue)
if (-not $aria) { $aria = (Get-Command curl.exe -ErrorAction SilentlyContinue) }
if (-not $aria) { throw "需要 aria2c 或 curl.exe" }
Write-Output "下载器: $($aria.Source)"
Write-Output "目标目录: $ROOT"

$files = @(
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "config.json"; dest = "config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "checkpoints/SANA_Video_2.5_fewstep.safetensors"; dest = "checkpoints/SANA_Video_2.5_fewstep.safetensors" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/model.safetensors.index.json"; dest = "text_encoder/model.safetensors.index.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/model-00001-of-00002.safetensors"; dest = "text_encoder/model-00001-of-00002.safetensors" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/model-00002-of-00002.safetensors"; dest = "text_encoder/model-00002-of-00002.safetensors" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/config.json"; dest = "text_encoder/config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/preprocessor_config.json"; dest = "text_encoder/preprocessor_config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/video_preprocessor_config.json"; dest = "text_encoder/video_preprocessor_config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/generation_config.json"; dest = "text_encoder/generation_config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/tokenizer.json"; dest = "text_encoder/tokenizer.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/tokenizer_config.json"; dest = "text_encoder/tokenizer_config.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/vocab.json"; dest = "text_encoder/vocab.json" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/merges.txt"; dest = "text_encoder/merges.txt" },
    @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "text_encoder/chat_template.json"; dest = "text_encoder/chat_template.json" },
    @{ repo = "Efficient-Large-Model/LTX-2.3-Diffusers"; path = "vae/config.json"; dest = "vae/LTX-2.5/vae/config.json" },
    @{ repo = "Efficient-Large-Model/LTX-2.3-Diffusers"; path = "vae/diffusion_pytorch_model.safetensors"; dest = "vae/LTX-2.5/vae/diffusion_pytorch_model.safetensors" },
    @{ repo = "MiniMax/MiniMax-H3"; path = "audio_vae/config.json"; dest = "audio_vae/MiniMax-H3/audio_vae/config.json" },
    @{ repo = "MiniMax/MiniMax-H3"; path = "audio_vae/diffusion_pytorch_model.safetensors"; dest = "audio_vae/MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors" }
)

if ($WithBase) {
    $files += @{ repo = "Efficient-Large-Model/SANA-Video_2.5"; path = "checkpoints/SANA_Video_2.5.safetensors"; dest = "checkpoints/SANA_Video_2.5.safetensors" }
    Write-Output "已启用 -WithBase：追加 base 全量模型（31.5GB）"
}

foreach ($f in $files) {
    $dest = Join-Path $ROOT ($f.dest -replace "/", "\")
    New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
    $url = "$BASE/$($f.repo)/resolve/master/$($f.path)"
    $have = if (Test-Path $dest) { (Get-Item $dest).Length } else { 0 }
    Write-Output "==> $($f.path)  (已有 $([math]::Round($have/1MB,1)) MB)"
    if ($aria.Name -like "*aria2c*") {
        & $aria.Source -x 8 -s 8 -k 1M --file-allocation=none --allow-overwrite=true `
            --auto-file-renaming=false --console-log-level=warn -d (Split-Path $dest -Parent) `
            -o (Split-Path $dest -Leaf) $url 2>&1 | Select-Object -Last 2
    } else {
        & $aria.Source -L -C - --retry 30 --retry-delay 5 --retry-all-errors -o $dest $url 2>&1 | Select-Object -Last 2
    }
}

$total = (Get-ChildItem $ROOT -Recurse -File | Measure-Object Length -Sum).Sum
Write-Output ("TOTAL_SIZE_GB=" + [math]::Round($total / 1GB, 2))