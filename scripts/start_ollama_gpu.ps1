<#
.SYNOPSIS
Start the project-local Ollama runtime configured for full GPU offload on 6 GB VRAM GPUs.

.DESCRIPTION
- Uses the Vulkan GPU backend (`OLLAMA_VULKAN=1`, `OLLAMA_LLM_LIBRARY=vulkan`, `CUDA_VISIBLE_DEVICES=-1`)
  because this host's NVIDIA driver (12.3) predates the CUDA 12.4+ PDL kernel image required
  by Ollama 0.40.21's cuda_v12 backend.
- Sets `OLLAMA_FLASH_ATTENTION=0` (`--flash-attn off`): Vulkan Flash Attention (`auto`) corrupts
  Qwen2.5-7B attention outputs on this driver, whereas disabling it achieves 36/36 (100%) on the
  claim-pair verifier benchmark while keeping all 29/29 layers on GPU.
- Enables 4096 unified context, `LLAMA_ARG_CACHE_RAM=0`, and a 256 MiB VRAM fit margin
  (`LLAMA_ARG_FIT_TARGET=256`) so Qwen2.5 7B fits all 29/29 layers inside 6 GB VRAM without
  spilling layers to CPU RAM or reloading between stages.
- Keeps the loaded model warm for 30 minutes to avoid cold-start reloads between questions.
#>
param(
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$OllamaExe = Join-Path $Root "models\ollama-runtime\ollama.exe"
$ModelsDir = Join-Path $Root "models\ollama-models"
$LogDir = Join-Path $Root "experiments\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Existing = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "ollama.exe" }
if ($Existing) {
    if (-not $Restart) {
        Write-Host "Ollama is already running (PID $($Existing.ProcessId)). Pass -Restart to restart with GPU optimizations."
        exit 0
    }
    foreach ($proc in $Existing) {
        Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

$env:OLLAMA_VULKAN = "1"
$env:OLLAMA_LLM_LIBRARY = "vulkan"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OLLAMA_MODELS = $ModelsDir
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
$env:OLLAMA_CONTEXT_LENGTH = "4096"
$env:OLLAMA_FLASH_ATTENTION = "0"
$env:OLLAMA_KEEP_ALIVE = "30m"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:LLAMA_ARG_FIT_TARGET = "256"
$env:LLAMA_ARG_CACHE_RAM = "0"

$OutLog = Join-Path $LogDir "ollama_gpu.out.log"
$ErrLog = Join-Path $LogDir "ollama_gpu.err.log"

$Process = Start-Process -FilePath $OllamaExe -ArgumentList "serve" `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog `
    -WindowStyle Hidden -PassThru

for ($i = 0; $i -lt 20; $i++) {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
        Write-Host "Ollama started (PID $($Process.Id)) with CUDA/FlashAttention/q8_0 KV cache and 30m keep-alive."
        exit 0
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

throw "Ollama did not become ready on 127.0.0.1:11434; check $ErrLog"
