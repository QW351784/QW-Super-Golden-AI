param(
  [string]$ModelName = "qw-hybrid-4060-ollama",
  [string]$Gguf = ".\qw-hybrid-4060-ollama.gguf",
  [string]$ModelsDir = "D:\ollama-models",
  [string]$BaseUrl = "http://127.0.0.1:11434",
  [switch]$SkipCreate,
  [switch]$SkipWarmup,
  [switch]$SetHighPerformance
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
  Write-Error "未找到 ollama，请先在本机安装 Ollama。"
}
if (-not (Test-Path -LiteralPath $Gguf)) {
  Write-Warning "还没有 GGUF 权重文件：$Gguf"
  Write-Warning "先准备/转换权重并导出为 GGUF，再重新运行本脚本；本脚本负责本地环境和注册。"
  if (-not $SkipCreate) { exit 2 }
}

if (-not (Test-Path -LiteralPath $ModelsDir)) {
  New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
}
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $ModelsDir, "User")
$env:OLLAMA_MODELS = $ModelsDir
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
$env:OLLAMA_FLASH_ATTENTION = "1"
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "f16", "User")
$env:OLLAMA_KV_CACHE_TYPE = "f16"
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "170929", "User")
$env:OLLAMA_CONTEXT_LENGTH = "170929"
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
$env:OLLAMA_NUM_PARALLEL = "1"
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
$env:OLLAMA_MAX_LOADED_MODELS = "1"
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "30m", "User")
$env:OLLAMA_KEEP_ALIVE = "30m"
[Environment]::SetEnvironmentVariable("OLLAMA_GPU_OVERHEAD", "700000000", "User")
$env:OLLAMA_GPU_OVERHEAD = "700000000"
[Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", "0", "User")
$env:OLLAMA_IGPU_ENABLE = "0"
[Environment]::SetEnvironmentVariable("OLLAMA_GPU_KV_CACHE_TYPE", "q8_0", "User")
$env:OLLAMA_GPU_KV_CACHE_TYPE = "q8_0"
# CUDA 内核按需加载：缩短 Ollama 启动/预热时间；预热后内核已驻留，不影响稳态解码速度
[Environment]::SetEnvironmentVariable("CUDA_MODULE_LOADING", "LAZY", "User")
$env:CUDA_MODULE_LOADING = "LAZY"

$physicalCores = 0
try {
  $physicalCores = [int](Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
} catch {}
if ($physicalCores -le 0) { $physicalCores = [int][Environment]::ProcessorCount }
$logicalCores = [int][Environment]::ProcessorCount
Write-Host "CPU 物理核心数：$physicalCores / 逻辑核心数：$logicalCores（num_thread=$physicalCores，不增加内存）"

if ($SetHighPerformance) {
  try {
    powercfg /setactive SCHEME_MIN | Out-Null
    Write-Host "已切换 Windows 高性能电源计划（不增加显存/内存）。"
  } catch { Write-Warning "切换高性能电源计划失败：$($_.Exception.Message)" }
} else {
  try {
    $scheme = (powercfg /getactivescheme) -join " "
    if ($scheme -notmatch "High performance|高性能") {
      Write-Host "提示：当前非高性能电源计划；可给本脚本加 -SetHighPerformance 以稳定 CPU/GPU 频率。"
    }
  } catch {}
}

Write-Host "模型目录：$ModelsDir"
Write-Host "建议：重启 Ollama 托盘程序后再执行 ollama create/run，环境变量才会全部生效。"

if ($SkipCreate) {
  Write-Host "已准备环境（未创建模型）。"
  exit 0
}

$modelfile = Join-Path (Get-Location) "Modelfile.ollama"
if (Test-Path -LiteralPath ".\ollama_port.py") {
  python .\ollama_port.py --config .\config_ollama_4060.json --num-threads $physicalCores --write-modelfile $modelfile
} else {
  @"
FROM ./$Gguf
PARAMETER num_ctx 170929
PARAMETER num_gpu 16
PARAMETER num_batch 256
PARAMETER num_thread $physicalCores
PARAMETER num_predict 4096
PARAMETER temperature 0.6
"@ | Set-Content -Encoding UTF8 $modelfile
}

ollama create $ModelName -f $modelfile
Write-Host "创建完成。先看占用：ollama ps；再运行：ollama run $ModelName"

if (-not $SkipWarmup) {
  Write-Host "正在预热模型与固定前缀（keep_alive=30m），不增加峰值显存/内存 ..."
  $warmed = $false
  for ($try = 1; $try -le 6 -and -not $warmed; $try++) {
    try {
      $null = Invoke-RestMethod -Uri "$BaseUrl/api/tags" -TimeoutSec 5
      $body = @{ model = $ModelName; prompt = "Reply only: OK"; stream = $false; keep_alive = "30m"; options = @{ num_predict = 1; temperature = 0.0 } } | ConvertTo-Json -Depth 4
      $null = Invoke-RestMethod -Method Post -Uri "$BaseUrl/api/generate" -Body $body -ContentType "application/json" -TimeoutSec 300
      $warmed = $true
    } catch {
      Start-Sleep -Seconds 2
    }
  }
  if ($warmed) {
    Write-Host "预热完成：模型与固定 SYSTEM 前缀已就绪。"
    $pinMask = $null
    if ($physicalCores -gt 0 -and $physicalCores -lt $logicalCores -and $physicalCores -le 64) {
      $pinMask = [int64](([int64]1 -shl $physicalCores) - 1)
    }
    Get-Process -Name "ollama*" -ErrorAction SilentlyContinue | ForEach-Object {
      try { $_.PriorityClass = "High" } catch {}
      if ($null -ne $pinMask) {
        try { $_.ProcessorAffinity = [IntPtr]$pinMask } catch {}
      }
    }
    if ($null -ne $pinMask) {
      Write-Host ("已将 Ollama 绑定到前 {0} 个物理核心（掩码 0x{1:X}），避免超线程争抢。" -f $physicalCores, $pinMask)
    }
    Write-Host "已将 Ollama 进程设为高优先级（不增加内存/显存）。"
  } else {
    Write-Warning "预热未完成（Ollama 服务可能未启动）；先重启 Ollama 托盘程序再手动运行一次请求即可。"
  }
}

Write-Host "显存预算 7.89GB 不增加；GPU 占用目标 7.14GB（GPU KV q8_0、RAM KV f16 需混合 KV 补丁）。高于 7.89GB 就调小 num_gpu。"
Write-Host "模型常驻 keep_alive=30m；前缀 KV 复用已开启。"
Write-Host "测性能/单 token 成本：.\bench_ollama_windows.ps1 -ModelName $ModelName"
Write-Host "同预算自动调 num_gpu 并自动应用最优层切分：.\tune_ollama_windows.ps1 -ModelName $ModelName -ApplyBest"