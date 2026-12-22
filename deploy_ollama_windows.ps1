param(
  [string]$ModelName = "qw-hybrid-4060-ollama",
  [string]$Gguf = ".\qw-hybrid-4060-ollama.gguf",
  [string]$ModelsDir = "D:\ollama-models",
  [switch]$SkipCreate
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

$physicalCores = 0
try {
  $physicalCores = [int](Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
} catch {}
if ($physicalCores -le 0) { $physicalCores = [int][Environment]::ProcessorCount }
Write-Host "CPU 物理核心数：$physicalCores（num_thread=$physicalCores，不增加内存）"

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
Write-Host "显存预算 7.89GB 不增加；GPU 占用目标 7.14GB（GPU KV q8_0、RAM KV f16 需混合 KV 补丁）。高于 7.89GB 就调小 num_gpu。"
Write-Host "预热固定前缀+模型常驻：由部署后的首请求自动完成（keep_alive=30m）。"
Write-Host "测性能/单 token 成本：.\bench_ollama_windows.ps1 -ModelName $ModelName"
Write-Host "同预算自动调 num_gpu：.\tune_ollama_windows.ps1 -ModelName $ModelName"