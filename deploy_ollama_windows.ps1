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
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "170929", "User")
$env:OLLAMA_CONTEXT_LENGTH = "170929"
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
$env:OLLAMA_NUM_PARALLEL = "1"
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
$env:OLLAMA_MAX_LOADED_MODELS = "1"

Write-Host "模型目录：$ModelsDir"
Write-Host "建议：重启 Ollama 托盘程序后再执行 ollama create/run，环境变量才会全部生效。"

if ($SkipCreate) {
  Write-Host "已准备环境（未创建模型）。"
  exit 0
}

$modelfile = Join-Path (Get-Location) "Modelfile.ollama"
if (Test-Path -LiteralPath ".\ollama_port.py") {
  python .\ollama_port.py --config .\config_ollama_4060.json --write-modelfile $modelfile
} else {
  @"
FROM ./$Gguf
PARAMETER num_ctx 170929
PARAMETER num_gpu 16
PARAMETER num_batch 512
PARAMETER num_predict 4096
PARAMETER temperature 0.6
"@ | Set-Content -Encoding UTF8 $modelfile
}

ollama create $ModelName -f $modelfile
Write-Host "创建完成。先看占用：ollama ps；再运行：ollama run $ModelName"
Write-Host "若显存低于 6.789GB，调大 Modelfile 中的 num_gpu；若超过 6.789GB，调小 num_gpu。"