param(
  [string]$ModelName = "qw-hybrid-4060-ollama",
  [switch]$SetHighPerformance,
  [int]$DecodeTokens = 24,
  [int]$Rounds = 3
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

if ($SetHighPerformance) {
  try {
    powercfg /setactive SCHEME_MIN | Out-Null
    Write-Host "已切换 Windows 高性能电源计划（不增加显存/内存）。"
  } catch {
    Write-Warning "切换高性能电源计划失败：$($_.Exception.Message)"
  }
}

Write-Host "1/2 自动调 num_gpu（只改层切分，不改模型/上下文/KV/批大小）并写回 Modelfile ..."
& (Join-Path $root "tune_ollama_windows.ps1") -ModelName $ModelName -DecodeTokens $DecodeTokens -ApplyBest

Write-Host "2/2 预热后多轮中位数基准（显存预算 7.89GB / AI 内存 10.234GB 不变）..."
& (Join-Path $root "bench_ollama_windows.ps1") -ModelName $ModelName -Rounds $Rounds

Write-Host "完成：层切分已按本机实测速度自动应用；如果显存/内存变化，请先看 ollama_tune_report.json 与 ollama_perf_report.json。"