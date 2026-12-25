param(
  [string]$ModelName = "qw-hybrid-4060-ollama",
  [string]$BaseUrl = "http://127.0.0.1:11434",
  [int]$DecodeTokens = 32,
  [int]$PrefixRepeats = 80,
  [int]$Rounds = 3,
  [int]$WarmupRuns = 1,
  [string]$OutFile = "ollama_perf_report.json"
)

$ErrorActionPreference = "Stop"

function Invoke-OllamaGenerate {
  param([string]$Prompt, [int]$NumPredict, [double]$Temperature = 0.0)
  $body = @{
    model = $ModelName
    prompt = $Prompt
    stream = $false
    keep_alive = "30m"
    options = @{ num_predict = $NumPredict; temperature = $Temperature; seed = 42 }
  } | ConvertTo-Json -Depth 5
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $r = Invoke-RestMethod -Method Post -Uri "$BaseUrl/api/generate" -Body $body -ContentType "application/json"
  $sw.Stop()
  $load = if ($r.load_duration) { [double]$r.load_duration / 1e9 } else { 0.0 }
  $peDur = if ($r.prompt_eval_duration) { [double]$r.prompt_eval_duration / 1e9 } else { 0.0 }
  $evDur = if ($r.eval_duration) { [double]$r.eval_duration / 1e9 } else { 0.0 }
  $peCount = if ($null -ne $r.prompt_eval_count) { [int]$r.prompt_eval_count } else { 0 }
  $evCount = if ($null -ne $r.eval_count) { [int]$r.eval_count } else { 0 }
  [PSCustomObject]@{
    wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 3)
    load_s = [math]::Round($load, 3)
    prompt_tokens = $peCount
    prompt_eval_s = [math]::Round($peDur, 3)
    prefill_tok_s = if ($peDur -gt 0) { [math]::Round($peCount / $peDur, 2) } else { 0 }
    decode_tokens = $evCount
    decode_s = [math]::Round($evDur, 3)
    decode_tok_s = if ($evDur -gt 0) { [math]::Round($evCount / $evDur, 2) } else { 0 }
    sec_per_1k_output = if ($evDur -gt 0 -and $evCount -gt 0) { [math]::Round(1000.0 * $evDur / $evCount, 3) } else { 0 }
  }
}

function Get-GpuMemMiB {
  try {
    $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($out) { return [double]$out }
  } catch {}
  return $null
}

function Get-Median {
  param([double[]]$Values)
  if (-not $Values -or $Values.Count -eq 0) { return 0.0 }
  $s = @($Values | Sort-Object)
  $mid = [int][math]::Floor($s.Count / 2)
  if ($s.Count % 2 -eq 1) { return [double]$s[$mid] }
  return ([double]$s[$mid - 1] + [double]$s[$mid]) / 2.0
}

Write-Host "Benchmark model: $ModelName  (same 7.89GB VRAM / 10.234GB RAM budget)"
$gpuBefore = Get-GpuMemMiB
Write-Host "1/4 cold load + tiny output ..."
$cold = Invoke-OllamaGenerate -Prompt "Reply only: OK" -NumPredict 1

Write-Host "2/4 warm decode ($DecodeTokens tokens, warmup=$WarmupRuns, rounds=$Rounds) ..."
for ($i = 0; $i -lt $WarmupRuns; $i++) {
  $null = Invoke-OllamaGenerate -Prompt "Write a concise numbered list explaining local LLM inference." -NumPredict $DecodeTokens
}
$warmSamples = @()
for ($i = 0; $i -lt $Rounds; $i++) {
  $warmSamples += Invoke-OllamaGenerate -Prompt "Write a concise numbered list explaining local LLM inference." -NumPredict $DecodeTokens
}
$warm = [PSCustomObject]@{
  decode_tok_s = [math]::Round((Get-Median @($warmSamples | ForEach-Object { [double]$_.decode_tok_s })), 2)
  sec_per_1k_output = [math]::Round((Get-Median @($warmSamples | ForEach-Object { [double]$_.sec_per_1k_output })), 3)
  decode_tokens = [int]$warmSamples[-1].decode_tokens
  decode_s = [math]::Round((Get-Median @($warmSamples | ForEach-Object { [double]$_.decode_s })), 3)
  samples = $Rounds
  samples_tok_s = @($warmSamples | ForEach-Object { $_.decode_tok_s })
}

$prefix = ("The quick brown fox jumps over the lazy dog. " * $PrefixRepeats)
Write-Host "3/4 long-prefix prefill (first request) ..."
$pref1 = Invoke-OllamaGenerate -Prompt ($prefix + " Reply only: A") -NumPredict 4
Write-Host "4/4 same prefix second request (prefix KV cache) ..."
$pref2 = Invoke-OllamaGenerate -Prompt ($prefix + " Reply only: B") -NumPredict 4

$prefixSpeedup = 0.0
if ($pref1.prompt_eval_s -gt 0 -and $pref2.prompt_eval_s -gt 0) {
  $prefixSpeedup = [math]::Round($pref1.prompt_eval_s / $pref2.prompt_eval_s, 2)
}

$gpuAfter = Get-GpuMemMiB
$gpuDeltaMiB = if ($null -ne $gpuBefore -and $null -ne $gpuAfter) { [math]::Round($gpuAfter - $gpuBefore, 1) } else { $null }
$gpuBudgetMiB = [math]::Round(7.89e9 / 1048576, 1)

$report = [PSCustomObject]@{
  model = $ModelName
  resource_budget = @{ vram_GB = 7.89; ram_ai_GB = 10.234; keep_alive = "30m"; num_parallel = 1; gpu_budget_MiB = $gpuBudgetMiB }
  gpu_memory = @{ before_MiB = $gpuBefore; after_MiB = $gpuAfter; delta_MiB = $gpuDeltaMiB; within_budget = if ($null -ne $gpuDeltaMiB) { $gpuDeltaMiB -le $gpuBudgetMiB } else { $null } }
  cold = $cold
  warm_decode = $warm
  prefix_first = $pref1
  prefix_repeat = $pref2
  prefix_prefill_speedup = $prefixSpeedup
  metrics_note = "decode_tok_s and sec_per_1k_output are the key cost numbers; prefix_prefill_speedup shows KV prefix reuse while model stays loaded."
}
$report | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $OutFile
Write-Host ""
Write-Host ("Warm decode: {0} tok/s | {1} s / 1K output tokens" -f $warm.decode_tok_s, $warm.sec_per_1k_output)
Write-Host ("Prompt prefill: {0} tok/s | repeat-request prefix speedup: {1}x" -f $pref1.prefill_tok_s, $prefixSpeedup)
Write-Host ("Cold load: {0} s (only paid once per 30m keep-alive window)" -f $cold.load_s)
if ($null -ne $gpuDeltaMiB) { Write-Host ("GPU used delta: {0} MiB (budget {1} MiB, within={2})" -f $gpuDeltaMiB, $gpuBudgetMiB, ($gpuDeltaMiB -le $gpuBudgetMiB)) }
Write-Host ("Report written: {0}" -f (Resolve-Path $OutFile))