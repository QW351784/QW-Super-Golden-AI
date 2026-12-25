param(
  [string]$ModelName = "qw-hybrid-4060-ollama",
  [string]$BaseUrl = "http://127.0.0.1:11434",
  [int[]]$Candidates = @(12, 14, 16, 18, 20, 22, 24, 26),
  [double]$MinGpuDeltaGB = 6.35,
  [double]$MaxGpuDeltaGB = 6.50,
  [int]$DecodeTokens = 24,
  [switch]$ApplyBest,
  [string]$OutFile = "ollama_tune_report.json"
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { throw "ollama not found" }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "nvidia-smi not found" }

function Get-GpuUsedMiB {
  $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
  if (-not $out) { return $null }
  return [double]$out
}

function Invoke-Generate {
  param([int]$NumGpu, [int]$NumPredict, [string]$Prompt)
  $body = @{
    model = $ModelName
    prompt = $Prompt
    stream = $false
    keep_alive = "30m"
    options = @{ num_gpu = $NumGpu; num_predict = $NumPredict; temperature = 0.0; seed = 42 }
  } | ConvertTo-Json -Depth 5
  return Invoke-RestMethod -Method Post -Uri "$BaseUrl/api/generate" -Body $body -ContentType "application/json"
}

# Stop any loaded runner so the baseline excludes model VRAM.
try { & ollama stop $ModelName 2>$null | Out-Null } catch {}
Start-Sleep -Seconds 2
$baselineMiB = Get-GpuUsedMiB
if ($null -eq $baselineMiB) { throw "Cannot read nvidia-smi memory.used" }
Write-Host ("GPU baseline: {0} MiB; allowed model delta: {1:F2}..{2:F2} GB" -f $baselineMiB, $MinGpuDeltaGB, $MaxGpuDeltaGB)

$rows = @()
foreach ($g in $Candidates) {
  Write-Host ("Testing num_gpu={0} ..." -f $g)
  $row = [ordered]@{
    num_gpu = $g
    gpu_delta_GB = $null
    decode_tok_s = $null
    accepted = $false
    note = ""
  }
  try {
    try { & ollama stop $ModelName 2>$null | Out-Null } catch {}
    Start-Sleep -Seconds 1
    $null = Invoke-Generate -NumGpu $g -NumPredict 1 -Prompt "Reply only: OK"
    $usedMiB = Get-GpuUsedMiB
    $deltaGB = [math]::Round((($usedMiB - $baselineMiB) * 1048576.0) / 1e9, 3)
    $row.gpu_delta_GB = $deltaGB
    if ($deltaGB -gt $MaxGpuDeltaGB) {
      $row.note = "over_max_vram_budget"
    } elseif ($deltaGB -lt $MinGpuDeltaGB) {
      $row.note = "under_min_gpu_use_ram_would_rise"
    } else {
      $r = Invoke-Generate -NumGpu $g -NumPredict $DecodeTokens -Prompt "Write a concise numbered list about local LLM inference."
      $evCount = [int]$r.eval_count
      $evDur = [double]$r.eval_duration / 1e9
      if ($evCount -gt 0 -and $evDur -gt 0) {
        $row.decode_tok_s = [math]::Round($evCount / $evDur, 2)
        $row.accepted = $true
        $row.note = "ok"
      } else {
        $row.note = "no_eval_timing"
      }
    }
  } catch {
    $row.note = "load_failed: " + $_.Exception.Message
  }
  $rows += [PSCustomObject]$row
  try { & ollama stop $ModelName 2>$null | Out-Null } catch {}
}

$accepted = @($rows | Where-Object { $_.accepted -and $null -ne $_.decode_tok_s } | Sort-Object decode_tok_s -Descending)
$best = if ($accepted.Count -gt 0) { $accepted[0] } else { $null }

$report = [PSCustomObject]@{
  model = $ModelName
  gpu_baseline_MiB = $baselineMiB
  constraints = @{
    min_gpu_delta_GB = $MinGpuDeltaGB
    max_gpu_delta_GB = $MaxGpuDeltaGB
    note = "Keeps GPU within the 7.89GB budget window; changes only layer split (num_gpu), not model/context/KV/batch."
  }
  candidates = $rows
  best = $best
}
$report | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $OutFile
Write-Host ""
$rows | Format-Table num_gpu, gpu_delta_GB, decode_tok_s, accepted, note -AutoSize
if ($null -ne $best) {
  Write-Host ("Best num_gpu={0}: {1} tok/s, GPU delta {2}GB" -f $best.num_gpu, $best.decode_tok_s, $best.gpu_delta_GB)
  Write-Host ("Apply: change 'PARAMETER num_gpu {0}' in Modelfile, rerun ollama create {1} -f Modelfile.ollama" -f $best.num_gpu, $ModelName)
  if ($ApplyBest) {
    $mf = Join-Path (Get-Location) "Modelfile.ollama"
    if (-not (Test-Path -LiteralPath $mf)) {
      Write-Warning "未找到 $mf；先用 deploy_ollama_windows.ps1 生成 Modelfile。"
    } else {
      $text = Get-Content -Raw -LiteralPath $mf
      $newLine = "PARAMETER num_gpu " + [string]$best.num_gpu
      if ($text -match '(?m)^PARAMETER\s+num_gpu\s+\d+\s*$') {
        $text = [regex]::Replace($text, '(?m)^PARAMETER\s+num_gpu\s+\d+\s*$', $newLine)
      } else {
        $text = $text.TrimEnd() + "`n" + $newLine + "`n"
      }
      Set-Content -LiteralPath $mf -Value $text -Encoding UTF8
      & ollama create $ModelName -f $mf
      Write-Host ("已自动写入 {0} 并重建 {1}；资源预算不变。" -f $mf, $ModelName)
    }
  }
} else {
  Write-Host "No candidate fit the 6.35..6.50GB GPU delta window. Check baseline apps using VRAM and rerun."
}
Write-Host ("Report written: {0}" -f (Resolve-Path $OutFile))