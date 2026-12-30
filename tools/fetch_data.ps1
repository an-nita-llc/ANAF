# ============================================================
#  fetch_data.ps1 -- ANAF public dataset ingestion pipeline
#
#  Downloads open-licensed public datasets, cleans them (drops
#  rows with missing values), min-max normalizes every numeric
#  column to [0.0, 1.0], and writes:
#
#    - a raw reference CSV (human-readable units)
#    - a normalized CSV ready for `load_csv` training
#    - a next-value pairs CSV for prediction tasks
#    - scaling_params.json (min/max metadata for inference-time
#      normalization of real-world inputs)
#    - an entry in datasets/SOURCES.md (URL, date, license)
#
#  Why normalize: unnormalized inputs destabilize ReLU training
#  (see the dying-ReLU warning in africa/docs/ARCHITECTURE.md).
#
#  Usage (from anywhere):
#      powershell -ExecutionPolicy Bypass -File tools\fetch_data.ps1
#
#  Sources (all free, no API keys):
#    - Open-Meteo archive API .... CC-BY 4.0 (attribution required)
#
#  To extend: add a new fetch block below following the same
#  pattern (fetch -> clean -> normalize -> write -> document).
# ============================================================

$ErrorActionPreference = "Stop"

# Repo root (script lives in tools/)
$root  = Split-Path -Parent $PSScriptRoot
$dsDir = Join-Path $root "africa\datasets"
$macroDir = Join-Path $dsDir "african_macro"
New-Item -ItemType Directory -Force -Path $macroDir | Out-Null

# ---------- helpers ----------

function Get-MinMax($values) {
    $m = $values | Measure-Object -Minimum -Maximum -Average
    return @{ Min = $m.Minimum; Max = $m.Maximum; Avg = $m.Average }
}

function Write-Norm($value, $min, $max) {
    if ($max -le $min) { return 0.5 }
    return [math]::Round(($value - $min) / ($max - $min), 6)
}

# ---------- Source 1: Open-Meteo archive (Monrovia, Liberia) ----------
# Daily temperature + precipitation for 2024. Free, no key, CC-BY 4.0.

$lat = "6.3005"; $lon = "-10.7969"
$start = "2024-01-01"; $end = "2024-12-31"
$url = "https://archive-api.open-meteo.com/v1/archive" +
       "?latitude=$lat&longitude=$lon" +
       "&start_date=$start&end_date=$end" +
       "&daily=temperature_2m_mean,precipitation_sum" +
       "&timezone=Africa%2FMonrovia"

Write-Host "Fetching Open-Meteo archive: Monrovia $start..$end"
$w = Invoke-RestMethod -Uri $url -TimeoutSec 60

$time   = $w.daily.time
$temp   = $w.daily.temperature_2m_mean
$precip = $w.daily.precipitation_sum

# Clean: keep only rows where every value is present
$rows = @()
for ($i = 0; $i -lt $time.Count; $i++) {
    if ($null -ne $temp[$i] -and $null -ne $precip[$i]) {
        $rows += [pscustomobject]@{
            date   = $time[$i]
            temp   = [double]$temp[$i]
            precip = [double]$precip[$i]
        }
    }
}
Write-Host "Complete rows kept: $($rows.Count) / $($time.Count)"
if ($rows.Count -lt 30) { throw "Too few complete rows -- refusing to write a broken dataset." }

# Normalization statistics (temperature is the prediction target)
$tStats = Get-MinMax ($rows.temp   | ForEach-Object { $_ })
$pStats = Get-MinMax ($rows.precip | ForEach-Object { $_ })
$normTemp = $rows | ForEach-Object { Write-Norm $_.temp $tStats.Min $tStats.Max }
$normPrec = $rows | ForEach-Object { Write-Norm $_.precip $pStats.Min $pStats.Max }

# Mean-prediction baseline MSE on normalized temperature (the bar any
# model must beat to prove it learned something)
$meanNorm = ($normTemp | Measure-Object -Average).Average
$baseline = ($normTemp | ForEach-Object { [math]::Pow($_ - $meanNorm, 2) } | Measure-Object -Average).Average
Write-Host ("Mean-prediction baseline MSE (normalized temp): {0:F6}" -f $baseline)

# Output 1: raw reference CSV
$rawPath = Join-Path $macroDir "monrovia_weather_2024.csv"
$rawLines = @("date,temp_c,precip_mm")
foreach ($r in $rows) { $rawLines += ("{0},{1:F2},{2:F2}" -f $r.date, $r.temp, $r.precip) }
Set-Content -Path $rawPath -Value $rawLines
Write-Host "Wrote $rawPath"

# Output 2: normalized CSV for load_csv training
$normPath = Join-Path $macroDir "monrovia_weather_2024_norm.csv"
$normLines = @("temp_norm,precip_norm")
for ($i = 0; $i -lt $rows.Count; $i++) {
    $normLines += ("{0:F6},{1:F6}" -f $normTemp[$i], $normPrec[$i])
}
Set-Content -Path $normPath -Value $normLines
Write-Host "Wrote $normPath"

# Output 3: next-day temperature pairs (today -> tomorrow)
$pairsPath = Join-Path $macroDir "monrovia_temp_pairs.csv"
$pairLines = @("temp_t,temp_next")
for ($i = 0; $i -lt $rows.Count - 1; $i++) {
    $pairLines += ("{0:F6},{1:F6}" -f $normTemp[$i], $normTemp[$i + 1])
}
Set-Content -Path $pairsPath -Value $pairLines
Write-Host "Wrote $pairsPath ($($rows.Count - 1) pairs)"

# Output 4: scaling metadata for inference-time normalization
$paramsPath = Join-Path $macroDir "scaling_params.json"
$params = @"
{
  "source": "open-meteo-archive",
  "location": "Monrovia, Liberia ($lat, $lon)",
  "period": "$start..$end",
  "temperature_c": { "min": $([math]::Round($tStats.Min, 3)), "max": $([math]::Round($tStats.Max, 3)) },
  "precipitation_mm": { "min": $([math]::Round($pStats.Min, 3)), "max": $([math]::Round($pStats.Max, 3)) },
  "normalization": "min-max to [0,1]: norm = (value - min) / (max - min)",
  "mean_prediction_baseline_mse": $([math]::Round($baseline, 6))
}
"@
Set-Content -Path $paramsPath -Value $params
Write-Host "Wrote $paramsPath"

# ---------- Sources.md (regenerated by this script) ----------
$today = Get-Date -Format "yyyy-MM-dd"
$sources = @"
# Dataset Sources

Every dataset committed to this repository is listed here with its
exact source, retrieval date, and license. Only open licenses are
accepted (CC0, CC-BY 4.0, public domain, MIT).

## Open-Meteo Archive API -- Monrovia, Liberia weather (2024)

- **URL:** $url
- **Retrieved:** $today (via tools/fetch_data.ps1)
- **License:** CC-BY 4.0 -- attribution: "Weather data by Open-Meteo.com"
- **Files:** monrovia_weather_2024.csv (raw),
  monrovia_weather_2024_norm.csv (normalized),
  monrovia_temp_pairs.csv (next-day pairs),
  scaling_params.json (min/max metadata)

## Fisher Iris

- **URL:** https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
- **License:** Public domain (Fisher, 1936; seaborn-data mirror)
- **Files:** iris.csv (raw), iris_onehot.csv (one-hot targets)

---
*Re-run "powershell -ExecutionPolicy Bypass -File tools\fetch_data.ps1"
to refresh the Open-Meteo data.*
"@
$sourcesPath = Join-Path $dsDir "SOURCES.md"
Set-Content -Path $sourcesPath -Value $sources
Write-Host "Wrote $sourcesPath"

Write-Host ""
Write-Host "Pipeline complete. Train with:"
Write-Host "  anaf.exe africa\models\weather\predict_temp.anaf"
