# ============================================================
#  test_qa.ps1 -- honest held-out evaluation for the QA model
#
#  Pipes each held-out question (phrasings Africa never saw in
#  training) into the QA model and checks its answer against
#  the expected substring in africa_qa_test.txt.
#
#  Run: powershell -ExecutionPolicy Bypass -File tools\test_qa.ps1
# ============================================================

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

# Locate the interpreter (Windows: anaf.exe, else: anaf)
$anaf = Join-Path $root "anaf.exe"
if (-not (Test-Path $anaf)) { $anaf = Join-Path $root "anaf" }
if (-not (Test-Path $anaf)) { throw "anaf binary not found -- build it first (see README)" }

$testFile = Join-Path $root "africa\datasets\qa\africa_qa_test.txt"
$testLines = Get-Content $testFile | Where-Object { $_ -and $_ -notmatch "^#" }

$questions = @(); $expects = @()
foreach ($l in $testLines) {
    $parts = $l -split "\|", 2
    $questions += $parts[0]
    $expects += $parts[1]
}

$model = Join-Path $root "africa\models\qa\qa.anaf"
$piped = ($questions -join "`n") + "`nquit`n"
$out = $piped | & $anaf $model 2>&1 | Out-String

# Walk the transcript. In piped mode there is no echo, so each
# question's answer lands ON THE SAME LINE as its prompt:
#   [you] > [africa] <answer>  (NN% confident)
# Every "[you] >" line is therefore one question + one answer.
$outLines = $out -split "`n"
$pass = 0; $fail = 0; $qi = 0
foreach ($ln in $outLines) {
    if (-not $ln.StartsWith("[you] >")) { continue }
    if ($qi -ge $questions.Count) { break }
    if ($ln.Contains($expects[$qi])) {
        $pass++
        Write-Host "PASS: $($questions[$qi])"
    } else {
        $fail++
        Write-Host "FAIL: $($questions[$qi])"
        Write-Host "      expected: $($expects[$qi])"
        Write-Host "      got:      $($ln.Trim())"
    }
    $qi++
}

Write-Host ""
Write-Host "Held-out accuracy: $pass/$($questions.Count)"
if ($fail -gt 0) {
    Write-Host "Some held-out questions failed."
    exit 1
}
if ($qi -lt $questions.Count) {
    Write-Host "Evaluation incomplete (transcript ended early)."
    exit 1
}
Write-Host "All held-out questions answered correctly."
