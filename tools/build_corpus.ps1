# ============================================================
#  build_corpus.ps1 -- builds the character-level training corpus (v0.9)
#
#  Concatenates every .anaf file in the repository (deterministic
#  sorted order) into africa/datasets/anaf_corpus.txt -- Africa's
#  first homework: learning to speak its own language.
#
#  Run from anywhere:  powershell -ExecutionPolicy Bypass -File tools\build_corpus.ps1
#
#  The corpus is committed so CI trains on identical bytes.
# ============================================================

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $root "africa\datasets\anaf_corpus.txt"

$files = Get-ChildItem -Path $root -Recurse -Filter *.anaf |
    Where-Object { $_.FullName -notmatch '\\\.git\\' } |
    Sort-Object FullName

if (-not $files) { throw "no .anaf files found -- nothing to build" }

$sb = New-Object System.Text.StringBuilder
foreach ($f in $files) {
    $raw = Get-Content -Raw -Path $f.FullName
    # Normalize line endings to LF so the corpus is byte-identical on
    # every checkout and platform (the engine drops '\r' anyway, but a
    # deterministic corpus file must not depend on git/OS normalization).
    $raw = $raw -replace "`r`n", "`n"
    $raw = $raw -replace "`r", "`n"
    [void]$sb.Append($raw)
    [void]$sb.Append("`n")
}

$text = $sb.ToString()
$total = $text.Length
if ($total -gt 262144) {
    throw "corpus would be $total characters -- exceeds the engine's 262144-character MAX_GEN_CHARS limit"
}

# UTF-8 without BOM, LF endings: the bytes committed are the bytes trained on.
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($out, $text, $utf8NoBom)
Write-Host "built $out -- $($files.Count) files, $total characters (LF, no BOM)"
