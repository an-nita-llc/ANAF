# ============================================================
#  build_qa_dataset.ps1 -- generates Africa's word Q&A dataset
#
#  From the knowledge base below (answers + question templates)
#  this script builds:
#
#    africa/datasets/qa/africa_qa.vocab    word + answer tables
#    africa/datasets/qa/africa_qa_train.csv  multi-hot questions
#                                           + one-hot answers
#    africa/datasets/qa/africa_qa_test.txt  HELD-OUT phrasings
#                                           (never trained on)
#
#  To teach Africa more: add answers/questions to $KB below
#  (the LAST entry must stay the fallback), re-run this script,
#  then update the numbers printed at the end inside
#  africa/models/qa/qa.anaf.
#
#  Limits enforced (anaf.c): <= 512 words (MAX_DIM), <= 32 answers
#  (MAX_ANSWERS), words + answers <= 512 CSV columns (MAX_CSV_COLS).
# ============================================================

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$qaDir = Join-Path $root "africa\datasets\qa"
New-Item -ItemType Directory -Force -Path $qaDir | Out-Null

# ---------- Knowledge base ----------
# a = answer text shown to users; q = question templates that
# should retrieve it. Question words form the vocabulary
# (letters only, lowercased automatically).
$KB = @(
    @{ a = "hello! i am anaf, a small neural network -- ask me about liberia or africa";
       q = @("hello", "hi", "hello there", "who are you", "what are you") },

    @{ a = "monrovia is the capital of liberia";
       q = @("what is the capital of liberia", "capital of liberia", "which is the capital", "tell me the capital of liberia") },

    @{ a = "liberia is a country in west africa on the atlantic coast";
       q = @("where is liberia", "what country is liberia", "where is west africa", "tell me where liberia is") },

    @{ a = "the liberian flag is red white and blue with a white star";
       q = @("what does the flag of liberia look like", "tell me about the flag of liberia", "what does the liberian flag look like") },

    @{ a = "english is the official language of liberia";
       q = @("what language do people speak in liberia", "what is the official language", "which language is official in liberia", "tell me about the language of liberia") },

    @{ a = "liberia gained independence in 1847";
       q = @("when did liberia gain independence", "what year was independence in liberia", "tell me about independence in liberia", "liberia won its freedom in 1847") },

    @{ a = "the currency of liberia is the liberian dollar";
       q = @("what is the currency of liberia", "what money does liberia use", "tell me about the currency of liberia", "what is the liberian dollar") },

    @{ a = "liberia was founded by freed slaves from america";
       q = @("who founded liberia", "how was liberia founded", "tell me about the founding of liberia", "why was liberia founded") },

    @{ a = "liberia has about 5 million people";
       q = @("how many people live in liberia", "what is the population of liberia", "tell me about the population of liberia") },

    @{ a = "the mesurado river flows through monrovia";
       q = @("what river flows through monrovia", "tell me about rivers in liberia", "name a river in liberia") },

    @{ a = "the niger and congo rivers are great african rivers";
       q = @("what are the great rivers of africa", "name african rivers", "which rivers are in africa") },

    @{ a = "kilimanjaro is the highest mountain in africa";
       q = @("what is the highest mountain in africa", "which mountain is the highest", "tell me about mountains in africa") },

    @{ a = "the sahara desert lies in north africa";
       q = @("what desert is in north africa", "name the desert in africa") },

    @{ a = "liberia has fifteen counties";
       q = @("how many counties does liberia have", "name the counties of liberia", "tell me about counties in liberia") },

    @{ a = "montserrado is the most populous county of liberia and contains monrovia";
       q = @("what is the largest county in liberia", "which county is monrovia in", "tell me about montserrado county", "what is montserrado") },

    @{ a = "nimba county in northern liberia is known for iron ore mining";
       q = @("tell me about nimba county", "where is nimba county", "what is nimba county known for", "what is nimba") },

    @{ a = "lofa county is in northern liberia and farms rice";
       q = @("where is lofa county", "tell me about lofa county", "what is lofa") },

    @{ a = "grand bassa is a coastal county and buchanan is its capital";
       q = @("tell me about grand bassa county", "what is the capital of grand bassa", "which county is buchanan in", "what is grand bassa") },

    @{ a = "kpelle bassa and vai are widely spoken local languages of liberia";
       q = @("which local languages are spoken in liberia", "name the local languages of liberia", "tell me about local languages in liberia") },

    @{ a = "the nile is the longest river in africa";
       q = @("what is the longest river in africa", "which river is the longest in africa", "tell me about the nile river") },

    @{ a = "lake piso is the largest lake in liberia";
       q = @("what is the largest lake in liberia", "tell me about lake piso", "where is lake piso") },

    @{ a = "mount wuteve is the highest point in liberia";
       q = @("what is the highest peak in liberia", "which peak is the highest in liberia", "tell me about mount wuteve") },

    @{ a = "providence island is where freed settlers landed in 1822";
       q = @("what is providence island", "tell me about providence island", "where did the first settlers land in liberia") },

    @{ a = "rubber and cocoa are major export crops of liberia";
       q = @("what are the main crops of liberia", "what does liberia export", "tell me about farming in liberia", "is rubber grown in liberia") },

    @{ a = "you are welcome -- ask me more about liberia or africa";
       q = @("thank you", "thanks", "thank you africa") },

    @{ a = "i am doing well -- every training run makes me smarter";
       q = @("how are you", "are you okay", "how is africa today") },

    @{ a = "algeria is the largest country in africa";
       q = @("what is the largest country in africa", "which african country is the biggest", "name the biggest country in africa") },

    # LAST entry must be the fallback (trained on all-zero rows)
    @{ a = "i do not know that yet -- ask about the capital flag language counties rivers mountains desert nile or say hello";
       q = @() }
)

# Fallback training rows: every word here is OUTSIDE the
# vocabulary, so each row is an all-zero multi-hot vector and
# trains the fallback answer.
$fallbackQuestions = @(
    "quantum physics equation",
    "algebra homework problem",
    "stock market today",
    "recipe for chocolate cake",
    "who won the football game",
    "what is the price of bitcoin"
)

# Held-out test phrasings (NOT in the training set) -- honest
# generalization check. Format: question|expected answer substring
$heldOut = @(
    "which city is the capital of liberia|monrovia is the capital of liberia",
    "hi africa|hello! i am anaf",
    "when did liberia gain freedom|liberia gained independence in 1847",
    "independence day in liberia|liberia gained independence in 1847",
    "name the tallest mountain in africa|kilimanjaro is the highest mountain in africa",
    "what desert is in africa|the sahara desert lies in north africa",
    "which rivers are great in africa|the niger and congo rivers are great african rivers",
    "who are you tell me|hello! i am anaf",
    "describe the flag of liberia|the liberian flag is red white and blue",
    "what is the boiling point of water|i do not know that yet",
    "how many counties are in liberia|liberia has fifteen counties",
    "tell me about montserrado|montserrado is the most populous county",
    "what county is monrovia in|montserrado is the most populous county",
    "name the longest river in africa|the nile is the longest river in africa",
    "where is lake piso in liberia|lake piso is the largest lake in liberia",
    "name the highest peak in liberia|mount wuteve is the highest point in liberia",
    "which languages are spoken in liberia|kpelle bassa and vai are widely spoken",
    "what did settlers land on in 1822|providence island is where freed settlers landed",
    "does liberia grow rubber|rubber and cocoa are major export crops",
    "thank you very much|you are welcome",
    "are you okay today|i am doing well",
    "what is the biggest country in africa|algeria is the largest country in africa"
)

# ---------- Guards ----------
if ($KB.Count -gt 32) { throw "knowledge base has $($KB.Count) answers -- max is 32" }
if ($KB[$KB.Count - 1].q.Count -ne 0) { throw "the LAST knowledge base entry must be the fallback (no question templates)" }

# ---------- Build vocabulary from question words ----------
$wordSet = @{}
foreach ($entry in $KB) {
    foreach ($q in $entry.q) {
        foreach ($w in ($q -split "[^a-z]+")) {
            if ($w) { $wordSet[$w] = $true }
        }
    }
}
$words = @($wordSet.Keys | Sort-Object)
if ($words.Count -gt 512) { throw "vocabulary too large: $($words.Count) words (max 512) -- trim question templates" }

$wordMap = @{}
for ($i = 0; $i -lt $words.Count; $i++) { $wordMap[$words[$i]] = $i }

$K = $KB.Count
$cols = $words.Count + $K
if ($cols -gt 512) { throw "too many CSV columns: $cols (max 512)" }

# ---------- Write vocabulary file ----------
$vocabPath = Join-Path $qaDir "africa_qa.vocab"
$vocabLines = @("# africa_qa.vocab -- generated by tools/build_qa_dataset.ps1", "[words]")
for ($i = 0; $i -lt $words.Count; $i++) { $vocabLines += "$i`t$($words[$i])" }
$vocabLines += "[answers]"
for ($i = 0; $i -lt $KB.Count; $i++) { $vocabLines += "$i`t$($KB[$i].a)" }
Set-Content -Path $vocabPath -Value $vocabLines
Write-Host "Wrote $vocabPath ($($words.Count) words, $K answers)"

# ---------- Write training CSV (multi-hot questions, one-hot answers) ----------
$csvPath = Join-Path $qaDir "africa_qa_train.csv"
$csvLines = @()
foreach ($i in 0..($KB.Count - 1)) {
    foreach ($q in $KB[$i].q) {
        $cells = New-Object string[] $cols
        for ($c = 0; $c -lt $cols; $c++) { $cells[$c] = "0" }
        foreach ($w in ($q -split "[^a-z]+")) {
            if ($w -and $wordMap.ContainsKey($w)) { $cells[$wordMap[$w]] = "1" }
        }
        $cells[$words.Count + $i] = "1"
        $csvLines += ($cells -join ",")
    }
}
$fallbackIdx = $KB.Count - 1
foreach ($q in $fallbackQuestions) {
    $cells = New-Object string[] $cols
    for ($c = 0; $c -lt $cols; $c++) { $cells[$c] = "0" }
    $cells[$words.Count + $fallbackIdx] = "1"
    $csvLines += ($cells -join ",")
}
Set-Content -Path $csvPath -Value $csvLines
Write-Host "Wrote $csvPath ($($csvLines.Count) rows x $cols columns)"

# ---------- Write held-out test file ----------
$testPath = Join-Path $qaDir "africa_qa_test.txt"
Set-Content -Path $testPath -Value ($heldOut | Where-Object { $_ -and $_ -notmatch "^#" })
Write-Host "Wrote $testPath ($($heldOut.Count) held-out questions)"

# ---------- Report ----------
Write-Host ""
Write-Host "Update africa/models/qa/qa.anaf with these exact numbers:"
Write-Host "  init Africa [$($words.Count) -> 48 -> $K]"
Write-Host "  load_csv questions, answers `"$($csvPath.Replace($root, '.'))`" $($words.Count)"
Write-Host ""
Write-Host "Then evaluate honestly:"
Write-Host "  powershell -ExecutionPolicy Bypass -File tools\test_qa.ps1"
