param(
    [string]$Root = $(if ($PSScriptRoot) { (Resolve-Path (Join-Path $PSScriptRoot '..')).Path } else { (Get-Location).Path }),
    [string]$ImportId = 'f3bd26366f97cf0e4b5ce15bcefe7ff96c7f3be5296df82b9f9c84887d26f4a8'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$importDir = Join-Path $Root "artifacts/colab/imported_llm_pilot/$ImportId"
$inputZipPath = Join-Path $Root 'artifacts/colab/llm_pilot_input_bundle.zip'
$outDir = Join-Path $Root 'reports/generation'
$figureDir = Join-Path $Root 'reports/figures/phase06B'
New-Item -ItemType Directory -Force -Path $outDir,$figureDir | Out-Null

function Get-Sha256([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($Bytes))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}
function Read-ZipText($Archive, [string]$Name) {
    $entry = $Archive.GetEntry($Name)
    if (-not $entry) { throw "Missing ZIP entry: $Name" }
    $stream = $entry.Open()
    try { $reader = [IO.StreamReader]::new($stream,[Text.Encoding]::UTF8); try { return $reader.ReadToEnd() } finally { $reader.Dispose() } }
    finally { $stream.Dispose() }
}
function Get-PercentileNearestRank([double[]]$Values,[double]$Quantile) {
    if (-not $Values -or $Values.Count -eq 0) { return $null }
    $sorted = @($Values | Sort-Object)
    $index = [Math]::Max(0,[Math]::Ceiling($Quantile * $sorted.Count) - 1)
    return $sorted[$index]
}
function Get-MedianValue([double[]]$Values) {
    if (-not $Values -or $Values.Count -eq 0) { return $null }
    $sorted = @($Values | Sort-Object)
    $mid = [int][Math]::Floor($sorted.Count / 2)
    if (($sorted.Count % 2) -eq 1) { return $sorted[$mid] }
    return ($sorted[$mid - 1] + $sorted[$mid]) / 2.0
}

$outputManifestPath = Join-Path $importDir 'output_manifest.json'
$resultsPath = Join-Path $importDir 'results.jsonl'
$environmentPath = Join-Path $importDir 'environment.json'
$manifest = Get-Content $outputManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$envInfo = Get-Content $environmentPath -Raw -Encoding UTF8 | ConvertFrom-Json
$rawInput = [IO.File]::ReadAllBytes($inputZipPath)
if ((Get-Sha256 $rawInput) -ne $manifest.input_bundle_sha256) { throw 'Input bundle SHA-256 does not match output manifest' }
$inputArchive = [IO.Compression.ZipFile]::OpenRead($inputZipPath)
try {
    $inputManifest = Read-ZipText $inputArchive 'input_manifest.json' | ConvertFrom-Json
    $questionText = Read-ZipText $inputArchive 'pilot_questions.jsonl'
} finally { $inputArchive.Dispose() }
$questions = @($questionText -split "`r?`n" | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
if ($questions.Count -ne 8 -or $inputManifest.test_questions_included -ne $false -or $manifest.test_questions_included -ne $false) { throw 'Pilot question inventory is not exactly eight dev-only questions' }
if (@($questions | Where-Object { $_.split -ne 'dev' }).Count -gt 0) { throw 'Non-dev question found in input bundle' }
if (@($questions | Where-Object { $_.PSObject.Properties.Name -contains 'answerable' -or $_.PSObject.Properties.Name -contains 'expected_article_ids' -or $_.PSObject.Properties.Name -contains 'relevance_grades' -or $_.PSObject.Properties.Name -contains 'supporting_passages' }).Count -gt 0) { throw 'Reference annotation leaked into input bundle' }

$eligiblePath = Join-Path $Root 'artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl'
$eligibleIds = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($line in Get-Content $eligiblePath -Encoding UTF8) {
    if (-not $line.Trim()) { continue }
    $article = $line | ConvertFrom-Json
    if ($article.eligible_for_reliable_retrieval -eq $true -and $article.verification_status -ne 'ocr_pending') { [void]$eligibleIds.Add([string]$article.article_id) }
}
$passages = @($questions | ForEach-Object { $_.retrieved_passages })
$unknownPassages = @($passages | Where-Object { -not $eligibleIds.Contains([string]$_.article_id) })
if ($unknownPassages.Count) { throw "Non-eligible/OCR article appears in pilot context: $($unknownPassages.article_id -join ',')" }

$results = @(Get-Content $resultsPath -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
if ($results.Count -ne 48) { throw "Expected 48 result records (attempt rows); observed $($results.Count)" }
if (@($results | Where-Object { $_.question_id -notin $manifest.question_ids }).Count) { throw 'Result contains a question outside the manifest' }
$expectedRevisions = @{
    'Qwen/Qwen2.5-3B-Instruct' = 'aa8e72537993ba99e69dfaafa59ed015b17504d1'
    'Qwen/Qwen2.5-1.5B-Instruct' = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
}
foreach ($r in $results) { if ($r.model_revision -ne $expectedRevisions[$r.model_id]) { throw "Unexpected model revision on $($r.model_id)" } }

$comparison = @()
foreach ($group in ($results | Group-Object model_id,condition)) {
    $sample = @($group.Group)
    $successful = @($sample | Where-Object { [string]::IsNullOrWhiteSpace([string]$_.error) -and -not [string]::IsNullOrWhiteSpace([string]$_.generated_text) })
    $failed = $sample.Count - $successful.Count
    $gen = @($successful | ForEach-Object { [double]$_.generation_seconds })
    $speeds = @($successful | ForEach-Object { [double]$_.tokens_per_second })
    $inputTokens = @($successful | ForEach-Object { [double]$_.input_tokens })
    $outputTokens = @($successful | ForEach-Object { [double]$_.output_tokens })
    $vram = @($successful | Where-Object { $null -ne $_.gpu_peak_allocated_bytes } | ForEach-Object { [double]$_.gpu_peak_allocated_bytes })
    $load = @($successful | Where-Object { $null -ne $_.model_load_seconds } | Select-Object -ExpandProperty model_load_seconds -Unique)
    $comparison += [pscustomobject]@{
        model_id = $sample[0].model_id; model_revision = $sample[0].model_revision; condition = $sample[0].condition
        questions_attempted = $sample.Count; successful_generations = $successful.Count; failed_generations = $failed
        model_load_seconds = if ($load.Count) { [double]$load[0] } else { $null }
        generation_mean_seconds = if ($gen.Count) { ($gen | Measure-Object -Average).Average } else { $null }
        generation_median_seconds = if ($gen.Count) { Get-MedianValue $gen } else { $null }
        generation_p95_seconds = if ($gen.Count) { Get-PercentileNearestRank $gen 0.95 } else { $null }
        generated_tokens_per_second_mean = if ($speeds.Count) { ($speeds | Measure-Object -Average).Average } else { $null }
        input_tokens_mean = if ($inputTokens.Count) { ($inputTokens | Measure-Object -Average).Average } else { $null }
        output_tokens_mean = if ($outputTokens.Count) { ($outputTokens | Measure-Object -Average).Average } else { $null }
        gpu_peak_allocated_bytes_max = if ($vram.Count) { ($vram | Measure-Object -Maximum).Maximum } else { $null }
        error_summary = (@($sample | ForEach-Object { [string]$_.error } | Sort-Object -Unique) -join ' | ')
    }
}
$comparison | Export-Csv (Join-Path $outDir 'llm_pilot_comparison.csv') -NoTypeInformation -Encoding UTF8

$questionById = @{}
foreach ($q in $questions) { $questionById[[string]$q.question_id] = $q }
$qualitative = foreach ($r in $results) {
    $sourceQuestion = $questionById[[string]$r.question_id]
    [pscustomobject]@{
        question_id = $r.question_id; question = $sourceQuestion.question
        retrieved_article_ids = if ($r.condition -eq 'llm_only') { '' } else { (@($sourceQuestion.retrieved_passages | ForEach-Object { $_.article_id }) -join ';') }
        model_id = $r.model_id; model_revision = $r.model_revision; condition = $r.condition
        response_present = -not [string]::IsNullOrWhiteSpace([string]$r.generated_text); generated_text = $r.generated_text
        pertinence = ''; exactitude_textuelle = ''; fidelite_sources = ''; exhaustivite = ''; qualite_francais = ''
        citation_inventee = ''; assertion_non_soutenue = ''; contradiction_source = ''; abstention_oos = ''; refus_excessif = ''
        evaluation_status = if ([string]::IsNullOrWhiteSpace([string]$r.generated_text)) { 'non_evaluable_generation_failed' } else { 'human_review_pending' }
        error = $r.error
    }
}
$qualitative | Export-Csv (Join-Path $outDir 'llm_pilot_qualitative_analysis.csv') -NoTypeInformation -Encoding UTF8

# Honest count figure only: latency, quality, VRAM and hallucination figures are omitted when there are no successful generations.
$labels = @('3B · LLM seul','3B · RAG','3B · RAG + garde-fous','1.5B · LLM seul','1.5B · RAG','1.5B · RAG + garde-fous')
$svg = [Text.StringBuilder]::new()
[void]$svg.AppendLine('<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="520" viewBox="0 0 1050 520">')
[void]$svg.AppendLine('<rect width="100%" height="100%" fill="white"/><text x="525" y="35" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">Résultat technique du pilote Colab — 8 tentatives par configuration</text>')
[void]$svg.AppendLine('<text x="525" y="62" text-anchor="middle" font-family="Arial" font-size="14">Aucune génération achevée; valeurs de latence et qualité non mesurables</text>')
$i=0
foreach ($row in $comparison) {
    $y=100+($i*58); $lab=$labels[$i]
    [void]$svg.AppendLine("<text x='18' y='$($y+20)' font-family='Arial' font-size='14'>$lab</text>")
    [void]$svg.AppendLine("<rect x='270' y='$y' width='500' height='28' fill='#e7e9ed'/><rect x='270' y='$y' width='500' height='28' fill='#c85b42'/>")
    [void]$svg.AppendLine("<text x='785' y='$($y+20)' font-family='Arial' font-size='14'>succès $($row.successful_generations) / échecs $($row.failed_generations)</text>")
    $i++
}
[void]$svg.AppendLine('<rect x="275" y="468" width="18" height="18" fill="#c85b42"/><text x="301" y="483" font-family="Arial" font-size="13">Échec au chargement ou au smoke test; type exception non exporte</text></svg>')
[IO.File]::WriteAllText((Join-Path $figureDir 'pilot_generation_failures.svg'),$svg.ToString(),[Text.Encoding]::UTF8)

$successCount = @($results | Where-Object { [string]::IsNullOrWhiteSpace([string]$_.error) -and -not [string]::IsNullOrWhiteSpace([string]$_.generated_text) }).Count
Write-Output "Imported bundle: $ImportId"
Write-Output "Attempts: $($results.Count); successful: $successCount; failed: $($results.Count-$successCount)"
Write-Output "Comparative CSV: $(Join-Path $outDir 'llm_pilot_comparison.csv')"
Write-Output "Qualitative CSV: $(Join-Path $outDir 'llm_pilot_qualitative_analysis.csv')"
Write-Output "Count figure: $(Join-Path $figureDir 'pilot_generation_failures.svg')"
