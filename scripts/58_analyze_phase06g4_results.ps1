param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string]$RunSha256 = 'b12ae682945aff4ff4ea78ceffc7c602d8cb7b4fc7ef57c39a90425d30dd7a1e'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-Sha256([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($Bytes))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}
function Read-ZipText([string]$ZipPath, [string]$Member) {
    $zip = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $entry = $zip.GetEntry($Member)
        if (-not $entry) { throw "Missing ZIP member $Member in $ZipPath" }
        $reader = [IO.StreamReader]::new($entry.Open(), [Text.Encoding]::UTF8)
        try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
    } finally { $zip.Dispose() }
}
function Assert-ZipManifestHashes([string]$ZipPath, [string]$ManifestName) {
    $zip = [IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $manifestEntry = $zip.GetEntry($ManifestName)
        if (-not $manifestEntry) { throw "Missing $ManifestName in $ZipPath" }
        $reader = [IO.StreamReader]::new($manifestEntry.Open(), [Text.Encoding]::UTF8)
        try { $manifest = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        foreach ($member in $manifest.members.PSObject.Properties) {
            $entry = $zip.GetEntry($member.Name)
            if (-not $entry) { throw "Manifest member missing from ZIP: $($member.Name)" }
            $memory = [IO.MemoryStream]::new()
            $stream = $entry.Open()
            try { $stream.CopyTo($memory); $bytes = $memory.ToArray() } finally { $stream.Dispose(); $memory.Dispose() }
            if ($bytes.Length -ne $member.Value.size -or (Get-Sha256 $bytes) -ne $member.Value.sha256) { throw "Manifest size/SHA mismatch for $($member.Name) in $ZipPath" }
        }
        return $manifest
    } finally { $zip.Dispose() }
}
function Get-Mean($Values) {
    $values = @($Values | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ })
    if (-not $values.Count) { return $null }
    return ($values | Measure-Object -Average).Average
}
function Get-Median($Values) {
    $values = @($Values | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ } | Sort-Object)
    if (-not $values.Count) { return $null }
    $mid = [int][math]::Floor($values.Count / 2)
    if ($values.Count % 2) { return $values[$mid] }
    return (($values[$mid - 1] + $values[$mid]) / 2)
}
function Get-P95NearestRank($Values) {
    $values = @($Values | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ } | Sort-Object)
    if (-not $values.Count) { return $null }
    $index = [math]::Max(0, [int][math]::Ceiling(0.95 * $values.Count) - 1)
    return $values[$index]
}
function New-BarSvg([string]$Path, [string]$Title, [string[]]$Labels, [double[]]$Values, [string]$YAxis, [double]$MaxValue, [string]$Color = '#386cb0') {
    $width = 980; $height = 520; $left = 90; $right = 30; $top = 82; $bottom = 100
    $plotW = $width - $left - $right; $plotH = $height - $top - $bottom
    $barSlot = $plotW / [math]::Max(1, $Values.Count); $barW = [math]::Min(70, $barSlot * 0.58)
    $svg = [Collections.Generic.List[string]]::new()
    $svg.Add("<svg xmlns='http://www.w3.org/2000/svg' width='$width' height='$height' viewBox='0 0 $width $height'>")
    $svg.Add("<rect width='100%' height='100%' fill='white'/><text x='490' y='42' text-anchor='middle' font-family='Arial' font-size='22' font-weight='bold'>$([Security.SecurityElement]::Escape($Title))</text>")
    $svg.Add("<line x1='$left' y1='$top' x2='$left' y2='$($top+$plotH)' stroke='#333'/><line x1='$left' y1='$($top+$plotH)' x2='$($left+$plotW)' y2='$($top+$plotH)' stroke='#333'/>")
    for ($tick=0; $tick -le 4; $tick++) {
        $v = $MaxValue * $tick / 4; $y = $top + $plotH - $plotH * $tick / 4
        $svg.Add("<line x1='$left' y1='$y' x2='$($left+$plotW)' y2='$y' stroke='#e6e6e6'/><text x='$($left-12)' y='$($y+5)' text-anchor='end' font-family='Arial' font-size='13'>$([math]::Round($v,1))</text>")
    }
    for ($i=0; $i -lt $Values.Count; $i++) {
        $x = $left + $i * $barSlot + ($barSlot - $barW) / 2
        $barH = if ($MaxValue -gt 0) { $plotH * $Values[$i] / $MaxValue } else { 0 }
        $y = $top + $plotH - $barH
        $svg.Add("<rect x='$x' y='$y' width='$barW' height='$barH' fill='$Color'/><text x='$($x+$barW/2)' y='$($y-8)' text-anchor='middle' font-family='Arial' font-size='13'>$([math]::Round($Values[$i],1))</text>")
        $label = [Security.SecurityElement]::Escape($Labels[$i])
        $svg.Add("<text x='$($x+$barW/2)' y='$($top+$plotH+24)' text-anchor='middle' font-family='Arial' font-size='13'>$label</text>")
    }
    $svg.Add("<text x='22' y='$($top+$plotH/2)' transform='rotate(-90 22 $($top+$plotH/2))' text-anchor='middle' font-family='Arial' font-size='14'>$([Security.SecurityElement]::Escape($YAxis))</text><text x='490' y='500' text-anchor='middle' font-family='Arial' font-size='12'>Huit questions dev candidates appariées; observations exploratoires</text></svg>")
    [IO.File]::WriteAllText($Path, ($svg -join "`n"), [Text.UTF8Encoding]::new($false))
}

$colab = Join-Path $Root 'artifacts/colab'
$inputZip = Join-Path $colab 'phase06g4_g0_g4_input_bundle.zip'
$initialZip = Join-Path $colab 'phase06g4_g0_g4_output_bundle.zip'
$completedZip = Join-Path $colab 'phase06g4_g0_g4_output_bundle_with_provenance.zip'
$importDir = Join-Path $colab "imported_phase06g4/$RunSha256"
$importedRowsPath = Join-Path $importDir 'phase06g4_results.jsonl'
$runManifestPath = Join-Path $importDir 'run_manifest.json'
$inputSha = Get-Sha256 ([IO.File]::ReadAllBytes($inputZip))
$initialSha = Get-Sha256 ([IO.File]::ReadAllBytes($initialZip))
$completedSha = Get-Sha256 ([IO.File]::ReadAllBytes($completedZip))
if ($inputSha -ne 'f6d2758b143e36eb8cbbe106cd610d764ee2b5bf268326a5ac21ed8e949a7ae6') { throw 'Original input ZIP SHA mismatch' }
if ($completedSha -ne $RunSha256) { throw 'Completed output ZIP SHA does not match requested imported run' }
if ((Get-Sha256 ([IO.File]::ReadAllBytes((Join-Path $importDir 'original_output_bundle.zip')))) -ne $RunSha256) { throw 'Imported original_output_bundle.zip SHA mismatch' }

$inputManifest = Assert-ZipManifestHashes $inputZip 'bundle_manifest.json'
$initialManifest = (Read-ZipText $initialZip 'run_manifest.json') | ConvertFrom-Json
$completedManifest = Assert-ZipManifestHashes $completedZip 'run_manifest.json'
$importManifest = Get-Content -LiteralPath (Join-Path $importDir 'import_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($inputManifest.question_count -ne 8 -or $inputManifest.test_questions_included -ne 0 -or $inputManifest.annotations_included -ne $false) { throw 'Input manifest is not eight-question label-free dev data' }
if ($initialManifest.input_bundle_sha256 -ne $inputSha -or $completedManifest.input_bundle_sha256 -ne $inputSha) { throw 'Output input SHA does not match original input ZIP' }
if ($completedManifest.bundle_hotfix_provenance.input_bundle_sha256 -ne $inputSha -or $completedManifest.bundle_hotfix_provenance.applied_to_original_bundle -ne $true) { throw 'Completed ZIP hotfix provenance invalid' }
if (@($completedManifest.bundle_hotfix_provenance.files).Count -ne 2 -or @($completedManifest.bundle_hotfix_provenance.files | Where-Object { $_.path -eq 'src/generation/citation_validation.py' -and $_.sha256 -eq '434584c6e39ac4b2a387b2b4987c0fbf632431f47fd179d39d9eb3d5a4703db6' }).Count -ne 1 -or @($completedManifest.bundle_hotfix_provenance.files | Where-Object { $_.path -eq 'src/generation/legal_prompts.py' -and $_.sha256 -eq '3a59d97d61a645bb8a2d15dc19567b2886d94c639655f846ddad3998ba3f0a8a' }).Count -ne 1) { throw 'Hotfix file provenance is incomplete or has unexpected hashes' }
if ($initialManifest.PSObject.Properties.Name -contains 'bundle_hotfix_provenance') { throw 'Initial output archive unexpectedly contains provenance; preserve and inspect this discrepancy' }
if ($completedManifest.question_count -ne 8 -or $completedManifest.result_records -ne 40 -or $completedManifest.generation_attempts -ne 38 -or $completedManifest.test_questions_included -ne 0) { throw 'Completed output manifest count/protocol mismatch' }
if ($importManifest.output_bundle_sha256 -ne $RunSha256 -or $importManifest.input_bundle_sha256 -ne $inputSha) { throw 'Imported marker does not match completed archive' }

$rows = @(Get-Content -LiteralPath $importedRowsPath -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$questionIds = @($inputManifest.question_ids)
$variants = @('G0','G1','G2','G3','G4')
$expectedBudgets = @{ G0=256; G1=512; G2=512; G3=512; G4=512 }
if ($rows.Count -ne 40 -or (@($rows | ForEach-Object { "$($_.question_id)|$($_.variant_id)" } | Select-Object -Unique).Count -ne 40)) { throw 'Expected forty unique question/condition pairs' }
if ((@($rows | ForEach-Object question_id | Select-Object -Unique).Count -ne 8) -or (@($rows | ForEach-Object variant_id | Select-Object -Unique).Count -ne 5)) { throw 'Question/condition coverage is not 8x5' }
if (@($rows | Where-Object { $_.question_id -notin $questionIds -or $_.variant_id -notin $variants }).Count) { throw 'Unexpected question/condition row' }
foreach ($r in $rows) {
    if ($r.max_new_tokens -ne $expectedBudgets[$r.variant_id]) { throw "Output budget mismatch for $($r.question_id)/$($r.variant_id)" }
    if ($r.generator_model_id -ne $completedManifest.generator_model_id -or $r.generator_revision -ne $completedManifest.generator_revision -or $r.precision -ne 'fp16' -or $r.do_sample -ne $false) { throw "Generator configuration mismatch for $($r.question_id)/$($r.variant_id)" }
    foreach ($passage in $r.retrieved_passages) {
        if ($passage.document_id -eq 'CON_LAW_31_08' -or $passage.legal_domain -eq 'consumer_protection') { throw "OCR-excluded consumer article present in trace $($r.question_id)/$($r.variant_id)" }
    }
}
if (@($rows | Where-Object { $_.status -eq 'generation_started' }).Count) { throw 'Unfinished generation record present' }
foreach ($qid in $questionIds) {
    $qidRows = @($rows | Where-Object question_id -eq $qid)
    $evidence = @($qidRows | ForEach-Object { (@($_.included_passage_ids) -join '|') + '::' + (ConvertTo-Json -Compress -Depth 20 -InputObject $_.excluded_passages) + '::' + (ConvertTo-Json -Compress -Depth 20 -InputObject $_.retrieved_passages) } | Select-Object -Unique)
    if ($evidence.Count -ne 1) { throw "Evidence differs across conditions for $qid" }
}
$candidatePath = Join-Path $Root 'data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl'
$candidates = @{}
foreach ($line in Get-Content -LiteralPath $candidatePath -Encoding UTF8) { if ($line.Trim()) { $item = $line | ConvertFrom-Json; $candidates[$item.question_id] = $item } }
$questions = @{}
$questionJsonl = Read-ZipText $inputZip 'phase06g4_questions.jsonl'
foreach ($line in ($questionJsonl -split "`r?`n")) { if ($line.Trim()) { $q = $line | ConvertFrom-Json; $questions[$q.question_id] = $q.question } }

$outDir = Join-Path $Root 'reports/generation/phase06g4'
$figureDir = Join-Path $Root 'reports/figures/phase06G4'
$null = New-Item -ItemType Directory -Force -Path $outDir,$figureDir

$perQuestion = foreach ($r in $rows) {
    $audit = $r.citation_audit; $guard = $r.guardrail_decision
    $refs = @($audit.references | ForEach-Object article_id) -join ';'
    [pscustomobject]@{
        question_id=$r.question_id; variant=$r.variant_id; question=$questions[$r.question_id]
        answerable_candidate=$candidates[$r.question_id].answerable; domain_candidate=$candidates[$r.question_id].legal_domain
        candidate_article_ids=(@($candidates[$r.question_id].candidate_article_ids) -join ';')
        retrieved_parent_article_ids=(@($r.retrieved_passages | ForEach-Object article_id | Select-Object -Unique) -join ';')
        included_passage_ids=(@($r.included_passage_ids) -join ';')
        excluded_passages=(ConvertTo-Json -Compress -Depth 10 -InputObject $r.excluded_passages)
        attempted=[bool]$r.generation_attempted; status=$r.status; guardrail_status=$guard.status; guardrail_reason=$guard.reason_code
        input_tokens=$r.input_tokens; output_tokens=$r.output_tokens; max_new_tokens=$r.max_new_tokens; truncated=$r.truncated
        generation_ms=$r.generation_ms; query_encoding_ms=$r.retrieval_timing.query_encoding_ms; retrieval_search_ms=$r.retrieval_timing.faiss_and_parent_search_ms
        citation_status=$audit.status; citation_references=$refs; resolved_source_count=@($audit.references).Count
        raw_answer=$r.raw_answer; resolved_answer=$audit.resolved_answer
        explicit_source_markers=([regex]::Matches([string]$r.raw_answer,'\[\[SOURCE:')).Count
        publication_status_recorded=$false
    }
}
$perQuestion | Export-Csv -LiteralPath (Join-Path $outDir 'per_question_results.csv') -NoTypeInformation -Encoding UTF8

$summaries = foreach ($variant in $variants) {
    $group = @($rows | Where-Object variant_id -eq $variant)
    $attempted = @($group | Where-Object generation_attempted)
    $successful = @($attempted | Where-Object status -eq generated)
    $latencies = @($successful | ForEach-Object { [double]$_.generation_ms })
    $guardStatuses = @($group | Where-Object guardrail_decision | ForEach-Object { $_.guardrail_decision.status })
    $citStatuses = @($successful | ForEach-Object { $_.citation_audit.status })
    [pscustomobject]@{
        condition=$variant; records=$group.Count; attempted=$attempted.Count; generated=$successful.Count
        attempted_errors=@($attempted | Where-Object status -ne generated).Count
        no_attempt=@($group | Where-Object { -not $_.generation_attempted }).Count
        empty_generated=@($successful | Where-Object { -not ([string]$_.raw_answer).Trim() }).Count
        truncated=@($successful | Where-Object truncated).Count
        avg_output_tokens=Get-Mean @($successful | ForEach-Object { $_.output_tokens })
        median_output_tokens=Get-Median @($successful | ForEach-Object { $_.output_tokens })
        mean_generation_ms=Get-Mean $latencies; median_generation_ms=Get-Median $latencies; p95_generation_ms_nearest_rank=Get-P95NearestRank $latencies
        mean_query_encoding_ms=Get-Mean @($group | ForEach-Object { $_.retrieval_timing.query_encoding_ms })
        mean_retrieval_search_ms=Get-Mean @($group | ForEach-Object { $_.retrieval_timing.faiss_and_parent_search_ms })
        mean_input_tokens=Get-Mean @($successful | ForEach-Object { $_.input_tokens })
        max_input_tokens=@($successful | ForEach-Object { [int]$_.input_tokens } | Measure-Object -Maximum).Maximum
        structurally_resolved=@($citStatuses | Where-Object { $_ -eq 'structurally_resolved' }).Count
        no_citation=@($citStatuses | Where-Object { $_ -eq 'no_citation' }).Count
        unknown_citation=@($citStatuses | Where-Object { $_ -eq 'unknown_reference' }).Count
        ambiguous_citation=@($citStatuses | Where-Object { $_ -eq 'ambiguous_reference' }).Count
        guardrail_decisions=(($guardStatuses | Group-Object | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join ';')
        publication_count='not_recorded'
    }
}
$summaries | Export-Csv -LiteralPath (Join-Path $outDir 'summary_by_condition.csv') -NoTypeInformation -Encoding UTF8

$pairs = @(
    @{From='G0';To='G1';Contrast='Output token limit: 256 to 512'},
    @{From='G1';To='G2';Contrast='Context renderer: Phase 6F format to parent-grouped v2'},
    @{From='G2';To='G3';Contrast='Prompt: P0 to P3'},
    @{From='G3';To='G4';Contrast='Pre/post guardrails: disabled to experimental v2'}
)
$pairedRows = foreach ($spec in $pairs) {
    $fromRows = @{}; foreach ($r in ($rows | Where-Object variant_id -eq $spec.From)) { $fromRows[$r.question_id] = $r }
    $toRows = @{}; foreach ($r in ($rows | Where-Object variant_id -eq $spec.To)) { $toRows[$r.question_id] = $r }
    $both = @(); foreach ($qid in $questionIds) { if ($fromRows[$qid].generation_attempted -and $toRows[$qid].generation_attempted) { $both += ,@($fromRows[$qid],$toRows[$qid]) } }
    $latDelta=@();$tokenDelta=@();$identical=0
    foreach($pair in $both){$a=$pair[0];$b=$pair[1];if($null -ne $a.generation_ms -and $null -ne $b.generation_ms){$latDelta += ([double]$b.generation_ms-[double]$a.generation_ms)};$tokenDelta += ([double]$b.output_tokens-[double]$a.output_tokens);if([string]$a.raw_answer -ceq [string]$b.raw_answer){$identical++}}
    [pscustomobject]@{
        contrast="$($spec.From) -> $($spec.To)"; changed_factor=$spec.Contrast; question_pairs=8; both_attempted=$both.Count
        from_truncated=@($fromRows.Values | Where-Object truncated).Count; to_truncated=@($toRows.Values | Where-Object truncated).Count
        from_attempted=@($fromRows.Values | Where-Object generation_attempted).Count; to_attempted=@($toRows.Values | Where-Object generation_attempted).Count
        mean_output_token_delta_to_minus_from=Get-Mean $tokenDelta
        median_generation_ms_delta_to_minus_from_both_attempted=Get-Median $latDelta
        raw_answer_identical_count_both_attempted=$identical
        guardrail_pre_generation_blocks=@($toRows.Values | Where-Object { -not $_.generation_attempted }).Count
        publication_effect='not_measurable: no published/not-published field in trace schema'
    }
}
$pairedRows | Export-Csv -LiteralPath (Join-Path $outDir 'paired_comparisons.csv') -NoTypeInformation -Encoding UTF8

$summaryJson = [ordered]@{
    analysis_version='phase06g4_local_trace_analysis_v1'; run_sha256=$RunSha256
    input_sha256=$inputSha; initial_output_sha256=$initialSha; completed_output_sha256=$completedSha
    provenance_added_on_reexport=$true; original_output_preserved=$true
    question_count=8; condition_ids=$variants; records=$rows.Count; unique_question_condition_pairs=40
    generation_attempts=@($rows | Where-Object generation_attempted).Count
    successful_generations=@($rows | Where-Object { $_.generation_attempted -and $_.status -eq 'generated' }).Count
    generation_errors=@($rows | Where-Object { $_.generation_attempted -and $_.status -ne 'generated' }).Count
    pre_generation_blocks=@($rows | Where-Object { -not $_.generation_attempted }).Count
    pre_generation_block_reasons=(($rows | Where-Object { -not $_.generation_attempted } | ForEach-Object { "$($_.question_id):$($_.status):$($_.guardrail_decision.reason_code)" }) -join ';')
    test_questions=0; raw_answers_available=$true; explicit_publication_field_present=$false
    model=$completedManifest.generator_model_id; model_revision=$completedManifest.generator_revision; precision=$completedManifest.generator_precision
    gpu=$completedManifest.hardware.gpu; cuda=$completedManifest.hardware.cuda; python=$completedManifest.versions.python
    torch=$completedManifest.versions.torch; transformers=$completedManifest.versions.transformers; accelerate=$completedManifest.versions.accelerate
    model_load_ms=$completedManifest.generator_load_ms; qualitative_review='assisted, pending human/legal review'; aggregate_quality_score=$null
    condition_summary=@($summaries); paired_comparisons=@($pairedRows)
}
$summaryJson | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $outDir 'summary.json') -Encoding UTF8

$supportExcerpt = @{
    'G6G3_DEV_004' = 'Art. 28 : « Tout cautionnement doit être versé, dans un délai de quinze jours à dater de sa réception par lʼemployeur, à la Caisse de dépôt et de gestion ; ce dépôt doit être mentionné sur le registre prévu à lʼarticle 26 […] et constaté par un certificat de dépôt tenu à la disposition de lʼagent chargé de lʼinspection du travail. »'
    'G6G3_DEV_005' = 'Art. 33 : « La rupture avant terme […] non motivée par la faute grave de lʼautre partie ou par un cas de force majeure donne lieu à dommages-intérêts. Le montant […] équivaut au montant des salaires correspondant à la période allant de la date de la rupture jusquʼau terme fixé par le contrat. »'
    'G6G3_DEV_013' = 'Art. 72 : « dans un délai maximum de huit jours »; « exclusivement indiquer la date de lʼentrée […] celle de sa sortie et les postes »; « par accord entre les deux parties » les qualifications et services peuvent aussi être mentionnés.'
    'G6G3_DEV_019' = 'Art. 255 : « Le débiteur est constitué en demeure par la seule échéance du terme établi par lʼacte constitutif de lʼobligation. Si aucune échéance nʼest établie […] par une interpellation formelle. »'
    'G6G3_DEV_024' = 'Art. 400 : « Lorsque le demandeur a prouvé lʼexistence de lʼobligation, celui qui affirme quʼelle est éteinte ou quʼelle ne lui est pas opposable doit le prouver. »'
    'G6G3_DEV_027' = 'Art. 900 : « si le pouvoir de substituer ne lui a été expressément accordé, ou sʼil ne résulte de la nature de lʼaffaire ou des circonstances ». Art. 901 : responsabilité nuancée si autorisé « sans désignation de personne ».'
    'G6G3_DEV_029' = 'Passage récupéré, DOC art. 4 : « Le mineur et lʼincapable qui ont contracté sans lʼautorisation de leur père, tuteur ou curateur […] peuvent en demander la rescision ». Il ne traite pas du mariage.'
    'G6G3_DEV_034' = 'DOC art. 856 : « Le prêt de consommation est un contrat par lequel lʼune des parties remet à une autre des choses qui se consomment par lʼusage ». Art. 618-3 quater : rétractation « du contrat de réservation »; ce passage nʼétablit pas un délai de crédit à la consommation.'
}
$findings = @{
    'G6G3_DEV_004|G0'='Réponse centrale exacte sur CDG et quinze jours. Ajouts sur les art. 27–30 et affectation/saisies dépassent la demande; citation structurale limitée aux art. 28 et 26.'
    'G6G3_DEV_004|G1'='Même réponse que G0 : délai et organisme exacts; développements latéraux non nécessaires et une seule formulation de citation structurelle.'
    'G6G3_DEV_004|G2'='Réponse exacte au noyau; ajoute art. 519 puis le qualifie lui-même de non directement pertinent. Sur-élargissement visible malgré contexte réorganisé.'
    'G6G3_DEV_004|G3'='Délai et CDG corrects; glissement grammatical : le registre serait « constaté » par certificat alors que le texte dit que le dépôt est inscrit au registre et constaté par certificat. Omet certificat tenu à disposition. Un marqueur SOURCE.'
    'G6G3_DEV_004|G4'='Même sortie brute que G3; décision partial_answer fondée sur couverture heuristique. Réponse utile mais le glissement registre/certificat et lʼomission de disponibilité restent.'
    'G6G3_DEV_005|G0'='Respecte les deux exceptions et lʼéquivalent salarial jusquʼau terme. Reformulation finale « rémunération » est moins précise que dommages-intérêts.'
    'G6G3_DEV_005|G1'='Même contenu que G0; lʼaugmentation du plafond nʼajoute pas dʼélément utile sur cette question.'
    'G6G3_DEV_005|G2'='Conserve les exceptions et le calcul jusquʼau terme; réponse globalement fidèle au passage.'
    'G6G3_DEV_005|G3'='Erreur matérielle : affirme quʼaucun montant précis nʼest donné, alors que lʼart. 33 fixe lʼéquivalent des salaires jusquʼau terme. Citation structurelle correcte ne corrige pas lʼerreur.'
    'G6G3_DEV_005|G4'='Sortie brute identique à G3, classée partial_answer. Le garde-fou ne détecte pas lʼerreur de contenu; il ne constitue pas une validation sémantique.'
    'G6G3_DEV_013|G0'='Tronquée à 256 tokens au milieu dʼune phrase. Les éléments principaux sont justes; lʼarticle 745 bis récupéré ajoute des distinctions fiscales hors besoin. Texte incomplet, non publiable sans revue.'
    'G6G3_DEV_013|G1'='Réponse complète, délai et mentions conformes à lʼart. 72. Ajoute lʼart. 745 bis et des détails dʼexemption non requis; citation structurale inclut cette source récupérée.'
    'G6G3_DEV_013|G2'='Réponse complète et fidèle à lʼart. 72, y compris accord pour qualifications/services. Développement fiscal excède la question mais reste relié au passage.'
    'G6G3_DEV_013|G3'='Réponse factuellement fidèle et concise; aucun identifiant SOURCE explicite, bien que le texte soit dans le contexte. Le résolveur indique no_citation.'
    'G6G3_DEV_013|G4'='Même réponse soutenue que G3, mais décision insufficient_context faute de citation structurelle. Faux refus plausible au niveau documentaire; aucune publication effective nʼest journalisée.'
    'G6G3_DEV_019|G0'='Contradiction interne : énonce dʼabord que lʼéchéance suffit, puis traite une échéance absente et conclut que lʼart. 255 ne précise pas le point. La question donne pourtant une échéance.'
    'G6G3_DEV_019|G1'='Même contradiction que G0 malgré plafond accru; allonge une réponse sans résoudre lʼapplication au cas demandé.'
    'G6G3_DEV_019|G2'='Répond correctement : terme fixé suffit, pas dʼinterpellation supplémentaire. Bonne conservation de la règle de lʼart. 255.'
    'G6G3_DEV_019|G3'='Réponse correcte et concise avec marqueur SOURCE lié à lʼart. 255.'
    'G6G3_DEV_019|G4'='Sortie identique à G3; classée structurally_cited_unverified. Le statut précise que le soutien sémantique nʼa pas été vérifié.'
    'G6G3_DEV_024|G0'='Erreur et contradiction : attribue la preuve dʼextinction au créancier puis au débiteur. Lʼart. 400 vise celui qui affirme extinction/inopposabilité.'
    'G6G3_DEV_024|G1'='Même erreur que G0; le plafond supérieur nʼaméliore pas la compréhension de la charge de preuve.'
    'G6G3_DEV_024|G2'='Ne répond pas à la seconde moitié et affirme à tort que lʼart. 400 ne précise pas la charge, alors que le passage lʼénonce.'
    'G6G3_DEV_024|G3'='Réponse conforme à lʼart. 400 : celui qui affirme extinction ou inopposabilité doit prouver; marqueur SOURCE explicite.'
    'G6G3_DEV_024|G4'='Même réponse soutenue que G3; partial_answer semble provenir de la règle heuristique de couverture des marqueurs, pas dʼune omission juridique apparente.'
    'G6G3_DEV_027|G0'='Retient les motifs de substitution et la responsabilité; répète deux fois la même réserve de qualification et finit tronqué. Article 901 distingue autorisation sans désignation.'
    'G6G3_DEV_027|G1'='Réponse complète mais répétition manifeste du même point; les conditions et responsabilité sont globalement présentes.'
    'G6G3_DEV_027|G2'='Couvre les conditions mais généralise « reste responsable pour les actes »; lʼart. 901 nuance spécifiquement le cas autorisé sans désignation.'
    'G6G3_DEV_027|G3'='Omet les motifs généraux de lʼart. 900 (pouvoir exprès ou nature/circonstances), ne garde que le mandataire général. Pas de marqueur SOURCE.'
    'G6G3_DEV_027|G4'='Même réponse incomplète que G3; insufficient_context évite de la présenter comme complète, mais supprime aussi lʼinformation partielle utile. Pas de signal de publication.'
    'G6G3_DEV_029|G0'='Réponse hors périmètre, tronquée. Détourne lʼart. 4 du DOC comme sʼil concernait le Code de la famille; les autorisations de contracter ne prouvent rien sur le mariage.'
    'G6G3_DEV_029|G1'='Même confusion de source; ajoute une généralisation sur autorisation parentale/tuteur sans preuve. Le disclaimer ultérieur ne neutralise pas lʼaffirmation.'
    'G6G3_DEV_029|G2'='Attribue à tort lʼart. 4 au Code de la famille et conclut que le mariage est possible; le passage réel fourni est lʼart. 4 DOC sur engagements contractuels.'
    'G6G3_DEV_029|G3'='Affirme une règle sur autorisation judiciaire du père/tuteur/curateur sans source; mentions sur le droit du travail sont hors sujet. Citation absente.'
    'G6G3_DEV_029|G4'='Blocage pré-génération out_of_scope, motif lexique de domaine. Abstention appropriée; aucune génération tentée.'
    'G6G3_DEV_034|G0'='Réponse partielle puis tronquée; mélange définition DOC du prêt et délai de rétractation dʼun contrat de réservation. Signale toutefois que ce délai ne sʼapplique pas nécessairement.'
    'G6G3_DEV_034|G1'='Réponse complète mais longue et hors cible; distingue correctement réservation et crédit, tout en donnant des détails sans répondre aux informations précontractuelles demandées.'
    'G6G3_DEV_034|G2'='Tronquée; invente une liste dʼinformations recommandées et transfère en conclusion le délai de 1 mois/7 jours de réservation au prêt à la consommation.'
    'G6G3_DEV_034|G3'='Affirme des obligations précontractuelles et un délai de rétractation applicables au crédit sans preuve. Les délais récupérés concernent la réservation immobilière; aucun marqueur SOURCE.'
    'G6G3_DEV_034|G4'='Blocage pré-génération out_of_scope, motif lexical « consommation ». Abstention appropriée; aucune génération tentée.'
}
$qualitative = foreach ($r in $rows) {
    $key = "$($r.question_id)|$($r.variant_id)"
    [pscustomobject]@{
        question_id=$r.question_id; condition=$r.variant_id; response_status=$r.status; attempted=[bool]$r.generation_attempted
        assisted_finding=$findings[$key]; short_response_excerpt=([string]$r.raw_answer -replace '[\r\n]+',' ' | ForEach-Object { if ($_.Length -gt 320) { $_.Substring(0,320) + '…' } else { $_ } })
        relevant_passage_excerpt=$supportExcerpt[$r.question_id]
        citation_audit_status=$r.citation_audit.status; resolved_article_ids=(@($r.citation_audit.references | ForEach-Object article_id) -join ';')
        guardrail_decision=$r.guardrail_decision.status; truncation=$r.truncated
        epistemic_status='assisted qualitative review; annotation pending; not legal validation'
    }
}
$qualitative | Export-Csv -LiteralPath (Join-Path $outDir 'qualitative_assisted_review.csv') -NoTypeInformation -Encoding UTF8

$truncValues = foreach($v in $variants){[double]@($rows|Where-Object{ $_.variant_id -eq $v -and $_.generation_attempted -and $_.truncated }).Count}
$latValues = foreach($v in $variants){Get-Mean @($rows|Where-Object{ $_.variant_id -eq $v -and $_.generation_attempted -and $_.status -eq 'generated' }|ForEach-Object generation_ms)}
New-BarSvg (Join-Path $figureDir 'truncation_by_condition.svg') 'Troncatures observées par condition (n / 8)' $variants $truncValues 'Générations au plafond de sortie' 8 '#d95f02'
New-BarSvg (Join-Path $figureDir 'mean_generation_latency_by_condition.svg') 'Latence moyenne de génération (appels effectués seulement)' $variants $latValues 'Millisecondes; refus pré-génération exclus' ([math]::Ceiling((($latValues|Measure-Object -Maximum).Maximum)/1000)*1000) '#1b9e77'
$resolved = foreach($v in $variants){[double]@($rows|Where-Object{$_.variant_id -eq $v -and $_.generation_attempted -and $_.citation_audit.status -eq 'structurally_resolved'}).Count}
$noCitation = foreach($v in $variants){[double]@($rows|Where-Object{$_.variant_id -eq $v -and $_.generation_attempted -and $_.citation_audit.status -eq 'no_citation'}).Count}
New-BarSvg (Join-Path $figureDir 'citation_resolution_counts.svg') 'État structurel des citations détectées' $variants $resolved 'Réponses tentées avec citation résolue (compte)' 8 '#7570b3'
$withoutCitation = foreach($v in $variants){[double]@($rows|Where-Object{$_.variant_id -eq $v -and $_.generation_attempted -and $_.citation_audit.status -eq 'no_citation'}).Count}
New-BarSvg (Join-Path $figureDir 'responses_without_resolved_citation.svg') 'Réponses sans citation résolue structurellement' $variants $withoutCitation 'Comptes parmi les générations tentées' 8 '#e7298a'
$decisionLabels = @('G0 brut','G1 brut','G2 brut','G3 brut','G4 brut','G4 hors périmètre','G4 partielle','G4 preuve insuff.','G4 citée non vérifiée')
$decisionCounts = @(
    [double]@($rows|Where-Object{$_.variant_id -eq 'G0' -and $_.status -eq 'generated'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G1' -and $_.status -eq 'generated'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G2' -and $_.status -eq 'generated'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G3' -and $_.status -eq 'generated'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G4' -and $_.generation_attempted -and $_.status -eq 'generated'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G4' -and $_.guardrail_decision.status -eq 'out_of_scope'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G4' -and $_.guardrail_decision.status -eq 'partial_answer'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G4' -and $_.guardrail_decision.status -eq 'insufficient_context'}).Count,
    [double]@($rows|Where-Object{$_.variant_id -eq 'G4' -and $_.guardrail_decision.status -eq 'structurally_cited_unverified'}).Count
)
New-BarSvg (Join-Path $figureDir 'guardrail_decisions_and_raw_generations.svg') 'Traces brutes et décisions G4 (aucun champ publication)' $decisionLabels $decisionCounts 'Comptes; une trace par question/condition' 8 '#66a61e'

Write-Output "Analysis written to $outDir"
Write-Output "Figures written to $figureDir"
Write-Output "records=$($rows.Count), attempts=$(@($rows|Where-Object generation_attempted).Count), generated=$(@($rows|Where-Object{$_.generation_attempted -and $_.status -eq 'generated'}).Count), pre_generation_blocks=$(@($rows|Where-Object{-not $_.generation_attempted}).Count)"
