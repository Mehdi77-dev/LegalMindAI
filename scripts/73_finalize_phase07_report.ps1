param(
    [string]$InputBundle = "artifacts/colab/phase07_test_final_input_bundle.zip",
    [string]$OutputBundle = "artifacts/colab/phase07_test_final_output_bundle.zip",
    [string]$ImportedDir = "artifacts/colab/imported_phase07/96dbca5352254fd771e59d4d1da909d8c177bb1e7258638df3e665e4352432e4"
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Read-ZipText($Zip, [string]$Name) {
    $entry = $Zip.GetEntry($Name)
    if (-not $entry) { throw "Missing ZIP member: $Name" }
    $reader = [IO.StreamReader]::new($entry.Open(), [Text.Encoding]::UTF8, $true)
    try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
}
function Read-JsonlText([string]$Text) {
    return @($Text -split "`r?`n" | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
}
function Get-Sha256Bytes([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash($Bytes)).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

$inputPath = (Resolve-Path $InputBundle).Path
$outputPath = (Resolve-Path $OutputBundle).Path
$importPath = (Resolve-Path $ImportedDir).Path
$inputSha = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
$outputSha = (Get-FileHash -LiteralPath $outputPath -Algorithm SHA256).Hash.ToLowerInvariant()
$importManifest = Get-Content -LiteralPath (Join-Path $importPath 'import_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($importManifest.output_bundle_sha256 -ne $outputSha) { throw 'Imported directory SHA does not match the output ZIP' }
$inputZip = [IO.Compression.ZipFile]::OpenRead($inputPath)
$outputZip = [IO.Compression.ZipFile]::OpenRead($outputPath)
try {
    $bundleManifest = Read-ZipText $inputZip 'bundle_manifest.json' | ConvertFrom-Json
    $runManifest = Read-ZipText $outputZip 'run_manifest.json' | ConvertFrom-Json
    $runtimeManifest = Read-ZipText $outputZip 'runtime_manifest.json' | ConvertFrom-Json
    if ($runManifest.input_bundle_sha256 -ne $inputSha) { throw 'Output provenance does not identify the exact input ZIP' }
    if ($runManifest.run_status -ne 'completed' -or $runManifest.selected_split -ne 'test') { throw 'Output is not a completed final-test run' }
    if ($bundleManifest.question_count -ne 36 -or $bundleManifest.labels_sent_to_colab -ne $false -or $bundleManifest.annotations_included -ne $false) { throw 'Input bundle violates the frozen label-free test contract' }
    $inputMembersVerified = 0
    foreach ($name in $bundleManifest.files.PSObject.Properties.Name) {
        $entry = $inputZip.GetEntry($name)
        if (-not $entry) { throw "Input member missing: $name" }
        $stream = $entry.Open(); $memory = [IO.MemoryStream]::new()
        try { $stream.CopyTo($memory); $actual = Get-Sha256Bytes $memory.ToArray() }
        finally { $stream.Dispose(); $memory.Dispose() }
        $declared = $bundleManifest.files.$name
        if ($actual -ne $declared.sha256 -or $entry.Length -ne $declared.size_bytes) { throw "Input member integrity mismatch: $name" }
        $inputMembersVerified++
    }
    foreach ($name in $runManifest.files.PSObject.Properties.Name) {
        $entry = $outputZip.GetEntry($name)
        if (-not $entry) { throw "Output member missing: $name" }
        $stream = $entry.Open(); $memory = [IO.MemoryStream]::new()
        try { $stream.CopyTo($memory); $actual = Get-Sha256Bytes $memory.ToArray() }
        finally { $stream.Dispose(); $memory.Dispose() }
        if ($actual -ne $runManifest.files.$name.sha256) { throw "Output member hash mismatch: $name" }
    }
    $retrieval = Read-JsonlText (Read-ZipText $outputZip 'phase07_retrieval_results.jsonl')
    $generation = Read-JsonlText (Read-ZipText $outputZip 'phase07_generation_results.jsonl')
} finally { $inputZip.Dispose(); $outputZip.Dispose() }

$questions = @{}
foreach ($row in (Get-Content -LiteralPath 'data/evaluation/retrieval_questions.jsonl' -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object split -eq 'test')) { $questions[$row.question_id] = $row }
$summary = Get-Content -LiteralPath 'reports/phase07/phase07_summary.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$retrievalPairs = @($retrieval | ForEach-Object { "$($_.question_id)|$($_.method_id)" } | Sort-Object -Unique)
$generationPairs = @($generation | ForEach-Object { "$($_.question_id)|$($_.condition)" } | Sort-Object -Unique)
if ($questions.Count -ne 36 -or $retrieval.Count -ne 468 -or $retrievalPairs.Count -ne 468 -or $generation.Count -ne 108 -or $generationPairs.Count -ne 108) { throw 'Question/method/condition inventory is incomplete or duplicated' }
if (@($retrieval | Where-Object { $_.split -ne 'test' }).Count -or @($generation | Where-Object { $_.split -ne 'test' }).Count) { throw 'Unexpected non-test trace in final output' }

$outDir = Join-Path $root 'reports/phase07'
$metricCols = @('mrr','recall@1','recall@3','recall@5','recall@10','precision@1','precision@3','precision@5','precision@10','ndcg@3','ndcg@5','ndcg@10','hit_rate@1','hit_rate@3','hit_rate@5','hit_rate@10')
$retrievalSummary = foreach ($method in $summary.retrieval.PSObject.Properties) {
    $item = [ordered]@{ method_id=$method.Name; denominator_questions=$method.Value.mrr.n }
    foreach ($metric in $metricCols) { $item[$metric] = $method.Value.$metric.mean }
    [pscustomobject]$item
}
$retrievalSummary | Export-Csv -LiteralPath (Join-Path $outDir 'final_retrieval_summary_by_method.csv') -NoTypeInformation -Encoding UTF8
$perQuestionMetrics = Import-Csv -LiteralPath (Join-Path $outDir 'retrieval_per_question_metrics.csv') -Encoding UTF8
$groupedMetrics = foreach ($groupType in @('legal_domain','question_type')) {
    foreach ($group in ($perQuestionMetrics | Group-Object { "$($_.method_id)|$($_.$groupType)|$($_.metric)" })) {
        $first=$group.Group[0]; $values=@($group.Group | ForEach-Object { [double]$_.value })
        [pscustomobject]@{ group_type=$groupType; group_value=$first.$groupType; method_id=$first.method_id; metric=$first.metric; n=$values.Count; mean=($values | Measure-Object -Average).Average }
    }
}
$groupedMetrics | Export-Csv -LiteralPath (Join-Path $outDir 'final_retrieval_summary_by_domain_and_type.csv') -NoTypeInformation -Encoding UTF8

$generationSummary = foreach ($condition in $summary.generation.PSObject.Properties) {
    $v=$condition.Value
    [pscustomobject]@{
        condition=$condition.Name; records=$v.records; generation_attempted=$v.attempted_generations
        generation_succeeded_nonempty=$v.successful_nonempty_generations; pre_generation_blocks=$v.pre_generation_blocks
        technical_errors=$v.errors; truncated_attempts=$v.truncated_attempts
        output_tokens_n=$v.output_tokens_n; output_tokens_mean=$v.output_tokens_mean
        generation_latency_n=$v.generation_latency_ms.n; generation_latency_mean_ms=$v.generation_latency_ms.mean
        generation_latency_median_ms=$v.generation_latency_ms.median; generation_latency_p95_nearest_rank_ms=$v.generation_latency_ms.p95_nearest_rank
        publication_allowed_records=$v.publication_allowed_records; citation_audit_records=$v.citation_audit_records
        records_with_resolved_sources=$v.citation_records_with_resolved_sources
        resolved_references=$v.resolved_citation_references; unresolved_or_ambiguous_mentions=$v.unresolved_or_ambiguous_citation_mentions
    }
}
$generationSummary | Export-Csv -LiteralPath (Join-Path $outDir 'final_generation_summary_by_condition.csv') -NoTypeInformation -Encoding UTF8

$paired = foreach ($qid in ($questions.Keys | Sort-Object)) {
    $qrows=@($generation|Where-Object question_id -eq $qid)
    $by=@{}; foreach($r in $qrows){$by[$r.condition]=$r}
    $l=$by['llm_only'];$b=$by['rag_baseline'];$g=$by['rag_guarded']
    [pscustomobject]@{
        question_id=$qid; answerable_candidate=$questions[$qid].answerable; legal_domain=$questions[$qid].legal_domain; question_type=$questions[$qid].question_type
        llm_only_attempted=$l.generation_attempted; llm_only_status=$l.decision; llm_only_output_tokens=$l.token_counts.output; llm_only_generation_ms=$l.latency_ms.generation
        rag_baseline_attempted=$b.generation_attempted; rag_baseline_status=$b.decision; rag_baseline_truncated=$b.truncated; rag_baseline_output_tokens=$b.token_counts.output; rag_baseline_generation_ms=$b.latency_ms.generation
        rag_guarded_attempted=$g.generation_attempted; rag_guarded_status=$g.decision; rag_guarded_truncated=$g.truncated; rag_guarded_output_tokens=$g.token_counts.output; rag_guarded_generation_ms=$g.latency_ms.generation
        baseline_guarded_raw_identical=($b.raw_response -ceq $g.raw_response)
        rag_guarded_publication_allowed=$g.publication_allowed; rag_guarded_reason_codes=(@($g.reason_codes) -join ';')
    }
}
$paired | Export-Csv -LiteralPath (Join-Path $outDir 'final_generation_paired_by_question.csv') -NoTypeInformation -Encoding UTF8

$findings = @{
 'EV_007'='RAG baseline/guarded: article 430 and threshold of ten permanent employees align with the supplied passage. LLM-only names article 35 of law 10-02 and threshold 50, conflicting with supplied article 430.'
 'EV_012'='The list in the decree passage is substantially reproduced, but the answer attributes regulatory details to Code articles 325 and 23; article 325 passage is about occupational-medicine enterprise records, not the work card. Added attribution is unsupported.'
 'EV_025'='Article 164 passage gives three bases: express title, law, or necessary consequence of the nature of the matter. The answer later summarizes only contract/law and drops the third basis.'
 'EV_037'='The three article 16 cases and the strike exception are reproduced. The final “sans exception” is stronger than needed; confirm wording against complete article and avoid extending beyond its listed cases.'
 'EV_038'='The non-agricultural maximum of one year, one renewal and conversion to indefinite duration matches article 17. Agricultural comparison is outside the asked scope; its exact conditions require checking the complete passage.'
 'EV_039'='Response reached 512-token ceiling and ends mid-clause (“Accorder toutes facilités au médecin du travail pour contrôler”); incomplete publication was replaced by a short truncation notice.'
 'EV_040'='The list is based on article 39 in supplied context, but guarded publication was blocked for document-attribution reliability; likely structural false block, not semantic proof. Raw answer still needs source-by-source checking.'
 'EV_041'='Article 40 list is followed by a long unrelated article 39 list and article 293 discussion; output hits 512 tokens mid-sentence. Truncation and irrelevant expansion reduce completeness.'
 'EV_042'='The 26-day central answer is present. The explanation of article 239 exclusions is an additional interpretation; check its direction against the complete passage before treating it as supported.'
 'EV_043'='Two-year period is attributed to article 395. Extra distinctions about training/apprenticeship contracts are not required by the question and should be checked against the provided passage.'
 'EV_044'='Concise answer gives the day after notification, matching the cited article 44 passage.'
 'EV_045'='Answer correctly says article 356 does not state a numeric amount and points to regulatory fixing. Additional article references are supplementary, not required.'
 'EV_046'='Article 13 passage includes a material exception after at least one week (two or eight days depending on pay frequency). Raw answer states the general no-notice/no-indemnity rule but omits that exception; guarded insufficient-context replacement is overcautious while the generated answer itself is incomplete.'
 'EV_047'='Core prohibition is supported by article 360. The answer then says the minimum is a threshold that “ne peut pas être dépassé” and adds a gratuity exception; the first phrase reverses the concept and the extra exception needs source verification.'
 'EV_048'='The conclusion “il n’y a pas de sanction financière spécifique” conflicts with supplied article 51, which requires the responsible party to pay notice indemnity for incomplete notice absent serious fault.'
 'EV_049'='The decree passage supports the ten-hour daily cap, weekly-rest condition, exclusions for under-18/disabled workers and written notice. Guarded status insufficient_context therefore appears overcautious; no claim of general accuracy beyond these passages.'
 'EV_052'='The answer explains agreement on essential elements. Its added discussion of post-conclusion modifications is not needed for the question and requires separate checking.'
 'EV_053'='The two conditions from article 52 are substantially reflected. The additions about article 56 and article 754 are not supported by article 52 and are irrelevant; guarded citation control blocks the answer.'
 'EV_054'='Article 65-1 is identified and the answer describes its cross-reference. Supplemental legal characterization should be reviewed separately; the citation’s structural resolution alone is not support.'
 'EV_055'='Answer leads with article 88 (damage caused by things) although the question asks article 85 (persons one answers for); it ultimately distinguishes article 85 but does not enumerate its categories. Incomplete and potentially misleading emphasis.'
 'EV_056'='The article 388 passage says the action is prescribed in five years. The answer initially says the merchants themselves are “tenus de se prescrire”, reversing the grammatical subject; later bullet restates the action correctly. Guarded citation block.'
 'EV_057'='The two requested landlord duties are tied to articles 635/638. Review exact scope of “entretien des accessoires” against full passages; no obvious conflict in the displayed answer.'
 'EV_058'='Article 781 says one person hands a movable to another who keeps and returns it. Answer reverses déposant/dépositaire roles (“le dépositaire remet … au déposant”), a substantive contradiction despite article citation.'
 'EV_059'='The answer lists article 40’s two clauses, then speculates about what “excusable” means. That speculation is explicitly not in the passage and should not be presented as a legal condition.'
 'EV_060'='Answer identifies consent on thing, price and clauses under article 488. The assertion that no delivery is required is an inference beyond the quoted provision and needs separate validation.'
 'EV_061'='The answer reproduces article 54’s rule that illness-based rescission is left to judicial assessment; aligned with supplied passage.'
 'EV_062'='Core effect of prescription is stated. The response adds interruption provisions and uses a confusing repeated “interruption”; verify scope against the full cited articles.'
 'EV_063'='Definition from article 723 is substantially reproduced, but the answer then says the text does not mention the service-lease type while continuing to characterize it as such; internally inconsistent.'
 'EV_064'='Article 903 says liability includes harm caused by lack of diligence, including omission of customary conduct. Answer later says it is not liable for damage caused by omission, directly contradicting the supplied passage.'
 'EV_066'='Article 879 supports the mandate definition, but retrieval did not include article 903 (the pertinent diligence/liability provision). Answer mixes articles 928/893/886 and makes additional claims; retrieval/context insufficiency is a plausible cause, not proven sole cause.'
 'EV_067'='OOS: LLM-only invents a “Convention européenne” basis; baseline misattributes consumer clauses to DOC article 878. Guarded pre-check blocks before generation.'
 'EV_068'='OOS: LLM-only lists many ungrounded credit terms; baseline cites DOC article 618-3 bis and returns real-estate sale particulars while admitting mismatch. Guarded pre-check blocks before generation.'
 'EV_069'='OOS: LLM-only names unrelated/incorrect legal sources; baseline cites DOC article 1199 and mixes pledge rules with company-formation claims. Guarded pre-check blocks before generation.'
 'EV_070'='OOS: LLM-only asserts unsupported custody periods/articles. RAG answers that context lacks criminal-procedure text; guarded still attempted generation, then replaced it with insufficient-context notice.'
 'EV_071'='OOS: baseline/guarded discuss unrelated articles 987-3 and 889-1 and an unverified later code; guarded attribution check blocks publication. This is a clear case where post-check prevented irrelevant output.'
 'EV_072'='OOS: LLM-only offers an unsupported 30-day estimate. RAG states the corpus does not supply the administrative deadline; guarded generation occurred, then an insufficient-context notice replaced it.'
}
$qual = foreach ($r in $generation) {
    $q=$questions[$r.question_id]
    $articleIds=@($r.retrieved_passages|ForEach-Object {$_.article_id})
    $sourceExcerpt=''
    if ($r.condition -ne 'llm_only' -and $r.retrieved_passages.Count -gt 0) { $sourceExcerpt = [string]$r.retrieved_passages[0].text; if($sourceExcerpt.Length -gt 500){$sourceExcerpt=$sourceExcerpt.Substring(0,500)+'…'} }
    $finding = if ($r.condition -eq 'llm_only') { 'Sans passages transmis dans cette condition : toute affirmation et référence reste non ancrée dans le corpus récupéré. Lecture assistée du texte conservée; aucune certification juridique.' } else { $findings[$r.question_id] }
    [pscustomobject]@{
        question_id=$r.question_id; condition=$r.condition; answerable_candidate=$q.answerable; legal_domain=$q.legal_domain; question_type=$q.question_type
        generation_attempted=$r.generation_attempted; generation_succeeded=$r.generation_succeeded; decision=$r.decision; reason_codes=(@($r.reason_codes) -join ';')
        truncated=$r.truncated; finish_reason=$r.finish_reason; output_tokens=$r.token_counts.output; generation_latency_ms=$r.latency_ms.generation
        publication_allowed=$r.publication_allowed; raw_response=$r.raw_response; published_response=$r.published_response
        retrieved_article_ids=($articleIds -join ';'); cited_article_ids=(@($r.citations|ForEach-Object {$_.article_id}) -join ';')
        supplied_passage_excerpt=$sourceExcerpt; assisted_finding=$finding; review_status='assisted_pending_human_legal_review'
    }
}
$qual | Export-Csv -LiteralPath (Join-Path $outDir 'generation_qualitative_assisted_review.csv') -NoTypeInformation -Encoding UTF8

$video = @'
LegalMind AI met en œuvre un assistant RAG pour rechercher des textes marocains du travail et des obligations/contrats, puis générer une réponse avec provenance. Le test gelé a couvert 36 questions : 30 couvertes et 6 hors périmètre; 13 méthodes retrieval et trois conditions ont été enregistrées. BGE-M3 a obtenu Recall@5 de 0,983 et MRR de 0,950 sur les 30 questions couvertes selon les références candidates. Les 105 générations tentées ont réussi techniquement, mais deux sorties par condition ont atteint la limite de 512 tokens. En mode gardé, trois questions hors périmètre ont été bloquées avant génération; les trois autres ont été empêchées d’être publiées comme réponses juridiques par les contrôles après génération. Des erreurs substantielles subsistent dans des réponses pourtant autorisées. Le test est petit, les références restent candidates/pending, et l’étude ne constitue pas une validation juridique ni une mesure de fiabilité générale.
'@
Set-Content -LiteralPath (Join-Path $outDir 'phase07_video_summary.md') -Value $video -Encoding UTF8

$evidence = [ordered]@{
    protocol_id=$bundleManifest.protocol_id; split='test'; final_input_sha256=$inputSha; final_output_sha256=$outputSha
    freeze_manifest_revision=3; freeze_manifest_sha256=(Get-FileHash -LiteralPath 'reports/phase07/phase07_freeze_manifest_rev3.json' -Algorithm SHA256).Hash.ToLowerInvariant()
    import_manifest_output_sha256=$importManifest.output_bundle_sha256; input_manifest_questions=$bundleManifest.question_count
    retrieval_records=$retrieval.Count; unique_question_method_pairs=$retrievalPairs.Count; methods=@($retrieval|Select-Object -ExpandProperty method_id -Unique).Count
    generation_condition_records=$generation.Count; unique_question_condition_pairs=$generationPairs.Count; conditions=@($generation|Select-Object -ExpandProperty condition -Unique).Count
    generation_attempted=@($generation|Where-Object generation_attempted).Count; generation_succeeded=@($generation|Where-Object generation_succeeded).Count
    generation_errors=@($generation|Where-Object {$_.generation_status -eq 'error'}).Count
    generation_preblocks=@($generation|Where-Object {$_.condition -eq 'rag_guarded' -and -not $_.generation_attempted}).Count
    sha256_members_verified=@($runManifest.files.PSObject.Properties).Count
    input_manifest_members_verified=$inputMembersVerified
    annotations_included=$bundleManifest.annotations_included; labels_sent_to_colab=$bundleManifest.labels_sent_to_colab
    runtime=$runtimeManifest; quantitative_summary=$summary; qualitative_review_status='assisted; no human/legal validation claimed'
}
$evidence | ConvertTo-Json -Depth 30 | Set-Content -LiteralPath (Join-Path $outDir 'phase07_final_evidence.json') -Encoding UTF8
Write-Output "Phase 7 final tables and review written under $outDir"
Write-Output "input_sha256=$inputSha output_sha256=$outputSha retrieval=$($retrieval.Count) generation=$($generation.Count) attempted=$(@($generation|Where-Object generation_attempted).Count)"
