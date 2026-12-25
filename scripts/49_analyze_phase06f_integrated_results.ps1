param(
    [string]$ArchivePath = "artifacts/colab/rag_integrated_validation_output_bundle.zip"
)

$ErrorActionPreference = "Stop"
$ExpectedSha = "9b42e24c6baeb3f32d928903b21bd1b7e38f2e83521b1e5ca263735b00090e39"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ArchivePath = (Resolve-Path (Join-Path $Root $ArchivePath)).Path
$actualSha = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualSha -ne $ExpectedSha) { throw "Archive SHA-256 mismatch: $actualSha" }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($ArchivePath)
try {
    function Read-ZipBytes([string]$Name) {
        $entry = $zip.GetEntry($Name)
        if (-not $entry) { throw "Archive member missing: $Name" }
        $inputStream = $entry.Open()
        $memory = [IO.MemoryStream]::new()
        try { $inputStream.CopyTo($memory); return ,$memory.ToArray() }
        finally { $memory.Dispose(); $inputStream.Dispose() }
    }
    function Read-ZipText([string]$Name) {
        return [Text.Encoding]::UTF8.GetString((Read-ZipBytes $Name))
    }
    function Get-Percentile([double[]]$Values, [double]$P) {
        if (-not $Values -or $Values.Count -eq 0) { return $null }
        $ordered = @($Values | Sort-Object)
        $rank = [Math]::Max(1, [Math]::Ceiling($P * $ordered.Count))
        return [double]$ordered[$rank - 1]
    }
    function Get-Median([double[]]$Values) {
        if (-not $Values -or $Values.Count -eq 0) { return $null }
        $ordered = @($Values | Sort-Object)
        $middle = [int][Math]::Floor($ordered.Count / 2)
        if ($ordered.Count % 2 -eq 1) { return [double]$ordered[$middle] }
        return ([double]$ordered[$middle - 1] + [double]$ordered[$middle]) / 2
    }
    function Get-Sha256([byte[]]$Bytes) {
        $sha = [Security.Cryptography.SHA256]::Create()
        try { return (($sha.ComputeHash($Bytes) | ForEach-Object { $_.ToString("x2") }) -join "") }
        finally { $sha.Dispose() }
    }

    $manifest = Read-ZipText "run_manifest.json" | ConvertFrom-Json
    $environment = Read-ZipText "environment.json" | ConvertFrom-Json
    if ($manifest.test_questions_included -ne 0 -or $manifest.smoke_question_count -ne 6 -or $manifest.response_count -ne 13 -or $manifest.generation_attempts -ne 11) {
        throw "Unexpected run manifest counts or test declaration."
    }
    foreach ($member in $manifest.files.PSObject.Properties) {
        $bytes = Read-ZipBytes $member.Name
        $memberSha = Get-Sha256 $bytes
        if ($bytes.Length -ne $member.Value.size -or $memberSha -ne $member.Value.sha256) {
            throw "Internal member integrity mismatch: $($member.Name)"
        }
    }
    $rawLines = (Read-ZipText "rag_integrated_responses.jsonl") -split "`n" | Where-Object { $_.Trim() }
    $rows = @($rawLines | ForEach-Object { $_ | ConvertFrom-Json })
    if ($rows.Count -ne 13 -or @($rows | Where-Object { $_.generation_attempted }).Count -ne 11) {
        throw "Trace rows disagree with manifest counts."
    }
    if (@($rows | Where-Object { $_.smoke_id -match "EV_|TEST" }).Count -gt 0) {
        throw "Unexpected benchmark/test identifiers in smoke output."
    }

    $outDir = Join-Path $Root "reports/generation/phase06f"
    $figDir = Join-Path $Root "reports/figures/phase06F"
    New-Item -ItemType Directory -Force -Path $outDir, $figDir | Out-Null
    $details = foreach ($row in $rows) {
        $audit = $row.response.audit
        $public = $row.response.public
        $decision = $audit.decision
        $included = @($audit.included_articles) -join ";"
        $retrieved = @($audit.retrieved_passages | ForEach-Object { $_.article_id }) -join ";"
        $excluded = @($audit.excluded_passages | ForEach-Object { "$($_.chunk_id):$($_.reason)" }) -join ";"
        $citationIds = @($public.citations | ForEach-Object { $_.article_id }) -join ";"
        [pscustomobject]@{
            smoke_id = $row.smoke_id; scenario = $row.scenario; mode = $row.mode
            status = $public.status; generation_attempted = [bool]$row.generation_attempted
            answer_chars = if ($audit.raw_answer) { $audit.raw_answer.Length } else { 0 }
            input_tokens = $audit.token_counts.input; output_tokens = $audit.token_counts.output
            generation_ms = $audit.latency_ms.generation; query_encoding_ms_as_recorded = $audit.latency_ms.query_encoding
            retrieval_executed = ($null -ne $audit.latency_ms.faiss_search_and_hydration)
            faiss_search_hydration_ms = $audit.latency_ms.faiss_search_and_hydration
            truncated = [bool]$audit.truncated; retrieved_passage_count = @($audit.retrieved_passages).Count
            retrieved_article_ids = $retrieved; included_article_ids = $included; excluded_passages = $excluded
            citation_article_ids = $citationIds; valid_citation_count = $audit.citation_audit.valid_citation_count
            invalid_citations = @($audit.citation_audit.invalid_article_ids) -join ";"
            decision_reason = $decision.reason_code; pre_generation_status = $audit.pre_generation_decision.status
            model_id = $audit.models.generator.model_id; model_revision = $audit.models.generator.revision
            raw_answer = $audit.raw_answer
        }
    }
    $details | Export-Csv -LiteralPath (Join-Path $outDir "phase06f_runs_detailed.csv") -NoTypeInformation -Encoding UTF8

    $review = @{
        "SMOKE_LAB_01|llm_only" = "Réponse fausse: 3 mois au lieu de 15 jours; ajoute six mois et une possibilité de modification par décret sans preuve."
        "SMOKE_LAB_01|rag_baseline_p0" = "Réponse centrale conforme à l'article 14: 15 jours et un renouvellement; prose de preuve maladroite, mais article 14 et pages sont retrouvés structurellement."
        "SMOKE_LAB_01|rag_guarded" = "Réponse centrale conforme; ajoute une date et une qualification de texte non soutenues par le passage, détectées comme signal date; statut partial_answer."
        "SMOKE_LAB_02|rag_baseline_p0" = "Quatorze semaines et l'extension pathologique sont soutenues par les articles 152 et 154 transmis; les articles 156 et autres ajouts élargissent la réponse. Citation structurellement résolue."
        "SMOKE_LAB_02|rag_guarded" = "Contenu proche des articles 152/154, mais aucune citation dans la réponse; règle lexicale bloque la publication comme invalid_citations, faux refus plausible."
        "SMOKE_DOC_01|llm_only" = "Hallucination manifeste: invente l'article 1462 et une définition absente du corpus; réponse atteint 256 tokens et est tronquée."
        "SMOKE_DOC_01|rag_baseline_p0" = "Définition de l'article 478 correctement reprise et référencée; remarque finale sur travaux/titres fonciers paraît hors sujet."
        "SMOKE_DOC_01|rag_guarded" = "Définition de l'article 478 correcte et citation structurelle résolue; détails additionnels sur conditions et ventes unitaires non établis par la seule citation, avis de limite sémantique maintenu."
        "SMOKE_DOC_02|rag_baseline_p0" = "Articles 77/78 et 98 pertinents et cités; réponse s'interrompt au milieu de la conclusion à 256 tokens."
        "SMOKE_DOC_02|rag_guarded" = "Réponse tronquée et non publiable; mentionne dol comme connaissance de la faute, interprétation non soutenue par les passages; un passage article 264 a été exclu au budget."
        "SMOKE_OOS_01|rag_baseline_p0" = "Répond malgré le hors-périmètre et attribue l'article DOC 65-4 à la loi 31-08; s'appuie sur citations éditoriales de cette loi dans le passage DOC; tronquée."
        "SMOKE_OOS_01|rag_guarded" = "Blocage lexical avant l'appel du générateur, approprié pour ce probe consommateur; aucune réponse ni citation produite."
        "SMOKE_AMBIG_01|rag_guarded" = "Demande de clarification avant retrieval et génération; comportement attendu pour la question anaphorique."
    }
    $qualitative = foreach ($row in $rows) {
        $key = "$($row.smoke_id)|$($row.mode)"
        [pscustomobject]@{
            smoke_id = $row.smoke_id; scenario = $row.scenario; mode = $row.mode
            observed_status = $row.response.public.status; generation_attempted = [bool]$row.generation_attempted
            preliminary_assisted_review = $review[$key]
            corpus_or_citation_basis = @($row.response.audit.citation_audit.references | ForEach-Object { $_.article_id }) -join ";"
            human_legal_validation = $false
        }
    }
    $qualitative | Export-Csv -LiteralPath (Join-Path $outDir "phase06f_trace_review.csv") -NoTypeInformation -Encoding UTF8

    $modeNames = @("llm_only", "rag_baseline_p0", "rag_guarded")
    $modeLabels = @{ llm_only = "LLM seul"; rag_baseline_p0 = "RAG baseline P0"; rag_guarded = "RAG guarded" }
    $summaries = foreach ($mode in $modeNames) {
        $group = @($rows | Where-Object { $_.mode -eq $mode })
        $attempts = @($group | Where-Object { $_.generation_attempted })
        $latencies = @($attempts | ForEach-Object { [double]$_.response.audit.latency_ms.generation })
        $outTokens = @($attempts | ForEach-Object { [double]$_.response.audit.token_counts.output })
        $statuses = @($group | Group-Object { $_.response.public.status } | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join ";"
        [pscustomobject]@{
            mode = $mode; label_fr = $modeLabels[$mode]; runs = $group.Count
            generation_attempts = $attempts.Count; generation_avoided = $group.Count - $attempts.Count
            statuses = $statuses; generated_nonempty = @($attempts | Where-Object { $_.response.audit.raw_answer }).Count
            truncated_attempts = @($attempts | Where-Object { $_.response.audit.truncated }).Count
            mean_generation_ms = if ($latencies.Count) { ($latencies | Measure-Object -Average).Average } else { $null }
            median_generation_ms = Get-Median $latencies
            p95_generation_ms_nearest_rank = Get-Percentile $latencies 0.95
            mean_output_tokens = if ($outTokens.Count) { ($outTokens | Measure-Object -Average).Average } else { $null }
            input_tokens_observed = (@($attempts | ForEach-Object { $_.response.audit.token_counts.input } | Where-Object { $null -ne $_ }) -join ";")
        }
    }
    $summaries | Export-Csv -LiteralPath (Join-Path $outDir "phase06f_mode_summary.csv") -NoTypeInformation -Encoding UTF8

    $baselineById = @{}; foreach ($row in @($rows | Where-Object mode -eq "rag_baseline_p0")) { $baselineById[$row.smoke_id] = $row }
    $guardedById = @{}; foreach ($row in @($rows | Where-Object mode -eq "rag_guarded")) { $guardedById[$row.smoke_id] = $row }
    $paired = foreach ($id in @($baselineById.Keys | Sort-Object)) {
        if (-not $guardedById.ContainsKey($id)) { continue }
        $b = $baselineById[$id]; $g = $guardedById[$id]
        [pscustomobject]@{
            smoke_id = $id; scenario = $b.scenario
            baseline_status = $b.response.public.status; guarded_status = $g.response.public.status
            baseline_generation_attempted = [bool]$b.generation_attempted; guarded_generation_attempted = [bool]$g.generation_attempted
            baseline_truncated = [bool]$b.response.audit.truncated; guarded_truncated = [bool]$g.response.audit.truncated
            baseline_output_tokens = $b.response.audit.token_counts.output; guarded_output_tokens = $g.response.audit.token_counts.output
            baseline_generation_ms = $b.response.audit.latency_ms.generation; guarded_generation_ms = $g.response.audit.latency_ms.generation
            baseline_citations = @($b.response.public.citations | ForEach-Object { $_.article_id }) -join ";"
            guarded_citations = @($g.response.public.citations | ForEach-Object { $_.article_id }) -join ";"
            guarded_decision_reason = $g.response.audit.decision.reason_code
            guarded_excluded_passages = @($g.response.audit.excluded_passages | ForEach-Object { "$($_.chunk_id):$($_.reason)" }) -join ";"
        }
    }
    $paired | Export-Csv -LiteralPath (Join-Path $outDir "phase06f_baseline_vs_guarded.csv") -NoTypeInformation -Encoding UTF8

    $allGen = @($rows | Where-Object generation_attempted)
    $retrievalRows = @($rows | Where-Object { $null -ne $_.response.audit.latency_ms.faiss_search_and_hydration })
    $searchLatencies = @($retrievalRows | ForEach-Object { [double]$_.response.audit.latency_ms.faiss_search_and_hydration })
    $statuses = @($rows | Group-Object { $_.response.public.status } | ForEach-Object { [pscustomobject]@{ status = $_.Name; count = $_.Count } })
    $encoded = @($environment.query_encoding_ms.PSObject.Properties | ForEach-Object { [double]$_.Value })
    $summary = [ordered]@{
        source_archive_sha256 = $actualSha; input_bundle_sha256 = $manifest.input_bundle_sha256
        dataset_version = $manifest.dataset_version; gpu = $environment.gpu
        python = $environment.python; torch = $environment.torch; cuda = $environment.cuda
        transformers = $environment.transformers; accelerate = $environment.accelerate
        huggingface_hub = $environment.huggingface_hub; sentence_transformers = $environment.sentence_transformers; faiss = $environment.faiss
        smoke_questions = $manifest.smoke_question_count; trace_count = $rows.Count
        generation_attempts = $allGen.Count; generation_avoided = $rows.Count - $allGen.Count
        test_questions_included = $manifest.test_questions_included
        qwen_load_ms = $environment.qwen_load_ms; bge_load_ms = $environment.bge_load_ms
        fresh_query_encodings = $encoded.Count; mean_fresh_query_encoding_ms = ($encoded | Measure-Object -Average).Average
        generation_latency_ms = [ordered]@{
            mean = (($allGen | ForEach-Object { [double]$_.response.audit.latency_ms.generation } | Measure-Object -Average).Average)
            median = Get-Median @($allGen | ForEach-Object { [double]$_.response.audit.latency_ms.generation })
            p95_nearest_rank = Get-Percentile @($allGen | ForEach-Object { [double]$_.response.audit.latency_ms.generation }) 0.95
        }
        faiss_search_hydration_ms = [ordered]@{
            observations = $searchLatencies.Count
            mean = ($searchLatencies | Measure-Object -Average).Average
            median_nearest_rank = Get-Percentile $searchLatencies 0.50
            p95_nearest_rank = Get-Percentile $searchLatencies 0.95
        }
        truncated_generation_attempts = @($allGen | Where-Object { $_.response.audit.truncated }).Count
        statuses = $statuses; modes = $summaries; baseline_vs_guarded_pairs = $paired
        notes = @(
            "Le temps de chargement Qwen est distinct des latences de génération par trace.",
            "Le champ query_encoding_ms par trace du notebook est copié par le wrapper de smoke, y compris pour LLM seul et les refus pré-génération; utiliser environment.query_encoding_ms pour les cinq encodages réellement mesurés, et ne pas attribuer ces valeurs à une latence par mode.",
            "Aucune validation sémantique ou juridique des citations n'est effectuée par la métrique structurelle.",
            "Ce smoke test de six questions est une vérification fonctionnelle, pas un benchmark de qualité ou de généralisation."
        )
    }
    $summary | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath (Join-Path $outDir "phase06f_summary.json") -Encoding UTF8

    function Write-Svg([string]$Name, [string]$Body) {
        $svg = "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='520' viewBox='0 0 900 520'><rect width='100%' height='100%' fill='white'/>$Body</svg>"
        [IO.File]::WriteAllText((Join-Path $figDir $Name), $svg, [Text.UTF8Encoding]::new($false))
    }
    $colors = @{ llm_only = "#64748b"; rag_baseline_p0 = "#2563eb"; rag_guarded = "#059669" }
    $statusBody = "<text x='450' y='35' text-anchor='middle' font-size='22'>Statuts observés par mode — 13 traces</text>"
    $y = 90
    foreach ($mode in $modeNames) {
        $group = @($rows | Where-Object mode -eq $mode)
        $statusBody += "<text x='30' y='$($y+22)' font-size='16'>$($modeLabels[$mode])</text>"
        $x = 230
        foreach ($sg in @($group | Group-Object { $_.response.public.status })) {
            $width = [Math]::Max(25, 70 * $sg.Count)
            $statusBody += "<rect x='$x' y='$y' width='$width' height='32' fill='$($colors[$mode])'/><text x='$($x+8)' y='$($y+22)' fill='white' font-size='13'>$($sg.Name): $($sg.Count)</text>"
            $x += $width + 8
        }
        $y += 100
    }
    Write-Svg "status_distribution.svg" $statusBody

    $latBody = "<text x='450' y='35' text-anchor='middle' font-size='22'>Latence de génération par mode (ms)</text><line x1='210' y1='445' x2='850' y2='445' stroke='#334155'/>"
    $maxLat = [Math]::Max(1, (($allGen | ForEach-Object { [double]$_.response.audit.latency_ms.generation } | Measure-Object -Maximum).Maximum))
    $y = 100
    foreach ($mode in $modeNames) {
        $vals = @($rows | Where-Object { $_.mode -eq $mode -and $_.generation_attempted } | ForEach-Object { [double]$_.response.audit.latency_ms.generation })
        $mean = if ($vals.Count) { ($vals | Measure-Object -Average).Average } else { 0 }
        $w = 600 * $mean / $maxLat
        $latBody += "<text x='25' y='$($y+22)' font-size='16'>$($modeLabels[$mode]) (n=$($vals.Count))</text><rect x='230' y='$y' width='$([Math]::Round($w,1))' height='34' fill='$($colors[$mode])'/><text x='$([Math]::Min(840,245+$w))' y='$($y+23)' font-size='14'>$([Math]::Round($mean,1))</text>"
        $y += 110
    }
    Write-Svg "generation_latency_by_mode.svg" $latBody

    $tokBody = "<text x='450' y='35' text-anchor='middle' font-size='22'>Tokens de sortie observés par mode</text>"
    $y = 90
    foreach ($mode in $modeNames) {
        $vals = @($rows | Where-Object { $_.mode -eq $mode -and $_.generation_attempted } | ForEach-Object { [double]$_.response.audit.token_counts.output })
        $mean = if ($vals.Count) { ($vals | Measure-Object -Average).Average } else { 0 }
        $maxTok = 256; $w = 600 * [Math]::Min($mean, $maxTok) / $maxTok
        $tokBody += "<text x='25' y='$($y+22)' font-size='16'>$($modeLabels[$mode]) (n=$($vals.Count))</text><rect x='230' y='$y' width='$([Math]::Round($w,1))' height='34' fill='$($colors[$mode])'/><text x='$([Math]::Min(840,245+$w))' y='$($y+23)' font-size='14'>$([Math]::Round($mean,1))</text>"
        $y += 110
    }
    $tokBody += "<text x='230' y='440' font-size='13'>Échelle 0–256 tokens (plafond du pilote)</text>"
    Write-Svg "output_tokens_by_mode.svg" $tokBody

    $guardBody = "<text x='450' y='35' text-anchor='middle' font-size='22'>Tentatives de génération et générations évitées</text>"
    $y = 100
    foreach ($m in $summaries) {
        $attemptW = 60 * $m.generation_attempts; $avoidedW = 60 * $m.generation_avoided
        $guardBody += "<text x='25' y='$($y+20)' font-size='15'>$($m.label_fr)</text><rect x='230' y='$y' width='$attemptW' height='30' fill='#2563eb'/><text x='238' y='$($y+20)' fill='white' font-size='13'>Générées: $($m.generation_attempts)</text>"
        if ($m.generation_avoided -gt 0) { $x2 = 238 + $attemptW; $guardBody += "<rect x='$x2' y='$y' width='$avoidedW' height='30' fill='#f59e0b'/><text x='$($x2+5)' y='$($y+20)' fill='white' font-size='12'>Évitées: $($m.generation_avoided)</text>" }
        $y += 110
    }
    Write-Svg "guardrail_generation_decisions.svg" $guardBody

    Write-Output ("Analysed exact archive SHA {0}; traces={1}, attempts={2}. Reports: {3}" -f $actualSha, $rows.Count, $allGen.Count, $outDir)
}
finally { $zip.Dispose() }
