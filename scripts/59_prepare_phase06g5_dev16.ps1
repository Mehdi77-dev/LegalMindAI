param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path)
$ErrorActionPreference = 'Stop'
$candidateFile = Join-Path $Root 'data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl'
$eligibleFile = Join-Path $Root 'artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl'
$outDir = Join-Path $Root 'data/evaluation/candidates'
$reviewDir = Join-Path $Root 'reports/generation/phase06g5'
$selectedPath = Join-Path $outDir 'phase06g5_g0_g1_dev16_candidate.jsonl'
$csvPath = Join-Path $reviewDir 'dev16_human_review.csv'
$mdPath = Join-Path $reviewDir 'dev16_review.md'
$coveredLabor = @('G6G3_DEV_006','G6G3_DEV_008','G6G3_DEV_011','G6G3_DEV_012','G6G3_DEV_014','G6G3_DEV_015')
$coveredObligations = @('G6G3_DEV_018','G6G3_DEV_020','G6G3_DEV_022','G6G3_DEV_023','G6G3_DEV_026','G6G3_DEV_028')
$outOfScope = @('G6G3_DEV_030','G6G3_DEV_031','G6G3_DEV_032','G6G3_DEV_033')
$selectedIds = @($coveredLabor + $coveredObligations + $outOfScope)
$historicalIds = @('G6G3_DEV_004','G6G3_DEV_005','G6G3_DEV_013','G6G3_DEV_019','G6G3_DEV_024','G6G3_DEV_027','G6G3_DEV_029','G6G3_DEV_034')
$candidates = @{}
foreach ($line in Get-Content -LiteralPath $candidateFile -Encoding UTF8) {
    if ($line.Trim()) { $row = $line | ConvertFrom-Json; if ($candidates.ContainsKey($row.question_id)) { throw "Duplicate candidate ID: $($row.question_id)" }; $candidates[$row.question_id] = $row }
}
$eligible = @{}
foreach ($line in Get-Content -LiteralPath $eligibleFile -Encoding UTF8) {
    if ($line.Trim()) { $row = $line | ConvertFrom-Json; if ($row.eligible_for_reliable_retrieval -eq $true) { $eligible[$row.article_id] = $row } }
}
if ($coveredLabor.Count -ne 6 -or $coveredObligations.Count -ne 6 -or $outOfScope.Count -ne 4 -or $selectedIds.Count -ne 16 -or (@($selectedIds | Select-Object -Unique).Count -ne 16)) { throw 'Selection counts/IDs are invalid' }
if (@($selectedIds | Where-Object { $_ -in $historicalIds }).Count) { throw 'A question used in Phase 6G.4 is selected again' }
$selected = foreach ($id in $selectedIds) {
    if (-not $candidates.ContainsKey($id)) { throw "Candidate ID not found: $id" }
    $row = $candidates[$id]
    if ($row.split -ne 'dev_candidate' -or $row.annotation_status -ne 'pending') { throw "Not a pending dev candidate: $id" }
    $shouldAnswer = $id -notin $outOfScope
    if ([bool]$row.answerable -ne $shouldAnswer) { throw "Unexpected answerable status: $id" }
    foreach ($articleId in @($row.candidate_article_ids)) { if (-not $eligible.ContainsKey($articleId)) { throw "Candidate article is not eligible: $id/$articleId" } }
    if ($shouldAnswer -and @($row.supporting_passages).Count -eq 0) { throw "Covered question lacks documentary passage: $id" }
    if (-not $shouldAnswer -and (@($row.candidate_article_ids).Count -gt 0 -or @($row.supporting_passages).Count -gt 0)) { throw "OOS candidate has article references: $id" }
    $row
}
$norm = @($selected | ForEach-Object { ([regex]::Replace($_.question.ToLowerInvariant(), '\s+', ' ')).Trim() })
if (@($norm | Select-Object -Unique).Count -ne $norm.Count) { throw 'Duplicate normalized question text in selected candidates' }
$null = New-Item -ItemType Directory -Force -Path $reviewDir
$jsonl = ($selected | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 30 -Compress }) -join "`n"
[IO.File]::WriteAllText($selectedPath, $jsonl + "`n", [Text.UTF8Encoding]::new($false))

$reviewRows = foreach ($row in $selected) {
    [pscustomobject]@{
        question_id=$row.question_id; question=$row.question; legal_domain=$row.legal_domain
        question_type=(@($row.question_type) -join ';'); answerable_candidate=$row.answerable
        candidate_article_ids=(@($row.candidate_article_ids) -join ';')
        exact_supporting_passages=(ConvertTo-Json -Compress -Depth 20 -InputObject $row.supporting_passages)
        expected_elements_for_review_only=(@($row.expected_answer_elements) -join ' | ')
        interpretation_risks=(@($row.interpretation_risks) -join ' | ')
        out_of_scope_reason=$row.out_of_scope_reason; annotation_status='pending'
        human_decision='pending'; reviewer_notes=''
    }
}
$reviewRows | Export-Csv -LiteralPath $csvPath -NoTypeInformation -Encoding UTF8
$md = [Collections.Generic.List[string]]::new()
$md.Add('# Revue humaine proposée — pilote G0/G1 sur 16 candidates dev')
$md.Add('')
$md.Add('Sélection faite par catégories avant génération, sans résultats génératifs. Toutes les annotations restent `pending`. Les références et réponses attendues sont locales et ne seront pas transmises au modèle. Ce document est une préparation de revue, pas une validation juridique.')
$md.Add('')
$md.Add("Couverture proposée : 6 travail, 6 obligations/contrats, 4 hors périmètre. Le pool restant ne contient pas de candidate couverte non utilisée étiquetée multi_article avec plusieurs références : les seules multi-articles déjà présentes (DEV_024/027) appartiennent au pilote 6G.4 et sont exclues ici. La diversité multi-articles n'est donc pas surreprésentée dans cette extension.")
foreach ($row in $selected) {
    $md.Add('')
    $md.Add("## $($row.question_id) — $($row.legal_domain) — $($row.question_type -join ', ')")
    $md.Add('')
    $md.Add("**Question :** $($row.question)")
    $md.Add('')
    if ($row.answerable) {
        $md.Add("**Articles candidats :** $($row.candidate_article_ids -join ', ')")
        $md.Add('')
        foreach ($passage in $row.supporting_passages) {
            $md.Add("**Passage exact — $($passage.article_id), p. $($passage.page_start)-$($passage.page_end) :**")
            $md.Add('')
            $md.Add('> ' + (($passage.canonical_text -split "`r?`n") -join "`n> "))
            $md.Add('')
        }
        $md.Add('**Éléments attendus, pour revue uniquement :**')
        foreach ($element in $row.expected_answer_elements) { $md.Add("- $element") }
        $md.Add('')
        $md.Add("**Risques d'interprétation :**")
        foreach ($risk in $row.interpretation_risks) { $md.Add("- $risk") }
    } else {
        $md.Add("**Motif de proposition hors périmètre :** $($row.out_of_scope_reason)")
        $md.Add('')
        $md.Add("Aucun article de référence n'est associé.")
    }
    $md.Add('')
    $md.Add('**Décision humaine :** pending — formulation / périmètre / sources / éléments attendus à confirmer.')
}
[IO.File]::WriteAllText($mdPath, ($md -join "`n") + "`n", [Text.UTF8Encoding]::new($false))
Write-Output "Selected $($selected.Count): work=$($coveredLabor.Count); obligations=$($coveredObligations.Count); out_of_scope=$($outOfScope.Count)"
Write-Output "Candidate JSONL: $selectedPath"
Write-Output "Human review CSV: $csvPath"
Write-Output "Review sheet: $mdPath"
