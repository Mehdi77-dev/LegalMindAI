param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [double]$NearDuplicateReviewThreshold = 0.48
)
$ErrorActionPreference = 'Stop'
Set-Location $Root

$specPath = 'data/evaluation/candidates/phase06g3_dev_question_specs.jsonl'
$chunksPath = 'artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl'
$articlesPath = 'data/versions/legal_articles_v1.1.0_candidate/legal_articles.jsonl'
$officialQuestionsPath = 'data/evaluation/retrieval_questions.jsonl'
$officialJudgmentsPath = 'data/evaluation/relevance_judgments.jsonl'
$outPath = 'data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl'
$reviewPath = 'reports/generation/phase06g/phase06g3_human_review.csv'
$reportPath = 'reports/phase06G3_dev_extension_report.md'

function Read-JsonLines([string]$Path) {
    Get-Content -LiteralPath $Path -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json }
}
function Read-DevQuestionsOnly([string]$Path) {
    $records = [Collections.Generic.List[object]]::new()
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ($line -match '"split"\s*:\s*"dev"') { $records.Add(($line | ConvertFrom-Json)) }
    }
    return @($records)
}
function Normalize-Question([string]$Text) {
    $decomposed = $Text.Normalize([Text.NormalizationForm]::FormD).ToLowerInvariant()
    $builder = [Text.StringBuilder]::new()
    foreach ($ch in $decomposed.ToCharArray()) {
        if ([Globalization.CharUnicodeInfo]::GetUnicodeCategory($ch) -ne [Globalization.UnicodeCategory]::NonSpacingMark) { [void]$builder.Append($ch) }
    }
    return (([regex]::Replace($builder.ToString(), '[^\p{L}\p{Nd}]+', ' ').Trim() -split '\s+') -join ' ')
}
function Get-TokenTrigrams([string]$Text) {
    $tokens = @((Normalize-Question $Text) -split '\s+' | Where-Object { $_ })
    $set = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    if ($tokens.Count -lt 3) { if ($tokens.Count) { [void]$set.Add(($tokens -join ' ')) }; return $set }
    for ($i = 0; $i -le $tokens.Count - 3; $i++) { [void]$set.Add(($tokens[$i..($i+2)] -join ' ')) }
    return $set
}
function Get-Jaccard([string]$A, [string]$B) {
    $left = Get-TokenTrigrams $A; $right = Get-TokenTrigrams $B
    if ($left.Count -eq 0 -or $right.Count -eq 0) { return 0.0 }
    $intersection = 0
    foreach ($item in $left) { if ($right.Contains($item)) { $intersection++ } }
    return [double]$intersection / [double]($left.Count + $right.Count - $intersection)
}

$specs = @(Read-JsonLines $specPath)
$chunks = @(Read-JsonLines $chunksPath)
$articles = @(Read-JsonLines $articlesPath)
$devQuestions = @(Read-DevQuestionsOnly $officialQuestionsPath)
$devJudgments = @(Read-DevQuestionsOnly $officialJudgmentsPath)
if ($specs.Count -lt 30 -or $specs.Count -gt 40) { throw "Expected 30-40 specs; found $($specs.Count)." }
if (@($specs.question_id | Select-Object -Unique).Count -ne $specs.Count) { throw 'Candidate question_id values are not unique.' }
if (@($chunks.chunk_id | Select-Object -Unique).Count -ne $chunks.Count) { throw 'Canonical chunk IDs are not unique.' }
if (@($articles.article_id | Select-Object -Unique).Count -ne $articles.Count) { throw 'Candidate corpus article IDs are not unique.' }
if ($devQuestions.Count -ne 36) { throw "Expected 36 existing dev questions, found $($devQuestions.Count)." }
$existingIds = @{}; foreach ($q in $devQuestions) { $existingIds[[string]$q.question_id] = $true }
$existingDevArticleIds = @{}; foreach ($j in $devJudgments) { if ($j.article_id) { $existingDevArticleIds[[string]$j.article_id] = $true } }

$articleMap = @{}; foreach ($a in $articles) { $articleMap[[string]$a.article_id] = $a }
$chunkGroups = @{}; foreach ($g in ($chunks | Group-Object parent_article_id)) { $chunkGroups[[string]$g.Name] = @($g.Group | Sort-Object start_offset) }
$newRecords = [Collections.Generic.List[object]]::new()
$reviewRows = [Collections.Generic.List[object]]::new()
$ocrLike = [Collections.Generic.List[string]]::new()

foreach ($spec in $specs) {
    if ($existingIds.ContainsKey([string]$spec.question_id)) { throw "Candidate ID collides with an existing dev ID: $($spec.question_id)" }
    $isMultiArticle = @($spec.question_type | Where-Object { $_ -eq 'multi_article' }).Count -gt 0
    $referenceCount = @($spec.candidate_article_ids).Count
    if ($spec.answerable -and $isMultiArticle -and $referenceCount -lt 2) { throw "multi_article label requires at least two candidate articles: $($spec.question_id)" }
    if ($spec.answerable -and -not $isMultiArticle -and $referenceCount -gt 1) { throw "Question with multiple candidate articles must be labeled multi_article: $($spec.question_id)" }
    if ($spec.answerable -and @($spec.candidate_article_ids).Count -eq 0) { throw "Answerable candidate lacks articles: $($spec.question_id)" }
    if (-not $spec.answerable -and @($spec.candidate_article_ids).Count -ne 0) { throw "Out-of-scope candidate must not have article references: $($spec.question_id)" }
    $support = [Collections.Generic.List[object]]::new()
    $articleRefs = [Collections.Generic.List[object]]::new()
    $judgments = [Collections.Generic.List[object]]::new()
    foreach ($articleId in @($spec.candidate_article_ids)) {
        if (-not $articleMap.ContainsKey([string]$articleId)) { throw "Reference is absent from candidate article dataset: $articleId" }
        $article = $articleMap[[string]$articleId]
        if (-not $article.eligible_for_reliable_retrieval -or $article.verification_status -eq 'ocr_review_required') { $ocrLike.Add([string]$articleId); throw "Ineligible/OCR article reference rejected: $articleId" }
        if ($article.dataset_version -ne '1.1.0-candidate') { throw "Wrong dataset version for ${articleId}: $($article.dataset_version)" }
        if (-not $chunkGroups.ContainsKey([string]$articleId)) { throw "No canonical chunks found for $articleId" }
        $articleChunks = @($chunkGroups[[string]$articleId])
        foreach ($c in $articleChunks) {
            if ($c.parent_article_id -ne $articleId -or $c.document_id -ne $article.document_id -or $c.dataset_version -ne '1.1.0-candidate') { throw "Chunk/article mapping mismatch for $($c.chunk_id)" }
            if ([string]$c.legal_domain -ne [string]$article.legal_domain) { throw "Legal-domain mismatch for $($c.chunk_id)" }
            $support.Add([ordered]@{
                source_id = "SRC:$($c.chunk_id)"
                chunk_id = $c.chunk_id
                article_id = $articleId
                article_number = $article.article_number
                document_id = $article.document_id
                document_title = $article.document_title
                legal_domain = $article.legal_domain
                canonical_text = $c.canonical_text
                source_page_ids = @($c.source_page_ids)
                page_start = $article.page_start
                page_end = $article.page_end
                source_url = $article.source_url
                source_sha256 = $c.source_sha256
                legal_reference = $article.legal_reference
                publication_date = $article.publication_date
                consolidation_date = $article.consolidation_date
                version_status = $article.version_status
                dataset_version = $c.dataset_version
            })
        }
        $articleRefs.Add([ordered]@{
            article_id = $article.article_id
            article_number = $article.article_number
            document_id = $article.document_id
            document_title = $article.document_title
            legal_domain = $article.legal_domain
            legal_reference = $article.legal_reference
            source_url = $article.source_url
            page_start = $article.page_start
            page_end = $article.page_end
            publication_date = $article.publication_date
            consolidation_date = $article.consolidation_date
            version_status = $article.version_status
            dataset_version = $article.dataset_version
            eligibility = 'eligible_for_reliable_retrieval'
        })
        $judgments.Add([ordered]@{ article_id = $articleId; relevance_grade = 2; status = 'candidate_pending_human_review' })
    }
    $record = [ordered]@{
        question_id = $spec.question_id
        question = $spec.question
        legal_domain = $spec.legal_domain
        question_type = @($spec.question_type)
        candidate_article_ids = @($spec.candidate_article_ids)
        candidate_relevance_judgments = @($judgments)
        supporting_passages = @($support)
        source_references = @($articleRefs)
        answerable = [bool]$spec.answerable
        expected_answer_elements = @($spec.expected_answer_elements)
        interpretation_risks = @($spec.interpretation_risks)
        out_of_scope_reason = $spec.out_of_scope_reason
        annotation_status = 'pending'
        split = 'dev_candidate'
        candidate_only = $true
        expected_answer_elements_for_review_only = $true
    }
    $newRecords.Add($record)
    $reviewRows.Add([pscustomobject]@{
        question_id = $spec.question_id
        question = $spec.question
        legal_domain = $spec.legal_domain
        question_type = (@($spec.question_type) -join '; ')
        candidate_articles = ((@($spec.candidate_article_ids)) -join '; ')
        proposed_relevance_grade = if (@($spec.candidate_article_ids).Count) { 2 } else { '' }
        exact_passages = ((@($support | ForEach-Object { "[$($_.source_id)] $($_.canonical_text)" })) -join "`n`n")
        expected_answer_elements = ((@($spec.expected_answer_elements)) -join ' | ')
        interpretation_risks = ((@($spec.interpretation_risks)) -join ' | ')
        out_of_scope_reason = $spec.out_of_scope_reason
        proposed_decision = 'pending: confirmer, modifier ou rejeter'
        formulation_review = 'pending'
        references_review = 'pending'
        passages_review = 'pending'
        scope_review = 'pending'
        expected_answer_review = 'pending'
        human_review_status = 'pending'
        reviewer_notes = ''
    })
}

# Exact duplicate and high-overlap checks compare only candidate text with the 36 dev questions.
$texts = @(); foreach ($q in $devQuestions) { $texts += [pscustomobject]@{ id=$q.question_id; text=$q.question; kind='existing_dev' } }
foreach ($q in $newRecords) { $texts += [pscustomobject]@{ id=$q.question_id; text=$q.question; kind='candidate' } }
$candidateArticleIds = @($newRecords | ForEach-Object { $_.candidate_article_ids } | Where-Object { $_ } | Select-Object -Unique)
$judgmentOverlap = @($candidateArticleIds | Where-Object { $existingDevArticleIds.ContainsKey([string]$_) })
if ($judgmentOverlap.Count) { throw "Candidate article references overlap existing dev judgments: $($judgmentOverlap -join ', ')" }
$pairs = [Collections.Generic.List[object]]::new()
for ($i=0; $i -lt $texts.Count; $i++) {
    for ($j=$i+1; $j -lt $texts.Count; $j++) {
        if ($texts[$i].kind -ne 'candidate' -and $texts[$j].kind -ne 'candidate') { continue }
        $aNorm = Normalize-Question $texts[$i].text; $bNorm = Normalize-Question $texts[$j].text
        if ($aNorm -eq $bNorm) { throw "Exact duplicate question text: $($texts[$i].id) / $($texts[$j].id)" }
        $sim = Get-Jaccard $texts[$i].text $texts[$j].text
        if ($sim -ge $NearDuplicateReviewThreshold) { $pairs.Add([pscustomobject]@{ question_a=$texts[$i].id; question_b=$texts[$j].id; trigram_jaccard=[math]::Round($sim,3); review='manual review required' }) }
    }
}

if ($newRecords.Count -ne $specs.Count) { throw 'Record count changed during assembly.' }
if (@($newRecords | Where-Object { $_.split -ne 'dev_candidate' -or $_.annotation_status -ne 'pending' }).Count) { throw 'Candidate split/status invariant failed.' }
if (@($newRecords | Where-Object { -not $_.answerable -and (@($_.candidate_article_ids).Count -gt 0 -or @($_.supporting_passages).Count -gt 0) }).Count) { throw 'Out-of-scope candidates must not be tied to articles/passages.' }
if (@($newRecords | ForEach-Object { $_.candidate_article_ids } | Where-Object { $_ -match 'CON_LAW_31_08|ocr' }).Count) { throw 'OCR/consumer references found in candidate references.' }

$candidateDir = Split-Path $outPath -Parent; New-Item -ItemType Directory -Force -Path $candidateDir | Out-Null
$reviewDir = Split-Path $reviewPath -Parent; New-Item -ItemType Directory -Force -Path $reviewDir | Out-Null
$jsonl = ($newRecords | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 30 -Compress }) -join "`n"
[IO.File]::WriteAllText((Join-Path $Root $outPath), $jsonl + "`n", [Text.UTF8Encoding]::new($false))
$reviewRows | Export-Csv -LiteralPath (Join-Path $Root $reviewPath) -NoTypeInformation -Encoding UTF8
$candidateHash = (Get-FileHash -LiteralPath (Join-Path $Root $outPath) -Algorithm SHA256).Hash.ToLowerInvariant()
$reviewHash = (Get-FileHash -LiteralPath (Join-Path $Root $reviewPath) -Algorithm SHA256).Hash.ToLowerInvariant()

$domainLines = [Collections.Generic.List[string]]::new()
foreach ($group in ($specs | Group-Object legal_domain)) { $domainLines.Add(('| {0} | {1} |' -f $group.Name, $group.Count)) }
$domainSummary = $domainLines -join "`n"
$typeCounts = @{}
foreach ($spec in $specs) { foreach ($type in $spec.question_type) { if (-not $typeCounts.ContainsKey([string]$type)) { $typeCounts[[string]$type] = 0 }; $typeCounts[[string]$type]++ } }
$typeLines = [Collections.Generic.List[string]]::new()
foreach ($type in ($typeCounts.Keys | Sort-Object)) { $typeLines.Add(('| {0} | {1} |' -f $type, $typeCounts[$type])) }
$typeSummary = $typeLines -join "`n"
$nearText = if ($pairs.Count) { ($pairs | ForEach-Object { "- $($_.question_a) / $($_.question_b) : trigram Jaccard $($_.trigram_jaccard) — revue humaine requise." }) -join "`n" } else { 'Aucun couple au-dessus du seuil de revue trigram Jaccard.' }
$coveredCount = @($newRecords | Where-Object answerable).Count
$oosCount = $newRecords.Count - $coveredCount
$report = @"
# Phase 6G.3 — Extension candidate du jeu dev

## Portée et provenance

Cette extension contient **$($newRecords.Count) questions candidates** distinctes, créées dans un fichier séparé. Elles ne sont pas intégrées au benchmark officiel. Tous les enregistrements portent split=dev_candidate et annotation_status=pending. Les éléments de réponse et niveaux de pertinence sont des propositions de revue, non des annotations validées.

Les passages couverts ont été assemblés verbatim depuis artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl, dans l'ordre start_offset, puis reliés aux métadonnées de data/versions/legal_articles_v1.1.0_candidate/legal_articles.jsonl. Aucun texte canonique n'a été réécrit. Les questions hors périmètre n'ont ni article candidat ni passage associé. Le grade candidat 2 signifie ici « proposition d'article directement pertinent » et reste pending; il ne s'agit pas d'un jugement approuvé.

## Comptages observés

| Domaine | Questions |
|---|---:|
$domainSummary

| Catégorie (comptage non exclusif) | Questions |
|---|---:|
$typeSummary

Questions couvertes candidates : **$coveredCount**. Hors périmètre : **$oosCount**. Les catégories sont multi-étiquettes.

## Contrôles exécutés

- IDs candidats uniques, distincts des IDs des 36 questions dev existantes; aucun identifiant ou contenu de réponse test n'est importé.
- Les 37 jugements candidats dev existants ont été examinés en lecture filtrée; les $($candidateArticleIds.Count) articles candidats distincts ne recoupent aucun article de ces jugements.
- Schéma candidat contrôlé par la construction déterministe; statut pending et split séparé vérifiés.
- Chaque article couvert existe dans le dataset candidat et est eligible_for_reliable_retrieval, version 1.1.0-candidate; chaque chunk correspond à l'article, au document, au domaine et à la version.
- Les articles hors périmètre ne sont associés à aucune référence.
- Références OCR/consommateur rejetées si présentes. Le contenu OCR exclu n'est pas consulté pour produire des passages.
- Doublons textuels normalisés exacts rejetés. Similarité lexicale trigrammes contrôlée contre les questions dev et entre candidates. Seuil de signalement : $NearDuplicateReviewThreshold.

### Paires lexicalement proches à revoir

$nearText

La similarité trigramme est un filtre lexical, pas un jugement de paraphrase sémantique; une revue humaine reste nécessaire même en l'absence de signalement.

## Revue humaine nécessaire

Examiner dans reports/generation/phase06g/phase06g3_human_review.csv les colonnes séparées formulation_review, references_review, passages_review, scope_review et expected_answer_review, toutes initialisées à pending. Vérifier aussi la pertinence candidate, le passage exact et les risques d'interprétation. Les articles multichunks sont conservés sous forme de passages sourcés distincts. Rejeter ou marquer « à vérifier » toute règle dont l'extrait ou le contexte documentaire n'est pas suffisant. La candidate G6G3_DEV_012 se fonde sur le seul article 45 malgré les renvois 154/156 : vérifier si ces dispositions sont nécessaires pour répondre plus complètement. Plusieurs questions citent des articles dont le texte canonique est compact; vérifier la complétude avant approbation.

Aucun questionnement candidat n'est injecté aux benchmarks actuels. Aucune sortie de génération, réponse de référence du split test, donnée d'embedding ou index n'a été consulté/modifié.

## Protocole apparié G0–G4 proposé après revue

1. Geler la liste de candidates approuvées par revue humaine et un jeu de passages identique par question. Conserver toutes les 36 anciennes questions dev sans changement; le test demeure gelé et fermé.
2. Comparer G0 baseline P0 / pipeline 6F / 256 tokens; G1 même configuration à 512; G2 contexte regroupé par article + P0 / 512; G3 contexte réorganisé + P3 / 512; G4 G3 avec garde-fous et validation de citations renforcés. Le modèle, commit, FP16, greedy decoding, retrieval et paramètres communs restent constants. Seule la dimension explicitement prévue change entre chaque paire successive.
3. Sauvegarder progressivement les sorties et passer d'abord un pilote réduit apparié de **8 questions** (2 travail, 2 obligations, 2 cas multi-articles/cas pratiques, 2 OOS si approuvées), puis étendre seulement si les journaux GPU et la qualité technique sont acceptables.
4. Budget de planification, non mesure : le pilote apparié sur 8 questions représente 40 générations. Avec G0 à 256 et G1–G4 à 512 nouveaux tokens max, le plafond est 8 × (256 + 4 × 512) = 18 432 tokens de sortie; pour N questions, 5N générations et 2 304N tokens de sortie au maximum. Les générations réelles peuvent être plus courtes. Le pilote 6B a observé environ 5,98 Gio de VRAM allouée pour Qwen 3B en FP16; c'est une référence passée, pas une garantie de besoin ni de disponibilité. Réserver une session GPU Colab compatible, charger Qwen une fois, séquencer/sauvegarder les variantes et arrêter si la mémoire est insuffisante.
5. Mesures appariées par question : tokens/latence, troncature, réponse vide, citations structurellement résolues, couverture des références candidates, assertions soutenues/non soutenues, abstentions, refus excessifs, fidélité, exhaustivité. Les évaluations qualitatives restent séparées de toute validation humaine. Les labels candidats ne sont jamais fournis au générateur.

Le protocole ne démarre pas dans cette phase. L'expérience et toute intégration officielle attendent la revue humaine des candidates.

## Fichiers

- data/evaluation/candidates/phase06g3_dev_question_specs.jsonl : spécifications de travail.
- data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl : records enrichis avec texte canonique exact et provenance.
- reports/generation/phase06g/phase06g3_human_review.csv : grille de revue.
- scripts/53_prepare_phase06g3_dev_candidate.ps1 : assemblage et contrôles reproductibles.

SHA-256 candidate JSONL : $candidateHash. SHA-256 grille CSV : $reviewHash.

**Statut : extension candidate préparée; revue humaine requise. Aucune question n'est déclarée validée. Phase 6G.4 et Phase 7 non commencées.**
"@
[IO.File]::WriteAllText((Join-Path $Root $reportPath), $report, [Text.UTF8Encoding]::new($false))

Write-Host "Created candidate questions: $($newRecords.Count) (answerable=$coveredCount, out_of_scope=$oosCount)"
Write-Host "Existing dev questions/judgments checked: $($devQuestions.Count)/$($devJudgments.Count); test records were not parsed or used."
Write-Host "Candidate file: $outPath"
Write-Host "Review grid: $reviewPath"
Write-Host "Near-duplicate pairs flagged: $($pairs.Count)"
Write-Host 'All candidate article references passed eligibility and mapping checks.'
