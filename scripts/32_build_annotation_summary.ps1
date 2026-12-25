$ErrorActionPreference = 'Stop'
$questions = @(Get-Content 'data/evaluation/retrieval_questions.jsonl' -Encoding utf8 | ConvertFrom-Json)
$manual = @{
    EV_001 = "L'article 14 fixe quinze jours pour la période initiale de l'ouvrier en CDI et autorise un seul renouvellement."
    EV_025 = "L'article 164 exige un titre exprès, une loi ou une conséquence nécessaire de la nature de l'affaire ; la solidarité ne se présume pas."
    EV_028 = "L'article 553 impose la notification sous sept jours pour les meubles hors animaux, avec exceptions pour vices cachés et empêchement indépendant."
    EV_030 = "L'article 268 traite l'absence de dommages-intérêts ; l'article 269 définit la force majeure et ses exclusions."
    EV_037 = "L'article 16 énumère remplacement, surcroît temporaire, saisonnalité et certains cas réglementaires ou conventionnels."
    EV_038 = "L'article 17 prévoit, hors agriculture, un CDD d'un an renouvelable une fois lors d'une ouverture ou du lancement d'un produit."
    EV_044 = "L'article 44 fait courir le préavis le lendemain de la notification ; EXP_01 demandait sa durée, non son point de départ."
    EV_051 = "L'article 184 fixe 44 h/semaine ou 2 288 h/an ; le décret 2-04-569 précise les régimes de répartition hebdomadaire ou annuelle."
    EV_055 = "Le corps de l'article 85 traite la responsabilité du fait d'autrui ; la concurrence déloyale provient d'une note externe."
    EV_056 = "L'article 388 prévoit cinq ans pour les fournitures entre professionnels destinées aux besoins de leur profession."
    EV_065 = "L'article 549 définit l'étendue de la garantie ; l'article 553 fixe la notification des défauts des meubles."
}
$focus = @('EV_001','EV_025','EV_028','EV_030','EV_037','EV_038','EV_044','EV_051','EV_055','EV_056','EV_065')
function Cell([string]$value) { return (($value -replace '\s+', ' ').Replace('|','\|')).Trim() }
$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add('# Synthèse de révision des 72 questions — Phase 5F.1 bis')
$lines.Add('')
$lines.Add("**Statut :** 72 décisions humaines pending. Les propositions ci-dessous sont assistées, non des validations humaines. Les passages complets et les pages restent dans annotation_review.md. Le grade 2 signifie directement pertinent ; une référence non annotée n’est pas réputée non pertinente.")
$lines.Add('')
$lines.Add('| ID | Question | Article(s) proposé(s) | Proposition de décision | Justification spécifique | Réserves |')
$lines.Add('| --- | --- | --- | --- | --- | --- |')
foreach ($q in $questions) {
    $ids = @($q.expected_article_ids | Where-Object { $_ })
    if ($manual.ContainsKey($q.question_id)) {
        $why = $manual[$q.question_id]
    } elseif (-not $q.answerable) {
        $why = "Le texte visé par la question ($($q.question_type)) est absent du sous-corpus natif éligible ; aucun article positif n'est proposé."
    } else {
        $parts = @()
        foreach ($passage in @($q.supporting_passages)) {
            $text = ($passage.excerpt -replace '^Article\s+\S+\s*', '').Trim()
            $length = [Math]::Min(145, $text.Length)
            $parts += "$($passage.article_id) : $($text.Substring(0,$length).TrimEnd())…"
        }
        $why = $parts -join ' / '
    }
    $reserve = if ($q.question_id -in $focus) { 'Point ciblé : vérifier la formulation, la note ou le recoupement signalé dans la revue détaillée.' } elseif ($q.answerable) { 'Confirmer que toutes les conditions et exceptions de la réponse sont couvertes.' } else { 'Confirmer le caractère hors sous-corpus ; ne pas rattacher artificiellement à un article.' }
    $proposal = if (-not $q.answerable) { 'Hors périmètre proposé ; décision humaine pending' } elseif ($q.question_id -in $focus) { 'Révision ciblée avant approbation ; décision humaine pending' } else { 'Approbation proposée sous contrôle humain ; décision humaine pending' }
    $refs = if ($ids.Count) { $ids -join ', ' } else { 'aucun' }
    $lines.Add("| $($q.question_id) | $(Cell $q.question) | $(Cell $refs) | $(Cell $proposal) | $(Cell $why) | $(Cell $reserve) |")
}
$path = Join-Path (Get-Location).Path 'reports/retrieval/annotation_summary_72.md'
[System.IO.File]::WriteAllText($path, ($lines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
"summary_rows=$($questions.Count) path=$path"
