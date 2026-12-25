$ErrorActionPreference = 'Stop'
$changes = @{
    EV_001 = "Selon l'article 14 du Code du travail, quelle est la durée initiale de référence de la période d'essai d'un ouvrier en CDI, et combien de fois peut-elle être renouvelée ?"
    EV_025 = "Dans quelles conditions la solidarité entre débiteurs peut-elle être établie selon l'article 164 du DOC ?"
    EV_028 = "Pour un bien mobilier autre qu'un animal, dans quel délai l'acheteur doit-il notifier un défaut au vendeur et quelles exceptions prévoit l'article 553 du DOC ?"
    EV_037 = "Selon l'article 16 du Code du travail, dans quels cas un contrat de travail à durée déterminée peut-il être conclu ?"
    EV_038 = "Dans les secteurs non agricoles, quelle règle l'article 17 du Code du travail prévoit-il pour le CDD lors de l'ouverture d'une entreprise ou du lancement d'un nouveau produit ?"
    EV_051 = "Quelle durée normale de travail l'article 184 fixe-t-il dans les activités non agricoles et quels régimes de répartition le décret 2-04-569 permet-il à l'employeur ?"
    EV_056 = "Quelles actions des marchands, fournisseurs et fabricants pour des fournitures destinées aux besoins de la profession d'autres professionnels se prescrivent par cinq ans selon l'article 388 du DOC ?"
}
$reviewPath = 'reports/retrieval/annotation_review.md'
$review = Get-Content $reviewPath -Raw -Encoding utf8
$enc = [System.Text.UTF8Encoding]::new($false)
foreach ($file in @('retrieval_questions.jsonl','annotation_review_queue.jsonl')) {
    $path = Join-Path 'data/evaluation' $file
    $rows = @(Get-Content $path -Encoding utf8 | ConvertFrom-Json)
    foreach ($row in $rows) {
        if ($changes.ContainsKey($row.question_id)) {
            $old = $row.question
            $row.question = $changes[$row.question_id]
            $review = $review.Replace($old, $row.question)
        }
    }
    $lines = @($rows | ForEach-Object { $_ | ConvertTo-Json -Compress -Depth 20 })
    [System.IO.File]::WriteAllText((Join-Path (Get-Location).Path $path), (($lines -join "`n") + "`n"), $enc)
}
[System.IO.File]::WriteAllText((Join-Path (Get-Location).Path $reviewPath), $review, $enc)
'seven_questions_updated'
