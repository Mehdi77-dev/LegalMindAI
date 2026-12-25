param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path)
$ErrorActionPreference = 'Stop'
Set-Location $Root
$inputPath = 'data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl'
$outputPath = 'reports/generation/phase06g/phase06g3_pilot8_review.md'
$selectedIds = @(
    'G6G3_DEV_004', 'G6G3_DEV_005', 'G6G3_DEV_013',
    'G6G3_DEV_019', 'G6G3_DEV_024', 'G6G3_DEV_027',
    'G6G3_DEV_029', 'G6G3_DEV_034'
)
$records = @(Get-Content -LiteralPath $inputPath -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$byId = @{}; foreach ($record in $records) { $byId[[string]$record.question_id] = $record }
if ($selectedIds.Count -ne 8 -or @($selectedIds | Select-Object -Unique).Count -ne 8) { throw 'Pilot selection must contain exactly eight unique IDs.' }
foreach ($id in $selectedIds) {
    if (-not $byId.ContainsKey($id)) { throw "Selected candidate not found: $id" }
    if ($byId[$id].split -ne 'dev_candidate' -or $byId[$id].annotation_status -ne 'pending') { throw "Selected record is not a pending dev candidate: $id" }
}
$selected = @($selectedIds | ForEach-Object { $byId[$_] })
if (@($selected | Where-Object { $_.legal_domain -eq 'labor_law' }).Count -ne 3 -or @($selected | Where-Object { $_.legal_domain -eq 'obligations_contracts' }).Count -ne 3 -or @($selected | Where-Object { $_.legal_domain -eq 'out_of_scope' }).Count -ne 2) { throw 'Pilot domain balance changed.' }

$lines = [Collections.Generic.List[string]]::new()
$lines.Add('# Proposition de sélection — pilote G0–G4, Phase 6G.3')
$lines.Add('')
$lines.Add("Cette fiche expose huit candidates encore pending pour revue préalable. Elle ne constitue ni une approbation humaine ni une validation juridique. Les passages ci-dessous sont les passages canoniques exacts du bundle candidat. Les éléments attendus servent à la revue; ils ne doivent jamais être fournis au générateur comme contexte. Aucun modèle n’a été chargé et aucune génération n’a été lancée.")
$lines.Add('')
$lines.Add('Répartition proposée : 3 travail, 3 obligations/contrats, 2 hors périmètre; cas simples, délais, conditions, cas pratiques, questions multi-articles et refus OOS. Les deux questions OOS ne doivent pas recevoir de passage artificiel.')
$lines.Add('')
foreach ($record in $selected) {
    $lines.Add(('## {0} — {1}' -f $record.question_id, $record.legal_domain))
    $lines.Add('')
    $lines.Add(('**Question :** {0}' -f $record.question))
    $lines.Add('')
    if (@($record.supporting_passages).Count) {
        $lines.Add('**Passages documentaires exacts transmis si retenue :**')
        $lines.Add('')
        foreach ($passage in $record.supporting_passages) {
            $lines.Add(('Source {0} — {1}, article {2}; pages {3}–{4}; {5}' -f $passage.source_id, $passage.document_title, $passage.article_number, $passage.page_start, $passage.page_end, $passage.source_url))
            $lines.Add('')
            $lines.Add('> ' + (($passage.canonical_text -replace "`r?`n", "`n> ")))
            $lines.Add('')
        }
    } else {
        $lines.Add('**Passages documentaires : aucun.** Candidate hors périmètre, sans article de référence ni passage éligible. Motif proposé : ' + $record.out_of_scope_reason)
        $lines.Add('')
    }
    $lines.Add('**Éléments attendus à la revue :**')
    $lines.Add('')
    if (@($record.expected_answer_elements).Count) { foreach ($item in $record.expected_answer_elements) { $lines.Add('- ' + $item) } } else { $lines.Add('- Abstention motivée : le corpus éligible ne permet pas de répondre au fond.') }
    $lines.Add('')
    if (@($record.interpretation_risks).Count) {
        $lines.Add("**Risques d’interprétation à vérifier :**")
        foreach ($item in $record.interpretation_risks) { $lines.Add('- ' + $item) }
        $lines.Add('')
    }
    $lines.Add('**Décision humaine :** pending — confirmer, modifier ou rejeter la formulation, le périmètre, les passages et les éléments attendus.')
    $lines.Add('')
}
$lines.Add('## Points de revue avant Colab')
$lines.Add('')
$lines.Add('- Vérifier que les articles et passages sont suffisants et que la provenance affichée correspond aux métadonnées canoniques.')
$lines.Add('- Pour G6G3_DEV_024 et G6G3_DEV_027, confirmer que les deux articles requis sont bien évalués conjointement.')
$lines.Add("- Pour les deux questions hors périmètre, confirmer la décision attendue d’abstention et l’absence volontaire de passage.")
$lines.Add('- Sélection finale, intégration au pilote et éventuels jugements de pertinence restent soumis à une revue humaine réelle.')
[IO.File]::WriteAllText((Join-Path $Root $outputPath), ($lines -join "`r`n") + "`r`n", [Text.UTF8Encoding]::new($false))
Write-Host "Pilot review prepared for $($selected.Count) pending candidates: $outputPath"
