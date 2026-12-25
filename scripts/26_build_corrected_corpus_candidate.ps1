# Construction deterministe, sans modele, d'une version JSONL candidate distincte.
$ErrorActionPreference = 'Stop'
$project = (Get-Location).Path
$source = Join-Path $project 'data/processed/legal_articles.jsonl'
$outDir = Join-Path $project 'data/versions/legal_articles_v1.1.0_candidate'
if (Test-Path -LiteralPath $outDir) { throw "Version deja presente : $outDir" }
$articles = @(Get-Content -LiteralPath $source -Encoding utf8 | ConvertFrom-Json)
$byPage = @{}
$byId = @{}
foreach ($article in $articles) {
    $byId[$article.article_id] = $article
    if ($article.eligible_for_reliable_retrieval) {
        for ($page = [int]$article.page_start; $page -le [int]$article.page_end; $page++) {
            $key = "$($article.document_id)|$page"
            if (-not $byPage.ContainsKey($key)) { $byPage[$key] = [System.Collections.ArrayList]::new() }
            [void]$byPage[$key].Add($article)
        }
    }
}
$noteByArticle = @{}
$candidates = 0
$unmatched = [System.Collections.ArrayList]::new()
$layoutFiles = @(
    'data/interim/layout/labor_law/LAB_LAW_65_99.jsonl',
    'data/interim/layout/obligations_contracts/OBL_DOC_1913.jsonl'
)
foreach ($layoutFile in $layoutFiles) {
    foreach ($line in (Get-Content -LiteralPath $layoutFile -Encoding utf8)) {
        $page = $line | ConvertFrom-Json
        foreach ($block in $page.blocks) {
            $text = ($block.text -replace '\s+', ' ').Trim()
            if ($text.Length -le 30) { continue }
            $maxSize = ($block.font_sizes | Measure-Object -Maximum).Maximum
            $fontNames = ($block.fonts -join ',')
            # Dans ces deux codes uniquement, le corps est en Book Antiqua ~14,
            # les notes du bas de page en Times New Roman ~12.
            if ($maxSize -gt 12.1 -or $block.bbox[1] -lt 450 -or $fontNames -notmatch 'Times|Calibri') { continue }
            $candidates++
            $key = "$($page.document_id)|$($page.page_number)"
            $matches = @($byPage[$key] | Where-Object { ($_.cleaned_article_text -replace '\s+', ' ').Contains($text) })
            if ($matches.Count -ne 1) {
                [void]$unmatched.Add([pscustomobject]@{document_id=$page.document_id;page_number=$page.page_number;block_index=$block.block_index;reason="matches=$($matches.Count)";text=$text})
                continue
            }
            $article = $matches[0]
            if (-not $noteByArticle.ContainsKey($article.article_id)) { $noteByArticle[$article.article_id] = [System.Collections.ArrayList]::new() }
            [void]$noteByArticle[$article.article_id].Add([pscustomobject]@{
                note_id = "$($page.document_id)_P$($page.page_number)_B$($block.block_index)"
                article_id = $article.article_id
                document_id = $page.document_id
                page_number = $page.page_number
                block_index = $block.block_index
                bbox = $block.bbox
                fonts = $block.fonts
                font_sizes = $block.font_sizes
                text = $text
                classification = 'editorial_note_or_citation'
                evidence = 'matched_complete_block; bottom_page; Times/Calibri <=12.1; code_body_BookAntiqua_14'
                source_pdf_sha256 = $article.source_sha256
            })
        }
    }
}
$utf8 = [System.Text.UTF8Encoding]::new($false)
New-Item -ItemType Directory -Path $outDir | Out-Null
$allLines = [System.Collections.Generic.List[string]]::new()
$eligibleLines = [System.Collections.Generic.List[string]]::new()
$noteLines = [System.Collections.Generic.List[string]]::new()
$changeRows = [System.Collections.Generic.List[string]]::new()
$changed = 0
$titlesRemoved = 0
foreach ($article in $articles) {
    $old = $article.cleaned_article_text
    $main = $old
    $removedNotes = @()
    $removedTitles = @()
    if ($article.eligible_for_reliable_retrieval) {
        $main = ($main -replace '\s+', ' ').Trim()
        if ($noteByArticle.ContainsKey($article.article_id)) {
            foreach ($note in $noteByArticle[$article.article_id]) {
                if (-not $main.Contains($note.text)) { throw "Bloc introuvable apres normalisation : $($note.note_id)" }
                $main = $main.Replace($note.text, ' ')
                $removedNotes += $note.note_id
                $noteLines.Add(($note | ConvertTo-Json -Compress -Depth 12))
            }
        }
        # Seules les lignes terminales autonomes qui suivent l'article sont retirees.
        $lines = @($old -split "`n" | Where-Object { $_.Trim() })
        if ($lines.Count -gt 1) {
            $tail = $lines[-1].Trim()
            if ($article.article_id -eq 'LAB_LAW_65_99_ART_0395') {
                $fragment = "des salariés, du comité d'entreprise et des représentants des syndicats dans l'entreprise"
                if (-not $main.EndsWith($fragment)) { throw 'Fragment de titre 395 non trouve' }
                $main = $main.Substring(0, $main.Length - $fragment.Length).Trim()
                $removedTitles += $fragment
                $titlesRemoved++
            } elseif ($tail -cmatch '^(SECTION|SOUS-SECTION|CHAPITRE|TITRE|LIVRE)\b' -or
                $tail -cmatch '^Section (première|deuxième|troisième|quatrième)\b' -or
                $tail -cmatch '^[A-Z] [—-] ') {
                $normalizedTail = ($tail -replace '\s+', ' ').Trim()
                if (-not $main.EndsWith($normalizedTail)) { throw "Titre terminal non trouve : $($article.article_id)" }
                $main = $main.Substring(0, $main.Length - $normalizedTail.Length).Trim()
                $removedTitles += $tail
                $titlesRemoved++
            }
        }
        $main = ($main -replace '\s+', ' ').Trim()
        if ($removedNotes.Count -eq 0 -and $removedTitles.Count -eq 0) { $main = $old }
        if (-not $main.Trim()) { throw "Article vide : $($article.article_id)" }
    }
    if ($main -ne $old) {
        $changed++
        $article | Add-Member -NotePropertyName previous_cleaned_article_text -NotePropertyValue $old
        $article.cleaned_article_text = $main
        $article.character_count = $main.Length
        $article.word_count = @($main -split '\s+').Count
        $article | Add-Member -NotePropertyName editorial_note_ids -NotePropertyValue @($removedNotes)
        $article | Add-Member -NotePropertyName removed_trailing_titles -NotePropertyValue @($removedTitles)
        $changeRows.Add(([pscustomobject]@{article_id=$article.article_id;old_chars=$old.Length;new_chars=$main.Length;note_ids=$removedNotes;removed_titles=$removedTitles;source_pdf_sha256=$article.source_sha256}|ConvertTo-Json -Compress -Depth 8))
    }
    $article.dataset_version = '1.1.0-candidate'
    $json = $article | ConvertTo-Json -Compress -Depth 25
    $allLines.Add($json)
    if ($article.eligible_for_reliable_retrieval) { $eligibleLines.Add($json) }
}
function Write-Lines($name, $lines) {
    [System.IO.File]::WriteAllText((Join-Path $outDir $name), (($lines -join "`n") + "`n"), $utf8)
}
Write-Lines 'legal_articles.jsonl' $allLines
Write-Lines 'retrieval_eligible.jsonl' $eligibleLines
Write-Lines 'editorial_notes.jsonl' $noteLines
Write-Lines 'change_log.jsonl' $changeRows
Write-Lines 'unmatched_candidate_blocks.jsonl' @($unmatched | ForEach-Object { $_ | ConvertTo-Json -Compress -Depth 10 })
$manifest = [ordered]@{
    dataset_version = '1.1.0-candidate'
    base_dataset_version = '1.0.0'
    status = 'candidate_pending_pdf_visual_review_and_python_validation'
    source_dataset_sha256 = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
    total_articles = $articles.Count
    eligible_articles = $eligibleLines.Count
    excluded_ocr_articles = $articles.Count - $eligibleLines.Count
    corrected_articles = $changed
    editorial_blocks_separated = $noteLines.Count
    trailing_titles_separated = $titlesRemoved
    unmatched_candidate_blocks = $unmatched.Count
    output_sha256 = @{}
}
foreach ($file in @('legal_articles.jsonl','retrieval_eligible.jsonl','editorial_notes.jsonl','change_log.jsonl','unmatched_candidate_blocks.jsonl')) {
    $manifest.output_sha256[$file] = (Get-FileHash -LiteralPath (Join-Path $outDir $file) -Algorithm SHA256).Hash.ToLowerInvariant()
}
[System.IO.File]::WriteAllText((Join-Path $outDir 'manifest.json'), ($manifest | ConvertTo-Json -Depth 8), $utf8)
"candidate_created total=$($articles.Count) eligible=$($eligibleLines.Count) changed=$changed notes=$($noteLines.Count) titles=$titlesRemoved unmatched=$($unmatched.Count)"
