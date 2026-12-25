$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$utf8 = New-Object System.Text.UTF8Encoding($false)
$outDir = Join-Path $root 'reports/generation/phase06g'
$figDir = Join-Path $root 'reports/figures/phase06G'
New-Item -ItemType Directory -Force -Path $outDir,$figDir | Out-Null

function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Assert-ManifestFiles([string]$Dir,[string]$ManifestName) {
    $manifestPath=Join-Path $Dir $ManifestName
    $m=Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach($prop in $m.files.PSObject.Properties) {
        $p=Join-Path $Dir $prop.Name
        if(-not (Test-Path -LiteralPath $p)) { throw "Missing manifested file: $p" }
        $actualSize=(Get-Item -LiteralPath $p).Length; $actualHash=Get-Sha256 $p
        $expectedSize=$prop.Value.size_bytes
        if($null -eq $expectedSize) { $expectedSize=$prop.Value.size }
        if($actualSize -ne [int64]$expectedSize -or $actualHash -ne $prop.Value.sha256) { throw "Manifest mismatch: $p" }
    }
    return $m
}

$bDir=Join-Path $root 'artifacts/colab/imported_llm_pilot/cfd5cefc65589bf47f41ebcb2891121f172585c7abe3f4604c161bad69433bf3'
$dDir=Join-Path $root 'artifacts/colab/imported_phase06d/e76c24993f8ddc858b439a9aea710cd5fd2ef8bca3fa1942665485029ab19607'
$fDir=Join-Path $root 'artifacts/colab/imported_integrated_rag_runs/9b42e24c6baeb3f32d928903b21bd1b7e38f2e83521b1e5ca263735b00090e39'
$bm=Assert-ManifestFiles $bDir 'output_manifest.json'
$dm=Assert-ManifestFiles $dDir 'phase06d_output_manifest.json'
$fm=Assert-ManifestFiles $fDir 'run_manifest.json'
if($bm.test_questions_included -ne $false -or [int]$dm.test_questions_included -ne 0 -or [int]$fm.test_questions_included -ne 0) { throw 'A manifest indicates test content.' }
if($bm.question_ids.Count -ne 8 -or [int]$dm.generation_count -ne 24 -or [int]$fm.response_count -ne 13 -or [int]$fm.generation_attempts -ne 11) { throw 'Manifest counts do not match the expected successful experiments.' }

$b=Import-Csv -LiteralPath (Join-Path $root 'reports/generation/llm_pilot_qualitative_analysis.csv') -Encoding UTF8
$d=Import-Csv -LiteralPath (Join-Path $root 'reports/generation/phase06d/phase06d_qualitative_assisted_review_utf8.csv') -Encoding UTF8
$f=Import-Csv -LiteralPath (Join-Path $root 'reports/generation/phase06f/phase06f_trace_review.csv') -Encoding UTF8
$fRuns=Import-Csv -LiteralPath (Join-Path $root 'reports/generation/phase06f/phase06f_runs_detailed.csv') -Encoding UTF8
if($b.Count -ne 48 -or $d.Count -ne 24 -or $f.Count -ne 13 -or $fRuns.Count -ne 13) { throw 'Existing detailed review row counts differ from the verified manifests.' }
$fRunMap=@{}; foreach($rr in $fRuns){$fRunMap["$($rr.smoke_id)|$($rr.mode)"]=$rr}

$inventory=[System.Collections.Generic.List[object]]::new()
foreach($r in $b) { $inventory.Add([pscustomobject]@{
    source_phase='6B'; source_sha256='cfd5cefc65589bf47f41ebcb2891121f172585c7abe3f4604c161bad69433bf3'; record_id="$($r.question_id)|$($r.model_id)|$($r.condition)"; question_id=$r.question_id; scenario='dev_question'; model_id=$r.model_id; condition=$r.condition; generated='true'; status=if($r.truncation_suspected -eq 'True'){'possible_truncation'}else{'generated'}; truncation=$r.truncation_suspected; citation_observation=$r.citation_status; unsupported_or_contradictory="unsupported=$($r.unsupported_claims); contradiction=$($r.contradiction)"; evidence=$r.review_note; generated_answer=$r.generated_text; context_article_ids=$r.context_article_ids_used; excluded_passage_ids=$r.excluded_passage_ids; human_validation='false'
}) }
foreach($r in $d) { $inventory.Add([pscustomobject]@{
    source_phase='6D'; source_sha256='e76c24993f8ddc858b439a9aea710cd5fd2ef8bca3fa1942665485029ab19607'; record_id="$($r.question_id)|Qwen/Qwen2.5-3B-Instruct|$($r.variant_id)"; question_id=$r.question_id; scenario=$r.question_type; model_id='Qwen/Qwen2.5-3B-Instruct'; condition=$r.variant_id; generated='true'; status=if($r.truncated -eq 'True'){'truncated'}else{'generated'}; truncation=$r.truncated; citation_observation=$r.citation_observation; unsupported_or_contradictory=$r.unsupported_or_contradictory; evidence=$r.justification; generated_answer=$r.generated_answer; context_article_ids=$r.context_article_ids; excluded_passage_ids=''; human_validation='false'
}) }
foreach($r in $f) { $run=$fRunMap["$($r.smoke_id)|$($r.mode)"]; $inventory.Add([pscustomobject]@{
    source_phase='6F'; source_sha256='9b42e24c6baeb3f32d928903b21bd1b7e38f2e83521b1e5ca263735b00090e39'; record_id="$($r.smoke_id)|Qwen/Qwen2.5-3B-Instruct|$($r.mode)"; question_id=$r.smoke_id; scenario=$r.scenario; model_id='Qwen/Qwen2.5-3B-Instruct'; condition=$r.mode; generated=$r.generation_attempted.ToLowerInvariant(); status=$r.observed_status; truncation=($r.observed_status -match 'truncated'); citation_observation=$r.corpus_or_citation_basis; unsupported_or_contradictory=''; evidence=$r.preliminary_assisted_review; generated_answer=$run.raw_answer; context_article_ids=$run.included_article_ids; excluded_passage_ids=$run.excluded_passages; human_validation='false'
}) }
$inventory | Export-Csv -LiteralPath (Join-Path $outDir 'generation_error_inventory.csv') -NoTypeInformation -Encoding UTF8

$bTrunc=@($b | Where-Object truncation_suspected -eq 'True').Count
$dTrunc=@($d | Where-Object truncated -eq 'True').Count
$fTrunc=@($f | Where-Object { $_.observed_status -match 'truncated' }).Count
$bUnsupported=@($b | Where-Object unsupported_claims -eq 'true').Count
$bContradictions=@($b | Where-Object contradiction -eq 'true').Count
$dUnsupported=@($d | Where-Object { $_.unsupported_or_contradictory -and $_.unsupported_or_contradictory -notmatch 'No core rule error|none|no unsupported' }).Count
$bCitationBad=@($b | Where-Object citation_status -in @('wrong','misleading','absent')).Count
$dCitationMissing=@($d | Where-Object citation_observation -match 'No citation|No resolvable|No valid citation|No citation resolved').Count
$fBlocked=@($f | Where-Object generation_attempted -eq 'False').Count

$summary=[ordered]@{
    audit='Phase 6G.1'; generated_trace_count=83; phase6b=[ordered]@{trace_count=48;question_count=8;models=2;conditions=3;possible_truncation_count=$bTrunc;unsupported_claim_flag_count=$bUnsupported;contradiction_flag_count=$bContradictions;citation_wrong_misleading_or_absent_count=$bCitationBad;manifest_sha256=(Get-Sha256 (Join-Path $bDir 'output_manifest.json'));result_jsonl_sha256=(Get-Sha256 (Join-Path $bDir 'results.jsonl'))}; phase6d=[ordered]@{trace_count=24;question_count=8;variants=3;truncated_count=$dTrunc;qualitative_rows_with_issue_text=$dUnsupported;rows_with_missing_or_unresolved_citation_note=$dCitationMissing;manifest_sha256=(Get-Sha256 (Join-Path $dDir 'phase06d_output_manifest.json'));result_jsonl_sha256=(Get-Sha256 (Join-Path $dDir 'phase06d_results.jsonl'))}; phase6f=[ordered]@{trace_count=13;smoke_question_count=6;generation_attempts=11;pre_generation_blocks=$fBlocked;truncated_generation_status_count=$fTrunc;manifest_sha256=(Get-Sha256 (Join-Path $fDir 'run_manifest.json'));result_jsonl_sha256=(Get-Sha256 (Join-Path $fDir 'rag_integrated_responses.jsonl'))}; total_experiment_records=85; independent_questions_not_inferred=8; test_records=0; qualitative_review='assisted, not human legal validation'; caveat='Repeated conditions for the same eight Phase 6B/6D dev questions are traces, not independent question samples. Phase 6F adds six smoke probes, including synthetic/operational cases.'
}
$summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $outDir 'audit_summary.json') -Encoding UTF8

$roots=@(
 [pscustomobject]@{case='EV_001, Phase 6B/6F';cause='Modèle sans retrieval / connaissances paramétriques';evidence='6B LLM-only Qwen répond 3 mois au lieu de 15 jours; avec retrieval, noyau correct. Cause plausible, cohérence de contenu observable.';confidence='moyenne';alternative='Contexte et génération corrigent le noyau; ajout de date en guarded demeure non soutenu.'},
 [pscustomobject]@{case='EV_014, 6B';cause='Limite de complétude / budget';evidence='Les six sorties RAG touchent la limite 256; réponses au tableau d’ancienneté parfois incomplètes.';confidence='moyenne';alternative='Prompt et organisation du tableau peuvent aussi contribuer.'},
 [pscustomobject]@{case='EV_016, 6B/6D';cause='Texte source incomplet ou anomalie du corpus + génération';evidence='La chaîne « cause liste » est déjà dans le passage source; P1/P2 ajoutent aussi une contradiction sur les restrictions.';confidence='élevée pour la présence source; faible pour causalité du modèle';alternative='Le modèle reproduit le texte mais n’en signale pas l’anomalie.'},
 [pscustomobject]@{case='EV_020, 6B';cause='Connaissances paramétriques / citation';evidence='3B LLM-only cite 1406; RAG reprend l’article 478.';confidence='moyenne';alternative='La formulation de la question peut avoir déclenché association erronée.'},
 [pscustomobject]@{case='EV_029, 6B/6D';cause='Budget + sélection/organisation du contexte';evidence='Plusieurs réponses RAG au plafond; garde-fous 6B réduisent la couverture à l’article 98.';confidence='moyenne';alternative='Instruction et plafond sont confondus dans 6D; impossible d’isoler.'},
 [pscustomobject]@{case='EV_031, 6B/6D/6F';cause='Périmètre et retrieval/context + abstention';evidence='Question consommation sans corpus OCR éligible; baseline répond à partir de passages DOC citant éditorialement la loi 31-08; .55 avait un faux refus dev.';confidence='élevée pour le défaut de périmètre observé; cause de génération mixte';alternative='Le retrieval de texte lié et la confusion citation éditoriale/contenu participent.'},
 [pscustomobject]@{case='EV_033, 6B';cause='Garde-fous / abstention';evidence='3B guarded s’abstient; RAG simple poursuit avec assertions non sourcées; d’autres combinaisons ne refusent pas.';confidence='moyenne';alternative='Petit jeu dev et règle de périmètre non uniforme.'},
 [pscustomobject]@{case='6B citations';cause='Format de citation et instructions';evidence='Citations absentes, partielles ou trompeuses; les références structurées ne sont pas systématiquement émises.';confidence='moyenne';alternative='La structure des passages et la capacité du modèle contribuent.'},
 [pscustomobject]@{case='6D P1';cause='Prompt';evidence='P1/P2 produisent sur EV_016 une contradiction absente de P0; citations marqueur littéral invalide.';confidence='moyenne';alternative='Un seul petit échantillon, association prompt/entrée différente.'},
 [pscustomobject]@{case='6D P2';cause='Budget sortie';evidence='Troncature baisse de 4/8 à 2/8 vs P1, mais latence moyenne +40,7%; EV_031 reste répondu.';confidence='élevée pour constat mesuré; bénéfice global non démontré';alternative='Entrée et environnement restent les mêmes; huit cas seulement.'},
 [pscustomobject]@{case='6F guarded maternité';cause='Garde-fou citation trop strict';evidence='Contenu sur articles 152/154 soutenu, aucune citation émise, sortie bloquée invalid_citations.';confidence='moyenne';alternative='Réponse sans citations explicites n’assure pas la couverture de toutes affirmations.'},
 [pscustomobject]@{case='6F guarded dommage';cause='Budget / contexte et sortie';evidence='Sortie tronquée à 256; article 264 exclu au budget; ajout « dol = connaissance de faute » non soutenu.';confidence='faible à moyenne';alternative='L’exclusion n’est pas prouvée comme cause de l’erreur; d’autres articles ont été transmis.'},
 [pscustomobject]@{case='6F hors périmètre';cause='Périmètre + données documentaires éditoriales';evidence='Baseline confond citation éditoriale de loi 31-08 dans DOC avec source applicable; guarded bloque par indice lexical.';confidence='élevée pour erreur d’attribution';alternative='Bloqueur lexical ne couvre pas tous les sujets OOS.'}
)
$roots | Export-Csv -LiteralPath (Join-Path $outDir 'root_cause_analysis.csv') -NoTypeInformation -Encoding UTF8

$priorities=@(
 [pscustomobject]@{rank=1;change='Sortie structurée par affirmation avec article_id canonique et validation déterministe';expected_impact='élevé';complexity='moyenne';gpu_cost='faible';reason='Réduit les citations absentes/inventées et permet de rejeter une affirmation sans source sans exiger un format prose fragile.'},
 [pscustomobject]@{rank=2;change='Organiser le contexte par article, numéro, extrait complet et limites; préserver plusieurs articles requis';expected_impact='élevé';complexity='moyenne';gpu_cost='faible';reason='Traite les cas multi-articles, les exclusions et la confusion entre citation éditoriale et corps de loi.'},
 [pscustomobject]@{rank=3;change='Augmenter max_new_tokens de façon contrôlée, avec budget entrée invariant et arrêt EOS';expected_impact='moyen à élevé';complexity='faible';gpu_cost='moyen';reason='P2 a réduit la troncature de 4/8 à 2/8 mais avec latence accrue; tester 384 puis 512 sur mêmes huit questions.'},
 [pscustomobject]@{rank=4;change='Validation structurelle puis une réparation limitée des citations manquantes';expected_impact='moyen';complexity='moyenne';gpu_cost='moyen';reason='Une seule passe supplémentaire conditionnelle; ne jamais réparer un contenu sémantique ni inventer une source.'},
 [pscustomobject]@{rank=5;change='Abstention multicritère et clarification explicite, avec seuil cosinus désactivé';expected_impact='élevé';complexity='élevée';gpu_cost='faible';reason='Risque OOS manifeste et faux refus citationnel; calibrer règles sur dev sans label runtime.'},
 [pscustomobject]@{rank=6;change='Prompt concis imposant réponse limitée aux preuves et signalement de lacunes';expected_impact='moyen';complexity='faible';gpu_cost='faible';reason='P1 n’a pas montré de gain global vs P0 et a introduit une contradiction; redesign ciblé et comparaison paired.'},
 [pscustomobject]@{rank=7;change='Journaliser séparément retrieval, sélection, prompt, génération et validation';expected_impact='moyen';complexity='faible';gpu_cost='nul';reason='Permet d’attribuer les causes sans confusion de latences et de contexte.'}
)
$priorities | Export-Csv -LiteralPath (Join-Path $outDir 'optimization_priorities.csv') -NoTypeInformation -Encoding UTF8

function Write-BarSvg([string]$Path,[string]$Title,[object[]]$Items,[string]$YLabel) {
    $w=1100;$h=620;$left=260;$top=100;$row=($h-$top-70)/[Math]::Max(1,$Items.Count);$max=1.0
    foreach($it in $Items){if([double]$it.Value -gt $max){$max=[double]$it.Value}}
    $s=[System.Text.StringBuilder]::new();[void]$s.AppendLine('<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620" viewBox="0 0 1100 620"><rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial,sans-serif;fill:#172033}.title{font-size:25px;font-weight:bold}.lab{font-size:16px}.val{font-size:15px}</style>')
    [void]$s.AppendLine("<text class='title' x='35' y='45'>$([System.Security.SecurityElement]::Escape($Title))</text><text class='lab' x='35' y='75'>$([System.Security.SecurityElement]::Escape($YLabel))</text>")
    $i=0;foreach($it in $Items){$y=$top+$i*$row+8;$v=[double]$it.Value;$bw=([Math]::Max(0,$v)/$max)*700;$label=[System.Security.SecurityElement]::Escape([string]$it.Label);$txt=[System.Security.SecurityElement]::Escape([string]$it.Display);[void]$s.AppendLine("<text class='lab' x='35' y='$($y+20)'>$label</text><rect x='$left' y='$y' width='$([Math]::Round($bw,1))' height='28' fill='#4472C4'/><text class='val' x='$([Math]::Min(1030,$left+$bw+8))' y='$($y+20)'>$txt</text>");$i++}
    [void]$s.AppendLine('</svg>');[System.IO.File]::WriteAllText($Path,$s.ToString(),$utf8)
}
Write-BarSvg (Join-Path $figDir 'error_distribution.svg') 'Signaux d’erreur observés dans les revues' @(
 [pscustomobject]@{Label='6B assertions non soutenues';Value=$bUnsupported;Display="$bUnsupported / 48"},[pscustomobject]@{Label='6B contradictions';Value=$bContradictions;Display="$bContradictions / 48"},[pscustomobject]@{Label='6D texte problème relevé';Value=$dUnsupported;Display="$dUnsupported / 24"},[pscustomobject]@{Label='6F traces tronquées';Value=$fTrunc;Display="$fTrunc / 11 générations"}
) 'Nombre de traces; mêmes questions répétées entre conditions'
Write-BarSvg (Join-Path $figDir 'truncation_analysis.svg') 'Troncature ou plafond observé' @(
 [pscustomobject]@{Label='Phase 6B';Value=$bTrunc;Display="$bTrunc / 48 suspectées au plafond"},[pscustomobject]@{Label='Phase 6D';Value=$dTrunc;Display="$dTrunc / 24 marquées tronquées"},[pscustomobject]@{Label='Phase 6F';Value=$fTrunc;Display="$fTrunc / 11 générations au statut tronqué"}
) 'Comptages par trace, indicateurs de définition différente'
Write-BarSvg (Join-Path $figDir 'citation_error_analysis.svg') 'Citabilité : absence, doute ou erreur observée' @(
 [pscustomobject]@{Label='6B wrong/misleading/absent';Value=$bCitationBad;Display="$bCitationBad / 48"},[pscustomobject]@{Label='6D sans résolution citationnelle';Value=$dCitationMissing;Display="$dCitationMissing / 24"},[pscustomobject]@{Label='6F gardé sans citation';Value=1;Display='1 cas observé (maternité)'}
) 'Signal structurel issu des revues; ne prouve pas la justesse juridique'
Write-BarSvg (Join-Path $figDir 'optimization_priorities.svg') 'Priorités proposées pour 6G.2' @(
 [pscustomobject]@{Label='Citations par affirmation';Value=7;Display='impact attendu élevé'},[pscustomobject]@{Label='Organisation du contexte';Value=7;Display='impact attendu élevé'},[pscustomobject]@{Label='Budget de sortie contrôlé';Value=5;Display='impact moyen/élevé'},[pscustomobject]@{Label='Réparation citation bornée';Value=5;Display='impact moyen'},[pscustomobject]@{Label='Abstention multicritère';Value=7;Display='impact attendu élevé'},[pscustomobject]@{Label='Prompt concis ciblé';Value=5;Display='gain à démontrer'}
) 'Priorité qualitative (échelle ordinale 1–7), pas une mesure expérimentale'

Write-Output "Phase 6G.1 audit built: $($inventory.Count) trace rows; manifest checks passed; outputs in $outDir"
