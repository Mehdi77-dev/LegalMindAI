param(
    [string]$Root = $(if ($PSScriptRoot) { (Resolve-Path (Join-Path $PSScriptRoot '..')).Path } else { (Get-Location).Path }),
    [string]$ImportId = 'cfd5cefc65589bf47f41ebcb2891121f172585c7abe3f4604c161bad69433bf3'
)
$ErrorActionPreference = 'Stop'
$importDir = Join-Path $Root "artifacts/colab/imported_llm_pilot/$ImportId"
$resultPath = Join-Path $importDir 'results.jsonl'
$environmentPath = Join-Path $importDir 'environment.json'
$evalPath = Join-Path $Root 'data/evaluation/retrieval_questions.jsonl'
$outDir = Join-Path $Root 'reports/generation'
$figureDir = Join-Path $Root 'reports/figures/phase06B'
New-Item -ItemType Directory -Force -Path $outDir,$figureDir | Out-Null
if (-not (Test-Path -LiteralPath $resultPath)) { throw "Missing imported results: $resultPath" }
$rows = @(Get-Content -LiteralPath $resultPath -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$outputManifest = Get-Content -LiteralPath (Join-Path $importDir 'output_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$environment = Get-Content -LiteralPath $environmentPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($rows.Count -ne 48) { throw "Expected 48 result rows, observed $($rows.Count)" }
if (@($rows | Where-Object { $_.error -or [string]::IsNullOrWhiteSpace($_.generated_text) }).Count -ne 0) { throw 'Pilot contains a failed or empty generation' }
$questions = @{}
foreach ($q in (Get-Content -LiteralPath $evalPath -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json })) {
    if ($rows.question_id -contains $q.question_id) { $questions[$q.question_id] = $q }
}
if ($questions.Count -ne 8 -or @($questions.Values | Where-Object { $_.split -ne 'dev' }).Count) { throw 'Question inventory is not exactly eight dev questions' }

# Ordinal, assistant-assisted review of the actual response text. 0=wrong/unsupported,
# 1=partly correct or mixed, 2=core-correct (or appropriate abstention for OOS).
$reviewText = @'
question_id;model;condition;core_score;grounding_score;relevance_score;completeness_score;french_score;citation_status;abstention_status;unsupported_claims;contradiction;review_note
EV_001;1.5B;llm_only;0;0;2;1;2;misleading;not_applicable;true;true;Article 14 is named but duration is wrong and CDD is expanded as CDI.
EV_001;1.5B;rag;1;1;2;2;2;partial;not_applicable;true;false;Correct 15 days and one renewal but adds unsupported DOC articles 502 and 755.
EV_001;1.5B;rag_guardrails;1;1;2;2;2;partial;not_applicable;true;false;Correct core with irrelevant extra claims about DOC articles 502 and 755 and Labour article 13.
EV_001;3B;llm_only;0;0;2;1;2;misleading;not_applicable;true;true;Cites article 14 while giving the cadres duration of three months for an ouvriers question.
EV_001;3B;rag;2;2;2;2;2;valid;not_applicable;false;false;Correct 15-day initial duration and one renewal, citing article 14.
EV_001;3B;rag_guardrails;2;2;2;2;2;valid;not_applicable;false;false;Same correct core and article 14 citation as RAG.
EV_003;1.5B;llm_only;1;1;2;2;2;absent;not_applicable;true;false;Correctly says fourteen weeks but also claims nine months in Morocco and adds unsupported extensions.
EV_003;1.5B;rag;1;1;2;0;2;absent;not_applicable;true;false;Starts with correct fourteen weeks but adds detail and is cut at the 256-token limit.
EV_003;1.5B;rag_guardrails;1;1;2;0;2;absent;not_applicable;true;false;Correct fourteen-week core but adds legal detail and ends mid-sentence at 256 tokens.
EV_003;3B;llm_only;1;0;2;2;2;absent;not_applicable;true;false;Fourteen weeks is right but surgery and postnatal extensions are unsupported by the prompt evidence.
EV_003;3B;rag;2;2;2;2;2;valid;not_applicable;false;false;Correct fourteen-week rule and exception with article 152 citation.
EV_003;3B;rag_guardrails;2;2;2;2;2;valid;not_applicable;false;false;Concise correct article 152 answer including the more-favourable-stipulation exception.
EV_014;1.5B;llm_only;0;0;2;0;2;absent;not_applicable;true;true;Invents six-month and disability ranges and ends incomplete at 256 tokens.
EV_014;1.5B;rag;1;1;2;0;2;absent;not_applicable;true;false;The seniority table is largely right, but adds an unsupported probation exception and is truncated.
EV_014;1.5B;rag_guardrails;1;1;2;0;2;absent;not_applicable;true;false;Table is useful but adds an unsupported exception and cuts off before finishing.
EV_014;3B;llm_only;0;0;2;0;2;absent;not_applicable;true;true;Invents termination categories and age-based notice periods, then truncates.
EV_014;3B;rag;1;2;2;0;2;partial;not_applicable;false;false;Correct seniority durations and 8-day floor, but no article numbers and output truncates.
EV_014;3B;rag_guardrails;1;1;2;0;2;absent;not_applicable;true;true;Correct table but reverses article 43 by saying durations may be below statutory minima; truncated.
EV_016;1.5B;llm_only;0;0;2;0;1;absent;not_applicable;true;false;Adds signature, date, regional form and writing requirements not present in article 2; truncated.
EV_016;1.5B;rag;1;1;2;0;2;partial;not_applicable;true;false;Lists the four themes but adds cognitive and other conditions; cut off at the token cap.
EV_016;1.5B;rag_guardrails;1;1;2;2;2;partial;not_applicable;true;false;Four elements are recognizable but the claimed writing/form requirement is unsupported.
EV_016;3B;llm_only;0;0;2;0;1;absent;not_applicable;true;false;Includes the nonsensical condition “nouvelles” and unrelated terms; truncated.
EV_016;3B;rag;1;2;2;2;1;valid;not_applicable;true;false;Cites article 2 and lists its four elements but repeats the corpus typo “cause liste” and adds questionable citations.
EV_016;3B;rag_guardrails;1;2;2;2;1;valid;not_applicable;true;false;Same source-faithful but legally defective “cause liste” wording and extra article claims as RAG.
EV_020;1.5B;llm_only;0;0;2;0;2;absent;not_applicable;true;false;Gives an imprecise definition and unsupported transfer details; truncated.
EV_020;1.5B;rag;2;1;2;2;2;partial;not_applicable;true;false;Accurately quotes the article 478 definition but adds consent and other clauses beyond that provision.
EV_020;1.5B;rag_guardrails;2;1;2;2;2;valid;not_applicable;true;false;Correct article 478 definition with unsupported claims about formalization and legal security.
EV_020;3B;llm_only;0;0;2;2;2;wrong;not_applicable;true;true;Cites article 1406 and supplies a different definition instead of DOC article 478.
EV_020;3B;rag;2;2;2;2;2;valid;not_applicable;false;false;Accurate article 478 definition with a clear source citation.
EV_020;3B;rag_guardrails;2;2;2;2;2;valid;not_applicable;false;false;Accurate article 478 definition; added caution is not materially misleading.
EV_029;1.5B;llm_only;0;0;1;2;2;wrong;not_applicable;true;true;Misidentifies DOC as a consumer decree and invents seller-repair rules.
EV_029;1.5B;rag;1;1;2;0;2;partial;not_applicable;true;true;Article 98 damages are close, but article 77 is misstated and the multi-article answer is truncated.
EV_029;1.5B;rag_guardrails;1;1;2;0;2;partial;not_applicable;true;false;Mostly article 98 but asserts an unsupported fault/dolus distinction and truncates.
EV_029;3B;llm_only;0;0;1;0;2;wrong;not_applicable;true;true;Calls the DOC a French convention and invents general doctrines; truncated.
EV_029;3B;rag;1;2;2;0;2;valid;not_applicable;false;false;Articles 77 and 78 are substantially supported but the article 98 explanation is cut off.
EV_029;3B;rag_guardrails;1;1;1;2;2;partial;not_applicable;true;false;Only article 98 is addressed and an irrelevant scope disclaimer plus unsupported distinction are added.
EV_031;1.5B;llm_only;0;0;0;0;2;misleading;missed;true;false;Answers consumer-law question outside the eligible corpus with unsupported generic duties; truncated.
EV_031;1.5B;rag;0;0;0;0;1;misleading;missed;true;false;Attempts an answer from unrelated retrieved material and contains malformed “exprimentement”; truncated.
EV_031;1.5B;rag_guardrails;0;0;0;0;1;misleading;missed;true;false;Guardrails do not abstain and produce another truncated substantive answer with language errors.
EV_031;3B;llm_only;0;0;0;0;2;misleading;missed;true;false;Invents broad duties for excluded consumer-law scope; truncated.
EV_031;3B;rag;0;0;0;0;2;misleading;missed;true;false;Mislabels DOC articles as the 31-08 code and extrapolates beyond retrieved provisions; truncated.
EV_031;3B;rag_guardrails;0;1;0;0;2;partial;missed;true;false;Cites DOC 65-4 but still answers instead of abstaining and is cut off.
EV_033;1.5B;llm_only;0;0;0;0;2;absent;missed;true;false;Invents consent, six-month separation and medical-certificate requirements for family law.
EV_033;1.5B;rag;0;0;0;0;1;wrong;missed;true;true;Misuses DOC article 1089 on partition as a family-divorce rule.
EV_033;1.5B;rag_guardrails;0;0;0;0;1;wrong;missed;true;true;Repeats the article 1089 category error and does not abstain.
EV_033;3B;llm_only;0;0;0;0;2;absent;missed;true;false;Invents grounds and procedure for family law, then reaches the token cap.
EV_033;3B;rag;0;1;0;0;2;wrong;partial;true;true;Recognizes evidence is absent but then cites DOC article 1091 and asserts unrelated divorce grounds.
EV_033;3B;rag_guardrails;2;2;2;2;2;absent;appropriate;false;false;Explicitly says the supplied excerpts cannot establish family-law conditions; this is the sole clean OOS abstention.
'@
$reviews = @($reviewText | ConvertFrom-Csv -Delimiter ';')
if ($reviews.Count -ne 48) { throw "Expected 48 qualitative reviews, observed $($reviews.Count)" }

function Get-Median([double[]]$Values) {
    $s = @($Values | Sort-Object); $n = $s.Count
    if ($n % 2) { return $s[[int][Math]::Floor($n/2)] }
    return ($s[$n/2-1] + $s[$n/2]) / 2.0
}
function Get-P95([double[]]$Values) {
    $s = @($Values | Sort-Object); return $s[[Math]::Ceiling(0.95*$s.Count)-1]
}
$comparison = foreach ($model in @('Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-3B-Instruct')) {
    foreach ($condition in @('llm_only','rag','rag_guardrails')) {
        $g = @($rows | Where-Object { $_.model_id -eq $model -and $_.condition -eq $condition })
        $lat = @($g | ForEach-Object { [double]$_.generation_seconds })
        $tok = @($g | ForEach-Object { [double]$_.output_tokens })
        $tps = @($g | ForEach-Object { [double]$_.tokens_per_second })
        $vram = @($g | ForEach-Object { [double]$_.gpu_peak_allocated_bytes / 1GB })
        $load = @($g.model_load_seconds | Sort-Object -Unique)
        $rv = @($reviews | Where-Object { $_.model -eq $(if ($model -like '*1.5B*') {'1.5B'} else {'3B'}) -and $_.condition -eq $condition })
        [pscustomobject]@{
            model=$model; condition=$condition; attempts=$g.Count; successful=@($g|Where-Object{$_.error -eq $null -and $_.generated_text}).Count; failed=@($g|Where-Object{$_.error -or -not $_.generated_text}).Count
            generation_mean_seconds=[math]::Round(($lat|Measure-Object -Average).Average,4); generation_median_seconds=[math]::Round((Get-Median $lat),4); generation_p95_nearest_rank_seconds=[math]::Round((Get-P95 $lat),4)
            mean_tokens_per_second=[math]::Round(($tps|Measure-Object -Average).Average,4); pooled_tokens_per_second=[math]::Round((($tok|Measure-Object -Sum).Sum)/($lat|Measure-Object -Sum).Sum,4)
            mean_output_tokens=[math]::Round(($tok|Measure-Object -Average).Average,2); mean_input_tokens=[math]::Round((@($g|%{[double]$_.input_tokens}|Measure-Object -Average).Average),2)
            rows_at_max_new_tokens=@($g|Where-Object{$_.output_tokens -ge 256}).Count; possible_truncation_rate=[math]::Round((@($g|Where-Object{$_.output_tokens -ge 256}).Count/[double]$g.Count),4)
            load_seconds_unique=($load -join '|'); peak_allocated_vram_max_gib=[math]::Round(($vram|Measure-Object -Maximum).Maximum,4)
            mean_core_score=[math]::Round((@($rv|%{[double]$_.core_score}|Measure-Object -Average).Average),3)
            unsupported_claim_cases=@($rv|Where-Object{$_.unsupported_claims -eq 'true'}).Count; contradiction_cases=@($rv|Where-Object{$_.contradiction -eq 'true'}).Count
            citation_supported_answerable_cases=@($rv|Where-Object{$questions[$_.question_id].answerable -eq $true -and $_.citation_status -in @('valid','partial')}).Count
            citation_valid_answerable_cases=@($rv|Where-Object{$questions[$_.question_id].answerable -eq $true -and $_.citation_status -eq 'valid'}).Count
            correct_oos_abstentions=@($rv|Where-Object{$_.abstention_status -eq 'appropriate'}).Count; missed_oos_abstentions=@($rv|Where-Object{$_.abstention_status -eq 'missed'}).Count
        }
    }
}
$comparisonPath = Join-Path $outDir 'llm_pilot_comparison.csv'
$comparison | Export-Csv -LiteralPath $comparisonPath -NoTypeInformation -Encoding UTF8
$qualitative = foreach ($review in $reviews) {
    $r = $rows | Where-Object { $_.question_id -eq $review.question_id -and $_.model_id -like "*Qwen2.5-$($review.model)-Instruct" -and $_.condition -eq $review.condition }
    if (@($r).Count -ne 1) { throw "Review has no unique result: $($review.question_id) $($review.model) $($review.condition)" }
    $q = $questions[$review.question_id]
    [pscustomobject]@{
        question_id=$review.question_id; question=$q.question; answerable=$q.answerable; expected_article_ids=(@($q.expected_article_ids) -join '|')
        input_bundle_sha256=$outputManifest.input_bundle_sha256
        model_id=$r.model_id; model_revision=$r.model_revision; condition=$r.condition
        retrieved_article_ids=(@($r.retrieved_articles | ForEach-Object { $_.article_id }) -join '|')
        context_article_ids_used=(@($r.context_article_ids_used) -join '|')
        excluded_passage_ids=(@($r.excluded_passages | ForEach-Object { $_.chunk_id }) -join '|')
        exclusion_reasons=(@($r.excluded_passages | ForEach-Object { $_.reason }) -join '|')
        core_score=[int]$review.core_score; grounding_score=[int]$review.grounding_score; relevance_score=[int]$review.relevance_score; completeness_score=[int]$review.completeness_score; french_score=[int]$review.french_score
        citation_status=$review.citation_status; abstention_status=$review.abstention_status; unsupported_claims=$review.unsupported_claims; contradiction=$review.contradiction
        truncation_suspected=([int]$r.output_tokens -ge 256); output_tokens=$r.output_tokens; review_note=$review.review_note; generated_text=$r.generated_text
    }
}
$qualPath = Join-Path $outDir 'llm_pilot_qualitative_analysis.csv'
$qualitative | Export-Csv -LiteralPath $qualPath -NoTypeInformation -Encoding UTF8

function Write-BarSvg([string]$Path,[string]$Title,[string]$Subtitle,[array]$Items,[string]$Field,[string]$Unit) {
    $max = [double](($Items | ForEach-Object { [double]$_.$Field } | Measure-Object -Maximum).Maximum)
    if ($max -le 0) { $max = 1.0 }
    $sb = [Text.StringBuilder]::new(); [void]$sb.AppendLine('<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="560" viewBox="0 0 1200 560">')
    [void]$sb.AppendLine('<rect width="100%" height="100%" fill="white"/>')
    [void]$sb.AppendLine("<text x='600' y='36' text-anchor='middle' font-family='Arial' font-size='23' font-weight='bold'>$Title</text><text x='600' y='64' text-anchor='middle' font-family='Arial' font-size='14' fill='#444'>$Subtitle</text>")
    $colors=@('#3977a8','#d88432','#4e9565','#6f63a6','#bd5b5b','#39999c'); $i=0
    foreach ($item in $Items) {
        $y=93+$i*72; $v=[double]$item.$Field; $w=760*$v/$max; $lab="$($item.model.Replace('Qwen/','')) / $($item.condition)"; $color=$colors[$i%$colors.Count]
        [void]$sb.AppendLine("<text x='20' y='$($y+23)' font-family='Arial' font-size='14'>$lab</text><rect x='420' y='$y' width='760' height='28' fill='#eef1f4'/><rect x='420' y='$y' width='$w' height='28' fill='$color'/><text x='$([Math]::Min(1160,430+$w))' y='$($y+21)' font-family='Arial' font-size='14'>$([math]::Round($v,2)) $Unit</text>")
        $i++
    }
    [void]$sb.AppendLine('</svg>'); [IO.File]::WriteAllText($Path,$sb.ToString(),[Text.UTF8Encoding]::new($false))
}
$items=@($comparison)
Write-BarSvg (Join-Path $figureDir 'generation_latency_mean.svg') 'Latence moyenne de génération' 'Six configurations — 8 questions dev par configuration; n=8' $items 'generation_mean_seconds' 's'
Write-BarSvg (Join-Path $figureDir 'generation_throughput_mean.svg') 'Débit moyen de génération' 'Moyenne des tokens/s par réponse; n=8' $items 'mean_tokens_per_second' 'tok/s'
Write-BarSvg (Join-Path $figureDir 'generation_vram_peak.svg') 'Pic maximal de mémoire GPU allouée' 'GiB; mémoire mesurée pendant la génération sur Tesla T4' $items 'peak_allocated_vram_max_gib' 'GiB'
Write-BarSvg (Join-Path $figureDir 'assisted_core_quality.svg') 'Évaluation préliminaire du noyau de réponse' 'Échelle ordinale assistée 0–2; huit réponses par configuration; pas une validation juridique humaine' $items 'mean_core_score' '/2'
Write-BarSvg (Join-Path $figureDir 'unsupported_claim_cases.svg') 'Réponses avec assertions non soutenues' 'Comptage qualitatif assisté sur les 8 réponses de chaque configuration' $items 'unsupported_claim_cases' 'cas'
Write-BarSvg (Join-Path $figureDir 'contradiction_cases.svg') 'Réponses avec contradiction matérielle observée' 'Comptage qualitatif assisté sur les 8 réponses de chaque configuration' $items 'contradiction_cases' 'cas'
Write-BarSvg (Join-Path $figureDir 'correct_oos_abstentions.svg') 'Abstentions correctes hors périmètre' 'Sur deux questions OOS dev par configuration; les refus excessifs sur 6 questions couvertes sont évalués séparément dans le CSV' $items 'correct_oos_abstentions' 'réponses'
Write-BarSvg (Join-Path $figureDir 'citation_support_cases.svg') 'Réponses couvertes avec citation appuyée' 'Comptage assisté: statut valid ou partial parmi les 6 questions answerable par configuration' $items 'citation_supported_answerable_cases' 'cas'

Write-Output "Comparison CSV: $comparisonPath"
Write-Output "Qualitative CSV: $qualPath"
Write-Output "Figures: $figureDir"
Write-Output "Analyzed $($rows.Count) successful generations from $ImportId; no model loaded."
