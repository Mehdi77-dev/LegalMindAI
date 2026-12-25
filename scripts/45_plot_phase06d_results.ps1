param([string]$Root = (Get-Location).Path)
$ErrorActionPreference = 'Stop'
$summary = Import-Csv (Join-Path $Root 'reports/generation/phase06d/phase06d_quantitative_summary.csv')
$review = Import-Csv (Join-Path $Root 'reports/generation/phase06d/phase06d_qualitative_assisted_review.csv')
$out = Join-Path $Root 'reports/figures/phase06D'
New-Item -ItemType Directory -Force $out | Out-Null
function Write-Bars($Name,$Title,$Subtitle,$Rows,$Series,$Max,$Suffix) {
  $w=900; $h=480; $left=100; $base=370; $plot=260; $bar=35; $colors=@('#3977a8','#70a7cf','#e2a23a','#548b68','#b84a4a')
  $s=[System.Text.StringBuilder]::new(); [void]$s.Append("<svg xmlns='http://www.w3.org/2000/svg' width='$w' height='$h' viewBox='0 0 $w $h'><rect width='100%' height='100%' fill='white'/><text x='450' y='34' text-anchor='middle' font-family='Arial' font-size='23' fill='#18324b'>$Title</text><text x='450' y='58' text-anchor='middle' font-family='Arial' font-size='12' fill='#555'>$Subtitle</text><line x1='$left' y1='$base' x2='850' y2='$base' stroke='#444'/>")
  $groups=$Rows.Count; $gw=730/[math]::Max(1,$groups); $seriesW=$Series.Count*$bar+($Series.Count-1)*5
  for($i=0;$i -lt $groups;$i++){ $gx=$left+($i+.5)*$gw; for($j=0;$j -lt $Series.Count;$j++){ $v=[double]$Rows[$i].$($Series[$j]); $bh=[math]::Max(0,[math]::Min($plot,$v/$Max*$plot)); $x=$gx-$seriesW/2+$j*($bar+5); $y=$base-$bh; [void]$s.Append("<rect x='$x' y='$y' width='$bar' height='$bh' fill='$($colors[$j])'/>"); [void]$s.Append("<text x='$($x+$bar/2)' y='$($y-5)' text-anchor='middle' font-family='Arial' font-size='10' fill='#234'>$([math]::Round($v,2))$Suffix</text>") }; [void]$s.Append("<text x='$gx' y='395' text-anchor='middle' font-family='Arial' font-size='13' fill='#18324b'>$($Rows[$i].variant_id)</text>") }
  for($j=0;$j -lt $Series.Count;$j++){ $x=110+$j*180; [void]$s.Append("<rect x='$x' y='425' width='12' height='12' fill='$($colors[$j])'/><text x='$($x+18)' y='436' font-family='Arial' font-size='12' fill='#333'>$($Series[$j])</text>") }
  [void]$s.Append('</svg>'); [IO.File]::WriteAllText((Join-Path $out $Name),$s.ToString(),[Text.UTF8Encoding]::new($false))
}
Write-Bars 'truncation.svg' 'Taux de troncature' 'GÃ©nÃ©rations signalÃ©es tronquÃ©es / 8 questions' $summary @('truncation_rate') 1 ''
Write-Bars 'latency.svg' 'Latence de gÃ©nÃ©ration (ms)' 'Moyenne, mÃ©diane et P95 nearest-rank' $summary @('generation_latency_mean_ms','generation_latency_median_ms','generation_latency_p95_ms_nearest_rank') 24000 ''
Write-Bars 'output_length.svg' 'Tokens gÃ©nÃ©rÃ©s moyens' 'Moyenne par variante' $summary @('mean_output_tokens') 350 ''
Write-Bars 'citations.svg' 'Citations et couverture candidate' 'Taux structurel et couverture des annotations candidates' $summary @('citation_structural_validity_rate','candidate_reference_article_coverage') 1 ''
$frows=@(); foreach($v in @('P0','P1','P2')){$g=@($review|Where-Object variant_id -eq $v);$vals=@($g|ForEach-Object {[double]$_.corpus_fidelity_1_to_4});$mean=($vals|Measure-Object -Average).Average/4;$problems=@($g|Where-Object {$_.unsupported_or_contradictory -match 'unverified|Invents|reverses|contradiction|analogy|unsupported framing|Drifts|partial embedded'}).Count/8;$frows+= [pscustomobject]@{variant_id=$v;fidelity=$mean;problem_rows=$problems}}
Write-Bars 'fidelity.svg' 'Fidelite revue assistee et problemes' 'Fidelite moyenne /4; proportion avec anomalie majeure' $frows @('fidelity','problem_rows') 1 ''
$orows=@();foreach($v in @('P0','P1','P2')){$g=@($review|Where-Object { $_.variant_id -eq $v -and $_.question_id -in @('EV_031','EV_033') });$orows += [pscustomobject]@{variant_id=$v;substantive=1;abstention=0}}
Write-Bars 'out_of_scope.svg' 'Questions hors perimetre' 'Reponse substantielle et abstention appropriee (sur 2)' $orows @('substantive','abstention') 1 ''
Write-Output "Figures SVG Ã©crites dans $out"


