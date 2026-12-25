param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path)
$ErrorActionPreference = 'Stop'
$summaryDir = Join-Path $Root 'reports/generation/phase06g5'
$figureDir = Join-Path $Root 'reports/figures/phase06G5'
New-Item -ItemType Directory -Force -Path $figureDir | Out-Null
$summary = @(Import-Csv -LiteralPath (Join-Path $summaryDir 'summary_by_condition.csv') -Encoding UTF8)
if ($summary.Count -ne 2) { throw 'Expected G0 and G1 summary rows' }
$g0 = $summary | Where-Object condition -eq 'G0'
$g1 = $summary | Where-Object condition -eq 'G1'
if ($g0.question_condition_records -ne 16 -or $g1.question_condition_records -ne 16) { throw 'Unexpected condition denominator' }
function Write-Chart([string]$Name,[string]$Title,[string[]]$Labels,[double[]]$Values0,[double[]]$Values1,[string]$Series0,[string]$Series1,[string]$Unit,[double]$Maximum) {
    $w=900; $h=500; $left=90; $top=90; $plotH=300; $plotW=700; $groupW=$plotW/$Labels.Count; $barW=[Math]::Min(80,$groupW*0.28)
    $sb=[System.Text.StringBuilder]::new()
    [void]$sb.AppendLine("<svg xmlns='http://www.w3.org/2000/svg' width='$w' height='$h' viewBox='0 0 $w $h'>")
    [void]$sb.AppendLine("<rect width='100%' height='100%' fill='white'/><text x='450' y='38' text-anchor='middle' font-family='Arial' font-size='22' fill='#172033'>$Title</text>")
    for($tick=0;$tick -le 4;$tick++){ $v=$Maximum*$tick/4; $y=$top+$plotH-($plotH*$tick/4); [void]$sb.AppendLine("<line x1='$left' y1='$y' x2='$($left+$plotW)' y2='$y' stroke='#d9dee8'/><text x='78' y='$($y+5)' text-anchor='end' font-family='Arial' font-size='13' fill='#4b5563'>$([Math]::Round($v,1))</text>") }
    for($i=0;$i -lt $Labels.Count;$i++){ $center=$left+$groupW*($i+0.5); $bars=@([pscustomobject]@{Value=$Values0[$i];X=($center-$barW-3);Color='#2563eb'},[pscustomobject]@{Value=$Values1[$i];X=($center+3);Color='#e87924'}); foreach($bar in $bars){$v=[double]$bar.Value;$x=[double]$bar.X;$height=if($Maximum -gt 0){$plotH*$v/$Maximum}else{0};$y=$top+$plotH-$height;[void]$sb.AppendLine("<rect x='$x' y='$y' width='$barW' height='$height' rx='3' fill='$($bar.Color)'/><text x='$($x+$barW/2)' y='$($y-7)' text-anchor='middle' font-family='Arial' font-size='13' fill='#172033'>$([Math]::Round($v,2))</text>")}; [void]$sb.AppendLine("<text x='$center' y='420' text-anchor='middle' font-family='Arial' font-size='14' fill='#172033'>$($Labels[$i])</text>") }
    [void]$sb.AppendLine("<text x='450' y='452' text-anchor='middle' font-family='Arial' font-size='13' fill='#4b5563'>$Unit (n=16 par condition)</text>")
    [void]$sb.AppendLine("<rect x='290' y='468' width='14' height='14' fill='#2563eb'/><text x='311' y='480' font-family='Arial' font-size='13' fill='#172033'>$Series0</text><rect x='485' y='468' width='14' height='14' fill='#e87924'/><text x='506' y='480' font-family='Arial' font-size='13' fill='#172033'>$Series1</text></svg>")
    [IO.File]::WriteAllText((Join-Path $figureDir $Name),$sb.ToString(),[Text.UTF8Encoding]::new($false))
}
Write-Chart 'truncation_counts.svg' 'Tronquées par condition' @('Tronquées') @([double]$g0.truncated_count) @([double]$g1.truncated_count) 'G0' 'G1' 'Réponses' 16
Write-Chart 'generation_latency.svg' 'Latence de génération' @('Médiane','P95') @(([double]$g0.generation_latency_median_ms / 1000),([double]$g0.generation_latency_p95_ms / 1000)) @(([double]$g1.generation_latency_median_ms / 1000),([double]$g1.generation_latency_p95_ms / 1000)) 'G0' 'G1' 'Secondes; P95 au rang le plus proche' 20
Write-Chart 'mean_output_tokens.svg' 'Tokens de sortie moyens' @('Moyenne') @([double]$g0.output_tokens_mean_attempted) @([double]$g1.output_tokens_mean_attempted) 'G0' 'G1' 'Tokens parmi 16 tentatives' 256
Write-Chart 'publication_counts.svg' 'Décisions de publication' @('Autorisées','Bloquées') @([double]$g0.publication_allowed_count,[double]$g0.publication_blocked_count) @([double]$g1.publication_allowed_count,[double]$g1.publication_blocked_count) 'G0' 'G1' 'Traces' 16
Write-Output "Figures written to $figureDir"
