$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python executable not found: $python" }

Write-Host 'Phase 7 smoke delivery: running the complete preflight once.'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path (Get-Location) 'scripts\71_phase07_preflight_freeze.ps1')
$code = $LASTEXITCODE
if ($code -ne 0) { throw "Phase 7 preflight failed ($code); no smoke bundle was prepared." }

$bundle = Join-Path (Get-Location) 'artifacts\colab\phase07_dev_smoke_input_bundle_corrected_v2.zip'
& $python 'scripts\67_prepare_phase07_bundle.py' '--mode' 'dev_smoke'
$code = $LASTEXITCODE
if ($code -ne 0) { throw "Phase 7 smoke bundle preparation failed ($code)." }
if (-not (Test-Path -LiteralPath $bundle -PathType Leaf)) { throw "Prepared smoke bundle is missing: $bundle" }

$manifestFiles = @()
$base = Join-Path (Get-Location) 'reports\phase07\phase07_freeze_manifest.json'
if (Test-Path -LiteralPath $base -PathType Leaf) { $manifestFiles += $base }
$manifestFiles += @(Get-ChildItem (Join-Path (Get-Location) 'reports\phase07') -Filter 'phase07_freeze_manifest_rev*.json' -File | ForEach-Object FullName)
$records = foreach ($path in $manifestFiles) {
    $item = Get-Content -LiteralPath $path -Raw -Encoding utf8 | ConvertFrom-Json
    [pscustomobject]@{ Path = $path; Revision = [int]$item.revision; Manifest = $item }
}
$latest = $records | Sort-Object Revision -Descending | Select-Object -First 1
if ($null -eq $latest -or $latest.Manifest.status -ne 'ready_for_final_test' -or $latest.Manifest.test_opened -ne $false) {
    throw 'The latest freeze is absent, not ready, or does not keep test closed.'
}

$bundleSha = (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash.ToLowerInvariant()
$freezeSha = (Get-FileHash -LiteralPath $latest.Path -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "Freeze manifest: $($latest.Path)"
Write-Host "Freeze revision: $($latest.Revision) SHA-256: $freezeSha"
Write-Host "Smoke input ZIP: $bundle"
Write-Host "Smoke input SHA-256: $bundleSha"
Write-Host 'Split test remains closed. No model was loaded locally.'
