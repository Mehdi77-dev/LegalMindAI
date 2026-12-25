$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python executable not found: $python" }

function Invoke-PythonChecked {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & $python @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Command failed ($code): $($Arguments -join ' ')" }
}

Invoke-PythonChecked @(
    '-m', 'py_compile',
    'src/analysis/phase07_colab_runner.py',
    'src/generation/rag_pipeline.py',
    'src/generation/rag_pipeline_delivery.py',
    'src/generation/rag_service_phase06g6.py',
    'scripts/67_prepare_phase07_bundle.py',
    'scripts/68_import_phase07_results.py',
    'scripts/69_analyze_phase07_results.py',
    'scripts/70_write_phase07_freeze_manifest.py',
    'tests/test_phase07_bundle_runtime_preflight.py'
)

foreach ($notebook in @(
    'notebooks/12_rag_integrated_validation_colab_fixed.ipynb',
    'notebooks/14_phase06g5_g0_g1_confirmation_colab.ipynb',
    'notebooks/15_phase07_final_evaluation_colab.ipynb'
)) {
    Invoke-PythonChecked @('scripts/validate_notebook_cells.py', $notebook)
}

Invoke-PythonChecked @('scripts/67_prepare_phase07_bundle.py', '--help')
Invoke-PythonChecked @('scripts/68_import_phase07_results.py', '--help')
Invoke-PythonChecked @('scripts/69_analyze_phase07_results.py', '--help')
Invoke-PythonChecked @('scripts/67_prepare_phase07_bundle.py', '--self-test')
Invoke-PythonChecked @('scripts/68_import_phase07_results.py', '--self-test')

# One complete suite, once, before a code/config freeze. No test split is read.
Invoke-PythonChecked @('-m', 'pytest', '-q')
Invoke-PythonChecked @('-m', 'pip', 'check')
Invoke-PythonChecked @('scripts/70_write_phase07_freeze_manifest.py')

$manifestCandidates = @()
foreach ($candidatePath in @(Join-Path (Get-Location) 'reports/phase07/phase07_freeze_manifest.json') + @(Get-ChildItem (Join-Path (Get-Location) 'reports/phase07') -Filter 'phase07_freeze_manifest_rev*.json' -File | ForEach-Object FullName)) {
    if (Test-Path -LiteralPath $candidatePath -PathType Leaf) {
        $candidateManifest = Get-Content -LiteralPath $candidatePath -Raw -Encoding utf8 | ConvertFrom-Json
        $manifestCandidates += [pscustomobject]@{ Path = $candidatePath; Revision = [int]$candidateManifest.revision; Manifest = $candidateManifest }
    }
}
if (-not $manifestCandidates.Count) { throw 'No freeze manifest was written after preflight.' }
$latestManifest = $manifestCandidates | Sort-Object Revision -Descending | Select-Object -First 1
$manifestPath = $latestManifest.Path
$manifest = $latestManifest.Manifest
if ($manifest.status -ne 'ready_for_final_test' -or $manifest.test_opened -ne $false) {
    throw 'Freeze manifest status/test-closed assertion failed.'
}
Write-Host "Preflight passed; code/config freeze recorded; test remains closed: $manifestPath"
