$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python executable not found: $python"
}

function Invoke-PythonChecked {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & $python @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        throw "Python command failed with exit code $code`: $($Arguments -join ' ')"
    }
}

Invoke-PythonChecked @(
    '-m', 'py_compile',
    'src/generation/rag_service_phase06g6.py',
    'src/generation/guardrails_v3_experimental.py',
    'scripts/65_reassess_phase06g_archives_v2.py',
    'scripts/diagnose_phase06g6_service_integration.py',
    'tests/test_phase06g6_delivery_service.py'
)

Invoke-PythonChecked @(
    '-m', 'pytest', '-q',
    'tests/test_phase06g6_policy_correction.py',
    'tests/test_phase06g6_delivery_service.py'
)

Invoke-PythonChecked @('scripts/65_reassess_phase06g_archives_v2.py')

$summaryPath = Join-Path (Get-Location) 'reports/generation/phase06g6/summary.json'
if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) {
    throw "Expected summary was not created: $summaryPath"
}
$summary = Get-Content -LiteralPath $summaryPath -Raw -Encoding utf8 | ConvertFrom-Json
if ($summary.policy_version -ne 'phase06g6_publication_v2') {
    throw "Unexpected policy_version in summary: $($summary.policy_version)"
}
if ($summary.test_records -ne 0) {
    throw "Expected zero test records; got $($summary.test_records)"
}
Write-Host "Validation complete: policy=$($summary.policy_version); test_records=$($summary.test_records); changed_decisions=$($summary.changed_decision_count)"
