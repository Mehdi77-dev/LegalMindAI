$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$diagnostic = Join-Path $root 'scripts\65_diagnose_phase06g6_scope.py'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python de l'environnement du projet introuvable : $python"
}
& $python $diagnostic
if ($LASTEXITCODE -ne 0) {
    throw "Le diagnostic Python a échoué avec le code $LASTEXITCODE"
}
