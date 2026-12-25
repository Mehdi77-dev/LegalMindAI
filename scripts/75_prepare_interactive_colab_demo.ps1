param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$preparer = Join-Path $ProjectRoot "scripts\74_prepare_interactive_colab_demo_bundle.py"
$notebook = Join-Path $ProjectRoot "notebooks\16_legalmind_interactive_colab_demo.ipynb"
$helper = Join-Path $ProjectRoot "src\analysis\colab_interactive_demo.py"
$tests = Join-Path $ProjectRoot "tests\test_interactive_colab_demo.py"
$output = Join-Path $ProjectRoot "artifacts\colab\legalmind_interactive_demo_input_bundle.zip"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python du projet introuvable : $python"
}
if (-not (Test-Path -LiteralPath $preparer -PathType Leaf)) {
    throw "Préparateur introuvable : $preparer"
}
if (-not (Test-Path -LiteralPath $notebook -PathType Leaf)) {
    throw "Notebook introuvable : $notebook"
}
if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) {
    throw "Assistant de démonstration introuvable : $helper"
}
if (-not (Test-Path -LiteralPath $tests -PathType Leaf)) {
    throw "Tests ciblés introuvables : $tests"
}

$tokens = $null
$parseErrors = $null
[System.Management.Automation.Language.Parser]::ParseFile($PSCommandPath, [ref]$tokens, [ref]$parseErrors) | Out-Null
if ($parseErrors.Count -gt 0) {
    $parseErrors | ForEach-Object { Write-Error $_.Message }
    throw "Syntaxe PowerShell invalide."
}

Push-Location $ProjectRoot
try {
    & $python -m py_compile $preparer $helper $tests
    if ($LASTEXITCODE -ne 0) {
        throw "Compilation des fichiers Python en échec (code $LASTEXITCODE)."
    }

    & $python -m pytest -q $tests
    if ($LASTEXITCODE -ne 0) {
        throw "Tests de démonstration en échec (code $LASTEXITCODE). Aucun ZIP final n'a été créé."
    }

    & $python $preparer --notebook $notebook --output $output --self-test
    if ($LASTEXITCODE -ne 0) {
        throw "Préflight/préparation du bundle en échec (code $LASTEXITCODE)."
    }
    $zipSha = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Output "READY_FOR_COLAB"
    Write-Output "NOTEBOOK=$notebook"
    Write-Output "INPUT_ZIP=$output"
    Write-Output "INPUT_ZIP_SHA256=$zipSha"
}
finally {
    Pop-Location
}
