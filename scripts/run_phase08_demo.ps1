param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$BackendHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)
$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $projectRoot

if (-not (Test-Path -LiteralPath $Python)) { throw "Python interpreter not found: $Python" }
$nodeModules = Join-Path $projectRoot "frontend/node_modules"
if (-not (Test-Path -LiteralPath $nodeModules)) { throw "Frontend dependencies missing. Run: npm --prefix frontend install" }
$null = & $Python -c "import fastapi, uvicorn" 2>&1
if ($LASTEXITCODE -ne 0) { throw "FastAPI/uvicorn missing. Run: `"$Python`" -m pip install -r backend/requirements.txt" }

$runDir = Join-Path $projectRoot ".run/phase08"
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
$env:VITE_API_BASE_URL = "http://${BackendHost}:${BackendPort}"
$backendArgs = @("-m", "uvicorn", "backend.app.main:app", "--host", $BackendHost, "--port", "$BackendPort")
$backend = Start-Process -FilePath (Resolve-Path $Python).Path -ArgumentList $backendArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runDir "backend.stdout.log") -RedirectStandardError (Join-Path $runDir "backend.stderr.log")
try {
    Start-Sleep -Seconds 2
    if ($backend.HasExited) { throw "Backend exited during startup. See $runDir/backend.stderr.log" }
    Write-Host "LegalMind demo: http://127.0.0.1:$FrontendPort"
    Write-Host "API health: http://${BackendHost}:${BackendPort}/api/health"
    Write-Host "Inference endpoint is configured only when LEGALMIND_INFERENCE_URL is set. Press Ctrl+C to stop."
    & npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port $FrontendPort --strictPort
    if ($LASTEXITCODE -ne 0) { throw "Vite exited with code $LASTEXITCODE" }
}
finally {
    if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue }
}
