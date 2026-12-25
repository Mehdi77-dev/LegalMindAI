param(
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Add-ProjectFile([string]$RelativePath) {
    $source = Join-Path $ProjectRoot $RelativePath
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Fichier indispensable absent : $RelativePath"
    }
    $script:SelectedFiles[$RelativePath.Replace('\', '/')] = (Resolve-Path -LiteralPath $source).Path
}

function Add-ProjectTree([string]$RelativeDirectory, [string[]]$AllowedExtensions = @()) {
    $base = Join-Path $ProjectRoot $RelativeDirectory
    if (-not (Test-Path -LiteralPath $base -PathType Container)) {
        throw "Répertoire indispensable absent : $RelativeDirectory"
    }
    $excludedDirectories = @('.git', '.venv', '.venv_inference', 'node_modules', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.npm-cache', '.run', 'dist', 'build', 'coverage', 'cache', 'caches')
    Get-ChildItem -LiteralPath $base -File -Recurse | ForEach-Object {
        $file = $_
        $relative = $file.FullName.Substring($ProjectRoot.Length).TrimStart('\', '/')
        $parts = $relative -split '[\\/]'
        if (@($parts | Where-Object { $excludedDirectories -contains $_ }).Count -gt 0) { return }
        if ($file.Name -eq '.env' -or ($file.Name -like '*.env' -and $file.Name -ne '.env.example')) { return }
        if ($file.Extension -in @('.pyc', '.pyo', '.log', '.tmp', '.bak')) { return }
        if ($AllowedExtensions.Count -gt 0 -and $file.Extension.ToLowerInvariant() -notin $AllowedExtensions) { return }
        if ($RelativeDirectory -eq 'notebooks' -and $file.Name -match '(?i)executed|with_outputs') { return }
        $script:SelectedFiles[$relative.Replace('\', '/')] = $file.FullName
    }
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Test-SubmissionZip([string]$Path, [System.Collections.Generic.List[object]]$Entries, [string]$ExpectedDirectory) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = $null
    try {
        $archive = [System.IO.Compression.ZipFile]::OpenRead($Path)
        $expectedNames = @($Entries | ForEach-Object { $_.path }) + @('delivery_inventory.csv', 'delivery_manifest.json')
        $actualNames = @($archive.Entries | ForEach-Object FullName)
        if ($actualNames.Count -ne $expectedNames.Count) { return $false }
        if (@($actualNames | Where-Object { $_.Contains('\') }).Count -gt 0) { return $false }
        $expectedSet = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        foreach ($name in $expectedNames) { [void]$expectedSet.Add($name) }
        foreach ($name in $actualNames) { if (-not $expectedSet.Contains($name)) { return $false } }
        foreach ($item in $Entries) {
            $entry = $archive.GetEntry([string]$item.path)
            if ($null -eq $entry -or $entry.Length -ne [int64]$item.size_bytes) { return $false }
            $stream = $entry.Open()
            $sha = [System.Security.Cryptography.SHA256]::Create()
            try { $actualHash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
            finally { $stream.Dispose(); $sha.Dispose() }
            if ($actualHash -ne [string]$item.sha256) { return $false }
        }
        foreach ($name in @('delivery_inventory.csv', 'delivery_manifest.json')) {
            $localPath = Join-Path $ExpectedDirectory $name
            $entry = $archive.GetEntry($name)
            if ($null -eq $entry -or -not (Test-Path -LiteralPath $localPath -PathType Leaf)) { return $false }
            if ($entry.Length -ne (Get-Item -LiteralPath $localPath).Length) { return $false }
            $stream = $entry.Open()
            $sha = [System.Security.Cryptography.SHA256]::Create()
            try { $archiveHash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
            finally { $stream.Dispose(); $sha.Dispose() }
            if ($archiveHash -ne (Get-Sha256 $localPath)) { return $false }
        }
        return $true
    }
    catch { return $false }
    finally { if ($archive) { $archive.Dispose() } }
}

$tokens = $null
$parseErrors = $null
[System.Management.Automation.Language.Parser]::ParseFile($PSCommandPath, [ref]$tokens, [ref]$parseErrors) | Out-Null
if ($parseErrors.Count -gt 0) { throw "Syntaxe PowerShell invalide : $($parseErrors[0].Message)" }

$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$script:SelectedFiles = [ordered]@{}

# Sources, configurations, tests, applications, documentation et notebooks source.
foreach ($tree in @('src', 'scripts', 'tests', 'configs', 'docs', 'backend', 'frontend')) { Add-ProjectTree $tree }
Add-ProjectTree 'notebooks' @('.ipynb')
foreach ($file in @('README.md', 'pyproject.toml', 'requirements.txt', 'requirements-demo-preparation.txt', 'requirements-inference.txt', '.gitignore', '.env.example')) { Add-ProjectFile $file }

# Données structurées et artefacts nécessaires à la démonstration/recherche.
foreach ($file in @(
    'data/processed/legal_articles.jsonl',
    'data/processed/legal_articles.parquet',
    'data/processed/legal_supplementary_text.jsonl',
    'data/processed/metadata/dataset_manifest.json',
    'data/processed/metadata/dataset_schema.json',
    'data/processed/metadata/dataset_validation_report.json',
    'data/processed/subsets/retrieval_eligible.parquet',
    'artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl',
    'artifacts/versions/embeddings_v1.1.0_candidate/canonical_chunks.jsonl',
    'artifacts/versions/embeddings_v1.1.0_candidate/embedding_manifest.json',
    'artifacts/versions/indexes_v1.1.0_candidate/bge_m3.faiss',
    'artifacts/versions/indexes_v1.1.0_candidate/index_row_mapping.jsonl',
    'artifacts/versions/indexes_v1.1.0_candidate/faiss_index_manifest.json',
    'reports/phase07_final_evaluation_report.md',
    'reports/phase07/phase07_summary.json',
    'reports/phase07/phase07_video_summary.md',
    'reports/phase07/final_retrieval_summary_by_method.csv',
    'reports/phase07/final_retrieval_summary_by_domain_and_type.csv',
    'reports/phase07/final_generation_summary_by_condition.csv',
    'reports/phase07/final_generation_paired_by_question.csv'
)) { Add-ProjectFile $file }

# Rejeter les secrets probables dans les fichiers textuels sélectionnés sans les afficher.
$secretPattern = '(?i)(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})'
$secretPaths = [System.Collections.Generic.List[string]]::new()
foreach ($relative in $script:SelectedFiles.Keys) {
    $path = $script:SelectedFiles[$relative]
    if ([IO.Path]::GetExtension($path) -in @('.py', '.ps1', '.md', '.txt', '.yaml', '.yml', '.json', '.toml', '.ts', '.tsx', '.js', '.mjs', '.ipynb', '.env.example')) {
        if (Select-String -LiteralPath $path -Pattern $secretPattern -Quiet) { $secretPaths.Add($relative) }
    }
}
if ($secretPaths.Count -gt 0) { throw "Motif de secret probable détecté dans les fichiers suivants (valeurs masquées) : $($secretPaths -join ', ')" }

$submissionRoot = Join-Path $ProjectRoot 'submission'
New-Item -ItemType Directory -Force -Path $submissionRoot | Out-Null
$baseName = 'LegalMind_AI_academic_submission'
$stage = Join-Path ([IO.Path]::GetTempPath()) ("legalmind_submission_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    $manifestEntries = [System.Collections.Generic.List[object]]::new()
    $totalBytes = [int64]0
    foreach ($relative in ($script:SelectedFiles.Keys | Sort-Object)) {
        $source = $script:SelectedFiles[$relative]
        $target = Join-Path $stage ($relative.Replace('/', '\'))
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $source -Destination $target
        $item = Get-Item -LiteralPath $target
        $length = [int64]$item.Length
        $totalBytes += $length
        $manifestEntries.Add([ordered]@{ path = $relative; size_bytes = $length; sha256 = (Get-Sha256 $target) })
    }

    $inventoryPath = Join-Path $stage 'delivery_inventory.csv'
    $manifestEntries | ForEach-Object { [pscustomobject]$_ } | Export-Csv -LiteralPath $inventoryPath -NoTypeInformation -Encoding utf8
    $manifest = [ordered]@{
        schema_version = 'legalmind_academic_submission_v1'
        included_file_count = $manifestEntries.Count
        included_payload_bytes = $totalBytes
        files = $manifestEntries
        excluded = @('Python environments', 'node_modules and build outputs', 'caches', 'secrets and private .env files', 'rollback backups', 'Colab ZIP archives', 'downloaded model weights', 'raw PDF collection', 'video file')
        notes = @('Inventory CSV describes source payload files; the manifest and inventory are not included in their own SHA list.', 'Colab demo still requires a successful local bundle preparation and a real Colab execution.', 'Raw PDFs are not needed by the runtime; structured corpus plus canonical retrieval artifacts are included.')
    }
    $manifestPath = Join-Path $stage 'delivery_manifest.json'
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding utf8

    $candidateManifestText = Get-Content -LiteralPath $manifestPath -Raw -Encoding utf8
    $existingDirectories = @(Get-ChildItem -LiteralPath $submissionRoot -Directory | Where-Object { $_.Name -eq $baseName -or $_.Name.StartsWith(($baseName + '_'), [StringComparison]::Ordinal) } | Sort-Object LastWriteTimeUtc -Descending)
    foreach ($existing in $existingDirectories) {
        $existingDirectory = $existing.FullName
        $existingZip = Join-Path $submissionRoot ($existing.Name + '.zip')
        $existingManifest = Join-Path $existingDirectory 'delivery_manifest.json'
        $same = (Test-Path -LiteralPath $existingManifest) -and ((Get-Content -LiteralPath $existingManifest -Raw -Encoding utf8) -eq $candidateManifestText)
        if ($same) {
            foreach ($entry in $manifestEntries) {
                $existingFile = Join-Path $existingDirectory ($entry.path.Replace('/', '\'))
                if (-not (Test-Path -LiteralPath $existingFile -PathType Leaf) -or (Get-Sha256 $existingFile) -ne $entry.sha256) { $same = $false; break }
            }
        }
        if ($same -and (Test-SubmissionZip $existingZip $manifestEntries $existingDirectory)) {
            Write-Output 'Existing identical submission reused.'
            Write-Output "FOLDER=$existingDirectory"
            Write-Output "ZIP=$existingZip"
            Write-Output "ZIP_SHA256=$(Get-Sha256 $existingZip)"
            Write-Output "PAYLOAD_BYTES=$totalBytes"
            return
        }
    }

    $targetDirectory = Join-Path $submissionRoot $baseName
    $targetZip = Join-Path $submissionRoot ($baseName + '.zip')
    if ((Test-Path -LiteralPath $targetDirectory) -or (Test-Path -LiteralPath $targetZip)) {
        $suffix = Get-Date -Format 'yyyyMMdd_HHmmss'
        $targetDirectory = Join-Path $submissionRoot ($baseName + '_' + $suffix)
        $targetZip = Join-Path $submissionRoot ($baseName + '_' + $suffix + '.zip')
        if ((Test-Path -LiteralPath $targetDirectory) -or (Test-Path -LiteralPath $targetZip)) { throw "Cible horodatée déjà présente : $suffix" }
    }

    Move-Item -LiteralPath $stage -Destination $targetDirectory
    $stage = $null
    $tempZip = Join-Path ([IO.Path]::GetTempPath()) (([guid]::NewGuid().ToString('N')) + '.zip')
    try {
        Add-Type -AssemblyName System.IO.Compression
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [System.IO.Compression.ZipFile]::Open($tempZip, [System.IO.Compression.ZipArchiveMode]::Create)
        try {
            Get-ChildItem -LiteralPath $targetDirectory -File -Recurse | ForEach-Object {
                $relative = $_.FullName.Substring($targetDirectory.Length).TrimStart('\', '/').Replace('\', '/')
                [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                    $archive, $_.FullName, $relative, [System.IO.Compression.CompressionLevel]::Optimal
                ) | Out-Null
            }
        }
        finally { $archive.Dispose() }
        if (-not (Test-SubmissionZip $tempZip $manifestEntries $targetDirectory)) { throw 'Archive générée invalide : entrées ou SHA-256 incohérents.' }
        if (Test-Path -LiteralPath $targetZip) { throw "Refus d'écraser une archive existante : $targetZip" }
        Move-Item -LiteralPath $tempZip -Destination $targetZip
    }
    finally { if (Test-Path -LiteralPath $tempZip) { Remove-Item -LiteralPath $tempZip -Force } }

    $zip = Get-Item -LiteralPath $targetZip
    Write-Output 'ACADEMIC_SUBMISSION_ARCHIVE_CREATED_REQUIRES_TEAM_COMPLETION'
    Write-Output "FOLDER=$targetDirectory"
    Write-Output "ZIP=$targetZip"
    Write-Output "ZIP_SHA256=$(Get-Sha256 $targetZip)"
    Write-Output "ZIP_SIZE_BYTES=$($zip.Length)"
    Write-Output "INCLUDED_SOURCE_FILES=$($manifestEntries.Count)"
    Write-Output "PAYLOAD_BYTES=$totalBytes"
    Write-Output "INVENTORY=$(Join-Path $targetDirectory 'delivery_inventory.csv')"
    Write-Output "MANIFEST=$(Join-Path $targetDirectory 'delivery_manifest.json')"
}
finally {
    if ($stage -and (Test-Path -LiteralPath $stage)) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
