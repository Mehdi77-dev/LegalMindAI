param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$sourceZip = Join-Path $Root 'artifacts/colab/phase06g4_g0_g4_input_bundle.zip'
$correctedZip = Join-Path $Root 'artifacts/colab/phase06g4_g0_g4_input_bundle_corrected_v2.zip'
$hotfixPaths = @('src/generation/citation_validation.py','src/generation/legal_prompts.py')
if (-not (Test-Path -LiteralPath $sourceZip -PathType Leaf)) { throw "Original ZIP is missing: $sourceZip" }
if (Test-Path -LiteralPath $correctedZip) { throw "Corrected ZIP already exists; preserve it and choose a new versioned destination: $correctedZip" }

function Get-Sha256Bytes([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($Bytes))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}
function Assert-SafeZipName([string]$Name) {
    if ([IO.Path]::IsPathRooted($Name) -or $Name.Contains('..') -or $Name.Contains('\')) { throw "Unsafe ZIP member: $Name" }
}

$sourceDigest = (Get-FileHash -LiteralPath $sourceZip -Algorithm SHA256).Hash.ToLowerInvariant()
$sourceArchive = [IO.Compression.ZipFile]::OpenRead($sourceZip)
$tempZip = $correctedZip + '.tmp'
try {
    $manifestEntry = $sourceArchive.GetEntry('bundle_manifest.json')
    if ($null -eq $manifestEntry) { throw 'Original ZIP has no bundle_manifest.json' }
    $reader = [IO.StreamReader]::new($manifestEntry.Open(), [Text.Encoding]::UTF8)
    try { $manifest = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
    if ($manifest.bundle_type -ne 'legalmind_phase06g4_g0_g4_input' -or $manifest.question_count -ne 8) { throw 'Original ZIP has an unexpected bundle type/schema' }
    if ($manifest.test_questions_included -ne 0 -or $manifest.annotations_included -ne $false) { throw 'Original ZIP violates the label-free dev-only contract' }
    $existingNames = @($sourceArchive.Entries | ForEach-Object FullName)
    foreach ($entry in $sourceArchive.Entries) { Assert-SafeZipName $entry.FullName }
    foreach ($relative in $hotfixPaths) {
        if ($existingNames -contains $relative) { throw "Original ZIP unexpectedly already contains $relative" }
        $path = Join-Path $Root ($relative.Replace('/', '\'))
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Source file is missing: $path" }
        $bytes = [IO.File]::ReadAllBytes($path)
        $digest = Get-Sha256Bytes $bytes
        $manifest.members | Add-Member -MemberType NoteProperty -Name $relative -Value ([ordered]@{ size=$bytes.Length; sha256=$digest }) -Force
    }
    $manifest | Add-Member -MemberType NoteProperty -Name bundle_correction -Value ([ordered]@{
        correction_id = 'phase06g4_transitive_imports_v2'
        original_input_bundle_sha256 = $sourceDigest
        reason = 'Add citation_validation.py and legal_prompts.py, required by guardrails_v2_experimental transitive imports.'
        isolated_import_check = 'pending: run script 55 in the user PowerShell; this PowerShell ZIP patch does not execute Python imports.'
    }) -Force
    $manifestBytes = [Text.Encoding]::UTF8.GetBytes(($manifest | ConvertTo-Json -Depth 40) + "`n")
    $null = New-Item -ItemType Directory -Force -Path (Split-Path $correctedZip -Parent)
    $destination = [IO.Compression.ZipFile]::Open($tempZip, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($entry in $sourceArchive.Entries) {
            if ($entry.FullName -eq 'bundle_manifest.json') { continue }
            $newEntry = $destination.CreateEntry($entry.FullName, [IO.Compression.CompressionLevel]::Optimal)
            $sourceStream = $entry.Open(); $destinationStream = $newEntry.Open()
            try { $sourceStream.CopyTo($destinationStream) } finally { $destinationStream.Dispose(); $sourceStream.Dispose() }
        }
        foreach ($relative in $hotfixPaths) {
            $filePath = Join-Path $Root ($relative.Replace('/', '\'))
            $newEntry = $destination.CreateEntry($relative, [IO.Compression.CompressionLevel]::Optimal)
            $stream = $newEntry.Open()
            $fileBytes = [IO.File]::ReadAllBytes($filePath)
            try { $stream.Write($fileBytes, 0, $fileBytes.Length) } finally { $stream.Dispose() }
        }
        $newManifest = $destination.CreateEntry('bundle_manifest.json', [IO.Compression.CompressionLevel]::Optimal)
        $manifestStream = $newManifest.Open()
        try { $manifestStream.Write($manifestBytes, 0, $manifestBytes.Length) } finally { $manifestStream.Dispose() }
    } finally { $destination.Dispose() }
    Move-Item -LiteralPath $tempZip -Destination $correctedZip
} catch {
    if (Test-Path -LiteralPath $tempZip) { Remove-Item -LiteralPath $tempZip -Force }
    throw
} finally { $sourceArchive.Dispose() }

$correctedDigest = (Get-FileHash -LiteralPath $correctedZip -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "Preserved original: $sourceZip"
Write-Host "Original SHA-256: $sourceDigest"
Write-Host "Corrected ZIP: $correctedZip"
Write-Host "Corrected SHA-256: $correctedDigest"
Write-Host 'The manifest records the isolated import check as pending; run script 55 to perform that check.'
