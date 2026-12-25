$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$project = (Get-Location).Path
$candidate = Join-Path $project 'data/versions/legal_articles_v1.1.0_candidate'
$out = Join-Path $project 'artifacts/colab/corpus_v1.1.0_candidate_input.zip'
if (Test-Path -LiteralPath $out) { throw "Archive deja presente : $out" }
$files = [ordered]@{
    'retrieval_eligible.jsonl' = (Join-Path $candidate 'retrieval_eligible.jsonl')
    'dataset_manifest.json' = (Join-Path $candidate 'manifest.json')
    'model_revisions.yaml' = (Join-Path $project 'configs/model_revisions.yaml')
    'chunking_utils.py' = (Join-Path $project 'src/retrieval/chunking_utils.py')
    'colab_rebuild_corrected_corpus.py' = (Join-Path $project 'scripts/colab_rebuild_corrected_corpus.py')
}
$manifest = [ordered]@{dataset_version='1.1.0-candidate';sha256=[ordered]@{}}
foreach ($pair in $files.GetEnumerator()) {
    if (-not (Test-Path -LiteralPath $pair.Value)) { throw "Fichier manquant : $($pair.Value)" }
    $manifest.sha256[$pair.Key] = (Get-FileHash -LiteralPath $pair.Value -Algorithm SHA256).Hash.ToLowerInvariant()
}
$enc = [System.Text.UTF8Encoding]::new($false)
$stream = [System.IO.File]::Open($out,[System.IO.FileMode]::CreateNew)
try {
    $zip = [System.IO.Compression.ZipArchive]::new($stream,[System.IO.Compression.ZipArchiveMode]::Create,$false)
    try {
        foreach ($pair in $files.GetEnumerator()) {
            $entry = $zip.CreateEntry($pair.Key,[System.IO.Compression.CompressionLevel]::Optimal)
            $target = $entry.Open()
            try { $bytes = [System.IO.File]::ReadAllBytes($pair.Value); $target.Write($bytes,0,$bytes.Length) } finally { $target.Dispose() }
        }
        $entry = $zip.CreateEntry('source_bundle_manifest.json')
        $target = $entry.Open()
        try { $bytes = $enc.GetBytes(($manifest|ConvertTo-Json -Depth 8));$target.Write($bytes,0,$bytes.Length) } finally { $target.Dispose() }
    } finally { $zip.Dispose() }
} finally { $stream.Dispose() }
"created=$out sha256=$((Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant())"
