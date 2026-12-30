param([switch]$LocalOnly)
$ErrorActionPreference = 'Stop'
$python = '.\.venv-gpu\Scripts\python.exe'
$previousOffline = $env:HF_HUB_OFFLINE
$previousDataset = $env:HF_DATASETS_OFFLINE
$incomplete = @()
try {
    $env:HF_HUB_OFFLINE = '1'
    $env:HF_DATASETS_OFFLINE = '1'
    foreach ($family in 'tiny','qwen') {
        & $python -u -m new.experiments.tmlr_review_contiguous --family $family --target 30
        if ($LASTEXITCODE) { throw "Contiguous search stopped for $family" }
    }
    & $python output/pdf/revision/contiguous_results.py new/artifacts/tmlr-fresh-20261123-170440 new/artifacts/tmlr-review
    if ($LASTEXITCODE) { throw 'Endpoint verification failed' }
    $rows = Import-Csv output/pdf/revision/contiguous_results.csv
    if ($rows.Count -ne 12) { throw 'Expected 12 verified contiguous comparisons' }
    if ($LocalOnly) {
        Write-Host 'Verified all 12 contiguous comparisons. Offline work complete.'
        return
    }
    $env:HF_HUB_OFFLINE = '0'
    foreach ($family in 'smol','qwen3b') {
        & $python -u -m new.experiments.tmlr_review_extension --family $family --preflight-only
        if ($LASTEXITCODE) {
            $incomplete += $family
            Write-Warning "Preflight failed for $family. Check the preceding error."
            continue
        }
        & $python -u -m new.experiments.tmlr_review_extension --family $family
        if ($LASTEXITCODE) {
            $incomplete += $family
            Write-Warning "Incomplete extension for $family. Review the preceding error."
        }
    }
    if ($incomplete.Count) { throw "Incomplete model runs: $incomplete" }
    Write-Host "Both baseline searches and model extensions completed."
} finally {
    $env:HF_HUB_OFFLINE = $previousOffline
    $env:HF_DATASETS_OFFLINE = $previousDataset
}
