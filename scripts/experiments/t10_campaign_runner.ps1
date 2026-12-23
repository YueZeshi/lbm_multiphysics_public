# Sequential T10 campaign driver (R07: never run two physics legs at once).
# Repo-relative paths only; the LBM checkout is this script's grandparent.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$py = Join-Path $repo '.venv/Scripts/python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = '1'
$env:TI_CPU_MULTI_THREAD = '0'

# The 1 mm extension is already running in another shell; wait for its CLI child.
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
       Where-Object { $_.CommandLine -like '*src\cli.py*' -and $_.CommandLine -like '*ext_dx10.yaml*' }) {
    Write-Output "$(Get-Date -Format s) waiting for ext_dx10 CLI to exit"
    Start-Sleep -Seconds 30
}

foreach ($case in @('ext_dx10', 'ext_dx08', 'sep_dx10_dt125', 'fine_dx05')) {
    $cfg = "configs/t10_2026-12-01/$case.yaml"
    $samples = "runs/t10_2026-12-01/$case"
    $ckpt = "runs/t10_2026-12-01/checkpoint_$case"
    $log = "_tmp/t10_$($case)_seg.log"
    Write-Output "$(Get-Date -Format s) === $case analyze existing / run if needed ==="
    if ($case -ne 'ext_dx10') {
        & $py 'scripts/experiments/run_segmented.py' --config $cfg --samples $samples --ckpt $ckpt --log $log --max-segments 40 --cool-temp 62 --cool-timeout 1200 2>&1 |
            Tee-Object -FilePath "_tmp/t10_$($case)_driver.log"
        Write-Output "$(Get-Date -Format s) $case runner rc=$LASTEXITCODE"
    }
    & $py 'scripts/experiments/segmented_seam_check.py' $samples --skip-head 9 2>&1 |
        Tee-Object -FilePath "_tmp/t10_$($case)_seam.log"
    Write-Output "$(Get-Date -Format s) $case seam rc=$LASTEXITCODE"
    & $py 'scripts/experiments/sup_analyze.py' $samples 2>&1 |
        Tee-Object -FilePath "_tmp/t10_$($case)_analyze.log"
    Write-Output "$(Get-Date -Format s) $case analyze rc=$LASTEXITCODE"
}
Write-Output "$(Get-Date -Format s) T10 campaign finished"