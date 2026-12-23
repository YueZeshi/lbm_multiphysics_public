# Queue driver for the supplementary cases (CF paper, review round 2).
#   powershell -NoProfile -ExecutionPolicy Bypass -File sup_queue.ps1 -Parallel 5 -Cases a,b,c
# Each case runs as its own python process; stdout/stderr go to runs/sup_2026-11-04/<case>.log.
param(
    [int]$Parallel = 5,
    [string[]]$Cases = @(),
    [string]$Pattern = ''
)

$repo = 'D:\yzs\lbm_multiphysics'
$py = Join-Path $repo '.venv\Scripts\python.exe'
$runner = Join-Path $repo 'scripts\experiments\sup_run.py'
$runDir = Join-Path $repo 'runs\sup_2026-11-04'
$cfgDir = Join-Path $repo 'configs\sup_2026-11-04'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

if (-not $Cases -or $Cases.Count -eq 0) {
    $globs = @('*')
    if ($Pattern) { $globs = $Pattern.Split(',') | ForEach-Object { $_.Trim() } }
    $Cases = @()
    foreach ($g in $globs) {
        $Cases += Get-ChildItem $cfgDir -Filter '*.yaml' |
            Where-Object { $_.Name -like $g -and $_.Name -notlike 'smoke*' } |
            ForEach-Object { $_.BaseName } | Sort-Object
    }
    $seen = @{}
    $Cases = $Cases | Where-Object { -not $seen.ContainsKey($_) -and ($seen[$_] = $true) }
}

$running = @{}
foreach ($name in $Cases) {
    $log = Join-Path $runDir "$name.log"
    if (Test-Path $log) {
        $done = Select-String -Path $log -Pattern 'LBM finished' -Quiet
        if ($done) { Write-Host "skip (done)  $name"; continue }
    }
    while ($running.Count -ge $Parallel) {
        $busy = @()
        foreach ($k in @($running.Keys)) {
            if ($running[$k].HasExited) { $busy += $k }
        }
        foreach ($k in $busy) {
            $code = 'n/a'
            try { $code = $running[$k].ExitCode } catch { }
            Write-Host ("finished  {0}  exit={1}" -f $k, $code)
            $running.Remove($k)
        }
        if ($running.Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    }
    $cfg = Join-Path $cfgDir "$name.yaml"
    $proc = Start-Process -FilePath $py -ArgumentList @($runner, $cfg) `
        -WorkingDirectory $repo -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $runDir "$name.err")
    $running[$name] = $proc
    Write-Host ("started   {0}  pid={1}" -f $name, $proc.Id)
}

while ($running.Count -gt 0) {
    Start-Sleep -Seconds 30
    foreach ($k in @($running.Keys)) {
        if ($running[$k].HasExited) {
            $code = 'n/a'
            try { $code = $running[$k].ExitCode } catch { }
            Write-Host ("finished  {0}  exit={1}" -f $k, $code)
            $running.Remove($k)
        }
    }
}
Write-Host 'queue empty'
