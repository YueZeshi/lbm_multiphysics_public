# Run the Park macro-TGA 6-temperature scan for the "of-lattice" physical-property
# arm (arm A) with bounded concurrency, one solver process per leg.
#
# Why this exists: the first version ran legs strictly serially and a killed
# runner aborted the queue. This version keeps a queue, allows -MaxConcurrent
# parallel legs, records per-leg exit code and wall clock, and writes
# scan_summary.json. Every leg reads its config from
# benchmarks/park3_ax/tscan_oflatt_2026-10-20/ and writes
# runs/benchmarks/park3_ax/tscan_oflatt_2026-10-20/T<T>_park3_oflatt/.
#
# PYTHONPATH points at a frozen worktree of commit d390e2b1 so that concurrent
# edits of src/LBM (property-alignment work) cannot change the running binary.
param(
    [string[]]$Legs = @('688', '783', '831', '879'),
    [int]$MaxConcurrent = 2
)

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\yzs\lbm_frozen_d390e2b1\src'

$root = 'D:\yzs\lbm_multiphysics'
$cfgDir = Join-Path $root 'benchmarks\park3_ax\tscan_oflatt_2026-10-20'
$runDir = Join-Path $root 'runs\benchmarks\park3_ax\tscan_oflatt_2026-10-20'
$logDir = Join-Path $runDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$queue = New-Object System.Collections.Queue
foreach ($t in $Legs) { $queue.Enqueue([string]$t) }

$running = @()
$results = @()

while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($queue.Count -gt 0 -and $running.Count -lt $MaxConcurrent) {
        $t = [string]$queue.Dequeue()
        $cfg = Join-Path $cfgDir ("ax_T{0}_park3_oflatt.yaml" -f $t)
        $log = Join-Path $logDir ("T{0}.run.log" -f $t)
        $err = Join-Path $logDir ("T{0}.err.log" -f $t)
        $p = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') `
            -ArgumentList @('-m', 'cli', '--config', $cfg, '--skip-preflight') `
            -WorkingDirectory $root `
            -RedirectStandardOutput $log -RedirectStandardError $err `
            -PassThru -NoNewWindow
        $running += [pscustomobject]@{ T = $t; Proc = $p; Start = (Get-Date) }
        Write-Output ("started T{0} pid={1}" -f $t, $p.Id)
    }

    Start-Sleep -Seconds 15

    $still = @()
    foreach ($r in $running) {
        if ($r.Proc.HasExited) {
            $wall = [math]::Round(((Get-Date) - $r.Start).TotalSeconds, 1)
            Write-Output ("leg T{0}: exit={1} wall={2}s" -f $r.T, $r.Proc.ExitCode, $wall)
            $results += [pscustomobject]@{ T = $r.T; exit = $r.Proc.ExitCode; wall_s = $wall }
        } else {
            $still += $r
        }
    }
    $running = $still
}

$summaryPath = Join-Path $runDir 'scan_summary.json'
$payload = [pscustomobject]@{ legs = $results; finished = (Get-Date).ToString('o') }
$payload | ConvertTo-Json -Depth 4 | Set-Content -Path $summaryPath -Encoding utf8
$results | Format-Table -AutoSize
Write-Output 'SCAN DONE'
