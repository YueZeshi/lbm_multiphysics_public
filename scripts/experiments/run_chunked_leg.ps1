# run_chunked_leg.ps1 -- run a long simulation in thermally safe chunks.
#
# Role: supervises repeated `cli.py --restart auto` invocations of ONE config so a
#       leg that trips the 83 C thermal watchdog (src/LBM/run/thermal_guard.py)
#       still reaches its endTime. Between chunks it waits for the GPU to cool to
#       a given temperature, and it aborts if simulated time stops advancing.
# Callers: humans / agents from the repo root, e.g.
#   Start-Process pwsh -ArgumentList '-NoProfile','-File',
#     'scripts\experiments\run_chunked_leg.ps1','-Config','configs\....yaml' -WindowStyle Hidden
#
# Why: this workstation reaches 83 C after ~30 min of full GPU load (R92), so a
# 150 s or 500 s leg cannot be a single process. Checkpoint restart continuity is
# gated by tests/core/test_restart_continuity_3d.py; this script only sequences it.
#
# Exit: writes a line "CHUNKED-LEG DONE ..." or "CHUNKED-LEG ABORT ..." to its log.

param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string]$LogPrefix = "",
    [string]$CkptDir = "",
    [int]$MaxChunks = 14,
    [int]$CoolToC = 58,
    [int]$MaxWaitMin = 45,
    [int]$SettleSeconds = 20
)

$ErrorActionPreference = "Stop"
$repo = (Get-Location).Path
$py = Join-Path $repo ".venv\Scripts\python.exe"
$logDir = Join-Path $repo "tests\docs\experiments\park6_3d_2026-11-01\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
if (-not $LogPrefix) {
    $LogPrefix = [IO.Path]::GetFileNameWithoutExtension($Config)
}
$sup = Join-Path $logDir ("{0}_supervisor.log" -f $LogPrefix)
if (-not $CkptDir) {
    # Derive the checkpoint directory from the config's own outputControl.checkpoint
    # block by scanning lines (NOT by regex: a DOTALL regex over a whole YAML file
    # backtracks catastrophically -- one supervisor burned 57 s of CPU without
    # writing its first log line before this was rewritten).
    $lines = Get-Content $Config -Encoding utf8
    $inBlock = $false
    foreach ($ln in $lines) {
        if ($ln -match '^  checkpoint:\s*$') { $inBlock = $true; continue }
        if ($inBlock) {
            if ($ln -match '^    path:\s*(\S+)\s*$') {
                $CkptDir = Join-Path $repo $Matches[1]
                break
            }
            if ($ln -match '^\S') { break }   # left the block without finding a path
        }
    }
}
function Say([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $sup -Value $line -Encoding utf8
    Write-Host $line
}

function Get-GpuTemp {
    $raw = & nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null
    if (-not $raw) { return $null }
    return [int]($raw | Select-Object -First 1)
}

function Get-LastSimTime([string]$log) {
    if (-not (Test-Path $log)) { return $null }
    $hit = Select-String -Path $log -Pattern '__LBM_PROGRESS__.*?"t":\s*([0-9.]+)' -Encoding utf8 |
        Select-Object -Last 1
    if (-not $hit) { return $null }
    return [double]$hit.Matches[0].Groups[1].Value
}

function Wait-Cool {
    $t0 = Get-Date
    while ($true) {
        $temp = Get-GpuTemp
        if ($null -eq $temp) { Say "temperature unreadable; proceeding (None is not hot)"; return }
        if ($temp -le $CoolToC) { Say ("GPU cooled to {0} C" -f $temp); return }
        if (((Get-Date) - $t0).TotalMinutes -gt $MaxWaitMin) {
            Say ("cooling timeout at {0} C; aborting" -f $temp); return $false
        }
        Say ("waiting for cool: {0} C > {1} C" -f $temp, $CoolToC)
        Start-Sleep -Seconds 60
    }
}

Say "supervisor start config=$Config cool=$CoolToC maxchunks=$MaxChunks"
$prevT = $null
for ($i = 1; $i -le $MaxChunks; $i++) {
    $cooled = Wait-Cool
    if ($cooled -eq $false) { Say "CHUNKED-LEG ABORT cooling-timeout"; exit 2 }
    $log = Join-Path $logDir ("{0}_chunk{1}.log" -f $LogPrefix, $i)
    $err = Join-Path $logDir ("{0}_chunk{1}.err" -f $LogPrefix, $i)
    Say ("chunk {0}: launching (log {1})" -f $i, $log)
    $before = 0
    if ($CkptDir) {
        $before = @(Get-ChildItem $CkptDir -Filter *.npz -ErrorAction SilentlyContinue).Count
    }
    $cliArgs = @("src\cli.py", "-c", $Config, "--restart", "auto")
    $p = Start-Process -FilePath $py -ArgumentList $cliArgs -WorkingDirectory $repo `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
    Say ("chunk {0}: pid {1}" -f $i, $p.Id)
    $p.WaitForExit()
    $simT = Get-LastSimTime $log
    $finished = (Select-String -Path $log -Pattern 'LBM finished\.' -Encoding utf8 -Quiet)
    Say ("chunk {0}: exit={1} simT={2} finished={3}" -f $i, $p.ExitCode, $simT, $finished)
    if ($finished) { Say "CHUNKED-LEG DONE chunk=$i simT=$simT"; exit 0 }
    if ($CkptDir) {
        # A chunk that is killed before its FIRST scheduled checkpoint replays from
        # whichever checkpoint existed before it -- i.e. it makes no net progress.
        # That happens when checkpoint.interval exceeds one chunk's wall-clock budget,
        # so catch it here instead of spinning until MaxChunks.
        $after = @(Get-ChildItem $CkptDir -Filter *.npz -ErrorAction SilentlyContinue).Count
        if ($after -le $before) {
            Say ("CHUNKED-LEG ABORT no-checkpoint-banked chunk={0} before={1} after={2} simT={3} -- expect checkpoint.interval to fit INSIDE one thermal chunk" -f $i, $before, $after, $simT)
            exit 5
        }
        Say ("chunk {0}: banked checkpoints {1} -> {2}" -f $i, $before, $after)
    }
    if ($null -ne $simT -and $null -ne $prevT -and $simT -le ($prevT + 1e-9)) {
        Say ("CHUNKED-LEG ABORT no-progress prev={0} now={1}" -f $prevT, $simT); exit 3
    }
    $prevT = $simT
    Start-Sleep -Seconds $SettleSeconds
}
Say "CHUNKED-LEG ABORT max-chunks"; exit 4
