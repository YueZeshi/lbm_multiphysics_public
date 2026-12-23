# run_chunked_campaign.ps1 -- run several long legs back to back, each in thermally safe chunks.
#
# Role: campaign driver. For every config listed in a text file (one path per line,
#       '#' comments allowed) it invokes run_chunked_leg.ps1 synchronously, so a
#       multi-temperature set advances without a human in the loop while still
#       obeying the 83 C thermal policy between chunks and between legs.
# Callers: humans / agents from the repo root:
#   Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass',
#     '-File','scripts\experiments\run_chunked_campaign.ps1',
#     '-List','_tmp\parity_campaign.txt','-Tag','parity6' -WindowStyle Hidden
#
# Why: one 150 s 3D leg on this workstation trips the watchdog after ~30 min of load,
# so a six-temperature set is tens of chunks. Sequencing belongs in a script, not in
# an agent's turn loop (a turn boundary kills children started by the same call).
#
# Exit: 0 all legs finished, 5 at least one leg aborted, 6 the list was unusable.

param(
    [Parameter(Mandatory = $true)][string]$List,
    [string]$Tag = "campaign",
    [int]$MaxChunksPerLeg = 14,
    [int]$CoolToC = 58
)

$ErrorActionPreference = "Stop"
$repo = (Get-Location).Path
$logDir = Join-Path $repo "tests\docs\experiments\park6_3d_2026-11-01\logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
$campLog = Join-Path $logDir ("{0}_campaign.log" -f $Tag)
$legScript = Join-Path $repo "scripts\experiments\run_chunked_leg.ps1"
$psExe = "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"

function Say([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $campLog -Value $line -Encoding utf8
    Write-Host $line
}

if (-not (Test-Path $List)) {
    Say "CHUNKED-CAMPAIGN ABORT missing list $List"
    exit 6
}
if (-not (Test-Path $legScript)) {
    Say "CHUNKED-CAMPAIGN ABORT missing $legScript"
    exit 6
}

$configs = @()
foreach ($line in Get-Content $List -Encoding utf8) {
    $t = $line.Trim()
    if (-not $t) { continue }
    if ($t.StartsWith("#")) { continue }
    if (-not (Test-Path $t)) {
        Say ("CHUNKED-CAMPAIGN ABORT config not found: {0}" -f $t)
        exit 6
    }
    $configs += $t
}
if ($configs.Count -eq 0) {
    Say "CHUNKED-CAMPAIGN ABORT list has no configs (NO TEETH)"
    exit 6
}

Say ("campaign start tag={0} legs={1} cool={2}" -f $Tag, $configs.Count, $CoolToC)
$aborted = 0
$i = 0
foreach ($cfg in $configs) {
    $i++
    $prefix = "{0}_leg{1}" -f $Tag, $i
    Say ("leg {0}/{1}: {2}" -f $i, $configs.Count, $cfg)
    # Each leg is a fresh ckpt dir, so --restart auto inside the leg never picks up a
    # previous temperature's file; run_chunked_leg.ps1 handles chunking itself.
    & $psExe -NoProfile -ExecutionPolicy Bypass -File $legScript -Config $cfg `
        -LogPrefix $prefix -MaxChunks $MaxChunksPerLeg -CoolToC $CoolToC | Out-Null
    $rc = $LASTEXITCODE
    Say ("leg {0}/{1}: chunk-runner exit={2}" -f $i, $configs.Count, $rc)
    if ($rc -ne 0) { $aborted++ }
}
if ($aborted -gt 0) {
    Say ("CHUNKED-CAMPAIGN PARTIAL legs={0} aborted={1}" -f $configs.Count, $aborted)
    exit 5
}
Say ("CHUNKED-CAMPAIGN DONE legs={0}" -f $configs.Count)
exit 0
