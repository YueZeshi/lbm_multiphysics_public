# Run the 6-temperature OF-aligned Park model-3 scan on arm B (the tree's own
# Eucken/NASA7/mixture route, prop-align's src), from a FROZEN copy of that src
# (D:\yzs\lbm_armB_snapshot\src) so later edits cannot drift the data.
#   PYTHONPATH -> snapshot src wins over the editable-install .pth (main repo src).
#   cwd stays the main repo so configs/ and runs/ paths in the YAML resolve here.
# Order: 736 K first (fastest comparable leg, same as the arm A pilot).
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\yzs\lbm_armB_snapshot\src'
$py = 'D:\yzs\lbm_multiphysics\.venv\Scripts\python.exe'
$root = 'D:\yzs\lbm_multiphysics'
$cfgdir = "$root\benchmarks\park3_ax\tscan_ofeucken_2026-10-20"
$logdir = "$root\runs\benchmarks\park3_ax\tscan_ofeucken_2026-10-20\logs"
New-Item -ItemType Directory -Force -Path $logdir | Out-Null
$legs = @('736', '633', '688', '783', '831', '879')
$results = @()
foreach ($t in $legs) {
    $cfg = "$cfgdir\ax_T${t}_park3_ofeucken.yaml"
    $log = "$logdir\T$t.run.log"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $py -m cli --config $cfg --skip-preflight *> $log
    $code = $LASTEXITCODE
    $sw.Stop()
    $results += [pscustomobject]@{ T = $t; exit = $code; wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1) }
    Write-Output ("leg {0}: exit={1} wall={2}s" -f $t, $code, [math]::Round($sw.Elapsed.TotalSeconds, 1))
    if ($code -ne 0) { Write-Output "ABORT: leg $t failed, not starting the rest"; break }
}
$results | Format-Table -AutoSize | Out-String | Write-Output
$results | ConvertTo-Json | Set-Content -Encoding utf8 "$logdir\scan_summary.json"
Write-Output 'SCAN B DONE'
