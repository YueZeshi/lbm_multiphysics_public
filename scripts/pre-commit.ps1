<#
.SYNOPSIS
  PowerShell-native pre-commit hook (mirror of .githooks/pre-commit).
.DESCRIPTION
  Runs the SAME three checks as the bash hook, without needing the MSYS2/bash
  runtime — a robustness fallback for Windows hosts where the Cygwin/MSYS2
  signal-pipe subsystem is broken (`couldn't create signal pipe, Win32 error 5`).

  Checks (identical semantics to .githooks/pre-commit):
    [1/3] Syntax check (blocking — aborts commit on failure)
    [2/3] Fast unit tests, no Taichi JIT (blocking)
    [3/3] Ruff + physics validation (non-fatal — warns, commit proceeds)

  Native git works regardless of MSYS2 state; only the bash pre-commit hook
  needs bash. To use this instead of the bash hook:

    1. As a manual check before commit:
         pwsh -File scripts/pre-commit.ps1
       then: git -c core.hooksPath=/dev/null commit -m "..."
       (the -c flag bypasses the bash hook for this single commit)

    2. Or make it the default hook (per-repo, overrides bash hook):
         # Wrap as a .cmd that git can exec (git looks for file named 'pre-commit')
         $hookDir = ".githooks/win"
         New-Item -ItemType Directory -Force -Path $hookDir | Out-Null
         @"
         @echo off
         pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\..\scripts\pre-commit.ps1" %*
         "@ | Set-Content -Path "$hookDir/pre-commit.cmd" -Encoding ASCII
         # git can't exec .cmd named 'pre-commit' directly; the cleanest is:
         git config core.hooksPath scripts   # then rename... (see note below)

  NOTE on automatic invocation: git runs `<hooksPath>/pre-commit` (no extension)
  via CreateProcess. A bash-less hook must be a real .exe or routed through a
  wrapper git can find. The simplest reliable path is the manual workflow above
  (run this script, then `git -c core.hooksPath=/dev/null commit`). The bash hook
  stays as the automatic default for healthy-MSYS2 / Linux / macOS users.

  Definitive fix for the MSYS2 breakage itself: REBOOT the Windows host (clears
  stale Cygwin shared-memory sections that non-admin cannot delete). After
  reboot, the bash hook works again automatically.
.PARAMETER SkipTests
  Skip the fast unit tests (step 2) — use only for trivial doc-only commits.
.EXAMPLE
  pwsh -File scripts/pre-commit.ps1
#>
[CmdletBinding()]
param(
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
Set-Location (git rev-parse --show-toplevel)
$repoRoot = (Get-Location).Path

# Python resolution (mirrors .githooks/pre-commit: venv-first, cross-platform).
# Resolve to ABSOLUTE path so background jobs (different cwd) can find it.
$py = $null
foreach ($candidate in @(".venv/Scripts/python.exe", ".venv/bin/python", ".venv_wsl/bin/python", "python")) {
    if (Test-Path $candidate) { $py = (Resolve-Path $candidate).Path; break }
}
if (-not $py) { $py = "python" }
Write-Host "Using Python: $py"

# ── [1/3] Syntax check (blocking) ────────────────────────────────────
Write-Host "=== [1/3] Syntax check (blocking) ==="
& $py scripts/check_syntax.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAIL: syntax check (exit $LASTEXITCODE) — commit aborted" -ForegroundColor Red
    exit 1
}

# ── [2/3] Fast unit tests (blocking) ──────────────────────────────────
if (-not $SkipTests) {
    Write-Host "=== [2/3] Fast unit tests (blocking) ==="
    & $py -m pytest tests/core/test_util.py `
        tests/core/test_config_validator.py tests/core/test_config_loader.py `
        tests/core/test_reference_data.py -q --tb=line
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: fast unit tests (exit $LASTEXITCODE) — commit aborted" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "=== [2/3] Fast unit tests SKIPPED (-SkipTests) ===" -ForegroundColor Yellow
}

# ── [3/3] Ruff + physics validation (non-fatal) ───────────────────────
Write-Host "=== [3/3] Ruff + physics validation (non-fatal) ==="
& $py -m ruff check src/ tests/ --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "  WARNING: ruff has warnings — clean before merge (make lint)" -ForegroundColor Yellow
}

# Physics validation: 300s timeout, non-fatal.
# Run inline with a process-based timeout (Start-Job loses $LASTEXITCODE).
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $py
$psi.Arguments = "scripts/validate_physics.py"
$psi.WorkingDirectory = $repoRoot
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$proc = [System.Diagnostics.Process]::Start($psi)
$exited = $proc.WaitForExit(300000)  # 300 s
if (-not $exited) {
    try { $proc.Kill() } catch {}
    Write-Host "  WARNING: physics validation timed out (300s) — commit proceeds" -ForegroundColor Yellow
} elseif ($proc.ExitCode -ne 0) {
    Write-Host "  WARNING: physics validation failed (exit $($proc.ExitCode)) — commit proceeds" -ForegroundColor Yellow
}
$proc.Dispose()

Write-Host "=== Pre-commit OK ===" -ForegroundColor Green
exit 0
