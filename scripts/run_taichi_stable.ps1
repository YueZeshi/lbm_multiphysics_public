$ErrorActionPreference = 'Stop'

# Keep uv and Taichi state inside this checkout. The global user cache is
# permission-broken on this machine and the shared Taichi cache races under JIT.
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot '..\.uv-cache'
$env:TI_SKIP_VERSION_CHECK = '1'
$env:TI_CPU_MULTI_THREAD = '0'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $PSScriptRoot '..\src'

if ($args.Count -eq 0) {
    throw 'Usage: .\scripts\run_taichi_stable.ps1 <python arguments>'
}

uv run --active --no-project python @args
exit $LASTEXITCODE
