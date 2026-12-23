#!/usr/bin/env python3
"""Run 2D LBM benchmarks in CPU mode (works on Windows/WSL/Linux).

Usage:
    python run_2d_benchmarks.py                    # all cases, default SPLIT
    python run_2d_benchmarks.py --quick             # fast iteration (quick configs)
    python run_2d_benchmarks.py --streaming evenodd # compare streaming models
    python run_2d_benchmarks.py --save              # append to results CSV
    python run_2d_benchmarks.py --list              # list available cases

This is the EXPERIMENT workhorse — run it to validate correctness and
track MLUPS performance over time.
"""
import argparse
import csv
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2] / 'src'
BENCH_DIR = Path(__file__).parent.resolve()
RESULTS_CSV = BENCH_DIR / 'benchmark_results.csv'

sys.path.insert(0, str(SRC_DIR))

CASES = [
    # (display_name, rel_config_path, short_name)
    ('Poiseuille BGK',     '01_poiseuille/config_bgk.yaml',     'poiseuille_bgk'),
    ('Poiseuille MRT',     '01_poiseuille/config_mrt.yaml',     'poiseuille_mrt'),
    ('Lid-driven BGK',     '02_lid_driven_cavity/config_bgk.yaml','cavity_bgk'),
    ('Lid-driven MRT',     '02_lid_driven_cavity/config_mrt.yaml','cavity_mrt'),
    ('Thermal Channel',    '03_thermal_channel/config.yaml',     'thermal'),
    ('Porous Flow',        '04_porous_flow/config.yaml',         'porous'),
    ('Pyrolysis',          '05_pyrolysis/config.yaml',           'pyrolysis'),
]


def _to_quick_path(rel_path):
    """Convert a full config path to its _quick variant.

    Examples:
      '01_poiseuille/config_bgk.yaml'  -> '01_poiseuille/config_bgk_quick.yaml'
      '01_poiseuille/config_mrt.yaml'   -> '01_poiseuille/config_mrt_quick.yaml'
      '03_thermal_channel/config.yaml'  -> '03_thermal_channel/config_quick.yaml'
    """
    p = rel_path.rsplit('.', 1)
    return p[0] + '_quick.' + p[1] if len(p) == 2 else rel_path


def estimate_grid_size(config):
    """Return total grid cells (nx*ny) from config.
    Supports both flat (basic.X, basic.Y, basic.dx) and
    structured (spaceControl.geometry, spaceControl.DX) formats.
    """
    basic = config.get('basic', {})
    sc = config.get('spaceControl', {})

    # Try flat format first
    X = basic.get('X', None)
    Y = basic.get('Y', None)
    dx = basic.get('dx', None)

    # Fallback to spaceControl format
    if X is None:
        geom = sc.get('geometry', [1.0, 1.0])
        X = geom[0] if len(geom) > 0 else 1.0
        Y = geom[1] if len(geom) > 1 else 1.0
    if dx is None:
        dx = sc.get('DX', basic.get('dx', 1.0))

    nx, ny = max(1, int(float(X) / float(dx))), max(1, int(float(Y) / float(dx)))
    return nx * ny


def estimate_total_steps(config):
    """Return total simulation steps from config.
    Supports both flat (basic.max_time, basic.dt) and
    structured (timeControl.endTime, timeControl.DT) formats.
    """
    basic = config.get('basic', {})
    tc = config.get('timeControl', {})

    max_time = basic.get('max_time', tc.get('endTime', 1.0))
    dt = basic.get('dt', tc.get('DT', 1.0))
    return int(float(max_time) / float(dt)) if float(dt) > 0 else 1


def parse_mlups_from_log(log_lines):
    """Try to extract MLUPS from app.py log output."""
    for line in log_lines:
        if 'MLUPS' in line:
            # "Execution time:12.34 s , Collapsed time:..., MLUPS = 123.45"
            import re
            m = re.search(r'MLUPS\s*=\s*([\d.]+)', line)
            if m:
                return float(m.group(1))
    return None


def run_case(name, rel_path, short_name, streaming='split', timeout=600):
    """Run one benchmark case.

    Parameters
    ----------
    name : str — display name
    rel_path : str — relative path to YAML config
    short_name : str — log-friendly slug
    streaming : str — 'split' or 'evenodd'
    timeout : int — max wall-clock seconds

    Returns
    -------
    dict with keys: name, status, elapsed, vtk_count, mlups, grid, steps, error
    """
    import io
    import logging

    from ruamel.yaml import YAML

    cfg_path = BENCH_DIR / rel_path
    if not cfg_path.exists():
        return {
            'name': name, 'status': 'SKIP', 'elapsed': 0, 'vtk_count': 0,
            'mlups': None, 'grid': 0, 'steps': 0,
            'streaming': streaming, 'error': f'config not found: {cfg_path}',
        }

    # Clean old vtk
    vtk_dir = cfg_path.parent / 'vtk'
    if vtk_dir.exists():
        shutil.rmtree(vtk_dir)

    # Setup logger that captures to string
    log_capture = io.StringIO()
    logger = logging.getLogger(f"LBM_{short_name}")
    logger.setLevel(logging.WARNING)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.WARNING)
    logger.addHandler(handler)

    # Also log to stdout for live feedback
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.WARNING)
    logger.addHandler(stdout_handler)

    # Load config
    yaml = YAML()
    with open(cfg_path, 'r', encoding='utf8') as f:
        config = yaml.load(f)

    # Force CPU mode for reproducible benchmarks across devices
    config['basic']['arch'] = 'cpu'
    config['basic']['streaming'] = streaming

    grid = estimate_grid_size(config)
    steps = estimate_total_steps(config)

    from LBM.app import application
    print(f"  [{short_name:18s}] streaming={streaming:8s} grid={grid:6d} steps={steps:8d} ...", end=' ', flush=True)
    t0 = time.time()
    try:
        application(config, logger)
        elapsed = time.time() - t0
        vtk_files = list((cfg_path.parent / 'vtk').glob('*.vt*')) if (cfg_path.parent / 'vtk').exists() else []
        log_text = log_capture.getvalue()
        mlups = parse_mlups_from_log(log_text.split('\n'))
        # Fallback: estimate MLUPS from grid*steps/elapsed
        if mlups is None and elapsed > 0:
            mlups = (grid * steps) / elapsed / 1e6
        status = 'OK'
        print(f"OK [{elapsed:.1f}s] vtk:{len(vtk_files)} mlups:{mlups:.1f}")
        return {
            'name': name, 'status': status, 'elapsed': elapsed,
            'vtk_count': len(vtk_files), 'mlups': round(mlups, 2) if mlups else None,
            'grid': grid, 'steps': steps, 'streaming': streaming, 'error': None,
        }
    except Exception as e:
        elapsed = time.time() - t0
        print(f"FAIL [{elapsed:.1f}s] {e}")
        return {
            'name': name, 'status': 'FAIL', 'elapsed': elapsed,
            'vtk_count': 0, 'mlups': None,
            'grid': grid, 'steps': steps, 'streaming': streaming,
            'error': str(e),
        }


def save_results(results, csv_path):
    """Append results to CSV file."""
    fieldnames = ['timestamp', 'name', 'short_name', 'status', 'streaming',
                  'elapsed', 'mlups', 'grid', 'steps', 'vtk_count', 'error']
    timestamp = datetime.now().isoformat(timespec='seconds')
    is_new = not csv_path.exists()

    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        for r in results:
            row = {k: r.get(k, '') for k in fieldnames}
            row['timestamp'] = timestamp
            # Derive short_name from name
            for _, _, sn in CASES:
                if sn in r.get('name', '') or r.get('name', '').startswith(sn.replace('_', ' ').title()):
                    row['short_name'] = sn
                    break
            writer.writerow(row)

    print(f"  Results saved to {csv_path}")


def print_summary(results):
    """Pretty-print summary table."""
    print()
    print("=" * 72)
    print("BENCHMARK SUMMARY")
    print("-" * 72)
    ok = sum(1 for r in results if r['status'] == 'OK')
    fail = sum(1 for r in results if r['status'] == 'FAIL')
    skip = sum(1 for r in results if r['status'] == 'SKIP')
    print(f"  Passed: {ok}/{len(results)}  Failed: {fail}  Skipped: {skip}")
    print("-" * 72)
    print(f"{'Status':8s} {'Name':22s} {'Streaming':10s} {'Time':8s} {'MLUPS':10s} {'Grid':8s} {'VTK':6s}")
    print("-" * 72)
    for r in results:
        marker = {'OK': '  ✓', 'FAIL': '  ✗', 'SKIP': '  -', None: '  ?'}
        status_str = marker.get(r['status'], '  ?')
        mlups_str = f"{r['mlups']:.1f}" if r['mlups'] else '—'
        error_suffix = f"  {r['error']}" if r.get('error') else ''
        print(f"{status_str:8s} {r['name']:22s} {r.get('streaming','?'):10s} "
              f"{r['elapsed']:6.1f}s {mlups_str:10s} {r.get('grid',0):8d} "
              f"{r.get('vtk_count',0):4d}{error_suffix}")


def list_cases():
    """List available benchmark cases with config paths."""
    print("Available benchmark cases:")
    print("-" * 60)
    for i, (name, rel_path, short_name) in enumerate(CASES, 1):
        cfg_path = BENCH_DIR / rel_path
        exists = "✓" if cfg_path.exists() else "✗ MISSING"
        print(f"  [{i}] {name:25s}  {short_name:20s}  {exists}")
    print()
    print("Usage: python run_2d_benchmarks.py [--cases 1,3,5] [--streaming evenodd] [--quick]")


def main():
    parser = argparse.ArgumentParser(
        description='LBM 2D Benchmark Suite (CPU)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_2d_benchmarks.py                          # all cases, SPLIT streaming
  python run_2d_benchmarks.py --quick                   # fast iteration (quick configs)
  python run_2d_benchmarks.py --streaming evenodd       # all cases, EVENODD streaming
  python run_2d_benchmarks.py --cases 1,3,5             # specific cases only
  python run_2d_benchmarks.py --save                    # save results to CSV
  python run_2d_benchmarks.py --list                    # list available cases
  python run_2d_benchmarks.py --quick --save            # quick + save baseline
  python run_2d_benchmarks.py --streaming evenodd --save  # both models + save
        """
    )
    parser.add_argument('--cases', '-c', type=str, default=None,
                        help='Comma-separated case numbers (e.g. 1,3,5)')
    parser.add_argument('--streaming', '-s', type=str, default='split',
                        choices=['split', 'evenodd'],
                        help='Streaming model (default: split)')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='Use _quick config variants for fast iteration')
    parser.add_argument('--save', action='store_true',
                        help='Append results to benchmark_results.csv')
    parser.add_argument('--list', action='store_true',
                        help='List available cases and exit')
    parser.add_argument('--timeout', '-t', type=int, default=600,
                        help='Per-case timeout in seconds')
    args = parser.parse_args()

    if args.list:
        list_cases()
        return 0

    # Filter cases
    if args.cases:
        indices = [int(x) for x in args.cases.split(',')]
        selected = [CASES[i-1] for i in indices if 1 <= i <= len(CASES)]
    else:
        selected = CASES

    # Apply quick configs
    if args.quick:
        selected = [(name, _to_quick_path(rel), sn) for name, rel, sn in selected]

    print("=" * 72)
    print(f"LBM 2D Benchmark Suite — {len(selected)} cases")
    print(f"Streaming model: {args.streaming}")
    print(f"Config variant: {'quick' if args.quick else 'standard'}")
    print(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 72)

    results = []
    for name, rel_path, short_name in selected:
        r = run_case(name, rel_path, short_name,
                     streaming=args.streaming, timeout=args.timeout)
        results.append(r)

    print_summary(results)

    if args.save:
        save_results(results, RESULTS_CSV)

    return 0 if all(r['status'] == 'OK' for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
