#!/usr/bin/env python3
"""Park 2010 temperature scanning — generate, validate, run, and compare.

Generates temperature-specific YAML configs from a template for systematic
Park 2010 pyrolysis validation at standard reference temperatures.

Usage:
    python run_park_temperature_scan.py                     # validate all configs (default)
    python run_park_temperature_scan.py --run                # validate + run simulations
    python run_park_temperature_scan.py --run --compare      # run + compare with reference
    python run_park_temperature_scan.py --compare            # compare existing sampling output
    python run_park_temperature_scan.py --quick              # smaller domain, shorter time
    python run_park_temperature_scan.py --temps 633,831,879  # specific temperatures only
    python run_park_temperature_scan.py --list               # list available temperatures

Post-simulation comparison (--compare):
    Reads global_integral sampling CSV files from the sampling output directory
    and compares final species yields against Park 2010 experimental reference
    data (digitized from published figures).

Simulation parameters per temperature:
    T ≤ 700 K (low):    end_time=60s,  vtk_interval=2s  — slow kinetics, need long sim
    T 700-800 K (mid):  end_time=30s,  vtk_interval=1s  — moderate kinetics
    T ≥ 800 K (high):   end_time=20s,  vtk_interval=1s  — fast kinetics
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2] / 'src'
BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(__file__).resolve().parents[2] / 'data'
TEMPLATE_PATH = BENCH_DIR / '06_park2010' / 'park_template.yaml'
GEN_DIR = BENCH_DIR / '06_park2010' / 'configs'

sys.path.insert(0, str(SRC_DIR))

# Park 2010 standard temperatures (K)
STANDARD_TEMPS = sorted([633, 683, 736, 783, 831, 879])


def sim_params(temp_k):
    """Return (end_time, vtk_interval) based on temperature."""
    if temp_k >= 800:
        return (20.0, 1.0)
    elif temp_k >= 700:
        return (30.0, 1.0)
    else:
        return (60.0, 2.0)


def quick_params(temp_k):
    """Return quick-mode (smaller domain, fewer steps) params."""
    if temp_k >= 800:
        return (10.0, 1.0)
    elif temp_k >= 700:
        return (15.0, 2.0)
    else:
        return (30.0, 5.0)


def generate_config(temp_k, template_path, out_dir, quick=False):
    """Generate a temperature-specific YAML config from the template.

    Replaces {TEMP} with the temperature value, {END_TIME} with sim duration,
    and {VTK_INTERVAL} with the vtk output interval.
    """
    end_time, vtk_interval = quick_params(temp_k) if quick else sim_params(temp_k)

    with open(template_path, 'r', encoding='utf8') as f:
        content = f.read()

    content = content.replace('{TEMP}', str(temp_k))
    content = content.replace('{END_TIME}', f'{end_time:.0f}')
    content = content.replace('{VTK_INTERVAL}', f'{vtk_interval:.0f}')

    # Update name
    # Update name via YAML to avoid f-string issues with template variable names
    # Use a single replace pass instead
    from ruamel.yaml import YAML
    yaml = YAML()
    config = yaml.load(content)
    config['basic']['name'] = f'Park_T{temp_k}_LBM'

    out_path = out_dir / f'config_T{temp_k}.yaml'
    with open(out_path, 'w', encoding='utf8') as f:
        yaml.dump(config, f)

    return out_path


def _run_lbm(cfg_path: str, check_only: bool = False, timeout=30):
    """Run lbm CLI command and capture output.

    Uses the 'lbm' command directly instead of 'python -m LBM.app',
    which doesn't process CLI arguments (no __main__ handler).
    """
    args = ['-c', str(cfg_path)]
    if check_only:
        args.append('-k')
    try:
        result = subprocess.run(
            ['lbm'] + args,
            capture_output=True, text=True, timeout=timeout,
            env={**os.environ, 'TI_LOG_LEVEL': 'warn'}
        )
        return result
    except FileNotFoundError:
        # Fallback: try via uv/sys.executable
        import sys as _sys
        result = subprocess.run(
            [_sys.executable, '-m', 'cli'] + args,
            capture_output=True, text=True, timeout=timeout,
            env={**os.environ, 'TI_LOG_LEVEL': 'warn'}
        )
        return result


def validate_config(cfg_path):
    """Run lbm --check-config on a generated config.

    Returns (ok: bool, output: str).
    """
    try:
        result = _run_lbm(str(cfg_path), check_only=True, timeout=30)
        ok = result.returncode == 0
        # Collect stdout/stderr, filter noise
        out_lines = []
        for line in (result.stdout + result.stderr).split('\n'):
            line = line.strip()
            if line and 'TI_LOG' not in line and 'Taichi' not in line:
                out_lines.append(line)
        output = '\n'.join(out_lines) if out_lines else '(no output)'
        return (ok, output)
    except subprocess.TimeoutExpired:
        return (False, 'TIMEOUT (30s)')
    except Exception as e:
        return (False, str(e))


def simulate_config(cfg_path, timeout=600):
    """Run a full simulation with the given config.

    Returns (ok: bool, elapsed: float, output: str).
    """
    t0 = time.time()
    try:
        result = _run_lbm(str(cfg_path), check_only=False, timeout=timeout)
        elapsed = time.time() - t0
        ok = result.returncode == 0
        return (ok, elapsed, result.stdout + result.stderr)
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        return (False, elapsed, 'TIMEOUT')
    except Exception as e:
        elapsed = time.time() - t0
        return (False, elapsed, str(e))


def parse_global_integral_csv(csv_path):
    """Parse a global_integral sampling CSV.

    Format:
        t (s), field_name
        1.0e-3, 1.234e-5
        ...

    Returns (first_t, first_v, last_t, last_v) or (None,)*4 if empty.
    Handles metadata lines starting with '#'.
    """
    first_t, first_v = None, None
    last_t, last_v = None, None
    try:
        with open(csv_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        t = float(parts[0].strip())
                        v = float(parts[1].strip())
                    except ValueError:
                        continue
                    if first_t is None:
                        first_t, first_v = t, v
                    last_t, last_v = t, v
    except FileNotFoundError:
        pass
    return first_t, first_v, last_t, last_v


def parse_outlet_flux_csv(csv_path):
    """Parse an outlet_flux sampling CSV and return the final cumulative value.

    Format:
        t (s), flux (kg/s), cumulative (kg)
        1.0e-3, 1.234e-6, 1.234e-9
        ...

    Returns (last_time, cumulative) or (None, None) if empty.
    Handles metadata lines starting with '#'.
    """
    last_t, cum = None, None
    try:
        with open(csv_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split(',')
                if len(parts) >= 3:
                    try:
                        last_t = float(parts[0].strip())
                        cum = float(parts[2].strip())
                    except ValueError:
                        continue
    except FileNotFoundError:
        pass
    return last_t, cum


def parse_all_yields(temp_k, run_dir):
    """Parse sampling output for a Park 2010 temperature run.

    Args:
        temp_k: temperature in K
        run_dir: Path to the run output directory

    Returns dict with:
        'char_mf': char total mass / initial wood mass, or None
        'tar_mf': tar total mass / initial wood mass, or None
        'gas_mf': syngas total mass / initial wood mass, or None
        'char_mass': raw char total mass (kg)
        'wood_mass': raw wood total mass (kg), initial value
        'tar_mass': raw tar total mass (kg, in-domain + outlet cumulative)
        'gas_mass': raw syngas total mass (kg, in-domain + outlet cumulative)
        'time': final simulation time (s)
    """
    # Sampling output directory structure:
    # run_dir / sampling / {species}_global_integral.csv
    sampling_dir = run_dir / 'sampling'
    if not sampling_dir.exists():
        return None

    result = {'temp_k': temp_k}
    mass_fields = {}

    # dz: out-of-plane cell depth. global_integral CSV stores ΣS·dx² (per
    # meter depth); multiply by dz (m) to get kg. 2D runs have nz=1, dz=dx.
    dz = 1e-3  # default; overridden from CSV header when possible

    # Parse each species global_integral
    # NOTE: field 'wood.S' is persisted as 'wood_S_global_integral.csv'
    # (dot in field name replaced with underscore by sampling output).
    for species_name in ['wood', 'char', 'tar', 'syngas', 'intermediate']:
        csv_path = sampling_dir / f'{species_name}_S_global_integral.csv'
        first_t, first_v, last_t, last_v = parse_global_integral_csv(csv_path)
        if last_v is not None:
            mass_fields[species_name] = last_v
            result[f'{species_name}_mass'] = last_v * dz
            if first_v is not None:
                mass_fields[f'{species_name}_init'] = first_v
            result['time'] = last_t

    # Fluid species also leave through the outlet; add cumulative flux (kg).
    for species_name in ['tar', 'syngas']:
        csv_path = sampling_dir / f'{species_name}_S_outlet_flux.csv'
        _, cum = parse_outlet_flux_csv(csv_path)
        if cum is not None:
            result[f'{species_name}_mass'] = result.get(f'{species_name}_mass', 0.0) + cum
            mass_fields[f'{species_name}_total'] = (
                mass_fields.get(species_name, 0.0) * dz + cum
            )

    # Convert masses to yields (mass fraction of INITIAL wood, taken from the
    # t=0 sampling row, NOT the final remaining wood). All masses in kg.
    initial_wood = mass_fields.get('wood_init')
    if initial_wood is not None and initial_wood > 0:
        initial_wood_mass = initial_wood * dz
        for species in ['char', 'tar', 'syngas', 'intermediate']:
            mf = result.get(f'{species}_mass')
            if mf is not None:
                result[f'{species}_mf'] = mf / initial_wood_mass
        # Gas yield = total syngas / initial wood
        if 'syngas_mass' in result:
            result['gas_mf'] = result['syngas_mass'] / initial_wood_mass
        result['wood_remaining'] = result.get('wood_mass', 0.0)

    return result if ('char_mf' in result or 'tar_mf' in result or 'gas_mf' in result) else None


def compare_with_reference(yields_by_temp):
    """Compare parsed simulation yields against reference data.

    Args:
        yields_by_temp: dict mapping temp_k -> parsed yield dict

    Returns list of comparison dicts for table formatting.
    """
    sys.path.insert(0, str(DATA_DIR))
    from reference import load_park2010_yields

    ref = load_park2010_yields()
    comparisons = []

    for temp_k in sorted(yields_by_temp.keys()):
        if temp_k not in ref:
            continue
        y = yields_by_temp[temp_k]
        r = ref[temp_k]
        comparisons.append({
            'temp_k': temp_k,
            'char_ref': r['char_mf'],
            'char_sim': y.get('char_mf', float('nan')),
            'char_err': y.get('char_mf', 0) - r['char_mf'],
            'tar_ref': r['tar_mf'],
            'tar_sim': y.get('tar_mf', float('nan')),
            'tar_err': y.get('tar_mf', 0) - r['tar_mf'],
            'gas_ref': r['gas_mf'],
            'gas_sim': y.get('gas_mf', float('nan')),
            'gas_err': y.get('gas_mf', 0) - r['gas_mf'],
        })

    return comparisons


def print_comparison_table(comparisons):
    """Format and print yield comparison table."""
    lines = []
    lines.append("")
    lines.append("=" * 76)
    lines.append("YIELD COMPARISON vs PARK 2010 EXPERIMENTAL DATA")
    lines.append("=" * 76)
    lines.append(
        f"{'T(K)':>6s} | "
        f"{'Char_ref':>8s} {'Char_sim':>8s} {'Δ':>8s} | "
        f"{'Tar_ref':>8s} {'Tar_sim':>8s} {'Δ':>8s} | "
        f"{'Gas_ref':>8s} {'Gas_sim':>8s} {'Δ':>8s}"
    )
    lines.append("-" * 76)

    for c in comparisons:
        lines.append(
            f"{c['temp_k']:>6d} | "
            f"{c['char_ref']:>8.3f} {c['char_sim']:>8.3f} {c['char_err']:+8.4f} | "
            f"{c['tar_ref']:>8.3f} {c['tar_sim']:>8.3f} {c['tar_err']:+8.4f} | "
            f"{c['gas_ref']:>8.3f} {c['gas_sim']:>8.3f} {c['gas_err']:+8.4f}"
        )

    n = len(comparisons)
    if n > 0:
        char_rmse = (sum(c['char_err']**2 for c in comparisons) / n) ** 0.5
        tar_rmse = (sum(c['tar_err']**2 for c in comparisons) / n) ** 0.5
        gas_rmse = (sum(c['gas_err']**2 for c in comparisons) / n) ** 0.5
        lines.append("-" * 76)
        lines.append(
            f"{'RMSE':>6s} | "
            f"{'':>8s} {'':>8s} {char_rmse:>8.4f} | "
            f"{'':>8s} {'':>8s} {tar_rmse:>8.4f} | "
            f"{'':>8s} {'':>8s} {gas_rmse:>8.4f}"
        )
    lines.append("=" * 76)
    lines.append("Reference: Park, Atreya & Baum (2010), Combustion and Flame 157, 481-494")
    lines.append("Reference values digitized from published figures (estimated ±0.02)")
    lines.append("")

    print('\n'.join(lines))
    return comparisons


def main():
    parser = argparse.ArgumentParser(
        description='Park 2010 Temperature Scan',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--temps', '-t', type=str, default=None,
                        help=f'Comma-separated temperatures (default: all {STANDARD_TEMPS})')
    parser.add_argument('--run', '-r', action='store_true',
                        help='Run simulations after generating configs')
    parser.add_argument('--quick', '-q', action='store_true',
                        help='Use smaller domain and shorter simulation time')
    parser.add_argument('--list', '-l', action='store_true',
                        help='List available temperatures and exit')
    parser.add_argument('--timeout', type=int, default=600,
                        help='Per-simulation timeout (seconds)')
    parser.add_argument('--compare', '-c', action='store_true',
                        help='Compare simulation yields against Park 2010 reference data')
    args = parser.parse_args()

    if args.list:
        print("Park 2010 temperature scan — standard temperatures (K):")
        print("-" * 50)
        for t in STANDARD_TEMPS:
            end, _ = sim_params(t)
            label = 'fast' if t >= 800 else ('moderate' if t >= 700 else 'slow')
            print(f"  T{t:>3d} K  — {label:10s} kinetics  — {end:.0f}s simulation")
        print()
        print("Config template:", TEMPLATE_PATH)
        return 0

    # Select temperatures
    if args.temps:
        temps = sorted([int(x.strip()) for x in args.temps.split(',')])
    else:
        temps = STANDARD_TEMPS

    print("=" * 60)
    print(f"Park 2010 Temperature Scan — {len(temps)} configs")
    print(f"Mode: {'QUICK' if args.quick else 'FULL'}")
    print(f"Temperatures: {temps}")
    print(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
    print("=" * 60)

    # Verify template exists
    if not TEMPLATE_PATH.exists():
        print(f"ERROR: template not found: {TEMPLATE_PATH}")
        return 1

    # Clean output directory
    if GEN_DIR.exists():
        shutil.rmtree(GEN_DIR)
    GEN_DIR.mkdir(parents=True)

    # Generate and validate each config
    results = []
    for temp_k in temps:
        print(f"\n[{temp_k:>3d}K] Generating config...", end=' ', flush=True)
        cfg_path = generate_config(temp_k, TEMPLATE_PATH, GEN_DIR, quick=args.quick)
        print(f"{cfg_path.name}", end=' ', flush=True)

        print("Validating...", end=' ', flush=True)
        ok, output = validate_config(cfg_path)
        if ok:
            print("✓ PASS")
        else:
            print("✗ FAIL")
            print(f"  Output:\n{output}")

        results.append({
            'temp': temp_k,
            'config': cfg_path,
            'valid': ok,
            'validation_output': output,
        })

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("-" * 60)
    passed = sum(1 for r in results if r['valid'])
    failed = sum(1 for r in results if r['valid'] is False)
    print(f"  Passed: {passed}/{len(results)}  Failed: {failed}")
    print(f"  Configs: {GEN_DIR}/")

    # Run simulations if requested
    if args.run:
        print("\n" + "=" * 60)
        print("SIMULATIONS")
        print("-" * 60)
        for r in results:
            if not r['valid']:
                print(f"  [{r['temp']:>3d}K] SKIP (invalid config)")
                r['sim_ok'] = None
                r['sim_elapsed'] = 0
                continue
            print(f"  [{r['temp']:>3d}K] Running...", end=' ', flush=True)
            sim_ok, sim_elapsed, sim_out = simulate_config(r['config'], timeout=args.timeout)
            r['sim_ok'] = sim_ok
            r['sim_elapsed'] = sim_elapsed
            if sim_ok:
                print(f"OK [{sim_elapsed:.1f}s]")
            else:
                print(f"FAIL [{sim_elapsed:.1f}s]")
                # Print last 3 lines of output
                lines = sim_out.strip().split('\n')
                for line in lines[-3:]:
                    print(f"    {line.strip()}")

        # Simulation summary
        print("\n" + "-" * 60)
        sim_done = sum(1 for r in results if r.get('sim_ok') is True)
        sim_fail = sum(1 for r in results if r.get('sim_ok') is False)
        sim_skip = sum(1 for r in results if r.get('sim_ok') is None)
        print(f"  OK: {sim_done}  FAIL: {sim_fail}  SKIP: {sim_skip}")
        sim_total = sum(r.get('sim_elapsed', 0) for r in results if r.get('sim_elapsed'))
        print(f"  Total wall time: {sim_total:.0f}s")

    # Compare with reference data
    if args.compare:
        print("\n" + "=" * 60)
        print("POST-SIMULATION COMPARISON")
        print("-" * 60)
        yields_by_temp = {}
        for r in results:
            temp_k = r['temp']
            run_dir = Path.cwd()
            parsed = parse_all_yields(temp_k, run_dir)
            if parsed:
                yields_by_temp[temp_k] = parsed
                print(f"  [{temp_k:>3d}K] wood_remaining={parsed.get('wood_mass', 'N/A'):.6e} kg"
                      f"  char_yield={parsed.get('char_mf', 'N/A')}"
                      f"  tar_yield={parsed.get('tar_mf', 'N/A')}"
                      f"  gas_yield={parsed.get('gas_mf', 'N/A')}")
            else:
                print(f"  [{temp_k:>3d}K] No sampling CSV found (run simulation first)")

        if yields_by_temp:
            comparisons = compare_with_reference(yields_by_temp)
            print_comparison_table(comparisons)
        else:
            print("  No yield data to compare. Use --run --compare to run and compare.")

    print("\nDone.")
    return 0 if all(r['valid'] for r in results) else 1


if __name__ == '__main__':
    sys.exit(main())
