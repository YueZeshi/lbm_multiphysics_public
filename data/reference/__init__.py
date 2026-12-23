#!/usr/bin/env python3
"""Reference data for LBM pyrolysis validation.

Provides experimental reference yields from published literature
for comparison with simulation results.

Currently supported:
  - Park 2010: Park, Atreya & Baum (2010), Combustion and Flame
    25.4 mm maple wood spheres, 638-879 K furnace temperature.
  - park_macro_tga: same experiment's full mass-drop / temperature series plus
    porousGasificationFoam (OpenFOAM 8) 3D and axisymmetric results at six
    furnace temperatures, distilled to anchors + time series under
    park_macro_tga/ (regenerate with scripts/cases/import_park_macro_tga_benchmark.py).
"""

import csv
from pathlib import Path
from typing import Optional

REFERENCE_DIR = Path(__file__).resolve().parent


def load_park2010_yields() -> dict[int, dict[str, float]]:
    """Load Park 2010 experimental yield reference data.

    Returns dict mapping temperature (int K) -> {
        'char_mf': float,   # char mass fraction
        'tar_mf': float,    # tar mass fraction
        'gas_mf': float,    # gas mass fraction
        'source': str,      # citation note
    }
    """
    csv_path = REFERENCE_DIR / 'park2010_yields.csv'
    data = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            temp_k = int(row['temp_k'])
            data[temp_k] = {
                'char_mf': float(row['char_mf']),
                'tar_mf': float(row['tar_mf']),
                'gas_mf': float(row['gas_mf']),
                'source': row['source'],
            }
    return data


def load_park_macro_tga_anchors(
    level_k: Optional[int] = None,
    source: Optional[str] = None,
) -> dict[tuple[int, str], dict[str, object]]:
    """Load the six-temperature macro-TGA anchor table (experiment / of3d / ofax).

    Returns dict mapping (furnace temperature K, source) -> {column: value},
    where numeric cells are float and blank cells (that source has no such
    column, or the criterion is never crossed inside its record window) are
    None. Filters: level_k / source narrow the returned keys.

    Criterion definitions live in the CSV header and in
    scripts/cases/of_macro_tga_anchors.py (te_* = first linearly interpolated
    crossing); LBM analyzers' te conventions map onto te_wood_010
    (analyze_macro_sep), te_char_090 (analyze_park_open) and te_Ys_090
    (analyze_{macro_tga_timeline,_zuk_macro_tga}).

    Raises:
        FileNotFoundError: if the distilled dataset is absent (regenerate it
            with scripts/cases/import_park_macro_tga_benchmark.py).
    """
    csv_path = REFERENCE_DIR / 'park_macro_tga' / 'anchors.csv'
    if not csv_path.exists():
        raise FileNotFoundError(
            f'{csv_path} missing - regenerate with '
            f'scripts/cases/import_park_macro_tga_benchmark.py')
    anchors: dict[tuple[int, str], dict[str, object]] = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = csv.DictReader(line for line in f if not line.startswith('#'))
        for row in rows:
            key = (int(row['level_K']), row['source'])
            anchors[key] = {
                col: (float(val) if val not in (None, '') else None)
                for col, val in row.items()
                if col not in ('level_K', 'source')
            }
    if level_k is not None:
        anchors = {k: v for k, v in anchors.items() if k[0] == level_k}
    if source is not None:
        anchors = {k: v for k, v in anchors.items() if k[1] == source}
    return anchors


def list_datasets() -> dict[str, list[int]]:
    """List available reference datasets and their temperatures.

    Returns dict: dataset_name -> [temperatures_k]
    """
    return {
        'park2010': sorted(load_park2010_yields().keys()),
        'park_macro_tga': sorted({k[0] for k in load_park_macro_tga_anchors()}),
    }


def compare_to_reference(
    sim_results: dict[int, dict[str, float]],
    dataset: str = 'park2010',
) -> list[dict]:
    """Compare simulation results to reference data.

    Args:
        sim_results: dict mapping temp_k -> {'char_mf', 'tar_mf', 'gas_mf'}
        dataset: reference dataset name (default: 'park2010')

    Returns:
        List of comparison dicts:
            temp_k, char_ref, char_sim, char_err,
            tar_ref, tar_sim, tar_err,
            gas_ref, gas_sim, gas_err
            where *_err is absolute difference (sim - ref).
    """
    if dataset == 'park2010':
        ref = load_park2010_yields()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    comparisons = []
    for temp_k in sorted(sim_results.keys()):
        if temp_k not in ref:
            continue
        r = ref[temp_k]
        s = sim_results[temp_k]
        comparisons.append({
            'temp_k': temp_k,
            'char_ref': r['char_mf'],
            'char_sim': s.get('char_mf', float('nan')),
            'char_err': s.get('char_mf', 0) - r['char_mf'],
            'tar_ref': r['tar_mf'],
            'tar_sim': s.get('tar_mf', float('nan')),
            'tar_err': s.get('tar_mf', 0) - r['tar_mf'],
            'gas_ref': r['gas_mf'],
            'gas_sim': s.get('gas_mf', float('nan')),
            'gas_err': s.get('gas_mf', 0) - r['gas_mf'],
        })
    return comparisons


def print_comparison_table(comparisons: list[dict]) -> str:
    """Format comparison results as a readable table.

    Returns the formatted string.
    """
    lines = []
    lines.append("Yield Comparison vs Reference Data")
    lines.append("=" * 72)
    lines.append(
        f"{'T(K)':>6s} | "
        f"{'Char_ref':>8s} {'Char_sim':>8s} {'Δ':>8s} | "
        f"{'Tar_ref':>8s} {'Tar_sim':>8s} {'Δ':>8s} | "
        f"{'Gas_ref':>8s} {'Gas_sim':>8s} {'Δ':>8s}"
    )
    lines.append("-" * 72)

    for c in comparisons:
        lines.append(
            f"{c['temp_k']:>6d} | "
            f"{c['char_ref']:>8.3f} {c['char_sim']:>8.3f} {c['char_err']:+8.4f} | "
            f"{c['tar_ref']:>8.3f} {c['tar_sim']:>8.3f} {c['tar_err']:+8.4f} | "
            f"{c['gas_ref']:>8.3f} {c['gas_sim']:>8.3f} {c['gas_err']:+8.4f}"
        )

    # RMSE
    n = len(comparisons)
    if n > 0:
        char_rmse = (sum(c['char_err']**2 for c in comparisons) / n) ** 0.5
        tar_rmse = (sum(c['tar_err']**2 for c in comparisons) / n) ** 0.5
        gas_rmse = (sum(c['gas_err']**2 for c in comparisons) / n) ** 0.5
        lines.append("-" * 72)
        lines.append(
            f"{'RMSE':>6s} | "
            f"{'':>8s} {'':>8s} {char_rmse:>8.4f} | "
            f"{'':>8s} {'':>8s} {tar_rmse:>8.4f} | "
            f"{'':>8s} {'':>8s} {gas_rmse:>8.4f}"
        )
        lines.append("=" * 72)
        lines.append(f"Reference: Park, Atreya & Baum (2010), Combustion and Flame 157, 481-494")
        lines.append(f"Data source: digitized from figures")

    return '\n'.join(lines)


if __name__ == '__main__':
    # Self-test
    ref = load_park2010_yields()
    print(f"Park 2010 reference: {len(ref)} temperatures")
    print(f"  Temperatures: {sorted(ref.keys())}")
    print(f"  Sample (633K): char={ref[633]['char_mf']:.3f}, "
          f"tar={ref[633]['tar_mf']:.3f}, gas={ref[633]['gas_mf']:.3f}")
    print()
    print(list_datasets())
