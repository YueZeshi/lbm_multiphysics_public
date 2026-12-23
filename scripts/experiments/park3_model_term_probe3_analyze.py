"""Analyse the phase-3 879 K probe legs (band support extended into the particle).

Role:
    Compare ``deepcell`` / ``deepsolid`` (2026-10-29 phase 3) against the two
    2026-10-28/29 references (``base`` = shell+cell, ``solid`` = shell+solid) and
    against OpenFOAM at 20/50/100 s.  The question is directional: with the SAME
    absorbed total, does letting the power penetrate the particle close the
    residual (OF: core hot, surface cooler, conversion 39 % at 100 s) or reverse
    it?  ``shell+solid`` overshot to 1.4 % conversion, so the expected answer is
    "between", and the table has to say where.
Callers:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_probe3_analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / 'runs/park3_modelterm_probe_2026-10-28'
P2 = ROOT / 'runs/park3_modelterm_probe2_2026-10-29'
P3 = ROOT / 'runs/park3_modelterm_probe3_2026-10-29'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe3_2026-10-29'
OF_DIR = ROOT / 'data/reference/park_macro_tga/879K/ofax'
TIMES = (20.0, 50.0, 100.0)
LEGS = (
    ('base', P1, 'shell support + cell split (2026-10-28 reference)'),
    ('solid', P2, 'shell support + solid split (2026-10-29 phase 2)'),
    ('deepcell', P3, 'particle support + cell split (phase 3)'),
    ('deepsolid', P3, 'particle support + solid split (phase 3)'),
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from park3_model_term_probe_common import load_leg, of_reference  # noqa: E402


def row_at(leg: dict, t_target: float) -> dict:
    return min(leg['rows'], key=lambda r: abs(r['t'] - t_target))


def of_at(of: dict, t_target: float) -> dict:
    probe = min(of['probes'], key=lambda r: abs(r[0] - t_target))
    mass = min(of['mass_ratio'], key=lambda r: abs(r[0] - t_target))
    return {'Ts_centre': probe[4], 'Ts_mid': probe[5], 'Ts_surface': probe[6],
            'mass_ratio': mass[1]}


def main() -> int:
    legs = {tag: load_leg(root, tag) for tag, root, _ in LEGS}
    missing = [tag for tag, leg in legs.items() if leg['status'] != 'ok']
    if missing:
        raise SystemExit(f'NO TEETH: legs not finished: {missing}')
    of = of_reference(OF_DIR)
    result = {'legs': {tag: {'purpose': purpose, 'status': legs[tag]['status'],
                             'n_snapshots': legs[tag].get('n_snapshots', 0),
                             'mass_initial_kg': legs[tag].get('mass_initial_kg'),
                             'rows': legs[tag].get('rows', [])}
                       for tag, _root, purpose in LEGS},
              'of_reference': of,
              'checkpoints': {}}
    for t in TIMES:
        entry = {'of': of_at(of, t), 'legs': {}}
        for tag in legs:
            r = row_at(legs[tag], t)
            entry['legs'][tag] = {'t': r['t'], 'power_rad_W': r['power_rad_W'],
                                  'cum_absorbed_J': r['cum_absorbed_J'],
                                  'mass_ratio': r['mass_ratio'],
                                  'Ts_centre': r['probe_K']['centre'],
                                  'Ts_mid': r['probe_K']['mid'],
                                  'Ts_surface': r['probe_K']['surface'],
                                  'ts_max_solid': r['ts_max_solid']}
        result['checkpoints'][f'{t:g}'] = entry
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'probe3_analysis.json').write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')

    print('t    leg        m/m0   Ts_c    Ts_m    Ts_s   P_rad    E_cum')
    for t in TIMES:
        entry = result['checkpoints'][f'{t:g}']
        o = entry['of']
        print(f"{t:5.0f} OF         {o['mass_ratio']:.4f} {o['Ts_centre']:7.1f} "
              f"{o['Ts_mid']:7.1f} {o['Ts_surface']:7.1f}      -        -")
        for tag in legs:
            r = entry['legs'][tag]
            print(f"{t:5.0f} {tag:<10} {r['mass_ratio']:.4f} {r['Ts_centre']:7.1f} "
                  f"{r['Ts_mid']:7.1f} {r['Ts_surface']:7.1f} "
                  f"{r['power_rad_W']:7.3f} {r['cum_absorbed_J']:8.1f}")
    tail = result['checkpoints']['100']
    print('\ndelta vs OF at 100 s (positive = LBM above OF):')
    for tag in legs:
        r = tail['legs'][tag]
        o = tail['of']
        print(f"  {tag:<10} dTs_c={r['Ts_centre']-o['Ts_centre']:+7.1f} "
              f"dTs_m={r['Ts_mid']-o['Ts_mid']:+7.1f} "
              f"dTs_s={r['Ts_surface']-o['Ts_surface']:+7.1f} "
              f"dm={r['mass_ratio']-o['mass_ratio']:+.4f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
