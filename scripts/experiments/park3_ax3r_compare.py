"""Compare the three-reaction Park ax legs with the correct OF ax run.

Role:
    Read the sampled trajectories of ``configs/park3_ax3r_2026-10-28`` and emit
    characteristic times, conversion at fixed instants and a per-temperature
    figure against ``data/reference/park_macro_tga`` (OF ax snapshot the user
    ruled authoritative, plus the Park experiment).
Callers:
    Run after ``park3_ax3r_2026-10-28.py --run``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/park3_ax3r_2026-10-28'
REF = ROOT / 'data/reference/park_macro_tga'
OUT = ROOT / 'tests/docs/experiments/park3_ax3r_2026-10-28'
TEMPS = (879, 831, 783, 736, 688, 633)
LEVELS = (0.10, 0.25, 0.50, 0.75)


def table(path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        try:
            rows.append([float(v) for v in next(csv.reader([line]))])
        except ValueError:
            continue
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or len(data) < 2:
        raise SystemExit(f'Not a trajectory: {path}')
    return data


def lbm_series(temp):
    base = RUNS / f'T{temp}'
    wood = table(base / 'wood_S_global_integral.csv')
    inter = table(base / 'intermediate_S_global_integral.csv')
    char = table(base / 'char_S_global_integral.csv')
    mass = wood[:, 1] + inter[:, 1] + char[:, 1]
    out = {'t': wood[:, 0], 'X': 1.0 - mass / mass[0]}
    for key, name in (('Ts_center', 'TS_center_point'), ('Ts_eq_center', 'TS_eq_center_point'),
                      ('Ts_eq_mid', 'TS_eq_mid_point'), ('Ts_eq_surface', 'TS_eq_surface_point')):
        path = base / f'{name}.csv'
        if path.exists():
            probe = table(path)
            out[key] = probe[:, 1]
    return out


def of_series(temp):
    base = REF / f'{temp}K/ofax'
    mass = table(base / 'mass_yields.csv')
    probe = table(base / 'temperature_probes_1s.csv')
    return {'t': mass[:, 0], 'X': 1.0 - mass[:, 5], 'probe_t': probe[:, 0],
            'Ts_center': probe[:, 4], 'Ts_mid': probe[:, 5], 'Ts_surface': probe[:, 6]}


def exp_series(temp):
    base = REF / f'{temp}K/experiment'
    mass_path = base / f'massdrop_{temp}K_column.csv'
    out = {}
    if mass_path.exists():
        mass = table(mass_path)
        out['t'] = mass[:, 0]
        out['X'] = 1.0 - mass[:, 1]
    temp_path = base / 'temperature_park.csv'
    if temp_path.exists():
        probe = table(temp_path)
        out['probe_t'] = probe[:, 0]
        out['Ts_surface'] = probe[:, 1]
        out['Ts_center'] = probe[:, 2]
    return out


def crossing(t, x, level):
    hit = np.nonzero(x >= level)[0]
    if hit.size == 0:
        return float('nan')
    i = hit[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - x[i - 1]) / (x[i] - x[i - 1]) * (t[i] - t[i - 1]))


def at(t, y, tq):
    return float(np.interp(tq, t, y)) if t.size else float('nan')


def metrics(label, t, x, tqs):
    row = {'series': label, 't_end': float(t[-1]), 'X_end': 100.0 * float(x[-1])}
    for level in LEVELS:
        row[f'te{int(level * 100)}'] = crossing(t, x, level)
    for tq in tqs:
        row[f'X@{tq:g}'] = 100.0 * at(t, x, tq)
    return row


def main():
    global RUNS, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--temperatures', nargs='+', type=int, default=list(TEMPS))
    parser.add_argument('--runs', default=None,
                        help=f'runs directory (default {RUNS.relative_to(ROOT)})')
    parser.add_argument('--out', default=None,
                        help=f'output directory (default {OUT.relative_to(ROOT)})')
    args = parser.parse_args()
    RUNS = Path(args.runs) if args.runs else RUNS
    OUT = Path(args.out) if args.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for temp in args.temperatures:
        lbm = lbm_series(temp)
        of = of_series(temp)
        exp = exp_series(temp)
        tqs = (100.0, 200.0)
        r = metrics(f'LBM T{temp}', lbm['t'], lbm['X'], tqs)
        r['T'] = temp
        r['source'] = 'lbm_ax3r'
        rows.append(r)
        r = metrics(f'OF T{temp}', of['t'], of['X'], tqs)
        r['T'] = temp
        r['source'] = 'ofax_correct'
        rows.append(r)
        if 'X' in exp:
            r = metrics(f'exp T{temp}', exp['t'], exp['X'], tqs)
            r['T'] = temp
            r['source'] = 'experiment'
            rows.append(r)

        fig, ax = plt.subplots(2, 2, figsize=(12.6, 8.4))
        panel = ax[0][0]
        if 'X' in exp:
            panel.plot(exp['t'], 100 * exp['X'], '-', color='k', lw=2.4, label='experiment')
        panel.plot(of['t'], 100 * of['X'], '-', color='tab:green', lw=2.2, label='OF ax (correct snapshot)')
        panel.plot(lbm['t'], 100 * lbm['X'], '-', color='tab:blue', lw=2.2, label='LBM 3-reaction')
        panel.set(xlabel='t [s]', ylabel='conversion X [%]', title=f'T = {temp} K: conversion')
        panel.grid(alpha=0.3)
        panel.legend(fontsize=9)

        panel = ax[0][1]
        if 'probe_t' in exp:
            panel.plot(exp['probe_t'], exp['Ts_surface'], '-', color='k', lw=2.2, label='exp surface')
        panel.plot(of['probe_t'], of['Ts_surface'], '-', color='tab:green', lw=2.0, label='OF r=12.2 mm')
        if 'Ts_eq_surface' in lbm:
            panel.plot(lbm['t'], lbm['Ts_eq_surface'], '-', color='tab:blue', lw=2.0,
                       label='LBM r=12.2 mm')
        panel.axhline(temp, color='grey', ls=':', lw=1)
        panel.set(xlabel='t [s]', ylabel='T_solid [K]', title='Near-surface solid temperature')
        panel.grid(alpha=0.3)
        panel.legend(fontsize=9)

        panel = ax[1][0]
        if 'probe_t' in exp:
            panel.plot(exp['probe_t'], exp['Ts_center'], '-', color='k', lw=2.2, label='exp center')
        panel.plot(of['probe_t'], of['Ts_center'], '-', color='tab:green', lw=2.0, label='OF r=0.4 mm')
        if 'Ts_eq_center' in lbm:
            panel.plot(lbm['t'], lbm['Ts_eq_center'], '-', color='tab:blue', lw=2.0, label='LBM r=0.4 mm')
        panel.axhline(temp, color='grey', ls=':', lw=1)
        panel.set(xlabel='t [s]', ylabel='T_solid [K]', title='Centre solid temperature')
        panel.grid(alpha=0.3)
        panel.legend(fontsize=9)

        panel = ax[1][1]
        panel.plot(of['probe_t'], of['Ts_mid'], '-', color='tab:green', lw=2.0, label='OF r=6.25 mm')
        if 'Ts_eq_mid' in lbm:
            panel.plot(lbm['t'], lbm['Ts_eq_mid'], '-', color='tab:blue', lw=2.0, label='LBM r=6.25 mm')
        panel.axhline(temp, color='grey', ls=':', lw=1)
        panel.set(xlabel='t [s]', ylabel='T_solid [K]', title='Mid-radius solid temperature')
        panel.grid(alpha=0.3)
        panel.legend(fontsize=9)

        fig.suptitle(f'Park macro-TGA {temp} K — three solid reactions, no drying')
        fig.tight_layout()
        fig.savefig(OUT / f'compare_T{temp}.png', dpi=130)
        plt.close(fig)

    keys = ['T', 'source', 'series', 'te10', 'te25', 'te50', 'te75',
            'X@100', 'X@200', 'X_end', 't_end']
    with (OUT / 'metrics.csv').open('w', encoding='utf-8', newline='\n') as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (-item['T'], item['source'])):
            writer.writerow({key: (f'{row[key]:.4g}' if isinstance(row.get(key), float) else row.get(key))
                             for key in keys})
    (OUT / 'metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    for row in sorted(rows, key=lambda item: (-item['T'], item['source'])):
        print(f"{row['series']:12s} te10={row['te10']:6.1f} te50={row['te50']:6.1f} "
              f"te75={row['te75']:6.1f} X@200={row['X@200']:6.1f} X_end={row['X_end']:6.1f} "
              f"t_end={row['t_end']:5.0f}")


if __name__ == '__main__':
    main()
