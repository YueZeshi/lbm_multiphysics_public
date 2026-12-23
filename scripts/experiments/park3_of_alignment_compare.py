"""Compare aligned Park3 simulations with retained baseline and references.

Role:
    Read sampled CSVs, verify complete finite trajectories, emit numerical
    comparison metrics and the six-temperature figure without solver changes.
Callers:
    Run directly after park3_of_alignment.py completes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/docs/experiments/park3_ofaligned_2026-10-28'
REF = ROOT / 'data/reference/park_macro_tga'
TEMPS = (633, 688, 736, 783, 831, 879)


def read_series(path, digitized=False):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        try:
            rows.append([float(v) for v in next(csv.reader([line]))])
        except ValueError:
            continue
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f'Invalid or nonfinite trajectory: {path}')
    if digitized:
        # Raster-digitized polylines contain small time backtracks and repeats.
        # Stable sort; average values sharing exactly the same time.
        data = data[np.argsort(data[:, 0], kind='stable')]
        times, inverse = np.unique(data[:, 0], return_inverse=True)
        values = np.bincount(inverse, weights=data[:, 1]) / np.bincount(inverse)
        data = np.column_stack((times, values))
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f'Non-monotone times: {path}')
    return data


def lbm(directory):
    fields = [read_series(directory / f'{name}_S_global_integral.csv') for name in ('wood', 'intermediate', 'char')]
    for other in fields[1:]:
        if not np.array_equal(fields[0][:, 0], other[:, 0]):
            raise ValueError(f'Mismatched sampling: {directory}')
    mass = sum(field[:, 1] for field in fields)
    if mass[0] <= 0:
        raise ValueError('Empty particle')
    centre = read_series(directory / 'TS_center_point.csv')
    if not np.array_equal(fields[0][:, 0], centre[:, 0]):
        raise ValueError(f'Mass/temperature timeline mismatch: {directory}')
    return np.column_stack((fields[0][:, 0], 100 * (1 - mass / mass[0]))), centre


def crossing(data):
    idx = np.flatnonzero(data[:, 1] >= 50)
    if not len(idx):
        return None
    j = idx[0]
    return float(data[j, 0] if j == 0 else np.interp(50, data[j-1:j+1, 1], data[j-1:j+1, 0]))


def rmse(model, observed, window):
    mask = (observed[:, 0] >= window[0]) & (observed[:, 0] <= window[1])
    if not mask.any():
        raise ValueError('No overlapping observations')
    return float(np.sqrt(np.mean((np.interp(observed[mask, 0], model[:, 0], model[:, 1]) - observed[mask, 1])**2)))


def common_window(models, observed):
    start = max(observed[0, 0], *(model[0, 0] for model in models))
    end = min(observed[-1, 0], *(model[-1, 0] for model in models))
    count = int(np.count_nonzero((observed[:, 0] >= start) & (observed[:, 0] <= end)))
    if count < 2:
        raise ValueError('Insufficient common-window observations')
    return float(start), float(end), count


def main(temperatures=TEMPS):
    manifest = json.loads((OUT / 'manifest.json').read_text(encoding='utf-8'))
    legs = {leg['T']: leg for leg in manifest['legs']}
    ends = {temp: leg['endTime'] for temp, leg in legs.items()}
    fig, axes = plt.subplots(len(temperatures), 2, figsize=(13, 3.4 * len(temperatures)), squeeze=False)
    records = []
    trajectory_evidence = []
    for row, temp in enumerate(temperatures):
        exit_record = json.loads((OUT / f'T{temp}_exit.json').read_text(encoding='utf-8'))
        if exit_record['returncode'] != 0:
            raise ValueError(f'Unsuccessful CLI exit: T{temp}')
        config_hash = hashlib.sha256((ROOT / legs[temp]['config']).read_bytes()).hexdigest()
        if config_hash != legs[temp]['config_sha256']:
            audit = json.loads((OUT / 'input_reformat_audit.json').read_text(encoding='utf-8'))
            accepted = next((item for item in audit if item['T'] == temp), {})
            if not (accepted.get('semantic_equal') is True and accepted.get('current_sha256') == config_hash and accepted.get('original_generated_sha256') == legs[temp]['config_sha256']):
                raise ValueError(f'Config changed since generation: T{temp}')
        run_hash = exit_record.get('config_sha256')
        if temp != 879:
            if exit_record.get('source_commit') != '28a670f3':
                raise ValueError(f'Unexpected solver source commit: T{temp}')
            if run_hash not in (config_hash, legs[temp]['config_sha256']):
                raise ValueError(f'Run/input hash mismatch: T{temp}')
        new = lbm(ROOT / f'runs/park3_ofaligned_2026-10-28/T{temp}')
        old = lbm(ROOT / f'runs/scan2/T{temp}_cont')
        if abs(new[0][0, 0]) > 1e-8 or abs(new[0][-1, 0] - ends[temp]) > 1e-4:
            raise ValueError(f'Incomplete T{temp}: {new[0][-1, 0]} / {ends[temp]}')
        retained = OUT / f'T{temp}_aligned_trajectory.csv'
        np.savetxt(retained, np.column_stack((new[0], new[1][:, 1])), delimiter=',',
                   header='time_s,mass_loss_pct,centre_K', comments='', fmt='%.12g')
        trajectory_evidence.append({'T': temp, 'file': retained.name,
                                    'sha256': hashlib.sha256(retained.read_bytes()).hexdigest(),
                                    'samples': len(new[0]), 'last_time_s': float(new[0][-1, 0])})
        of_mass = read_series(REF / f'{temp}K/ofax/mass_yields.csv')[:, [0, 5]]
        of_mass[:, 1] = 100 * (1 - of_mass[:, 1])
        of_temp = read_series(REF / f'{temp}K/ofax/temperature_probes_1s.csv')[:, [0, 4]]
        exp_mass = read_series(REF / f'{temp}K/experiment/massdrop_{temp}K_column.csv')
        exp_mass[:, 1] = 100 * (1 - exp_mass[:, 1])
        exp_temp = read_series(REF / f'fig3/park_fig3_T{temp}_center.csv', digitized=True)
        # Source metadata says 800 s but provides no raw probe end time.
        # A constant suffix is not proved synthetic: mark it as unverified,
        # conservatively exclude it from comparative temperature RMSE.
        changes = np.flatnonzero(np.diff(of_temp[:, 1]) != 0)
        verified_end = int(changes[-1] + 1) if len(changes) else 0
        temp_metric = of_temp[:verified_end + 1]
        mass_window = common_window((new[0], old[0], of_mass), exp_mass)
        temp_window = common_window((new[1], old[1], temp_metric), exp_temp)
        for label, pair, color, style in (
            ('LBM aligned inputs', new, '#d62728', '-'),
            ('LBM previous', old, '#1f77b4', ':'),
            ('OpenFOAM ax', (of_mass, of_temp), '#ff7f0e', '--'),
            ('Experiment', (exp_mass, exp_temp), 'black', '-'),
        ):
            for col, data in enumerate(pair):
                if label == 'OpenFOAM ax' and col == 1 and verified_end < len(data) - 1:
                    axes[row, col].plot(data[:verified_end + 1, 0], data[:verified_end + 1, 1], color=color, ls=style, lw=1.6, label=label)
                    axes[row, col].plot(data[verified_end:, 0], data[verified_end:, 1], color=color, ls=':', alpha=.45, label='OF constant tail (unverified)')
                else:
                    actual_label = label
                    if label == 'Experiment' and temp == 633 and col == 1:
                        actual_label = 'Experiment (638 K temperature)'
                    if label == 'Experiment' and temp == 688 and col == 0:
                        actual_label = 'Experiment (683 K mass)'
                    axes[row, col].plot(data[:, 0], data[:, 1], color=color, ls=style, lw=1.6, label=actual_label)
        for col in (0, 1):
            axes[row, col].set_xlim(0, ends[temp])
            axes[row, col].grid(alpha=.25)
            axes[row, col].set_xlabel('Time [s]')
            axes[row, col].set_title(f'{temp} K: ' + ('mass loss' if col == 0 else 'centre solid temperature'))
            axes[row, col].set_ylabel('Mass loss [%]' if col == 0 else 'Temperature [K]')
        if row == 0:
            axes[row, 0].legend(fontsize=8)
            axes[row, 1].legend(fontsize=8)
        if temp == 688:
            axes[row, 0].text(.98, .05, 'Experiment mass: 683 K column', transform=axes[row, 0].transAxes, ha='right', fontsize=8)
        for name, pair in (('aligned', new), ('previous', old), ('OF', (of_mass, of_temp)), ('experiment', (exp_mass, exp_temp))):
            records.append({'furnace_K': temp, 'series': name, 'experiment_mass_K': 683 if temp == 688 else temp, 'experiment_temperature_K': 638 if temp == 633 else temp, 't50_s': crossing(pair[0]), 'X200_pct': float(np.interp(200, pair[0][:, 0], pair[0][:, 1])), 'mass_rmse_exp_pct': rmse(pair[0], exp_mass, mass_window), 'mass_window': mass_window, 'centre_rmse_exp_K': rmse(pair[1], exp_temp, temp_window), 'temperature_window': temp_window, 'OF_constant_tail_start_s': float(of_temp[verified_end, 0]), 'centre_peak_K': float(pair[1][:, 1].max()), 'last_time_s': float(pair[0][-1, 0])})
    suffix = '' if tuple(temperatures) == TEMPS else '_' + '_'.join(f'T{t}' for t in temperatures)
    fig.suptitle('Park3: aligned OF inputs vs previous LBM, OF ax and experiment\nContinuous-band radiation retained; not full P1/model equivalence', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .90 if len(temperatures) == 1 else .97))
    fig.savefig(OUT / f'comparison{suffix}.png', dpi=140)
    plt.close(fig)
    with (OUT / f'metrics{suffix}.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (OUT / f'trajectory_evidence{suffix}.json').write_text(json.dumps(trajectory_evidence, indent=2), encoding='utf-8')
    (OUT / f'metrics{suffix}.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--temperatures', nargs='+', type=int, choices=TEMPS, default=list(TEMPS))
    main(tuple(sorted(set(parser.parse_args().temperatures))))
