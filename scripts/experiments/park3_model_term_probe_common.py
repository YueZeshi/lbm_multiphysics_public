"""Shared readers for the 879 K model-term probe legs.

Role:
    Turn a probe leg's checkpoint series into the quantities the model-term
    reviews ask for: the *running* band-radiation power and absorbed energy, the
    solid temperature at the OF probe radii, the remaining mass fraction, and the
    per-snapshot band statistics.  Both the 2026-10-28 phase-1 legs (base / kraw
    / nobirth) and the 2026-10-29 phase-2 legs (dlow / dhigh / solid) use these
    readers, so a comparison never mixes two different extraction paths.
Callers:
    ``scripts/experiments/park3_model_term_probe_analyze.py`` (phase 1) and
    ``scripts/experiments/park3_model_term_probe2_analyze.py`` (phase 2).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SIGMA = 5.670374419e-8
DX = 0.001
T_AMB = 879.0
T_REF_SOLID = 250.0
SCALE_SOLID = 2050.0
Z_CENTRE = 0.150
PROBE_R = {'centre': 0.0005, 'mid': 0.00625, 'surface': 0.0122}


def read_csv_numbers(path: Path) -> list[tuple[float, ...]]:
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith(('#', 't (')):
            continue
        out.append(tuple(float(x) for x in line.split(',')))
    return out


def probe_temperature(ts: np.ndarray, r: np.ndarray, rhos: np.ndarray, r_target: float) -> float:
    """Solid temperature at (r_target, z=Z_CENTRE), nearest cell that holds solid."""
    j = int(round(Z_CENTRE / DX))
    rows = np.flatnonzero(rhos[:, j] > 0.0)
    if rows.size == 0:
        return float('nan')
    i = int(rows[np.argmin(np.abs(r[rows] - r_target))])
    return float(ts[i, j])


def load_leg(probe_root: Path, leg: str, dx: float = DX,
             sample_dir: Path | None = None) -> dict:
    """Read ``<probe_root>/ckpt_<leg>/step_*.npz`` into a row-per-snapshot record."""
    ckdir = Path(probe_root) / f'ckpt_{leg}'
    files = sorted(ckdir.glob('step_*.npz'))
    if not files:
        return {'leg': leg, 'status': 'no checkpoints'}
    first = np.load(files[0])
    nx, nz = first['solid'].shape
    r = (np.arange(nx) + 0.5) * dx
    vol = (2.0 * math.pi * r * dx * dx)[:, None] * np.ones((1, nz))
    mass0 = float((first['rhos'].astype(np.float64) * vol).sum())
    rows = []
    energy = 0.0
    prev = None
    for path in files:
        z = np.load(path)
        t = float(z['t'])
        rhos = z['rhos'].astype(np.float64)
        w = z['TS_radiation_surface'].astype(np.float64) / dx  # 1/m band weight
        emiss = z['TS_emissivity'].astype(np.float64)
        ts = T_REF_SOLID + z['TS_S'].astype(np.float64) * SCALE_SOLID
        active = (rhos > 0.0) & (w > 0.0)
        power_field = np.where(active, emiss * SIGMA * w * (T_AMB ** 4 - ts ** 4), 0.0) * vol
        p_rad = float(power_field.sum())
        if prev is not None:
            energy += 0.5 * (p_rad + prev[1]) * (t - prev[0])
        prev = (t, p_rad)
        solid = rhos > 0.0
        rows.append({
            't': t,
            'power_rad_W': p_rad,
            'cum_absorbed_J': energy,
            'mass_ratio': float((rhos * vol).sum() / mass0),
            'probe_K': {k: probe_temperature(ts, r, rhos, v) for k, v in PROBE_R.items()},
            'band_ts_max': float(ts[active].max()) if active.any() else None,
            'band_ts_mean': float(ts[active].mean()) if active.any() else None,
            'ts_max_solid': float(ts[solid].max()) if solid.any() else None,
            'cells_solid': int(solid.sum()),
        })
    centre_series: list[tuple[float, ...]] = []
    if sample_dir is not None:
        centre_path = Path(sample_dir) / 'TS_center_point.csv'
        if centre_path.exists():
            centre_series = read_csv_numbers(centre_path)
    return {
        'leg': leg,
        'status': 'ok',
        'n_snapshots': len(rows),
        'mass_initial_kg': mass0,
        'rows': rows,
        'ts_centre_series': centre_series,
    }


def of_reference(of_dir: Path) -> dict:
    probes = read_csv_numbers(Path(of_dir) / 'temperature_probes_1s.csv')
    mass = read_csv_numbers(Path(of_dir) / 'mass_yields.csv')
    return {
        'probes_header': ['time_s', 'T_gas_centre', 'T_gas_mid', 'T_gas_surface',
                          'Ts_centre', 'Ts_mid', 'Ts_surface'],
        'probes': [list(row) for row in probes],
        'mass_ratio': [[row[0], row[5]] for row in mass],
        'mass_note': 'OF mass is a 2-degree wedge; m0=4.451175e-05 kg, x120 = 5.3414e-3 kg full pellet',
    }
