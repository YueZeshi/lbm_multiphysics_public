"""Radiation-deposit energy-budget audit for the Park macro-TGA ax legs.

Role:
    Reproduce the audit table of the manuscript section "Where the radiative
    deposit goes": for one furnace temperature it compares the solid
    temperature at the centre and near-surface probes between the P1 reference
    and two implementations of the band shell weight, and it books the
    deposited radiative power, the gas--solid exchange and the solid enthalpy
    against the incident-flux bounds described in the text.

    Three instruments are reported, none of which needs a reference re-run:
      * deposited power   -- ``band_cell_integrals`` re-evaluates the book at
        the field snapshots, so the number is not copied from a log line;
      * energy budget     -- solid enthalpy from ``fields_t*.npz``, its budget
        against the deposited power, and the integrated gas--solid exchange;
      * profile check     -- centre / near-surface solid temperature against
        the reference probes, which are archived at 1 s resolution.

Callers:
    Run by hand whenever the band book, the grid or the reference dataset
    changes; the emitted ``rad_budget_audit.csv/.md`` are the table and the
    quoted numbers of that manuscript section.  Read-only: nothing here writes
    into a run directory.

Usage:
    python scripts/experiments/park3_rad_budget_audit.py \
        --temp 879 \
        --leg cs=runs/park3_ax3r_2026-10-28/T879 \
        --leg vi=runs/park3_ax3r_2026-10-29/T879 \
        --fields cs=runs/park3_ax3r_2026-10-28/fields --fields vi=output_zuk_ax_879
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from LBM.GEO.sdf import band_cell_integrals  # noqa: E402

REF = ROOT / 'data/reference/park_macro_tga'
SIGMA = 5.670374419e-8
CP_WOOD = 1800.0
CP_CHAR = 1054.0
PROBE_T = (10.0, 50.0, 100.0, 150.0, 200.0)
# Geometry and band pair of the aligned leg (paper Sec. "Radiative heating").
BAND_ABS = 180.0
BAND_THICK = 1.5e-3
BAND_AREA = 0.00202682992
BAND_GAIN = 1.0 - np.exp(-BAND_ABS * BAND_THICK)
BAND_SUB = 8
DPE_TOL = 1e-12


def table(path: Path) -> np.ndarray:
    """Read a whitespace/comma table, skipping comment and header lines."""
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        try:
            rows.append([float(v) for v in next(csv.reader([line]))])
        except ValueError:
            continue
    if len(rows) < 2:
        raise SystemExit(f'not a trajectory: {path}')
    return np.asarray(rows, dtype=float)


def probe(leg: Path, name: str, tq: float) -> float:
    path = leg / f'{name}.csv'
    if not path.exists():
        return float('nan')
    data = table(path)
    return float(np.interp(tq, data[:, 0], data[:, 1]))


def of_reference(temp: int) -> np.ndarray:
    return table(REF / f'{temp}K/ofax/temperature_probes_1s.csv')


def snapshots(fields: Path) -> list[tuple[float, np.ndarray]]:
    out = []
    for path in sorted(fields.glob('fields_t*.npz')):
        stamp = path.stem.split('_t')[-1]
        data = np.load(path)
        out.append((float(stamp), data))
    return out


def band_weights(solid: np.ndarray, dx: float, radius: float, z0: float,
                 vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the volume-integrated book: per-cell source and its weight.

    Mirrors ``app._band_sv_continuous``: the analytic Beer-Lambert integral over
    each cut cell, reconciled with the PLIC occupancy (``occ/fill``), gated to
    cells the kernel can heat at all, then normalised so the total is
    ``gain * area``.
    """
    integral, fill = band_cell_integrals(solid.shape, dx, radius, z0,
                                         BAND_ABS, BAND_THICK, sub=BAND_SUB)
    occupied = solid > 0.0
    frac = np.clip(np.asarray(solid, dtype=float), 0.0, None)
    weight = np.where(fill > DPE_TOL,
                      frac * integral / np.where(fill > DPE_TOL, fill, 1.0),
                      0.0)
    weight = np.where(occupied, weight, 0.0)
    if weight.sum() <= 0.0:
        raise SystemExit('band book selected no cell')
    share = weight / weight.sum()
    sv = BAND_GAIN * BAND_AREA * share / np.where(vol > 0.0, vol, 1.0)
    return sv, share


def audit_snapshot(data, temp: float) -> dict:
    """Deposited power, solid enthalpy and gas--solid exchange at one instant."""
    dx = float(data['dx'])
    r = data['r_field'][:, None]
    vol = 2.0 * np.pi * r * dx * dx
    solid = data['solid']
    ts = data['TS_K']
    tf = data['TF_K']
    occupied = solid > 0.0
    wood, inter, char = data['wood'], data['intermediate'], data['char']
    mass = wood + inter + char
    cp = np.where(mass > 1e-9,
                  (CP_WOOD * wood + CP_CHAR * (inter + char)) / np.maximum(mass, 1e-30),
                  0.0)
    radius = float(np.sqrt(BAND_AREA / (4.0 * np.pi)))
    nz = solid.shape[1]
    z = (np.arange(nz) + 0.5) * dx
    rw = np.where(occupied, r, 0.0)
    z0 = float((rw * z[None, :]).sum() / max(rw.sum(), 1e-30))
    sv, share = band_weights(solid, dx, radius, z0, vol)
    # The kernel evaluates sigma*(Tamb^4 - T^4) cell by cell, so the deposited
    # power is the share-weighted average of that bracket, not its value at the
    # shell mean temperature.
    bracket = SIGMA * (temp ** 4 - ts ** 4)
    p_rad = float(np.sum(sv * vol * bracket))
    enthalpy = float(np.sum(mass * cp * ts * vol))
    # constCONV exchange: h*SAV applied on the occupancy-scaled area.
    p_conv = float(np.sum(2.0 * 1.0e5 * np.clip(solid, 0.0, 1.0) * (tf - ts) * vol))
    mean_ts = float(np.sum(ts * mass * vol) / np.sum(mass * vol))
    shell = share > 0.0
    return {'p_rad': p_rad, 'p_conv': p_conv, 'enthalpy': enthalpy,
            'mass': float(np.sum(mass * vol)), 'mean_ts': mean_ts,
            'shell_cells': int(shell.sum()),
            'shell_vol_mm3': float(np.sum(shell * vol) * 1e9),
            'ts_shell_mean': float(np.mean(ts[shell])),
            'ts_shell_min': float(np.min(ts[shell])),
            'ts_shell_max': float(np.max(ts[shell])),
            'gas_dt_surface': float(np.mean((tf - ts)[occupied]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--temp', type=int, default=879)
    parser.add_argument('--leg', action='append', default=[],
                        metavar='LABEL=DIR',
                        help='probe-sampling leg (repeatable)')
    parser.add_argument('--fields', action='append', default=[],
                        metavar='LABEL=DIR',
                        help='npz snapshot directory (repeatable)')
    parser.add_argument('--out', default='tests/docs/experiments/rad_budget_audit')
    args = parser.parse_args()

    legs = dict(item.split('=', 1) for item in args.leg)
    field_dirs = dict(item.split('=', 1) for item in args.fields)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    of = of_reference(args.temp)
    of_centre = of[:, 4]
    of_surface = of[:, 6]

    print(f'=== {args.temp} K: band gain G = {BAND_GAIN:.6f}, '
          f'area A = {BAND_AREA:.6g} m^2')
    ceiling = SIGMA * (args.temp ** 4 - 305.0 ** 4)
    print(f'    sigma*(Tamb^4-T0^4) = {ceiling / 1e3:.2f} kW/m^2; '
          f'projected-area ceiling = {ceiling * np.pi * (BAND_AREA / (4 * np.pi)):.2f} W; '
          f'two-pass geometric = '
          f'{(1.0 - (1.0 - BAND_GAIN) ** 2) * ceiling * np.pi * (BAND_AREA / (4 * np.pi)):.2f} W')

    rows = []
    for tq in PROBE_T:
        row = {'t': tq, 'P1_centre': float(np.interp(tq, of[:, 0], of_centre)),
               'P1_surface': float(np.interp(tq, of[:, 0], of_surface))}
        for label, path in legs.items():
            row[f'{label}_centre'] = probe(Path(path), 'TS_eq_center_point', tq)
            row[f'{label}_surface'] = probe(Path(path), 'TS_eq_surface_point', tq)
        rows.append(row)
        head = f'  t={tq:5.0f}  P1 {row["P1_centre"]:6.1f}/{row["P1_surface"]:6.1f}'
        for label in legs:
            head += (f'   {label} {row[f"{label}_centre"]:6.1f}'
                     f'/{row[f"{label}_surface"]:6.1f}')
        print(head)

    budget = []
    for label, path in field_dirs.items():
        for stamp, data in snapshots(Path(path)):
            booked = audit_snapshot(data, float(args.temp))
            booked.update({'leg': label, 't': stamp})
            budget.append(booked)
            print(f'  [{label}] t={stamp:5.0f}  P_rad={booked["p_rad"]:6.2f} W  '
                  f'P_conv={booked["p_conv"]:6.2f} W  '
                  f'H_s={booked["enthalpy"]:8.1f} J  '
                  f'<T_s>={booked["mean_ts"]:6.1f} K  '
                  f'shell {booked["shell_cells"]:3d} cells / '
                  f'{booked["shell_vol_mm3"]:6.0f} mm^3')

    with (out / 'rad_budget_audit.csv').open('w', encoding='utf-8', newline='\n') as fh:
        keys = ['t', 'P1_centre', 'P1_surface']
        for label in legs:
            keys += [f'{label}_centre', f'{label}_surface']
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f'{v:.1f}' if isinstance(v, float) else v)
                             for k, v in row.items()})
    if budget:
        with (out / 'rad_budget_power.csv').open('w', encoding='utf-8', newline='\n') as fh:
            keys = ['leg', 't', 'p_rad', 'p_conv', 'enthalpy', 'mass', 'mean_ts',
                    'shell_cells', 'shell_vol_mm3', 'ts_shell_mean', 'ts_shell_min',
                    'ts_shell_max', 'gas_dt_surface']
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for row in budget:
                writer.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v)
                                 for k, v in row.items()})
    notes = out / 'rad_budget_audit.md'
    notes.write_text(
        f'# {args.temp} K radiation-deposit budget\n\n'
        f'* `G = 1-exp(-beta_b*L_b) = {BAND_GAIN:.6f}`, `A = {BAND_AREA:.6g} m^2`\n'
        f'* incident flux `sigma*(Tamb^4-T0^4) = {ceiling/1e3:.2f} kW/m^2`\n'
        f'* projected-area black-body ceiling '
        f'`{ceiling*np.pi*(BAND_AREA/(4*np.pi)):.2f} W`; two-pass geometric '
        f'`{(1.0-(1.0-BAND_GAIN)**2)*ceiling*np.pi*(BAND_AREA/(4*np.pi)):.2f} W`\n'
        f'* legs: {", ".join(legs) or "none"}; snapshots: {", ".join(field_dirs) or "none"}\n',
        encoding='utf-8')
    print(f'wrote {out}/rad_budget_audit.csv, rad_budget_power.csv, rad_budget_audit.md')


if __name__ == '__main__':
    main()
