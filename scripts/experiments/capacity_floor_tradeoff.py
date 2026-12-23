'''Price the rigidity of the conservative (enthalpy-moving) solid conduction operator, and price
the capacity floor that makes it affordable (audit 5.50 follow-up, AGENTS L23).

Role:
    The conservative face-flux operator (probe capacity_drift_on_real_field.py, arm 'fv') closes
    the energy book on a variable-capacity field, but its explicit stability count is set by the
    WORST cell: 6*k/(C*dx^2)*dt <= 1. On the park6 shell C drops to 38 J/(m3 K) two cells inside
    the interface, so the 3D leg needs 89 substeps. This script settles the design question the
    implementation needs first: if the capacity is floored at f*C_ref, how far does the substep
    count fall, how much energy does the floor leak back in, and how far do the temperatures of
    the ENERGY-CARRYING cells move away from the exact conservative arm?
    Three numbers per (leg, f): n_sub(f), the residual physical drift of sum(C*T) against the
    exact arm, and max |T_f - T_exact| over cells holding at least --heavy-share of C_max.
    The floor touches the capacity only, never the conductivity, so every face flux is unchanged.
    A floored face then loses A*q*(1 - C_i/C_eff_i) instead of the temperature form
    A*q*(C_i - C_j), which is why the leak collapses by roughly C_big/C_floor.

Callers:
    pytest tests/core/test_capacity_floor_tradeoff.py
    python scripts/experiments/capacity_floor_tradeoff.py --leg ax5=DIR:0.001:ax --steps 250
    python scripts/experiments/capacity_floor_tradeoff.py --leg 3d5=DIR:0.001:3d --steps 5
'''

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacity_drift_on_real_field as cd  # noqa: E402

FACTORS = (0.0, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1)
STABILITY_SAFETY = 1.1


def floor_capacity(cap, ref, factor):
    '''Cap the capacity from below at factor*ref; cells already above the floor are untouched.'''
    if factor <= 0.0:
        return np.array(cap, dtype=np.float64, copy=True)
    return np.maximum(np.asarray(cap, dtype=np.float64), float(factor) * float(ref))


def reference_capacity(leg):
    '''Per-leg reference capacity: the largest capacity the active cells actually carry.'''
    act = leg['active']
    if not act.any():
        return 1.0
    return float(leg['cap'][act].max())


def substeps_for(cap_eff, cond, active, dx, dt=cd.DT):
    '''Explicit stability count for the floored conservative arm (same formula as the probe).'''
    if not active.any():
        return 1
    dmax = float((cond[active] / np.maximum(cap_eff[active], cd.SMALL)).max())
    stab = 6.0 * dmax * dt / (dx ** 2)
    return max(1, int(np.ceil(stab * STABILITY_SAFETY)))


def rate_floored(leg, temp, cap_eff):
    '''rate of T for the conservative operator with a floored capacity, plus the residual leak.

    Physics: a face moves A*q of enthalpy. If the update divides by C_eff instead of C, the
    energy that actually lands in the cell is (C/C_eff) times what the face delivered, so the
    leak is A*q*(C_i/C_eff_i - C_j/C_eff_j), exactly zero on every face with no floored side.
    '''
    dx = leg['dx']
    vol, areas = cd.geometry(leg, temp)
    cond = leg['k']
    active = leg['active']
    rate = np.zeros_like(temp)
    leak_rate = 0.0
    for axis in range(3):
        n = temp.shape[axis]
        if n < 2:
            continue
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        lo = tuple(lo)
        hi = tuple(hi)
        fs = [slice(None)] * 3
        fs[axis] = slice(1, -1)
        area = areas[axis][tuple(fs)]
        both = active[lo] & active[hi]
        gap = np.where(both, temp[hi] - temp[lo], 0.0)
        kl = cond[lo]
        kh = cond[hi]
        coef = 2.0 * kl * kh / np.maximum(kl + kh, cd.SMALL)
        flux = np.where(both, coef * gap / dx, 0.0)
        cl = np.maximum(cap_eff[lo], cd.SMALL)
        ch = np.maximum(cap_eff[hi], cd.SMALL)
        rate[lo] += area * flux / vol[lo] / cl
        rate[hi] -= area * flux / vol[hi] / ch
        rl = leg['cap'][lo] / cl
        rh = leg['cap'][hi] / ch
        leak_rate += float(np.where(both, area * flux * (rl - rh), 0.0).sum())
    return rate, leak_rate


def energy_with(leg, temp, cap):
    '''sum(C*(T - V_REF))*V over the active cells: a real joule count, not a scaled S.'''
    vol, _ = cd.geometry(leg, temp)
    w = np.where(leg['active'], 1.0, 0.0)
    return float((cap * (temp - cd.V_REF) * vol * w).sum())


def run_arm(leg, cap_eff, steps, n_sub, dt=cd.DT):
    temp = leg['temp'].copy()
    h = dt / n_sub
    leak = 0.0
    for _ in range(steps):
        for _ in range(n_sub):
            rate, face_leak = rate_floored(leg, temp, cap_eff)
            leak += h * face_leak
            temp = temp + h * rate
    return temp, leak


def probe(leg, steps, factors=FACTORS, heavy_share=0.1, dt=cd.DT):
    leg, _ = cd.pad(leg)
    ref = reference_capacity(leg)
    act = leg['active']
    heavy = act & (leg['cap'] > heavy_share * ref)
    key = 'label'
    e_phys0 = energy_with(leg, leg['temp'], leg['cap'])
    base_sub = substeps_for(leg['cap'], leg['k'], act, leg['dx'], dt)
    exact, _ = run_arm(leg, leg['cap'], steps, base_sub, dt)
    out = {'label': leg[key], 'dx': leg['dx'], 'fmt': leg['fmt'], 't': leg['t'],
           'steps': steps, 'dt': dt, 'cells': int(act.sum()), 'heavy': int(heavy.sum()),
           'ref': ref, 'cap_min': float(leg['cap'][act].min()), 'cap_max': ref,
           'base_sub': base_sub, 'rows': []}
    for f in factors:
        cap_eff = floor_capacity(leg['cap'], ref, f)
        n_sub = substeps_for(cap_eff, leg['k'], act, leg['dx'], dt)
        temp, leak = run_arm(leg, cap_eff, steps, n_sub, dt)
        diff = np.abs(temp - exact)
        raised = act & (cap_eff > leg['cap'] * (1.0 + 1e-12))
        vol_a, _ = cd.geometry(leg, leg['temp'])
        cap_total = float((leg['cap'] * vol_a * act).sum())
        cap_raised = float((leg['cap'] * vol_a * raised).sum())
        out['rows'].append({
            'raised_share': 100.0 * cap_raised / cap_total if cap_total else 0.0,
            'f': f, 'floor': f * ref, 'n_sub': n_sub, 'floored': int(raised.sum()),
            'leak': leak,
            'e_phys': energy_with(leg, temp, leg['cap']) - e_phys0,
            'dv_max_heavy': float(diff[heavy].max()) if heavy.any() else 0.0,
            'dv_max_all': float(diff[act].max()) if act.any() else 0.0,
            'dv_mean_heavy': float(diff[heavy].mean()) if heavy.any() else 0.0,
        })
    return out


HEADER = ('      f   floor[J/(m3K)]  n_sub  raised  raised_share  leak[J]    dE_phys[J]  '
          'max|dT| heavy/all [K]  mean heavy [K]')


def format_report(row):
    secs = row['steps'] * row['dt']
    head = 'leg %s fmt=%s dx=%.4g t=%.3f active=%d heavy=%d over %.4f s' % (
        row['label'], row['fmt'], row['dx'], row['t'], row['cells'], row['heavy'], secs)
    cap = '  cap in [%.4e, %.4e] J/(m3 K); exact arm needs n_sub=%d' % (
        row['cap_min'], row['cap_max'], row['base_sub'])
    lines = [head, cap,
             '  ' + HEADER]
    fmt = ('  %7.4f  %12.4e  %5d  %7d  %11.4f %%  %+11.4e  %+11.4e  %8.4f / %8.4f  %9.4f')
    for r in row['rows']:
        lines.append(fmt % (r['f'], r['floor'], r['n_sub'], r['floored'], r['raised_share'],
                            r['leak'], r['e_phys'], r['dv_max_heavy'], r['dv_max_all'],
                            r['dv_mean_heavy']))
    return chr(10).join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--leg', action='append', default=[], help='LABEL=DIR:DX[:FMT]')
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--heavy-share', type=float, default=0.1)
    ap.add_argument('--factor', action='append', type=float, default=[])
    args = ap.parse_args(argv)
    if not args.leg:
        print('NO TEETH: needs at least one --leg LABEL=DIR:DX[:FMT]')
        return 2
    factors = tuple(args.factor) if args.factor else FACTORS
    for spec in args.leg:
        print(format_report(probe(cd.load_leg(spec), args.steps, factors, args.heavy_share)))
    return 0


if __name__ == '__main__':
    sys.exit(main())