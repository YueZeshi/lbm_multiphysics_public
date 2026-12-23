#!/usr/bin/env python
"""Role: 3D band-radiation gas delivery ledger: absorbed power, gas->solid exchange power,
and the share that actually reaches the solid phase, read straight from a 3D checkpoint frame.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.225 (round 127);
docs/design/acceptance_rescoping_2026-11-23.md section 8.76.17.

Why it exists: the band deposition knobs (bandThickness / bandPasses / gasAbsorbedFraction)
change both the total absorbed power and the phase the power lands on. Arguing about either
without this ledger is how a phase-allocation mistake gets mistaken for a dose mistake.

Conventions (do not guess these):
  * stored scalar fields are normalised: T [K] = 250 + 2050 * S
  * set_radiation_surface stores S/V * dx, so S/V = field / dx
  * the 3D LTNE exchange branch only runs on porous mixed cells:
    src/LBM/LBM3D/_evolution.py:1949  (0 < solid < 1 and rhos > tol)
    with q = 2 * exchangeCoef * exchangeSurface * (TF - TS) per unit volume
  * radiation is eps * sigma * (S/V) * (Tamb^4 - TF^4) per unit volume, evaluated with the GAS
    temperature (src/LBM/LBM3D/_evolution.py:1991-1994), not the solid one
  * the exchange printed here is the RATE h*SAV*(TF-TS) [W]; the kernel integrates
    analytic_exchange_heat -> q = dT*h*SAV*dt*(1-exp(-a))/a with a = h*SAV*dt*(1/c_f+1/c_s),
    so the delivered energy is this rate times (1-exp(-a))/a (< 1, about 0.9 in the band cells)
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

SIGMA = 5.670374419e-08
T_SCALE = 2050.0
T_OFFSET = 250.0


def _get(f, key):
    if key not in f.files:
        keys = ", ".join(sorted(f.files)[:12])
        raise SystemExit(f"frame has no {key!r} (keys: {keys} ...)")
    return np.asarray(f[key], dtype=np.float64)


def ledger(path, dx, eps, tamb, exchange_coef):
    with np.load(path, allow_pickle=False) as f:
        solid = _get(f, "solid")
        rho = _get(f, "rho")
        ts = T_OFFSET + T_SCALE * _get(f, "TS_S")
        tf = T_OFFSET + T_SCALE * _get(f, "TF_S")
        sv = _get(f, "TS_fluid_radiation_surface") / dx
        exch = _get(f, "TS_exchangeSurface")
    if solid.ndim != 3:
        raise SystemExit(f"expected a 3D frame, got shape {solid.shape}")
    vol = dx ** 3
    live = (solid < 1.0 - 1e-12) & (rho > 1e-12)
    dose = np.abs(sv) > 0.0
    p_vol = eps * SIGMA * sv * (tamb ** 4 - tf ** 4)
    p_abs = float((p_vol * vol).sum())
    p_dead = float((p_vol * vol)[~live].sum())
    mixed = (solid > 0.0) & (solid < 1.0) & (rho > 1e-12)
    q_ex = exchange_coef * exch * (tf - ts)
    p_ex = float((q_ex * vol)[mixed].sum())
    p_ex_dose = float((q_ex * vol)[mixed & dose].sum())
    share = (p_ex / p_abs) if p_abs != 0.0 else float("nan")
    return {
        "dose_cells": int(dose.sum()),
        "sv_dv": float((sv * vol).sum()),
        "p_abs": p_abs,
        "p_abs_dead": p_dead,
        "p_exchange": p_ex,
        "p_exchange_dose_cells": p_ex_dose,
        "share_to_solid": share,
        "dose_solid_min": float(solid[dose].min()) if dose.any() else float("nan"),
        "dose_solid_max": float(solid[dose].max()) if dose.any() else float("nan"),
        "dose_tf_mean": float(tf[dose].mean()) if dose.any() else float("nan"),
        "dose_ts_mean": float(ts[dose].mean()) if dose.any() else float("nan"),
        "dose_exch_max": float(exch[dose].max()) if dose.any() else float("nan"),
        "mixed_cells": int(mixed.sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frame", nargs="+", help="3D checkpoint .npz frame(s)")
    ap.add_argument("--dx", type=float, required=True, help="lattice spacing in metres")
    ap.add_argument("--eps", type=float, default=1.0, help="surface emissivity (default 1.0; read it from the config)")
    ap.add_argument("--tamb", type=float, default=879.0, help="radiation environment temperature [K]")
    ap.add_argument("--exchange-coef", type=float, default=2.0, help="LTNE exchangeCoef [W/m^2/K]")
    args = ap.parse_args(argv)

    rc = 0
    for path in args.frame:
        r = ledger(path, args.dx, args.eps, args.tamb, args.exchange_coef)
        print("==", path)
        print(
            f"   dose cells            : {r['dose_cells']:d}   (solid {r['dose_solid_min']:.3f} .. "
            f"{r['dose_solid_max']:.3f}, TF {r['dose_tf_mean']:.1f} K / TS {r['dose_ts_mean']:.1f} K, "
            f"max ex {r['dose_exch_max']:.3g} 1/m)"
        )
        print(f"   sum (S/V) dV          : {r['sv_dv']:.6e} m^2")
        print(
            f"   absorbed power        : {r['p_abs']:.4f} W   "
            f"(dead cells {r['p_abs_dead']:.4f} W)"
        )
        print(
            f"   gas->solid exchange   : {r['p_exchange']:.4f} W   "
            f"({100.0 * r['share_to_solid']:.2f} % of absorbed, "
            f"of which {r['p_exchange_dose_cells']:.4f} W on dose cells)"
        )
        print(f"   mixed cells           : {r['mixed_cells']:d}")
        if r["dose_cells"] == 0:
            print("   NO TEETH: no cell carries a radiation surface term")
            rc = 1
        if r["p_abs"] == 0.0:
            print("   NO TEETH: absorbed power is exactly zero (tamb == T everywhere?)")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
