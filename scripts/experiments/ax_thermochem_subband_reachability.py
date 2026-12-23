#!/usr/bin/env python
"""Is a sub-Trange (negative S) thermal state reachable in a real pyrolysis leg?

Context: since the ax thermal fields are a LINEAR MAP with no floor
(`_step_sources.py:1581-1593`), so S<0 (T below the declared Trange lower bound) is a
LEGALLY REPRESENTABLE state.  The clamp audit then asks: does anything ever get
there?  If no, the negative-population artefacts found in
`ax_thermochem_clamp_ab.py` are latent; if yes, they are live.

The one mechanism with enough enthalpy to punch a cell below the floor is
evaporative drying, reaction D0 (deltaH = +2.26e6 J/kg, ENDOTHERMIC).  Energy
budget for the flagship grid:

    moisture 63 kg/m3  x  2.26e6 J/kg  = 1.42e8 J/m3 of latent sink
    solid capacity 630 kg/m3 x 2400 J/kgK = 1.51e6 J/m3K
    => adiabatic upper bound on the dip: 94 K below the initial 305 K = 211 K
       (the declared floor is 250 K, so the budget clears it by 40 K)

The furnace fights back, so the bound is an envelope, not a prediction — hence
this probe: it takes the production leg, makes it WET (moisture 63 kg/m3, the
value the `*_paper`/`*_mixture` family ships), runs it for N steps and reads
back the actual minimum temperatures and the count of cells that left the band.

    PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_thermochem_subband_reachability.py [steps]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"


def main() -> int:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    import numpy as np
    import yaml

    from LBM.app import run_case

    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    chem_ic = cfg["initialCondition"]["chemical"]
    moisture0 = chem_ic.get("moisture", {}).get("value")
    chem_ic.setdefault("moisture", {})["value"] = 63.0
    print(f"tree        : {__import__('LBM').__file__}")
    print(f"config      : {CFG.name}  (moisture {moisture0} -> 63.0 kg/m3)")
    print(f"steps       : {steps}  (t = {steps * cfg['timeControl']['DT']:.1f} s)")

    s = run_case(cfg, steps=steps, mode="verify")

    tf_lo, tf_hi = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    ts_lo, ts_hi = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]
    TF = s.TF_v_ref + s.TF_v_scale * s.TF_S.to_numpy()
    TS = s.TS_v_ref + s.TS_v_scale * s.TS_S.to_numpy()
    r = np.broadcast_to(s.r_field.to_numpy()[:, None], TF.shape)
    m = s.sp_FIX_S[3].to_numpy() if len(s.sp_FIX_S) > 3 else None

    out = {
        "steps": steps,
        "T_min_K": {"TF": float(TF.min()), "TS": float(TS.min())},
        "T_max_K": {"TF": float(TF.max()), "TS": float(TS.max())},
        "Trange_K": {"TF": [tf_lo, tf_hi], "TS": [ts_lo, ts_hi]},
        "cells_below_Trange_floor": {
            "TF": int((TF < tf_lo).sum()), "TS": int((TS < ts_lo).sum()),
        },
        "cells_below_arrhenius_lut_floor_300K": {
            "TF": int((TF < 300.0).sum()), "TS": int((TS < 300.0).sum()),
        },
        "negative_normalized_S_cells": {
            "TF": int((s.TF_S.to_numpy() < 0).sum()),
            "TS": int((s.TS_S.to_numpy() < 0).sum()),
        },
        "ring_weighted_mean_T_K": {
            "TF": float((r * TF).sum() / r.size),
            "TS": float((r * TS).sum() / r.size),
        },
        "finite": {"TF": bool(np.all(np.isfinite(TF))),
                   "TS": bool(np.all(np.isfinite(TS)))},
    }
    if m is not None:
        out["moisture_remaining_kg_m3"] = {"initial": 63.0,
                                          "mean": float(m.mean()),
                                          "max": float(m.max())}

    print(json.dumps(out, indent=2, ensure_ascii=False))
    verdict = ("REACHABLE — a production wet leg leaves the declared band"
               if out["cells_below_Trange_floor"]["TS"] or
               out["cells_below_Trange_floor"]["TF"] else
               "not reached in this window")
    print(f"\nverdict: {verdict}")
    print("(the LUT floor is 300 K, so 'cells_below_arrhenius_lut_floor_300K' > 0 "
          "means the cold-side rate plateau is being used, band or not)")
    path = ROOT / "_tmp" / "subband_reachability.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
