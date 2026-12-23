"""Static pre-check: what each band-support/weighting book does at 879 K, t=0.

Role:
    Before spending solver time on a ``bandSupport: particle`` leg, quantify on
    the archived t=0 field how the four books (shell|particle x cell|solid)
    split the SAME absorbed power: band cells, share beyond ``bandThickness``,
    core share, ``dT/dt`` spread and the largest single step.  Deciding which leg
    isolates "penetration depth" without confounding it with a total-power or
    sliver-cell change is exactly what this script is for.
Callers:
    .venv/Scripts/python.exe scripts/experiments/park3_band_support_static.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from LBM.GEO.sdf import continuous_band_weights  # noqa: E402

CKPT = ROOT / "runs/park3_ofaligned_2026-10-28/ckpt_T879/step_0000000.npz"
OUT = ROOT / "tests/docs/experiments/park3_modelterm_probe3_2026-10-29"
SIGMA = 5.670374419e-8
DX = 0.001
R_PELLET = 0.0127
T_AMB = 879.0
T_REF_SOLID, SCALE_SOLID = 250.0, 2050.0
CP_WOOD = 1800.0
A_S, BAND = 180.0, 1.5e-3
DT = 0.0025


def build_field():
    z = np.load(CKPT)
    nx, nr = z["solid"].shape
    r = (np.arange(nx) + 0.5) * DX
    vol = (2.0 * math.pi * r * DX * DX)[:, None] * np.ones((1, nr))
    solid = z["solid"].astype(np.float64)
    rhos = z["rhos"].astype(np.float64)
    inside = solid > 0.0
    sdf = R_PELLET - np.sqrt(r[:, None] ** 2 + ((np.arange(nr) + 0.5) * DX - 0.15)[None, :] ** 2)
    return sdf, inside, solid, rhos, vol


def book(sdf, inside, solid, rhos, vol, support, weighting):
    w, gain = continuous_band_weights(
        sdf, inside, DX, A_S, BAND, cell_volume=vol,
        solid_fraction=(np.clip(solid, 0.0, 1.0) if weighting == "solid" else None),
        support=support)
    sv = np.where(vol > 0.0, gain * w / np.where(vol > 0.0, vol, 1.0), 0.0)  # per m2 = A absorbed
    sv = sv * 4.0 * math.pi * R_PELLET ** 2  # S/V [1/m] such that sum(sv*V) = gain*A
    power = sv * vol  # W per (sigma dT^4), normalized so sum = gain*A at T=0 K ambient only
    deep = inside & (sdf > BAND)
    core = inside & (sdf > 0.8 * R_PELLET)
    dTdt = np.where(rhos > 0.0, sv / (CP_WOOD * np.maximum(rhos, 1e-30)), 0.0)
    act = sv > 0.0
    return {
        "gain": gain,
        "cells": int(act.sum()),
        "cells_deeper_than_band": int((act & deep).sum()),
        "power_share_beyond_band": float(power[deep].sum() / power.sum()),
        "power_share_core": float(power[core].sum() / power.sum()),
        "mass_share_core": float((rhos * vol)[core].sum() / (rhos * vol)[inside].sum()),
        "dTdt_spread": float(dTdt[act].max() / dTdt[act].min()),
        "dTdt_max": float(dTdt[act].max()),
        "max_step_dT_K": float(dTdt[act].max() * DT),
    }


def main() -> int:
    sdf, inside, solid, rhos, vol = build_field()
    rows = {}
    for support in ("shell", "particle"):
        for weighting in ("cell", "solid"):
            rows["%s/%s" % (support, weighting)] = book(
                sdf, inside, solid, rhos, vol, support, weighting)
    a_sphere = 4.0 * math.pi * R_PELLET ** 2
    payload = {
        "t0_checkpoint": str(CKPT.relative_to(ROOT)),
        "a_s_1_per_m": A_S,
        "band_m": BAND,
        "sphere_area_m2": a_sphere,
        "books": rows,
        "note": ("power shares are of the SAME absorbed total in every row; "
                 "max_step_dT_K uses 0.0025 s step"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "band_support_static.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, row in rows.items():
        print("%-14s cells=%4d deep=%4d  beyond=%.3f core=%.4f  "
              "spread=%8.2f dTdt_max=%9.2f step_dT=%.3f K"
              % (name, row["cells"], row["cells_deeper_than_band"],
                 row["power_share_beyond_band"], row["power_share_core"],
                 row["dTdt_spread"], row["dTdt_max"], row["max_step_dT_K"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
