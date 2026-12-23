"""Species-vs-density audit for an axisymmetric run (read-only).

Why this exists
---------------
The gas ledger in the paper is written on `rho` (the mixture density).  That book closes
to 0.25 % on cf_t03_2026-12-02/T736_p3, which is why nobody noticed that the transported
species inventory does **not** add up to rho: at 650 s the three fluid species carry
97.6 % of rho, the deficit is smeared over the whole domain, and the inert carrier (N2,
no source term) is short of its own through-flow.

AX stores `sp_S` as a MASS FRACTION Y, while the D2Q5 populations carry the ABSOLUTE
concentration phi = rho*Y (H = r*phi).  Comparing `sum(sp_S)` directly with `rho` mixes
two units; the rho-consistent diagnostic must compare `sum(phi)` with `rho`.  Both are
reported below so a unit mistake cannot hide again.

The root cause of the remaining deficit is over-determination, not a leak in the
transport: the solver imposes

  (a) rho from the flow solve (continuity + source),
  (b) every fluid species by its own advection-diffusion + source,
  (c) a fixed mass fraction at the velocity inlet (`chemical: fixedValue N2: 1.0`),

and `diffusionForm: concentration` (the AX default, kept for archive compatibility) has
no mechanism that would restore Sum(phi_k) = rho.  Before the 2026-12-03 fix, the
fixedValue reservoir re-seeded g with Y alone instead of rho*Y, so a prescribed Y=1 at
rho_in=1.017 was transported as phi=1 and read back as Y=0.983; the deficit then rode
through the whole domain.  `mass_fraction` diffusion is a separate constitutive change
and is not implied by this boundary correction.

Usage (LBM venv, repo root):
    python -X utf8 scripts/experiments/audit_species_density_gap.py \
        --case runs/cf_t03_2026-12-02/ckpt_T736_p3 [--json _tmp/species_audit.json]

Read-only: writes only the optional JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

DX = 1.0e-3          # m
DT = 2.5e-3          # s
FLUID_SPECIES = ("N2", "tar", "syngas")
GAP_WARN_PCT = 0.5   # below this the species book may be called rho-consistent


def _step_time(path: str) -> float:
    stem = os.path.basename(path).split(".")[0]
    return int(stem.split("_")[1]) * DT


def _phi(z: np.lib.npyio.NpzFile, name: str, r: np.ndarray) -> np.ndarray:
    """Absolute concentration phi = sum(g_q)/r for one fluid species."""
    h = z[f"specie_{name}_g_0"]
    for q in range(1, 5):
        h = h + z[f"specie_{name}_g_{q}"]
    return h / r[:, None]


def audit(case: str) -> dict:
    files = sorted(glob.glob(os.path.join(case, "step_*.npz")))
    if len(files) < 2:
        raise SystemExit(f"need >=2 checkpoints in {case}")
    first = np.load(files[0])
    nr = first["rho"].shape[0]
    r = (np.arange(nr) + 0.5) * DX
    vol = (2.0 * np.pi * r * DX) * DX        # cell volume
    ring = 2.0 * np.pi * r * DX ** 2 / DT    # Σ S·v·ring is a face flux

    t, rho_inv, phi_inv = [], [], []
    phi_in_f, phi_out_f = [], []
    rho_in_f, rho_out_f = [], []
    per_sp_inv = {k: [] for k in FLUID_SPECIES}
    y_sum = []
    for p in files:
        z = np.load(p)
        t.append(_step_time(p))
        phi_fields = {k: _phi(z, k, r) for k in FLUID_SPECIES}
        phi_field = sum(phi_fields.values())
        y_field = sum(z[f"specie_{k}_S"] for k in FLUID_SPECIES)
        rho_inv.append(float(np.sum(z["rho"] * vol[:, None])))
        phi_inv.append(float(np.sum(phi_field * vol[:, None])))
        y_sum.append(float(y_field.mean()))
        for k in FLUID_SPECIES:
            per_sp_inv[k].append(float(np.sum(phi_fields[k] * vol[:, None])))
        v_in = np.maximum(z["v"][:, 0, 1], 0.0)     # inflow = low-face, v_z > 0
        v_out = z["v"][:, -1, 1]
        rho_in_f.append(float(np.sum(z["rho"][:, 0] * v_in * ring)))
        phi_in_f.append(float(np.sum(phi_field[:, 0] * v_in * ring)))
        rho_out_f.append(float(np.sum(z["rho"][:, -1] * v_out * ring)))
        phi_out_f.append(float(np.sum(phi_field[:, -1] * v_out * ring)))

    t = np.asarray(t)
    dt = np.diff(t)

    def cum(y):
        y = np.asarray(y, dtype=float)
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * dt))

    gap = 100.0 * (np.asarray(rho_inv) - np.asarray(phi_inv)) / np.asarray(rho_inv)
    return {
        "case": os.path.abspath(case),
        "frames": len(files),
        "t_end": float(t[-1]),
        "gap_pct_first": float(gap[0]),
        "gap_pct_last": float(gap[-1]),
        "gap_pct_max": float(gap.max()),
        "gap_pct_min": float(gap.min()),
        "gap_pct_trace": {float(tt): float(g) for tt, g in zip(t, gap)},
        "rho_throughflow": cum(rho_in_f),
        "species_throughflow": cum(phi_in_f),
        "inlet_deficit": cum(rho_in_f) - cum(phi_in_f),
        "rho_out": cum(rho_out_f),
        "species_out": cum(phi_out_f),
        "inlet_composition": float(phi_in_f[-1] / rho_in_f[-1]),
        "outlet_composition": float(phi_out_f[-1] / rho_out_f[-1]),
        "mass_fraction_sum_trace": {float(tt): float(y) for tt, y in zip(t, y_sum)},
        "mass_fraction_sum_last": float(y_sum[-1]),
        "mass_fraction_sum_min": float(min(y_sum)),
        "mass_fraction_sum_max": float(max(y_sum)),
        "inventory": {k: v[0] for k, v in per_sp_inv.items()},
        "inventory_last": {k: v[-1] for k, v in per_sp_inv.items()},
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="runs/cf_t03_2026-12-02/ckpt_T736_p3")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    res = audit(args.case)

    print(f"case        : {res['case']}")
    print(f"frames      : {res['frames']}   t = 0 .. {res['t_end']:.1f} s")
    print()
    print("Absolute species concentration phi=Sum(g)/r vs rho, whole domain:")
    print(f"  gap  min/max  : {res['gap_pct_min']:+.2f} % / {res['gap_pct_max']:+.2f} %")
    print(f"  gap  at end   : {res['gap_pct_last']:+.2f} %")
    print("  trace         : " + "  ".join(
        f"{tt:.0f}s:{g:+.2f}%" for tt, g in res["gap_pct_trace"].items()
        if round(tt) % 100 == 0))
    print(f"  Sum(Y) at end : {res['mass_fraction_sum_last']:.4f}  "
          f"(mass-fraction diagnostic, NOT the gap above)")
    print()
    print("Inlet face (composition = Sum phi / rho):")
    print(f"  rho throughflow     : {res['rho_throughflow']:.5e}")
    print(f"  species throughflow : {res['species_throughflow']:.5e}")
    print(f"  deficit (rho - SumS): {res['inlet_deficit']:+.5e}")
    print(f"  instantaneous comp. : {res['inlet_composition']:.4f}  "
          f"(1.0 = composition exactly tracked)")
    print(f"  outlet comp.        : {res['outlet_composition']:.4f}")
    print()
    print("Per-species absolute inventory (first -> last frame):")
    for k in FLUID_SPECIES:
        print(f"  {k:22s} {res['inventory'][k]:.6e} -> {res['inventory_last'][k]:.6e}")
    print()
    bad = abs(res["gap_pct_last"]) > GAP_WARN_PCT
    print(("VERDICT: species inventory is NOT rho-consistent "
           f"(|gap| = {abs(res['gap_pct_last']):.2f} % > {GAP_WARN_PCT} %); "
           "do not claim species-level mass closure on this case.")
          if bad else
          f"VERDICT: species inventory tracks rho within {GAP_WARN_PCT} %; "
          "species-level closure is quotable with the usual caveats.")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"json -> {args.json}")
    return 0 if not bad else 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
