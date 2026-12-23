"""Capture flow-field snapshots for the strong-Darcy density study (2026-11-07).

Companion to density_drag_channel_probe.py / density_drag_pressure_arm_probe.py.
Those probes recorded SCALARS (mass, span, bulk u). This one records the FULL
2D fields so the density step, the pile-up and the velocity freeze can be
SEEN instead of inferred from a table.

All snapshots are stored in one .npz + one meta.json under
tests/docs/experiments/data/. Arrays are oriented (n_stream, n_cross):
  AX  rho is (nr, nz) -> transposed to (nz, nr); u_z = v[..., 1]
  2D  rho is (nx, ny) -> already (stream, cross); u_x = v[..., 0]
so every leg has the same layout and the viewer needs no format branches.

Legs (Dc = 1e9 throughout, the point where the pressure-drop step is ~0.54):

  ax_pressure   AX, outlet_pressure                 - healthy reference
  ax_conv_off   AX, outlet_convective, switch OFF  - the unbounded pile-up
  ax_conv_on    AX, outlet_convective, switch ON   - fixed, == pressure leg
  ax_dh_on      AX, darcy-high lane + switch ON    - radial artefact removed
  2d_pressure   2D,  outlet_pressure               - format control
  ax_lowma      AX, DT/8 with nu_SI scaled (tau fixed) - Ma ladder
  ax_eqsplit    AX, flowProperties.eqSplit=pressure - carrier-split arm

Usage:
    .venv/Scripts/python.exe scripts/experiments/viz_density_drag_capture.py
    ... --steps 10000 --out tests/docs/experiments/data/
ASCII only (Windows GBK console).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

import density_drag_channel_probe as base  # noqa: E402
import numpy as np  # noqa: E402

from LBM.run.runner import SimulationRunner  # noqa: E402

DX = base.DX
DT0 = base.DT
NU_PHYS = base.NU_PHYS
EPS = base.EPS
LAYER_LO, LAYER_HI = base.LAYER_LO, base.LAYER_HI
DC = 1.0e9

# (id, label, group, fmt, bc, lane, conserve, arm, dt, scale_nu)
LEGS = (
    ("ax_pressure", "AX · outlet_pressure（健康基线）", "bc",
     "ax", "outlet_pressure", "bare", False, None, DT0, False),
    ("ax_conv_off", "AX · outlet_convective OFF（缺陷）", "bc",
     "ax", "outlet_convective", "bare", False, None, DT0, False),
    ("ax_conv_on", "AX · outlet_convective ON（修复）", "bc",
     "ax", "outlet_convective", "bare", True, None, DT0, False),
    ("ax_dh_on", "AX · darcy-high + ON", "bc",
     "ax", "outlet_convective", "darcy-high", True, None, DT0, False),
    ("2d_pressure", "2D · outlet_pressure（格式对照）", "arm",
     "2d", "outlet_pressure", "bare", False, None, DT0, False),
    ("ax_lowma", "AX · Ma/8（保 τ）", "arm",
     "ax", "outlet_pressure", "bare", False, None, DT0 / 8.0, True),
    ("ax_eqsplit", "AX · eqSplit: pressure", "arm",
     "ax", "outlet_pressure", "bare", False, "pressure", DT0, False),
)


def leg_spec(leg_id: str) -> dict:
    keys = ("id", "label", "group", "fmt", "bc", "lane", "conserve",
            "arm", "dt", "scale_nu")
    for row in LEGS:
        if row[0] == leg_id:
            return dict(zip(keys, row))
    raise KeyError(leg_id)


def build(leg: dict):
    """One装配 path for every leg: production SimulationRunner config + index stamp."""
    fmt = leg["fmt"]
    bc = leg["bc"]
    cfg = base.make_cfg(fmt, bc, lane=leg["lane"], conserve=leg["conserve"])
    cfg["timeControl"]["DT"] = leg["dt"]
    nu_si = NU_PHYS * (DT0 / leg["dt"]) if leg["scale_nu"] else NU_PHYS
    cfg["flowProperties"]["viscosity"]["value"] = nu_si
    if leg["arm"] == "pressure":
        # Self-consistent gauge: IC rho and outlet rho_Bc must BOTH equal n.
        cfg["flowProperties"]["eqSplit"] = "pressure"
        cfg["flowProperties"]["eqRefDensity"] = 1.0
        cfg["initialCondition"]["flow"]["rho"] = 1.0
        cfg["boundaryCondition"]["up"]["flow"]["rho"] = 1.0
    log = logging.getLogger("rho_drag_viz")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r.mode = "production"
    r._load_all(False)
    r._load_initial(None)
    lb = r.lb
    solid = np.zeros(lb.solid.shape, dtype=np.float32)
    coef = np.zeros(lb.coefDarcy.shape, dtype=np.float32)
    j0, j1 = int(LAYER_LO / DX), int(LAYER_HI / DX)
    dc_lu = DC * DX ** 2
    if fmt == "ax":
        solid[:, j0:j1] = 1.0 - EPS
        coef[:, j0:j1] = dc_lu
    else:
        solid[j0:j1, ...] = 1.0 - EPS
        coef[j0:j1, ...] = dc_lu
        # LBM2D darcy_force dispatches on poro_model (default SPHERICAL/Ergun).
        from LBM.util.flag import PORO_MODEL
        lb.poro_model = PORO_MODEL.DARCY
    lb.solid.from_numpy(solid)
    lb.coefDarcy.from_numpy(coef)
    lb.init_simulation()
    return lb


def snap(lb, leg: dict) -> dict:
    """Return (n_stream, n_cross) float32 fields."""
    fmt = leg["fmt"]
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    while rho.ndim > 2 and rho.shape[-1] == 1:
        rho = rho[..., 0]
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    while solid.ndim > 2 and solid.shape[-1] == 1:
        solid = solid[..., 0]
    if fmt == "ax":
        # v is (nr, nz, 3): 0=u_r, 1=u_z (verified in plot_ax_flowfield_strip.py)
        uz, ur = v[..., 1], v[..., 0]
        rho, uz, ur, solid = rho.T, uz.T, ur.T, solid.T
    else:
        # v is (nx, ny[, 1], 3): 0=u_x, 1=u_y
        uz = np.asarray(v[..., 0]).squeeze()
        ur = np.asarray(v[..., 1]).squeeze()
    return {"rho": _f32(rho), "uz": _f32(uz), "ur": _f32(ur),
            "solid": _f32(solid)}


def _f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--ladder", default="0,500,2000,5000,10000")
    ap.add_argument("--out", default="tests/docs/experiments/data")
    ap.add_argument("--only", default="", help="comma list of leg ids (smoke)")
    args = ap.parse_args()

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    ladder = [int(x) for x in args.ladder.split(",") if int(x) <= args.steps]
    if ladder[-1] != args.steps:
        ladder.append(args.steps)
    want = set(x for x in args.only.split(",") if x)

    blob: dict[str, np.ndarray] = {}
    meta = {"dx": DX, "layer_lo": LAYER_LO, "layer_hi": LAYER_HI,
            "dc": DC, "eps": EPS, "steps": args.steps, "ladder": ladder,
            "legs": [], "units": {"rho": "lattice density (1 = rho_ref)",
                                  "uz": "lattice units; x u_ref to get m/s",
                                  "ur": "lattice units; x u_ref to get m/s",
                                  "solid": "solid volume fraction"}}
    for row in LEGS:
        leg = leg_spec(row[0])
        if want and leg["id"] not in want:
            continue
        print("CAPTURE %s ..." % leg["id"], flush=True)
        lb = build(leg)
        u_ref = DX / leg["dt"]
        rec = {"id": leg["id"], "label": leg["label"], "group": leg["group"],
               "fmt": leg["fmt"], "bc": leg["bc"], "lane": leg["lane"],
               "conserve": leg["conserve"], "arm": leg["arm"],
               "dt": leg["dt"], "u_ref": u_ref, "scale_nu": leg["scale_nu"],
               "analytic_drho": 3.0 * base.beta_of(DC) * (base.U_PHYS * leg["dt"] / DX)
               * ((LAYER_HI - LAYER_LO) / DX)
               * ((DT0 / leg["dt"]) if leg["scale_nu"] else 1.0),
               "samples": []}
        for n in range(args.steps + 1):
            if n in ladder:
                fields = snap(lb, leg)
                key = "%s/%06d" % (leg["id"], n)
                for name, arr in fields.items():
                    blob["%s/%s" % (key, name)] = arr
                scalar = base.read(lb, leg["fmt"])
                scalar["step"] = n
                scalar["t_phys"] = n * leg["dt"]
                rec["samples"].append(scalar)
                print("  step %-6d mass=%.5f rho=[%.4f,%.4f] u=%.6f finite=%s"
                      % (n, scalar["mass"], scalar["rho_min"],
                         scalar["rho_max"], scalar["u_bulk"], scalar["finite"]),
                      flush=True)
                if not scalar["finite"]:
                    break
            if n < args.steps:
                lb.step()
        rec["shape"] = list(fields["rho"].shape)
        meta["legs"].append(rec)
        del lb

    stem = "density_drag_flowfields_2026-11-07"
    np.savez_compressed(outdir / (stem + ".npz"), **blob)
    (outdir / (stem + ".json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SAVED %s (%d arrays) + %s" % (stem + ".npz", len(blob),
                                         stem + ".json"), flush=True)


if __name__ == "__main__":
    main()
