"""G4 static-invariance probe: uniform Theta, NO throughflow, both arms, f32/f64.

Role:
    Measure whether a uniform Theta field with zero velocity is an exact fixed
    point of the ax split (pressure) arm and of the reference density arm.
    Prints, per step, the Theta drift, the zeroth/first moment closures and the
    drift expressed in ulp of Theta (the G4 gate needs that ratio printed so the
    threshold is auditable rather than arbitrary).
Callers:
    tests/axisym/test_ax_pressure_format.py (G4 legs, subprocess).

Usage:
    PYTHONPATH=src python scripts/experiments/ax_pressure_g4_static.py <arm> <steps> [n]
    arm in {pressure, density}; G4_FP64=1 runs with default_fp=ti.f64.

Why "no throughflow": with an inlet velocity or a pressure drop the field is not
static by construction, so a static test must zero both.  This is the G4 gate.
"""
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "h1probe", ROOT / "scripts" / "experiments" / "ax_pressure_h1_darcy.py")
H1 = importlib.util.module_from_spec(spec)
sys.modules["h1probe"] = H1
spec.loader.exec_module(H1)

from LBM.config._config_loader import _load_eq_split  # noqa: E402
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

NR, NZ, DX, DT = H1.NR, H1.NZ, H1.DX, H1.DT
# Gauge reference state (Lead ④ ruling; the ax init now REFUSES the
# absolute-pressure book, see `_check_pressure_arm_gauge`): the carrier n is the
# ambient-pressure carrier THETA_ABS and Theta = THETA_ABS + p'/cs^2.  A uniform
# gauge offset THETA_PRIME (> 0) keeps the double-book `(Theta - n)` term alive so
# the moment-book teeth stay measurable; G4_GAUGE=0 restores the legacy book for
# archaeology only (it now trips the init guard on purpose).
GAUGE = os.environ.get("G4_GAUGE", "1") == "1"
THETA_PRIME = 4830.0                     # 100 Pa expressed in Theta units
THETA = (H1.THETA_ABS + THETA_PRIME) if GAUGE else 4811.0
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
ARM = sys.argv[1] if len(sys.argv) > 1 else "pressure"
N = float(sys.argv[3]) if len(sys.argv) > 3 else (H1.THETA_ABS if GAUGE else 1.0)
FP64 = os.environ.get("G4_FP64") == "1"


def _ulp(x):
    """ulp of x at the working precision (f32 or f64), relative."""
    return float(np.spacing(np.float32(x)) if not FP64 else np.spacing(np.float64(x))) / abs(x)


def build(arm, n):
    ti.init(arch=ti.cpu, offline_cache=False,
            default_fp=ti.f64 if FP64 else ti.f32)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(H1.NU)
    s.solid.fill(1.0 - H1.POROSITY)
    # Free the two z-face rows: `apply_flow_BC` guards the inlet/outlet stamp
    # with `solid[i, j] <= 0` (src/LBM/LBM_ax/_flow.py), so a uniform porous fill
    # silently disables the closure and the fixture degenerates to the periodic
    # z wrap.  The guard itself is production semantics and stays untouched.
    _sm = s.solid.to_numpy()
    _sm[:, 0] = 0.0
    _sm[:, H1.NZ - 1] = 0.0
    s.solid.from_numpy(_sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([H1.T_REF, H1.T_REF + 1700.0])
    s.set_solid_Trange([H1.T_REF, H1.T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, H1.DC)
    s.set_gas_state(H1.P0, H1.R_GAS, H1.T_REF)
    flow_cfg = {"eqSplit": arm}
    if arm == "pressure":
        flow_cfg["eqRefDensity"] = float(n)
    _load_eq_split(flow_cfg, s, logging.getLogger("g4"))
    s.set_rho_BC_value(2, THETA)
    s.set_rho_BC_value(3, THETA)
    s.bc_v[2] = (0.0, 0.0, 0.0)          # NO throughflow: static test
    s.rho.fill(THETA)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


def moments(s):
    G = s.G_comp.to_numpy().astype(np.float64)
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)
    e = s.e9.to_numpy()[:, :2].astype(np.float64)
    sumf = G.sum(axis=2)
    mr = (G * e[:, 0][None, None, :]).sum(axis=2)
    mz = (G * e[:, 1][None, None, :]).sum(axis=2)
    theta_mom = sumf / r[:, None]
    n_eff = (s.flow.LBM._p_eq_rho0 if s.flow.LBM._p_eq_split_pressure else 1.0)
    err_th = np.abs(theta_mom - rho) / np.abs(rho)
    carrier = np.full_like(rho, n_eff) if s.flow.LBM._p_eq_split_pressure else rho
    scale = np.maximum(np.abs(r[:, None] * carrier), 1e-30)
    err_mr = np.abs(mr - r[:, None] * carrier * v[:, :, 0]) / scale
    err_mz = np.abs(mz - r[:, None] * carrier * v[:, :, 1]) / scale
    return dict(theta=rho, err_th=err_th, err_mr=err_mr, err_mz=err_mz, v=v, r=r)


def report(s, tag):
    m = moments(s)
    per_row = []
    for i in range(NR):
        per_row.append(dict(row=i, r=float(m["r"][i]),
                            theta=float(m["theta"][i].mean()),
                            err_th=float(m["err_th"][i].max()),
                            err_mr=float(m["err_mr"][i].max()),
                            err_mz=float(m["err_mz"][i].max())))
    ulp_rel = _ulp(THETA)
    drift = float(np.abs(m["theta"] - THETA).max() / THETA)
    out = dict(tag=tag, arm=ARM, n=N, fp="f64" if FP64 else "f32",
               steps=int(s._step_count) if hasattr(s, "_step_count") else -1,
               theta_min=float(m["theta"].min()), theta_max=float(m["theta"].max()),
               theta_drift=drift, ulp_rel=ulp_rel, drift_in_ulp=drift / ulp_rel,
               err_th_max=float(m["err_th"].max()),
               err_mr_max=float(m["err_mr"].max()),
               err_mz_max=float(m["err_mz"].max()),
               vr_absmax=float(np.abs(m["v"][:, :, 0]).max()),
               vz_absmax=float(np.abs(m["v"][:, :, 1]).max()),
               finite=bool(np.isfinite(m["theta"]).all() and np.isfinite(m["v"]).all()),
               per_row=per_row)
    print("G4 %s arm=%s fp=%s th_drift=%.3e ulp_rel=%.3e drift_ulp=%.2f errTh=%.3e "
          "errMr=%.3e errMz=%.3e vr=%.3e vz=%.3e fin=%s"
          % (tag, out["arm"], out["fp"], out["theta_drift"], out["ulp_rel"],
             out["drift_in_ulp"], out["err_th_max"], out["err_mr_max"],
             out["err_mz_max"], out["vr_absmax"], out["vz_absmax"], out["finite"]))
    return out


s = build(ARM, N)
rows = [report(s, "ic")]
for k in range(STEPS):
    s.step()
    if k < 3 or k == STEPS - 1:
        rows.append(report(s, "step%d" % (k + 1)))
    if not rows[-1]["finite"]:
        print("G4 STOPPED: non-finite at step", k + 1)
        break
last = rows[-1]
print("G4_SUMMARY " + json.dumps({k: v for k, v in last.items() if k != "per_row"},
                                 sort_keys=True))
print("G4_PER_ROW " + json.dumps(last["per_row"]))
