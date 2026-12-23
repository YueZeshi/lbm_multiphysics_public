"""Can the pressure-density decoupled arms remove the Darcy pressure-drop density step?

Follow-up to density_drag_channel_probe.py (2026-11-07). That report split the
"density gets pulled up many times" symptom into three layers and left one open
question: the TRUE pressure-drop density step (Delta rho = 3*beta*u_lu*L_lu)
is intrinsic to the weakly compressible density arm, so can either of the two
"pressure" formats get rid of it?

Three arms on the SAME open channel (velocity inlet + 5 mm Darcy slab +
outlet_pressure), all through the production SimulationRunner config path:

  density      flowProperties.eqSplit: density (default, historical). rho is
               BOTH the mass density and the pressure carrier: p = cs^2 rho.
  thermal_ctl  same, with the temperature module + gasState armed but the
               p/rho_g ledger OFF. The control for the ledger arm.
  ledger       basic.pressureEvolution: true -- publishes
               p_abs = P0 + k(T)*(rho-1) and rho_g = p_abs/(R T). NO new PDE,
               the lattice rho is unchanged. Needs the temperature module.
  pressure     flowProperties.eqSplit: pressure -- the Lei & Luo m/n split:
               the zeroth moment carries Theta = p/cs^2 and the momentum
               carrier is the CONSTANT eqRefDensity = n. Self-consistent
               assembly requires initialCondition.flow.rho = n AND the
               outlet_pressure rho_Bc = n (Theta_out = n is the reference
               pressure). With rho0 = 1 but n = 10332 the field collapses to
               [0, 4454] -- measured, see the report.

Two matrices:
  --matrix arms   arm {density,thermal_ctl,ledger,pressure} x Dc {0,1e8,1e9,3e9,1e10}
  --matrix ma     arm {density,pressure} x DT {2e-5,1e-5,5e-6,2.5e-6}, Dc=1e9

Ma ladder, two modes (--ma-mode):

  fixed-tau    (default, the numerically usable one) scale the PHYSICAL
               viscosity with DT0/DT so nu_lu = nu_SI*dt/dx^2, hence tau, stay
               constant. Then beta = eps*nu_SI*Dc*dt has nu_SI ~ 1/dt, so
               beta is CONSTANT, u_lu ~ dt and L_lu is fixed:
                   Delta rho ~ dt ~ Ma          (linear)
  fixed-nu-si  hold the real fluid viscosity fixed. Then beta ~ dt,
               u_lu ~ dt, L_lu fixed:
                   Delta rho ~ dt^2 ~ Ma^2      (quadratic)
               BUT tau = 0.5 + 3*nu_lu falls towards 0.5; measured on this
               channel tau <= 0.545 diverges within 100-200 steps. Use short
               legs (--steps 1000) to record the stability boundary only.

Usage:
    .venv/Scripts/python.exe scripts/experiments/density_drag_pressure_arm_probe.py \
        --matrix arms --out tests/docs/experiments/data/density_drag_pressure_arms_2026-11-07.jsonl
    ... --matrix ma --ma-mode fixed-tau --out .../density_drag_ma_fixed_tau_2026-11-07.jsonl
ASCII only (Windows GBK console).
"""
from __future__ import annotations

import argparse
import copy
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
import taichi as ti  # noqa: E402

from LBM.run.runner import SimulationRunner  # noqa: E402

ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)

DX = base.DX
DT0 = 2.0e-5
NU_PHYS = base.NU_PHYS
U_PHYS = base.U_PHYS
EPS = base.EPS
LAYER_LO, LAYER_HI = base.LAYER_LO, base.LAYER_HI
CS2 = 1.0 / 3.0
P0 = 101325.0
R_GAS = 287.0
T_REF = 300.0
RHO_G_REF = P0 / (R_GAS * T_REF)

ARMS = ("density", "thermal_ctl", "ledger", "pressure")
DCS = (0.0, 1.0e8, 1.0e9, 3.0e9, 1.0e10)
MA_DTS = (2.0e-5, 1.0e-5, 5.0e-6, 2.5e-6)
SAMPLE_STEPS = (0, 200, 500, 1000, 2000, 4000, 6000)

THERMAL = {
    "thermalPropertiesFluid": {
        "normalize": {"Trange": [300, 1300]},
        "thermalDiff": {"type": "constant", "value": 2.58e-5},
        "conductivity": {"type": "constant", "value": 0.0258},
        "capacity": {"type": "constant", "value": 1000},
    },
    "thermalPropertiesSolid": {
        "normalize": {"Trange": [300, 1300]},
        "thermalDiff": {"type": "constant", "value": 2.17e-7},
        "conductivity": {"type": "constant", "value": 0.20487},
        "capacity": {"type": "constant", "value": 1500},
    },
}
GAS_STATE = {"referencePressure": P0, "specificGasConstant": R_GAS,
             "referenceTemperature": T_REF}


def lattice_of(dt: float, ma_mode: str) -> dict:
    # fixed-tau: nu_SI grows as 1/dt so nu_lu (and tau) stay at the DT0 value.
    nu_si = NU_PHYS * (DT0 / dt) if ma_mode == "fixed-tau" else NU_PHYS
    nu_lu = nu_si * dt / DX ** 2
    u_lu = U_PHYS * dt / DX
    u_ref = DX / dt
    return {"dt": dt, "nu_si": nu_si, "nu_lu": nu_lu, "u_lu": u_lu,
            "u_ref": u_ref, "tau": 0.5 + 3.0 * nu_lu,
            "beta_per_dc": EPS * nu_lu * DX ** 2, "ma_lu": u_lu}


def analytic_drho(dc: float, lat: dict) -> float:
    return (3.0 * (lat["beta_per_dc"] * dc) * lat["u_lu"]
            * ((LAYER_HI - LAYER_LO) / DX))


def make_cfg(arm: str, dt: float, carrier: float, ma_mode: str,
             bc: str = "outlet_pressure") -> dict:
    cfg = base.make_cfg("ax", bc)
    cfg["timeControl"]["DT"] = dt
    cfg["flowProperties"]["viscosity"]["value"] = lattice_of(dt, ma_mode)["nu_si"]
    if arm == "pressure":
        # Self-consistent gauge book: Theta = n + p'/cs^2 everywhere, and the
        # pressure Dirichlet at the outlet is Theta_out = n (reference state).
        cfg["flowProperties"]["eqSplit"] = "pressure"
        cfg["flowProperties"]["eqRefDensity"] = carrier
        cfg["initialCondition"]["flow"]["rho"] = carrier
        cfg["boundaryCondition"]["up"]["flow"]["rho"] = carrier
    if arm in ("thermal_ctl", "ledger"):
        cfg["module"]["temperature"] = True
        cfg.update(copy.deepcopy(THERMAL))
        cfg["initialCondition"]["thermal"] = {"T": 300, "TF": 300, "TS": 300}
        cfg["flowProperties"]["gasState"] = dict(GAS_STATE)
        if arm == "ledger":
            cfg["basic"]["pressureEvolution"] = True
    return cfg


def build(arm: str, dc: float, dt: float, carrier: float, ma_mode: str):
    cfg = make_cfg(arm, dt, carrier, ma_mode)
    log = logging.getLogger("rho_drag_arm")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    # runner.run() normally sets this; probes that drive lb.step() themselves
    # must seed it before _load_all (load_time_and_output_control reads it).
    r.mode = "production"
    r._load_all(False)
    r._load_initial(None)
    lb = r.lb
    solid = np.zeros(lb.solid.shape, dtype=np.float32)
    coef = np.zeros(lb.coefDarcy.shape, dtype=np.float32)
    j0, j1 = int(LAYER_LO / DX), int(LAYER_HI / DX)
    solid[:, j0:j1] = 1.0 - EPS
    coef[:, j0:j1] = dc * DX ** 2
    lb.solid.from_numpy(solid)
    lb.coefDarcy.from_numpy(coef)
    lb.init_simulation()
    return lb


def read(lb, scale: float) -> dict:
    row = base.read(lb, "ax")
    # Normalise by the carrier so density-arm rho and pressure-arm Theta are
    # directly comparable as RELATIVE fluctuations.
    row["rho_rel_min"] = row["rho_min"] / scale
    row["rho_rel_max"] = row["rho_max"] / scale
    row["rho_rel_span"] = row["rho_span"] / scale
    row["mass_rel"] = row["mass"] / scale
    row["rho_up_rel"] = row["rho_up"] / scale
    row["rho_down_rel"] = row["rho_down"] / scale
    if bool(getattr(lb, "_pres_on", False)) and hasattr(lb, "_p_abs"):
        pa = np.asarray(lb._p_abs.to_numpy(), dtype=np.float64)
        rg = np.asarray(lb._p_rho_g.to_numpy(), dtype=np.float64)
        row["p_abs_min"] = float(pa.min())
        row["p_abs_max"] = float(pa.max())
        row["p_abs_span_pa"] = float(pa.max() - pa.min())
        row["rho_g_min"] = float(rg.min())
        row["rho_g_max"] = float(rg.max())
        row["rho_g_rel_span"] = float((rg.max() - rg.min()) / max(rg.mean(), 1e-30))
    return row


def run_leg(arm: str, dc: float, dt: float, steps: int, carrier: float,
            ma_mode: str) -> dict:
    lat = lattice_of(dt, ma_mode)
    scale = carrier if arm == "pressure" else 1.0
    lb = build(arm, dc, dt, carrier, ma_mode)
    samples = []
    ladder = [x for x in SAMPLE_STEPS if x <= steps]
    if not ladder or ladder[-1] != steps:
        ladder.append(steps)
    for n in range(steps + 1):
        if n in ladder:
            row = read(lb, scale)
            row["step"] = n
            samples.append(row)
            if not row["finite"]:
                break
        if n < steps:
            lb.step()
    return {"arm": arm, "dc": float(dc), "carrier": scale, "steps": steps,
            "ma_mode": ma_mode, "beta": lat["beta_per_dc"] * dc,
            "analytic_drho": analytic_drho(dc, lat),
            "dp_pa_lu": analytic_drho(dc, lat) * lat["u_ref"] ** 2 * CS2,
            "rho_g_ref": RHO_G_REF, "samples": samples, **lat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", choices=("arms", "ma", "all"), default="arms")
    ap.add_argument("--ma-mode", choices=("fixed-tau", "fixed-nu-si"),
                    default="fixed-tau")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--carrier", type=float, default=1.0,
                    help="eqRefDensity n for the pressure arm (IC/outlet pinned to n)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    legs: list[tuple[str, float, float]] = []
    if args.matrix in ("arms", "all"):
        legs += [(a, d, DT0) for a in ARMS for d in DCS]
    if args.matrix in ("ma", "all"):
        legs += [(a, 1.0e9, dt) for a in ("density", "pressure") for dt in MA_DTS]

    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for arm, dc, dt in legs:
            try:
                rec = run_leg(arm, dc, dt, args.steps, args.carrier, args.ma_mode)
                line = json.dumps(rec, sort_keys=True)
            except Exception as exc:
                line = json.dumps({"arm": arm, "dc": dc, "dt": dt,
                                   "ma_mode": args.ma_mode,
                                   "error": "%s: %s" % (type(exc).__name__,
                                                        str(exc)[:500])},
                                  sort_keys=True)
            print("PRESLEG " + line, flush=True)
            if out:
                out.write(line + "\n")
                out.flush()
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
