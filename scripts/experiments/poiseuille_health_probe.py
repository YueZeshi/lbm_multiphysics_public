"""Poiseuille health check: clean kernel baseline vs production config path.

The user reported "the flow simulation has a big problem" and asked to start
with Poiseuille. There are TWO different flow paths in this repo and they are
rarely compared on the same ruler:

  family=kernel : direct solver construction, x/z periodic + wall + uniform
                 body force. This is what the literature acceptance gates use
                 (tests/flow/test_validation_poiseuille_2d.py,
                  tests/axisym/strict/test_guo2009_poiseuille_acceptance.py).
                 No inlet/outlet BC at all, so it cannot expose BC defects.

  family=config : SimulationRunner + YAML dict, velocity inlet + pressure (or
                 convective) outlet, exactly the path the qz350 / density_drag
                 channel cases use. Fully developed pipe flow must converge to
                     AX : u(r) = 2*U_mean*(1 - (r/R)^2)
                     2D : u(y) = 1.5*U_mean*(1 - (2y/H)^2)
                 so amplitude AND shape are both falsifiable, and inlet/outlet
                 fluxes must balance.

Extra legs isolate the suspected culprits: porous module ON with zero drag,
porous slab with Darcy drag, outlet_convective OFF/ON (mass-conserving closure),
and the darcy-high lane. A fully-periodic uniform-force box measures the Guo
force momentum-injection rate d<u>/dt / g (the repo's gold criterion, see
tests/docs/experiments/2d_force_momentum_gold_2026-09-14.md).

Usage:
    .venv/Scripts/python.exe scripts/experiments/poiseuille_health_probe.py \
        --matrix smoke --out _tmp/poi_smoke.jsonl
    ... --matrix full --out tests/docs/experiments/data/poiseuille_health_2026-11-07.jsonl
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

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)

# ---------------------------------------------------------------------------
# Shared lattice working point (matches density_drag_channel_probe.py).
# DX=0.1 mm, DT=20 us -> u_ref=5 m/s; NU_PHYS=1.5e-5 -> nu_lu=0.03 (tau=0.59)
# A second, faster-diffusing point nu_lu=0.1 (tau=0.8) is used for the
# developing-flow legs so they reach steady state in a sane number of steps.
# ---------------------------------------------------------------------------
DX = 1.0e-4
DT = 2.0e-5
U_PHYS = 0.1
R_TUBE = 0.002          # 2 mm radius -> nr = 20
LZ = 0.010              # 10 mm -> nz = 100
EPS = 0.8
LAYER_LO, LAYER_HI = 0.0025, 0.0075
U_LU = U_PHYS * DT / DX
U_REF = DX / DT

NU_LU_FAST = 0.1        # tau = 0.8
NU_LU_PROD = 0.03       # tau = 0.59, production density_drag point


def nu_phys_of(nu_lu: float) -> float:
    return nu_lu * DX * DX / DT


# ---------------------------------------------------------------------------
# Kernel family (no config, no inlet/outlet BC)
# ---------------------------------------------------------------------------
def kernel_force_box(fmt: str, nu_lu: float, force: float, steps: int = 200,
                     axis_wall: bool = False):
    """Fully periodic uniform body force: d<u>/dt must equal g (ratio 1.0).

    Repo gold criterion: 2D with full-weight Guo source gives 1.00000;
    the legacy (1-omega/2) weight gives 0.23075. 3D/AX were reported as
    unswitched legacy (0.23076) -- this leg checks that on the current tree.
    """
    from LBM.LBM2D import LBM2DSolver
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, ForceModel

    n = 20
    if fmt == "2d":
        s = LBM2DSolver(n, n, 1, 1.0, 1.0, "poi_force_box_2d")
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.periodic)
        s.set_BC(3, BC_FLOW.periodic)
        s.set_viscosity(nu_lu)
        s.force_term_model = ForceModel.GUO
        s.ext_f[None] = ti.Vector([force, 0.0, 0.0])
        s.init_simulation()
        comp = 0
    else:
        s = LBM2DAxialSolver(Lx=float(n), Ly=float(n), nz=n, dx=1.0, dt=1.0)
        s.eos = 1
        # All-periodic is not a legitimate axisymmetric box (r=0 must mirror);
        # keep it as a diagnostic and also run the physical axis+wall variant.
        s.bc = ([BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
                if axis_wall else [BC_FLOW.periodic] * 4)
        s.visco = nu_lu
        s.ext_f[None] = ti.Vector([0.0, force, 0.0])
        s.rho.fill(1.0)
        s.v_raw.fill(0.0)
        s.v.fill(0.0)
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
        comp = 1
    u0 = _mean_stream(s, fmt, comp)
    r0 = _ring_mean_stream(s, fmt, comp)
    for _ in range(steps):
        s.step()
    u1 = _mean_stream(s, fmt, comp)
    r1 = _ring_mean_stream(s, fmt, comp)
    omega = 1.0 / (3.0 * nu_lu + 0.5)
    return {
        "slope_over_g": (u1 - u0) / (steps * force),
        "ring_slope_over_g": (r1 - r0) / (steps * force),
        "omega": omega,
        "legacy_weight": 1.0 - omega / 2.0,
        "u0": u0, "u1": u1, "r0": r0, "r1": r1,
    }


def _ring_mean_stream(s, fmt: str, comp: int) -> float:
    """Volume-averaged axial velocity (AX needs the r weighting)."""
    v = np.asarray(s.v.to_numpy(), dtype=np.float64)
    if fmt == "2d":
        return float(v[..., 0, :][..., comp].mean())
    u = v[..., comp]
    nr, nz = u.shape
    r = (np.arange(nr, dtype=float) + 0.5)[:, None]
    return float((r * u).sum() / (r.sum() * nz))


def _mean_stream(s, fmt: str, comp: int) -> float:
    v = np.asarray(s.v.to_numpy(), dtype=np.float64)
    if fmt == "ax":
        return float(v[..., comp].mean())
    return float(v[..., 0, :][..., comp].mean())


def kernel_poiseuille(fmt: str, nu_lu: float, force: float, steps: int):
    """Periodic streamwise + no-slip walls, driven to steady state."""
    from LBM.LBM2D import LBM2DSolver
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL, ForceModel

    if fmt == "2d":
        nx, ny = 40, 20
        s = LBM2DSolver(nx, ny, 1, 1.0, 1.0, "poi_kernel_2d")
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_viscosity(nu_lu)
        s.force_term_model = ForceModel.GUO
        s.ext_f[None] = ti.Vector([force, 0.0, 0.0])
        s.init_simulation()
        for _ in range(steps):
            s.step()
        v = np.asarray(s.v.to_numpy(), dtype=np.float64)[..., 0, :]
        prof = v[nx // 2, :, 0]
        # on-grid walls: H = ny-1, node centres y = j - (ny-1)/2
        y = np.arange(ny, dtype=float) - (ny - 1) / 2.0
        rho = np.asarray(s.rho.to_numpy(), dtype=np.float64)
        mass_drift = abs(rho.sum() - nx * ny) / (nx * ny)
        ana_umax = force * (ny - 1) ** 2 / (8.0 * nu_lu)
        x2 = y ** 2
        H_eff = ny - 1
    else:
        nr, nz = 40, 20
        s = LBM2DAxialSolver(
            Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.BGK,
        )
        s.eos = 1
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
        s.visco = nu_lu
        s.ext_f[None] = ti.Vector([0.0, force, 0.0])
        s.rho.fill(1.0)
        s.v_raw.fill(0.0)
        s.v.fill(0.0)
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
        for _ in range(steps):
            s.step()
        vv = np.asarray(s.v.to_numpy(), dtype=np.float64)
        prof = vv[:, 1:-1, 1].mean(axis=1)
        rc = np.arange(nr, dtype=float) + 0.5
        rho = np.asarray(s.rho.to_numpy(), dtype=np.float64)
        mass_drift = abs(rho.sum() - nr * nz) / (nr * nz)
        ana_umax = force * nr ** 2 / (4.0 * nu_lu)
        x2 = rc ** 2
        H_eff = nr
    fit = np.column_stack([np.ones(len(prof)), -x2])
    (a, b), *_ = np.linalg.lstsq(fit, prof, rcond=None)
    pred = fit @ np.array([a, b])
    ss_res = float(((prof - pred) ** 2).sum())
    ss_tot = float(((prof - prof.mean()) ** 2).sum())
    nu_eff = force / (2.0 * b) if fmt == "2d" else force / (4.0 * b)
    return {
        "umax_fit": float(a), "umax_ana": float(ana_umax),
        "umax_ratio": float(a / ana_umax),
        "umax_node": float(prof.max()),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "nu_eff": float(nu_eff), "nu_eff_ratio": float(nu_eff / nu_lu),
        "r_eff": float(np.sqrt(a / b)) if b > 0 else 0.0,
        "h_eff": float(H_eff),
        "mass_drift": float(mass_drift),
        "profile": [float(x) for x in prof],
        "finite": bool(np.isfinite(prof).all()),
    }


# ---------------------------------------------------------------------------
# Config family (SimulationRunner, the production path)
# ---------------------------------------------------------------------------
def make_cfg(fmt: str, bc: str, porous: str, lane: str, conserve: bool,
             nu_lu: float, inlet_profile: str = "uniform") -> dict:
    axisym = fmt == "ax"
    basic = {"units": "si", "name": "poiseuille_health", "dimension": 2,
             "axisym": axisym, "arch": "cpu", "type": "configuration",
             "collision": "bgk", "streaming": "ab"}
    if axisym and lane == "darcy-high":
        basic.update({"dragSeedCompensation": True,
                      "darcyExactIntegrator": True,
                      "wallMassProjection": True})
    if axisym and conserve:
        basic["outletConvectiveMassConserving"] = True
    cfg = {
        "basic": basic,
        "module": {"flow": True, "porous_media": porous != "off",
                   "temperature": False, "chemistry": False,
                   "radiation": False},
        "spaceControl": {
            "geometry": [R_TUBE, LZ] if axisym else [LZ, 2.0 * R_TUBE],
            "DX": DX,
        },
        "timeControl": {"startTime": 0, "endTime": 1.0, "DT": DT},
        "flowProperties": {
            "eos": "incompressible",
            "viscosity": {"type": "constant", "value": nu_phys_of(nu_lu)},
        },
        "outputControl": {
            "vtk": {"interval": 1e8, "path": "vtk_poi_health", "LOD": 1,
                    "clear": False},
            "log": {"interval": 1e8, "LOD": 1},
            "snapshot": {"interval": 1e8, "path": "snap_poi_health.yaml"},
        },
        "initialCondition": {"flow": {"rho": 1.0,
                                      "velocity": [0.0, 0.0, 0.0]}},
    }
    inlet_ax = {"type": "inlet", "velocity": [0.0, U_PHYS]}
    inlet_2d = {"type": "inlet", "velocity": [U_PHYS, 0.0]}
    if inlet_profile == "parabolic":
        # The built-in is a bare string, not a mapping (a dict means "window").
        # AX uses the pipe form (ring-weighted, mean = declared speed); 2D uses
        # the channel form 6t(1-t), also normalised to mean 1.
        inlet_ax["velocityProfile"] = "parabolic"
        inlet_2d["velocityProfile"] = "parabolic"
    if axisym:
        cfg["boundaryCondition"] = {
            "left": {"flow": {"type": "axis"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": inlet_ax},
            "up": {"flow": {"type": bc, "rho": 1.0}},
        }
    else:
        cfg["boundaryCondition"] = {
            "left": {"flow": inlet_2d},
            "right": {"flow": {"type": bc, "rho": 1.0}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
    out_face = "up" if axisym else "right"
    if bc == "outlet_convective":
        cfg["boundaryCondition"][out_face]["flow"].pop("rho", None)
    return cfg


def build_config(fmt: str, bc: str, porous: str, lane: str, conserve: bool,
                 nu_lu: float, inlet_profile: str = "uniform",
                 dc: float = 1.0e9):
    from LBM.run.runner import SimulationRunner

    cfg = make_cfg(fmt, bc, porous, lane, conserve, nu_lu, inlet_profile)
    log = logging.getLogger("poi_health")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r.mode = "production"
    r._load_all(False)
    r._load_initial(None)
    lb = r.lb
    # With module.porous_media=false the solver allocates no solid/coefDarcy
    # fields at all (LBM2D). Only touch them when they exist, and only when a
    # drag slab is actually requested.
    has_solid = getattr(lb, "solid", None) is not None
    has_coef = getattr(lb, "coefDarcy", None) is not None
    if porous != "off" and has_coef:
        coef = np.zeros(lb.coefDarcy.shape, dtype=np.float32)
        solid = np.zeros(lb.solid.shape, dtype=np.float32) if has_solid else None
        if porous == "drag":
            j0, j1 = int(LAYER_LO / DX), int(LAYER_HI / DX)
            dc_lu = dc * DX ** 2
            if fmt == "ax":
                if solid is not None:
                    solid[:, j0:j1] = 1.0 - EPS
                coef[:, j0:j1] = dc_lu
            else:
                if solid is not None:
                    solid[j0:j1, ...] = 1.0 - EPS
                coef[j0:j1, ...] = dc_lu
        if solid is not None:
            lb.solid.from_numpy(solid)
        lb.coefDarcy.from_numpy(coef)
    if fmt != "ax" and has_coef:
        from LBM.util.flag import PORO_MODEL
        lb.poro_model = PORO_MODEL.DARCY
    lb.init_simulation()
    return lb


def _profiles(lb, fmt: str):
    """Return (rho2d, streamwise velocity 2d, transverse coordinate array)."""
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    while rho.ndim > 2 and rho.shape[-1] == 1:
        rho = rho[..., 0]
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    if fmt == "ax":
        u = np.asarray(v[..., 1], dtype=np.float64)      # (nr, nz)
        return rho, u, np.arange(rho.shape[0]) + 0.5
    u = np.asarray(v[..., 0], dtype=np.float64).squeeze()  # (nx, ny)
    return rho, u, np.arange(rho.shape[1]) + 0.5


def read_config(lb, fmt: str) -> dict:
    rho, u, r = _profiles(lb, fmt)
    if fmt == "ax":
        w = r[:, None]
        wsum = w.sum()
        mass = float((w * rho).sum() / (wsum * rho.shape[1]))
        u_mean = float((w * u).sum() / (wsum * u.shape[1]))
        # near-outlet transverse profile (5 cells in from the outlet face)
        prof = u[:, -6]
        prof_in = u[:, 1]
        axial = (w * rho).sum(axis=0) / wsum
        q_in = float((w[:, 0] * rho[:, 1] * u[:, 1]).sum())
        q_out = float((w[:, 0] * rho[:, -2] * u[:, -2]).sum())
        # AX staggered geometry: r_field=(i+0.5)dx, last cell centre at
        # (nr-0.5)dx, halfway bounce-back wall at nr*dx (CONTRIBUTING.md §3).
        r_wall = float(rho.shape[0])
        x2 = (r / r_wall) ** 2
        ana_umax = 2.0 * U_LU
        bulk_plane = float((r * prof).sum() / r.sum())
        bulk_factor = 2.0
    else:
        mass = float(rho.mean())
        u_mean = float(u.mean())
        prof = u[-6, :]
        prof_in = u[1, :]
        axial = rho.mean(axis=1)
        q_in = float((rho[1, :] * u[1, :]).sum())
        q_out = float((rho[-2, :] * u[-2, :]).sum())
        # 2D walls are on-grid: zero-velocity nodes at j=0 and j=ny-1, so the
        # half-gap is (ny-1)/2 (see test_validation_poiseuille_2d.py).
        y = (np.arange(rho.shape[1]) - (rho.shape[1] - 1) / 2.0)
        y = y / ((rho.shape[1] - 1) / 2.0)
        x2 = y ** 2
        ana_umax = 1.5 * U_LU
        bulk_plane = float(prof.mean())
        bulk_factor = 1.5
    # fit u = A - B*x^2 on the near-outlet profile
    design = np.column_stack([np.ones(len(prof)), -x2])
    (a, b), *_ = np.linalg.lstsq(design, prof, rcond=None)
    pred = design @ np.array([a, b])
    ss_res = float(((prof - pred) ** 2).sum())
    ss_tot = float(((prof - prof.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # fully developed analytic (mean-matched, uses the imposed inlet mean)
    ana = ana_umax * (1.0 - x2)
    shape_l2 = float(np.sqrt(((prof - ana) ** 2).sum()
                             / max((ana ** 2).sum(), 1e-30)))
    return {
        "mass": mass, "rho_min": float(rho.min()), "rho_max": float(rho.max()),
        "rho_span": float(axial.max() - axial.min()),
        "u_mean": u_mean, "u_max_node": float(prof.max()),
        "u_max_fit": float(a), "umax_ana": float(ana_umax),
        "umax_ratio": float(a / ana_umax),
        "bulk_plane": bulk_plane,
        "umax_over_bulk": float(a / (bulk_factor * bulk_plane))
        if abs(bulk_plane) > 1e-30 else 0.0,
        "r2": r2, "shape_l2": shape_l2,
        "wall_u": float(prof[-1]), "axis_u": float(prof[0]),
        "q_in": q_in, "q_out": q_out,
        "q_ratio": float(q_out / q_in) if abs(q_in) > 1e-30 else 0.0,
        "profile": [float(x) for x in prof],
        "profile_in": [float(x) for x in prof_in],
        "finite": bool(np.isfinite(rho).all() and np.isfinite(u).all()),
    }


def run_config(fmt: str, bc: str, porous: str, lane: str, conserve: bool,
               nu_lu: float, steps: int, ladder, inlet_profile: str) -> dict:
    lb = build_config(fmt, bc, porous, lane, conserve, nu_lu, inlet_profile)
    samples = []
    steps_ladder = [x for x in ladder if x <= steps]
    if not steps_ladder or steps_ladder[-1] != steps:
        steps_ladder.append(steps)
    for n in range(steps + 1):
        if n in steps_ladder:
            row = read_config(lb, fmt)
            row["step"] = n
            samples.append(row)
            if not row["finite"]:
                break
        if n < steps:
            lb.step()
    return {"fmt": fmt, "bc": bc, "porous": porous, "lane": lane,
            "conserve": conserve, "nu_lu": nu_lu,
            "inlet_profile": inlet_profile, "steps": steps,
            "samples": samples}


# ---------------------------------------------------------------------------
# Leg catalogues
# ---------------------------------------------------------------------------
KERNEL_LEGS = [
    # (label, family, fmt, nu_lu, force, steps, axis_wall)
    ("force_box_2d", "force_box", "2d", NU_LU_FAST, 1e-4, 200, False),
    ("force_box_ax_allperiodic", "force_box", "ax", NU_LU_FAST, 1e-4, 200,
     False),
    ("force_box_ax_axiswall", "force_box", "ax", NU_LU_FAST, 1e-4, 200, True),
    ("kernel_2d", "poiseuille", "2d", NU_LU_FAST, 1e-4, 4000, False),
    ("kernel_ax", "poiseuille", "ax", 0.2, 2e-5, 20000, False),
]

CONFIG_LEGS = [
    # (fmt, bc, porous, lane, conserve, nu_lu, inlet_profile)
    ("ax", "outlet_pressure", "off", "bare", False, NU_LU_FAST, "uniform"),
    ("2d", "outlet_pressure", "off", "bare", False, NU_LU_FAST, "uniform"),
    ("ax", "outlet_pressure", "zero", "bare", False, NU_LU_FAST, "uniform"),
    ("2d", "outlet_pressure", "zero", "bare", False, NU_LU_FAST, "uniform"),
    ("ax", "outlet_pressure", "drag", "bare", False, NU_LU_FAST, "uniform"),
    ("ax", "outlet_pressure", "drag", "darcy-high", False, NU_LU_FAST,
     "uniform"),
    ("ax", "outlet_convective", "off", "bare", False, NU_LU_FAST, "uniform"),
    ("ax", "outlet_convective", "off", "bare", True, NU_LU_FAST, "uniform"),
    ("ax", "outlet_pressure", "off", "bare", False, NU_LU_PROD, "uniform"),
    ("ax", "outlet_pressure", "off", "bare", False, NU_LU_FAST, "parabolic"),
    ("2d", "outlet_pressure", "off", "bare", False, NU_LU_FAST, "parabolic"),
]

LADDER = (0, 200, 500, 1000, 2000, 4000, 8000, 16000, 30000, 60000)


def leg_id(rec: dict) -> str:
    if rec.get("family") == "kernel":
        return rec["label"]
    return "%s/%s/%s/%s%s/%g/%s" % (
        rec["fmt"], rec["bc"], rec["porous"], rec["lane"],
        "+cons" if rec["conserve"] else "", rec["nu_lu"],
        rec["inlet_profile"])


def run_inlet_ladder() -> list[dict]:
    """How much of the DECLARED inlet flow the wall-corner stamp destroys.

    A uniform velocity inlet is stamped on the axial face, but the radial
    wall BC zeroes the outermost row. On AX that row carries ~2/nr of the
    ring-weighted area (2D: ~1/n_trans), so the delivered bulk velocity is
    systematically below the declared one. This is O(1/n), i.e. a resolution
    artefact, not a solver bug -- but it is a 10 % error at nr=20.
    """
    global R_TUBE
    out = []
    keep = R_TUBE
    try:
        for fmt in ("ax", "2d"):
            for n in (10, 20, 40, 80, 160):
                R_TUBE = n * DX
                for prof in ("uniform", "parabolic"):
                    try:
                        lb = build_config(fmt, "outlet_pressure", "off",
                                          "bare", False, NU_LU_FAST, prof)
                        lb.step()  # BC stamping happens inside step()
                        _, u, r = _profiles(lb, fmt)
                        if fmt == "ax":
                            p = u[:, 0]
                            bulk = float((r * p).sum() / r.sum())
                        else:
                            p = u[0, :]
                            bulk = float(p.mean())
                        out.append({
                            "family": "inlet_ladder", "fmt": fmt,
                            "n_trans": n, "inlet_profile": prof,
                            "bulk_over_declared": bulk / U_LU,
                            "wall_cell_u": float(p[-1]),
                            "profile": [float(x) for x in p],
                        })
                    except Exception as exc:
                        out.append({"family": "inlet_ladder", "fmt": fmt,
                                    "n_trans": n, "inlet_profile": prof,
                                    "error": "%s: %s" % (type(exc).__name__,
                                                         str(exc)[:300])})
    finally:
        R_TUBE = keep
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix",
                    choices=("smoke", "kernel", "config", "inlet", "gate",
                             "full"),
                    default="smoke")
    ap.add_argument("--steps", type=int, default=0,
                    help="override steps for every leg (0 = catalogue default)")
    ap.add_argument("--only-config", type=str, default="",
                    help="comma-separated CONFIG_LEGS indices, e.g. 0,1")
    ap.add_argument("--skip-kernel", action="store_true")
    ap.add_argument("--skip-config", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    out = open(args.out, "w", encoding="utf-8") if args.out else None
    smoke = args.matrix == "smoke"

    def emit(rec):
        line = json.dumps(rec, sort_keys=True)
        print("POILEG " + line, flush=True)
        if out:
            out.write(line + "\n")
            out.flush()

    try:
        if args.matrix == "inlet":
            for row in run_inlet_ladder():
                emit(row)
        if args.matrix == "gate":
            # Compact regression fixture: clean pipe (NO porous media),
            # pressure outlet vs convective OFF vs convective ON.
            gate_legs = (
                ("ax", "outlet_pressure", "off", "bare", False, NU_LU_FAST,
                 "uniform"),
                ("ax", "outlet_convective", "off", "bare", False, NU_LU_FAST,
                 "uniform"),
                ("ax", "outlet_convective", "off", "bare", True, NU_LU_FAST,
                 "uniform"),
            )
            gate_steps = args.steps or 4000
            for fmt, bc, porous, lane, conserve, nu_lu, prof in gate_legs:
                rec = run_config(fmt, bc, porous, lane, conserve, nu_lu,
                                 gate_steps, LADDER, prof)
                rec["family"] = "config"
                emit(rec)
        if args.matrix in ("smoke", "kernel", "full") and not args.skip_kernel:
            for label, family, fmt, nu_lu, force, steps, axis_wall in KERNEL_LEGS:
                if family == "force_box":
                    # A uniform-force periodic box ACCELERATES without bound;
                    # the momentum-injection slope is only meaningful in the
                    # short linear window. Never let --steps stretch this leg.
                    steps = 200 if not smoke else min(steps, 300)
                else:
                    steps = args.steps or (300 if smoke else steps)
                try:
                    if family == "force_box":
                        m = kernel_force_box(fmt, nu_lu, force, steps,
                                             axis_wall=axis_wall)
                    else:
                        m = kernel_poiseuille(fmt, nu_lu, force, steps)
                    emit({"family": "kernel", "label": label,
                          "kind": family, "fmt": fmt, "nu_lu": nu_lu,
                          "force": force, "steps": steps,
                          "axis_wall": axis_wall, "metrics": m})
                except Exception as exc:
                    emit({"family": "kernel", "label": label,
                          "error": "%s: %s" % (type(exc).__name__,
                                               str(exc)[:400])})
        if args.matrix in ("smoke", "config", "full") and not args.skip_config:
            legs = CONFIG_LEGS[:4] if smoke else CONFIG_LEGS
            if args.only_config:
                keep = {int(x) for x in args.only_config.split(",")}
                legs = [x for k, x in enumerate(legs) if k in keep]
            for fmt, bc, porous, lane, conserve, nu_lu, prof in legs:
                steps = args.steps or (600 if smoke else 30000)
                try:
                    rec = run_config(fmt, bc, porous, lane, conserve, nu_lu,
                                     steps, LADDER, prof)
                    rec["family"] = "config"
                    emit(rec)
                except Exception as exc:
                    emit({"family": "config", "fmt": fmt, "bc": bc,
                          "porous": porous, "lane": lane,
                          "error": "%s: %s" % (type(exc).__name__,
                                               str(exc)[:400])})
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
