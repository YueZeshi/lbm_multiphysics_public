"""PP: pressure-pressure ax duct -- both z faces carry a Dirichlet Theta, no velocity BC.

Why this fixture exists (Lead, report 8.19 20)(g)): the H1 leg
(``ax_pressure_h1_darcy.py``) stamps an INLET VELOCITY on j = 0 and a Theta
Dirichlet on j = NZ-1.  On that fixture the pressure arm and the density arm give
the SAME fake pressure reading (3195.8 vs 3288.7 Pa against a Darcy 39.84 Pa), so
the red light of ④ belongs to the fixture's inlet SEMANTICS, not to the pressure
carrier.  This leg removes the velocity stamp: BOTH faces are ``outlet_pressure``
with their own Theta Dirichlet, i.e. a pressure-pressure Darcy duct, and the
velocity is whatever the solver produces.

The fixture must first prove IT IS RIGHT: the same geometry driven by the same
100 Pa with ``arm=density`` has to reproduce Darcy's u as well (Lead's demand: "a
benchmark you cannot pass with the density arm is not a benchmark").

Analytic target (Darcy, incompressible, both books agree):
    u = (K/mu) * dp / L = (1/6e10 / 4.1514e-5) * (100 / 25e-3) = 1.606e-3 m/s
    u_LU = u / u_ref, u_ref = dx/dt
    dTheta_total = dp / (rho_ref u_ref^2 cs^2)   [Theta units, INDEPENDENT of n]
(the carrier n only rescales the momentum book; the gauge reference state
Theta = n + p'/cs^2 is what keeps Theta/n = O(1), see report 8.19 19).)

Usage:
    PYTHONPATH=src python scripts/experiments/ax_pressure_pp_darcy.py <steps> [arm]
    env: PP_DT (default 2.5e-3), PP_FP64 (default 1), PP_FULL (print every JSON)

Readings feed  8.19 21).
"""
import json
import logging
import os
import sys

import numpy as np
import taichi as ti

from LBM.config._config_loader import _load_eq_split
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 6, 41
DX = 1.0e-3
DT = float(os.environ.get("PP_DT", "2.5e-3"))
MU = 4.1514e-5                     # dynamic viscosity at 879 K [Pa s] (Lead's number)
RHO_PHYS = 0.3882                  # 101325 / (296.9443 * 879)
NU = MU / RHO_PHYS
POROSITY = 0.4
DC = 6.0e10                        # 1/m2
P0, R_GAS, T_REF = 101325.0, 296.9443, 879.0
DP_PHYS = float(os.environ.get("PP_DP", "100.0"))   # Pa (Lead: the physical 100 Pa leg)

U_REF = DX / DT
NU_LU = NU * DT / DX ** 2
DC_LU = DC * DX ** 2
CS2 = 1.0 / 3.0
RHO_U2 = RHO_PHYS * U_REF ** 2
L_PHYS = (NZ - 1) * DX             # 40 mm
L_LU = NZ - 1
U_DARCY = (1.0 / DC) / MU * DP_PHYS / L_PHYS      # 1.606e-3 m/s
U_LU_TARGET = U_DARCY / U_REF
DP_LU = DP_PHYS / RHO_U2           # 1610.3
DTHETA_TOTAL = DP_LU / CS2         # 4830.9 (Theta units; independent of n)
FP64 = os.environ.get("PP_FP64", "1") == "1"
NP_REAL = np.float64 if FP64 else np.float32
THETA_ABS = P0 / (RHO_PHYS * U_REF ** 2) / CS2    # 4.895e6 (1 atm in Theta units)
# Carrier and reference level may be overridden so the SAME fixture can be run in
# two books side by side (this is how the p_LU = cs^2 Theta vs cs^2 Theta/n
# question is settled by measurement instead of by argument):
#   PP_N        momentum carrier n            (default THETA_ABS = the 1 atm book)
#   PP_ZETA_OUT zeroth moment at the low-p face (default = n; 1.0 for the old book)
#   PP_RATIO_MAX  reference-state guard threshold (probe only: patched loudly)
PP_N = float(os.environ["PP_N"]) if "PP_N" in os.environ else None
PP_ZETA_OUT = (float(os.environ["PP_ZETA_OUT"])
               if "PP_ZETA_OUT" in os.environ else None)
PP_RATIO_MAX = os.environ.get("PP_RATIO_MAX")
PP_SEED_COMP = os.environ.get("PP_SEED_COMP", "1") == "1"   # ablation (b)
PP_BC = os.environ.get("PP_BC", "pressure")                 # 'periodic' = ablation (d)
PP_DC = float(os.environ.get("PP_DC", "0") or 0.0) or DC    # ablation (c): drag off


def _patch_guard():  # noqa: D401 - probe hook, not production
    """Loudly widen the reference-state guard for a probe run (never for a leg)."""
    if not PP_RATIO_MAX:
        return
    from LBM.LBM_ax._evolution import AxialEvolution
    old = AxialEvolution._PRESSURE_RATIO_MAX
    AxialEvolution._PRESSURE_RATIO_MAX = float(PP_RATIO_MAX)
    print("PPPATCH reference-state guard Theta/n <= %.3g (was %.3g)"
          % (float(PP_RATIO_MAX), old))


def _solver(arm, rho0=None):
    """Both z faces give a Theta Dirichlet; no velocity is stamped anywhere."""
    ti.init(arch=ti.cpu, offline_cache=False,
            default_fp=ti.f64 if FP64 else ti.f32)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1) * DX, Ly=float(NZ) * DX, nz=NZ, dx=DX, dt=DT,
        isPoro=True, isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    # BOTH z faces are outlet_pressure: u comes from the neighbour (zero-gradient
    # velocity), the pressure from bc_rho.  No inlet velocity BC at all.
    if PP_BC == "periodic":
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    else:
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.outlet_pressure,
                BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    s.set_viscosity(NU)
    s.solid.fill(1.0 - POROSITY)
    _sm = s.solid.to_numpy()
    _sm[:, 0] = 0.0
    _sm[:, NZ - 1] = 0.0
    s.solid.from_numpy(_sm)
    s.coefForchheimer.fill(0.0)
    s.set_fluid_Trange([T_REF, T_REF + 1700.0])
    s.set_solid_Trange([T_REF, T_REF + 1700.0])
    s.init_field(s.TF_S, 0.0)
    s.init_field(s.TS_S, 0.0)
    mask = np.full(s.solid.shape, 1.0, dtype=np.float32)
    s.set_poro_Darcy_high(mask, PP_DC)
    # ablation (b): the kernel's axis seed compensation lane.  set_poro_Darcy_high
    # turns it on; this switch turns it off again (R64: pin the lane explicitly).
    if not PP_SEED_COMP:
        s.set_drag_seed_compensation(False)
    s.set_gas_state(P0, R_GAS, T_REF)
    flow_cfg = {"eqSplit": arm}
    if arm == "pressure":
        flow_cfg["eqRefDensity"] = float(PP_N if PP_N else THETA_ABS)
    _load_eq_split(flow_cfg, s, logging.getLogger("pp"))
    # the two books differ ONLY in the carrier of the zeroth moment:
    #   pressure arm: zeta = Theta = n + p'/cs^2      (n = THETA_ABS)
    #   density arm : zeta = rho   = 1 + p'/cs^2      (rho = 1 <=> 1 atm)
    zeta_out = (PP_ZETA_OUT if PP_ZETA_OUT is not None
                else (PP_N if PP_N is not None else THETA_ABS)) \
        if arm == "pressure" else 1.0
    # The pressure drop in Theta units.  Two books are in play and this switch
    # exists to decide between them by measurement:
    #   PP_DTH_MODE=gauge    dTheta = dp_LU/cs^2           (assumes p_LU = cs^2 Theta)
    #   PP_DTH_MODE=physical dTheta = n * dp_LU/cs^2       (assumes p_LU = cs^2 Theta/n,
    #                        which is what the split momentum equation
    #                        D_t u = -(cs^2/n) grad Theta says)
    # the loader's readout formula is p = cs^2 rho_phys u_ref^2 Theta/rho0, i.e. the
    # /n book; this switch is how the fixture settles it numerically.
    _mode = os.environ.get("PP_DTH_MODE", "gauge")
    _scale = ((PP_N if PP_N else THETA_ABS) if arm == "pressure" else 1.0) \
        if _mode == "physical" else 1.0
    dtheta_cell = _scale * DTHETA_TOTAL / L_LU
    j = np.arange(NZ, dtype=NP_REAL)
    zeta = zeta_out + dtheta_cell * (L_LU - j)          # j=0 is the high-pressure end
    s.set_rho_BC_value(2, float(zeta[0]))
    s.set_rho_BC_value(3, float(zeta[-1]))
    s.rho.from_numpy(np.repeat(zeta[None, :], NR, axis=0))
    # no velocity BC: the pressure difference alone has to produce the flow
    s.v.from_numpy(np.zeros((NR, NZ, 3), dtype=NP_REAL))
    s.v_raw.from_numpy(np.zeros((NR, NZ, 3), dtype=NP_REAL))
    s.init_simulation()
    s.flow.init_flow_strict()
    return s


def _ring_avg(uz):
    """Ring average of the axial velocity per axial station (R30 weighting)."""
    r = np.arange(NR, dtype=np.float64) + 0.5
    return (uz * r[:, None]).sum(axis=0) / r.sum()


def _report(s, tag):
    rho = s.rho.to_numpy()
    G = s.G_comp.to_numpy()
    v = s.v.to_numpy()
    vraw = s.v_raw.to_numpy()
    r = s.r_field.to_numpy()[:, None]
    sumf = G.sum(axis=2)
    theta_mom = sumf / r
    n = float(s.flow.LBM._p_eq_rho0) if s.flow.LBM._p_eq_split_pressure else 1.0
    uz = v[:, :, 1]
    uz_raw = vraw[:, :, 1]
    u_ring = _ring_avg(uz)
    u_ring_raw = _ring_avg(uz_raw)
    jm = NZ // 2
    # mass flux (ring weighted, per unit phi) at three stations
    q = (uz * (np.arange(NR) + 0.5)[:, None]).sum(axis=0)
    q3 = float(q[3])
    qm = float(q[jm])
    qe = float(q[NZ - 4])
    out = {
        "tag": tag,
        "arm": "pressure" if s.flow.LBM._p_eq_split_pressure else "density",
        "n": n,
        "theta_min": float(rho.min()), "theta_max": float(rho.max()),
        "theta_over_n": [float(rho.min() / n), float(rho.max() / n)],
        "u_ring_mid": float(u_ring[jm]),
        "u_ring_mid_raw": float(u_ring_raw[jm]),
        "u_target_lu": float(U_LU_TARGET),
        "u_rel_err": float(abs(u_ring_raw[jm] - U_LU_TARGET) / U_LU_TARGET),
        "q_mid": qm, "q_left": q3, "q_right": qe,
        "q_closure_rel": float(abs(q3 - qe) / max(abs(qm), 1e-30)),
        "vmax": float(np.abs(uz).max()),
        "vmax_raw": float(np.abs(uz_raw).max()),
        "finite_rho": bool(np.isfinite(rho).all()),
        "finite_v": bool(np.isfinite(v).all()),
        "finite_G": bool(np.isfinite(G).all()),
        "closure_max_rel": float((np.abs(theta_mom - rho)
                                  / np.maximum(np.abs(rho), 1e-30)).max()),
        "u_phys_mid": float(u_ring_raw[jm] * U_REF),
        "fp64": bool(FP64), "dt": DT,
    }
    print("PPCOMPACT %s u_ring=%.4e (raw %.4e, target %.4e, rel %.3f) "
          "q=[%.3e,%.3e,%.3e] vmax=%.3e th=[%.4g,%.4g] fin=%s"
          % (tag, out["u_ring_mid"], out["u_ring_mid_raw"], U_LU_TARGET,
             out["u_rel_err"], q3, qm, qe, out["vmax"], out["theta_min"],
             out["theta_max"], out["finite_rho"] and out["finite_v"]))
    if os.environ.get("PP_FULL"):
        print("PP " + json.dumps(out, sort_keys=True))
    return out


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    arm = sys.argv[2] if len(sys.argv) > 2 else "pressure"
    print("PPGAUGE " + json.dumps({
        "arm": arm, "dt": DT, "fp64": FP64, "dp_phys": DP_PHYS,
        "dp_lu": DP_LU, "dtheta_total": DTHETA_TOTAL,
        "dtheta_cell": DTHETA_TOTAL / L_LU,
        "theta_abs": THETA_ABS,
        "u_darcy_phys": U_DARCY, "u_lu_target": U_LU_TARGET,
        "beta": POROSITY * NU_LU * DC_LU, "nu_lu": NU_LU,
        "dc_lu": DC_LU, "l_lu": L_LU,
        "zeta_out": THETA_ABS if arm == "pressure" else 1.0,
    }, sort_keys=True))
    _patch_guard()
    s = _solver(arm)
    logs = [_report(s, "ic")]
    every = max(1, steps // 10)
    for k in range(steps):
        s.step()
        if (k + 1) % every == 0 or k < 3:
            logs.append(_report(s, f"step{k + 1}"))
    final = logs[-1]
    print("PP_SUMMARY " + json.dumps(final, sort_keys=True))
    print("PP_VERDICT " + json.dumps({
        "darcy_u_ok": bool(final["u_rel_err"] < 0.10),
        "flux_closure_ok": bool(final["q_closure_rel"] < 2.0e-2),
        "no_clamp": bool(final["vmax"] < 0.30),
        "finite": bool(final["finite_rho"] and final["finite_v"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
