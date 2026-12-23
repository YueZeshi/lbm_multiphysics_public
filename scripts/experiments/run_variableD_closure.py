"""Reproduce the variable-D(r,T) Bessel closure experiments (T06/W3).

Generates an instrumented copy of src/LBM under _tmp/, then runs the same
closed-box Bessel cases used for the 2026-12-03 review. Results are written to
the requested JSON path (default under _tmp/, never committed).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "scripts" / "experiments" / "prepare_instrumented_solver.py"
INST = ROOT / "_tmp" / "instrumented_pkg"

R, D0, NZ, CP, RHO, BETA = 0.02, 1.0e-4, 4, 1000.0, 1.0, 2.0e-4
T_END = 0.544
TRANGE = [250.0, 2300.0]
S_BASE = 0.5
T_REF = TRANGE[0] + S_BASE * (TRANGE[1] - TRANGE[0])

SPATIAL_CASES = [
    ("B0_S2", 2e-3, 8e-3, 0.2, 0.0),
    ("B0_S1", 1e-3, 2e-3, 0.2, 0.0),
    ("B0_S05", 5e-4, 5e-4, 0.2, 0.0),
    ("VX_S2", 2e-3, 8e-3, 0.2, BETA),
    ("VX_S1", 1e-3, 2e-3, 0.2, BETA),
    ("VX_S05", 5e-4, 5e-4, 0.2, BETA),
    ("VF_S2", 2e-3, 5e-4, 0.2, BETA),
    ("VF_S1", 1e-3, 5e-4, 0.2, BETA),
    ("VT_2e3", 1e-3, 2e-3, 0.02, BETA),
    ("VT_1e3", 1e-3, 1e-3, 0.02, BETA),
    ("VT_5e4", 1e-3, 5e-4, 0.02, BETA),
]
TEMPORAL_CASES = [
    ("VT_2e3", 1e-3, 2e-3, 0.02, BETA),
    ("VT_1e3", 1e-3, 1e-3, 0.02, BETA),
    ("VT_5e4", 1e-3, 5e-4, 0.02, BETA),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["spatial", "temporal"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    subprocess.run([sys.executable, str(PREP)], check=True)

    sys.path.insert(0, str(INST))
    import numpy as np
    import taichi as ti
    from scipy.special import j0, jn_zeros
    ti.init(arch=ti.cpu)
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.LBM_ax import _step_sources as ss
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    ss.init_clamp_counters()

    j1 = float(jn_zeros(1, 1)[0])
    lam = j1 / R

    def run(tag, dx, dt, amp, beta, series=False):
        nr = int(round(R / dx))
        n = int(round(T_END / dt))
        s = LBM2DAxialSolver(
            Lx=float(nr - 1) * dx, Ly=float(NZ) * dx, nz=NZ, dx=dx, dt=dt,
            isThermal=True, streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.BGK,
        )
        s.eos = 1
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
        for f in range(4):
            s.set_TF_BC(f, BC.zeroGradient)
        s.set_fluid_Trange(TRANGE)
        s.set_fluid_capacity(CP)
        if beta == 0.0:
            k_poly = [D0 * CP * RHO, 0.0, 0.0, 0.0, 0.0]
        else:
            k_poly = [D0 * CP * RHO * (1.0 - beta * T_REF), D0 * CP * RHO * beta, 0.0, 0.0, 0.0]
        s.set_fluid_conductivity_poly(k_poly)
        s.set_fluid_thermal_diff_derived()
        s.rho.fill(1.0)
        s.v.fill(0.0)
        s.v_raw.fill(0.0)
        s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
        rc = (np.arange(nr) + 0.5) * dx
        mode = j0(lam * rc)
        s.TF_S.from_numpy(np.repeat((S_BASE + amp * mode)[:, None].astype(np.float32), NZ, axis=1))
        s.init_simulation()
        ss.reset_clamp_counters()
        w = rc / rc.sum()
        den = float((w * mode * mode).sum())
        sampled = []
        for it in range(n):
            s.step()
            if series and (it + 1) % 20 == 0:
                num_t = s.TF_S.to_numpy()[:, 1:-1].mean(axis=1)
                sampled.append(((it + 1) * dt, float((w * (num_t - S_BASE) * mode).sum()) / den))
        num = s.TF_S.to_numpy()[:, 1:-1].mean(axis=1)
        a = float((w * (num - S_BASE) * mode).sum()) / den
        fused, sub = ss.get_clamp_counters()
        m = int(s._scalar_substep_counts()["TF"])
        dlu = D0 * dt / dx ** 2
        out = dict(tag=tag, dx=dx, dt=dt, nr=nr, nsteps=n, m=m, amp=amp, beta=beta,
                   a=a, cf=fused, cs=sub, dlu=dlu, field=num.tolist())
        if series:
            out["series"] = sampled
        return out

    if args.mode == "spatial":
        res = {}
        for tag, dx, dt, amp, beta in SPATIAL_CASES:
            res[tag] = run(tag, dx, dt, amp, beta)
            r = res[tag]
            print("%s dx=%g dt=%g amp=%g beta=%g m=%d a=%.8g cf=%d cs=%d" %
                  (tag, dx, dt, amp, beta, r["m"], r["a"], r["cf"], r["cs"]), flush=True)
        def err(tag):
            r = res[tag]
            rc = (np.arange(r["nr"]) + 0.5) * r["dx"]
            mode = j0(lam * rc)
            w = rc / rc.sum()
            return float(np.sqrt((w * (np.array(r["field"]) - S_BASE - r["a"] * mode) ** 2).sum()))
        e_b = [err(t) for t in ("B0_S2", "B0_S1", "B0_S05")]
        e_v = [err(t) for t in ("VX_S2", "VX_S1", "VX_S05")]
        px_b = [float(np.log(e_b[i] / e_b[i + 1]) / np.log(2.0)) for i in (0, 1)]
        px_v = [float(np.log(e_v[i] / e_v[i + 1]) / np.log(2.0)) for i in (0, 1)]
        payload = dict(mode="spatial", results=res, e_const=e_b, e_variable=e_v,
                       px_const=px_b, px_variable=px_v)
    else:
        res = {}
        for tag, dx, dt, amp, beta in TEMPORAL_CASES:
            res[tag] = run(tag, dx, dt, amp, beta, series=True)
            r = res[tag]
            print("%s dx=%g dt=%g amp=%g beta=%g m=%d a=%.8g cf=%d cs=%d" %
                  (tag, dx, dt, amp, beta, r["m"], r["a"], r["cf"], r["cs"]), flush=True)
        def rate(tag, t0=0.02, t1=0.30):
            dat = [p for p in res[tag]["series"] if t0 <= p[0] <= t1]
            tt = np.array([p[0] for p in dat])
            la = np.log(np.array([p[1] for p in dat]) / res[tag]["amp"])
            return float(-np.polyfit(tt, la, 1)[0])
        ks = {t: rate(t) for t, _, _, _, _ in TEMPORAL_CASES}
        p1 = float(np.log(ks["VT_2e3"] / ks["VT_1e3"]) / np.log(2.0))
        p2 = float(np.log(ks["VT_1e3"] / ks["VT_5e4"]) / np.log(2.0))
        payload = dict(mode="temporal", k=ks, p1=p1, p2=p2,
                       series={t: res[t]["series"] for t in ks})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("wrote " + str(args.out), flush=True)


if __name__ == "__main__":
    main()