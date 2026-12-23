"""Closed-box Bessel source-term sensitivity diagnostic (review item 5).

Reproduces the 2026-12-03 axisymmetric Bessel closure experiment with and
without a constant volumetric TF source Q.  The analytic solution for the
Neumann radial problem is

    S(r,t) = S0 + Q*t + A*J0(j1*r/R)*exp(-D*j1^2*t/R^2),

so Q only shifts the spatial mean while the first eigenmode keeps its decay
rate.  That makes source handling, mode decay and the clamp guards separable.

This is a closed-box diagnostic: uniform D, zero velocity, no chemistry, f32.
It is NOT a full-pyrolysis convergence claim.  Results are written to _tmp/ and
are not committed with the code.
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

R, D0, NZ = 0.02, 1.0e-4, 4
CP, RHO = 1000.0, 1.0
TRANGE = [250.0, 2300.0]
S0, AMP, Q = 0.5, 0.2, 0.1
T_END = 0.544

SPATIAL_CASES = [
    ("Q0_S2", 2e-3, 8e-3, 0.0),
    ("Q0_S1", 1e-3, 2e-3, 0.0),
    ("Q0_S05", 5e-4, 5e-4, 0.0),
    ("QS_S2", 2e-3, 8e-3, Q),
    ("QS_S1", 1e-3, 2e-3, Q),
    ("QS_S05", 5e-4, 5e-4, Q),
]
TEMPORAL_CASES = [
    ("QT_2e3", 1e-3, 2e-3, Q),
    ("QT_1e3", 1e-3, 1e-3, Q),
    ("QT_5e4", 1e-3, 5e-4, Q),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "_tmp" / "bessel_source_sensitivity.json")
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

    def run(tag: str, dx: float, dt: float, q: float) -> dict:
        nr = int(round(R / dx))
        n = int(round(T_END / dt))
        s = LBM2DAxialSolver(
            Lx=float((nr - 1) * dx), Ly=float(NZ * dx), nz=NZ, dx=dx, dt=dt,
            isThermal=True, streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.BGK,
        )
        s.eos = 1
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
        for f in range(4):
            s.set_TF_BC(f, BC.zeroGradient)
        s.set_fluid_Trange(TRANGE)
        s.set_fluid_capacity(CP)
        s.set_fluid_conductivity_poly([D0 * CP * RHO, 0.0, 0.0, 0.0, 0.0])
        s.set_fluid_thermal_diff_derived()
        s.rho.fill(1.0)
        s.v.fill(0.0)
        s.v_raw.fill(0.0)
        s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
        rc = (np.arange(nr) + 0.5) * dx
        mode = j0(lam * rc)
        s.TF_S.from_numpy(
            np.repeat((S0 + AMP * mode)[:, None].astype(np.float32), NZ, axis=1)
        )
        s.init_simulation()
        ss.reset_clamp_counters()
        tf = n * dt
        decay = float(np.exp(-D0 * lam * lam * tf))
        ex = S0 + q * tf + AMP * mode * decay
        w = rc / rc.sum()
        den = float((w * mode * mode).sum())

        for _ in range(n):
            # dS is consumed by the NEXT step's collision and cleared by this
            # step's macro pass, so stamp it before each outer step.
            if q != 0.0:
                s.TF_dS.fill(q * dt)
            s.step()

        num = s.TF_S.to_numpy()[:, 1:-1].mean(axis=1)
        a_num = float((w * (num - S0 - q * tf) * mode).sum() / den)
        a_ex = AMP * decay
        e2 = float(np.sqrt((w * (num - ex) ** 2).sum()))
        einf = float(np.max(np.abs(num - ex)))
        e2_rel = e2 / float(np.sqrt((w * ex ** 2).sum()))
        einf_rel = einf / float(np.max(np.abs(ex)))
        mean_err = float((w * num).sum() - (S0 + q * tf))
        fused, sub = ss.get_clamp_counters()
        m = int(s._scalar_substep_counts()["TF"])
        return dict(
            tag=tag, dx=dx, dt=dt, nr=nr, nsteps=n, m=m, q=q, tf=tf,
            a_num=a_num, a_exact=a_ex, e2=e2, einf=einf,
            e2_rel=e2_rel, einf_rel=einf_rel,
            mean_error=mean_err, cf=fused, cs=sub,
            dlu=D0 * dt / dx ** 2, field=num.tolist(),
        )

    res = {tag: run(tag, dx, dt, q) for tag, dx, dt, q in SPATIAL_CASES}
    res.update({tag: run(tag, dx, dt, q) for tag, dx, dt, q in TEMPORAL_CASES})

    def orders(prefix: str, key: str) -> list[float]:
        e = [res[f"{prefix}_{s}"][key] for s in ("S2", "S1", "S05")]
        return [float(np.log(e[i] / e[i + 1]) / np.log(2.0)) for i in (0, 1)]

    def rate(tag: str) -> float:
        amp = res[tag]["a_num"]
        # amplitude at final time only: k = -ln(a/A)/t
        return float(-np.log(amp / AMP) / res[tag]["tf"])

    payload = dict(
        cases=res,
        px_q0_e2=orders("Q0", "e2"),
        px_q0_einf=orders("Q0", "einf"),
        px_q0_e2_rel=orders("Q0", "e2_rel"),
        px_q0_einf_rel=orders("Q0", "einf_rel"),
        px_qs_e2=orders("QS", "e2"),
        px_qs_einf=orders("QS", "einf"),
        px_qs_e2_rel=orders("QS", "e2_rel"),
        px_qs_einf_rel=orders("QS", "einf_rel"),
        k_qs={t: rate(t) for t, _, _, _ in TEMPORAL_CASES},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("wrote " + str(args.out), flush=True)
    for tag, r in res.items():
        print("%s dx=%g dt=%g q=%g m=%d e2=%.6g einf=%.6g mean_err=%+.3g cf=%d cs=%d"
              % (tag, r["dx"], r["dt"], r["q"], r["m"], r["e2"], r["einf"],
                 r["mean_error"], r["cf"], r["cs"]), flush=True)
    print("p_x(Q=0)  E2=%s  Einf=%s  rel_E2=%s  rel_Einf=%s"
          % (payload["px_q0_e2"], payload["px_q0_einf"],
             payload["px_q0_e2_rel"], payload["px_q0_einf_rel"]), flush=True)
    print("p_x(Q=.1) E2=%s  Einf=%s  rel_E2=%s  rel_Einf=%s"
          % (payload["px_qs_e2"], payload["px_qs_einf"],
             payload["px_qs_e2_rel"], payload["px_qs_einf_rel"]), flush=True)


if __name__ == "__main__":
    main()
