"""Energy audit of the ax solid phase on one Park leg (R34: read-only probe).

The solver books every *explicit* solid-temperature source into ``TS_dS``
(gas-solid exchange + radiation + reaction heat).  Conduction lives in the q5
BGK relaxation of ``TS_S`` and the stored energy is ``E = C * T_s`` with
``C = c_p * rhos``.  Over one window this script integrates

    dE/dt = src + cap + transport

    src       = C * TS_v_scale * TS_dS / dt     (booked sources)
    cap       = T_s * dC/dt                     (enthalpy lost with the
                shrinking heat capacity: c_p * mdot * T_s; when
                `basic.pyroMassSourceEnthalpy` is false the gas never receives
                it, so this is the only place it can show up)
    transport = dE - src - cap                  (q5 conduction + lattice
                diffusion of TS_S, i.e. everything not booked)

The probe kernel only reads fields; no main-kernel statement is touched.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import taichi as ti

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tests/docs/experiments/data"
SIGMA = 5.670374419e-8

LEG = "benchmarks/park3_ax/epsfit_2026-10-23/ax_T736_epsfit_e0.54.yaml"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", default=LEG)
    ap.add_argument("--warmup", type=int, default=40000, help="cold-start steps before the window (40000 = 200 s)")
    ap.add_argument("--steps", type=int, default=2000, help="window length in lattice steps")
    ap.add_argument("--every", type=int, default=10, help="sampling cadence inside the window")
    ap.add_argument("--j", type=int, default=150)
    ap.add_argument("--probes", default="0,11")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    log = logging.getLogger("audit")

    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner

    leg = Path(args.leg)
    cfg = load_config(str(leg if leg.is_absolute() else REPO / leg))
    runner = SimulationRunner(cfg, log)
    runner.mode = "verify"
    runner._t_start = time.time()
    runner._load_all()
    runner._load_initial(None)
    lb = runner.lb

    if args.warmup:
        t0 = time.time()
        for _ in range(args.warmup):
            lb.step()
        print(f"warmup {args.warmup} steps -> t={float(lb.t[None]):.1f} s in {time.time() - t0:.0f} s")

    probe_i = [int(x) for x in args.probes.split(",")]
    n_probe = len(probe_i)
    j = int(args.j)
    dx, dt = float(lb.dx), float(lb.dt)
    t_scale = float(lb.TS_v_scale)
    rr = (np.arange(lb.nr) + 0.5) * dx
    tamb = float(lb.TS_Tambient[None])
    if getattr(lb, "TS_emissivity", None) is not None:
        eps = np.asarray(lb.TS_emissivity.to_numpy(), dtype=float)
    else:
        eps = np.full((lb.nr, lb.nz), 0.54)

    from LBM.LBM_ax._collision import solid_capacity_model

    @ti.kernel
    def sample_all(lb_: ti.template(), idx: ti.template(), j_: ti.i32, out: ti.template()):
        """Columns: T_s, T_f, rhos, C_s, dS, S/V_rad, h_sav."""
        for n in ti.static(range(n_probe)):
            i = idx[n]
            T_s = lb_.TS_v_ref + lb_.TS_S[i, j_] * lb_.TS_v_scale
            out[n, 0] = T_s
            out[n, 1] = lb_.TF_v_ref + lb_.TF_S[i, j_] * lb_.TF_v_scale
            out[n, 2] = lb_.rhos[i, j_]
            out[n, 3] = solid_capacity_model(lb_, T_s, i, j_) * ti.max(lb_.rhos[i, j_], lb_.tol)
            out[n, 4] = lb_.TS_dS[i, j_]
            out[n, 5] = lb_.TS_radiation_surface[i, j_]
            out[n, 6] = lb_.TS_exchangeCoef[i, j_] * lb_.TS_exchangeSurface[i, j_]

    idx = ti.field(int, shape=(n_probe,))
    for n, i in enumerate(probe_i):
        idx[n] = i
    buf = ti.field(float, shape=(n_probe, 7))

    head = ("    t_s     r_mm        T_s        T_f       rhos         dE        src"
            "     q_exch      q_rad        cap  transport")
    print(head)
    rows: list[str] = []
    prev = None
    t_wall = time.time()
    for k in range(1, args.steps + 1):
        lb.step()
        if k % args.every:
            continue
        sample_all(lb, idx, j, buf)
        ti.sync()
        a_np = np.asarray(buf.to_numpy(), dtype=float)
        cur = {probe_i[n]: a_np[n] for n in range(n_probe)}
        if prev is not None:
            n_steps = args.every
            for i in probe_i:
                a, b = prev[i], cur[i]
                T_s, T_f, rhos, C_s, dS, sv, h_sav = (b[0], b[1], b[2], b[3], b[4], b[5], b[6])
                dE = (C_s * T_s - a[3] * a[0]) / (n_steps * dt)
                cap = T_s * (C_s - a[3]) / (n_steps * dt)
                q_exch = h_sav * (T_f - T_s)
                q_rad = eps[i, j] * SIGMA * sv / dx * (T_s ** 4 - tamb ** 4)
                src = C_s * t_scale * dS / dt
                rows.append(
                    f"{float(lb.t[None]):8.2f} {rr[i] * 1e3:8.2f} {T_s:10.2f} {T_f:10.2f} "
                    f"{rhos:10.2f} {dE:10.3e} {src:10.3e} {q_exch:10.3e} {q_rad:10.3e} "
                    f"{cap:10.3e} {dE - src - cap:10.3e}"
                )
        prev = cur

    print(f"window {args.steps} steps = {args.steps * dt:.1f} s, {len(rows)} rows, {time.time() - t_wall:.0f} s wall")
    for line in rows[-8:]:
        print(line)

    text = "\n".join([f"leg {args.leg}", head, *rows]) + "\n"
    if args.write:
        DATA.mkdir(parents=True, exist_ok=True)
        out = DATA / "ax_energy_audit_736_2026-10-23.txt"
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
