"""ax688_transportfix_nan_hunt.py - which field goes non-finite first?

The radial double-booking fix (_scalar_substep_index gate) makes the 688 K
proposed leg go NaN at t ~ 175 s, during the char-exotherm spike, while the
pre-fix leg survived the same spike (hotter: TS_s 774 K vs 712 K).  So the
answer is not a simple thermal runaway -- some field crosses over first.

This drives configs/ax688_proposed_analyticSphere.yaml and, every
--check-every steps, tests finiteness of every carried field, printing the
FIRST one to fail together with its location, magnitude and the wall-clock
step.  It stops there (--stop-on-nan) so a single run answers the question.

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import logging
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax688_proposed_analyticSphere.yaml")
    ap.add_argument("--arch", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=180000)
    ap.add_argument("--check-every", type=int, default=2000)
    ap.add_argument("--no-sp-gate", action="store_true",
                    help="diagnostic bisect: restore the pre-fix species booking")
    ap.add_argument("--no-ts-gate", action="store_true",
                    help="diagnostic bisect: restore the pre-fix TS booking")
    args = ap.parse_args()

    from ruamel.yaml import YAML
    y = YAML()
    with open(os.path.join(REPO, args.config), "r", encoding="utf8") as f:
        cfg = y.load(f)
    cfg["basic"]["arch"] = args.arch

    logger = logging.getLogger("nanhunt")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()

    # diagnostic bisect knobs: force a family's own substep count to 1 so the
    # gate cannot fire (== the pre-fix behaviour for that family only).
    forced = {}
    if args.no_ts_gate:
        forced["TS"] = 1
    if args.no_sp_gate:
        forced["SP"] = 1
    print("gate active for TS=%s SP=%s (m_TF=%d m_TS=%d m_SP=%d)" % (
        not args.no_ts_gate, not args.no_sp_gate,
        int(lb._scalar_substeps_TF[None]), int(lb._scalar_substeps_TS[None]),
        int(lb._scalar_substeps_SP[None])))

    ts_ref, ts_scale = float(lb.TS_v_ref), float(lb.TS_v_scale)
    dx, dt = float(lb.dx), float(lb.dt)
    r = np.array([float(lb.r_field[i]) for i in range(lb.nr)])
    jc = 300

    def snap():
        out = {
            "TS[K]": (ts_ref + lb.TS_S.to_numpy().astype(np.float64) * ts_scale,
                      lb.TS_S.to_numpy()),
            "TF": (None, lb.TF_S.to_numpy()),
            "rho": (None, lb.rho.to_numpy()),
            "drho": (None, lb.drho.to_numpy()),
        }
        for idx, sp in enumerate(lb.sp_S):
            out["sp[%d]" % idx] = (None, sp.to_numpy())
        for f in getattr(lb, "sp_FIX_S", []):
            out["FIX%d" % len(out)] = (None, f.to_numpy())
        v = lb.v.to_numpy()
        out["v"] = (None, v[:, :, :2])
        return out

    t0 = 0
    prev = 0
    reports = []
    for s in range(1, args.steps + 1):
        lb.step()
        if s % args.check_every == 0:
            st = snap()
            bad = [k for k, (_, a) in st.items() if not np.isfinite(a).all()]
            tp = lb.tLattice * dt
            if bad:
                print("\n*** FIRST NON-FINITE at step %d  t=%.4f s  fields=%s"
                      % (s, tp, bad))
                for k in bad:
                    a = st[k][1]
                    m = ~np.isfinite(a)
                    idx = np.argwhere(m)
                    print("    %-8s bad cells=%d  first at (i=%d r=%.2fmm, j=%d "
                          "z=%.1fmm)  finite range=[%.4g, %.4g]" % (
                              k, len(idx), idx[0][0], r[idx[0][0]] * 1e3,
                              idx[0][1], (idx[0][1] + 0.5) * dx * 1e3,
                              np.nanmin(a), np.nanmax(a)))
                for k in ("TS[K]", "TF", "rho", "v"):
                    a = st[k][1]
                    print("    context %-8s centre(0,%d)=%.4g  surface(25,%d)=%.4g"
                          % (k, jc, a[0, jc], jc, a[25, jc]))
                return
            ts = st["TS[K]"][1]
            print("[nanhunt] step %6d t=%7.2f s  TS_c=%8.3f TS_s=%8.3f  "
                  "spmax=%s  rho[%.4f,%.4f]  wall=%s" % (
                      s, tp, ts[0, jc], ts[25, jc],
                      " ".join("%.3g" % float(np.nanmax(v2[1])) for v2 in
                               [(0, st[k][1]) for k in st if k.startswith("sp")]),
                      float(lb.rho.to_numpy().min()), float(lb.rho.to_numpy().max()),
                      ""))
            reports.append((s, tp, float(ts[0, jc])))
            prev = s
    print("\nno non-finite field reached in %d steps (t=%.2f s)" % (
        args.steps, lb.tLattice * dt))


if __name__ == "__main__":
    main()
