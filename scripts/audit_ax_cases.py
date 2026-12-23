"""Audit ALL axisymmetric (ax) cases for computational reasonableness.

Enumerates configs/*.yaml with basic.axisym: true, runs each through the
config path (SimulationRunner) for a bounded window (<= --steps, default
2000), and checks the invariants that make a case "reasonable":

  finite      v / rho / T / species all finite for the whole window
  rho drift   fluid rho stays within +-10% of the initial value
  velocity    max|u| below the compressibility bar (0.05 LU) and not
              saturated at the runner's VELOCITY_LIMIT clamp
  temperature normalized TF_S / TS_S inside [-0.05, 1.10] of the
              calibration band
  species     non-FIX species fields >= -1e-6 (f32 noise floor)

Verdicts: OK / SUSPECT(reasons) / DIVERGED(step) / LOAD-FAIL(exception).

Usage:
    python scripts/audit_ax_cases.py [--steps 2000] [--only substr]
Results appended to .
"""
import argparse
import glob
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti
from ruamel.yaml import YAML

from LBM.run.runner import SimulationRunner

VELOCITY_LIMIT = 0.1  # runner clamp (util.constant)

log = logging.getLogger("audit")
logging.disable(logging.CRITICAL)


def load_cfg(path):
    with open(path, "r", encoding="utf8") as f:
        return YAML().load(f)


def is_ax(cfg):
    basic = cfg.get("basic", {})
    return bool(basic.get("axisym")) and int(basic.get("dimension", 3)) == 2


def bounded_time(cfg, steps):
    """Clip endTime to a <=steps window from startTime."""
    tc = cfg["timeControl"]
    dt = float(tc["DT"])
    t0 = float(tc.get("startTime", 0.0))
    t_end = float(tc["endTime"])
    n_full = int(round((t_end - t0) / dt))
    n = min(steps, max(1, n_full))
    tc["endTime"] = t0 + n * dt
    return n, n_full


def silence_output(cfg, case=None):
    out = cfg.get("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 1.0e12
    if "snapshot" in out:
        out["snapshot"]["interval"] = 1.0e12
    if "log" in out:
        out["log"]["interval"] = 1.0e12
    # `sampling:` is NOT under outputControl, so the three clamps above leave it
    # live: auditing a config whose sampling_<leg> dir holds a finished leg
    # overwrote (and with clear: true truncated) the archived dataset CSVs.
    # Redirect sampling into a scratch dir so an audit can never touch a dataset.
    samp = cfg.get("sampling")
    if isinstance(samp, dict) and samp.get("output_dir"):
        name = os.path.basename(str(samp["output_dir"]).replace("\\", "/").rstrip("/"))
        samp["output_dir"] = os.path.join("_tmp", "audit_scratch", str(case or "adhoc"), name)
        os.makedirs(samp["output_dir"], exist_ok=True)


def field_finite(a):
    return bool(np.isfinite(a).all())


def audit_one(path, steps, verbose=True):
    """Returns dict: verdict, reasons, metrics."""
    res = {"case": os.path.basename(path), "verdict": "OK", "reasons": [],
           "steps": 0, "wall_s": 0.0}
    cfg = load_cfg(path)
    if not is_ax(cfg):
        res["verdict"] = "SKIP"
        res["reasons"].append("not axisym")
        return res
    # Force CPU regardless of the config's arch: ax production grids are small
    # (CPU is the accepted recipe, CONTRIBUTING.md perf baseline), and on machines
    # without a discrete GPU arch:gpu silently resolves to Vulkan and dies in
    # SPIR-V (u64) at first JIT — every arch:gpu case reported RUN-FAIL before
    # this override. Same semantics as the CLI `--arch cpu` runtime override
    # (config file on disk stays untouched).
    cfg.setdefault("basic", {})["arch"] = "cpu"
    n, n_full = bounded_time(cfg, steps)
    silence_output(cfg, res["case"])
    res["steps"] = n
    res["n_full"] = n_full

    t0 = time.time()
    runner = SimulationRunner(cfg, log)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    # reference values after init
    rho0 = float(lb.rho.to_numpy().mean())

    hist = []
    for k in range(1, n + 1):
        lb.step()
        if k % 500 == 0 or k == n:
            snap = {
                "step": k,
                "v": lb.v.to_numpy(),
                "rho": lb.rho.to_numpy(),
            }
            if bool(getattr(lb, "temperature", False)):
                snap["TF"] = lb.TF_S.to_numpy()
                snap["TS"] = lb.TS_S.to_numpy()
            if bool(getattr(lb, "chemistry", False)):
                snap["sp"] = [s.to_numpy() for s in getattr(lb, "sp_S", [])]
            hist.append(snap)
            # Finiteness over EVERY state field: v/rho alone can stay finite
            # while the temperature fields NaN (thick_particle_ax_pipe's
            # axis-pore TF went non-finite at ~step 250 and dragged TS with
            # it, invisible to the old v/rho-only check — caught).
            if not all(field_finite(a2) for a2 in snap.values()):
                res["verdict"] = "DIVERGED"
                res["reasons"].append(f"non-finite at step {k}")
                break
    res["wall_s"] = time.time() - t0
    if res["verdict"] == "DIVERGED":
        return res

    last = hist[-1]
    v, rho = last["v"], last["rho"]
    umax = float(np.abs(v).max())
    res["umax"] = umax
    res["rho_range"] = (float(rho.min()), float(rho.max()))
    if umax >= VELOCITY_LIMIT - 1e-6:
        res["reasons"].append(f"velocity at clamp {umax:.3f}")
    elif umax > 0.05:
        res["reasons"].append(f"|u|max {umax:.3f} > 0.05 LU")
    if abs(rho.max() / rho0 - 1) > 0.10 or abs(rho.min() / rho0 - 1) > 0.10:
        res["reasons"].append(
            f"rho drift [{rho.min():.3f},{rho.max():.3f}] vs {rho0:.3f}")
    if "TF" in last:
        tf, ts = last["TF"], last["TS"]
        res["T_norm"] = (float(tf.min()), float(tf.max()),
                         float(ts.min()), float(ts.max()))
        for name, arr in (("TF", tf), ("TS", ts)):
            if arr.min() < -0.05 or arr.max() > 1.10:
                res["reasons"].append(
                    f"{name} outside band [{arr.min():.3f},{arr.max():.3f}]")
    if "sp" in last:
        for i, arr in enumerate(last["sp"]):
            if arr.min() < -1e-6:
                res["reasons"].append(f"species[{i}] negative {arr.min():.2e}")
            if not field_finite(arr):
                res["reasons"].append(f"species[{i}] non-finite")
    if res["reasons"]:
        res["verdict"] = "SUSPECT"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--only", default=None, help="substring filter")
    args = ap.parse_args()

    ti.init(arch=ti.cpu)
    paths = sorted(glob.glob("configs/*.yaml"))
    rows = []
    for p in paths:
        try:
            cfg = load_cfg(p)
        except Exception as e:  # noqa: BLE001
            rows.append({"case": os.path.basename(p), "verdict": "LOAD-FAIL",
                         "reasons": [str(e)[:60]], "steps": 0, "wall_s": 0.0})
            continue
        if not is_ax(cfg):
            continue
        if args.only and args.only not in os.path.basename(p):
            continue
        try:
            r = audit_one(p, args.steps)
        except Exception as e:  # noqa: BLE001
            r = {"case": os.path.basename(p), "verdict": "RUN-FAIL",
                 "reasons": [f"{type(e).__name__}: {e}"][:1], "steps": 0,
                 "wall_s": 0.0}
        rows.append(r)
        print(f"[{r['verdict']:>9}] {r['case']:<40} steps={r['steps']:<5} "
              f"wall={r['wall_s']:>5.0f}s  {'; '.join(r['reasons'][:3])}",
              flush=True)

    print("\n=== ax case audit matrix ===")
    print(f"{'case':<40} {'verdict':>9} {'steps':>6}  notes")
    for r in rows:
        notes = "; ".join(r["reasons"][:4]) or "-"
        extra = ""
        if "umax" in r:
            extra = f" |u|max={r['umax']:.2e} rho={r.get('rho_range', ('?','?'))[0]:.3f}..{r.get('rho_range', (0,0))[1]:.3f}"
        print(f"{r['case']:<40} {r['verdict']:>9} {r['steps']:>6}  {notes}{extra}")

    n_ok = sum(1 for r in rows if r["verdict"] == "OK")
    print(f"\n{n_ok}/{len(rows)} OK")
    return rows


if __name__ == "__main__":
    main()
