#!/usr/bin/env python3
"""Serialized LBM3D boundary-condition verification across streaming models.

WHY SERIALIZED (one JIT at a time)
---------------------------------
Every (streaming_model, collision_model, boundary_condition_model, bc_case)
combo instantiates a distinct set of Taichi kernels. Compiling them in
parallel subprocesses spawns N simultaneous LLVM JIT compilations that fight
for memory/CPU and crash (the "multiple JIT compile → 闪退" problem). This
harness runs each combo in its OWN subprocess but STRICTLY SEQUENTIALLY:
`subprocess.run()` blocks until the previous process exits, so exactly one
Taichi JIT compile exists at any instant. Configs that crash are isolated and
do not take down the others.

OUTPUT
------
One JSON object per combo (printed by the worker, aggregated by the driver).
Stability metrics: max|u|, max/min rho, NaN count, non-finite count. Validation
metrics (where an analytical/literature target exists): wall no-slip residual,
Poiseuille profile R^2, max deviation. Exit code 0 = all combos ran (even if a
combo reports instability); 1 = driver/harness error.

Usage
-----
    python scripts/verify_lbm3d_bc.py                # full matrix (slow)
    python scripts/verify_lbm3d_bc.py --case channel # one bc_case
    python scripts/verify_lbm3d_bc.py --combo AA-BGK --case poiseuille
    python scripts/verify_lbm3d_bc.py --worker <json-config>   # internal

Set env TI_CACHE_DIR to isolate the offline kernel cache for experiments.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Grid: deliberately small — Taichi kernel compile is shape-agnostic.
NX, NY, NZ = 20, 16, 12
DX, DT = 0.01, 0.001
NU_PHYS = 2e-4          # lattice-compatible kinematic viscosity
INLET_V = 0.01          # LU inlet velocity
OUTLET_RHO = 1.0
FX = 1e-5               # body force for Poiseuille
U_LID = 0.05            # lid velocity for cavity
STEPS = 600             # enough to reach near steady-state on a small grid


def _json_config(streaming, collision, bc_model, case, steps):
    """Return the worker config dict for one combo."""
    return {
        "streaming": streaming,
        "collision": collision,
        "bc_model": bc_model,
        "case": case,
        "steps": steps,
    }


# ── Worker: build a solver, run, measure ─────────────────────────────
def _build_solver(cfg):
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

    streaming = {
        "AB": STREAMING_MODEL.AB,
        "AA": STREAMING_MODEL.AA,
        "SLBM": STREAMING_MODEL.SLBM,
    }[cfg["streaming"]]
    collision = COLLISION_MODEL.MRT if cfg["collision"] == "MRT" else COLLISION_MODEL.BGK
    bc_model = {
        "NEE": BC_MODEL.NEE,
        "NEBB": BC_MODEL.NEBB,
    }.get(cfg["bc_model"], BC_MODEL.NEE)

    s = LBM3DSolver(
        X=NX * DX, Y=NY * DX, Z=NZ * DX, dx=DX, dt=DT,
        name=f"v3d_{cfg['streaming']}_{cfg['collision']}_{cfg['bc_model']}_{cfg['case']}",
        collision_model=collision,
        streaming_model=streaming,
    )
    s.boundary_condition_model = bc_model
    s.set_viscosity(NU_PHYS)

    case = cfg["case"]
    if case == "poiseuille":
        # x periodic, y walls (no-slip), z periodic; body force along +x
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_BC(4, BC_FLOW.periodic)
        s.set_BC(5, BC_FLOW.periodic)
        s.ext_f[None] = _vec([FX, 0.0, 0.0])
    elif case == "cavity":
        # all walls, moving lid at z=nz-1 (face 5) along +x
        for f in range(6):
            s.set_BC(f, BC_FLOW.wall)
        s.set_v_BC_value(5, [U_LID, 0.0, 0.0])
    elif case in ("channel", "pressure"):
        # x pressure inlet/outlet, y walls, z periodic.
        s.set_BC(0, BC_FLOW.pressure_inlet if case == "pressure" else BC_FLOW.inlet)
        s.set_BC(1, BC_FLOW.outlet_pressure)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_BC(4, BC_FLOW.periodic)
        s.set_BC(5, BC_FLOW.periodic)
        if case == "pressure":
            s.set_rho_BC_value(0, 1.00025)
            s.set_rho_BC_value(1, 0.99975)
            s.set_v_BCs_value([[0.0, 0.0, 0.0]] * 6)
        else:
            s.set_v_BC_value(0, [INLET_V, 0.0, 0.0])
            s.set_rho_BC_value(1, OUTLET_RHO)
    else:
        raise ValueError(f"unknown case: {case}")
    return s


def _vec(v):
    import taichi as ti

    return ti.Vector(v)


def _run_worker(cfg):
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f32, log_level=ti.ERROR)
    s = _build_solver(cfg)
    # init_simulation() → init_kernel() → init_boundary() populates
    # v_bc_profile / rho_bc_profile from v_BC / rho_BC, so BC values must be set
    # in _build_solver BEFORE this call (they are).
    s.init_simulation()

    steps = int(cfg.get("steps", STEPS))
    t0 = time.perf_counter()
    for _ in range(steps):
        s.step()
    compile_s = time.perf_counter() - t0

    v = s.v.to_numpy()
    rho = s.rho.to_numpy()
    res = {
        "cfg": cfg,
        "compile_s": round(compile_s, 2),
        "finite_v": bool(np.all(np.isfinite(v))),
        "finite_rho": bool(np.all(np.isfinite(rho))),
        "nan_v": int(np.isnan(v).sum()),
        "nan_rho": int(np.isnan(rho).sum()),
        "vmax": float(np.max(np.abs(v))),
        "rho_max": float(np.max(rho)),
        "rho_min": float(np.min(rho)),
        "rho_mean": float(np.mean(rho)),
        "solid": float(np.max(s.solid.to_numpy())),
    }

    # ── case-specific validation ──
    if res["finite_v"] and cfg["case"] in ("cavity",):
        # moving lid interior ≈ U_LID; stationary walls ≈ 0
        ux = v[:, :, :, 0]
        lid_ux = ux[:, :, NZ - 1]
        wall_ux = np.abs(ux[:, 0, :]).max()  # front wall
        res["lid_ux_mean"] = float(lid_ux.mean())
        res["wall_residual_max"] = float(wall_ux)
    if res["finite_v"] and cfg["case"] in ("poiseuille",):
        ux = v[:, :, :, 0]
        prof = np.mean(ux, axis=(0, 2))  # (ny,)
        p = prof / max(float(np.max(np.abs(prof))), 1e-30)
        yn = np.linspace(-1, 1, NY)
        an = 1.0 - yn**2
        ss_res = np.sum((p - an) ** 2)
        ss_tot = np.sum((an - an.mean()) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        res["profile_r2"] = float(r2)
        res["u_center"] = float(ux[1, NY // 2, 1])
    if res["finite_v"] and cfg["case"] in ("channel",):
        ux = v[:, :, :, 0]
        res["u_inlet_face"] = float(np.abs(ux[0]).max())
        res["u_max"] = float(np.abs(ux).max())
        res["rho_inlet_face"] = float(rho[0, :, :].mean())
        res["rho_outlet_face"] = float(rho[NX - 1, :, :].mean())

    print(json.dumps(res))
    return 0


# ── Driver ───────────────────────────────────────────────────────────
def _matrix(args):
    """Full (streaming × collision × bc_model × case) config list."""
    cases = args.case or ["poiseuille", "cavity", "channel"]
    combos = []
    for case in cases:
        if case == "poiseuille":
            for st in ["AB", "AA", "SLBM"]:
                for col in ["BGK", "MRT"]:
                    combos.append(_json_config(st, col, "NEE", case, args.steps))
        elif case == "pressure":
            for st in ["AB"]:
                for col in ["BGK"]:
                    combos.append(_json_config(st, col, "NEBB", case, args.steps))
            for st in ["AB", "AA"]:
                for col in ["BGK"]:
                    combos.append(_json_config(st, col, "NEE", case, args.steps))
        elif case == "channel":
            for st in ["AB", "AA"]:
                for col in ["BGK"]:
                    for bm in ["NEE", "NEBB"]:
                        combos.append(_json_config(st, col, bm, case, args.steps))
    # narrow selection filters
    if args.combo:
        parts = args.combo.split("-")  # e.g. AA-BGK
        combos = [c for c in combos
                  if c["streaming"] == parts[0] and c["collision"] == parts[1]]
    return combos


def _main(args):
    combos = _matrix(args)
    if not combos:
        print("no configs matched", file=sys.stderr)
        return 2

    results = []
    for i, cfg in enumerate(combos, 1):
        tag = f"{cfg['streaming']}/{cfg['collision']}/{cfg['bc_model']}/{cfg['case']}"
        print(f"\n[{i}/{len(combos)}] running {tag} ...", flush=True)
        t0 = time.perf_counter()
        # ── SEQUENTIAL subprocess: exactly one Taichi JIT process at a time ──
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--worker", json.dumps(cfg)],
            capture_output=True,
            text=True,
            cwd=_ROOT,
            timeout=600,
        )
        wall = time.perf_counter() - t0
        out = proc.stdout.strip()
        last_line = out.splitlines()[-1] if out.strip() else ""
        try:
            res = json.loads(last_line)
            res["wall_s"] = round(wall, 2)
            res["exit"] = proc.returncode
            results.append(res)
        except (json.JSONDecodeError, ValueError):
            results.append({
                "cfg": cfg, "exit": proc.returncode, "wall_s": round(wall, 2),
                "parse": "FAIL", "stderr_tail": proc.stderr.strip()[-600:],
            })
        print(f"    wall {wall:.1f}s  exit={proc.returncode}")

    _print_report(results)
    return 0


def _print_report(results):
    hdr = ("streaming", "coll", "bcmodel", "case", "wall_s", "exit", "finite",
           "vmax", "rho[min,max]", "valid")
    rows = []
    for r in results:
        cfg = r.get("cfg", {})
        if "parse" in r:
            rows.append((cfg.get("streaming"), cfg.get("collision"),
                         cfg.get("bc_model"), cfg.get("case"), r.get("wall_s"),
                         r.get("exit"), "PARSE-FAIL", "-", "-",
                         r.get("stderr_tail", "")[:40]))
            continue
        finite = r["finite_v"] and r["finite_rho"]
        valid = "-"
        if r.get("case") == "cavity":
            valid = f"lid={r.get('lid_ux_mean', float('nan')):.4f} wall={r.get('wall_residual_max', float('nan')):.1e}"
        elif r.get("case") == "poiseuille":
            valid = f"R2={r.get('profile_r2', float('nan')):.4f}"
        elif r.get("case") == "channel":
            valid = f"u_in={r.get('u_inlet_face', float('nan')):.4f} u_max={r.get('u_max', float('nan')):.4f}"
        rows.append((cfg.get("streaming"), cfg.get("collision"),
                     cfg.get("bc_model"), cfg.get("case"), r.get("wall_s"),
                     r.get("exit"), "OK" if finite else "NAN",
                     f"{r.get('vmax', 0):.2e}",
                     f"[{r.get('rho_min', 0):.3f},{r.get('rho_max', 0):.3f}]",
                     valid))
    w = [max(len(str(r[i])) for r in rows) for i in range(len(hdr))]
    print("\n=== LBM3D BC verification report ===")
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
    print("  ".join("-" * w[i] for i in range(len(hdr))))
    for row in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(row)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*", default=None,
                    help="bc cases: poiseuille, cavity, channel")
    ap.add_argument("--combo", default=None, help="e.g. AA-BGK")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--worker", default=None, help="internal: JSON config")
    args = ap.parse_args()

    if args.worker:
        raise SystemExit(_run_worker(json.loads(args.worker)))
    raise SystemExit(_main(args))
