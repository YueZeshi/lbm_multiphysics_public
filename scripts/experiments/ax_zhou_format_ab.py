"""A/B validation of the Zhou-2008 format hooks on the legacy ax paths.

Runs the Hagen-Poiseuille repo case (nr=40, nz=20, nu=0.2, Fz=2e-5) across
streaming/collision combinations with the new flags off / macro-only /
macro+geometric, one Taichi process per run (Windows multi-solver hazard).

Reference: 
(numpy zhou oracle on the same parameters: umax err +2.7e-4, nu_eff=0.200000).

Usage:
    python scripts/experiments/ax_zhou_format_ab.py [--steps 30000]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

RUN_SNIPPET = """
import json, sys
sys.path.insert(0, "src")
import taichi as ti
import numpy as np
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW

cfg = json.loads(sys.argv[1])
nr, nz, nu, Fz, steps = cfg["nr"], cfg["nz"], cfg["nu"], cfg["Fz"], cfg["steps"]
ti.init(arch=ti.cpu, offline_cache=False)
# Lx = (nr-1)*dx so the solver has exactly cfg.nr rows at r=(i+0.5)dx and the
# halfway-BB wall sits at r = nr*dx — identical geometry to the numpy oracle.
s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                     streaming_model=cfg["streaming"], collision_model=cfg["collision"])
s._zhou_guo_macro = cfg["macro"]
s._zhou_geometric = cfg["geo"]
s.eos = 0
s.visco = nu
from LBM.util.flag import BC_FLOW as B
s.bc = [B.axis, B.wall, B.periodic, B.periodic]
s.rho.fill(1.0)
s.ext_f[None] = ti.Vector([0.0, Fz, 0.0])

@ti.kernel
def init():
    for i, j in ti.ndrange(s.nr, s.nz):
        r = s.r_field[i]
        for k in range(9):
            s.G_comp[i, j][k] = r * s.w9[k]
            s.G_buffer[i, j][k] = r * s.w9[k]
init()
for _ in range(steps):
    s.step()

uz = s.v.to_numpy()[:, :, 1].mean(axis=1)
rho_min = float(s.rho.to_numpy().min())
rc = np.arange(nr) + 0.5
A = np.column_stack([np.ones(nr), -rc**2])
c, *_ = np.linalg.lstsq(A, uz, rcond=None)
umax_fit, Bc = float(c[0]), float(c[1])
R_eff = float((umax_fit / Bc) ** 0.5) if Bc > 0 else 0.0
resid = float(np.sqrt(((uz - (A @ c)) ** 2).sum()) / (uz**2).sum() ** 0.5)
umax_ana = Fz * nr * nr / (4 * nu)
print("@JSON@" + json.dumps({
    "umax_fit": umax_fit, "umax_ana": umax_ana,
    "rel_err": (umax_fit - umax_ana) / umax_ana,
    "R_eff": R_eff, "nu_eff": Fz / (4 * Bc) if Bc > 0 else 0.0,
    "parabola_resid": resid, "rho_min": rho_min,
}))
"""


def run_one(tag: str, streaming: int, collision: int, macro: bool, geo: bool, steps: int):
    cfg = {
        "nr": 40, "nz": 20, "nu": 0.2, "Fz": 2e-5, "steps": steps,
        "streaming": streaming, "collision": collision, "macro": macro, "geo": geo,
    }
    # Taichi kernels cannot live in `python -c` (inspect needs a real file).
    runner = REPO / "output_axisym_numpy" / "_ax_zhou_ab_runner.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text(RUN_SNIPPET, encoding="utf-8")
    # The host commit charge dips periodically when other heavy jobs run; a
    # transient Taichi 1GB pool allocation failure is environmental — retry.
    import time

    proc = None
    for attempt in range(4):
        proc = subprocess.run(
            [sys.executable, str(runner), json.dumps(cfg)],
            cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if "@JSON@" in proc.stdout:
            break
        if "Virtual memory allocation" in proc.stderr:
            time.sleep(20)
            continue
        break
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("@JSON@")), None)
    if line is None:
        print(f"  {tag:28s} FAILED\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
        return None
    res = json.loads(line[len("@JSON@"):])
    print(
        f"  {tag:28s} umax={res['umax_fit']:.6f} rel={res['rel_err']:+.3e} "
        f"R_eff={res['R_eff']:.3f} nu_eff={res['nu_eff']:.6f} resid={res['parabola_resid']:.2e} "
        f"rho_min={res['rho_min']:.3f}"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    args = ap.parse_args()

    from LBM.util.flag import COLLISION_MODEL as CM
    from LBM.util.flag import STREAMING_MODEL as SM

    paths = [
        ("AB_BGK", SM.AB, CM.BGK),
        ("AB_MRT", SM.AB, CM.MRT),
        ("AA_BGK", SM.AA, CM.BGK),
        ("AA_MRT", SM.AA, CM.MRT),
    ]
    variants = [
        ("off (baseline)", False, False),
        ("zhou_guo_macro", True, False),
        ("macro+geometric", True, True),
    ]
    table = {}
    for name, sm, cm in paths:
        print(f"== {name} ==")
        for vname, macro, geo in variants:
            res = run_one(f"{name} {vname}", sm, cm, macro, geo, args.steps)
            if res is not None:
                table[f"{name} {vname}"] = res

    out = REPO / "output_axisym_numpy" / "ax_zhou_format_ab.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
