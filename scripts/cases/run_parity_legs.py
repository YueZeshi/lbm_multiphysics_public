r"""Run the three legs that decide whether 3D and ax actually disagree.

Background ( section
12.3): on the DT-matched thick-particle pair the ax centre reads 605.1 K and 3D
reads 582.6 K at t = 20 s -- 22.4 K apart, with 3D's shell-minus-centre gradient
weaker (6.6 K vs 10.5 K).  The report refuses to call that a 3D defect and lists
the structural asymmetries that could each explain it.  One of them is not a
solver difference at all but a CONFIGURATION one, and it is the biggest:

    ax  : basic.pyroMassSource: false   (archive pin, report section 28.3/28.4)
    3D  : no such switch.  drho is consumed unconditionally (rho[i] += drho),
          and basic.pyroMassSource is a warning-only no-op on 3D.

So the "matched" pair was never matched on gas source: 3D lets the pyrolysis gas
drive the pore flow, ax deliberately does not.  The same mechanism is already
measured on the 688 K family -- stronger pore blow-out -> surface transpiration
cooling -> slower heat-up, te delayed 55-100 s.

Three legs, all on the current merged tree (the 10-01 numbers predate the 3D
Trange un-clamp of 10-03, so they are not quotable):

    ax_off  configs/thick_particle_ax_dt5e4.yaml           (the pinned archive leg)
    ax_on   configs/thick_particle_ax_dt5e4_pysrc.yaml     (source ON, enthalpy
                                                            OFF = 3D-matched)
    3d      configs/thick_particle_3d_axmatch.yaml         (source consumed,
                                                            no enthalpy pair)

Reading the result: ax_on - ax_off is the size of the gas-source effect in ax;
3d - ax_on is what is left after the physics knobs match.  Only that residual is
eligible to be called a solver difference, and even then it needs the analytic
ruler (tests/core/test_lbm3d_conduction_analytic.py) rather than a second solver.

Legs run strictly one at a time: this repo has an access-violation ceiling at
~9 Taichi solvers per process and a JIT offline-cache lock contention problem
when two Taichi-touching things run at once.

Usage:
    .venv/Scripts/python.exe scripts/cases/run_parity_legs.py            # all three
    .venv/Scripts/python.exe scripts/cases/run_parity_legs.py --legs ax_on,3d
    .venv/Scripts/python.exe scripts/cases/run_parity_legs.py --steps 4000
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "_tmp" / "parity_2026-10-09"
MANIFEST = LOG_DIR / "manifest.json"

LEGS = {
    "ax_off": ("ax", "configs/thick_particle_ax_dt5e4.yaml"),
    "ax_on": ("ax", "configs/thick_particle_ax_dt5e4_pysrc.yaml"),
    "3d": ("3d", "configs/thick_particle_3d_axmatch.yaml"),
}

HARNESS = "scripts/cases/compare_pyrolysis_2d_ax_3d.py"


def read_summary(out_dir: Path, fmt: str) -> dict:
    """Last-row readout from the harness CSV, so the verdict is on disk.

    The harness writes ``<fmt>_timeseries.csv`` plus a ``<fmt>_final.json``;
    globbing for ``<fmt>.csv`` silently reported "absent" for a leg that had in
    fact completed, which is the same failure this repo keeps paying for (an
    instrument that reads nothing still prints a verdict).  Nothing here may
    report success without having read a row.
    """
    csvs = sorted(out_dir.glob(f"{fmt}_timeseries.csv")) or sorted(out_dir.glob("*.csv"))
    if not csvs:
        return {"present": False, "reason": f"no timeseries CSV in {out_dir}"}
    csv_path = csvs[0]
    lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln]
    if len(lines) < 2:
        return {"present": False, "reason": f"{csv_path.name} has no data rows"}
    header = lines[0].split(",")
    last = lines[-1].split(",")
    out = dict(zip(header, last))
    out["n_rows"] = len(lines) - 1
    out["csv"] = csv_path.name
    out["present"] = True
    final = out_dir / f"{fmt}_final.json"
    if final.exists():
        out["final_json"] = json.loads(final.read_text(encoding="utf-8"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--diag-every", type=int, default=2000)
    ap.add_argument("--legs", default="ax_off,ax_on,3d")
    args = ap.parse_args(argv)

    names = [n.strip() for n in str(args.legs).split(",") if n.strip()]
    unknown = [n for n in names if n not in LEGS]
    if unknown:
        print(f"unknown legs {unknown}; known: {sorted(LEGS)}")
        return 2

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "TI_CPU_MULTI_THREAD": "0"})

    results = {}
    if MANIFEST.exists():
        results = json.loads(MANIFEST.read_text(encoding="utf-8"))

    for name in names:
        fmt, cfg = LEGS[name]
        out_dir = LOG_DIR / name
        out_dir.mkdir(parents=True, exist_ok=True)
        log = out_dir / "run.log"
        cmd = [sys.executable, HARNESS, "--format", fmt, "--config", cfg,
               "--steps", str(args.steps), "--diag-every", str(args.diag_every),
               "--arch", "cpu", "--out", str(out_dir)]
        print(f"--- {name} ({fmt}, {cfg}) ---", flush=True)
        t0 = time.time()
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh,
                                  stderr=subprocess.STDOUT, encoding="utf-8",
                                  errors="replace")
        wall = time.time() - t0
        summary = read_summary(out_dir, fmt)
        results[name] = {"cmd": " ".join(cmd), "rc": proc.returncode,
                         "wall_s": round(wall, 1), "summary": summary}
        MANIFEST.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  rc={proc.returncode} wall={wall:.1f}s  {summary}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
