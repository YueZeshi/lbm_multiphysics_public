# -*- coding: utf-8 -*-
"""Render the 2-D S-pipe DEM wall: analytic walls and a real particle trace.

Facts are read from the current tree, not invented:
  * pipe geometry and particle positions come from a fresh DEM run driven by
    ``tests.dem.test_s_pipe_walls.run_s_pipe_gate`` (``DEM_GATES=1`` needed);
  * the gate pass criteria live in ``tests/dem/test_s_pipe_walls.py``;
  * the printed commit is read from git on this tree.

Run from the repository root:
  DEM_GATES=1 .venv/Scripts/python.exe scripts/figures/make_dem_s_pipe_figure.py
"""
import os
import subprocess
import sys
from pathlib import Path

# R07: cap every BLAS/OpenMP thread pool before Taichi initialises.
for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "docs/figures/dem_s_pipe_2d.png"

CHOSEN = None
for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
    except Exception:
        continue
    plt.rcParams["font.sans-serif"] = [name]
    CHOSEN = name
    break
plt.rcParams["axes.unicode_minus"] = False

INK = "#202124"
BLUE = "#1f4e79"
GREEN = "#1b7f3a"
AMBER = "#b26a00"
GREY = "#6b7280"


def git_short():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def run_gate():
    from tests.dem.test_s_pipe_walls import PIPE_SPEC, run_s_pipe_gate
    report = run_s_pipe_gate()
    if report["status"] != "PASS":
        raise RuntimeError("S-pipe gate is not PASS: " + report["table"])
    return PIPE_SPEC, report


def main():
    from DEM._wall import signed_distance

    spec, report = run_gate()
    walls = {"bc": "project", "boundary": "auto",
             "geometry": {"type": "pipe", "pipe": dict(spec)}}
    from DEM._wall import parse_wall_geometry
    parsed = parse_wall_geometry(
        walls, dimension=2, domain_min=(0.0, -1.2e-3),
        domain_max=(spec["length"], 1.2e-3), wall_bc="project", coupling_mode="off",
    )
    # Recreate the final particle positions by rerunning the same deterministic
    # fixture (same seed), then reading the fields directly.
    from tests.dem import _api
    from tests.dem.test_s_pipe_walls import _cloud
    pos0, vel0, radius, density = _cloud(parsed)
    system = _api.new_system(ndim=2, max_particles=pos0.shape[0], dt=1.0e-6,
                             dx=2.0e-4, seed=20261202)
    _api.set_material(system, {"restitution": 0.3, "friction": 0.3,
                                "rollingFriction": 0.0, "normalStiffness": 5.0e4,
                                "tangentialStiffness": 2.0e4})
    _api.set_gravity(system, np.array([0.0, -9.81]))
    _api.set_domain(system, (0.0, -1.2e-3), (spec["length"], 1.2e-3))
    _api.set_wall_bc(system, "project")
    system.set_wall_geometry(parsed)
    _api.add_particles(system, pos=pos0, vel=vel0, radius=radius, density=density)
    _api.step(system, 900)
    pos = _api.to_numpy(system.pos)[:pos0.shape[0]]

    x0, x1 = spec["xRange"]
    xs = np.linspace(x0, x1, 600)
    yc = parsed["amplitude"] * np.sin(parsed["wavenumber"] * (xs - x0))
    width = parsed["half_width"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(xs * 1e3, (yc + width) * 1e3, color=BLUE, lw=2, label="wall  $y_c+W$")
    ax.plot(xs * 1e3, (yc - width) * 1e3, color=BLUE, lw=2, label="wall  $y_c-W$")
    ax.plot(xs * 1e3, yc * 1e3, color=GREY, lw=1, ls="--", label="centreline")
    ax.scatter(pos[:, 0] * 1e3, pos[:, 1] * 1e3, s=14, c=AMBER,
               edgecolors="none", label=f"particles (N={pos.shape[0]})")
    residual = np.abs(signed_distance(pos[:, 0], pos[:, 1], parsed)) + radius - width
    note = (
        f"S-pipe DEM wall @ {git_short()} | "
        f"max |s|+r-W = {float(np.max(residual)):.2e} m | "
        f"NaN frames = {report['metrics']['nan_frames']} | "
        f"passed exit = {report['metrics']['passed_exit']}/{pos.shape[0]}"
    )
    ax.set_title(note, fontsize=10, color=INK)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=170)
    print("wrote", OUTPUT)


if __name__ == "__main__":
    main()
