"""Role: analyse the archived checkpoints of the Darcy-beta sweep arms and
report, per arm and time, the temperature-peak location, the ring-mean
temperatures inside the particle and the maximum lattice density.

Callers: ``.
The sweep that produced the checkpoints is
`scripts/experiments/ax_dh_beta_sweep.py`; this script used to live in `_tmp/`
(gitignored) and has moved here so the report is re-derivable from a clean
checkout (AGENTS R68).

The analysis: Darcy-beta sensitivity analysis for the T736 leg (dt=5e-3, darcy-high).

Reads every archived checkpoint of the sweep arms and reports the temperature
peak location, ring-mean temperatures inside the particle and the maximum
lattice density, for each beta (SI m^-2) and time.

Usage:  .venv/Scripts/python.exe scripts/experiments/ax_dh_beta_sensitivity.py [--plot]
        (run it from the repository root -- its input paths are relative)
Writes: runs/beta_sensitivity.csv + runs/beta_sensitivity.png
"""
import sys
import glob
import json
import re
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/experiments/<file>.py
V_REF = 250.0
V_SCALE = 2050.0
RINGS = [(0.0, 4e-3), (4e-3, 9e-3), (9e-3, 12.2e-3)]


def tag_beta(name: str) -> float:
    m = re.search(r"b([0-9.]+)e0?([0-9]+)", name)
    return float(m.group(1)) * 10.0 ** int(m.group(2))


def fields(path: Path):
    z = np.load(path)
    dx = float(z["dx"]) if "dx" in z.files else 1.0e-3
    TS = V_REF + V_SCALE * np.asarray(z["TS_S"], dtype=np.float64)
    sol = np.asarray(z["solid"])
    rho = np.asarray(z["rho"], dtype=np.float64)
    t = float(z["t"])
    r = (np.arange(TS.shape[0]) + 0.5) * dx
    return t, TS, sol, rho, r, dx


def summarize(ckpt_dir: Path):
    rows = []
    for f in sorted(glob.glob(str(ckpt_dir / "step_*.npz"))):
        t, T, sol, rho, r, dx = fields(Path(f))
        mask = sol > 0.05
        Tm = np.where(mask, T, -np.inf)
        a, b = np.unravel_index(np.argmax(Tm), Tm.shape)
        rr = r[:, None] * np.ones_like(T)
        rings = []
        for lo, hi in RINGS:
            sel = mask & (rr >= lo) & (rr < hi)
            rings.append(float(T[sel].mean()) if sel.any() else float("nan"))
        center = float(T[0, T.shape[1] // 2])
        rows.append(
            dict(
                t=t,
                Tmax=float(Tm[a, b]),
                r_mm=float(r[a] * 1e3),
                z_mm=float(b * dx * 1e3),
                rho_max=float(np.abs(rho - 1.0).max() + 1.0),
                ring0_4=rings[0],
                ring4_9=rings[1],
                ring9_12=rings[2],
                T_center=center,
            )
        )
    return rows


def main():
    arms = sorted(glob.glob(str(ROOT / "runs" / "ckpt_axT736_dh_sw_b*")))
    out = {}
    for d in arms:
        name = Path(d).name.replace("ckpt_axT736_dh_sw_", "")
        out[name] = summarize(Path(d))
        print("==", name, "(beta=%g m^-2)" % tag_beta(name))
        print("   t[s]  Tmax[K] @(r,z)[mm]  rho_max  ring0-4  ring4-9  ring9-12  T_center")
        for r in out[name]:
            print(
                "  %6.1f  %7.1f  (%4.1f,%5.1f)   %.4f   %6.1f   %6.1f   %6.1f    %6.1f"
                % (
                    r["t"],
                    r["Tmax"],
                    r["r_mm"],
                    r["z_mm"],
                    r["rho_max"],
                    r["ring0_4"],
                    r["ring4_9"],
                    r["ring9_12"],
                    r["T_center"],
                )
            )
    (ROOT / "runs" / "beta_sensitivity.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )

    if "--plot" in sys.argv:
        fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(out)))
        for (name, rows), c in zip(out.items(), colors):
            beta = tag_beta(name)
            ts = [r["t"] for r in rows]
            ax[0, 0].plot(ts, [r["Tmax"] for r in rows], "o-", color=c, label="β=%g m⁻²" % beta)
            ax[0, 1].plot(ts, [r["r_mm"] for r in rows], "o-", color=c, label="β=%g" % beta)
            ax[1, 0].plot(ts, [r["ring0_4"] for r in rows], "o-", color=c, label="β=%g (0–4 mm)" % beta)
            ax[1, 1].plot(ts, [r["rho_max"] for r in rows], "o-", color=c, label="β=%g" % beta)
        ax[0, 0].set_title("Tmax in solid"); ax[0, 0].set_xlabel("t [s]"); ax[0, 0].set_ylabel("K")
        ax[0, 1].set_title("radial position of Tmax (0 = axis, 12.7 mm = surface)")
        ax[0, 1].set_xlabel("t [s]"); ax[0, 1].set_ylabel("r [mm]")
        ax[1, 0].set_title("ring mean T, 0–4 mm"); ax[1, 0].set_xlabel("t [s]"); ax[1, 0].set_ylabel("K")
        ax[1, 1].set_title("max |rho-1| + 1"); ax[1, 1].set_xlabel("t [s]")
        for a in ax.ravel():
            a.grid(alpha=0.3); a.legend(fontsize=8)
        fig.savefig(ROOT / "runs" / "beta_sensitivity.png", dpi=130)
        print("wrote runs/beta_sensitivity.png")


if __name__ == "__main__":
    main()
