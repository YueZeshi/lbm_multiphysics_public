"""Role: plot where the solid-temperature maximum sits over a full run -- the
peak track of one checkpoint directory.

Callers: ``
(the report whose peak-track figure it produced).  The script used to live in
`_tmp/` (gitignored), so the figure was not re-derivable from a clean
checkout (AGENTS R68); it now lives here.

The plot: the peak-track plot: where the solid-temperature maximum sits over a full run.

Reads a checkpoint directory (TS_S / solid / rho / t) and plots
  (a) Tmax(t), (b) radial position of Tmax, (c) ring-mean temperatures,
  (d) max |rho-1|.
Usage: .venv/Scripts/python.exe scripts/experiments/ax_peak_track_plot.py \
         runs/ckpt_axT736_ngs_dh_nb [out.png]
      (run it from the repository root -- the default input path is relative)
"""
import sys
import glob
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V_REF, V_SCALE = 250.0, 2050.0
RINGS = [(0.0, 4e-3), (4e-3, 9e-3), (9e-3, 12.2e-3)]


def main():
    ckpt = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/ckpt_axT736_ngs_dh_nb")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "runs/peak_track.png")
    rows = []
    for f in sorted(glob.glob(str(ckpt / "step_*.npz"))):
        z = np.load(f)
        T = V_REF + V_SCALE * np.asarray(z["TS_S"], float)
        sol = np.asarray(z["solid"])
        rho = np.asarray(z["rho"], float)
        t = float(z["t"])
        dx = 1e-3
        mask = sol > 0.05
        Tm = np.where(mask, T, -np.inf)
        a, b = np.unravel_index(np.argmax(Tm), Tm.shape)
        r = (np.arange(T.shape[0]) + 0.5) * dx
        rr = r[:, None] * np.ones_like(T)
        rings = [
            float(T[mask & (rr >= lo) & (rr < hi)].mean()) if (mask & (rr >= lo) & (rr < hi)).any() else np.nan
            for lo, hi in RINGS
        ]
        rows.append((t, Tm[a, b], r[a] * 1e3, b * dx * 1e3, np.abs(rho - 1).max() + 1.0, *rings))

    a = np.array(rows)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    ax[0, 0].plot(a[:, 0], a[:, 1], "o-", color="#c0392b")
    ax[0, 0].set_title("solid Tmax(t)"); ax[0, 0].set_ylabel("K")
    ax[0, 1].plot(a[:, 0], a[:, 2], "o-", color="#2c3e50", label="r of Tmax")
    ax[0, 1].axhline(12.7, ls=":", color="0.4", label="sphere surface 12.7 mm")
    ax[0, 1].set_title("radial position of Tmax"); ax[0, 1].set_ylabel("r [mm]")
    for k, (lo, hi) in enumerate(RINGS):
        ax[1, 0].plot(a[:, 0], a[:, 5 + k], "o-", label="%g–%g mm" % (lo * 1e3, hi * 1e3))
    ax[1, 0].set_title("ring-mean solid T"); ax[1, 0].set_ylabel("K")
    ax[1, 1].plot(a[:, 0], a[:, 4], "o-", color="#27ae60")
    ax[1, 1].set_title("max |rho-1| + 1")
    for x in ax.ravel():
        x.set_xlabel("t [s]"); x.grid(alpha=0.3); x.legend(fontsize=8)
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
