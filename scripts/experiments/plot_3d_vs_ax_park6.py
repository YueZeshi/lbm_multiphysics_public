"""Plot the lbm3D park6 twins against the ax park6 six-temperature campaign.

Role: figure generator for the 3D-vs-ax evidence report.
Callers: manual (after ``compare_3d_vs_ax_park6.py``).

Reads ``park6_3d_vs_ax_curves_T{T}.csv`` (columns ``t_s, ax_X, ax_TS_center,
ax_TF_center, ax_TS_surface, d3_X, d3_TS_center, d3_TF_center, d3_TS_surface``)
and writes ``park6_3d_vs_ax_curves.png`` (mass loss / centre temperature) plus
``park6_3d_vs_ax_summary.png`` (end-state bars) into ``--out-dir``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TEMPS = (633, 688, 736, 783, 831, 879)


def load_curve(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="tests/docs/experiments/park6_3d_2026-11-01")
    args = ap.parse_args()
    base = REPO / args.dir

    cmap = plt.get_cmap("inferno")
    colors = {t: cmap(i / (len(TEMPS) - 1) * 0.85 + 0.05) for i, t in enumerate(TEMPS)}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), layout="constrained")
    ax_x, ax_ts, ax_tsurf = axes
    ends: dict[int, tuple[float, float, float, float]] = {}

    for temp in TEMPS:
        curve = load_curve(base / f"park6_3d_vs_ax_curves_T{temp}.csv")
        if curve is None:
            print(f"T{temp}: no curve csv, skipped")
            continue
        t = curve["t_s"]
        ax_x_vals = np.atleast_1d(curve["ax_X"])
        d3_x_vals = np.atleast_1d(curve["d3_X"])
        ax_ts_vals = np.atleast_1d(curve["ax_TS_center"])
        d3_ts_vals = np.atleast_1d(curve["d3_TS_center"])
        ax_ss_vals = np.atleast_1d(curve["ax_TS_surface"])
        d3_ss_vals = np.atleast_1d(curve["d3_TS_surface"])
        if t.size:
            ax_x.plot(t, 100.0 * ax_x_vals, color=colors[temp], lw=1.6, ls="-")
            ax_x.plot(t, 100.0 * d3_x_vals, color=colors[temp], lw=2.2, ls="--")
            ax_ts.plot(t, ax_ts_vals, color=colors[temp], lw=1.6, ls="-")
            ax_ts.plot(t, d3_ts_vals, color=colors[temp], lw=2.2, ls="--")
            ax_tsurf.plot(t, ax_ss_vals, color=colors[temp], lw=1.6, ls="-")
            ax_tsurf.plot(t, d3_ss_vals, color=colors[temp], lw=2.2, ls="--")
        # A leg still missing on one side has empty columns: keep it out of the end-state bars
        # instead of letting [-1] index a 0-d array (R16: refuse loudly, do not guess a value).
        if t.size and ax_x_vals.size and d3_x_vals.size and ax_ts_vals.size and d3_ts_vals.size:
            ends[temp] = (
                100.0 * float(ax_x_vals[-1]),
                100.0 * float(d3_x_vals[-1]),
                float(ax_ts_vals[-1]),
                float(d3_ts_vals[-1]),
            )
        else:
            print(f"T{temp}: incomplete curves (ax_x={ax_x_vals.size}, d3_x={d3_x_vals.size}), "
                  "excluded from the end-state bars")

    ax_x.set_xlabel("t [s]")
    ax_x.set_ylabel("mass loss X [%]")
    ax_x.set_title("TGA mass loss: ax (thin) vs lbm3D (thick dashed)")
    ax_x.grid(alpha=0.3)
    ax_ts.set_xlabel("t [s]")
    ax_ts.set_ylabel("TS_center [K]")
    ax_ts.set_title("Particle centre temperature")
    ax_ts.grid(alpha=0.3)
    ax_tsurf.set_xlabel("t [s]")
    ax_tsurf.set_ylabel("TS_surface [K]")
    ax_tsurf.set_title("Particle surface temperature")
    ax_tsurf.grid(alpha=0.3)

    handles = [
        plt.Line2D([], [], color="0.2", lw=1.6, ls="-", label="ax"),
        plt.Line2D([], [], color="0.2", lw=2.2, ls="--", label="lbm3D"),
    ]
    ax_x.legend(handles=handles, fontsize=9, loc="upper left")
    norm = Normalize(vmin=min(TEMPS), vmax=max(TEMPS))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=list(axes), orientation="horizontal", fraction=0.05, pad=0.14)
    cbar.set_label("furnace wall temperature [K]")
    out1 = base / "park6_3d_vs_ax_curves.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)

    if ends:
        temps = sorted(ends)
        x = np.arange(len(temps))
        w = 0.38
        fig2, axes2 = plt.subplots(1, 2, figsize=(12.0, 4.6))
        axes2[0].bar(x - w / 2, [ends[t][0] for t in temps], w, label="ax", color="#c05050")
        axes2[0].bar(x + w / 2, [ends[t][1] for t in temps], w, label="lbm3D", color="#4f7fbf")
        axes2[0].set_xticks(x, [str(t) for t in temps])
        axes2[0].set_xlabel("furnace wall temperature [K]")
        axes2[0].set_ylabel("mass loss X_end [%]")
        axes2[0].legend()
        axes2[0].grid(alpha=0.3, axis="y")
        axes2[1].bar(x - w / 2, [ends[t][2] for t in temps], w, label="ax", color="#c05050")
        axes2[1].bar(x + w / 2, [ends[t][3] for t in temps], w, label="lbm3D", color="#4f7fbf")
        axes2[1].set_xticks(x, [str(t) for t in temps])
        axes2[1].set_xlabel("furnace wall temperature [K]")
        axes2[1].set_ylabel("TS_center end [K]")
        axes2[1].legend()
        axes2[1].grid(alpha=0.3, axis="y")
        fig2.tight_layout()
        out2 = base / "park6_3d_vs_ax_summary.png"
        fig2.savefig(out2, dpi=150)
        plt.close(fig2)
        print(f"wrote {out1.relative_to(REPO)} and {out2.relative_to(REPO)}")
    else:
        print(f"wrote {out1.relative_to(REPO)} (no summary bars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
