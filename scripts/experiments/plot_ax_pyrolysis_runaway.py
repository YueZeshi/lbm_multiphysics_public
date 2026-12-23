"""Plot the ax pyrolysis run-away: peak velocity and peak temperature vs time.

Reads ``__LBM_PROGRESS__`` JSON lines from production logs (they are emitted by
``run/runner.py``) and draws one panel per quantity.  The sentinel ``vmax``
(-1e10 = NaN) is drawn as a break, so a collapsed arm is visible as a cliff
rather than a spike.

Usage:
    python scripts/experiments/plot_ax_pyrolysis_runaway.py \
        --arm "darcy + birth"     runs/ngs_prod.log \
        --arm "darcy-high + birth" runs/ngs_dh_prod.log \
        --arm "darcy-high, no birth" runs/ngs_dh_nb_prod.log \
        --out runs/ax_ngs_dh_nb_bench/runaway.png
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAT = re.compile(r"__LBM_PROGRESS__ (\{.*\})")


def read_log(path: Path):
    t, vmax, tmax = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = PAT.search(line)
        if not m:
            continue
        try:
            row = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        t.append(float(row["t"]))
        v = float(row["vmax"])
        vmax.append(v if v >= 0.0 else float("nan"))
        tmax.append(float(row["tmax"]))
    return t, vmax, tmax


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs=2, action="append", metavar=("LABEL", "LOG"))
    ap.add_argument("--out", type=Path, default=Path("runs/ax_pyrolysis_runaway.png"))
    args = ap.parse_args()

    arms = [(lab, read_log(Path(log))) for lab, log in (args.arm or [])]
    if not arms:
        raise SystemExit("no --arm given")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]
    for k, (label, (t, vmax, tmax)) in enumerate(arms):
        c = colors[k % len(colors)]
        axes[0].plot(t, vmax, "-", color=c, lw=1.6, label=label)
        axes[1].plot(t, tmax, "-", color=c, lw=1.6, label=label)

    axes[0].axhline(0.3, color="0.3", ls="--", lw=1.0)
    axes[0].text(5, 0.31, "VELOCITY_LIMIT = 0.3 (clamp)", fontsize=8, color="0.3")
    axes[0].set_xlabel("t [s]")
    axes[0].set_ylabel("max |u| [LU]")
    axes[0].set_title("(a) peak lattice velocity")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("max T [K]")
    axes[1].set_title("(b) peak gas temperature")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("ax 736 K Park leg: the run-away responds to the birth-enthalpy companion, not the drag lane")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
