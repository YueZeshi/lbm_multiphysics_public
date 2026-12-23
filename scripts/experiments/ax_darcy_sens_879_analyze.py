"""Analyse the 879 K Darcy-coefficient sensitivity family .

Role:
    Reads the five legs written by ``ax_darcy_sens_879_runner.py`` plus the
    baseline leg (``runs/sampling_axT879_u01``, darcy 2.5e6, 500 s window,
    truncated to 300 s for the comparison) and prints/plots how the pyrolysis
    response depends on ``initialCondition.solid.darcy``:

      * te_Ys_050 / te_Ys_075 / te_Ys_025  (m_total/m0 crossings, linear interp)
      * X_end(300 s) = 1 - m_total/m0
      * solid- and gas-centre peak temperature inside the window
      * the same against the experimental anchors (``anchors.csv``: 879 K
        experiment te50 = 139.9 s, y_end = 0.171)

    Carrier health (peak ``rho_lat``) is NOT read here: it needs the checkpoint
    writer, so it is produced separately by
    ``scripts/experiments/ax_carrier_health.py`` (one call per leg).
Callers: none (command-line analysis; writes the figure + the reading table).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_darcy_sens_879_analyze.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
OUT_FIG = REPO / "tests/docs/experiments/figs/ax_darcy_sens_879_2026-10-22.png"
OUT_TXT = REPO / "tests/docs/experiments/data/ax_darcy_sens_879_2026-10-22.txt"

# tag, darcy [m^-2], sampling dir
LEGS = [
    ("dc0", 0.0, "sampling_axT879_u01_sens_dc0"),
    ("dc1e6", 1.0e6, "sampling_axT879_u01_sens_dc1e6"),
    ("baseline", 2.5e6, "sampling_axT879_u01"),
    ("dc1e7", 1.0e7, "sampling_axT879_u01_sens_dc1e7"),
    ("dc1e8", 1.0e8, "sampling_axT879_u01_sens_dc1e8"),
    ("dc1e9", 1.0e9, "sampling_axT879_u01_sens_dc1e9"),
    ("dc1e10", 1.0e10, "sampling_axT879_u01_sens_dc1e10"),
    ("dc1e11", 1.0e11, "sampling_axT879_u01_sens_dc1e11"),
]
WINDOW = 300.0  # the sensitivity legs run to 300 s; the baseline is truncated
LEVELS = (0.75, 0.50, 0.25)
EXP = {"te_Ys_075": 83.2, "te_Ys_050": 139.9, "te_Ys_025": 223.0, "y_end": 0.1710}


def read_series(path: Path, value_col: str) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"empty {path}")
    keys = list(rows[0])
    t_key = keys[0]
    t = np.array([float(r[t_key]) for r in rows])
    y = np.array([float(r[value_col]) for r in rows])
    return t, y


def load_leg(folder: Path) -> dict[str, np.ndarray] | None:
    if not folder.is_dir():
        return None
    t_w, wood = read_series(folder / "wood_S_global_integral.csv", "wood_S")
    _, inter = read_series(folder / "intermediate_S_global_integral.csv", "intermediate_S")
    _, char = read_series(folder / "char_S_global_integral.csv", "char_S")
    t_ts, ts = read_series(folder / "TS_center_point.csv", "TS_center (K)")
    _, tf = read_series(folder / "TF_center_point.csv", "TF_center (K)")
    m0 = float(wood[0])
    keep = t_w <= WINDOW + 1e-9
    return {
        "t": t_w[keep],
        "ys": ((wood + inter + char) / m0)[keep],
        "ts": ts[t_ts <= WINDOW + 1e-9],
        "t_ts": t_ts[t_ts <= WINDOW + 1e-9],
        "tf": tf[t_ts <= WINDOW + 1e-9],
        "m0": np.array([m0]),
    }


def crossing(t: np.ndarray, y: np.ndarray, level: float) -> float | None:
    for i in range(1, len(y)):
        if y[i] <= level:
            if y[i] == y[i - 1]:
                return float(t[i])
            f = (y[i - 1] - level) / (y[i - 1] - y[i])
            return float(t[i - 1] + f * (t[i] - t[i - 1]))
    return None


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.0})
    rows = []
    for tag, darcy, folder in LEGS:
        data = load_leg(RUNS / folder)
        if data is None:
            print(f"[miss] {tag}: {folder}")
            continue
        te = {f"te_Ys_{int(l * 100):02d}": crossing(data["t"], data["ys"], l) for l in LEVELS}
        rows.append({
            "tag": tag,
            "darcy": darcy,
            "te050": te["te_Ys_50"],
            "te075": te["te_Ys_75"],
            "te025": te["te_Ys_25"],
            "y_end": float(data["ys"][-1]),
            "x_end": 100.0 * (1.0 - float(data["ys"][-1])),
            "ts_peak": float(np.max(data["ts"])),
            "ts_end": float(data["ts"][-1]),
            "t_peak": float(data["t_ts"][int(np.argmax(data["ts"]))]),
            "tf_peak": float(np.max(data["tf"])),
            "t_end": float(data["t"][-1]),
        })

    ts_label = f"TS@{WINDOW:.0f}s"
    hdr = (f"{'darcy':>10} {'te50[s]':>8} {'/exp':>6} {'te75[s]':>8} {'te25[s]':>8} "
           f"{'y_end':>7} {'X_end[%]':>9} {'TSpeak[K]':>10} {'t_pk[s]':>8} {ts_label:>9}")
    lines = [f"879 K x inlet 0.010 m/s x darcy sweep (window {WINDOW:.0f} s)", "",
             "exp anchors: te75 = 83.2, te50 = 139.9, te25 = 223.0 s, y_end = 0.171", "",
             hdr, "-" * len(hdr)]
    print(f"\n=== 879 K Darcy sensitivity (window {WINDOW:.0f} s) ===")
    print("exp anchors: te75 = 83.2, te50 = 139.9, te25 = 223.0 s, y_end = 0.171")
    print(hdr)

    def num(value: float | None, width: int = 8, spec: str = ".1f") -> str:
        if value is None:
            return f"{'--':>{width}}"
        return f"{value:>{width}{spec}}"

    for r in rows:
        te50 = r["te050"]
        ratio = "--" if te50 is None else f"{te50 / EXP['te_Ys_050']:.3f}"
        lines.append(
            f"{r['darcy']:>10.3g} {num(te50)} {ratio:>6} {num(r['te075'])} "
            f"{num(r['te025'])} {r['y_end']:>7.4f} {r['x_end']:>9.2f} "
            f"{r['ts_peak']:>10.1f} {r['t_peak']:>8.1f} {r['ts_end']:>9.1f}")
        print(lines[-1])
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- figure: te50 and TS response vs darcy coefficient ----
    d = np.array([r["darcy"] for r in rows])
    te50 = np.array([r["te050"] if r["te050"] else np.nan for r in rows])
    ts = np.array([r["ts_end"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)

    ax1.semilogx(d[1:], te50[1:], "o-", color="#1f5fa8", lw=1.9, ms=6, label="LBM te (m/m0 = 0.5)")
    ax1.axhline(EXP["te_Ys_050"], color="#d1651b", ls="--", lw=1.4,
                label=f"experiment {EXP['te_Ys_050']:.1f} s")
    ax1.set_xlabel("Darcy coefficient  D$_c$  (m$^{-2}$)")
    ax1.set_ylabel("te$_{50}$  (s)")
    ax1.set_title("Half-mass time vs Darcy coefficient", fontsize=10.5)
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=8.6)

    ax2.semilogx(d[1:], ts[1:], "s-", color="#1f5fa8", lw=1.9, ms=6,
                 label=f"LBM solid-centre T @ {WINDOW:.0f} s")
    ax2.axhline(EXP["y_end"], color="none")  # keep axis honest, no line
    ax2.set_xlabel("Darcy coefficient  D$_c$  (m$^{-2}$)")
    ax2.set_ylabel("solid-centre temperature (K)")
    ax2.set_title(f"Centre temperature at t = {WINDOW:.0f} s", fontsize=10.5)
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=8.6)

    for ax in (ax1, ax2):
        ax.axvline(1.1e7, color="#666666", ls=":", lw=1.2)
    ax1.text(1.25e7, ax1.get_ylim()[0] + 2.0, "D$_c$ ceiling\n1.1e7", fontsize=7.8, color="#666666")

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_FIG.with_suffix(f".{ext}"), bbox_inches="tight",
                    facecolor="white", dpi=220)
    plt.close(fig)
    print(f"\nwrote {OUT_FIG.relative_to(REPO)}")
    print(f"wrote {OUT_TXT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
