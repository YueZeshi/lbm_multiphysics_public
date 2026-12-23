"""Plot the 879 K Darcy-coefficient sensitivity family .

Role:
    Draws the three panels that carry the argument of
    ````:

      (a) solid mass fraction m/m0 vs time for the five legs + the baseline
      (b) solid-centre temperature vs time for the same legs
      (c) peak lattice density (``rho_lat``, the pressure carrier) vs D_c,
          read from the carrier-health reports that
          ``scripts/experiments/ax_carrier_health.py`` wrote under
          ``tests/docs/experiments/data/ax_darcy_sens_879_carrier_<tag>.txt``

    The reference curves come from the corrected upstream dataset
    ``data/reference/park_macro_tga_of_v2606`` (OpenFOAM-v2606 @ a9da3e5).
Callers: none (command-line; writes the figure next to the report).

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_darcy_sens_879.py
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
REF = REPO / "data/reference/park_macro_tga_of_v2606"
OUT_FIG = REPO / "tests/docs/experiments/figs/ax_darcy_sens_879_curves_2026-10-22.png"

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
COLORS = {
    "dc0": "#7b8794",
    "dc1e6": "#2f7d6d",
    "baseline": "#1f5fa8",
    "dc1e7": "#d1651b",
    "dc1e8": "#b3323c",
    "dc1e9": "#6a2c8f",
    "dc1e10": "#1b6f8a",
    "dc1e11": "#8a6d1b",
}
LABEL = {
    "dc0": "$D_c$ = 0",
    "dc1e6": "$1\\times10^{6}$",
    "baseline": "$2.5\\times10^{6}$ (production)",
    "dc1e7": "$1\\times10^{7}$",
    "dc1e8": "$1\\times10^{8}$",
    "dc1e9": "$1\\times10^{9}$",
    "dc1e10": "$1\\times10^{10}$",
    "dc1e11": "$1\\times10^{11}$",
}
WINDOW = 300.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def leg_series(folder: Path) -> dict[str, np.ndarray]:
    def col(name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
        rows = read_csv(folder / name)
        t = np.array([float(r[list(r)[0]]) for r in rows])
        y = np.array([float(r[key]) for r in rows])
        keep = t <= WINDOW + 1e-9
        return t[keep], y[keep]

    t_w, wood = col("wood_S_global_integral.csv", "wood_S")
    _, inter = col("intermediate_S_global_integral.csv", "intermediate_S")
    _, char = col("char_S_global_integral.csv", "char_S")
    t_ts, ts = col("TS_center_point.csv", "TS_center (K)")
    return {"t": t_w, "ys": (wood + inter + char) / wood[0], "t_ts": t_ts, "ts": ts}


def peak_rho(tag: str) -> tuple[float, float] | None:
    path = REPO / f"tests/docs/experiments/data/ax_darcy_sens_879_carrier_{tag}.txt"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"peak_rho_lat = ([\d.]+) @ t = ([\d.]+) s", text)
    return (float(m.group(1)), float(m.group(2))) if m else None


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.6})
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), constrained_layout=True)

    # ---- (a) mass loss, (b) centre temperature ----
    ax_a, ax_b = axes[0], axes[1]
    for tag, _, folder in LEGS:
        if not (RUNS / folder).is_dir():
            continue
        s = leg_series(RUNS / folder)
        style = "--" if tag in ("dc1e9", "dc1e11") else "-"
        ax_a.plot(s["t"], s["ys"], style, color=COLORS[tag], lw=2.0,
                  label=f"LBM {LABEL[tag]}")
        ax_b.plot(s["t_ts"], s["ts"], style, color=COLORS[tag], lw=2.0,
                  label=f"LBM {LABEL[tag]}")

    of = read_csv(REF / "of_ax_level879.csv")
    of_t = np.array([float(r["time_s"]) for r in of])
    of_m = np.array([float(r["m_total_m0"]) for r in of])
    of_ts = np.array([float(r["T_solid_center_K"]) for r in of])
    keep = of_t <= WINDOW + 1e-9
    ax_a.plot(of_t[keep], of_m[keep], color="#111111", lw=1.7, ls="-.",
              label="OpenFOAM ax (v2606)")
    ax_b.plot(of_t[keep], of_ts[keep], color="#111111", lw=1.7, ls="-.",
              label="OpenFOAM ax (v2606)")

    exp = read_csv(REF / "exp_level879.csv")
    exp_t, exp_m, exp_tc = [], [], []
    for r in exp:
        if not r["time_s"]:
            continue
        exp_t.append(float(r["time_s"]))
        exp_m.append(float(r["m_over_m0"]) if r["m_over_m0"] else np.nan)
        exp_tc.append(float(r["T_center_K"]) if r["T_center_K"] else np.nan)
    exp_t, exp_m, exp_tc = map(np.array, (exp_t, exp_m, exp_tc))
    keep = exp_t <= WINDOW + 1e-9
    ax_a.plot(exp_t[keep], exp_m[keep], "o", ms=3.4, mfc="none", mec="#d1651b",
              mew=1.1, label="Park experiment (Fig. 3)")
    ax_b.plot(exp_t[keep], exp_tc[keep], "o", ms=3.4, mfc="none", mec="#d1651b",
              mew=1.1, label="Park experiment (Fig. 3)")

    ax_a.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax_a.set_xlabel("physical time (s)")
    ax_a.set_ylabel("solid mass fraction  m/m$_0$")
    ax_a.set_title("(a) mass loss vs Darcy coefficient", fontsize=10.2)
    ax_a.set_xlim(0, WINDOW)
    ax_a.set_ylim(0.1, 1.02)
    ax_a.grid(alpha=0.25)
    ax_a.legend(fontsize=7.4, loc="lower left")

    ax_b.axhline(879.0, color="#888888", ls=":", lw=1.0)
    ax_b.set_xlabel("physical time (s)")
    ax_b.set_ylabel("solid-centre temperature (K)")
    ax_b.set_title("(b) centre temperature vs Darcy coefficient", fontsize=10.2)
    ax_b.set_xlim(0, WINDOW)
    ax_b.grid(alpha=0.25)
    ax_b.legend(fontsize=7.4, loc="lower right")

    # ---- (c) carrier peak vs Dc ----
    ax_c = axes[2]
    xs, ys, tags = [], [], []
    for tag, darcy, _ in LEGS:
        hit = peak_rho(tag)
        if hit is None:
            continue
        xs.append(darcy)
        ys.append(hit[0])
        tags.append(tag)
    order = np.argsort(xs)
    d = np.array(xs)[order]
    rho = np.array(ys)[order]
    tags = [tags[i] for i in order]

    plot_mask = d > 0
    ax_c.semilogx(d[plot_mask], rho[plot_mask], "o-", color="#1f5fa8", lw=1.9, ms=6.5,
                  label="peak rho$_{lat}$ (pressure carrier)")
    if (~plot_mask).any():
        ax_c.text(0.035, 0.30,
                  f"no-drag arm ($D_c$ = 0):\npeak +{100 * (rho[~plot_mask][0] - 1):.0f} % at 50 s",
                  transform=ax_c.transAxes, fontsize=7.6, color="#7b8794")
    present = [t for t, m in zip(tags, plot_mask) if m]
    for x, y, tag in zip(d[plot_mask], rho[plot_mask], present):
        dx, dy, ha, va = (0, 8, "center", "bottom")
        if tag == "dc1e7":
            dx, dy, ha = (8, -14, "left")
        elif tag == "dc1e8":
            dx, dy, ha, va = (-24, -14, "right", "top")
        elif tag == "dc1e9":
            dx, dy, ha, va = (24, -14, "left", "top")
        if tag in ("dc1e10", "dc1e11"):
            continue  # identical to 1e9; annotated once below
        ax_c.annotate(f"+{100 * (y - 1):.0f} %", (x, y), textcoords="offset points",
                      xytext=(dx, dy), ha=ha, va=va, fontsize=7.6, color="#333333")
    if "dc1e11" in present:
        ax_c.annotate("$10^{9}$…$10^{11}$: identical to 4 digits\n(pore velocity frozen)",
                      (3.2e10, rho[-1]), textcoords="offset points", xytext=(0, -30),
                      ha="center", va="top", fontsize=7.4, color="#333333")
    ax_c.axhspan(1.0, 1.10, color="#2f7d6d", alpha=0.14)
    ax_c.text(1.2e6, 1.045, "Ma$^2$ budget (+10 %)", fontsize=7.4, color="#2f7d6d")
    ax_c.axhline(2.0, color="#b3323c", ls="--", lw=1.1)
    ax_c.text(1.2e6, 2.04, "carrier saturated (+100 %)", fontsize=7.4, color="#b3323c")
    ax_c.set_xlim(5e5, 4e11)
    ax_c.set_xlabel("Darcy coefficient  D$_c$  (m$^{-2}$)")
    ax_c.set_ylabel("peak lattice density  rho$_{lat}$  (-)")
    ax_c.set_title("(c) pressure carrier vs Darcy coefficient", fontsize=10.2)
    ax_c.grid(alpha=0.25, which="both")
    ax_c.legend(fontsize=7.6, loc="upper left")

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_FIG.with_suffix(f".{ext}"), bbox_inches="tight",
                    facecolor="white", dpi=220)
    plt.close(fig)
    print(f"wrote {OUT_FIG.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
