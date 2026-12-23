"""Visualise the two levers that moved te50 at 879 K on 2026-10-22.

Role:
    Panel (a)/(b): mass loss and centre temperature of the two legs that ran on
    the new (apparent-density) solid-diffusivity basis — eps ramp vs eps 0.6.
    Panel (c): every attributable te50 reading at 879 K as a lever waterfall, so
    "the porosity removal" (83.2 -> 77.8 s) can be read against "the eps ramp"
    (108.1 -> 77.8 s) and against the old baselines.
Callers: the operator; the 2026-10-22 solid-conduction investigation.

Provenance of the numeric-only points (curves not on disk any more):
    * 2.5e6 / const alpha / const cp / eps 0.6: runs/sampling_axT879_u01
    * 6e10 / const alpha / const cp / eps 0.6: te50 136.7 s, reported in
      tests/docs/experiments/data/ax_dh6e10_879_2026-10-22.txt
    * 6e10 + NASA-7 + derived-on-rhos_matrix / eps ramp: te50 83.2 s, the run
      that was superseded when the alpha basis changed (log kept in
      runs/final_u01_2026-10-22/ax_T879_final_u01.stdout.log)

Usage:
    .venv/Scripts/python.exe scripts/experiments/plot_ax_alpha_eps_levers_879.py
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REF = REPO / "data/reference/park_macro_tga_of_v2606"
FIGS = REPO / "tests/docs/experiments/figs"
DATA = REPO / "tests/docs/experiments/data"
FIELDS = ("wood", "intermediate", "char")


def read_sampling(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    k = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[k:]))))
    out: dict[str, list[float]] = {}
    for col in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col]))
            except (TypeError, ValueError):
                vals.append(math.nan)
        out[col] = np.array(vals)
    return out


def read_plain(path: Path, cols: dict[str, str]) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key, col in cols.items():
        vals = []
        for r in rows:
            try:
                vals.append(float((r.get(col) or "").strip()))
            except ValueError:
                vals.append(np.nan)
        out[key] = np.array(vals)
    return out


def te50(t: np.ndarray, ys: np.ndarray) -> float:
    below = np.where(ys <= 0.5)[0]
    if below.size == 0:
        return math.nan
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    if not (math.isfinite(y0) and math.isfinite(y1)) or y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - 0.5) * (t[i] - t[i - 1]) / (y0 - y1))


def leg(tag: str) -> dict[str, np.ndarray]:
    sdir = REPO / f"runs/sampling_axT879_final_u01{tag}"
    parts = {f: read_sampling(sdir / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)
    ys = total / float(total[0])
    ts = read_sampling(sdir / "TS_center_point.csv")
    out = {"t": t, "ys": ys, "ts": ts[list(ts)[1]]}
    out["te50"] = te50(t, ys)
    return out


def main() -> int:
    exp = read_plain(REF / "exp_level879.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
    of = read_plain(REF / "of_ax_level879.csv",
                    {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})
    ramp = leg("")          # eps 0.70 -> 0.92 (Park Eq.15)
    eps06 = leg("_eps06")   # eps = 0.6 constant

    fig = plt.figure(figsize=(13.8, 8.6), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.92), hspace=0.30, wspace=0.22)

    ax_m = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, :])

    ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.4, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")
    ax_m.plot(ramp["t"], ramp["ys"], color="#1f5fa8", lw=2.0, zorder=6,
              label=f"LBM: eps 0.70$\\to$0.92 ramp  ({ramp['te50']:.1f} s)")
    ax_m.plot(eps06["t"], eps06["ys"], color="#1f8a5f", lw=2.0, zorder=6,
              label=f"LBM: eps = 0.6 constant  ({eps06['te50']:.1f} s)")
    ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel(r"solid mass fraction  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss", fontsize=10)

    ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.4, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=8, label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], color="#c0392b", lw=2.0, ls=(0, (7, 3)), zorder=7,
              label="OpenFOAM ax v2606")
    ax_t.plot(ramp["t"], ramp["ts"], color="#1f5fa8", lw=2.0, zorder=6,
              label="LBM solid centre: eps ramp")
    ax_t.plot(eps06["t"], eps06["ts"], color="#1f8a5f", lw=2.0, zorder=6,
              label="LBM solid centre: eps 0.6")
    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("centre temperature (K)")
    ax_t.set_title("(b) centre temperature", fontsize=10)

    rows = [
        ("2.5e6  ·  const $\\alpha$  ·  const $c_p$  ·  $\\varepsilon$ 0.6", 149.8, "#8c8c8c"),
        ("6e10  ·  const $\\alpha$  ·  const $c_p$  ·  $\\varepsilon$ 0.6", 136.7, "#a9a9a9"),
        ("6e10 + NASA-7 + derived ($\\rho_\\mathrm{matrix}$)  ·  $\\varepsilon$ ramp", 83.2, "#7f9db9"),
        ("6e10 + NASA-7 + derived ($\\rho_\\mathrm{bulk}$)  ·  $\\varepsilon$ ramp   ← this change",
         ramp["te50"], "#1f5fa8"),
        ("6e10 + NASA-7 + derived ($\\rho_\\mathrm{bulk}$)  ·  $\\varepsilon$ 0.6", eps06["te50"], "#1f8a5f"),
    ]
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    ypos = np.arange(len(rows))[::-1]
    ax_b.barh(ypos, values, color=colors, height=0.62, zorder=3)
    for y, v in zip(ypos, values):
        ax_b.text(v - 2.5, y, f"{v:.1f} s", va="center", ha="right", fontsize=9.0,
                  color="white", fontweight="bold", zorder=4)
    ax_b.axvline(exp["m"].size and 139.9, color="#000000", lw=1.6, ls="--", zorder=5)
    ax_b.text(0.985, 0.78, "experiment 139.9 s", transform=ax_b.transAxes, fontsize=8.6,
              ha="right", va="center", color="#000000")
    ax_b.axvline(128.5, color="#c0392b", lw=1.4, ls=(0, (7, 3)), zorder=5)
    ax_b.text(0.985, 0.90, "OpenFOAM 128.5 s", transform=ax_b.transAxes, fontsize=8.6,
              ha="right", va="center", color="#c0392b")
    ax_b.set_yticks(ypos)
    ax_b.set_yticklabels(labels, fontsize=9.0)
    ax_b.set_xlim(0, 175)
    ax_b.set_xlabel("te50  (m/$m_0$ = 0.5)  [s]")
    ax_b.set_title("(c) te50 by lever  —  879 K", fontsize=10)
    ax_b.grid(axis="x", alpha=0.3, lw=0.6, zorder=0)
    ax_b.invert_yaxis()

    ax_m.grid(alpha=0.25, lw=0.6)
    ax_m.set_xlim(0, 320)
    ax_m.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax_t.grid(alpha=0.25, lw=0.6)
    ax_t.set_xlim(0, 320)
    ax_t.legend(frameon=False, fontsize=7.4, loc="upper left")

    fig.suptitle(
        "879 K Park 25.4 mm wood sphere — what the solid-diffusivity basis and the "
        "surface emissivity actually moved (2026-10-22)\n"
        "porosity removal: 83.2 -> %.1f s (-6.5 %%); eps ramp vs 0.6: %.1f -> %.1f s"
        % (ramp["te50"], eps06["te50"], ramp["te50"]),
        fontsize=9.6,
    )
    fig.tight_layout(rect=(0.235, 0, 1, 0.94))

    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / "ax_T879_alpha_eps_levers_2026-10-22.png"
    fig.savefig(png, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / "ax_T879_alpha_eps_levers_2026-10-22.txt"
    lines = [
        "te50 lever table, 879 K, Park 25.4 mm sphere, 2026-10-22",
        f"curve legs: runs/sampling_axT879_final_u01 (eps ramp) te50 {ramp['te50']:.2f} s",
        f"            runs/sampling_axT879_final_u01_eps06 te50 {eps06['te50']:.2f} s",
        "numeric-only legs: see module docstring for provenance",
    ] + [f"{lab:78s} {val:7.1f} s" for lab, val, _ in rows] + [
        f"{'experiment (Park 2010 Fig. 3)':78s} {139.9:7.1f} s",
        f"{'OpenFOAM ax v2606 (upstream a9da3e5)':78s} {128.5:7.1f} s",
        f"alpha basis effect (83.2 -> {ramp['te50']:.2f}): {100 * (ramp['te50'] / 83.2 - 1):+.1f} %",
        f"eps effect ({eps06['te50']:.2f} -> {ramp['te50']:.2f}): {100 * (ramp['te50'] / eps06['te50'] - 1):+.1f} %",
        f"figure {png.relative_to(REPO)}",
    ]
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
