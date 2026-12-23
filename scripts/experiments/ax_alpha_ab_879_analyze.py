"""Compare the constant-alpha vs derived-alpha legs at 879 K (darcy 1e10, const cp).

Role:
    Tests the claim that switching solid thermalDiff from
    `constant 1.6534e-7` to `derived (k/(cp*rhos))` changes nothing while the
    solid is pure wood and only deviates once charring lowers cp (alpha grows
    +28 %).  Prints where the two curves start to separate and plots them with a
    difference panel.
Callers: the operator (2026-10-22 solid-conduction investigation).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_alpha_ab_879_analyze.py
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
TAGS = (("const", "constant 1.6534e-7"), ("derived", "derived k/(cp*rhos)"))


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


def te(t: np.ndarray, ys: np.ndarray, level: float) -> float:
    below = np.where(ys <= level)[0]
    if below.size == 0:
        return math.nan
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    if not (math.isfinite(y0) and math.isfinite(y1)) or y0 == y1:
        return float(t[i])
    return float(t[i - 1] + (y0 - level) * (t[i] - t[i - 1]) / (y0 - y1))


def leg(tag: str) -> dict[str, np.ndarray]:
    sdir = REPO / f"runs/sampling_axT879_alpha_ab_alpha_{tag}"
    parts = {f: read_sampling(sdir / f"{f}_S_global_integral.csv") for f in FIELDS}
    t = parts["wood"]["t (s)"]
    total = sum(parts[f][list(parts[f])[1]] for f in FIELDS)
    ys = total / float(total[0])
    ts = read_sampling(sdir / "TS_center_point.csv")
    tf = read_sampling(sdir / "TF_center_point.csv")
    return {"t": t, "ys": ys, "ts": ts[list(ts)[1]], "tf": tf[list(tf)[1]]}


def main() -> int:
    exp = read_plain(REF / "exp_level879.csv", {"t": "time_s", "m": "m_over_m0", "T": "T_center_K"})
    of = read_plain(REF / "of_ax_level879.csv",
                    {"t": "time_s", "m": "m_total_m0", "T": "T_solid_center_K"})
    legs = {tag: leg(tag) for tag, _ in TAGS}

    base = legs["const"]
    t = base["t"]
    dts = legs["derived"]["ts"] - base["ts"]
    dys = legs["derived"]["ys"] - base["ys"]

    def first_time(arr: np.ndarray, thr: float) -> float:
        idx = np.where(np.abs(arr) > thr)[0]
        return float(t[int(idx[0])]) if idx.size else math.nan

    rows = []
    rows.append(("te75 [s]", te(base["t"], base["ys"], 0.75), te(legs["derived"]["t"], legs["derived"]["ys"], 0.75)))
    rows.append(("te50 [s]", te(base["t"], base["ys"], 0.5), te(legs["derived"]["t"], legs["derived"]["ys"], 0.5)))
    rows.append(("te25 [s]", te(base["t"], base["ys"], 0.25), te(legs["derived"]["t"], legs["derived"]["ys"], 0.25)))
    for when in (20.0, 50.0, 100.0, 150.0, 200.0, 300.0):
        i = int(np.argmin(np.abs(t - when)))
        rows.append((f"Ts_centre @ {t[i]:.0f} s [K]", base["ts"][i], legs["derived"]["ts"][i]))
        rows.append((f"m/m0 @ {t[i]:.0f} s [-]", base["ys"][i], legs["derived"]["ys"][i]))

    fig = plt.figure(figsize=(13.8, 7.4), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.22)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_dm = fig.add_subplot(gs[1, 1])

    colours = {"const": "#1f5fa8", "derived": "#c0392b"}
    for tag, label in TAGS:
        d = legs[tag]
        ax_m.plot(d["t"], d["ys"], color=colours[tag], lw=2.0,
                  label=f"LBM alpha {label}")
        ax_t.plot(d["t"], d["ts"], color=colours[tag], lw=2.0,
                  label=f"LBM solid centre, alpha {label}")
    ax_m.plot(exp["t"], exp["m"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
    ax_m.plot(of["t"], of["m"], color="#7f8c8d", lw=1.8, ls=(0, (7, 3)), zorder=5,
              label="OpenFOAM ax v2606")
    ax_m.axhline(0.5, color="#999999", lw=0.9, ls="--")
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel(r"solid mass fraction  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss  —  darcy 1e10, const cp", fontsize=10)

    ax_t.plot(exp["t"], exp["T"], color="#000000", lw=2.2, marker="o", ms=4.0, mfc="none",
              mew=1.3, markevery=6, zorder=6, label="Park experiment (Fig. 3)")
    ax_t.plot(of["t"], of["T"], color="#7f8c8d", lw=1.8, ls=(0, (7, 3)), zorder=5,
              label="OpenFOAM ax v2606")
    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("centre temperature (K)")
    ax_t.set_title("(b) centre temperature", fontsize=10)

    ax_d.plot(t, dts, color="#c0392b", lw=1.8, label=r"$\Delta T_s$ = derived $-$ constant")
    ax_d.axhline(0.0, color="#666666", lw=0.9)
    for thr, style in ((0.05, ":"), (1.0, "--")):
        ax_d.axhline(thr, color="#999999", lw=0.8, ls=style)
        ax_d.axhline(-thr, color="#999999", lw=0.8, ls=style)
    ax_d.set_xlabel("physical time (s)")
    ax_d.set_ylabel(r"$\Delta T_s$ (K)")
    ax_d.set_title("(c) alpha-basis difference, solid centre", fontsize=10)

    ax_dm.plot(t, dys * 100.0, color="#1f8a5f", lw=1.8, label=r"$\Delta(m/m_0)$ (pp)")
    ax_dm.axhline(0.0, color="#666666", lw=0.9)
    ax_dm.set_xlabel("physical time (s)")
    ax_dm.set_ylabel(r"$\Delta(m/m_0)$  (percentage points)")
    ax_dm.set_title("(d) alpha-basis difference, mass", fontsize=10)

    for ax in (ax_m, ax_t, ax_d, ax_dm):
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(0, float(t[-1]) + 2.0)
    ax_m.legend(frameon=False, fontsize=7.2, loc="upper right")
    ax_t.legend(frameon=False, fontsize=7.2, loc="upper left")
    ax_d.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax_dm.legend(frameon=False, fontsize=8.0, loc="upper left")

    fig.suptitle(
        "879 K, darcy 1e10, constant gas cp — solid thermalDiff: constant 1.6534e-7 vs derived k/(cp*rhos)\n"
        f"max |dTs| = {np.nanmax(np.abs(dts)):.3f} K at t = {t[int(np.nanargmax(np.abs(dts)))]:.0f} s"
        f"   |   first |dTs| > 0.05 K at t = {first_time(dts, 0.05):.1f} s"
        f"   |   te50 {te(base['t'], base['ys'], 0.5):.1f} vs {te(legs['derived']['t'], legs['derived']['ys'], 0.5):.1f} s",
        fontsize=9.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    FIGS.mkdir(parents=True, exist_ok=True)
    png = FIGS / "ax_T879_alpha_ab_const_vs_derived_2026-10-22.png"
    fig.savefig(png)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)

    DATA.mkdir(parents=True, exist_ok=True)
    txt = DATA / "ax_T879_alpha_ab_const_vs_derived_2026-10-22.txt"
    lines = [
        "alpha basis A/B, 879 K, darcy 1e10, const gas cp, eps 0.6, inlet 0.010 m/s",
        "legs: runs/sampling_axT879_alpha_ab_alpha_const | ..._alpha_derived",
        f"{'quantity':28s} {'constant':>12s} {'derived':>12s} {'delta':>12s}",
    ]
    for name, a, b in rows:
        lines.append(f"{name:28s} {a:12.3f} {b:12.3f} {b - a:12.3f}")
    lines += [
        f"{'max |dTs| [K]':28s} {np.nanmax(np.abs(dts)):12.3f}",
        f"{'t of max |dTs| [s]':28s} {t[int(np.nanargmax(np.abs(dts)))]:12.1f}",
        f"{'first |dTs|>0.05K [s]':28s} {first_time(dts, 0.05):12.1f}",
        f"{'first |dTs|>1K [s]':28s} {first_time(dts, 1.0):12.1f}",
        f"figure {png.relative_to(REPO)}",
    ]
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
