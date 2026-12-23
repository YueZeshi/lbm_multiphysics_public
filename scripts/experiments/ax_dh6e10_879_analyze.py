"""Analyse the 879 K "darcy 6e10 baseline + one knob at a time" family.

Role:
    Read ``runs/sampling_axT879_u01_sens_dh6e10*`` (300 s production legs) plus
    the two reference runs (2.5e6 baseline ``runs/sampling_axT879_u01`` and the
    6e10 leg itself), rebuild the solid mass fraction, and tabulate the TGA
    anchors (te75/te50/te25, final solid fraction, conversion), the centre
    temperatures and the pressure-carrier peak.  Writes a text table and a
    two-panel figure.

Callers:
    .venv/Scripts/python.exe scripts/experiments/ax_dh6e10_879_analyze.py

The leg set (all 879 K, 300 s, DX=1e-3, DT=5e-3, gas cp=1000 reference):
    dh6e10            darcy 6.0e10 (new baseline; darcy-high lane)
    dh6e10_sdderived  + solid thermalDiff: derived
    dh6e10_nasa7      + gas capacity: NASA7
    dh6e10_both       + both
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "runs"
REF = REPO / "data/reference/park_macro_tga_of_v2606"
OUT_FIG = REPO / "tests/docs/experiments/figs/ax_T879_dh6e10_family_vs_exp_of_2026-10-22.png"
OUT_TXT = REPO / "tests/docs/experiments/data/ax_dh6e10_879_2026-10-22.txt"

WINDOW = 300.0
LEVELS = (0.75, 0.50, 0.25)
EXP = {"te_Ys_075": 83.2, "te_Ys_050": 139.9, "te_Ys_025": 223.0, "y_end": 0.1710}

# tag, label, sampling dir
LEGS = [
    ("dh6e10", "$D_c$ = 6e10 (new baseline)", "sampling_axT879_u01_sens_dh6e10"),
    ("dh6e10_sdderived", "+ solid alpha_s derived (k derived)", "sampling_axT879_u01_sens_dh6e10_sdderived"),
    ("dh6e10_nasa7", "+ gas cp NASA-7", "sampling_axT879_u01_sens_dh6e10_nasa7"),
    ("dh6e10_both", "+ both", "sampling_axT879_u01_sens_dh6e10_both"),
    ("dc2p5e6", "$D_c$ = 2.5e6 (old baseline)", "sampling_axT879_u01"),
]
REF_TAG = "dh6e10"


def read_series(path: Path, value_col: str) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"empty {path}")
    keys = list(rows[0])
    t_key = keys[0]
    t = np.array([float(r[t_key]) for r in rows])
    y = np.array([float(r[value_col]) for r in rows])
    keep = t <= WINDOW + 1e-9
    return t[keep], y[keep]


def interpolate_crossing(t: np.ndarray, ys: np.ndarray, level: float) -> float:
    below = np.nonzero(ys <= level)[0]
    if below.size == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return float(t[0])
    y0, y1 = ys[i - 1], ys[i]
    t0, t1 = t[i - 1], t[i]
    return float(t0 + (y0 - level) * (t1 - t0) / (y0 - y1))


def read_reference() -> dict[str, np.ndarray]:
    """Experiment (Park 2010 Fig. 3) and OpenFOAM ax v2606, 879 K."""
    exp = {}
    with (REF / "exp_level879.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for key, col in (("t", "time_s"), ("m", "m_over_m0"), ("T", "T_center_K")):
        vals = []
        for r in rows:
            raw = (r.get(col) or "").strip()
            try:
                vals.append(float(raw))
            except ValueError:
                vals.append(np.nan)
        exp[key] = np.array(vals)
    of = {}
    with (REF / "of_ax_level879.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for key, col in (("t", "time_s"), ("m", "m_total_m0"), ("T", "T_solid_center_K")):
        of[key] = np.array([float(r[col]) for r in rows])
    keep = of["t"] <= WINDOW + 1e-9
    for key in of:
        of[key] = of[key][keep]
    return {"exp": exp, "of": of}


def collect(tag: str, label: str, sampling_dir: str) -> dict[str, object]:
    base = RUNS / sampling_dir
    pools = {}
    for name in ("wood", "intermediate", "char"):
        t, y = read_series(base / f"{name}_S_global_integral.csv", f"{name}_S")
        pools[name] = y
    ys = pools["wood"] + pools["intermediate"] + pools["char"]
    m0 = ys[0]
    ys = ys / m0
    t_ts, ts = read_series(base / "TS_center_point.csv", "TS_center (K)")
    t_tf, tf = read_series(base / "TF_center_point.csv", "TF_center (K)")
    item: dict[str, object] = {
        "tag": tag,
        "label": label,
        "t": t,
        "ys": ys,
        "t_ts": t_ts,
        "ts": ts,
        "t_tf": t_tf,
        "tf": tf,
        "y_end": float(ys[-1]),
        "x_end_pct": 100.0 * (1.0 - float(ys[-1])),
        "ts_peak": float(np.max(ts)),
        "ts_peak_t": float(t_ts[int(np.argmax(ts))]),
        "ts_end": float(ts[-1]),
        "tf_end": float(tf[-1]),
    }
    for level in LEVELS:
        key = f"te_Ys_{int(level * 100):03d}"
        item[key] = interpolate_crossing(t, ys, level)
    return item


def main() -> int:
    missing = [d for _, _, d in LEGS if not (RUNS / d).is_dir()]
    items = [collect(tag, label, d) for tag, label, d in LEGS if (RUNS / d).is_dir()]
    lines = [
        "879 K, darcy 6e10 baseline + one knob at a time (window 0-300 s)",
        "anchor reference: Park macro-TGA at 879 K",
        f"missing legs: {', '.join(missing) if missing else 'none'}",
        "",
        f"{'leg':<26}{'te75':>8}{'te50':>8}{'te25':>8}{'Y_end':>8}{'X_end%':>8}{'Ts_pk':>9}{'Ts_end':>8}",
    ]
    for it in items:
        lines.append(
            f"{it['label']:<26}{it['te_Ys_075']:>8.1f}{it['te_Ys_050']:>8.1f}{it['te_Ys_025']:>8.1f}"
            f"{it['y_end']:>8.4f}{it['x_end_pct']:>8.2f}{it['ts_peak']:>9.1f}{it['ts_end']:>8.1f}"
        )
    lines.append("")
    lines.append(f"{'anchor (exp)':<26}{EXP['te_Ys_075']:>8.1f}{EXP['te_Ys_050']:>8.1f}{EXP['te_Ys_025']:>8.1f}{EXP['y_end']:>8.4f}")
    ref = next((it for it in items if it["tag"] == REF_TAG), None)
    if ref is not None:
        lines.append("")
        lines.append("relative to the 6e10 baseline:")
        for it in items:
            if it is ref:
                continue
            lines.append(
                f"  {it['label']:<24} dte50 {it['te_Ys_050'] - ref['te_Ys_050']:+6.1f} s"
                f"  dY_end {it['y_end'] - ref['y_end']:+.4f}"
                f"  dTs_peak {it['ts_peak'] - ref['ts_peak']:+.1f} K"
                f"  dTs_end {it['ts_end'] - ref['ts_end']:+.1f} K"
            )
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ref = read_reference()
    exp, of = ref["exp"], ref["of"]
    fig, (ax_m, ax_t) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)
    colors = {"dh6e10": "#1f4e9c", "dh6e10_sdderived": "#c0392b", "dh6e10_nasa7": "#e67e22",
              "dh6e10_both": "#7d3c98", "dc2p5e6": "#7f8c8d"}
    for it in items:
        style = ":" if it["tag"] == "dc2p5e6" else "-"
        ax_m.plot(it["t"], it["ys"], style, color=colors[it["tag"]], lw=1.5, alpha=0.85,
                  label=it["label"], zorder=3)
        ax_t.plot(it["t_ts"], it["ts"], style, color=colors[it["tag"]], lw=1.5, alpha=0.85,
                  label=it["label"], zorder=3)
    # references drawn last (on top) and thick so they cannot be mistaken for a leg
    exp_style = dict(color="#000000", lw=2.6, marker="o", ms=4.6, mfc="none", mew=1.5,
                     markevery=6, zorder=8, label="Park experiment (2010 Fig. 3)")
    of_style = dict(color="#c0392b", lw=2.2, ls=(0, (7, 3)), zorder=7,
                    label="OpenFOAM ax v2606")
    ax_m.plot(exp["t"], exp["m"], **exp_style)
    ax_m.plot(of["t"], of["m"], **of_style)
    ax_t.plot(exp["t"], exp["T"], **exp_style)
    ax_t.plot(of["t"], of["T"], **of_style)
    for ax in (ax_m, ax_t):
        ax.set_xlim(0, 320)
        ax.grid(alpha=0.25, lw=0.6)
    ax_m.axhline(0.5, ls="--", lw=0.9, color="#999999")
    ax_m.set_xlabel("physical time (s)")
    ax_m.set_ylabel("solid mass fraction  $m/m_0$ (-)")
    ax_m.set_title("(a) mass loss")
    ax_t.set_xlabel("physical time (s)")
    ax_t.set_ylabel("solid-centre temperature (K)")
    ax_t.set_title("(b) centre temperature")
    legend_handles, legend_labels = ax_m.get_legend_handles_labels()
    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=4, frameon=False,
               fontsize=8.2, handlelength=2.6)
    fig.suptitle("879 K park_macro — LBM (darcy 6e10 + one knob) vs PARK EXPERIMENT (black) and OpenFOAM ax v2606 (red dashed)",
                 fontsize=10.2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT_FIG)
    fig.savefig(OUT_FIG.with_suffix(".pdf"))
    print("\n".join(lines))
    print(f"\nwrote {OUT_FIG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
