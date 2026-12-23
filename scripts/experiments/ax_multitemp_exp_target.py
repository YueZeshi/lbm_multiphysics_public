#!/usr/bin/env python
"""Multi-temperature LBM-vs-experiment scoreboard (exp = target, OF = reference).

Role:
    Rebuild the per-temperature comparison of the ax pyrolysis legs against the
    **Park experiment** (the target) and against the **OpenFOAM** references
    (reference only -- OF is NOT a target, see `docs/of/` and the
    data-replacement banner in `data/reference/park_macro_tga/README.md`).

Callers:
    scripts/experiments/ax_sutherland_t736_ab.py (shares the bench loader),
    ,
    .

Data provenance :
    * `ofax` rows in `data/reference/park_macro_tga/anchors.csv` were replaced
      by the upstream pjzuk/porousGasificationFoam @ a9da3e5 (OpenFOAM-v2606)
      six-temperature rerun; `of3d` is still the build and the dataset
      README forbids tabulating of3d next to ofax.  This script therefore
      prints of3d in a separate, explicitly stale block.
    * m0 of the new ofax is the *geometric* initial solid mass
      (4.451175e-05 kg) -- only normalised m/m0 quantities are comparable.

Outputs (all ASCII in figures: DejaVu Sans has no CJK glyphs):
    * a text scoreboard on stdout (and optionally appended to a data file),
    * two figures: per-temperature scoreboard and the 736 K curve comparison.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_multitemp_exp_target.py
    .venv/Scripts/python.exe scripts/experiments/ax_multitemp_exp_target.py \\
        --write-data tests/docs/experiments/data/ax_multitemp_exp_target_.txt
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
from reference import load_park_macro_tga_anchors  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 console
    sys.stdout.reconfigure(errors="replace")

# --- bench loader (same definitions as the OF anchor script) ----------------
_spec = importlib.util.spec_from_file_location(
    "_bench", ROOT / "scripts" / "experiments" / "bench_lbm_vs_of_macro_tga.py")
assert _spec and _spec.loader
BENCH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BENCH)

LEVELS = (633, 688, 736, 783, 831, 879)

# --- LBM legs: label -> (sampling dir, provenance note) ---------------------
# NOTE: the u=0.005 family was run on 03:14-03:54, which SPANS the
# density-ledger commit 31a02eaf (03:33) -> tree binding is uncertain for that
# family; the u=0.01 family and every 736 K leg below are current-tree.
LEG_U005 = "runs/sampling_axT{level}_ngs_dh_nb"
LEG_U005_NOTE = "u=0.005 leg, 2026-10-22 03:14-03:54 (spans 31a02eaf 03:33 -> tree uncertain)"
LEG_U01 = "runs/sampling_axT{level}_u01"
LEG_U01_NOTE = "u=0.010 leg, current tree (parallel session, 2026-10-22 14:28-)"


def leg_dirs() -> dict[str, tuple[Path, str]]:
    """Return {label: (sampling dir, provenance note)} for every leg on disk."""
    out: dict[str, tuple[Path, str]] = {}
    for lv in LEVELS:
        p = ROOT / LEG_U005.format(level=lv)
        if (p / "wood_S_global_integral.csv").exists():
            out[f"LBM u0.005 {lv}K"] = (p, LEG_U005_NOTE)
        p = ROOT / LEG_U01.format(level=lv)
        if (p / "wood_S_global_integral.csv").exists():
            out[f"LBM u0.010 {lv}K"] = (p, LEG_U01_NOTE)
    for tag, note in (
        ("suth", "736 K current-tree base leg (Sutherland viscosity)"),
        ("constctl", "736 K current-tree constant-viscosity control"),
        ("suth_nasa7", "736 K current-tree + fluid cp NASA-7"),
        ("suth_solidderived", "736 K current-tree + solid thermalDiff derived"),
        ("suth_darcy6e10", "736 K current-tree + darcy 6e10"),
        ("suth_scmschmidt", "736 K current-tree + species Schmidt/Sutherland diffusivity"),
    ):
        p = ROOT / f"runs/sampling_axT736_ngs_dh_nb_{tag}"
        if (p / "wood_S_global_integral.csv").exists():
            out[f"LBM 736K {tag}"] = (p, note)
    return out


def metrics(run: dict) -> dict[str, float | None]:
    """Anchor quantities of one LBM leg (same definitions as the OF anchors)."""
    t = np.asarray(run["t"], dtype=float)
    ys = np.asarray(run["solid"], dtype=float) / float(run["m0_solid"])
    wf = np.asarray(run["wood"], dtype=float) / float(run["m0_wood"])
    out: dict[str, float | None] = {}
    for thr in BENCH.YS_RUNGS:
        out[f"te_Ys_{int(round(thr * 100)):03d}"] = BENCH.crossing(t, ys, thr)
    for thr in BENCH.WOOD_RUNGS:
        key = {0.50: "te_wood_050", 0.10: "te_wood_010", 0.01: "te_wood_001"}[thr]
        out[key] = BENCH.crossing(t, wf, thr)
    out["y_solid_end"] = float(ys[-1])
    out["t_end_s"] = float(t[-1])
    probes = run.get("probes", {})
    for label, key in (("TS_center", "TS_center_end_K"), ("TS_surface", "TS_surface_end_K")):
        pr = probes.get(label)
        out[key] = float(pr[1][-1]) if pr else None
    ts = probes.get("TS_center")
    if ts is not None:
        out["TS_center_peak_K"] = float(np.max(ts[1]))
        out["TS_center_peak_t_s"] = float(ts[0][int(np.argmax(ts[1]))])
    return out


def g(v, fmt="%.1f"):
    return "n/a" if v is None else (fmt % v)


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-data", type=Path, default=None,
                    help="append the scoreboard to this file (UTF-8, LF)")
    ap.add_argument("--figs", type=Path, default=ROOT / "tests/docs/experiments/figs")
    args = ap.parse_args()

    anchors = load_park_macro_tga_anchors()
    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit("=" * 118)
    emit("Park macro-TGA scoreboard -- TARGET = Park experiment;  OpenFOAM = reference only")
    emit("=" * 118)
    emit("")
    emit("OF data provenance (2026-10-22):")
    emit("  ofax = upstream pjzuk/porousGasificationFoam @ a9da3e5 / OpenFOAM-v2606 six-temperature rerun")
    emit("         (endTime 800 s for all six levels; replaces the 2026-09 build with regressions R1/R2).")
    emit("  of3d = still the 2026-09 build -> STALE; the dataset README forbids tabulating it next to ofax.")
    emit("  ofax m0 = 4.451175e-05 kg (geometric initial solid mass) -> only normalised m/m0 is comparable.")
    emit("")

    legs = leg_dirs()

    # ---------------- per-temperature table -------------------------------
    emit("-" * 118)
    emit("A) per-temperature: te_Ys_050 / te_Ys_025 and Y_solid(end)")
    emit("-" * 118)
    emit(f"{'level':>6} {'leg':>22} {'t_end':>8} {'te50':>8} {'exp50':>8} {'LBM/exp':>9} "
         f"{'ofax50':>8} {'LBM/ofax':>9} {'Ys_end':>8} {'exp Ys':>8} {'ofax Ys':>8} {'LBM/expYs':>9}")
    rows: list[dict] = []
    for lv in LEVELS:
        exp = anchors.get((lv, "experiment"), {})
        ofax = anchors.get((lv, "ofax"), {})
        for label, (path, note) in legs.items():
            if f"{lv}K" not in label:
                continue
            run = BENCH.load_lbm(path)
            m = metrics(run)
            rows.append({"level": lv, "label": label, "m": m, "note": note})
            r_exp = ratio(m["te_Ys_050"], exp.get("te_Ys_050"))
            r_ofax = ratio(m["te_Ys_050"], ofax.get("te_Ys_050"))
            r_ye = ratio(m["y_solid_end"], exp.get("y_solid_end"))
            emit(f"{lv:>6} {label:>22} {g(m['t_end_s'], '%.0f'):>8} {g(m['te_Ys_050'], '%.1f'):>8} "
                 f"{g(exp.get('te_Ys_050'), '%.1f'):>8} {g(r_exp, '%.3f'):>9} "
                 f"{g(ofax.get('te_Ys_050'), '%.1f'):>8} {g(r_ofax, '%.3f'):>9} "
                 f"{g(m['y_solid_end'], '%.4f'):>8} {g(exp.get('y_solid_end'), '%.4f'):>8} "
                 f"{g(ofax.get('y_solid_end'), '%.4f'):>8} {g(r_ye, '%.3f'):>9}")
    emit("")
    emit("notes:")
    for label, (_p, note) in legs.items():
        emit(f"  {label:>22} : {note}")
    emit("")

    # ---------------- OF reference block (ofax only) + stale of3d ----------
    emit("-" * 118)
    emit("B) reference block: new ofax (upstream v2606) vs experiment")
    emit("-" * 118)
    emit(f"{'level':>6} {'source':>6} {'t_end':>7} {'te50':>8} {'te025':>8} {'te090':>8} {'Ys_end':>9} "
         f"{'TsC_peak':>9} {'@t':>7}")
    for lv in LEVELS:
        for src in ("experiment", "ofax"):
            a = anchors.get((lv, src), {})
            emit(f"{lv:>6} {src:>6} {g(a.get('t_end_s'), '%.0f'):>7} {g(a.get('te_Ys_050'), '%.1f'):>8} "
                 f"{g(a.get('te_Ys_025'), '%.1f'):>8} {g(a.get('te_Ys_090'), '%.1f'):>8} "
                 f"{g(a.get('y_solid_end'), '%.4f'):>9} {g(a.get('Ts_center_peak_K'), '%.1f'):>9} "
                 f"{g(a.get('Ts_center_peak_t_s'), '%.0f'):>7}")
    emit("")
    emit("  ofax/exp te_Ys_050 ratio per level (OF is a reference, not a target):")
    for lv in LEVELS:
        e = anchors.get((lv, "experiment"), {}).get("te_Ys_050")
        o = anchors.get((lv, "ofax"), {}).get("te_Ys_050")
        emit(f"    {lv:>6} K : ofax/exp = {g(ratio(o, e), '%.3f')}")
    emit("")
    emit("STALE reference (2026-09 build; NOT comparable with the new ofax rows above):")
    emit(f"{'level':>6} {'te50':>8} {'te025':>8} {'Ys_end':>9} {'TsC_peak':>9}")
    for lv in LEVELS:
        a = anchors.get((lv, "of3d"), {})
        emit(f"{lv:>6} {g(a.get('te_Ys_050'), '%.1f'):>8} {g(a.get('te_Ys_025'), '%.1f'):>8} "
             f"{g(a.get('y_solid_end'), '%.4f'):>9} {g(a.get('Ts_center_peak_K'), '%.1f'):>9}")
    emit("")

    # ---------------- figures ---------------------------------------------
    fig_dir = args.figs
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        emit(f"[warn] matplotlib unavailable ({exc}); figures skipped")
    else:
        _figures(plt, fig_dir, anchors, legs, rows)

    if args.write_data:
        p = args.write_data
        p.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(lines) + "\n"
        with p.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        emit(f"[data] appended {len(lines)} lines to {p}")
    return 0


def _figures(plt, fig_dir: Path, anchors, legs, rows) -> None:
    """Two ASCII-labelled figures: scoreboard + 736 K curves."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.titlesize": 11.5, "axes.labelsize": 10,
                         "legend.fontsize": 8.2, "figure.dpi": 150,
                         "savefig.dpi": 220})
    C_EXP = "#202020"
    C_OFAX = "#7B4AB5"
    C_LBM = "#2369A8"

    # ---- figure 1: per-temperature scoreboard -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    ax = axes[0]
    lv = list(LEVELS)
    exp50 = [anchors.get((t, "experiment"), {}).get("te_Ys_050") for t in lv]
    ofax50 = [anchors.get((t, "ofax"), {}).get("te_Ys_050") for t in lv]
    ax.plot(lv, exp50, "o-", color=C_EXP, linewidth=1.8, markersize=6, label="Park experiment (target)")
    ax.plot(lv, ofax50, "s--", color=C_OFAX, linewidth=1.5, markersize=5.5,
            label="OF ofax v2606 (reference)")
    seen = set()
    for r in rows:
        if r["level"] not in lv:
            continue
        te = r["m"]["te_Ys_050"]
        if te is None:
            continue
        style = "o" if "u0.010" in r["label"] else "^"
        if r["label"] in seen:
            continue
        seen.add(r["label"])
        if r["level"] == 736:
            lab = "LBM 736 K variants (viscosity / cp / solid-alpha / darcy)" if "v736" not in seen else None
            seen.add("v736")
        elif "u0.010" in r["label"]:
            lab = "LBM u=0.010 family (831/879 K)" if "fam010" not in seen else None
            seen.add("fam010")
        else:
            lab = "LBM u=0.005 per-T family (633-879 K)" if "fam005" not in seen else None
            seen.add("fam005")
        ax.plot([r["level"]], [te], style, color=C_LBM, markersize=7, alpha=0.85, label=lab)
    ax.set_xlabel("Furnace temperature (K)")
    ax.set_ylabel("te_Ys_050 (s)")
    ax.set_title("Half-conversion time: LBM legs vs experiment (target) and OF (reference)")
    ax.grid(True, color="#d9dfe7", linewidth=0.65)
    ax.legend(loc="upper right", framealpha=0.95)

    ax = axes[1]
    ratios = []
    for r in rows:
        e = anchors.get((r["level"], "experiment"), {}).get("te_Ys_050")
        ratios.append((r["level"], ratio(r["m"]["te_Ys_050"], e), r["label"]))
    for lvl, style, col, lab in ((633, "^", "#9A6FB0", "LBM u=0.005 per-T family (633-879 K)"),
                                 (688, "^", "#9A6FB0", ""),
                                 (736, "o", C_LBM, "LBM 736 K variants (viscosity / cp / solid-alpha / darcy)"),
                                 (783, "^", "#9A6FB0", ""),
                                 (831, "^", "#9A6FB0", ""),
                                 (879, "^", "#9A6FB0", "")):
        xs = [x for x in (r[0] for r in ratios) if x == lvl]
        ys = [r[1] for r in ratios if r[0] == lvl and r[1] is not None]
        if not ys:
            continue
        ax.plot(xs, ys, style, color=col, markersize=7, alpha=0.8, label=lab if lab else None)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="1.0 = matches experiment")
    ax.set_xlabel("Furnace temperature (K)")
    ax.set_ylabel("LBM te_Ys_050 / experiment te_Ys_050")
    ax.set_title("Ratio to the experiment (target); 1.0 = exact")
    ax.grid(True, color="#d9dfe7", linewidth=0.65)
    ax.legend(loc="best", framealpha=0.95)
    fig.suptitle("Park macro-TGA scoreboard | exp = target, OF ofax (v2606) = reference", fontsize=11)
    png = fig_dir / "ax_multitemp_scoreboard_2026-10-22.png"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"[fig] {png}")

    # ---- figure 2: 736 K curves ------------------------------------------
    ref = ROOT / "data" / "reference" / "park_macro_tga" / "736K"
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 8.0), sharex=True, constrained_layout=True)

    def read_pairs(path: Path, tcol: str, ycol: str):
        """Read a reference CSV whose header is a '#'-comment line.

        The reference files carry trailing prose after the column names
        (`# time_s, m_over_m0   (Park macro-TGA, ...)`) -- keep only the
        leading token of every field, and keep as many fields as the data rows
        have.
        """
        import csv
        rows_: list[list[str]] = []
        header: list[str] | None = None
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.reader(fh):
                if not r:
                    continue
                if r[0].startswith("#"):
                    # csv already split the comment on commas -> use ALL fields,
                    # not just the first one (the header has >= 2 columns).
                    names = [c.strip().split("(")[0].strip() for c in r]
                    names[0] = names[0].lstrip("#").strip()
                    if names and names[0] == "time_s":
                        header = names
                    continue
                if header is None:
                    header = [x.strip() for x in r]
                    continue
                rows_.append(r)
        if header is None:
            raise SystemExit(f"{path}: no header found")
        ncol = min(len(header), len(rows_[0]))
        header = header[:ncol]
        ti = header.index(tcol)
        yi = header.index(ycol)
        t = np.array([float(r[ti]) for r in rows_])
        y = np.array([float(r[yi]) for r in rows_])
        return t, y

    # experiment mass loss
    te, ye = read_pairs(ref / "experiment" / "massdrop_736K_column.csv", "time_s", "m_over_m0")
    ax = axes[1]
    ax.plot(te, 100.0 * (1.0 - ye), "o--", color=C_EXP, linewidth=1.8, markersize=3.4,
            label="Park experiment mass loss (target)")
    # OF ofax mass loss
    to, yo = read_pairs(ref / "ofax" / "mass_yields.csv", "time_s", "m_total_m0")
    ax.plot(to, 100.0 * (1.0 - yo), "-", color=C_OFAX, linewidth=1.8, label="OF ofax v2606 (reference)")
    for label in ("LBM 736K suth", "LBM 736K suth_nasa7", "LBM 736K suth_solidderived"):
        for run_label, (p, _n) in legs.items():
            if run_label != label:
                continue
            run = BENCH.load_lbm(p)
            t = np.asarray(run["t"], dtype=float)
            solid = np.asarray(run["solid"], dtype=float)
            m0 = float(run["m0_solid"])
            ax.plot(t, 100.0 * (1.0 - solid / m0), linewidth=1.7,
                    label=f"LBM {label.replace('LBM 736K ', '')}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mass loss / conversion (%)")
    ax.set_title("736 K solid mass loss: LBM legs vs experiment (target) and OF (reference)")
    ax.grid(True, color="#d9dfe7", linewidth=0.65)
    ax.legend(loc="lower right", framealpha=0.95, ncol=1)
    ax.set_xlim(0, 800)
    ax.set_ylim(0, 100)

    ax = axes[0]
    # experiment (fig3 digitised centre)
    p_fig3 = ROOT / "data" / "reference" / "park_macro_tga" / "fig3" / "park_fig3_T736_center.csv"
    t_exp, tc_exp = read_pairs(p_fig3, "time_s", "T_K")
    ax.plot(t_exp, tc_exp, "--", color=C_EXP, linewidth=1.8, label="Park experiment centre (Fig.3, target)")
    # OF ofax centre probe
    t_of, tc_of = read_pairs(ref / "ofax" / "temperature_probes_1s.csv", "time_s", "Ts_solid_center_K")
    ax.plot(t_of, tc_of, "-", color=C_OFAX, linewidth=1.8, label="OF ofax v2606 solid centre (reference)")
    for label in ("LBM 736K suth", "LBM 736K suth_solidderived"):
        for run_label, (p, _n) in legs.items():
            if run_label != label:
                continue
            run = BENCH.load_lbm(p)
            pr = run.get("probes", {}).get("TS_center")
            if pr is None:
                continue
            ax.plot(pr[0], pr[1], linewidth=1.7, color=C_LBM,
                    label=f"LBM {label.replace('LBM 736K ', '')} TS_center")
    ax.axhline(736, color="#777777", linestyle=":", linewidth=1.1, label="Furnace setpoint 736 K")
    ax.set_ylabel("Solid centre temperature (K)")
    ax.set_title("736 K solid centre temperature")
    ax.grid(True, color="#d9dfe7", linewidth=0.65)
    ax.legend(loc="lower right", framealpha=0.95)
    ax.set_ylim(290, 900)
    fig.suptitle("Park macro-TGA 736 K | exp = target, OF ofax (v2606) = reference | 800 s", fontsize=11)
    png2 = fig_dir / "ax_T736_curves_vs_exp_ofref_2026-10-22.png"
    fig.savefig(png2, bbox_inches="tight", facecolor="white")
    fig.savefig(png2.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"[fig] {png2}")


if __name__ == "__main__":
    raise SystemExit(main())
