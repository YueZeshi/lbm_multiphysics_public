"""Plot LBM (ax new format) vs porousGasificationFoam vs Park experiment (macro-TGA).

Judgement (crossings / Y_solid / wood / char) is taken verbatim from
``bench_lbm_vs_of_macro_tga.py`` -- this script only draws what that script
prints, so the figure and the table can never disagree.

Usage:
    python scripts/experiments/plot_ax_vs_of_macro_tga.py runs/sampling_axT736_ngs \
        --level 736 --out runs/ax_ngs_bench/vs_of_736.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "data"))
import bench_lbm_vs_of_macro_tga as bench  # noqa: E402
from reference import load_park_macro_tga_anchors  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"


def load_exp(level: int):
    p = REF / f"{level}K" / "experiment" / f"massdrop_{level}K_column.csv"
    if not p.exists():
        return None
    names, cols = bench.read_csv(p)
    return cols[:, 0], cols[:, 1]


def of_series(level: int, src: str) -> dict:
    return bench.load_of(level, src)


def interp(seq, tq):
    return bench.interp(seq[0], seq[1], tq)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sampling_dir", type=Path)
    ap.add_argument("--level", type=int, default=736)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default="ax-ngs")
    args = ap.parse_args()

    run = bench.load_lbm(args.sampling_dir)
    la = bench.lbm_anchors(run)
    anchors = load_park_macro_tga_anchors(level_k=args.level)
    ofs = {s: of_series(args.level, s) for s in ("of3d", "ofax")}
    exp = load_exp(args.level)

    t = np.asarray(run["t"])
    ys = np.asarray(run["solid"]) / run["m0_solid"]
    wf = np.asarray(run["wood"]) / run["m0_wood"]
    cf = np.asarray(run["char"]) / run["m0_solid"]

    out = args.out or (ROOT / "runs" / "ax_ngs_bench" / f"vs_of_{args.level}.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # ── (a) solid mass fraction ────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t, ys, "k-", lw=2.2, label=f"LBM ax new fmt ({args.label})")
    for src, c in (("of3d", "tab:blue"), ("ofax", "tab:cyan")):
        seq = ofs[src].get("m_total_m0")
        if seq:
            ax.plot(seq[0], seq[1], "--", color=c, lw=1.6, label=f"OF {src}")
    if exp is not None:
        ax.plot(exp[0], exp[1], "o-", color="tab:red", ms=4, lw=1.2,
                label="Park experiment 736 K")
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("Y_solid = m_solid/m0 [-]")
    ax.set_title("(a) solid conversion")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xlim(0, max(600.0, float(t[-1])))

    # ── (b) wood + char ────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(t, wf, "k-", lw=2.2, label="LBM wood/m0")
    ax.plot(t, cf, "k--", lw=1.8, label="LBM char/m0")
    for src, c in (("of3d", "tab:blue"), ("ofax", "tab:cyan")):
        seq = ofs[src].get("m_wood_m0")
        if seq:
            ax.plot(seq[0], seq[1], "--", color=c, lw=1.4, label=f"OF {src} wood")
        seqc = ofs[src].get("m_char_m0")
        if seqc:
            ax.plot(seqc[0], seqc[1], ":", color=c, lw=1.4, label=f"OF {src} char")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("mass / m0 [-]")
    ax.set_title("(b) wood (solid) and char")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xlim(0, max(600.0, float(t[-1])))

    # ── (c) solid temperature probes ───────────────────────────────────────
    ax = axes[2]
    tc = run["probes"].get("TS_center")
    if tc:
        ax.plot(tc[0], tc[1], "k-", lw=2.2, label="LBM TS_center")
    ts = run["probes"].get("TS_surface")
    if ts:
        ax.plot(ts[0], ts[1], "k:", lw=1.6, label="LBM TS_surface (top pole)")
    for src, c in (("of3d", "tab:blue"), ("ofax", "tab:cyan")):
        seqt = ofs[src].get("Ts_solid_center_K")
        if seqt:
            ax.plot(seqt[0], seqt[1], "--", color=c, lw=1.4, label=f"OF {src} Ts center")
        seqs = ofs[src].get("Ts_solid_surface_K")
        if seqs:
            ax.plot(seqs[0], seqs[1], ":", color=c, lw=1.2, label=f"OF {src} Ts surf")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("T_s [K]")
    ax.set_title("(c) solid temperature")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_xlim(0, max(600.0, float(t[-1])))

    fig.suptitle(
        f"ax new format (affine p + EOS rho_g + chemistry) vs OF / Park exp @ {args.level} K"
        f"   —  te_wood_010: LBM {la.get('te_wood_010') or float('nan'):.0f} s,"
        f" of3d {anchors.get((args.level, 'of3d'), {}).get('te_wood_010') or float('nan'):.0f} s",)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=130)
    print("wrote", out)

    # ── printed judgement table (same numbers as the bench script) ─────────
    rows = ("te_Ys_090", "te_Ys_075", "te_Ys_050", "te_Ys_025",
            "te_wood_050", "te_wood_010", "te_wood_001", "char_m0_end",
            "y_solid_end")
    print(f"\n{'key':<14}{'LBM':>10}{'of3d':>10}{'ofax':>10}{'exp':>10}   LBM/of3d")
    for key in rows:
        of = [anchors.get((args.level, s), {}).get(key) for s in ("of3d", "ofax", "experiment")]
        lbm = la.get(key)
        ratio = (lbm / of[0]) if (lbm and of[0]) else None
        fmt = "{:>10.3f}" if key in ("char_m0_end", "y_solid_end") else "{:>10.1f}"
        cells = "".join(fmt.format(v) if v is not None else f"{'-':>10}" for v in
                        [lbm, of[0], of[1], of[2]])
        print(f"{key:<14}{cells}   {ratio:.2f}x" if ratio else f"{key:<14}{cells}   -")

    # trajectory table at the bench script's sample times
    print(f"\n{'t[s]':>6}{'Ys_LBM':>9}{'Ys_of3d':>10}{'Ys_ofax':>10}{'wood_LBM':>10}"
          f"{'Ts_c_LBM':>10}{'Ts_c_of3d':>11}")
    for tq in bench.TRAJ_TIMES:
        if tq > t[-1]:
            continue
        row = f"{tq:>6.0f}{interp((t, ys), tq) or float('nan'):>9.3f}"
        for src in ("of3d", "ofax"):
            seq = ofs[src].get("m_total_m0")
            row += f"{interp(seq, tq) if seq else float('nan'):>10.3f}"
        row += f"{interp((t, wf), tq) or float('nan'):>10.3f}"
        row += f"{interp(tc, tq) if tc else float('nan'):>10.1f}"
        seqt = ofs["of3d"].get("Ts_solid_center_K")
        row += f"{interp(seqt, tq) if seqt else float('nan'):>11.1f}"
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
