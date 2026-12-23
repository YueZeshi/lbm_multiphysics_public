"""Six-temperature verdict table against the acceptance criteria."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import compare_park_macro_tga_scan as C  # noqa: E402, N812

LEGS = {
    633: "runs/sampling_ax_T633_baseline_band",
    688: "runs/sampling_ax_T688_baseline_band",
    736: "runs/sampling_ax_T736_baseline_band",
    783: "runs/sampling_ax_T783_baseline_band",
    831: "runs/sampling_ax_T831_baseline_band",
    879: "runs/sampling_ax_T879_baseline_band",
}

# criterion name -> (quantity, threshold, side)
CRITERIA = {
    "X_end vs OFax <= 1.0 pt": 1.0,
    "X_end vs exp <= 2.0 pt": 2.0,
    "te90 vs OFax <= 40 s": 40.0,
    "te90 vs exp <= 60 s": 60.0,
    "te50 vs OFax <= 25 s": 25.0,
    "te50 vs exp <= 40 s": 40.0,
    "Tc_peak vs OFax <= 60 K": 60.0,
    "Tc_peak vs Fig3 <= 30 K": 30.0,
    "Ts_peak vs OFax <= 30 K": 30.0,
    "Ts_peak vs Fig3 <= 30 K": 30.0,
}


def _ref(ref, level, source, key):
    return float(ref.get((level, source), {}).get(key, math.nan))


def main() -> int:
    ref = C.load_reference(C.DEFAULT_REFERENCE)
    rows = {}
    for level, rel in LEGS.items():
        leg = C.LbmLeg(ROOT / rel, "explicit")
        m = leg.metrics()
        tc, ts = leg.center, leg.surface
        row = {
            "X_end": m["conversion_end_pct"],
            "te90": m.get("te_Ys_090", math.nan),
            "te50": m.get("te_Ys_050", math.nan),
            "Tc_peak": float(np.max(tc.y)),
            "Tc_peak_t": float(tc.t[int(np.argmax(tc.y))]),
            "Ts_peak": float(np.max(ts.y)),
            "Tc@250": float(np.interp(250.0, tc.t, tc.y)) if leg.t_end >= 250 else math.nan,
            "Ts@100": float(np.interp(100.0, ts.t, ts.y)) if leg.t_end >= 100 else math.nan,
            "t_end": leg.t_end,
            "rows": leg.rows,
        }
        rows[level] = row

    lines: list[str] = []
    lines.append("| T [K] | 腿终点 t [s] | X_end LBM/exp/OFax [%] | te90 LBM/exp/OFax [s] | "
                 "Tc_peak LBM/Fig3/OFax [K] | Ts_peak LBM/Fig3/OFax [K] |")
    lines.append("|---|---|---|---|---|---|")
    for level in sorted(rows):
        r = rows[level]
        lines.append(
            f"| {level} | {r['t_end']:.0f} | {r['X_end']:.2f} / "
            f"{_ref(ref, level, 'exp_mass', 'conversion_end_pct'):.2f} / "
            f"{_ref(ref, level, 'ofax', 'conversion_end_pct'):.2f} | "
            f"{r['te90']:.1f} / {_ref(ref, level, 'exp_mass', 'te_Ys_090'):.1f} / "
            f"{_ref(ref, level, 'ofax', 'te_Ys_090'):.1f} | "
            f"{r['Tc_peak']:.1f} / {_ref(ref, level, 'fig3_center', 'T_center_peak_K'):.1f} / "
            f"{_ref(ref, level, 'ofax', 'T_center_peak_K'):.1f} | "
            f"{r['Ts_peak']:.1f} / {_ref(ref, level, 'fig3_surface', 'T_surface_peak_K'):.1f} / "
            f"{_ref(ref, level, 'ofax', 'T_surface_peak_K'):.1f} |"
        )

    lines.append("")
    lines.append("| 判据 | " + " | ".join(str(t) for t in sorted(rows)) + " |")
    lines.append("|---|" + "---|" * len(rows))
    verdict_counts = {key: 0 for key in CRITERIA}
    for crit, limit in CRITERIA.items():
        cells = []
        for level in sorted(rows):
            r = rows[level]
            if crit.startswith("X_end"):
                value = abs(r["X_end"] - _ref(ref, level, "ofax" if "OFax" in crit else "exp_mass",
                                              "conversion_end_pct"))
            elif crit.startswith("te90"):
                value = abs(r["te90"] - _ref(ref, level, "ofax" if "OFax" in crit else "exp_mass",
                                             "te_Ys_090"))
            elif crit.startswith("te50"):
                value = abs(r["te50"] - _ref(ref, level, "ofax" if "OFax" in crit else "exp_mass",
                                             "te_Ys_050"))
            elif crit.startswith("Tc_peak"):
                source = "ofax" if "OFax" in crit else "fig3_center"
                value = abs(r["Tc_peak"] - _ref(ref, level, source, "T_center_peak_K"))
            else:
                source = "ofax" if "OFax" in crit else "fig3_surface"
                value = abs(r["Ts_peak"] - _ref(ref, level, source, "T_surface_peak_K"))
            ok = value <= limit
            verdict_counts[crit] += int(ok)
            cells.append(f"{value:.2f}{'' if ok else '*'}")
        lines.append(f"| {crit} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("* 标记 = 超判据。判据来自 `ax_macro_tga_3way_reference_2026-10-20.md` §6；"
                 "633 K 实验失重表未到平台，X_end 对比只当作量级。")
    lines.append("")
    lines.append("判据通过数（6 温度）：" + "；".join(
        f"{crit.split(' ')[0]} {verdict_counts[crit]}/6" for crit in CRITERIA))

    text = "\n".join(lines) + "\n"
    out = ROOT / "_tmp/figs_scan/verdict.md"
    out.write_text(text, encoding="utf-8", newline="")
    print(text)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
