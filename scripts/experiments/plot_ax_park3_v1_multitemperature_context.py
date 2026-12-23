"""Compare archived Park3 T736 v1 and the available 688 K legacy leg to OF.

The exact original v1 YAML is missing. The 688 K leg is an archived v1-named
curve, but its full parameter identity is unverified. 783/831 K are a distinct
documented OF-lattice/property family. This is not a strict v1 sweep.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/reference/park_macro_tga"
RUN = ROOT / "runs/benchmarks/park3_ax"
OUT = RUN / "sensitivity_comparison" / "t736_v1_and_multitemperature_context.png"


def read_csv(path: Path) -> np.ndarray:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row and not row[0].lstrip().startswith("#"):
                try:
                    rows.append([float(v.strip()) for v in row])
                except ValueError:
                    continue  # column header
    return np.asarray(rows, dtype=float)


def series(path: Path, col: int) -> tuple[np.ndarray, np.ndarray]:
    a = read_csv(path)
    return a[:, 0], a[:, col]


def mass_lbm(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    s = folder / "sampling"
    tw, w = series(s / "wood_S_global_integral.csv", 1)
    _, i = series(s / "intermediate_S_global_integral.csv", 1)
    _, c = series(s / "char_S_global_integral.csv", 1)
    m0 = float(w[0] + i[0] + c[0])
    return tw, 1 - (w + i + c) / m0

levels = [633, 688, 736, 783, 831, 879]
ends = {633: 1500, 688: 1200, 736: 800, 783: 600, 831: 600, 879: 500}
fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
metrics = []
for ax, T in zip(axes.flat, levels):
    run_dir = RUN / f"tscan_oflatt_2026-10-20/T{T}_park3_oflatt"
    if T == 633:
        run_dir = RUN / "tscan_ofprops_2026-10-20/T633_park3_ofprops"
    # v1 itself exists only at 736 K; use it in preference to the related scan there.
    if T == 736:
        run_dir = RUN / "ax_T736_park3_v1"
    if T == 879:
        lbm_t, lbm_temp = np.array([]), np.array([])  # archived LBM case diverged; do not plot its partial NaNs
    elif T == 633:
        run_dir = RUN / "tscan_ofprops_2026-10-20/T633_park3_ofprops"
        lbm_t, lbm_temp = series(run_dir / "sampling/TS_center_point.csv", 1)
    elif T == 736:
        run_dir = RUN / "ax_T736_park3_v1"
        lbm_t, lbm_temp = series(run_dir / "sampling/TS_center_point.csv", 1)
    else:
        lbm_t, lbm_temp = series(run_dir / "sampling/TS_center_point.csv", 1)
    of_t, of_temp = series(REF / f"{T}K/ofax/temperature_probes_1s.csv", 4)
    # OF probe files freeze after their listed valid end; preserve actual data, no plateaus.
    freeze = {633: None, 688: 546, 736: 384, 783: 281, 831: 251, 879: 244}[T]
    if freeze is not None:
        keep = of_t < freeze
        of_t, of_temp = of_t[keep], of_temp[keep]
    color = "tab:red" if T == 736 else "tab:blue"
    if lbm_t.size:
        is_v1 = T == 736
        label = ("LBM v1 736K" if is_v1 else
                 "LBM OF-lattice family (not v1)")
        ax.plot(lbm_t, lbm_temp, color=color, label=label, lw=2)
    ax.plot(of_t, of_temp, color="tab:orange", label="OpenFOAM (valid probe only)", lw=2, ls="--")
    peak_text = []
    if T == 633 and lbm_t.size:
        kl = int(np.argmax(lbm_temp))
        ax.scatter([lbm_t[kl]], [lbm_temp[kl]], s=24, color="tab:blue")
        peak_text.append("LBM only through 30s (incomplete)")
    elif lbm_t.size:
        kl = int(np.argmax(lbm_temp))
        ax.scatter([lbm_t[kl]], [lbm_temp[kl]], s=24, color="tab:red" if T == 736 else "tab:blue")
        if T == 736:
            peak_text.append(f"LBM v1 peak {lbm_temp[kl]:.1f} K @ {lbm_t[kl]:.0f}s")
        else:
            peak_text.append(f"LBM OF-lattice peak {lbm_temp[kl]:.1f} K @ {lbm_t[kl]:.0f}s (not v1)")
    else:
        peak_text.append("LBM invalid / no complete run")
    ko = int(np.argmax(of_temp))
    ax.scatter([of_t[ko]], [of_temp[ko]], s=24, color="tab:orange")
    ax.set(title=f"{T} K", xlabel="time [s]", ylabel="center solid temperature [K]", xlim=(0, ends[T]))
    ax.grid(alpha=.25)
    peak_text.append(f"OF peak {of_temp[ko]:.1f} K @ {of_t[ko]:.0f}s")
    ax.text(.02, .98, "\n".join(peak_text), transform=ax.transAxes, va="top", fontsize=8,
            bbox={"fc": "white", "alpha": .85, "ec": "0.8"})
    # Source identity is explicit in color, annotation and the mass-panel legend.
    # Mass curves: LBM is available in the complete scan family at all levels;
    # the 736 v1 leg is specifically included here as requested.
    if T == 879:
        lm_t, ml = np.array([]), np.array([])
    elif T == 736:
        lm_t, ml = mass_lbm(run_dir)
    else:
        md_dir = RUN / f"tscan_oflatt_2026-10-20/T{T}_park3_oflatt"
        if T == 633:
            md_dir = RUN / "tscan_ofprops_2026-10-20/T633_park3_ofprops"
        lm_t, ml = mass_lbm(md_dir)
    of_m_t, of_m = series(REF / f"{T}K/ofax/mass_yields.csv", 5)
    exp_m_t, exp_m = series(REF / f"{T}K/experiment/massdrop_{T}K_column.csv", 1)
    mass_ax = ax.inset_axes([.53, .10, .43, .25])
    if lm_t.size:
        mass_ax.plot(lm_t, ml, color="tab:red" if T == 736 else "tab:blue", lw=1.2,
                     label="LBM v1 conversion" if T == 736 else "LBM OF-lattice family (not v1)")
    mass_ax.plot(of_m_t, 1 - of_m, color="tab:orange", lw=1.2, ls="--", label="OF mass loss")
    mass_ax.plot(exp_m_t, 1 - exp_m, color="tab:green", lw=1.2, ls=":", label="exp mass loss")
    mass_ax.set_xlim(0, ends[T]); mass_ax.set_ylim(0, 1); mass_ax.grid(alpha=.2); mass_ax.tick_params(labelsize=6)
    mass_ax.set_title("conversion / mass loss", fontsize=7)
    mass_ax.legend(fontsize=5.2, loc="lower right", framealpha=.85)
    if T == 736:
        metrics.append((T, lbm_temp[kl], lbm_t[kl], of_temp[ko], of_t[ko], float(ml[-1]), float(1-of_m[-1]), float(1-exp_m[-1])))
fig.suptitle("Park3 T736 v1 and multi-temperature context — not a strict v1 sweep", fontsize=15, weight="bold")
fig.text(.5, -.01, "736 K red is the only complete v1 leg. Blue 688/783/831 K are OF-lattice family (not v1); separate v1-named 688 K leg stops at 120s. OF probes truncated at freeze times.", ha="center", fontsize=9)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=180, bbox_inches="tight")
print(OUT)
for m in metrics:
    print(f"736K metrics: LBM peak {m[1]:.2f} K @ {m[2]:.0f} s; OF {m[3]:.2f} K @ {m[4]:.0f} s; final conv LBM {m[5]:.4f} OF {m[6]:.4f} exp {m[7]:.4f}")
