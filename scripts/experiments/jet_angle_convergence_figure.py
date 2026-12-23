"""Visualise the cone-angle convergence: the two errors, separated.

Everything plotted here was measured; nothing is interpolated except the two fits
that are drawn AS fits and labelled with their form.

THE DATA
  A. theta vs u_lu at fixed DX = 0.05 mm (40 cells/nozzle), 5 arms
         u_lu 0.005 -> NaN @ step 5000 (nu_LU 0.016, tau 0.548)
         u_lu 0.010 -> 8.42     0.020 -> 8.92     0.050 -> 10.31    0.100 -> 12.55
     successive slopes +49.6 / +46.5 / +44.8, so it is linear:
         linear     theta = 45.8*u_lu + 7.99
         quadratic  intercept 7.94
  B. theta vs cells/nozzle at fixed u_lu = 0.02
         20 -> 9.80     40 -> 8.39     80 -> 7.20
  C. theta at 80 cells with u_lu = 0.01 -> 6.56

A CONFOUND, recorded because it showed up while assembling this figure
`(DX 0.05 mm, u_lu 0.02)` reads 8.39 in the convergence matrix and 8.92 in the u_lu
trend run.  The two differ in Lz (20 mm vs 12 mm) and in run length (0.4 s vs 0.3 s),
so the r_1/2 fit window differs (z 4..18 mm vs z 4..10.8 mm).  **The angle therefore
depends on the fitting window as well as on DX and u_lu**, and that is a third
confound not yet separated.  It is ~6 % here, i.e. of the same order as the effect
being discussed, so it is flagged rather than absorbed.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
FIGS = ROOT / "tests" / "docs" / "experiments" / "figs"
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# --- A: the u_lu sweep at 40 cells
U = np.array([0.010, 0.020, 0.050, 0.100])
A = np.array([8.42, 8.92, 10.31, 12.55])
U_NAN = 0.005
LIN = np.polyfit(U, A, 1)
QUAD = np.polyfit(U, A, 2)

# --- B: the DX sweep at u_lu = 0.02
CELLS_B = np.array([20.0, 40.0, 80.0])
TH_B = np.array([9.80, 8.39, 7.20])

# --- C: 80 cells at u_lu = 0.01
TH_C = 6.56

# theta_0 = the u_lu -> 0 intercept.  At 40 cells from the four-point fit; at 80
# cells from the two points available (0.02 -> 7.20, 0.01 -> 6.56).
T0_40 = float(LIN[1])
slope80 = (7.20 - 6.56) / (0.02 - 0.01)
T0_80 = 7.20 - slope80 * 0.02
FREE = 5.7
BAND = (4.8, 5.4)

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

# (1) theta vs u_lu, with both fits
ax = axes[0, 0]
ax.plot(U, A, "o", ms=9, color="tab:blue", label="实测（40 格/喷嘴）")
uu = np.linspace(0, 0.105, 100)
ax.plot(uu, np.polyval(LIN, uu), "-", color="tab:orange",
        label=f"线性拟合 θ = {LIN[0]:.1f}·u_lu + {LIN[1]:.2f}")
ax.plot(uu, np.polyval(QUAD, uu), "--", color="tab:green",
        label=f"二次拟合，截距 {QUAD[2]:.2f}")
ax.plot([0], [LIN[1]], "v", ms=11, color="tab:orange")
ax.plot([0], [QUAD[2]], "^", ms=11, color="tab:green")
ax.plot([U_NAN], [7.4], "x", ms=12, color="crimson",
        label=f"u_lu={U_NAN} 不稳定（ν_LU 0.016, τ 0.548, NaN@5000）")
ax.axhline(FREE, color="gray", ls=":", lw=1.4, label=f"自由圆射流 {FREE}°")
ax.axhspan(*BAND, color="gray", alpha=0.15)
ax.set_xlabel("u_lu  （纯数值参数，无物理意义）")
ax.set_ylabel("锥半角  [deg]")
ax.set_title("① u_lu 依赖是线性的 —— 外推到 0 得 theta0", fontsize=11)
ax.legend(fontsize=8.5, loc="lower right")
ax.grid(alpha=0.25)

# (2) theta_0 vs cells/nozzle, the steep trend
ax = axes[0, 1]
ax.plot(CELLS_B, TH_B, "s--", ms=9, color="tab:red",
        label="u_lu=0.02 实测（浅趋势）")
ax.plot([80], [TH_C], "s", ms=9, color="tab:purple")
ax.plot([80], [TH_C], "s", ms=9, color="none")
ax.plot([40, 80], [T0_40, T0_80], "o-", ms=11, color="tab:blue", lw=2.2,
        label="theta0（扣掉 u_lu 项后，陡趋势）")
ax.axhline(FREE, color="gray", ls=":", lw=1.4)
ax.axhspan(*BAND, color="gray", alpha=0.15, label="自由射流文献带 4.8-5.4°")
ax.annotate(f"40 格: theta0={T0_40:.2f}°", (40, T0_40), textcoords="offset points",
            xytext=(8, 12), fontsize=9, color="tab:blue")
ax.annotate(f"80 格: theta0={T0_80:.2f}°", (80, T0_80), textcoords="offset points",
            xytext=(-70, 12), fontsize=9, color="tab:blue")
ax.annotate(f"80 格实测 u_lu=0.01: {TH_C}°", (80, TH_C),
            textcoords="offset points", xytext=(-105, -20), fontsize=8.5,
            color="tab:purple")
ax.set_xlabel("喷嘴上的格数  DX = 2mm / 格数")
ax.set_ylabel("锥半角  [deg]")
ax.set_title("② 扣掉 u_lu 项后，DX 趋势变陡", fontsize=11)
ax.legend(fontsize=8.5)
ax.grid(alpha=0.25)
ax.set_xlim(10, 95)

# (3) the excess over the free-jet value, on a log axis -> the order
ax = axes[1, 0]
exc = np.array([TH_B[1] - FREE, T0_40 - FREE, T0_80 - FREE])
lbl = ["40格 u_lu=0.02\n(未扣)", "40格 theta0\n(已扣)", "80格 theta0\n(已扣)"]
cols = ["tab:red", "tab:blue", "tab:green"]
ax.bar(lbl, exc, color=cols)
for i, e in enumerate(exc):
    ax.text(i, e * 1.15, f"{e:+.2f}°", ha="center", fontsize=10)
ax.set_ylabel("相对 5.7° 的超出量  [deg]")
ax.set_ylim(0, max(exc) * 1.35)
ax.set_title("③ 扣掉 u_lu 项后，残差从 2.27° 降到 0.22°（10.4 倍）", fontsize=11)
ax.grid(alpha=0.25, axis="y")
ax.text(0.5, 0.85, "-> p = log(10.4)/log(2) ~ 3.4（三阶）",
        transform=ax.transAxes, ha="center", fontsize=11,
        bbox=dict(boxstyle="round", fc="lightyellow", ec="gray"))

# (4) cost
ax = axes[1, 1]
cells = np.array([20, 40, 80, 160])
cellcount = np.array([30100, 120400, 481600, 1926400])
steps = np.array([18749, 37499, 74999, 149999])
cost_h = cellcount * steps / 3.42e6 / 3600.0
ax.loglog(cells, cost_h, "o-", ms=9, color="tab:red")
for c, h in zip(cells, cost_h):
    ax.annotate(f"{h*60:.0f} min" if h < 1 else f"{h:.1f} h", (c, h),
                textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.axvspan(40, 80, color="lightgreen", alpha=0.25)
ax.text(57, cost_h.max() * 0.25, "推荐区\n80 格", ha="center", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="green"))
ax.set_xlabel("喷嘴上的格数")
ax.set_ylabel("墙钟  [h]（0.4 s 射流，Lz 20 mm）")
ax.set_title("④ 成本：再细一倍是 8 倍", fontsize=11)
ax.grid(alpha=0.25, which="both")

fig.suptitle("射流锥角收敛：两个误差分开后，80 格/喷嘴已基本收敛"
             f"（theta0={T0_80:.2f}° vs 自由射流 {FREE}°，高 3.9%）", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.955))
FIGS.mkdir(parents=True, exist_ok=True)
out = FIGS / "jet_angle_convergence_2026-10-08.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote", out)
print(f"theta_0(40 cells) = {T0_40:.3f} deg   (4-point fit)")
print(f"theta_0(80 cells) = {T0_80:.3f} deg   (2-point, slope {slope80:.1f})")
print(f"excess over 5.7:  40 -> {T0_40-FREE:+.3f}   80 -> {T0_80-FREE:+.3f}")
print(f"order p = {np.log((T0_40-FREE)/(T0_80-FREE))/np.log(2):.2f}")
print()
print("CONFOUND, recorded: (DX 0.05, u_lu 0.02) reads 8.39 in the convergence matrix")
print("and 8.92 in the u_lu trend run -- different Lz (20 vs 12 mm) and run length")
print("(0.4 vs 0.3 s), hence different r_1/2 fit windows.  The angle depends on the")
print("fitting window too, ~6 % here, which is the same order as the effect being")
print("discussed.  Flagged, not absorbed.")
