"""Draw the CURRENT jet's flow field from a dumped npz (no solver, no JIT).

Companion to `jet_current_field.py`, which runs the arm and writes
`_tmp/jetflow/field_<tag>.npz`.  Separating them means a plot change costs seconds instead
of a re-run, and it means the figure can be redrawn from the exact field that was measured
rather than from a re-measurement that might differ.

ONE ARM: the field itself, zoomed on the jet -- full domain |v| (so the solid plate and the
now-CLOSED annulus are visible and checked rather than assumed), |v| with streamlines and
both cone references, u_z, u_r, the radial profiles, r_1/2 against the fitted cone and the
free-jet 5.7 deg reference, the Q and M budgets, the |v|max/rho history that says the run is
statistically steady, and the axial decay.

TWO ARMS: the same field at two nozzle resolutions side by side, because refinement is the
thing under discussion -- the angle at 40 cells is inflated against 80.

WHAT THE FIGURE MUST NOT SAY, and the two traps it is written around
1. The angle drawn is the MEASURED one for that arm, fitted over the same window the
   measurement report uses (`z in [4, 0.9*Lz] mm`), and the caption states that the
   resolution is not converged.  The fitted straight line is DRAWN ONLY OVER ITS FIT WINDOW
   and that window is shaded on the r_1/2 panel, because in the tail the data is convex and
   the straight fit runs well above the measured points -- drawing it full length made the
   cone look like a measurement it is not.
2. The flux panel must not claim "mass flux is conserved" here.  In this arm BOTH Q and M
   climb ~29 % from the inlet plane to the last plane at t = 0.35 s.  That is the registered
   STORAGE term (a confined jet's recirculation sloshes mass between stations), and the
   panel states the evidence that separates storage from creation: the domain-mean density
   rose only 0.0086 % over the whole run, so the time-averaged storage rate is a small
   fraction of the inlet flux and the along-z disparity is an instantaneous oscillation.
   Mass CREATION would need the total to move while the disparity persists.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
FIGS = ROOT / "tests" / "docs" / "experiments" / "figs"
FREE = 5.7          # free round-jet spreading half-angle, deg

# LABEL FONT.  Without these two lines every CJK label renders as a row of empty boxes
# while the script still exits 0 -- a silent, purely visual failure.  `main()` prints the
# resolved font file so a fallback to DejaVu is visible in the log, not only in the picture.
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def load(path: Path) -> dict:
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    for k in ("dx", "dt", "cells", "u_lu", "lz", "re", "seconds", "ang", "n_steps",
              "u_jet", "R_NOZ", "R_TUBE"):
        d[k] = float(d[k])
    for k in ("outer_solid", "face_open"):
        d[k] = int(d[k])
    d["z_mm"] = np.arange(d["uz"].shape[1]) * d["dx"] * 1e3
    d["r_mm"] = (np.arange(d["uz"].shape[0]) + 0.5) * d["dx"] * 1e3
    # --- the storage-versus-creation evidence, from the dumped field alone -------------
    # The IC is uniform rho = 1, so `mean rho - 1` IS the relative change of the domain's
    # total mass over the whole run.  Turning that into a time-averaged storage RATE and
    # dividing by the inlet flux is what makes the along-z disparity a bounded oscillation
    # instead of an unexamined number.
    fl = d["solid"] < 0.5
    r_c = (np.arange(d["uz"].shape[0]) + 0.5) * d["dx"]
    d["mean_rho"] = float(d["rho"][fl].mean())
    vol = float((2.0 * np.pi * r_c[:, None] * d["dx"] * d["dx"] * fl).sum())
    a_in = float((2.0 * np.pi * r_c * d["dx"] * (d["solid"][:, 0] < 0.5)).sum())
    d["storage_frac"] = ((d["mean_rho"] - 1.0) * vol
                         / (d["u_jet"] * a_in * d["seconds"]))
    d["z_fit"] = (4.0, 0.9 * d["lz"] * 1e3)
    d["name"] = path.stem
    return d


def masked(arr: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Solid cells become NaN so the wall reads as a hole in the field, not as fluid."""
    return np.where(solid > 0.5, np.nan, arr)


def fmt(d: dict) -> str:
    return (f"{d['cells']:.0f} 格/喷嘴  DX={d['dx']*1e3:.4f} mm  u_lu={d['u_lu']:g}\n"
            f"实测半角 {d['ang']:.2f}°  vs 自由射流 {FREE}°")


def decorate(ax, d, zoom=True, stream=False, cone=True, xlabel=True):
    """Plate, nozzle radius, both cone references -- on every field panel.

    The plate is drawn from the MEASURED mask (`solid`), so a leaky annulus would show up
    as a bright gap along the wall instead of being hidden by an idealised rectangle.  The
    fitted cone is drawn only over its fit window (`z_fit`).
    """
    s = d["solid"]
    z_max = d["z_mm"][-1]
    r_max = d["r_mm"][-1] if not zoom else min(4.0, d["r_mm"][-1])
    ax.contour(d["z_mm"], d["r_mm"], s, levels=[0.5], colors="0.25", linewidths=0.8)
    ax.axhline(d["R_NOZ"] * 1e3, color="cyan", lw=1.0, ls="--")
    if cone:
        zz = np.linspace(d["z_fit"][0], d["z_fit"][1], 40)
        ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(d["ang"])),
                color="lime", lw=1.5, ls="--")
        ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(FREE)),
                color="white", lw=1.2, ls=":")
    if stream:
        nr, nz = s.shape
        step = max(1, nr // 220)
        stepz = max(1, nz // 320)
        uz = masked(d["uz"][::step, ::stepz], s[::step, ::stepz])
        ur = masked(d["ur"][::step, ::stepz], s[::step, ::stepz])
        ax.streamplot(d["z_mm"][::stepz], d["r_mm"][::step], uz, ur,
                      color="white", density=1.1, linewidth=0.5, arrowsize=0.6)
    if xlabel:
        ax.set_xlabel("z  [mm]")
    ax.set_ylabel("r  [mm]")
    ax.set_xlim(0, z_max)
    ax.set_ylim(0, r_max)


def panel_field(fig, cell, arr, d, title, cmap, symmetric=False, zoom=True,
                stream=False, vmax_frac=None, log=False, cbar=True, xlabel=True):
    """One field panel.  `vmax_frac` clips the colour scale to that fraction of the peak
    (and `log` switches to a log scale) so that the jet BODY is visible: normalised to the
    peak, everything outside the 20-cell core is a percent of the scale and reads black."""
    ax = fig.add_subplot(cell)
    a = masked(np.asarray(arr, dtype=np.float64), d["solid"])
    peak = float(np.nanmax(np.abs(a)))
    if log:
        vmin = max(peak * 1e-4, 1e-30)
        a = np.clip(a, vmin * 1.0001, None)
        norm = LogNorm(vmin=vmin, vmax=peak)
        lim = dict(norm=norm)
        title = title + "（对数色标）"
    elif symmetric:
        m = float(np.nanpercentile(np.abs(a), 99.0)) or peak
        lim = dict(vmin=-m, vmax=m)
    else:
        vmax = peak * (vmax_frac if vmax_frac else 1.0)
        lim = dict(vmin=float(np.nanmin(a)), vmax=vmax)
        if vmax_frac:
            title = title + f"（色标截到峰值 {vmax_frac:.0%}）"
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.35")
    ext = [0, d["z_mm"][-1], 0, d["r_mm"][-1]]
    im = ax.imshow(a, origin="lower", extent=ext, aspect="auto", cmap=cm,
                   interpolation="nearest", **lim)
    decorate(ax, d, zoom=zoom, stream=stream, xlabel=xlabel)
    ax.set_title(title, fontsize=10)
    if cbar:
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    return ax


def flux_text(d: dict) -> str:
    q = d["Q"][-1] / d["Q"][0] if abs(d["Q"][0]) > 0 else float("nan")
    m = d["M"][-1] / d["M"][0] if abs(d["M"][0]) > 0 else float("nan")
    return (f"Q(末)/Q(0) = {q:.4f}    M(末)/M(0) = {m:.4f}\n"
            f"全域平均 rho 相对初值只涨 {100*(d['mean_rho']-1):.4f}%：\n"
            f"全程平均储存率 = 入口通量的 {100*abs(d['storage_frac']):.2f}%\n"
            f"=> 沿程差值是瞬时再循环摆荡（储存），非质量创造")


def summary_lines(d: dict) -> str:
    band = f"|v|max {d['hist_v'].min():.5f}..{d['hist_v'].max():.5f}"
    return (f"Re={d['re']:g}   u_jet={d['u_jet']:.5f} m/s   "
            f"{int(d['n_steps'])} 步 / {d['seconds']:.2f} s\n"
            f"壁面最外行：固壁 {d['outer_solid']}/{d['uz'].shape[1]} 个 z 面"
            f"（封闭环隙）；入口面开孔 {d['face_open']} 格\n"
            f"末段 {band}，{d['hist_lo'].min():.4f} <= rho <= {d['hist_hi'].max():.4f}"
            f"   全域平均 rho = {d['mean_rho']:.6f}")


def figure_single(d: dict, out: Path) -> None:
    fig = plt.figure(figsize=(18.0, 11.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.92], hspace=0.42, wspace=0.36)
    peak = max(float(np.abs(d["mag"]).max()), 1e-30)
    uzp = max(float(np.abs(d["uz"]).max()), 1e-30)

    ax = panel_field(fig, gs[0, 0], d["mag"], d,
                     "全流场 |v|（含孔板与封闭环隙）", "viridis", zoom=False, log=True,
                     xlabel=False)
    ax.annotate("最外行 r=15.025 mm 全程固壁\n（环隙已封闭）",
                xy=(0.99, 0.965), xycoords="axes fraction", ha="right", va="top",
                fontsize=8, color="white",
                bbox=dict(fc="0.15", ec="0.6", alpha=0.8, pad=2.0))
    panel_field(fig, gs[0, 1], d["mag"] / peak, d,
                f"射流区 |v| / 峰值 + 流线\n{fmt(d)}", "viridis", stream=True,
                vmax_frac=0.35, xlabel=False)
    panel_field(fig, gs[0, 2], d["uz"] / uzp, d,
                "轴向速度 u_z / 峰值", "inferno", vmax_frac=0.30, xlabel=False)

    panel_field(fig, gs[1, 0], d["ur"], d,
                "径向速度 u_r（对称色标，99 分位）", "coolwarm", symmetric=True,
                xlabel=False)

    ax = fig.add_subplot(gs[1, 1])
    sel = d["r_mm"] <= 4.0
    for j_mm in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 11.5):
        j = min(int(j_mm / (d["dx"] * 1e3)), d["uz"].shape[1] - 1)
        ua = d["uz"][0, j]
        if ua <= 1e-12:
            continue
        ax.plot(d["uz"][sel, j] / ua, d["r_mm"][sel], lw=1.3, label=f"z = {j_mm:g} mm")
    ax.axhline(d["R_NOZ"] * 1e3, color="cyan", lw=1.0, ls="--", label="喷嘴半径")
    ax.set_xlabel("u_z / u_z(轴线)")
    ax.set_ylabel("r  [mm]")
    ax.set_title("径向剖面沿程（归一化）", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)
    ax.set_ylim(0, 4.0)

    ax = fig.add_subplot(gs[1, 2])
    zz = np.linspace(d["z_fit"][0], d["z_fit"][1], 40)
    ax.axvspan(*d["z_fit"], color="0.85", alpha=0.55, zorder=0,
               label=f"锥角拟合窗 {d['z_fit'][0]:.0f}-{d['z_fit'][1]:.0f} mm")
    ax.plot(d["z_mm"], d["half"] * 1e3, "o-", ms=2.4, lw=1.2, label="实测 r_1/2",
            zorder=3)
    ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(d["ang"])), "r--", lw=1.5,
            label=f"实测半角 {d['ang']:.2f}°（仅拟合窗内）")
    ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(FREE)), "g:", lw=1.4,
            label=f"自由射流 {FREE}°")
    ax.axhline(d["R_NOZ"] * 1e3, color="cyan", lw=1.0, ls="--", label="喷嘴半径 1 mm")
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("r_1/2  [mm]")
    ax.set_title("半宽沿程与锥角（尾部外凸，直线拟合偏高）", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)
    ax.set_ylim(0, 3.2)

    ax = fig.add_subplot(gs[2, 0])
    ax.plot(d["z_mm"], d["Q"] / d["Q"][0], lw=1.7, label="Q(z)/Q(0)  速度通量")
    ax.plot(d["z_mm"], d["M"] / d["M"][0], lw=1.7, label="M(z)/M(0)  质量通量")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("通量 / 入口值")
    ax.set_title("通量沿程：储存项，不是守恒", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    ax.text(0.97, 0.03, flux_text(d), transform=ax.transAxes, fontsize=7.6,
            ha="right", va="bottom",
            bbox=dict(fc="white", ec="0.6", alpha=0.88, pad=2.5))

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(d["hist_n"] * d["dt"], d["hist_v"], "o-", ms=2.2, lw=1.1, color="tab:blue")
    ax.axvspan(d["hist_n"][0] * d["dt"], 0.15, color="tab:red", alpha=0.10)
    ax.set_xlabel("t  [s]（红线左 = 启动段）")
    ax.set_ylabel("|v|max  [lu]", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(d["hist_n"] * d["dt"], d["hist_hi"], lw=1.0, color="tab:red", label="rho max")
    ax2.plot(d["hist_n"] * d["dt"], d["hist_lo"], lw=1.0, color="tab:orange",
             label="rho min")
    ax2.set_ylabel("rho  [lu]")
    ax2.legend(fontsize=7.5, loc="center right")
    ax.set_title(f"稳态证据：|v|max 波段 "
                 f"{d['hist_v'].min():.5f}..{d['hist_v'].max():.5f}", fontsize=10)

    ax = fig.add_subplot(gs[2, 2])
    ax.plot(d["z_mm"], d["uz"][0, :] * d["dx"] / d["dt"], lw=1.8)
    ax.axhline(d["u_jet"], color="gray", ls=":", lw=1.2)
    ax.text(0.03, 0.06, f"名义 u_jet = {d['u_jet']:.4f} m/s",
            transform=ax.transAxes, fontsize=8, color="gray")
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("u_z(轴线)  [m/s]")
    ax.set_title("轴线速度沿程（势核与衰减）", fontsize=10)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"当前孔板射流的流场（孔板由 invert 构建，环隙已封闭）\n"
        f"{d['cells']:.0f} 格/喷嘴 = DX {d['dx']*1e3:.4f} mm，Re={d['re']:g}，"
        f"u_lu={d['u_lu']:g}，{int(d['n_steps'])} 步 —— 实测半角 {d['ang']:.2f}°，"
        f"自由射流 {FREE}°（该分辨率下锥角偏大，尚未收敛）",
        fontsize=12.5)
    fig.text(0.5, 0.022, summary_lines(d), ha="center", va="bottom", fontsize=8.8)
    fig.subplots_adjust(top=0.905, bottom=0.115, left=0.05, right=0.975)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def figure_compare(ds: list, out: Path) -> None:
    n = len(ds)
    fig = plt.figure(figsize=(6.8 * n, 15.4))
    gs = fig.add_gridspec(5, n, height_ratios=[1.0, 1.05, 1.0, 1.0, 1.05],
                          hspace=0.46, wspace=0.26)
    for k, d in enumerate(ds):
        peak = max(float(np.abs(d["mag"]).max()), 1e-30)
        uzp = max(float(np.abs(d["uz"]).max()), 1e-30)
        panel_field(fig, gs[0, k], d["mag"], d,
                    f"全流场 |v|（{d['cells']:.0f} 格）", "viridis", zoom=False, log=True,
                    xlabel=False)
        panel_field(fig, gs[1, k], d["mag"] / peak, d,
                    f"射流区 |v| + 流线\n{fmt(d)}", "viridis", stream=True,
                    vmax_frac=0.35, xlabel=False)
        panel_field(fig, gs[2, k], d["uz"] / uzp, d, "u_z / 峰值", "inferno",
                    vmax_frac=0.30, xlabel=False)
        panel_field(fig, gs[3, k], d["ur"], d, "u_r（对称色标，99 分位）", "coolwarm",
                    symmetric=True, xlabel=False)

        ax = fig.add_subplot(gs[4, k])
        ax.axvspan(*d["z_fit"], color="0.85", alpha=0.55, zorder=0, label="拟合窗")
        ax.plot(d["z_mm"], d["half"] * 1e3, "o-", ms=2.2, lw=1.2, label="实测 r_1/2",
                zorder=3)
        zz = np.linspace(d["z_fit"][0], d["z_fit"][1], 40)
        ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(d["ang"])), "r--", lw=1.4,
                label=f"实测半角 {d['ang']:.2f}°")
        ax.plot(zz, d["R_NOZ"] * 1e3 + zz * np.tan(np.radians(FREE)), "g:", lw=1.2,
                label=f"自由射流 {FREE}°")
        ax.axhline(d["R_NOZ"] * 1e3, color="cyan", lw=1.0, ls="--")
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r_1/2  [mm]")
        ax.set_title(f"{d['cells']:.0f} 格：半宽与锥角\n"
                     f"Q 末值 {d['Q'][-1]/d['Q'][0]:.4f}   "
                     f"M 末值 {d['M'][-1]/d['M'][0]:.4f}", fontsize=9)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 3.2)

    res = "  ".join(f"{d['cells']:.0f}格 {d['ang']:.2f}°" for d in ds)
    fig.suptitle(f"当前孔板射流：分辨率对比（孔板由 invert 构建，环隙封闭）\n"
                 f"Re={ds[0]['re']:g}，u_lu={ds[0]['u_lu']:g}，"
                 f"{ds[0]['seconds']:.2f} s —— 实测半角 {res}（自由射流 {FREE}°）",
                 fontsize=12.5)
    fig.text(0.5, 0.014, "  |  ".join(summary_lines(d).replace(chr(10), " / ")
                                      for d in ds), ha="center", va="bottom", fontsize=8.5)
    fig.subplots_adjust(top=0.93, bottom=0.075, left=0.06, right=0.975)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="npz files written by jet_current_field.py")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    ds = [load(Path(p)) for p in args.inputs]
    FIGS.mkdir(parents=True, exist_ok=True)
    # SELF-DIAGNOSIS, because a CJK label that silently falls back to DejaVu renders as a
    # row of empty boxes and the figure still "succeeds".  One render in this line of work
    # did exactly that, so the resolved font file is printed on every run.
    from matplotlib import font_manager as _fm
    print("  cjk font:", _fm.findfont(_fm.FontProperties(
        family=matplotlib.rcParams["font.sans-serif"])))
    if args.out:
        out = Path(args.out)
    elif len(ds) == 1:
        out = FIGS / f"jet_current_field_{int(ds[0]['cells'])}c_2026-10-08.png"
    else:
        cells = "_vs_".join(f"{int(d['cells'])}" for d in ds)
        out = FIGS / f"jet_current_field_{cells}_2026-10-08.png"
    if len(ds) == 1:
        figure_single(ds[0], out)
    else:
        figure_compare(ds, out)
    for d in ds:
        print(f"  {d['name']}: {d['cells']:.0f} cells  theta {d['ang']:.2f} deg  "
              f"peak |v| {np.abs(d['mag']).max():.5f} lu  "
              f"Q {d['Q'][-1]/d['Q'][0]:.4f}  M {d['M'][-1]/d['M'][0]:.4f}  "
              f"mean rho {d['mean_rho']:.6f}  storage(avg)/inlet "
              f"{100*d['storage_frac']:.3f} %")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
