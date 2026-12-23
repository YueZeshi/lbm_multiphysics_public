"""Render the captured Darcy-channel flow fields into PNGs + a growth GIF.

Reads density_drag_flowfields_2026-11-07.{npz,json} written by
viz_density_drag_capture.py and writes into tests/docs/experiments/:

  density_drag_flowfield_bc_2026-11-07.png    4 outlet BC legs, rho + u_z
  density_drag_flowfield_arms_2026-11-07.png 2D / Ma / carrier arms
  density_drag_flowfield_profiles_2026-11-07.png  z profiles, all 7 legs
  density_drag_pileup_growth_2026-11-07.gif  convective OFF, 5 frames

AX fields are mirrored about r=0 to show the FULL pipe cross-section; the
porous slab (z = 2.5..7.5 mm) is marked on every panel.

Usage:
    .venv/Scripts/python.exe scripts/experiments/viz_density_drag_render.py
ASCII only (Windows GBK console) -- figure labels are Chinese, so the CJK
font is registered explicitly for the Agg backend.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

for _fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if os.path.exists(_fp):
        try:
            fm.fontManager.addfont(_fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "docs" / "experiments" / "data"
OUT = ROOT / "tests" / "docs" / "experiments"
STEM = "density_drag_flowfields_2026-11-07"
DX = 1.0e-4

BC_LEGS = ("ax_pressure", "ax_conv_off", "ax_conv_on", "ax_dh_on")
ARM_LEGS = ("ax_pressure", "2d_pressure", "ax_lowma", "ax_eqsplit")
COLORS = {"ax_pressure": "#3b82f6", "ax_conv_off": "#ef4444",
          "ax_conv_on": "#22c55e", "ax_dh_on": "#a855f7",
          "2d_pressure": "#0ea5e9", "ax_lowma": "#f59e0b",
          "ax_eqsplit": "#14b8a6"}
RHO_VMIN, RHO_VMAX = 0.90, 1.70
U_VMAX = 0.12  # m/s, inlet is 0.10 m/s


def load():
    npz = np.load(DATA / (STEM + ".npz"))
    meta = json.loads((DATA / (STEM + ".json")).read_text(encoding="utf-8"))
    return npz, meta


def field(npz, leg_id, step, var) -> np.ndarray:
    return np.asarray(npz["%s/%06d/%s" % (leg_id, step, var)], dtype=np.float64)


def leg_of(meta, leg_id) -> dict:
    return next(x for x in meta["legs"] if x["id"] == leg_id)


def last_step(meta) -> int:
    return meta["ladder"][-1]


def mirror(arr: np.ndarray, leg: dict) -> np.ndarray:
    """(n_stream, n_cross) -> (rows=cross, cols=stream), full pipe section."""
    if leg["fmt"] == "ax":
        return np.concatenate([arr[:, ::-1], arr], axis=1).T
    return arr.T


def extent_of(arr: np.ndarray, leg: dict) -> list[float]:
    ns, nc = arr.shape
    z1 = ns * DX * 1000.0
    half = nc * DX * 1000.0 if leg["fmt"] == "ax" else nc * DX * 500.0
    return [0.0, z1, -half, half]


def z_profile(arr: np.ndarray, leg: dict) -> np.ndarray:
    if leg["fmt"] == "ax":
        w = np.arange(arr.shape[1], dtype=np.float64) + 0.5
    else:
        w = np.ones(arr.shape[1], dtype=np.float64)
    return (arr * w[None, :]).sum(axis=1) / w.sum()


def decorate(ax, ext, meta, title, xlabel=True, ylabel=True):
    lo, hi = meta["layer_lo"] * 1000.0, meta["layer_hi"] * 1000.0
    for z in (lo, hi):
        ax.axvline(z, color="white", lw=0.9, ls="--", alpha=0.75)
    ax.set_title(title, fontsize=9.5, pad=5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_yticks([-2, 0, 2])
    if xlabel:
        ax.set_xlabel("z (mm)", fontsize=8)
    if ylabel:
        ax.set_ylabel("r (mm)", fontsize=8)
    ax.tick_params(labelsize=7.5)


# Shared grid spec: reserve a dedicated right-hand strip for the two colour
# bars. Passing ax=<row of axes> to fig.colorbar lets matplotlib carve the bar
# out of the last subplot, which silently overlaps panel 4.
GRID = dict(left=0.048, right=0.895, wspace=0.22, hspace=0.46,
            top=0.835, bottom=0.105)
CB0 = [0.918, 0.505, 0.011, 0.305]
CB1 = [0.918, 0.125, 0.011, 0.305]


def rho_panel(ax, npz, meta, leg_id, step, shared=True,
              xlabel=True, ylabel=True):
    leg = leg_of(meta, leg_id)
    arr = field(npz, leg_id, step, "rho")
    view = mirror(arr, leg)
    ext = extent_of(arr, leg)
    vmin = RHO_VMIN if shared else max(0.9, arr.min() * 0.98)
    vmax = RHO_VMAX if shared else arr.max() * 1.02
    im = ax.imshow(view, origin="lower", extent=ext, aspect="equal",
                   cmap="inferno", vmin=vmin, vmax=vmax)
    sm = leg["label"].split("（")[0]
    rmax = arr.max()
    tag = "  [超出色标 %.1fx]" % (rmax / RHO_VMAX) if rmax > RHO_VMAX else ""
    decorate(ax, ext, meta,
             "%s\nrho = %.3f .. %.3f%s" % (sm, arr.min(), rmax, tag),
             xlabel=xlabel, ylabel=ylabel)
    return im


def vel_panel(ax, npz, meta, leg_id, step, shared_max=U_VMAX,
              xlabel=True, ylabel=True):
    leg = leg_of(meta, leg_id)
    arr = field(npz, leg_id, step, "uz") * leg["u_ref"]
    view = mirror(arr, leg)
    ext = extent_of(arr, leg)
    im = ax.imshow(view, origin="lower", extent=ext, aspect="equal",
                   cmap="viridis", vmin=0.0, vmax=shared_max)
    decorate(ax, ext, meta,
             "u_z (m/s)  max=%.4f  mean=%.4f" % (arr.max(), arr.mean()),
             xlabel=xlabel, ylabel=ylabel)
    return im


def fig_bc(npz, meta):
    step = last_step(meta)
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 6.4), dpi=150,
                             gridspec_kw=GRID)
    for j, lid in enumerate(BC_LEGS):
        rho_panel(axes[0, j], npz, meta, lid, step,
                  xlabel=False, ylabel=(j == 0))
        vel_panel(axes[1, j], npz, meta, lid, step,
                  ylabel=(j == 0))
    cb0 = fig.colorbar(axes[0, 0].images[0], cax=fig.add_axes(CB0))
    cb0.set_label("格子密度 rho (统一 0.90-1.70)", fontsize=8)
    cb0.ax.tick_params(labelsize=7)
    cb1 = fig.colorbar(axes[1, 0].images[0], cax=fig.add_axes(CB1))
    cb1.set_label("轴向速度 u_z (m/s)", fontsize=8)
    cb1.ax.tick_params(labelsize=7)
    fig.suptitle("出口边界对比 | Dc=1e9, step=%d | 虚线 = 多孔层 2.5-7.5 mm\n"
                 "对流出口 OFF 的密度已远超统一色标，速度被锁死；ON 后与压力出口一致"
                 % step, fontsize=12, y=0.965)
    p = OUT / "density_drag_flowfield_bc_2026-11-07.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p.name, flush=True)


def fig_arms(npz, meta):
    step = last_step(meta)
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 6.4), dpi=150,
                             gridspec_kw=GRID)
    for j, lid in enumerate(ARM_LEGS):
        leg = leg_of(meta, lid)
        rho_panel(axes[0, j], npz, meta, lid, step,
                  xlabel=False, ylabel=(j == 0))
        arr = field(npz, lid, step, "rho")
        prof = z_profile(arr, leg)
        z = (np.arange(len(prof)) + 0.5) * DX * 1000.0
        ax = axes[1, j]
        ax.plot(z, prof, color=COLORS[lid], lw=1.4)
        ax.axvspan(meta["layer_lo"] * 1000, meta["layer_hi"] * 1000,
                   color="#888888", alpha=0.18)
        ax.set_ylim(0.88, 1.72)
        ax.set_xlabel("z (mm)", fontsize=8)
        if j == 0:
            ax.set_ylabel("rho (环加权)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_title("沿程密度台阶  span=%.4f" % (prof.max() - prof.min()),
                     fontsize=9, pad=4)
    cb = fig.colorbar(axes[0, 0].images[0], cax=fig.add_axes(CB0))
    cb.set_label("格子密度 rho (统一 0.90-1.70)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("格式 / 降 Ma / 压力臂对比 | Dc=1e9, step=%d | "
                 "降 Ma 8x 把台阶从 0.54 压到 0.04；换 carrier 只降到 0.34" % step,
                 fontsize=12, y=0.965)
    fig.text(0.5, 0.028,
             "统一色标下 Ma/8 腿整体偏暗：rho 低至 0.70 来自裸 lane 的径向假密度"
             "（beta 未变），轴向台阶已降到 0.0385，请看下方剖面。",
             ha="center", fontsize=9, color="#444444")
    p = OUT / "density_drag_flowfield_arms_2026-11-07.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p.name, flush=True)


def fig_profiles(npz, meta):
    step = last_step(meta)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10.5, 7.4), dpi=150,
                                   sharex=True)
    for lid in [x["id"] for x in meta["legs"]]:
        leg = leg_of(meta, lid)
        rho = field(npz, lid, step, "rho")
        uz = field(npz, lid, step, "uz") * leg["u_ref"]
        z = (np.arange(rho.shape[0]) + 0.5) * DX * 1000.0
        ax0.plot(z, z_profile(rho, leg), color=COLORS[lid], lw=1.5,
                 label=leg["label"])
        ax1.plot(z, z_profile(uz, leg), color=COLORS[lid], lw=1.5,
                 label=lid)
    for ax in (ax0, ax1):
        ax.axvspan(meta["layer_lo"] * 1000, meta["layer_hi"] * 1000,
                   color="#888888", alpha=0.15)
        ax.grid(alpha=0.3, lw=0.5)
    ax0.set_yscale("log")
    ax0.set_ylim(0.85, 22)
    ax0.set_ylabel("rho (环加权, 对数轴)", fontsize=9)
    ax0.set_title("沿程密度剖面 | step=%d | 红 = convective OFF 无界堆积" % step,
                  fontsize=11)
    ax0.legend(fontsize=8, ncol=2, loc="upper left")
    ax1.set_ylabel("u_z (m/s)", fontsize=9)
    ax1.set_xlabel("z (mm)", fontsize=9)
    ax1.set_title("沿程轴向速度剖面（每条腿按自身 u_ref 换算）", fontsize=10)
    ax1.legend(fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    p = OUT / "density_drag_flowfield_profiles_2026-11-07.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print("saved", p.name, flush=True)


def gif_pileup(npz, meta):
    """Per-frame LINEAR colour scale: a fixed 0.9-17 log scale renders every
    early frame as a black rectangle, hiding how the pile-up actually starts.
    The frame's own vmax (printed in the title / colour bar) carries the
    'many times' information instead, together with M = 1 -> 16.14.
    """
    leg = leg_of(meta, "ax_conv_off")
    steps = [s for s in meta["ladder"] if s > 0]  # skip the uniform IC frame
    frames = []
    for step in steps:
        arr = field(npz, "ax_conv_off", step, "rho")
        view = mirror(arr, leg)
        ext = extent_of(arr, leg)
        vmin, vmax = 0.90, max(1.70, arr.max() * 1.03)
        fig, ax = plt.subplots(figsize=(10.4, 4.6), dpi=110)
        ax.imshow(view, origin="lower", extent=ext, aspect="equal",
                  cmap="inferno", vmin=vmin, vmax=vmax)
        decorate(ax, ext, meta,
                 "AX convective OFF | step=%d  t=%.4f s | rho=[%.3f, %.3f]"
                 % (step, step * leg["dt"], arr.min(), arr.max()))
        sm = next(s for s in leg["samples"] if s["step"] == step)
        ax.text(0.02, 0.06, "域质量 M = %.3f   u_bulk = %.5f LU"
                % (sm["mass"], sm["u_bulk"]), transform=ax.transAxes,
                color="white", fontsize=9,
                bbox=dict(fc="black", alpha=0.55, ec="none"))
        cb = fig.colorbar(ax.images[0], ax=ax, fraction=0.02, pad=0.015)
        cb.set_label("格子密度 rho (本帧自适应色标 0.90-%.2f)" % vmax,
                     fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle("无密度锚的出口如何把密度凭空拉大 | Dc=1e9", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        canvas = fig.canvas
        canvas.draw()
        frames.append(Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3]
                                      .copy()))
        plt.close(fig)
    p = OUT / "density_drag_pileup_growth_2026-11-07.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:],
                   duration=700, loop=0, optimize=True)
    print("saved", p.name, "(%d frames)" % len(frames), flush=True)


def main() -> None:
    npz, meta = load()
    print("legs:", [x["id"] for x in meta["legs"]], "ladder:", meta["ladder"],
          flush=True)
    fig_bc(npz, meta)
    fig_arms(npz, meta)
    fig_profiles(npz, meta)
    gif_pileup(npz, meta)


if __name__ == "__main__":
    main()
