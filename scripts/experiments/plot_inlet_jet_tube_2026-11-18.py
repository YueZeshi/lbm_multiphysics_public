"""Role: 薄层管（7.5 mm 孔板入口）的入口射流图（2026-11-18 汇报用）。

qz350 生产配置的入口是**满截面** 1 mm/s（没有孔板/喷嘴），所以那里没有真正的
「入口射流」；本仓库里唯一带孔板射流入口的是薄层管配置
configs/thin_layer_tube_ax_r15.yaml（zone_plate r∈[7.5,15] mm 为固相，中心
r<7.5 mm 是射流孔，入口 0.1 m/s）。本脚本跑它的 flow 场并画三张：

  (a) 全域 z=0..60 mm：|u| + 流线（下半镜像）
  (b) 射流段放大 z=0..20 mm：孔口射流 → 空腔 → 石英棉/床层
  (c) 轴线与径向剖面 + 沿程流量 Q(z)/Q_in

用法：
  .venv/Scripts/python.exe scripts/experiments/plot_inlet_jet_tube_2026-11-18.py [STEPS]
  ... --plot-only
"""
import logging
import os
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm

CFG = os.environ.get("LBM_JET_CFG", "configs/thin_layer_tube_ax_r15.yaml")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20000
PLOT_ONLY = "--plot-only" in sys.argv
NPZ = os.path.join("runs", "qz350_fieldviz", "tube_jet.npz")
OUT = os.path.join("tests", "docs", "experiments", "figs_2026-11-18",
                   "fig7_inlet_jet_tube.png")

for _f in ("Microsoft YaHei", "SimHei", "DengXian"):
    if any(f.name == _f for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False


def build_and_run():
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner
    logging.disable(logging.CRITICAL)
    cfg = load_config(CFG)
    cfg["basic"]["arch"] = "cpu"
    dt = float(cfg["timeControl"]["DT"])
    dx = float(cfg["spaceControl"]["DX"])
    cfg["timeControl"]["endTime"] = STEPS * dt
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["snapshot"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    runner = SimulationRunner(cfg, logging.getLogger("viz"))
    runner.mode = "verify"
    runner.restart_path = None
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    solid0 = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    nr, nz = solid0.shape
    print(f"[cfg] {CFG}  nr={nr} nz={nz}  DX={dx:g} DT={dt:g}  steps={STEPS}"
          f"  t_end={STEPS*dt:g} s", flush=True)
    t0 = time.time()
    tlast = 0.0
    for k in range(1, STEPS + 1):
        lb.step()
        if time.time() - t0 - tlast > 20.0:
            tlast = time.time() - t0
            print(f"  step {k}/{STEPS}  wall {tlast:.0f}s ({k/tlast:.0f} step/s)",
                  flush=True)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    ur, uz = v[..., 0], v[..., 1]
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, ur=ur.astype(np.float32), uz=uz.astype(np.float32),
                        solid=solid.astype(np.float32), rho=rho.astype(np.float32),
                        dx=dx, dt=dt, steps=STEPS, t_phys=STEPS * dt, cfg=CFG)
    print(f"[npz] {NPZ}  max|u|={np.hypot(ur, uz).max()*1e3:.2f} mm/s", flush=True)


def render():
    d = np.load(NPZ)
    ur = d["ur"].astype(np.float64)
    uz = d["uz"].astype(np.float64)
    solid = d["solid"].astype(np.float64)
    dx = float(d["dx"])
    t_phys = float(d["t_phys"])
    nr, nz = ur.shape
    r = (np.arange(nr) + 0.5) * dx * 1e3
    z = (np.arange(nz) + 0.5) * dx * 1e3
    gas = solid < 1.0
    # 只认内管 r<15 mm 为流动区：外圈 r∈[15,17] 是多孔壁（porosity 0.5、darcy 2.5e8），
    # solid<1 会把壁也算成流体，环积分权重 r 会把它放大
    fluid = gas & (r[:, None] <= 15.0)
    u = np.hypot(ur, uz) * 1e3
    umax = float(np.nanmax(np.where(fluid, u, np.nan)))
    print(f"[render] nr={nr} nz={nz} t={t_phys:g}s max|u|={umax:.2f} mm/s"
          f"  solid>=1={int((solid >= 1).sum())}", flush=True)

    def mirror(f, sign=1.0):
        return np.vstack([f[-2::-1] * sign, f])

    rm = np.concatenate([-r[-2::-1], r])
    q = np.array([np.sum(2 * np.pi * r * uz[:, j] * fluid[:, j]) for j in range(nz)])
    q_rel = q / q[2]

    fig = plt.figure(figsize=(15.0, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.36, wspace=0.22)

    def field(ax, zsel, arr, vmin, vmax, log=False):
        Z, RR = np.meshgrid(z[zsel], rm)
        A = np.ma.masked_invalid(arr)
        if log:
            lv = np.logspace(np.log10(vmin), np.log10(vmax), 80)
            cf = ax.contourf(Z, RR, A, levels=lv, cmap="turbo",
                             norm=LogNorm(vmin=vmin, vmax=vmax), extend="both")
        else:
            cf = ax.contourf(Z, RR, A, levels=np.linspace(vmin, vmax, 70),
                             cmap="turbo", extend="both")
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("r [mm]")
        ax.set_aspect("equal")
        ax.set_ylim(-rm[-1], rm[-1])
        for s in (1.0, -1.0):   # 管壁位置 r=±15 mm（壁是多孔固相，不画成流体）
            ax.axhline(s * 15.0, color="0.3", lw=0.8)
        return cf

    def lincb(cb, ticks):
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{t:g}" for t in ticks])

    # (a) 全域
    ax = fig.add_subplot(gs[0, :])
    Ua = np.vstack([np.where(fluid, u, np.nan)[-2::-1], np.where(fluid, u, np.nan)])
    cf = field(ax, slice(None), Ua, 0.0, max(umax, 1e-3), log=False)
    ax.streamplot(z, rm, mirror(np.where(fluid, uz, 0.0)),
                  mirror(np.where(fluid, ur, 0.0), -1.0),
                  density=(2.4, 1.0), linewidth=0.7, color="k", arrowsize=0.6)
    ax.set_xlim(0, z[-1])
    ax.set_title(f"(a) 薄层管全域 |u|（{os.path.basename(CFG)}，t={t_phys:g} s）"
                 f"  入口 0.1 m/s 经 7.5 mm 孔板射流", fontsize=11)
    cb = fig.colorbar(cf, ax=ax, pad=0.010, fraction=0.030, aspect=16)
    cb.set_label("|u| [mm/s]")
    lincb(cb, [0, 10, 20, 30, 40, 50])

    # (b) 射流段放大
    ax = fig.add_subplot(gs[1, 0])
    jb = z <= 22.0
    Ub = np.vstack([np.where(fluid[:, jb], u[:, jb], np.nan)[-2::-1],
                    np.where(fluid[:, jb], u[:, jb], np.nan)])
    cf = field(ax, jb, Ub, 0.0, max(float(np.nanmax(Ub)), 1e-3), log=False)
    ax.streamplot(z[jb], rm, mirror(np.where(fluid[:, jb], uz[:, jb], 0.0)),
                  mirror(np.where(fluid[:, jb], ur[:, jb], 0.0), -1.0),
                  density=(2.0, 1.3), linewidth=0.6, color="k", arrowsize=0.5)
    # uz=0 等值线 = 肩部回流涡的边界（涡内 u_z<0）
    Zc, Rc = np.meshgrid(z[jb], r)
    uzc = np.where(fluid[:, jb], uz[:, jb] * 1e3, np.nan)
    ax.contour(Zc, Rc, uzc, levels=[-0.05], colors="w", linewidths=1.1,
               linestyles="--")
    ax.contour(Zc, -Rc, uzc, levels=[-0.05], colors="w", linewidths=1.1,
               linestyles="--")
    ax.text(10.5, 13.2, "回流涡 $u_z<0$", color="w", fontsize=8,
            ha="center", va="center", bbox=dict(fc="k", alpha=0.35, lw=0))
    ax.annotate("", xy=(11.0, 10.2), xytext=(11.6, 7.6),
                arrowprops=dict(arrowstyle="->", color="w", lw=1.2))
    ax.axvline(0.6, color="w", ls=":", lw=1.0)
    ax.text(3.0, 16.1, "孔板 0–0.6 mm（孔 r<7.5）", color="w", fontsize=7.5,
            va="center", bbox=dict(fc="k", alpha=0.35, lw=0))
    ax.axvline(10.0, color="w", ls=":", lw=0.8)
    ax.axvline(21.0, color="w", ls=":", lw=0.8)
    ax.text(15.0, -16.1, "石英棉 10–21 / 床层 13–18", color="w", fontsize=8,
            ha="center", bbox=dict(fc="k", alpha=0.35, lw=0))
    ax.set_xlim(0, 22.0)
    ax.set_title("(b) 射流段放大 z=0–22 mm：孔口射流 + 肩部回流（虚线 $u_z$=0）",
                 fontsize=10.5)
    cbb = fig.colorbar(cf, ax=ax, pad=0.012, fraction=0.045)
    cbb.set_label("|u| [mm/s]")
    lincb(cbb, [0, 10, 20, 30, 40, 50])

    # (c) 剖面
    ax = fig.add_subplot(gs[1, 1])
    for rr, c in ((0.12, "tab:blue"), (2.0, "tab:orange"), (5.0, "tab:green"),
                  (7.4, "tab:red")):
        i = int(np.argmin(np.abs(r - rr)))
        ax.semilogy(z, np.maximum(np.abs(uz[i]) * 1e3, 1e-2), lw=1.4, color=c,
                    label=f"r={r[i]:.2f} mm")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("|u_z| [mm/s]", labelpad=10)
    ax.set_xlim(0, 57.0)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("(c) 轴向速度沿程 + 流量 Q(z)/Q_in", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax2 = ax.twinx()
    ax2.plot(z, q_rel, color="crimson", lw=1.5, alpha=0.85)
    ax2.axhline(1.0, color="crimson", ls=":", lw=1.0)
    ax2.set_ylabel("Q(z)/Q_in", color="crimson")
    ax2.tick_params(axis="y", colors="crimson")

    fig.suptitle("入口射流（孔板 7.5 mm，0.1 m/s）——薄层管算例，下半为轴对称镜像",
                 fontsize=13)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[png] {OUT}  Q_out/Q_in={q_rel[-1]:.4f}", flush=True)


if __name__ == "__main__":
    if not PLOT_ONLY:
        build_and_run()
    render()
