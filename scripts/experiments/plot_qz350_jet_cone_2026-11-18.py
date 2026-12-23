"""Role: 入口射流 + 收口锥的流场图（2026-11-18 汇报用）。

跑一条 flow-only 腿（默认 configs/ax_qz350_ifc.yaml，可用 LBM_QZ_CFG 覆盖），把
(u_r, u_z, |u|, rho, solid) 落成 npz，然后画四联图：

  (a) 全域名 |u|（对数色标）+ 流线（下半镜像，轴对称示意）
  (b) 入口段放大 z=0..60 mm：射流发展 + 边界层（矢量）
  (c) 收口锥放大 z=180..350 mm：加速、喉部、出口射流
  (d) 轴向速度沿程剖面 + 流量 Q(z)/Q_in（守恒自检）

用法：
  .venv/Scripts/python.exe scripts/experiments/plot_qz350_jet_cone_2026-11-18.py [STEPS]
  .venv/Scripts/python.exe ... --plot-only      # 只重画，复用已有 npz
  LBM_QZ_CFG=configs/ax_qz350_ifc_dx025.yaml LBM_QZ_VIZ_TAG=ifc025 ... 20000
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

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20000
PLOT_ONLY = "--plot-only" in sys.argv
TAG = os.environ.get("LBM_QZ_VIZ_TAG", "ifc")
NPZ = os.path.join("runs", "qz350_fieldviz", f"flow_{TAG}.npz")
OUT = os.path.join("tests", "docs", "experiments", "figs_2026-11-18",
                   f"fig6_jet_cone_flow_{TAG}.png")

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
    cfg["module"]["temperature"] = False
    cfg["module"]["radiation"] = False
    cfg["module"]["chemistry"] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    for _k in ("thermalPropertiesFluid", "thermalPropertiesSolid",
               "radiationProperties", "chemicalProperties"):
        cfg.pop(_k, None)
    for _face in cfg.get("boundaryCondition", {}).values():
        for _k in ("thermalFluid", "thermalSolid", "chemical"):
            _face.pop(_k, None)
    for _k in ("thermal", "chemical"):
        cfg.get("initialCondition", {}).pop(_k, None)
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
    nr, nz = (int(x) for x in np.asarray(lb.solid.to_numpy()).shape)
    print(f"[cfg] {CFG}  nr={nr} nz={nz}  DX={dx:g} DT={dt:g}  steps={STEPS}"
          f"  t_end={STEPS*dt:g} s", flush=True)
    t0 = time.time()
    tlast = 0.0
    for k in range(1, STEPS + 1):
        lb.step()
        if time.time() - t0 - tlast > 30.0:
            tlast = time.time() - t0
            print(f"  step {k}/{STEPS}  wall {tlast:.0f}s"
                  f"  ({k/tlast:.0f} step/s)", flush=True)
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    shape = solid.shape
    if v.shape[:2] == shape and v.ndim == 3:
        ur, uz = v[..., 0], v[..., 1]
    elif v.shape == (3,) + shape:
        ur, uz = v[0], v[1]
    else:
        raise SystemExit(f"unexpected v shape {v.shape} vs solid {shape}")
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez_compressed(NPZ, ur=ur.astype(np.float32), uz=uz.astype(np.float32),
                        solid=solid.astype(np.float32), rho=rho.astype(np.float32),
                        dx=dx, dt=dt, steps=STEPS, t_phys=STEPS * dt, cfg=CFG)
    print(f"[npz] {NPZ}  max|u|={np.hypot(ur, uz).max()*1e3:.3f} mm/s", flush=True)


def render():
    d = np.load(NPZ)
    ur = d["ur"].astype(np.float64)
    uz = d["uz"].astype(np.float64)
    solid = d["solid"].astype(np.float64)
    dx = float(d["dx"])
    t_phys = float(d["t_phys"])
    nr, nz = ur.shape
    r = (np.arange(nr) + 0.5) * dx * 1e3            # mm, cell-centred (R29)
    z = (np.arange(nz) + 0.5) * dx * 1e3
    gas = solid < 1.0
    u = np.hypot(ur, uz)
    umax = float(u.max())
    ij = np.unravel_index(np.argmax(np.where(gas, u, 0.0)), u.shape)
    print(f"[render] nr={nr} nz={nz} t={t_phys:g}s max|u|={umax*1e3:.3f} mm/s"
          f" at r={r[ij[0]]:.2f} z={z[ij[1]]:.2f} mm"
          f"  solid>=1 格={int((solid >= 1.0).sum())}", flush=True)

    # 镜像成整管（轴对称示意）：行 = r 从 -R 到 +R
    def mirror(f, sign=1.0):
        return np.vstack([f[-2::-1] * sign, f])

    rm = np.concatenate([-r[-2::-1], r])            # mm, 升序
    R_MAX = rm[-1]
    q = np.array([np.sum(2 * np.pi * r * uz[:, j] * gas[:, j]) for j in range(nz)])
    q_in = q[2]
    q_rel = q / q_in
    # 锥壁轮廓（solid>=1 的最内格半径）
    wall = np.full(nz, np.nan)
    for j in range(nz):
        idx = np.where(solid[:, j] >= 1.0)[0]
        if idx.size:
            wall[j] = r[idx.min()]

    U = np.where(gas, u * 1e3, np.nan)              # mm/s
    ufloor = max(1e-3, np.nanpercentile(U, 2) * 0.3)

    fig = plt.figure(figsize=(17.0, 10.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.5, 1.15],
                          width_ratios=[1.0, 1.0], hspace=0.42, wspace=0.16)
    cmap = "turbo"

    def draw_field(ax, jsel, arr, levels_vmin, levels_vmax, log=True, um=None):
        Z, RR = np.meshgrid(z[jsel], rm)
        A = arr[:, jsel] if arr.shape[0] == nr else arr
        A = np.ma.masked_invalid(A)
        if log:
            levels = np.logspace(np.log10(levels_vmin), np.log10(levels_vmax), 80)
            cf = ax.contourf(Z, RR, A, levels=levels, cmap=cmap,
                             norm=LogNorm(vmin=levels_vmin, vmax=levels_vmax),
                             extend="both")
        else:
            cf = ax.contourf(Z, RR, A, levels=np.linspace(levels_vmin, levels_vmax, 60),
                             cmap=cmap, extend="both")
        return cf

    def logcb(cb, ticks):
        cb.set_ticks([t for t in ticks if t <= 10 ** np.ceil(np.log10(umax * 1e3))])
        cb.set_ticklabels([f"{t:g}" for t in cb.get_ticks()])
        cb.minorticks_off()

    def finish(ax):
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("r [mm]")
        ax.set_aspect("equal")
        ax.set_ylim(-R_MAX, R_MAX)

    # ---------------- (a) 全域名 |u| + 流线 ----------------
    ax = fig.add_subplot(gs[0, :])
    cf = draw_field(ax, slice(None), np.vstack([np.where(gas, U, np.nan)[-2::-1],
                                                np.where(gas, U, np.nan)]),
                    ufloor, max(umax * 1e3, 1e-2), log=True)
    s_uz = mirror(np.where(gas, uz, 0.0))
    s_ur = mirror(np.where(gas, ur, 0.0), -1.0)
    ax.streamplot(z, rm, s_uz, s_ur, density=(2.1, 0.85), linewidth=0.65,
                  color="k", arrowsize=0.55)
    for zz in (182.0, 195.0):
        ax.axvline(zz, color="w", ls="--", lw=0.8, alpha=0.8)
    ax.text(188.5, R_MAX * 0.80, "三层床\n182–195", color="w", ha="center",
            va="center", fontsize=8.5, bbox=dict(fc="k", alpha=0.35, lw=0))
    ax.set_xlim(0, z[-1])
    finish(ax)
    ax.set_title(f"(a) 全域名 |u|（对数色标）+ 流线   t={t_phys:g} s"
                 f"   max={umax*1e3:.1f} mm/s @ 喉口", fontsize=11)
    cb = fig.colorbar(cf, ax=ax, pad=0.010, fraction=0.030, aspect=14)
    cb.set_label("|u| [mm/s]")
    logcb(cb, [0.01, 0.1, 1, 10, 100])

    # ---------------- (b) 入口段放大 ----------------
    ax = fig.add_subplot(gs[1, 0])
    jb = z <= 60.0
    Ub = np.where(gas[:, jb], U[:, jb], np.nan)
    Ub2 = np.vstack([Ub[-2::-1], Ub])
    vmax_b = float(np.nanmax(Ub))
    cf = draw_field(ax, jb, Ub2, 0.0, vmax_b, log=False)
    ax.streamplot(z[jb], rm, mirror(np.where(gas[:, jb], uz[:, jb], 0.0)),
                  mirror(np.where(gas[:, jb], ur[:, jb], 0.0), -1.0),
                  density=(1.9, 1.0), linewidth=0.6, color="k", arrowsize=0.5)
    for zz in (182.0, 195.0):
        pass
    ax.set_xlim(0, 60.0)
    finish(ax)
    ax.set_title(f"(b) 入口段 z=0–60 mm：均匀入流 → 壁面边界层/近 Poiseuille"
                 f"（峰 {vmax_b:.2f} mm/s）", fontsize=10.5)
    cbb = fig.colorbar(cf, ax=ax, pad=0.012, fraction=0.045)
    cbb.set_label("|u| [mm/s]")

    # ---------------- (c) 收口锥放大 ----------------
    ax = fig.add_subplot(gs[1, 1])
    jc = z >= 175.0
    Uc = np.where(gas[:, jc], U[:, jc], np.nan)
    Uc2 = np.vstack([Uc[-2::-1], Uc])
    cf = draw_field(ax, jc, Uc2, ufloor, max(float(np.nanmax(Uc)), 1e-2), log=True)
    ax.streamplot(z[jc], rm, mirror(np.where(gas[:, jc], uz[:, jc], 0.0)),
                  mirror(np.where(gas[:, jc], ur[:, jc], 0.0), -1.0),
                  density=(3.2, 1.0), linewidth=0.7, color="k", arrowsize=0.5)
    ax.plot(z[jc], wall[jc], color="k", lw=1.0)
    ax.plot(z[jc], -wall[jc], color="k", lw=1.0)
    ax.set_xlim(175.0, z[-1])
    finish(ax)
    ax.set_title("(c) 收口锥 z=175–350 mm：加速 / 喉口 / 出口射流（对数色标）", fontsize=10.5)
    cbc = fig.colorbar(cf, ax=ax, pad=0.012, fraction=0.045)
    cbc.set_label("|u| [mm/s]")
    logcb(cbc, [0.1, 1, 10, 100])

    # ---------------- (d) 剖面 + 流量 ----------------
    ax = fig.add_subplot(gs[2, :])
    for rr, c in ((0.25, "tab:blue"), (4.75, "tab:orange"),
                  (11.75, "tab:green"), (19.75, "tab:red")):
        i = int(np.argmin(np.abs(r - rr)))
        ax.semilogy(z, np.maximum(np.abs(uz[i]) * 1e3, 1e-3), lw=1.4, color=c,
                    label=f"r={r[i]:.1f} mm")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("|u_z| [mm/s]")
    ax.set_xlim(0, z[-1])
    ax.set_ylim(1e-4, max(30.0, umax * 1e3 * 1.6))
    ax.grid(alpha=0.3, which="both")
    ax.set_title("(d) 轴向速度沿程剖面（对数）与沿程流量 Q(z)/Q_in（气体区环积分）",
                 fontsize=10.5)
    ax.legend(fontsize=8, loc="upper left", ncol=4, framealpha=0.9)
    ax2 = ax.twinx()
    ax2.plot(z, q_rel, color="crimson", lw=1.6, alpha=0.85)
    ax2.axhline(1.0, color="crimson", ls=":", lw=1.0)
    ax2.set_ylabel("Q(z)/Q_in", color="crimson")
    ax2.tick_params(axis="y", colors="crimson")
    ax2.set_ylim(0.85, 1.10)

    fig.suptitle(f"入口射流 + 收口锥流场（flow-only，{os.path.basename(CFG)}，"
                 f"t={t_phys:g} s = {int(d['steps'])} 步；下半为轴对称镜像）",
                 fontsize=13)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    plt.close(fig)
    j95 = int(0.95 * nz)
    print(f"[png] {OUT}  Q/Q_in @z95%={q_rel[j95]:.4f}  @z[345mm]={q_rel[-3]:.4f}"
          f"  @lastcell={q_rel[-1]:.4f}", flush=True)


if __name__ == "__main__":
    if not PLOT_ONLY:
        build_and_run()
    render()
