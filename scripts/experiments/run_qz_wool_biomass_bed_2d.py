"""run_qz_wool_biomass_bed_2d.py — LBM2D 石英棉+生物质堆积层+石英棉 受限流动尝试.

三明治几何 (沿 x): 石英棉层 | 生物质颗粒堆积层 | 石英棉层, 各为独立 Darcy 多孔
box 区. 本脚本只跑 flow + porous_media (v1), 验证多区 Darcy 阻力、层间速度跳变
与压降, 并产出速度场/沿程剖面的 PNG.

复用 pine_bed_3d / jet_bed 的 runner API:
    runner = SimulationRunner(cfg, logger)
    runner._load_all(); runner._load_initial(); lb = runner.lb
    lb.init_simulation(); lb.step()

用法:
    .venv/Scripts/python.exe scripts/experiments/run_qz_wool_biomass_bed_2d.py \
        --config configs/qz_wool_biomass_bed_2d.yaml \
        --out output_qz_bed_2d --steps 30000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

# 层边界 (m), 与 configs/qz_wool_biomass_bed_2d.yaml 保持一致 (v2)
XZ_QZ1 = (0.025, 0.040)     # 左石英棉 15mm
XZ_BED = (0.040, 0.045)     # 生物质层 5mm (薄化)
XZ_QZ2 = (0.045, 0.060)     # 右石英棉 15mm
XZ_INLET = (0.003, 0.022)   # 入口开放段 (泊肃叶发展区, 避开入口面与首层)
XZ_OUTLET = (0.062, 0.082)  # 出口开放段


def _lb_fields(lb):
    """抽取 2D 场 (squeeze 掉 z 维). 速度场为格子单位."""
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)        # (nx,ny,nz,3)
    v = v[:, :, 0, :]                                        # (nx,ny,3)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)    # (nx,ny,nz)
    rho = rho[:, :, 0]
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    solid = solid[:, :, 0]
    return v, rho, solid


def _diagnostics(lb, dx, dt, step, logger, t0):
    v, rho, _ = _lb_fields(lb)
    u_per_lu = dx / dt                                       # m/s per lattice unit
    ux = v[:, :, 0] * u_per_lu
    uy = v[:, :, 1] * u_per_lu
    umag = np.sqrt(ux**2 + uy**2)
    # 沿程 (mid-y) 剖面
    j = lb.ny // 2
    rho_mid = rho[:, j]
    # 连续性: 截面平均 |u_x| 应处处守恒 (不可压)
    area_avg_ux = ux.mean(axis=1)                            # 沿 y 平均 -> (nx,) 沿 x 剖面
    # 压降代理: 格子密度差 (p = cs^2 * rho_lattice, cs^2=1/3)
    p_drop = (1.0 / 3.0) * (rho_mid - rho_mid[0]) * (dx / dt) ** 2 * 1.0  # 仅相对
    # 各层入口/出口截面平均 ux (m/s)
    def _avg_in_range(x0, x1):
        i0, i1 = int(x0 / dx), int(x1 / dx)
        return float(area_avg_ux[i0:i1].mean()) if i1 > i0 else float("nan")
    # 泊肃叶发展检查: 入口开放段内某站位, 中線速度 / 截面平均速度 应 -> 1.5 (平面泊肃叶)
    i_st = int(0.015 / dx)                       # x=15mm 站位 (已远离入口面)
    j = lb.ny // 2
    col = ux[i_st, :]
    poiseuille_ratio = float(col.max() / area_avg_ux[i_st]) if area_avg_ux[i_st] != 0 else float("nan")
    umax_lu = float(lb.get_max_v())
    logger.info(
        f"  step {step:6d} t={lb.t[None]:7.3f}s  umax={umax_lu*u_per_lu:.4e} m/s "
        f"|<u_x>| inlet={_avg_in_range(*XZ_INLET):.4e} "
        f"qz1={_avg_in_range(*XZ_QZ1):.4e} bed={_avg_in_range(*XZ_BED):.4e} "
        f"qz2={_avg_in_range(*XZ_QZ2):.4e} outlet={_avg_in_range(*XZ_OUTLET):.4e} "
        f"Poiseuille(中心/均)={poiseuille_ratio:.3f}(目标1.5) "
        f"umag_max={umag.max():.4e} m/s wall={time.time()-t0:.0f}s"
    )
    return umag, rho_mid, area_avg_ux


def _save_npz(lb, dx, dt, out, tag):
    v, rho, solid = _lb_fields(lb)
    u_per_lu = dx / dt
    np.savez_compressed(
        os.path.join(out, f"fields_{tag}.npz"),
        vx=v[:, :, 0] * u_per_lu, vy=v[:, :, 1] * u_per_lu,
        rho_lattice=rho, solid=solid, dx=dx, dt=dt,
        x=np.arange(lb.nx) * dx, y=np.arange(lb.ny) * dx,
    )


def _plot(lb, dx, dt, out, umag, rho_mid, area_avg_ux, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    u_per_lu = dx / dt
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)[:, :, 0, :]
    vx = v[:, :, 0] * u_per_lu
    x_mm = np.arange(lb.nx) * dx * 1e3
    y_mm = np.arange(lb.ny) * dx * 1e3
    j = lb.ny // 2
    ext = [x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]]

    def _layer_spans(ax):
        for a, b in (XZ_QZ1, XZ_BED, XZ_QZ2):
            ax.axvline(a * 1e3, color="grey", ls=":", lw=1)
            ax.axvline(b * 1e3, color="grey", ls=":", lw=1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    # 速度大小云图
    ax = axes[0, 0]
    im = ax.imshow(umag.T, origin="lower", extent=ext, aspect="auto",
                   cmap="viridis", vmin=0, vmax=float(umag.max()))
    ax.set_title("速度大小 |v| [m/s]")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    _layer_spans(ax)
    # 固体骨架占比 (识别层)
    ax = axes[0, 1]
    im2 = ax.imshow(lb.solid.to_numpy()[:, :, 0].T, origin="lower", extent=ext,
                    aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_title("固体骨架体积分数 solid (qz≈0.1, bed≈0.6)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.02)
    _layer_spans(ax)
    # y 向速度剖面 (泊肃叶发展 + 多孔区变平)
    ax = axes[0, 2]
    stations = {"入口开放 x=15": 0.015, "石英棉中 x=32.5": 0.0325,
                "生物质中 x=42.5": 0.0425, "石英棉中 x=52.5": 0.0525,
                "出口开放 x=75": 0.075}
    for lbl, xm in stations.items():
        i = int(xm / dx)
        ax.plot(vx[i, :] * 1e3, y_mm, label=lbl)
    # 完全发展平面泊肃叶参考: u(y)=1.5*Umean*(1-(2y/H)^2)
    umean_in = float(area_avg_ux[int(0.015 / dx)])
    ax.plot(1.5 * umean_in * 1e3 * (1 - (2 * (y_mm - y_mm.mean()) / (y_mm[-1] - y_mm[0])) ** 2),
            y_mm, "k--", lw=1.5, label="泊肃叶理论(1.5·Umean)")
    ax.set_title("轴向速度 y 剖面 [mm/s] (看泊肃叶抛物线)")
    ax.set_xlabel("u_x [mm/s]"); ax.set_ylabel("y [mm]")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    # 轴向速度沿程剖面 (mid-y)
    ax = axes[1, 0]
    ax.plot(x_mm, area_avg_ux * u_per_lu * 1e3, color="C0", label="<u_x>(y)")
    ax.axhline(0.01 * 1e3, color="grey", ls="--", lw=1, label="入口 10 mm/s")
    ax.set_title("轴向速度沿程 (mid-y, 截面平均) [mm/s]")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("u_x [mm/s]")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    _layer_spans(ax)
    # 压降代理 (格子密度差) 沿程
    ax = axes[1, 1]
    drho = (rho_mid - rho_mid[0])
    ax.plot(x_mm, drho, color="C3")
    ax.set_title("压降代理 Δρ_lattice 沿程 (p∝cs²·ρ)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("Δρ_lattice")
    ax.grid(alpha=0.25)
    _layer_spans(ax)
    # 中線速度沿程 (泊肃叶峰值发展 + 多孔减速)
    ax = axes[1, 2]
    cl = vx[:, j] * 1e3
    ax.plot(x_mm, cl, color="C2", label="u_x 中線")
    ax.axhline(2 * 0.01 * 1e3, color="grey", ls="--", lw=1, label="泊肃叶峰值 20 mm/s")
    ax.set_title("中線速度沿程 [mm/s] (入口发展→多孔区减速)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("u_x 中線 [mm/s]")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    _layer_spans(ax)

    fig.suptitle(
        f"LBM2D 石英棉15mm+生物质5mm+石英棉15mm | "
        f"umax={summary['umax_mps']:.3e} m/s  "
        f"泊肃叶中心/均={summary['poiseuille_ratio']:.3f}(目标1.5)  "
        f"Δρ(total)={summary['drho_total']:.4e}",
        fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png = os.path.join(out, "flowfield_qz_bed_2d.png")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None,
                    help="覆盖 endTime/DT; 默认按 config endTime/DT")
    ap.add_argument("--diag-every", type=int, default=1000)
    ap.add_argument("--dump-at", default="0.5,1.0",
                    help="按完成比例 (0-1) 存 npz, 逗号分隔")
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(args.config, "r", encoding="utf8") as f:
        cfg = YAML().load(f)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logger = logging.getLogger("qz_bed_2d")

    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"          # _load_all 内部引用 self.mode
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    dx = float(lb.dx)
    dt = float(lb.dt)
    lb.init_simulation()

    logger.info(f"[qz_bed_2d] {cfg['basic']['name']}  "
                f"grid {lb.nx}x{lb.ny}  DX={dx:.2e} DT={dt:.2e}  "
                f"poro_model={lb.poro_model}")
    coef = lb.coefDarcy.to_numpy()[:, :, 0]
    logger.info(f"[qz_bed_2d] coefDarcy range [{coef.min():.3e}, {coef.max():.3e}] "
                f"(qz=5e5*dx^2={5e5*dx**2:.3e}, bed=2.5e6*dx^2={2.5e6*dx**2:.3e})")

    steps = args.steps if args.steps is not None else int(
        cfg["timeControl"]["endTime"] / dt)
    dump_fracs = sorted(float(x) for x in args.dump_at.split(","))
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    _save_npz(lb, dx, dt, args.out, "t000")
    si = 0
    next_frac = dump_fracs[0] if dump_fracs else 1.1
    nan_seen = False
    for s in range(steps):
        lb.step()
        if s % args.diag_every == 0 or s == steps - 1:
            umag, rho_mid, area_avg_ux = _diagnostics(lb, dx, dt, s, logger, t0)
            if not np.all(np.isfinite(umag)):
                logger.error(f"[qz_bed_2d] NaN at step {s}, aborting")
                nan_seen = True
                break
        frac = (s + 1) / steps
        if next_frac is not None and frac >= next_frac - 1e-9:
            _save_npz(lb, dx, dt, args.out, f"f{int(round(next_frac*100)):03d}")
            si += 1
            next_frac = dump_fracs[si] if si < len(dump_fracs) else None

    if not nan_seen:
        # 末态诊断 + 出图
        v, rho, _ = _lb_fields(lb)
        u_per_lu = dx / dt
        umag = np.sqrt((v[:, :, 0] * u_per_lu) ** 2 + (v[:, :, 1] * u_per_lu) ** 2)
        j = lb.ny // 2
        rho_mid = rho[:, j]
        area_avg_ux = (v[:, :, 0]).mean(axis=1)             # 沿 y 平均 -> (nx,)
        _save_npz(lb, dx, dt, args.out, "tend")

        # 各层压降 (mid-y 截面平均)
        def _drho_in(x0, x1):
            i0, i1 = int(x0 / dx), int(x1 / dx)
            return float(rho_mid[i0:i1].mean() - rho_mid[0])

        vx = v[:, :, 0] * u_per_lu          # 轴向速度 (m/s)

        # 泊肃叶发展系数: 入口开放段 x=15mm 站位, 中線峰值/截面均值 -> 完全发展=1.5
        i_st = int(0.015 / dx)
        poiseuille_ratio = float(
            vx[i_st, :].max() / area_avg_ux[i_st]) if area_avg_ux[i_st] != 0 else float("nan")

        summary = {
            "grid": f"{lb.nx}x{lb.ny}",
            "steps": steps, "dx": dx, "dt": dt,
            "umax_lu": float(lb.get_max_v()),
            "umax_mps": float(lb.get_max_v()) * u_per_lu,
            "poiseuille_ratio": round(poiseuille_ratio, 4),
            "drho_qz1": _drho_in(*XZ_QZ1),
            "drho_bed": _drho_in(*XZ_BED),
            "drho_qz2": _drho_in(*XZ_QZ2),
            "drho_total": float(rho_mid[-1] - rho_mid[0]),
            "wall_seconds": round(time.time() - t0, 1),
        }
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        png = _plot(lb, dx, dt, args.out, umag, rho_mid, area_avg_ux, summary)
        logger.info(f"[qz_bed_2d] done {summary['wall_seconds']:.0f}s | "
                    f"umax={summary['umax_mps']:.3e} m/s | "
                    f"泊肃叶中心/均={summary['poiseuille_ratio']:.3f}(目标1.5) | "
                    f"Δρ qz1={summary['drho_qz1']:.3e} "
                    f"bed={summary['drho_bed']:.3e} "
                    f"qz2={summary['drho_qz2']:.3e} "
                    f"total={summary['drho_total']:.3e} -> {args.out}")
        logger.info(f"[qz_bed_2d] figure: {png}")
    else:
        logger.error("[qz_bed_2d] aborted due to NaN.")


if __name__ == "__main__":
    raise SystemExit(main())
