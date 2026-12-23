"""run_jet_2d_line.py — LBM2D 受限线射流 (2mm 缝 -> 15mm 通道, Re≈12.5).

2D 笛卡尔受限线射流: 入口左端用两块不透孔板 (poro, porosity 0) 封住缝高两侧,
仅中央 2mm 缝进流 (u=0.094 m/s), 下游 outlet. 是"受限圆射流 (2mm孔/15mm管)"的
二维对应. 本脚本跑 flow, 产出: |v| 云图 + 流线 + 压力场 + 中心线衰减 +
横向速度剖面 + 流量守恒校验.

复用 2D 三明治 runner API:
    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all(); runner._load_initial(); lb = runner.lb
    lb.init_simulation(); lb.step()

用法:
    .venv/Scripts/python.exe scripts/experiments/run_jet_2d_line.py \
        --config configs/jet_2d_line_2mm_slot_15mm_chan.yaml \
        --out output_jet_2d_line --steps 20000
"""
from __future__ import annotations
import argparse
import os
import json
import time
import logging
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in os.sys.path:
    os.sys.path.insert(0, REPO)

SLOT_Y0, SLOT_Y1 = 0.0065, 0.0085   # 2mm 缝 (y 方向), 与 config 板缝一致


def _lb_fields(lb):
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)   # (nx,ny,nz,3)
    v = v[:, :, 0, :]                                    # (nx,ny,3)
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)[:, :, 0]
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)[:, :, 0]
    return v, rho, solid


def _u_per_lu(dx, dt):
    return dx / dt


def _save_npz(lb, dx, dt, out, tag):
    v, rho, solid = _lb_fields(lb)
    up = _u_per_lu(dx, dt)
    np.savez_compressed(
        os.path.join(out, f"fields_{tag}.npz"),
        vx=v[:, :, 0] * up, vy=v[:, :, 1] * up, rho_lattice=rho, solid=solid,
        dx=dx, dt=dt, x=np.arange(lb.nx) * dx, y=np.arange(lb.ny) * dx,
    )


def _diagnose(lb, dx, dt, step, logger, t0):
    v, rho, _ = _lb_fields(lb)
    up = _u_per_lu(dx, dt)
    ux = v[:, :, 0] * up
    uy = v[:, :, 1] * up
    umag = np.sqrt(ux**2 + uy**2)
    jc = lb.ny // 2                                   # 中心线 y 索引
    u_cl = ux[:, jc]                                   # 中心线 u_x(x)
    # 流量守恒: 入口缝通量 vs 出口面通量
    i_in0, i_in1 = int(SLOT_Y0 / dx), int(SLOT_Y1 / dx)
    q_in = float(ux[1, i_in0:i_in1].sum() * dx)        # 入口第二格代表缝通量
    q_out = float(ux[-1, :].sum() * dx)                # 出口全高
    rho_min, rho_max = float(rho.min()), float(rho.max())
    umax_lu = float(lb.get_max_v()) * up
    logger.info(
        f"  step {step:6d} t={lb.t[None]:7.3f}s  umax={umax_lu:.4e} m/s "
        f"u_cl(x=0)={u_cl[1]:.4e}  u_cl(x=end)={u_cl[-1]:.4e} "
        f"Q_in={q_in:.3e} Q_out={q_out:.3e}  rho∈[{rho_min:.3f},{rho_max:.3f}] "
        f"wall={time.time()-t0:.0f}s")
    return umag, u_cl, q_in, q_out, rho


def _plot(lb, dx, dt, out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v, rho, _ = _lb_fields(lb)
    up = _u_per_lu(dx, dt)
    ux = v[:, :, 0] * up
    uy = v[:, :, 1] * up
    umag = np.sqrt(ux**2 + uy**2)
    x_mm = np.arange(lb.nx) * dx * 1e3
    y_mm = np.arange(lb.ny) * dx * 1e3
    jc = lb.ny // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    # 1) |v| 云图
    ax = axes[0, 0]
    im = ax.imshow(umag.T, origin="lower", extent=[x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]],
                   aspect="auto", cmap="viridis", vmin=0, vmax=float(umag.max()))
    ax.set_title("|v| [m/s] (2mm 缝射入 15mm 通道)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax.axvline(1.0, color="k", ls="--", lw=1, label="孔板 x=1mm")
    ax.legend(fontsize=7)
    # 2) 流线 (看射流穿透 + 角区回流)
    ax = axes[0, 1]
    speed = np.hypot(ux.T, uy.T)
    sp = ax.streamplot(x_mm, y_mm, ux.T, uy.T, color=speed,
                       linewidth=1.0, cmap="viridis", density=1.4)
    ax.set_title("流线 (射流核心 + 角区回流)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.set_xlim(x_mm[0], x_mm[-1]); ax.set_ylim(y_mm[0], y_mm[-1])
    fig.colorbar(sp.lines, ax=ax, fraction=0.046, pad=0.02)
    ax.axvline(1.0, color="k", ls="--", lw=1)
    # 3) 压力场 (rho_lattice, 静态压 p∝cs^2·rho)
    ax = axes[0, 2]
    im3 = ax.imshow(rho.T, origin="lower", extent=[x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]],
                    aspect="auto", cmap="RdBu_r", vmin=float(rho.min()), vmax=float(rho.max()))
    ax.set_title("压力场 ρ_lattice (射流滞止升压 + 恢复)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.02)
    ax.axvline(1.0, color="k", ls="--", lw=1)
    # 4) 中心线 u_x 衰减
    ax = axes[1, 0]
    ax.plot(x_mm, ux[:, jc] * 1e3, color="C0", label="u_x 中心线")
    ax.axhline(0.094 * 1e3, color="grey", ls="--", lw=1, label="缝口 94 mm/s")
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_title("中心线 u_x 沿程衰减 [mm/s] (势核 + 衰减)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("u_x [mm/s]")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    # 5) 横向 u_x 剖面 (射流展宽)
    ax = axes[1, 1]
    for xmm in (3, 15, 40, 80):
        i = int(xmm / 1000 / dx)
        ax.plot(ux[i, :] * 1e3, y_mm, label=f"x={xmm}mm")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title("横向 u_x 剖面 [mm/s] (射流高斯型展宽)")
    ax.set_xlabel("u_x [mm/s]"); ax.set_ylabel("y [mm]")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    # 6) 流量守恒
    ax = axes[1, 2]
    qin = summary["q_in_history"]; qout = summary["q_out_history"]
    ax.plot(qin, label="Q_in(缝)")
    ax.plot(qout, label="Q_out(全高)")
    ax.set_title("流量守恒校验 (Q_in≈Q_out)")
    ax.set_xlabel("step/diag"); ax.set_ylabel("Q [m²/s]")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    fig.suptitle(
        f"LBM2D 受限线射流 2mm缝/15mm通道 Re≈12.5 | "
        f"umax={summary['umax_mps']:.3e} m/s  "
        f"u_cl(end)/u_jet={summary['ucl_end_ratio']:.3f}  "
        f"Q_out/Q_in={summary['q_ratio']:.3f}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png = os.path.join(out, "flowfield_jet_2d_line.png")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--diag-every", type=int, default=1000)
    args = ap.parse_args()

    from ruamel.yaml import YAML
    from LBM.run.runner import SimulationRunner

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("jet_2d_line")
    os.makedirs(args.out, exist_ok=True)

    with open(args.config, "r", encoding="utf8") as f:
        cfg = YAML().load(f)

    runner = SimulationRunner(cfg, logger)
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    dx = float(lb.dx); dt = float(lb.dt)
    lb.init_simulation()
    logger.info(f"[jet_2d_line] {cfg['basic']['name']} grid {lb.nx}x{lb.ny} "
                f"DX={dx*1e3}mm DT={dt:.2e} steps={args.steps}")

    qin_hist, qout_hist = [], []
    t0 = time.time()
    _save_npz(lb, dx, dt, args.out, "t000")
    steps = args.steps
    nan_seen = False
    for s in range(1, steps + 1):
        lb.step()
        if s % args.diag_every == 0 or s == steps:
            umag, u_cl, q_in, q_out, rho = _diagnose(lb, dx, dt, s, logger, t0)
            qin_hist.append(q_in); qout_hist.append(q_out)
            if not np.all(np.isfinite(umag)):
                logger.error(f"[jet_2d_line] NaN at step {s}, aborting")
                nan_seen = True
                break
    if nan_seen:
        return

    # 末态
    v, rho, _ = _lb_fields(lb)
    up = _u_per_lu(dx, dt)
    ux = v[:, :, 0] * up
    jc = lb.ny // 2
    _save_npz(lb, dx, dt, args.out, "tend")
    u_cl_end = float(ux[-1, jc])
    q_ratio = float(qout_hist[-1] / qin_hist[-1]) if qin_hist[-1] else float("nan")
    summary = {
        "grid": f"{lb.nx}x{lb.ny}", "steps": steps, "dx": dx, "dt": dt,
        "umax_mps": float(lb.get_max_v()) * up,
        "ucl_end_ratio": u_cl_end / 0.094,
        "q_ratio": q_ratio,
        "q_in_history": qin_hist, "q_out_history": qout_hist,
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({k: v for k, v in summary.items()
                   if k not in ("q_in_history", "q_out_history")}, f, indent=2)
    png = _plot(lb, dx, dt, args.out, summary)
    logger.info(f"[jet_2d_line] done {summary['wall_seconds']:.0f}s | "
                f"umax={summary['umax_mps']:.3e} m/s | "
                f"u_cl(end)/u_jet={summary['ucl_end_ratio']:.3f} | "
                f"Q_out/Q_in={summary['q_ratio']:.3f} -> {args.out}")
    logger.info(f"[jet_2d_line] figure: {png}")


if __name__ == "__main__":
    raise SystemExit(main())
