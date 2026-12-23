"""run_pine_bed_3d_pyrolysis.py — 3D 松木堆积层 + 多孔石棉固定层 + 底部射流热解驱动.

程序升温 10 K/min (炉壁 CONSTANT_RATE profile, LBM3D 原生 step() 内自动更新),
Park model-3 松木三反应机理 (Zuk 2022 macro-TGA 标定), 圆柱反应器几何.

几何由本脚本 numpy mask 直构 (格心坐标 i*dx), 三个区域:
  - 容器圆柱壁 r > R_wall        -> 纯固体 (set_solid_density, 无渗流)
  - 石棉固定层 z ∈ [asb_z0, asb_z1) -> 惰性多孔 zone (CLI eps/Darcy)
  - 松木堆积层 z ∈ [asb_z1, wood_z1) -> 多孔 zone (eps=0.45, Darcy=2.5e6)
    初始 wood 630 kg/m3 表观密度; 石棉层不初始化 wood (惰性)

多 zone Darcy 组合场由脚本直接写 coefDarcy (set_poro_Darcy 是整体覆盖语义,
两个 zone 不能先后调用同一接口).

用法:
    python scripts/run_pine_bed_3d_pyrolysis.py \
        --config configs/pine_bed_3d_A_base.yaml --out output_pine_bed_A \
        --asb-darcy 1.0e8 --asb-porosity 0.3
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]


def _cyl_masks(lb, args):
    """容器壁 / 石棉层 / 松木层三个 3D mask (格心 i*dx 坐标)."""
    nx, ny, nz = lb.nx, lb.ny, lb.nz
    dx = lb.dx
    xs = np.arange(nx) * dx
    ys = np.arange(ny) * dx
    zs = np.arange(nz) * dx
    r2 = (xs[:, None] - args.cx) ** 2 + (ys[None, :] - args.cy) ** 2  # (nx, ny)
    inside_cyl = r2 <= args.radius**2                       # 反应器内域
    z3 = zs[None, None, :]
    wall = (~inside_cyl)[:, :, None] & np.ones_like(z3, dtype=bool)
    asb = inside_cyl[:, :, None] & (z3 >= args.asb_z0) & (z3 < args.asb_z1)
    wood = inside_cyl[:, :, None] & (z3 >= args.asb_z1) & (z3 < args.wood_z1)
    return wall.astype(np.float32), asb.astype(np.float32), wood.astype(np.float32)


def _setup_geometry(lb, args, logger):
    """三区 mask + 组合 Darcy 场 + wood 物种初始量. 必须在 init_simulation 前调用."""
    wall, asb, wood = _cyl_masks(lb, args)
    dv = lb.dx**3
    logger.info(f"[pine3d] cells: wall={int(wall.sum())} asb={int(asb.sum())} "
                f"wood={int(wood.sum())} (dv={dv:.3e} m3)")
    lb.set_porous_solid(wood, args.eps_wood, args.rho_wood,
                        args.wood_exchange_surface, args.exchange_coef)
    lb.set_porous_solid(asb, args.asb_porosity, args.rho_asbestos,
                        args.asb_exchange_surface, args.exchange_coef)
    lb.set_solid_density(wall, args.rho_wall)

    from LBM.util.flag import PORO_MODEL
    lb.poro_model = PORO_MODEL.DARCY
    coef = args.d_wood * wood + args.asb_darcy * asb
    lb.coefDarcy.from_numpy((coef * lb.dx**2).astype(np.float32))

    lb.init_specie("wood", args.rho_wood * wood)
    # 惰性固相 (石棉层 / 容器壁) 注册为 FIX 物种: init_simulation 在多孔+化学
    # 模式下把 rhos 重建为 Σ FIX 物种 S (_initialize.py:190-195), 未注册的
    # 惰性固相密度会被抹零 → 换热分母 tol → TS 源项溢出 1300K → 化学假爆炸。
    lb.init_specie("asbestos", args.rho_asbestos * asb)
    lb.init_specie("wall_solid", args.rho_wall * wall)
    return wood


def _setup_ramp(lb, args):
    """侧面四壁 (faces 0..3) TF+TS 程序升温; 其余面保持 yaml BC.

    TS 必须单独挂 ramp: 炉壁区 solid=1, 气相 TF 在壁格 bounce 不穿透,
    固相传导的唯一热源是 TS 边界 (TF ramp 只作用于气相面层, 热量无法
    穿过 eps=0 的壁区进入 asb/wood → TS 恒 300K 零转化).
    """
    from LBM.util.flag import BC, TEMPERATURE_PROFILE
    rate = args.heat_rate / 60.0     # K/min -> K/s
    for face in range(4):
        lb.set_TF_temperature_profile(
            face, TEMPERATURE_PROFILE.CONSTANT_RATE,
            T_start=args.t_start, rate=rate,
        )
        lb.set_TS_temperature_profile(
            face, TEMPERATURE_PROFILE.CONSTANT_RATE,
            T_start=args.t_start, rate=rate,
        )
        lb.TS.set_BC(face, BC.fixedValue)  # TS 定值边界才读取 profile 更新的 s_BC


def _species_mass(lb, name, dv):
    sp = lb.species[lb.specieName.index(name)]
    s = sp.S.to_numpy()
    if sp.fix:
        return float(s.sum() * dv)
    rho = lb.rho.to_numpy()
    return float((rho * s).sum() * dv)


def _probe_T(lb, field, i, j, k):
    return float(field.v_ref + field.S.to_numpy()[i, j, k] * field.v_scale)


def _field_arrays(lb, wood_mask):
    ts = lb.TS.S.to_numpy()
    tf = lb.TF.S.to_numpy()
    out = {
        "TS_K": lb.TS.v_ref + ts * lb.TS.v_scale,
        "TF_K": lb.TF.v_ref + tf * lb.TF.v_scale,
        "rho": lb.rho.to_numpy(),
        "solid": lb.solid.to_numpy(),
        "uz": lb.v.to_numpy()[..., 2],
        "wood_mask": wood_mask.astype(np.uint8),
        "dx": lb.dx,
    }
    for name in SPECIES:
        idx = lb.specieName.index(name)
        out[name] = lb.species[idx].S.to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default=None, choices=["cpu", "gpu"])
    ap.add_argument("--steps", type=int, default=None, help="覆盖 endTime/DT")
    ap.add_argument("--diag-every", type=int, default=2000)
    ap.add_argument("--snap-at", default="600,1200,1800,2400,2700",
                    help="物理时刻 (s) 快照, 逗号分隔")
    # 几何/多孔参数 (默认 = 松木堆积床小试反应器)
    ap.add_argument("--radius", type=float, default=0.022)
    ap.add_argument("--cx", type=float, default=None, help="默认 X/2")
    ap.add_argument("--cy", type=float, default=None, help="默认 Y/2")
    ap.add_argument("--asb-z0", type=float, default=0.002)
    ap.add_argument("--asb-z1", type=float, default=0.014)
    ap.add_argument("--wood-z1", type=float, default=0.040)
    ap.add_argument("--asb-darcy", type=float, default=1.0e8)
    ap.add_argument("--asb-porosity", type=float, default=0.3)
    ap.add_argument("--eps-wood", type=float, default=0.45)
    ap.add_argument("--d-wood", type=float, default=2.5e6)
    ap.add_argument("--rho-wood", type=float, default=630.0)
    ap.add_argument("--rho-asbestos", type=float, default=2200.0)
    ap.add_argument("--rho-wall", type=float, default=2000.0)
    ap.add_argument("--wood-exchange-surface", type=float, default=1500.0)
    ap.add_argument("--asb-exchange-surface", type=float, default=2000.0)
    ap.add_argument("--exchange-coef", type=float, default=100.0)
    # 程序升温
    ap.add_argument("--heat-rate", type=float, default=10.0, help="K/min")
    ap.add_argument("--t-start", type=float, default=300.0)
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(args.config, "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    if args.arch is not None:
        cfg["basic"]["arch"] = args.arch
    args.cx = args.cx if args.cx is not None else cfg["spaceControl"]["geometry"][0] / 2
    args.cy = args.cy if args.cy is not None else cfg["spaceControl"]["geometry"][1] / 2

    import logging
    logger = logging.getLogger("pine3d")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    wood_mask = _setup_geometry(lb, args, logger)
    _setup_ramp(lb, args)
    lb.init_simulation()

    # 验证 rhos = Σ FIX 物种 (石棉/壁已注册为惰性 FIX): 期望 ~2.42e8 kg/m³ 总和
    rhos_np = lb.rhos.to_numpy()
    logger.info(f"[pine3d] rhos sum={rhos_np.sum():.3e} nz>0={int((rhos_np > 0).sum())} "
                f"(期望 ~2.421e8 / 146220)")

    steps = args.steps if args.steps is not None else int(
        cfg["timeControl"]["endTime"] / lb.dt)
    snap_times = sorted(float(x) for x in args.snap_at.split(","))

    os.makedirs(args.out, exist_ok=True)
    dv = lb.dx**3
    m0 = _species_mass(lb, "wood", dv)
    nx, ny, nz = lb.nx, lb.ny, lb.nz
    kc = int((args.asb_z1 + args.wood_z1) / 2 / lb.dx)   # 木层中部
    logger.info(f"[pine3d] {os.path.basename(args.config)} {nx}x{ny}x{nz} "
                f"steps={steps} m0(wood)={m0:.6e} kg snap={snap_times}")

    csv_path = os.path.join(args.out, "timeseries.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("t,wood,intermediate,char,tar,syngas,TS_c,TF_c,T_wall,conv,char_mf\n")

    def dump(tag):
        data = _field_arrays(lb, wood_mask)
        np.savez_compressed(os.path.join(args.out, f"fields_{tag}.npz"), **data)
        logger.info(f"[pine3d] snapshot @{tag}s: TS_c={data['TS_K'][nx//2, ny//2, kc]:.1f}K "
                    f"wood_max={data['wood'].max():.1f}")

    def diag(s):
        m = {n: _species_mass(lb, n, dv) for n in SPECIES}
        ts_c = _probe_T(lb, lb.TS, nx // 2, ny // 2, kc)
        tf_c = _probe_T(lb, lb.TF, nx // 2, ny // 2, kc)
        t_wall = args.t_start + args.heat_rate / 60.0 * lb.t[None]
        conv = 1.0 - m["wood"] / m0 if m0 > 0 else float("nan")
        char_mf = m["char"] / m0 if m0 > 0 else float("nan")
        with open(csv_path, "a", newline="") as f:
            f.write(f"{lb.t[None]:.4f},"
                    + ",".join(f"{m[n]:.8e}" for n in SPECIES)
                    + f",{ts_c:.2f},{tf_c:.2f},{t_wall:.2f},{conv:.6f},{char_mf:.6f}\n")
        if s % (args.diag_every * 10) == 0 or s == steps - 1:
            logger.info(f"[pine3d] step {s:6d} t={lb.t[None]:7.1f}s conv={conv:.4f} "
                        f"char_mf={char_mf:.4f} TS_c={ts_c:.1f}K TF_c={tf_c:.1f}K "
                        f"umax={lb.get_max_v():.3e} wall={time.time()-t0:.0f}s")
        return all(np.isfinite(v) for v in m.values())

    dump("t000")
    t0 = time.time()
    nxt = snap_times[0]
    si = 0
    for s in range(steps):
        lb.step()
        if s % args.diag_every == 0 or s == steps - 1:
            if not diag(s):
                logger.error(f"[pine3d] non-finite mass at step {s}, aborting")
                break
        if nxt is not None and lb.t[None] >= nxt:
            dump(f"t{int(round(nxt)):04d}")
            si += 1
            nxt = snap_times[si] if si < len(snap_times) else None
    elapsed = time.time() - t0

    m = {n: _species_mass(lb, n, dv) for n in SPECIES}
    summary = {
        "config": os.path.basename(args.config),
        "steps": steps, "wall_seconds": round(elapsed, 1),
        "t_end_s": lb.t[None],
        "heat_rate_K_per_min": args.heat_rate,
        "T_wall_end_K": args.t_start + args.heat_rate / 60.0 * lb.t[None],
        "initial_wood_kg": m0, "final_masses_kg": m,
        "conversion": 1.0 - m["wood"] / m0 if m0 > 0 else None,
        "char_mf": m["char"] / m0 if m0 > 0 else None,
        "tar_yield_mf": m["tar"] / m0 if m0 > 0 else None,
        "syngas_yield_mf": m["syngas"] / m0 if m0 > 0 else None,
        "u_max": float(lb.get_max_v()),
        "asb_darcy": args.asb_darcy, "asb_porosity": args.asb_porosity,
        "eps_wood": args.eps_wood,
    }
    with open(os.path.join(args.out, "final.json"), "w") as f:
        json.dump(summary, f, indent=2)
    dump("tend")
    logger.info(f"[pine3d] done {elapsed:.0f}s | conv={summary['conversion']:.4f} "
                f"char={summary['char_mf']:.4f} tar={summary['tar_yield_mf']:.4f} "
                f"syngas={summary['syngas_yield_mf']:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
