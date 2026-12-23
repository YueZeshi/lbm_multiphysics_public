"""对比驱动: 生物质热厚单颗粒热解 2D / 2D_ax / 3D 数值差异检验。

用法 (每个格式在独立进程运行, 避免 Taichi 同进程多求解器 JIT 崩溃):

    python scripts/compare_pyrolysis_2d_ax_3d.py --format 2d   [--steps N] [--diag-every K] [--out DIR]
    python scripts/compare_pyrolysis_2d_ax_3d.py --format ax   [...]
    python scripts/compare_pyrolysis_2d_ax_3d.py --format 3d   [...]
    python scripts/compare_pyrolysis_2d_ax_3d.py --all         # 串行跑三个

每个格式输出:
    <out>/<fmt>_timeseries.csv    t, wood, intermediate, char, tar, syngas 质量 (kg, ax 含 r 权重),
                                  TS_center (K), TS_surface (K), conversion, char_mf
    <out>/<fmt>_final.json        结束时刻汇总

质量积分约定 (物种 S 单位: 2D/3D 为 kg/m^3 密度; ax 的 FIX 物种为 kg/m^3,
ax 的非 FIX 物种为质量分数 Y, 需乘流体密度 rho):
    2D : M = sum(S) * dx^2                       (单位深度)
    ax : M = sum(S * 2*pi*r_i * dx^2)            (FIX 物种)
         M = sum(rho*S * 2*pi*r_i * dx^2)        (非 FIX 物种)
    3D : M = sum(S) * dx^3
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

CONFIGS = {
    "2d": os.path.join(REPO, "configs", "thick_particle_2d.yaml"),
    # Use the CFL-consistent, geometry-volume-corrected pair for ax/3D
    # comparisons.  The legacy DT=1e-3 ax case is outside the scalar-flux
    # closure window unless subcycling is explicitly enabled.
    "ax": os.path.join(REPO, "configs", "thick_particle_ax_dt5e4.yaml"),
    "3d": os.path.join(REPO, "configs", "thick_particle_3d_r13.yaml"),
}
SPECIES = ["wood", "intermediate", "char", "tar", "syngas"]


def _probe_cells(lb):
    """Particle centre / shell cells per format, derived from the solid mask.: the shell probe used to be "the solid cell with the largest x
    index, whatever its transverse position".  On a sphere that is a THIN CUT
    CELL at the +x extreme (measured solid fraction 0.566 on the r13 leg) whose
    transverse coordinates do not match the centre's, so it does not sample the
    same ray of the particle.  Measured consequence on the fixed 3D leg: the
    probe read 346.5 K while the actual profile along the centre ray is
    361.4 K at the shell and 349.4 K at the centre — i.e. the instrument
    reported `surface - centre = -2.8 K` (an INVERTED, unphysical profile) for a
    profile that is in fact perfectly monotone.  A cross-format verdict read off
    that probe is measuring the probe, not the physics.

    The shell probe is now taken on the SAME transverse line as the centre, at
    the outermost cell that still carries solid.  A sphere is then sampled at
    one radius, and `surface - centre > 0` becomes the physical statement it is
    supposed to be (a body heated from outside is hottest at its shell).
    """
    solid = lb.solid.to_numpy()
    if hasattr(lb, "r_field"):                      # ax: (i=r, j=z), axis at i=0
        idx = np.argwhere(solid > 0)
        jc = int(round(idx[:, 1].mean()))
        centre_i = int(idx[idx[:, 1] == jc, 0].min())
        on_ray = idx[idx[:, 1] == jc]               # same z as the centre
        shell_i = int(on_ray[:, 0].max())
        return (centre_i, jc), (shell_i, jc)
    if solid.ndim == 3:                             # 3D: (i, j, k)
        idx = np.argwhere(solid > 0)
        c = idx.mean(axis=0).astype(int)
        jc, kc = int(c[1]), int(c[2])
        centre_i = int(idx[idx[:, 1] == jc][idx[idx[:, 1] == jc][:, 2] == kc][:, 0].mean())
        on_ray = idx[(idx[:, 1] == jc) & (idx[:, 2] == kc)]
        shell_i = int(on_ray[:, 0].max())
        return (centre_i, jc, kc), (shell_i, jc, kc)
    idx = np.argwhere(solid[:, :, 0] > 0)           # 2D
    c = idx.mean(axis=0).astype(int)
    jc = int(c[1])
    on_ray = idx[idx[:, 1] == jc]
    return (int(on_ray[:, 0].mean()), jc), (int(on_ray[:, 0].max()), jc)


def _is_ax(lb):
    return hasattr(lb, "r_field")


def _cell_mass_weights(lb):
    """返回 (权重数组, 是否按流体密度缩放)。"""
    if _is_ax(lb):
        r = np.array([lb.r_field[i] for i in range(lb.nr)])  # 格心半径
        w = 2.0 * np.pi * r[:, None] * lb.dx * lb.dx          # dV per cell
        return w, True   # 非 FIX 物种需乘 rho
    if lb.nz > 1:
        return lb.dx**3, False
    return lb.dx**2, False


def _species_mass(lb, name, weights, scale_rho):
    """物种总质量 (kg)。单位约定因格式而异:
      FIX 物种 (wood/int/char): S 即密度 (kg/m³) → ΣS·dV。
      非 FIX 物种:
        ax : S 为质量分数 Y → 浓度 = rho·Y → Σrho·S·2πr·dx²
        3D : S 为 Yall 归一化分数 (phi/Yall) → 真实浓度在 raw_S (=Σg, kg/m³)
             → Σraw_S·dx³ (不能用 rho·S: 3D 的 rho 因 drho 钳制不反映挥发物质量)
        2D : S = phi/rho 分数 → 浓度 = rho·S → Σrho·S·dx²
    """
    idx = lb.specieName.index(name)
    sp = lb.species[idx]
    S = sp.S.to_numpy()
    if _is_ax(lb) and scale_rho and not sp.fix:
        rho = lb.rho.to_numpy()
        return float(np.sum(rho * S * weights))
    if not sp.fix and hasattr(sp, "raw_S"):
        # 3D: raw_S 是物种分布 Σg 的原始浓度 (kg/m³)
        return float(np.sum(sp.raw_S.to_numpy() * weights))
    if not sp.fix and hasattr(lb, "rho"):
        # 2D: 分数 S=phi/rho → 浓度 = rho·S
        rho = lb.rho.to_numpy()
        return float(np.sum(rho * S * weights))
    return float(np.sum(S * weights))


def _point_T(lb, field, ixyz, phys=True):
    if len(field.shape) == 3:
        raw = float(field[ixyz[0], ixyz[1], ixyz[2]])
    else:
        raw = float(field[ixyz[0], ixyz[1]])
    if phys:
        return lb.TS.get_physical_value(raw) if field is lb.TS.S else lb.TF.get_physical_value(raw)
    return raw


def run_format(fmt, steps, diag_every, out_dir, arch=None, streaming=None, config=None,
               scalar_mode=None):
    from ruamel.yaml import YAML

    from LBM.app import execute_sampling, setup_sampling
    from LBM.run.runner import SimulationRunner

    with open(config or CONFIGS[fmt], "r", encoding="utf8") as f:
        cfg = YAML().load(f)
    if arch:
        cfg["basic"]["arch"] = arch
    if streaming:
        cfg["basic"]["streaming"] = streaming
    tag = f"{fmt}" if not streaming else f"{fmt}_{streaming}"

    import logging

    logger = logging.getLogger(f"cmp:{fmt}")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    # 采样器 (runner._run_production 才 setup; 这里手动循环需自行接线,
    # 以收集 outlet_flux 出口逃逸挥发物质量, 开炉核算)。
    samplers = setup_sampling(cfg, lb, logger)

    weights, scale_rho = _cell_mass_weights(lb)
    m0 = _species_mass(lb, "wood", weights, scale_rho)
    center_cell, surf_cell = _probe_cells(lb)
    logger.info(
        f"[{fmt}] streaming={lb.streaming_model.name} "
        # `strict_flow` is an ax-only attribute; the getattr fallback keeps 2D/3D
        # from reporting a "not strict" verdict the solver never made.
        f"strict_flow={getattr(lb, 'strict_flow', 'n/a')}"
    )
    logger.info(f"[{fmt}] initial wood mass = {m0:.6e} kg (cells {lb.nx}x{lb.ny}x{lb.nz})")

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{tag}_timeseries.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("t,wood,intermediate,char,tar,syngas,TS_center,TS_surface,conversion,char_mf\n")

    t0 = time.time()
    n_steps = int(steps)
    for s in range(n_steps):
        lb.step()
        if samplers:
            # 每次 step 都调 (内部按 interval 判定); 不能只在 diag 点调 —
            # tLattice 从 1 计数, 与 diag_every 对齐会错过 interval 步长。
            execute_sampling(samplers, lb, lb.tLattice * lb.dt, lb.tLattice)
        if s % diag_every == 0 or s == n_steps - 1:
            m = {n: _species_mass(lb, n, weights, scale_rho) for n in SPECIES}
            ts_c = _point_T(lb, lb.TS.S, center_cell)
            ts_s = _point_T(lb, lb.TS.S, surf_cell)
            conv = 1.0 - m["wood"] / m0 if m0 > 0 else float("nan")
            char_mf = m["char"] / m0 if m0 > 0 else float("nan")
            t_phys = lb.tLattice * lb.dt
            row = (
                f"{t_phys:.6e},"
                + ",".join(f"{m[n]:.10e}" for n in SPECIES)
                + f",{ts_c:.3f},{ts_s:.3f},{conv:.6e},{char_mf:.6e}\n"
            )
            with open(csv_path, "a", newline="") as f:
                f.write(row)
            if s % (diag_every * 10) == 0 or s == n_steps - 1:
                logger.info(
                    f"[{fmt}] step {s:6d} t={t_phys:8.2f}s wood={m['wood']:.4e} "
                    f"char={m['char']:.4e} tar={m['tar']:.4e} conv={conv:.4f} "
                    f"TS_c={ts_c:.1f}K TS_s={ts_s:.1f}K"
                )
    elapsed = time.time() - t0

    m = {n: _species_mass(lb, n, weights, scale_rho) for n in SPECIES}
    center_cell, surf_cell = _probe_cells(lb)
    # 出口逃逸挥发物 (开炉核算): outlet_flux 采样的累计列 (kg) 作为比例参考,
    # 绝对量按质量平衡校准 (守恒修复): 盒内物种质量现已守恒, 逃逸量 =
    # 初始 wood − 盒内全部产物, 由守恒精确决定 (出口通量采样的绝对值受纯位移
    # 浓度再分布放大, 但其 tar:syngas 比例相对可信)。
    escaped = _escaped_masses(samplers)
    m0 = m0 or _species_mass(lb, "wood", weights, scale_rho)
    box_products = m["char"] + m["tar"] + m["syngas"] + m["intermediate"]
    conserved_escaped = max(0.0, m0 - m["wood"] - box_products)
    if escaped:
        ratio_sum = escaped.get("tar", 0.0) + escaped.get("syngas", 0.0)
        if ratio_sum > 0.0:
            escaped["tar"] = conserved_escaped * escaped.get("tar", 0.0) / ratio_sum
            escaped["syngas"] = conserved_escaped * escaped.get("syngas", 0.0) / ratio_sum
    else:
        escaped = {"tar": 0.0, "syngas": conserved_escaped}
    summary = {
        "format": fmt,
        "streaming": streaming or "ab",
        "strict_flow": (bool(lb.strict_flow) if hasattr(lb, "strict_flow") else None),
        "scalar_mode": int(scalar_mode) if scalar_mode is not None else None,
        "steps": n_steps,
        "wall_seconds": round(elapsed, 2),
        "initial_wood_kg": m0,
        "final_masses_kg": m,
        "escaped_masses_kg": escaped,
        "conversion": 1.0 - m["wood"] / m0 if m0 > 0 else None,
        "char_mf": m["char"] / m0 if m0 > 0 else None,
        "TS_center_K": _point_T(lb, lb.TS.S, center_cell),
        "TS_surface_K": _point_T(lb, lb.TS.S, surf_cell),
        "u_max": float(lb.get_max_v()),
    }
    with open(os.path.join(out_dir, f"{tag}_final.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[{tag}] done in {elapsed:.1f}s -> {csv_path}")
    if escaped:
        logger.info(f"[{tag}] escaped via outlet: " +
                    ", ".join(f"{k}={v:.3e} kg" for k, v in escaped.items()))
    return summary


def _escaped_masses(samplers):
    """从 outlet_flux 采样 CSV 读取累计出口质量 (kg), 按物种名聚合。

    CSV 前两行是 header (# 注释 + 列名), 数据行 [t, flux, cumulative];
    取最后一行第 3 列 (累计 kg)。
    """
    escaped: dict[str, float] = {}
    for s in samplers or []:
        if s["type"] != "outlet_flux":
            continue
        path = s["path"]
        if not os.path.exists(path):
            continue
        try:
            with open(path, newline="") as f:
                rows = list(csv.reader(f))
        except (ValueError, csv.Error):
            continue
        if len(rows) < 3 or len(rows[-1]) < 3:
            continue
        try:
            cum = float(rows[-1][2])
        except ValueError:
            continue
        # 物种名 = field_expr 点号前段 (tar.raw_S -> tar)
        escaped[s["field_expr"].split(".")[0]] = cum
    return escaped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["2d", "ax", "3d"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--diag-every", type=int, default=500)
    ap.add_argument("--arch", choices=["cpu", "gpu"], default=None,
                    help="override basic.arch (default: from config)")
    ap.add_argument("--streaming", choices=["ab", "aa", "slbm"], default=None,
                    help="override basic.streaming (default: from config)")
    ap.add_argument("--config", default=None,
                    help="override config file (default: thick_particle_<fmt>.yaml)")
    ap.add_argument("--out", default=os.path.join(REPO, "output_cfg_compare"))
    args = ap.parse_args()

    fmt_list = ["2d", "ax", "3d"] if args.all else [args.format]
    results = {}
    for fmt in fmt_list:
        if args.all:
            # 每个格式独立进程 (Taichi Windows LLVM 多求解器同进程会崩)
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            cmd = [sys.executable, __file__, "--format", fmt,
                   "--steps", str(args.steps), "--diag-every", str(args.diag_every),
                   "--out", args.out]
            if args.arch:
                cmd += ["--arch", args.arch]
            if args.streaming:
                cmd += ["--streaming", args.streaming]
            if args.config:
                cmd += ["--config", args.config]
            code = subprocess.run(cmd, env=env, cwd=REPO)
            if code.returncode != 0:
                print(f"[{fmt}] FAILED rc={code.returncode}", flush=True)
                results[fmt] = None
            else:
                tag = fmt if not args.streaming else f"{fmt}_{args.streaming}"
                with open(os.path.join(args.out, f"{tag}_final.json")) as f:
                    results[fmt] = json.load(f)
        else:
            results[fmt] = run_format(fmt, args.steps, args.diag_every, args.out,
                                      arch=args.arch, streaming=args.streaming,
                                      config=args.config, scalar_mode=args.scalar_mode)

    if args.all:
        print("\n=== SUMMARY ===")
        print(f"{'fmt':>3} {'conv':>10} {'char_mf':>10} {'TS_c(K)':>10} {'TS_s(K)':>10} {'wall_s':>8}")
        for fmt in fmt_list:
            r = results[fmt]
            if r is None:
                print(f"{fmt:>3} FAILED")
                continue
            print(f"{fmt:>3} {r['conversion']:>10.4f} {r['char_mf']:>10.4f} "
                  f"{r['TS_center_K']:>10.1f} {r['TS_surface_K']:>10.1f} {r['wall_seconds']:>8.1f}")


if __name__ == "__main__":
    main()
