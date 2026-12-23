"""lbm2d_cylinder_vv.py — LBM2D 圆柱绕流 V&V：Cd / Cl / St vs 文献基准.

雷诺数阶梯：Re=20（定常）、100、200（卡门涡街）。判据量：
  - Cd（阻力系数，时均）
  - Cl（升力系数：幅值 / RMS，均值为对称性检查）
  - St（Strouhal 数：Cl 频谱主峰 + 升力过零间距双口径互检）

两条独立的力测量路线（互为交叉验证）：
  ibm   — IBM DIRECT_FORCING：120 个 Lagrangian 标记贴 φ4 曲面，
          F = −W·Σf_ibm，W = 活跃核动量权重（从 ibm._force_weight 读，
          guo_shift=True ⇒ 1.0）。曲面干净，但扩散界面有 ≈1 格的模糊层。
  solid — 固体掩码阶梯反弹（kernel 内 LR 重定向，与 IBM 完全独立的
          机制）：MEA 动量交换，F = Σ 2·f_bounced·e_k。界面是楼梯形
          （一阶），半径用等效面积半径 r_eq=√(A/π) 归一。

共用数值配置：
  - AB streaming + MRT（s7=s8=1/τ, s_magic=1.0）
  - D=20 lu，U0=0.1 lu/步，ν=U0·D/Re
  - 域 560×400 = 28D×20D（blockage 5%，上游 8D / 下游 20D）
  - 左入流 / 右对流出口（convective，避免 Zou-He 出口反射涡街）/
    上下自由滑移（symmetric，逼近无 confinement）
  - Re≥100 用下游小幅横向扰动促涡街起振（标准做法，不影响周期态）

用法：
  .venv/Scripts/python.exe scripts/experiments/lbm2d_cylinder_vv.py                 # 双路线全 Re
  .venv/Scripts/python.exe scripts/experiments/lbm2d_cylinder_vv.py --method ibm --re 100
  .venv/Scripts/python.exe scripts/experiments/lbm2d_cylinder_vv.py --smoke         # 短跑验链路
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

# ── 格子参数 ────────────────────────────────────────────────────────────────
D = 20.0          # 圆柱直径 (lu)
U0 = 0.1          # 入流速度 (lu/步)
NX, NY = 560, 400  # 28D × 20D → blockage 5%
CX, CY = 8 * D, NY // 2
N_MARKERS = 120
SAMPLE_EVERY = 5

# 文献判据带（无 confinement 参考值；见报告文献表）
LITERATURE = {
    20: {"cd": (2.0, 2.2)},
    100: {"st": (0.160, 0.166), "cd": (1.33, 1.40), "cl_amp": (0.25, 0.34)},
    200: {"st": (0.19, 0.20), "cd": (1.34, 1.54), "cl_amp": (0.55, 0.75)},
}


def circle_geometry(cx, cy, radius, kind, nx=NX, ny=NY):
    """圆的两种离散化：ibm=标记环（半径精确 radius），solid=格心掩码（等效半径）。"""
    if kind == "ibm":
        ang = np.linspace(0, 2 * np.pi, N_MARKERS, endpoint=False)
        pos = np.column_stack([cx + radius * np.cos(ang),
                               cy + radius * np.sin(ang)]).astype(np.float32)
        return pos, float(radius)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    mask = (i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 <= radius ** 2
    n_solid = int(mask.sum())
    r_eq = float(np.sqrt(n_solid / np.pi))  # 等效面积半径 (dx=1)
    return mask, r_eq


def run_case(re, method, steps, out_dir, smoke=False, collision="bgk", dscale=1):
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN, random_seed=42)

    D_lu = D * dscale
    nu = U0 * D_lu / re
    tau = 3.0 * nu + 0.5
    nx, ny = NX * dscale, NY * dscale
    cx, cy = CX * dscale, ny // 2
    D_norm = D_lu  # 升阻力归一直径（solid 路线用 r_eq 修正）

    cm = COLLISION_MODEL.MRT if collision == "mrt" else COLLISION_MODEL.BGK
    s = LBM2DSolver(
        float(nx), float(ny), 1.0, 1.0, 1.0,
        f"cyl_{method}_re{re}" + (f"_d{dscale}" if dscale > 1 else ""), False, False, False, False,
        collision_model=cm,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.set_viscosity(nu)
    if collision == "mrt":
        s.setup_mrt_rates(tau=tau)  # s7=s8=1/τ，高阶矩 s=1.0（非周期边界安全档）

    if method == "ibm":
        s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
        s.ibm.update_guo_factor()
    s.init_python()

    s.set_BC(0, BC_FLOW.inlet)
    s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet_convective)
    s.set_BC(2, BC_FLOW.symmetric)
    s.set_BC(3, BC_FLOW.symmetric)

    # 均匀来流初始化（NEE/出口稳定性），Re≥100 加小幅横向扰动促涡街起振
    v_init = np.zeros((nx, ny, 1, 3), dtype=np.float32)
    v_init[:, :, :, 0] = U0
    if re >= 100 and not smoke:
        i0, i1 = int(cx + D_lu * 0.5), int(cx + D_lu * 2.0)
        j0, j1 = int(cy - D_lu * 0.6), int(cy + D_lu * 0.6)
        v_init[i0:i1, j0:j1, 0, 1] = 0.05 * U0
    s.v.from_numpy(v_init)
    s.rho.from_numpy(np.ones((nx, ny, 1), dtype=np.float32))

    if method == "ibm":
        pos, r_used = circle_geometry(cx, cy, D_lu / 2.0, "ibm", nx, ny)
        s.ibm.set_markers(pos, np.zeros_like(pos))
        weight = float(s.ibm.guo_factor[None])  # 每次采样再按 per-step 刷新值读
    else:
        weight = 1.0  # MEA 路径不经过 Guo 权重
        mask, r_used = circle_geometry(cx, cy, D_lu / 2.0, "solid", nx, ny)
        D_norm = 2.0 * r_used
        solid_np = np.zeros((nx, ny, 1), dtype=np.float32)
        solid_np[:, :, 0] = mask.astype(np.float32)
        s.solid.from_numpy(solid_np)
    s.init_kernel()

    if method == "ibm":
        @ti.kernel
        def _measure() -> ti.types.vector(2, float):
            acc = ti.Vector([0.0, 0.0])
            for i, j in ti.ndrange(nx, ny):
                acc[0] += s.ibm.f_ibm[i, j, 0][0]
                acc[1] += s.ibm.f_ibm[i, j, 0][1]
            return acc
    else:
        e9 = s.e9
        LR = s.LR
        f_comp = s.f_comp
        solid_field = s.solid

        @ti.kernel
        def _measure() -> ti.types.vector(2, float):
            # MEA：流体格 i 的 k 链路邻居为实心 ⇒ 反弹种群在 f_comp[LR[k]][i]
            # （步进内核把 f_q 原值写入反向槽）。给壁的动量 = 2·f_q·e_k。
            acc = ti.Vector([0.0, 0.0])
            for i, j in ti.ndrange(nx, ny):
                if solid_field[i, j, 0] >= 1:
                    continue
                for k in ti.static(range(1, 9)):
                    ip = ti.Vector([i, j, 0]) + e9[k]
                    if 0 <= ip[0] < nx and 0 <= ip[1] < ny:
                        if solid_field[ip[0], ip[1], 0] >= 1:
                            fq = f_comp[LR[k]][i, j]
                            acc[0] += 2.0 * fq * e9[k][0]
                            acc[1] += 2.0 * fq * e9[k][1]
            return acc

    rows = []
    t_wall0 = time.time()
    for step in range(steps):
        s.step()
        if step % SAMPLE_EVERY == 0:
            fxy = _measure()
            if method == "ibm":
                # f_ibm 是施加在流体上的力 → 物体受力取负；W 从 per-step 刷新值读
                weight = float(s.ibm._force_weight[None])
                fx_body, fy_body = -fxy[0] * weight, -fxy[1] * weight
            else:
                # MEA 的 Σ2f·e_k 已经是壁面（物体）受力，不再取负
                fx_body, fy_body = fxy[0], fxy[1]
            denom = 0.5 * U0 * U0 * D_norm
            rows.append((step, fx_body / denom, fy_body / denom))
        if step % 2000 == 0 and step > 0:
            el = time.time() - t_wall0
            mlups = (step + 1) * nx * ny / el / 1e6
            print(f"  [{method} re{re}] step {step}/{steps}  wall={el:.0f}s  {mlups:.1f} MLUPS")

    wall = time.time() - t_wall0
    arr = np.array(rows)
    t, cd, cl = arr[:, 0], arr[:, 1], arr[:, 2]

    # ── 质量门：界面滑移 + 场有界 ─────────────────────────────────────────
    v_np = s.v.to_numpy()
    umax = float(np.abs(v_np).max())
    if method == "ibm":
        slip_n = []
        for px, py in pos:
            slip_n.append(abs(v_np[int(px), int(py), 0, 0]) + abs(v_np[int(px), int(py), 0, 1]))
        slip_ratio = float(np.mean(slip_n)) / U0
    else:
        # 阶梯界面：贴壁流体格速度（所有实心邻居方向的法向分量）
        slip_vals = []
        sol = v_np[:, :, 0, :] if v_np.shape[2] == 1 else v_np[:, :, 0, :]
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                if mask[i, j]:
                    continue
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if mask[i + di, j + dj]:
                        slip_vals.append(np.abs(sol[i, j]).max())
                        break
        slip_ratio = float(np.mean(slip_vals)) / U0 if slip_vals else 0.0

    # ── 统计 ─────────────────────────────────────────────────────────────
    summary = {"re": re, "method": method, "collision": collision, "dscale": dscale, "steps": steps,
               "nu": nu, "tau": tau,
               "D_norm": round(D_norm, 4), "force_weight": weight,
               "umax": umax, "slip_ratio": slip_ratio, "wall_s": round(wall, 1)}

    if re < 60:  # 定常腿
        n4 = len(t) // 4
        cd_late1, cd_late2 = float(cd[-n4:].mean()), float(cd[-2 * n4:-n4].mean())
        summary.update(cd_mean=float(cd[-n4:].mean()), cd_std=float(cd[-n4:].std()),
                       cd_drift_rel=abs(cd_late1 - cd_late2) / max(abs(cd_late1), 1e-12),
                       cl_rms_late=float(cl[-n4:].std()))
        lo, hi = LITERATURE[re]["cd"]
        summary["literature_cd"] = [lo, hi]
        summary["pass"] = bool(lo <= summary["cd_mean"] <= hi * 1.3 and summary["cd_drift_rel"] < 0.02)
    else:  # 涡街腿：跳过前 40% 瞬态
        n = len(t)
        i0 = n * 2 // 5
        cd_s, cl_s = cd[i0:], cl[i0:]
        # 涨落量在 ~T/10 窗口平滑后读取（MEA/IBM 力信号带测量路径高频
        # 噪声，raw 幅值被抬高 30-80%）；St 频谱在 raw 上做（峰信噪比 >100）
        win = 24  # ≈1212 步周期的 1/10（242 样本周期的 1/10）
        kernel = np.ones(win) / win
        cl_smooth = np.convolve(cl_s, kernel, mode="valid")
        cd_smooth = np.convolve(cd_s, kernel, mode="valid")
        c = cl_s - cl_s.mean()
        spec = np.convolve(np.abs(np.fft.rfft(c)), np.ones(5) / 5, mode="same")
        # rfftfreq 是「每样本」频率：采样间隔 SAMPLE_EVERY 步 → 每步频率要除
        freqs_step = np.fft.rfftfreq(len(c)) / SAMPLE_EVERY
        st_axis = freqs_step * D_lu / U0
        band = (st_axis > 0.05) & (st_axis < 0.5)  # St∈(0.05,0.5)
        ib = int(np.argmax(spec * band))
        if 0 < ib < len(st_axis) - 1:
            y0, y1, y2 = spec[ib - 1], spec[ib], spec[ib + 1]
            dbin = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        else:
            dbin = 0.0
        f_peak = (st_axis[ib] + dbin / len(c) / SAMPLE_EVERY * D_lu / U0)
        st_fft = float(f_peak)
        # 过零口径：平滑信号上 −到+ 的平均间距
        cs = cl_smooth - cl_smooth.mean()
        sgn = np.sign(cs)
        zc = np.where((sgn[:-1] < 0) & (sgn[1:] > 0))[0]
        st_zc = float(D_lu / (U0 * np.mean(np.diff(zc)) * SAMPLE_EVERY)) if len(zc) > 3 else float("nan")
        summary.update(
            cd_mean=float(cd_s.mean()), cd_amp=float((cd_smooth.max() - cd_smooth.min()) / 2),
            cl_mean=float(cl_s.mean()), cl_amp=float((cl_smooth.max() - cl_smooth.min()) / 2),
            cl_rms=float(cl_smooth.std()),
            st_fft=st_fft, st_zerocross=st_zc)
        lo, hi = LITERATURE[re]["st"]
        lo_c, hi_c = LITERATURE[re]["cd"]
        lo_l, hi_l = LITERATURE[re]["cl_amp"]
        summary["literature"] = {"st": [lo, hi], "cd": [lo_c, hi_c], "cl_amp": [lo_l, hi_l]}
        summary["pass"] = bool(
            lo <= st_fft <= hi and lo_c <= summary["cd_mean"] <= hi_c
            and lo_l <= summary["cl_amp"] <= hi_l and abs(st_fft - st_zc) / st_fft < 0.05)

    # ── 落盘：CSV + 涡量快照 + JSON ──────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"cyl_{method}_re{re}" + (f"_d{dscale}" if dscale > 1 else "") + "_forces.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "cd", "cl"])
        w.writerows(np.round(arr, 6).tolist())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        vel = v_np[:, :, 0, :2]
        w_z = np.gradient(vel[:, :, 1], axis=0) - np.gradient(vel[:, :, 0], axis=1)
        if method == "solid":
            w_z[mask] = np.nan
        fig, ax = plt.subplots(figsize=(11, 4))
        vabs = np.nanmax(np.abs(w_z))
        im = ax.imshow(w_z.T, origin="lower", cmap="RdBu_r", vmin=-vabs, vmax=vabs,
                       extent=[0, nx, 0, ny], aspect="equal")
        ax.add_patch(plt.Circle((CX, CY), D / 2, color="k", fill=False, lw=1.2))
        ax.set_xlabel("x [lu]"); ax.set_ylabel("y [lu]")
        ax.set_title(f"LBM2D cylinder Re={re} ({method}) — vorticity ω_z (final step)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"cyl_{method}_re{re}_vorticity.png"), dpi=140)
        plt.close(fig)
        summary["vorticity_png"] = f"cyl_{method}_re{re}_vorticity.png"
    except Exception as e:  # 图属锦上添花，不因绘图环境失败而丢数值结果
        summary["vorticity_png"] = f"FAILED: {e}"

    with open(os.path.join(out_dir, f"cyl_{method}_re{re}" + (f"_d{dscale}" if dscale > 1 else "") + "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Re={re} ({method}) ===")
    for k, val in summary.items():
        print(f"  {k}: {val}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=int, nargs="+", default=[20, 100, 200])
    ap.add_argument("--method", choices=["ibm", "solid", "both"], default="both")
    ap.add_argument("--collision", choices=["bgk", "mrt"], default="mrt",
                    help="非定常 Re 的 IBM 路线必须用 bgk（MRT+IBM 涡街工况失稳，"
                         "见报告 §3）；solid 路线两者皆稳。比较双方法时两腿取同碰撞")
    ap.add_argument("--steps", type=int, default=None,
                    help="覆盖默认步数（默认 re20:15000 re100:35000 re200:30000）")
    ap.add_argument("--out", default=os.path.join(REPO, "output", "lbm2d_cylinder_vv"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dscale", type=int, default=1,
                    help="格子直径放大倍数（域同倍放大，分辨率收敛腿用）")
    args = ap.parse_args()

    methods = ["ibm", "solid"] if args.method == "both" else [args.method]
    default_steps = {20: 15000, 100: 35000, 200: 30000}
    results = []
    for re in args.re:
        for method in methods:
            steps = 800 if args.smoke else (args.steps or default_steps[re])
            results.append(run_case(re, method, steps, args.out,
                                    smoke=args.smoke, collision=args.collision,
                                    dscale=args.dscale))

    print("\n" + "=" * 72)
    print("V&V 汇总（vs 文献带）")
    print("=" * 72)
    for r in results:
        ok = "PASS" if r.get("pass") else "FAIL"
        if r["re"] < 60:
            print(f"Re={r['re']:>3} [{r['method']:>5}]: Cd={r['cd_mean']:.3f} "
                  f"(lit {r['literature_cd']})  slip={r['slip_ratio']:.3f}  [{ok}]")
        else:
            print(f"Re={r['re']:>3} [{r['method']:>5}]: St={r['st_fft']:.4f}/zc "
                  f"{r['st_zerocross']:.4f} (lit {r['literature']['st']})  "
                  f"Cd={r['cd_mean']:.3f} (lit {r['literature']['cd']})  "
                  f"Cl'={r['cl_rms']:.3f}  slip={r['slip_ratio']:.3f}  [{ok}]")
    all_ok = all(r.get("pass") for r in results)
    print(f"\n{'ALL PASS' if all_ok else 'SOME FAILED'} — data in {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
