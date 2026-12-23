"""ax IBM 爬流球拖曳对标 —— Haberman-Sayre 定量验证 + 环加权合力仪器校验。, feat/ibm-3d-ax。上游记载：
```` §3（ax 接线，smoke 过、
定量拖曳待做）与 ```` §2d/§2h/§2i（Darcy 球在同判据下的
0.76→0.55×HS，夹具后改判为「预算试验台」）。

**为什么是「球以匀速沉降、封闭管零净通量」而不是「压力驱动绕球」**
----------------------------------------------------------------
Haberman–Sayre 的原题 = 球沿圆柱管轴沉降，管壁无滑移，远离球处流体静止
（= 封闭管，净体积通量为零）。本夹具用 **轴向周期 + 静止初场 + 标记球给定
速度 U**，再补一枚**负向均体力把远场截面通量压回零**（解析管流增益 + secant 微调）：

* 实测教训（ 首轮）：不补这枚体力时，周期域里标记注入的净动量
  只能由壁面摩擦抽出，稳态留下一条 **+0.032 U 的平均管流**——那不是 HS 的
  远场静止，而是另一个算例（体力驱动绕球）。故「远场通量 ≈ 0」是本腿的
  **前置判据**，不是假设；
* 有体力后动量预算变成三项：`0 = D(球→液) + F_drive + F_wall(带符号)`，仪器把
  `F_wall` 读作壁对流体的**提取**（正 = 抽出 +z），故
  `D_tot = F_wall − F_drive`（`F_drive = f_ctrl·2πΣr·nz`，两者皆带符号）；
* `D_ibm`（标记级环加权）与 `D_tot`（种群级壁对 + 预算）互相独立——§2h 用过的
  交叉验证结构，这里不需要「球−空管差分」。

**三条独立判据**
----------------
1. `D_ibm = W · 2π Σ_i r_i,lu Σ_j f_ibm[i,j,z]` —— 本次落地的 ax 环体积加权
   （`IBManager.hydro_force()`）。
2. `D_tot = 2π·raw/dx − F_drive`（`flow.wall_pair_probe()` +
   `wall_momentum_flux()` 的种群级壁**提取**，减去体力那项预算）；
3. 参考 `D_HS = 6π μ a U K(λ)`，`K(λ)=1/(1−2.104λ+2.093λ³−0.348λ⁵)`，
   `λ=a/R`（R = nr·dx 的 halfway 壁），`μ=ν_lu`（ρ=1），全部 **纯格单位
   dx=dt=1**——§2f 的教训：跨 dx 的 LU 换算不自洽使旧加密腿作废，
   故本台只做「同 dx 下加密」。

**仪器自检腿**（`weight`）：环加权场和 vs `2π Σ_m r_m F_m`（φ4 一阶矩），
以及轴心标记支持域被轴裁切时该恒等式的失效幅度——这是加权约定本身的
代数验证，与流动无关。

用法
----
    .venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py weight
    .venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py sphere [--a 4] [--steps 20000]
    .venv/Scripts/python.exe scripts/experiments/ax_ibm_hs_drag.py ladder

每腿一个子进程（同进程建多个求解器会涨内存且崩溃丢缓冲输出，见 AGENTS
「多孔理论界扫描」同族教训）。
"""

from __future__ import annotations

import argparse

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, IBM_MODEL, STREAMING_MODEL

# ── Haberman-Sayre 管壁修正 ────────────────────────────────────────────────

def _phi4_1d(r: float) -> float:
    """numpy 转写 `_ibm._phi4`（4-pt cosine kernel），供 weight 腿逐标记核对一阶矩。"""
    return 0.25 * (1.0 + np.cos(np.pi * min(abs(r), 2.0) * 0.5)) if abs(r) <= 2.0 else 0.0


def hs_wall_factor(lam: float) -> float:
    """K(λ) = 1/(1 − 2.104λ + 2.093λ³ − 0.348λ⁵), λ = a/R (Haberman & Sayre 1944)."""
    return 1.0 / (1.0 - 2.104 * lam + 2.093 * lam**3 - 0.348 * lam**5)


def hs_drag(a: float, u: float, nu: float, lam: float) -> float:
    """D_HS = 6π μ a U K(λ) in LU force (momentum/step), μ_lu = ρ·ν = ν."""
    return 6.0 * np.pi * nu * a * u * hs_wall_factor(lam)


# ── 求解器夹具 ─────────────────────────────────────────────────────────────

def make_duct(nr: int, nz: int, nu: float, ext_f=(0.0, 0.0, 0.0)):
    """轴对称直管：r=0 轴 + r=nr 无滑移壁 + 轴向周期，strict AB BGK，dx=dt=1。"""
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DAxialSolver(
        Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 0
    s.visco = nu
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector(list(ext_f))
    s.flow.init_flow_strict()
    return s


def meridian_circle(a: float, z_c: float, spacing: float = 1.0):
    """球面子午半圆标记（r≥0）；绕轴回转即整球。弧长 πa ⇒ N≈πa/spacing。"""
    n = max(8, int(round(np.pi * a / spacing)))
    phi = np.linspace(0.0, np.pi, n, endpoint=False)
    pos = np.column_stack([a * np.sin(phi), z_c + a * np.cos(phi)])
    return pos.astype(np.float32)


def plane_mean_uz(s, j: int) -> float:
    """单个 z 截面的环加权平均轴向速度 Σ_i r_i·uz_ij / Σ_i r_i。

    AGENTS 规定的 V&V 口径：行平均 `uz.mean()` 过权重外环，禁止用于对标；分母
    必须是**同分母环积分** Σ r_i（不是 Σ r_i·nz——那是域平均，把球附近射流与
    壁面回流混在一起，只能当健康度指标）。HS 原题的「远场静止」是对**截面通量**
    的陈述，故本台按截面读，且在离开球 ≥ 数倍球径处读。
    """
    v = s.v.to_numpy()[:, j, 1]
    r = (s.r_field.to_numpy() / s.dx).astype(np.float64)
    return float((r * v).sum() / r.sum())


def slip_stats(s, pos: np.ndarray) -> tuple[float, float]:
    """标记处 |u_fluid − u_des| 的（中位, 最大），按现场速度尺度归一。"""
    v = s.v.to_numpy()
    nr, nz = v.shape[0], v.shape[1]
    u_scale = float(np.abs(v[:, :, 1]).max()) or 1.0
    slips = []
    for r_m, z_m in pos:
        # radial node i covers physical radius (i+0.5)·dx (cell-centred r)
        i = min(max(int(round(r_m - 0.5)), 0), nr - 1)
        j = min(max(int(round(z_m)), 0), nz - 1)
        vr, vz = v[i, j, 0], v[i, j, 1]
        slips.append(float(np.hypot(vr, vz - U_STAR[0])) / u_scale)
    return float(np.median(slips)), float(np.max(slips))


# 滑移测量用速度（set by run_sphere，避免把 U 一路当参数塞进每个 helper）
U_STAR = [0.0]


def tail_slices(n_ibm: int, n_mem: int, frac: float = 0.75) -> tuple[slice, slice]:
    """两把尺子各自的「末段分析窗」切片（纯 Python，零 JIT，可被门直接测）。

    缺陷记载（本轮抓出，防复发）：原先只按 ``len(d_ibm)`` 算一枚 `tail` 就套到
    ``d_mem`` 上。两把尺子采样密度不同（`hydro_force` 每 ``sample`` 步、MEM
    后处理核每 ``probe_every`` 步），默认 ``probe_every=200 < sample=1000`` ⇒
    ``d_mem`` 比 ``d_ibm`` **长 5 倍**，那枚切片在 d_mem 上落在整个测量窗的
    **前 3/4**（不是末段）——两把尺子被平均在不同的时间窗上，而漂移自检读的是
    另一枚（正确的）窗，所以读数看着完全健康。反过来短腿（``d_mem`` 比
    ``d_ibm`` 短）给出**空片**，``.mean()`` = NaN 一路打印（本轮用 300 步探针
    复现）。⇒ 规矩：**每把尺子的窗必须按自己的长度算**，且空窗要响亮报错。
    """
    start_ibm = int(np.floor(frac * n_ibm))
    start_mem = int(np.floor(frac * n_mem))
    return slice(start_ibm, None), slice(start_mem, None)


# ── 判据腿 ─────────────────────────────────────────────────────────────────

def leg_weight(nr: int = 20, nz: int = 80, a: float = 4.0) -> None:
    """加权约定的代数自检：三条独立恒等式，与流动无关。

    1. **交付精确性**：Σ_cells f_ibm == Σ_m F_m（φ4 按本格 Σw 归一 ⇒ 支持域
       被轴/壁裁切也不丢力）。这是 `hydro_force()` 用**场**求和而非标记求和
       的理由。
    2. **环加权**：场环加权 2πΣ r_i,lu·f 与标记环加权 2πΣ r_m·F 之差 =
       核的**径向一阶矩误差** Σ_m (<r>_m - r_m)F_m。理想 φ4 一阶矩精确 ⇒ 差为
       界面离散误差，随 1/a 收缩；极点标记（r→0）的相对误差天然最大。
    3. **反例**：不加权的面和 = 子午线积分，量纲上不是力。
    """
    s = make_duct(nr, nz, 0.1)
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.update_guo_factor()
    pos = meridian_circle(a, nz / 2.0)
    vel = np.column_stack([np.zeros(len(pos)), np.full(len(pos), 1e-3)])
    U_STAR[0] = 1e-3
    s.ibm.set_markers(pos, vel.astype(np.float32))
    s.step()

    f_ibm = s.ibm.f_ibm.to_numpy().astype(np.float64)
    r_lu = (s.r_field.to_numpy() / s.dx).astype(np.float64)
    field_ring = 2.0 * np.pi * np.einsum("i,ijk->k", r_lu, f_ibm)
    mk = s.ibm.marker_force.to_numpy()[: len(pos)].astype(np.float64)
    r_m = pos.astype(np.float64)[:, 0]
    marker_ring = 2.0 * np.pi * (r_m[:, None] * mk).sum(axis=0)
    field_total = f_ibm.sum(axis=(0, 1))
    marker_total = mk.sum(axis=0)
    unweighted = field_total

    print("== weight leg (nr=%d nz=%d a=%g, N_markers=%d) ==" % (
        nr, nz, a, len(pos)))
    print(f"  [1] delivery  Σ_cells f = {field_total[1]: .6e}   "
          f"Σ_m F_m = {marker_total[1]: .6e}   "
          f"rel = {abs(field_total[1] - marker_total[1]) / abs(marker_total[1]):.2e}")
    print(f"  [2] field ring-weighted 2πΣr·f : {field_ring[1]: .6e}")
    print(f"      marker ring sum  2πΣ r_m F_m: {marker_ring[1]: .6e}")
    rel = abs(field_ring[1] - marker_ring[1]) / max(abs(marker_ring[1]), 1e-30)
    print(f"      relative mismatch (核一阶矩误差) : {rel:.3e}")
    print(f"  [3] UNWEIGHTED meridional sum   : {unweighted[1]: .6e} "
          f"(= {abs(unweighted[1] / marker_ring[1]):.3f}× — 线积分，不是力)")
    # 逐标记径向一阶矩 ⟨r⟩_m = Sum_ii w * r_i,lu（与 spread 核同一套裁切/归一）
    wsum = s.ibm.marker_w_sum.to_numpy()[: len(pos)].astype(np.float64)
    nr_f, nz_f = f_ibm.shape[0], f_ibm.shape[1]
    star = np.zeros(len(pos))
    for m, (rm_, zm_) in enumerate(pos):
        i0 = int(np.floor(rm_ - 0.5))
        j0 = int(np.floor(zm_))
        acc = 0.0
        for di in range(4):
            ii = i0 - 1 + di
            if not (0 <= ii < nr_f):
                continue
            for dj in range(4):
                jj = j0 - 1 + dj
                if not (0 <= jj < nz_f):
                    continue
                acc += _phi4_1d(ii + 0.5 - rm_) * _phi4_1d(jj - zm_) * (ii + 0.5)
        star[m] = acc / max(wsum[m], 1e-12) - rm_
    fz_m = mk[:, 1]
    print(f"      per-marker <r>-r: max |err| = {np.abs(star).max():.4f} lu"
          f"  (极点标记 r={r_m.min():.3f})")
    print(f"      Sum F_m*(<r>-r) 预测 = {2 * np.pi * float((star * fz_m).sum()): .6e}"
          f"  vs 实测差 {field_ring[1] - marker_ring[1]: .6e}")
    print(f"  marker Σw: min {wsum.min():.4f} max {wsum.max():.4f} "
          f"(φ4 unclipped sum ≈ 1.0; <1 = 支持域被轴/壁裁切)")
    print(f"  hydro_force()[z] = W·field ring = {s.ibm.hydro_force()[1]: .6e}")


def leg_sphere(nr: int, a: float, u: float, nu: float, steps: int,
               spacing: float, sample: int = 1000, probe_every: int = 200,
               flux_tol: float = 2e-3) -> dict:
    """沉降球腿（**封闭管 = 零净通量**）：D_ibm（环加权）+ D_tot（动量预算）vs HS。

    首轮实测（无补偿体力）给出远场截面通量 **+0.032 U**——周期域里标记给流体的
    净动量只能由壁面摩擦抽出，稳态就是一条 Poiseuille 型平均流，而 HS 的原题是
    **封闭管**：远处流体静止、回流贴着壁面走。故本腿加一枚负向体力把远场通量压到
    |U_far|/U < flux_tol（两步 checkpoint 修正：解析管流增益 + 实测 secant 斜率），
    拖曳改按三项预算读：

        0 = F_球→液(+D) + F_体力(−|F_b|) + F_壁(−|F_w|)   ⇒   D = |F_w| − F_b

    `D_ibm`（标记环加权）不含任何预算假设，与 `D_tot`（种群级）互为独立尺子。
    测量窗 = 最后一个修正点之后（0.78·steps 起），前 78 % 用来让流场忘掉初值并让
    控制器收敛。
    """
    nz = 20 * nr                       # 轴向域 = 10 管径，压住周期像干扰
    z_c = nz / 2.0
    lam = a / nr                       # R = nr·dx（halfway 壁，无滑移点在 i=nr）
    s = make_duct(nr, nz, nu)
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.update_guo_factor()
    pos = meridian_circle(a, z_c, spacing)
    vel = np.column_stack([np.zeros(len(pos)), np.full(len(pos), u)])
    U_STAR[0] = u
    s.ibm.set_markers(pos, vel.astype(np.float32))

    # 远场截面 = 离球 8 倍球径（球径 2a ⇒ 距球面 7a），上下各取一个再平均
    j_up = min(nz - 1, int(round(z_c + 8 * a)))
    j_dn = max(0, int(round(z_c - 8 * a)))
    ring_area = 2.0 * np.pi * float(np.sum(s.r_field.to_numpy() / s.dx)) * nz

    def far_flux() -> float:
        return 0.5 * (plane_mean_uz(s, j_up) + plane_mean_uz(s, j_dn))

    # 解析增益：半径 R 的圆管受均匀体力 f ⇒ 面积均速 ⟨u⟩ = f·R²/(8ν)
    # （R = nr·dx = halfway 无滑移半径，Poiseuille 均速）。控制器要的增益是
    # **d⟨u⟩/df = R²/(8ν)**；写成 8ν/R²（倒数）会把修正步长放大 gain² 倍——
    # 本台第一版就是这么把 20000 步腿在 8000 步炸掉的（f 被推到 −1e-2 ⇒
    # 诱导均速 5 LU）。
    gain = float(nr * nr) / (8.0 * nu)
    # 刹车体力诱导的平均流上限 0.2 U（超过就不是「微弱补偿」而是另一个算例）
    f_cap = 0.2 * u / gain
    ctrl_points = {int(round(0.40 * steps)), int(round(0.68 * steps))}
    measure_from = int(round(0.78 * steps))
    f_ctrl = 0.0
    hist: list[tuple[float, float]] = []
    d_ibm, d_mem, umid = [], [], []
    for it in range(1, steps + 1):
        # ax 的 ext_f 布局 = [径向, 轴向, 未使用]——`FlowSolver._ext_acc()`
        # 硬编码第三分量为 0（axial 是二维数组的第 2 轴）。写进 [2] 会被静默丢弃。
        s.ext_f[None] = ti.Vector([0.0, f_ctrl, 0.0])
        s.step()
        if it in ctrl_points:
            uf = far_flux()
            if not np.isfinite(uf):
                raise RuntimeError(f"leg diverged at step {it} (U_far = {uf}); "
                                   f"f_ctrl = {f_ctrl:.3e}")
            if abs(uf) > flux_tol * u:
                ana = -uf / gain                       # 一阶预测：精确归零
                step = ana
                if hist and hist[-1][1] != uf and abs(f_ctrl - hist[-1][0]) > 1e-30:
                    # 实测响应（含壁滑移/IBM 界面阻力对增益的修正）优先于解析增益
                    df = (uf - hist[-1][1]) / (f_ctrl - hist[-1][0])
                    if abs(df) > 1e-30:
                        step = np.clip(-uf / df, -2.0 * abs(ana), 2.0 * abs(ana))
                f_ctrl = float(np.clip(f_ctrl + step, -f_cap, f_cap))
            hist.append((f_ctrl, uf))
        if it >= measure_from:
            if it % sample == 0:
                d_ibm.append(float(s.ibm.hydro_force()[1]))
                umid.append(far_flux())
            if it % probe_every == 0:
                s.flow.wall_pair_probe()
                d_mem.append(2.0 * np.pi * s.wall_momentum_flux() / s.dx)
    if not d_ibm:                                # steps 极小时的兜底：至少读一次
        d_ibm.append(float(s.ibm.hydro_force()[1]))
        umid.append(far_flux())
        s.flow.wall_pair_probe()
        d_mem.append(2.0 * np.pi * s.wall_momentum_flux() / s.dx)

    d_ibm = np.array(d_ibm)
    d_mem = np.array(d_mem)
    # 两把尺子采样密度不同（sample 读 hydro_force、probe_every 读 MEM 后处理核）
    # ⇒ 窗各按各的长度取末 1/4（见 tail_slices 的缺陷记载）。
    tail, tail_m = tail_slices(len(d_ibm), len(d_mem))
    if len(d_ibm[tail]) < 2 or len(d_mem[tail_m]) < 2:
        raise ValueError(
            f"analysis window too short: d_ibm={len(d_ibm[tail])}, "
            f"d_mem={len(d_mem[tail_m])} points (need >=2 each). "
            "Raise --steps (measure_from = 0.78*steps) or lower --sample/--probe-every.")
    D_ibm = float(d_ibm[tail].mean())
    F_wall = float(d_mem[tail_m].mean())    # 壁对流体的动量**提取**（符号：正=抽出 +z）
    F_drive = f_ctrl * ring_area               # 体力给流体的总动量率（负 = 刹车）
    D_tot = F_wall - F_drive                   # 预算闭合式：D = F_wall − F_drive
    D_hs = hs_drag(a, u, nu, lam)
    med_slip, max_slip = slip_stats(s, pos)
    u_far = (plane_mean_uz(s, j_up), plane_mean_uz(s, j_dn))

    U_far_mean = float(np.array(umid)[tail].mean())
    print(f"== sphere leg (closed-cell, zero net flux): nr={nr} nz={nz} a={a} "
          f"λ={lam:.3f} ν={nu} U={u:.2e} Re={2 * a * u / nu:.3f} "
          f"steps={steps} spacing={spacing} ==")
    print(f"  window drift  D_ibm {d_ibm[tail].std() / max(abs(D_ibm), 1e-30):.2e}"
          f"  D_mem {d_mem[tail_m].std() / max(abs(F_wall), 1e-30):.2e}")
    print(f"  flux controller: f_ctrl = {f_ctrl:.3e} LU (cap {f_cap:.1e})  "
          f"F_drive = {F_drive:.3e}  (|F_drive|/|D_ibm| = "
          f"{abs(F_drive) / max(abs(D_ibm), 1e-30):.3f})")
    print(f"  far-field plane flux / U: j+8a({j_up}) {u_far[0] / u:+.5f}   "
          f"j-8a({j_dn}) {u_far[1] / u:+.5f}   (HS 远场静止 => ≈ 0)")
    print(f"  D_ibm (ring-weighted markers) = {D_ibm:.6e}")
    print(f"  D_tot (budget: F_wall - F_drive) = {D_tot:.6e}   "
          f"[F_wall (signed wall extraction) = {F_wall:.6e}]")
    print(f"  D_HS  (6πμaU·K({lam:.3f})={hs_wall_factor(lam):.4f}) = {D_hs:.6e}")
    print(f"  D_ibm/D_HS = {D_ibm / D_hs:.4f}   D_tot/D_HS = {D_tot / D_hs:.4f}"
          f"   D_tot/D_ibm = {D_tot / D_ibm:.4f}")
    print(f"  marker slip (normalized): median {med_slip:.4f}  max {max_slip:.4f}")
    return {"nr": nr, "a": a, "lam": lam, "Re": 2 * a * u / nu, "nu": nu, "U": u,
            "steps": steps, "spacing": spacing, "D_ibm": D_ibm, "D_tot": D_tot,
            "F_wall": F_wall, "F_drive": F_drive, "f_ctrl": f_ctrl,
            "D_hs": D_hs, "ratio_ibm": D_ibm / D_hs, "ratio_tot": D_tot / D_hs,
            "tot_over_ibm": D_tot / D_ibm, "slip_med": med_slip,
            "slip_max": max_slip, "U_far": U_far_mean,
            "U_far_over_U": U_far_mean / u}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("leg", choices=["weight", "sphere", "ladder"], nargs="?",
                   default="sphere")
    p.add_argument("--nr", type=int, default=20)
    p.add_argument("--a", type=float, default=4.0)
    p.add_argument("--u", type=float, default=1.0e-3)
    p.add_argument("--nu", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=0,
                   help="0 = 自动（5·R^2/ν 的管扩散时间，上限 40000）")
    p.add_argument("--spacing", type=float, default=1.0)
    p.add_argument("--sample", type=int, default=1000)
    p.add_argument("--legs", type=str, default="4,8",
                   help="ladder 腿的球半径列表（固定 λ=a/nr=0.2、Re、ν∝a）")
    args = p.parse_args()

    def auto_steps(nr: int, nu: float) -> int:
        return args.steps or min(40000, int(round(5.0 * nr * nr / nu)))

    if args.leg == "weight":
        leg_weight(nr=args.nr, nz=20 * args.nr, a=args.a)
    elif args.leg == "sphere":
        leg_sphere(args.nr, args.a, args.u, args.nu,
                   auto_steps(args.nr, args.nu), args.spacing,
                   sample=args.sample)
    else:
        # λ 与 Re 固定、球径加密：D/HS 随 1/a 的趋势 = IBM 界面误差的收敛判决
        rows = []
        for a in tuple(float(t) for t in args.legs.split(",")):
            nu = 0.1 * (a / 4.0)          # 保持 Re = 2aU/ν 不变
            nr = int(round(5 * a))
            rows.append(leg_sphere(nr, a, args.u, nu, auto_steps(nr, nu),
                                   args.spacing, sample=args.sample))
        print("\n== ladder summary (λ=0.2, Re fixed, ν∝a) ==")
        for r in rows:
            print(f"  a={r['a']:4.1f} nr={r['nr']:3d} ν={r['nu']:.2f} "
                  f"Re={r['Re']:.4f} steps={r['steps']:6d}  "
                  f"D_ibm/D_HS={r['ratio_ibm']:.4f}  "
                  f"D_tot/D_HS={r['ratio_tot']:.4f}  "
                  f"D_tot/D_ibm={r['tot_over_ibm']:.4f}  "
                  f"U_far/U={r['U_far_over_U']:+.5f}  "
                  f"slip med/max={r['slip_med']:.4f}/{r['slip_max']:.4f}")


if __name__ == "__main__":
    main()
