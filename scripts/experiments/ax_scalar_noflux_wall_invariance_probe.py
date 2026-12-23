"""ax 标量 **zeroGradient（无通量）壁面**是否守住输运不变量？（任务 #29 / 报告 §29）

起因 = 多物理场台账 `ax_strict_multiphysics_ledger.py` 的逐行残差剖面（strict、
600 步、TF0=873/TS0=700 两相对流换热）：

    T2 TS 输运不变量  绝对残差 = +5.878e-04，逐行（Σ_z r·(Δφ−dS)）
        0:+3.1e-08 1:+1.1e-07 2:+1.0e-07 8:+4.0e-07 14:+1.3e-06 15:+6.9e-07 16:+5.8e-04
        ⇒ **TS 的全部残差落在壁行 i=nr−1**，内点全在 1e-7…1e-6 带内。

而 `apply_scalar_BC`/`sync_scalar_g_at_boundary` 的 zeroGradient 分支会
**每步把壁格的 5 个粒子全部重写成 u=0 平衡态** `g_q = r_{nr-1}·w_q·S_{mirror}`
（`_flow.py::_reseed_scalar_face` 明确「Reseeds only fixedValue / zeroGradient faces」）。
fixedValue 那一支有合法水库（Dirichlet 边界本就可以进出热），**zeroGradient 没有**：
无通量壁的契约是「域内不变量恒定」。⇒ 本探针把它单独问清。

判据 = **无源**下的守恒，不需要解析终点（这才叫自基线门）：
  · 四面对称：轴 face0 / 壁 face1 = zeroGradient，z face2/3 = periodic；
  · `TF_dS = TS_dS = sp_dS = drho = 0`（换热/化学/辐射全不开）；
  · 三种初值剖面：`uniform`（既有门的弱判据：重播镜像恒等于自身 ⇒ 天然不动点）、
    `harmonic`（连续调和解 φ = A·ln r + B，径向通量恒 0 的离散对应）、
    `curved`（φ = A·(r/R)² + B，连续算子下 ∇²φ ≠ 0 ⇒ 场会变，但**总量必须不变**）。
  · 不变量两个口径同时读：
      I_pop = Σ_i Σ_q g_iq（分布层 = 真库存；重播直接改它）
      I_S   = Σ_i r_i φ_i（宏观层；壁行 φ 被镜像盖章，可能是化妆值）
    两者分离才能区分「壁行值被改写（化妆）」与「不变量被创造（真漏）」。

预期判决（写下来，跑完不许改口）：
  * uniform 腿恒 0（既有门覆盖，这里是活性自检）；
  * 若 curved/harmonic 腿 I_pop ≠ 0 ⇒ zeroGradient 重播是无通量壁的**不变量源**，
    登记为台账 A20，生产足迹 = 台账 T2 的 +5.88e-04。

**09-24 实测 = 假说否决**：三剖面 × TF/TS/物种 全部 ≤1e-05 相对 @200 步。逐行确实
有 1e+00…1e+01 量级的大数搬迁（壁行与内点成对），但在总量上望远镜相消。
⇒ 台账 T2 的 TS 13 % 比值另有其因 = A10 放大 + 壁行是「无固相幻影环带」
（该行 rhos=0 ⇒ 它的 Σr·φ 残差折成能量是 0 J）。撤回记录见报告 §29.6；
本探针作为门保留（`test_noflux_wall_preserves_scalar_invariant`）。

运行（repo 根，Windows 原生）：

    PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_scalar_noflux_wall_invariance_probe.py [steps]
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 17, 8
D_LU = 0.2                       # 显式 CFL 窗口内（阈值 0.25），排除增长型周期-2 模
PROFILES = {
    "uniform":  lambda rr: np.ones_like(rr),
    "harmonic": lambda rr: np.log(rr / rr.min()),
    "curved":   lambda rr: (rr / rr.max()) ** 2,
}


def _build(field: str, prof: str):
    """单场（TF / TS / 物种）+ 无源 + 无流动 + 无通量壁。"""
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isThermal=(field != "sp"), isChemical=(field == "sp"),
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1                                   # INCOMPRESSIBLE
    s.visco = 0.2
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.solid.fill(1.0 if field == "TS" else 0.0)
    s.set_fluid_Trange([0.0, 1000.0]); s.set_solid_Trange([0.0, 1000.0])
    if field == "sp":
        # 物种必须在 set_species_BC **之前**注册（否则 BC 循环没有物种可盖），
        # 也不能调 set_initial_temperature（该腿 isThermal=False ⇒ 无 TF_S 字段）。
        s.set_specie("A", False, 1.0)
        s.set_specie_diff("A", D_LU / 3.0)       # τ = 3D_lu+0.5 ⇒ ω<2
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        s.set_TS_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
        s.set_species_BC(f, BC.zeroGradient if f < 2 else BC.periodic)
    s.set_fluid_thermal_diff(D_LU)
    s.set_solid_thermal_diff(D_LU)

    nz = s.nz
    r = s.r_field.to_numpy().astype(np.float64)[:, None] * np.ones((1, nz))
    phi = PROFILES[prof](r)
    phi = 0.3 + 0.4 * (phi - phi.min()) / max(phi.max() - phi.min(), 1e-300)
    phi = phi.astype(np.float32)
    if field == "TF":
        s.set_initial_temperature(300.0)
        s.TF_S.from_numpy(phi)
    elif field == "TS":
        s.set_initial_temperature(300.0)
        s.TS_S.from_numpy(phi)
    else:
        s.sp_S[0].from_numpy(phi)
    s.init_simulation()
    return s


def _handles(s, field):
    """场句柄按分支取（字典字面量会提前求值 sp_*，TF 腿上就会 IndexError）。"""
    if field == "TF":
        return s.TF_g_comp, s.TF_S
    if field == "TS":
        return s.TS_g_comp, s.TS_S
    return s.sp_g_comp[0], s.sp_S[0]


def _invariants(s, field):
    """(I_pop, I_S)：分布层库存 与 宏观 Σ r·φ。"""
    r = (np.arange(s.nr, dtype=np.float64) + 0.5)[:, None] * np.ones((1, s.nz))
    gq, S = _handles(s, field)
    i_pop = float(sum(gq[q].to_numpy().astype(np.float64).sum() for q in range(5)))
    i_s = float((S.to_numpy().astype(np.float64) * r).sum())
    return i_pop, i_s


def _row_profile(s, field):
    gq, _ = _handles(s, field)
    g = sum(gq[q].to_numpy().astype(np.float64) for q in range(5))
    return g.sum(axis=1)


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f32)
    print(f"=== 无通量壁输运不变量探针：nr={NR}, nz={NZ}, d_lu={D_LU}, "
          f"{steps} 步，无源 ===")
    print(f"{'场':4s} {'剖面':9s} {'I_pop 相对':>12s} {'I_S 相对':>12s} "
          f"{'壁行/I_pop':>12s}  逐行 I_pop 变化（i=0,1,8,NR-2,NR-1）")
    bad = []
    for field in ("TF", "TS", "sp"):
        for prof in PROFILES:
            s = _build(field, prof)
            p0, s0 = _invariants(s, field)
            row0 = _row_profile(s, field)
            nr = s.nr
            for _ in range(steps):
                s.step()
            p1, s1 = _invariants(s, field)
            row1 = _row_profile(s, field)
            drow = row1 - row0
            rp = (p1 - p0) / max(abs(p0), 1e-300)
            rs = (s1 - s0) / max(abs(s0), 1e-300)
            rows = " ".join(f"{i}:{drow[i]:+.2e}" for i in
                            (0, 1, nr // 2, nr - 2, nr - 1))
            print(f"{field:4s} {prof:9s} {rp:+12.3e} {rs:+12.3e} "
                  f"{abs(drow[nr - 1]) / max(abs(p0), 1e-300):+12.3e}  {rows}")
            if prof != "uniform" and abs(rp) > 1e-5:
                bad.append((field, prof, rp))
    print("\n判决（界 = 1e-05，与门 `test_noflux_wall_preserves_scalar_invariant` 同数）：")
    if not bad:
        print("  全部腿的输运不变量相对漂移 ≤1e-05 ⇒ **无通量壁守住 Σr·φ**；"
              "A20（重播造不变量）否决。台账 T2 的 TS 比值另有其因（A10 + 幻影环带）。")
    for field, prof, rp in bad:
        print(f"  越界腿 {field}/{prof}: {rp:+.3e} ⇒ 需按逐行剖面重判是机制还是地板。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
