"""探针：ax 与 3D 热解实现在**分歧处**的量级（审计 §4 的 B2 / B3）。

`tests/core/test_ax_3d_reaction_rate_parity.py` 只钉「单反应、单反应物、`solid<1`」这条主路；
本脚本量的是它**没覆盖**的三条分歧路径，用来给修复排优先级：

* ``competition``（B3）：两个反应共享同一反应物、``k*dt`` 不小（0.5）时，
  3D 走竞争组联合解析积分 ``phi*(1-exp(-Σk dt))``，ax 逐支积分后由稀缺因子裁剪。
* ``solid``（B2）：``solid == 1`` 的纯固格——3D 照反应（``LBM3D/_evolution.py:565``），
  ax 在 ``is_bnd`` 里直接跳过（``LBM_ax/_chemical.py:508``）。纯固格里气相没有碰撞相，
  3D 写出的气相源实际被丢弃 ⇒ 质量不守恒。

用法（每个 case 独立进程，避免同进程多 Taichi runtime）：

    python scripts/experiments/ax_vs_3d_pyrolysis_divergence_probe.py --all
    python scripts/experiments/ax_vs_3d_pyrolysis_divergence_probe.py --case competition

判据：``competition`` 打印两格式总消耗分数与比值（理想 1.0）；``solid`` 打印两格式分数
（对齐后都应为 0）。脚本只读数、不改行为，退出码恒 0（除非 case 名非法）。
"""
import argparse
import subprocess
import sys

import numpy as np
import taichi as ti

from LBM.util.flag import STREAMING_MODEL

CP_S = 1800.0
DT = 1.0e-2          # 大 dt 才有 k*dt ~ 0.5，把竞争支路的二阶差放大到可读
T_RXN = 900.0
WOOD0 = 0.5

# 两个共享 wood 的反应：k(900 K) = A*exp(-Ea/(R*900)) ≈ 100 /s ⇒ k*dt ≈ 1.0
R1 = dict(A=3.90e10, Ea=148000.0, b=0.0, Tmin=0.0, deltaH=80000.0)
R2 = dict(A=3.90e10, Ea=148000.0, b=0.0, Tmin=0.0, deltaH=40000.0)


@ti.kernel
def _probe_3d(lbm: ti.template()):
    for i in ti.grouped(lbm.rho):
        lbm.reactions.update_dS(i)


@ti.kernel
def _probe_ax(lbm: ti.template()):
    for i, j in ti.ndrange(lbm.nr, lbm.nz):
        lbm.reactions.update_dS(i, j)


def _build_3d(solid_fill=0.5):
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(
        X=0.006, Y=0.006, Z=0.006, dx=1.0e-3, dt=DT,
        isThermal=True, isChemical=True, isPoro=True,
    )
    s.visco[None] = 0.01
    s.set_specie("wood", Fix=True, molemass=1.0)
    s.set_specie("tar", Fix=False, molemass=1.0)
    s.set_specie("syngas", Fix=False, molemass=1.0)
    s.set_solid_capacity(CP_S)
    s.add_reaction("wood => tar", **R1)
    s.add_reaction("wood => syngas", **R2)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.solid.fill(solid_fill)
    s.rho.fill(1.0)
    s.TS.S.fill((T_RXN - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((T_RXN - s.TF.v_ref) / s.TF.v_scale)
    names = list(s.specieName)
    s.species[names.index("wood")].S.fill(WOOD0)
    return s, names


def _build_ax(solid_fill=0.0):
    from LBM.LBM_ax import LBM2DAxialSolver as Solver

    s = Solver(
        Lx=6.0, Ly=8.0, nz=8, dx=1.0, dt=DT,
        isThermal=True, isChemical=True, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_specie("wood", FIX=True)
    s.set_specie("tar", FIX=False)
    s.set_specie("syngas", FIX=False)
    s.set_solid_capacity(CP_S)
    s.reactions.add_reaction("wood => tar", **R1)
    s.reactions.add_reaction("wood => syngas", **R2)
    s.solid.fill(solid_fill)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_solid_Trange([300.0, 2300.0])
    s.set_fluid_Trange([300.0, 2300.0])
    s.TS_S.fill((T_RXN - s.TS_v_ref) / s.TS_v_scale)
    s.TF_S.fill((T_RXN - s.TF_v_ref) / s.TF_v_scale)
    s.sp_FIX_S[0].fill(WOOD0)
    s.sp_S[0].fill(0.0)
    s.sp_S[1].fill(0.0)
    return s


def _f3(s, names):
    wood = np.asarray(s.species[names.index("wood")].S.to_numpy())
    dw = np.asarray(s.species[names.index("wood")].dS.to_numpy())
    return float(-dw[2, 2, 2] / max(float(wood[2, 2, 2]), 1e-30))


def _f_ax(s):
    wood = np.asarray(s.sp_FIX_S[0].to_numpy())
    dw = np.asarray(s.sp_FIX_dS[0].to_numpy())
    return float(-dw[2, 3] / max(float(wood[2, 3]), 1e-30))


def case_competition():
    s3, names = _build_3d()
    _probe_3d(s3)
    f3 = _f3(s3, names)
    ax = _build_ax()
    _probe_ax(ax)
    fax = _f_ax(ax)
    print("competition  (solid=0.5, two reactions, k*dt~1):")
    print(f"  fraction 3D={f3:.6f} ax={fax:.6f}  ratio ax/3D={fax / max(f3, 1e-30):.4f}")


def case_solid():
    s3, names = _build_3d(solid_fill=1.0)
    _probe_3d(s3)
    f3 = _f3(s3, names)
    ax = _build_ax(solid_fill=1.0)
    _probe_ax(ax)
    fax = _f_ax(ax)
    print("solid==1 (pure solid cell):")
    print(f"  fraction 3D={f3:.6e} ax={fax:.6e}  (parity 要求两列同为 0)")


CASES = {"competition": case_competition, "solid": case_solid}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    if args.all:
        for name in CASES:
            print(f"== {name} ==", flush=True)
            subprocess.run([sys.executable, __file__, "--case", name], check=False)
        return 0
    if not args.case:
        ap.error("give --case <name> or --all")
    ti.init(arch=ti.cpu)
    CASES[args.case]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
