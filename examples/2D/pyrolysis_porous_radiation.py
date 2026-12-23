"""
2D 多孔生物质层热解模拟 — 多孔介质 + 热化学 + 辐射
=====================================================
几何：通道 (X×Y) 内，生物质层位于 x∈[x_beg, x_end]，y 全覆盖。
流体从左侧流入，流经生物质层，热解产生 tar/gas/char。

物理模块：
  - 多孔介质 (Darcy 阻力)
  - 热化学 (Park 2010 六步动力学)
  - LTNE 换热 (固-流局部非平衡)
  - 表面辐射 (Stefan-Boltzmann, TS-only)

关键约束：
  - 必须使用 f64（辐射 dS ~1e-8 归一化，f32 丢失 80-90%）
  - init_simulation() 必须在 species/solid/TS/TF 填充之后调用

用法:
  python pyrolysis_porous_radiation.py                    # 默认参数
  python pyrolysis_porous_radiation.py 0.001 0.01 673     # DX, DT, T_exp
  DEBUG=true python pyrolysis_porous_radiation.py         # 快速验证 (20步)
"""

import os
import sys
import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import *


def main(DX=0.001, DT=0.01, T_exp=673.0, v_inlet=0.05):
    """2D 多孔生物质层热解模拟（含辐射）。

    Parameters
    ----------
    DX : float
        格子间距 (m)
    DT : float
        时间步长 (s)
    T_exp : float
        壁面目标温度 (K)
    v_inlet : float
        入口速度 (m/s)
    """
    # ============================================================
    # 1. 仿真参数
    # ============================================================
    X, Y = 0.6, 0.2  # 物理域 (m)
    T_init = 303.0  # 初始温度 (K)

    # 生物质层位置 (矩形块)
    x_beg, x_end = 0.29, 0.31  # 2cm 厚生物质层，居中
    porosity_bed = 0.4  # 生物质层孔隙率

    ARCH = os.getenv("ARCH", "cpu").lower()
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    # ============================================================
    # 2. Taichi 初始化 — f64 必须（辐射源项 ~1e-8）
    # ============================================================
    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=True, print_ir=False, default_fp=ti.f64)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=True, print_ir=False, default_fp=ti.f64)

    # ============================================================
    # 3. 求解器创建
    # ============================================================
    lb = LBM2DSolver(
        X,
        Y,
        0,
        dx=DX,
        dt=DT,
        isPoro=True,
        isChemical=True,
        isThermal=True,
        isRadiation=True,
    )

    # ============================================================
    # 4. 物性模型
    # ============================================================
    lb.source_term_model = SOURCE_TERM.MICRO
    lb.force_term_model = ForceModel.GUO
    lb.EOS = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    lb.set_viscosity_mixture()
    lb.set_fluid_thermal_diff_derived()
    lb.set_solid_thermal_diff_derived()

    # ============================================================
    # 5. 物种设置
    # ============================================================
    # 流体物种: N2 (惰性载体气), tar, gas
    # 固体物种: wood(S), intermSolid(S), char(S)
    lb.set_specie("N2", False, 28.0)
    lb.add_species_batch(
        ["wood(S)", "intermSolid(S)", "tar", "gas", "char(S)"],
        [True, True, False, False, True],
        [144.0, 144.0, 144.0, 144.0, 144.0],
    )
    lb.set_inert_specie("N2")

    # 物种扩散系数
    lb.set_specie_diff("tar", 1e-6)
    lb.set_specie_diff("gas", 1e-5)
    lb.set_specie_diff("N2", 1e-5)

    # 物种热容 (J/kg/K)
    lb.set_specie_capacity("N2", 742.0)
    lb.set_specie_capacity_poly("wood(S)", [1500.0, 1.0, 0.0, 0.0, 0.0], unit=UNIT.MASS)
    lb.set_specie_capacity_poly("intermSolid(S)", [1500.0, 1.0, 0.0, 0.0, 0.0], unit=UNIT.MASS)
    lb.set_specie_capacity_poly("char(S)", [420.0, 2.09, 6.85e-4, 0.0, 0.0], unit=UNIT.MASS)
    lb.set_specie_capacity_poly("tar", [100.0, 4.4, -1.57e-3, 0.0, 0.0], unit=UNIT.MASS)
    lb.set_specie_capacity_poly("gas", [770.0, 0.629, -1.91e-4, 0.0, 0.0], unit=UNIT.MASS)

    # 热导率 (W/m/K)
    lb.set_specie_conductivity("wood(S)", 0.20487)
    lb.set_specie_conductivity("intermSolid(S)", 0.20487)
    lb.set_specie_conductivity("char(S)", 0.0937)
    lb.set_specie_conductivity("tar", 0.0258)
    lb.set_specie_conductivity("gas", 0.0258)
    lb.set_specie_conductivity("N2", 0.0258)

    # ============================================================
    # 6. 化学反应 (Park 2010 动力学)
    # ============================================================
    lb.add_reaction("wood(S)=>tar", 1.08e10, 148000.0, 0, 300.0, 80000.0)
    lb.add_reaction("wood(S)=>gas", 4.38e9, 152700.0, 0, 300.0, 80000.0)
    lb.add_reaction("wood(S)=>intermSolid(S)", 3.75e6, 111700.0, 0, 300.0, 80000.0)
    lb.add_reaction("intermSolid(S)=>char(S)", 1.38e10, 161000.0, 0, 300.0, -300000.0)
    lb.add_reaction("tar=>gas", 4.28e6, 108000.0, 0, 300.0, -42000.0)
    lb.add_reaction("tar=>char(S)", 1.0e5, 108000.0, 0, 300.0, -42000.0)

    # ============================================================
    # 7. 边界条件
    # ============================================================
    # left=入口, right=出口, bottom=壁面, top=壁面
    lb.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet, BC_FLOW.wall, BC_FLOW.wall])
    lb.set_v_BCs_value(
        [
            [v_inlet, 0.0, 0.0],  # left: 入口速度
            [0.0, 0.0, 0.0],  # right: 出口
            [0.0, 0.0, 0.0],  # bottom: 壁面
            [0.0, 0.0, 0.0],  # top: 壁面
        ]
    )
    lb.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0])

    # 温度边界
    lb.set_TF_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])
    lb.set_TF_BCs_value([T_exp, T_exp, T_exp, T_exp])
    lb.set_TS_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])
    lb.set_TS_BCs_value([T_init, T_init, T_exp, T_exp])

    # 物种边界
    lb.set_species_BCs([BC.fixedValue, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient])
    lb.set_specie_BCs_value("N2", [1.0, 1.0, 1.0, 1.0])

    # ============================================================
    # 8. 初始化场（顺序关键！species/solid/TS/TF → init_simulation）
    # ============================================================
    lb.init_field(lb.rho, 1.0)
    lb.init_field(lb.TF.S, T_init)
    lb.init_specie("N2", 1.0)

    # --- 多孔生物质层 ---
    nx, ny = lb.nx, lb.ny
    ibeg = int(x_beg / DX)
    iend = int(x_end / DX)

    solid_arr = np.zeros((nx, ny, 1), dtype=np.float64)
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            solid_arr[i, j, 0] = 1.0 - porosity_bed

    # Darcy 渗透率
    k_darcy = 5e-7  # m² (~500 mDarcy)
    lb.set_poro_Darcy(solid_arr, 1.0 / k_darcy)

    # solid 场
    lb.init_field(lb.solid, 0.0)
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            lb.solid[i, j, 0] = solid_arr[i, j, 0]

    # 固体温度 + LTNE 换热参数
    lb.init_field(lb.TS.S, T_init)
    lb.init_field(lb.TS.exchangeSurface, 100.0)  # 比表面积 (m⁻¹)
    lb.init_field(lb.TS.exchangeCoef, 1000.0)  # 换热系数 (W/m²/K)

    # 辐射初始化 (TS-only, Stefan-Boltzmann)
    lb.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_exp)
    lb.init_field(lb.TS.emissivity, 0.8)  # 生物质吸收率
    lb.init_field(lb.TS.radiation_surface, 1.0 / (DX * 2))  # S/V ≈ 500 m⁻¹

    # wood 初始质量 (kg/m³ 假密度)
    rho_wood = 400.0
    lb.init_specie("wood(S)", 0.0)
    idx_wood = lb.specieName.index("wood(S)")
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            lb.species[idx_wood].S[i, j, 0] = rho_wood * solid_arr[i, j, 0]

    # ============================================================
    # 9. 初始化求解器（必须在所有场填充之后！）
    # ============================================================
    lb.init_simulation()
    print(lb.description())

    # ============================================================
    # 10. 仿真循环
    # ============================================================
    total_time = 1000.0  # 总物理时间 (s)
    export_time = 50.0  # VTK 导出间隔 (s)
    print_time = 50.0  # 打印间隔 (s)

    if DEBUG:
        total_time = 0.2
        export_time = 0.1
        print_time = 0.1
        print("[DEBUG MODE]")

    time_init = time.time()
    time_now = time.time()

    # 初始 wood 总质量
    total_wood0 = sum(lb.species[idx_wood].S[i, j, 0] for i in range(nx) for j in range(ny))

    iter_total = int(total_time / DT)
    iter_export = int(export_time / DT)
    iter_print = int(print_time / DT)

    print(f"\n总步数={iter_total}, 导出间隔={iter_export}, 打印间隔={iter_print}")
    print(f"生物质层: x∈[{ibeg},{iend}) 共{iend - ibeg}格, 孔隙率={porosity_bed}")
    print(f"壁面温度: {T_exp}K, 入口速度: {v_inlet} m/s")
    print(f"辐射模型: SURFACE_UNIFORM, emissivity=0.8, Tamb={T_exp}K\n")

    for iteration in range(iter_total + 1):
        if iteration == 1:
            print(f"  [JIT 编译耗时: {time.time() - time_init:.1f}s]")

        if iteration % iter_print == 0:
            dt_elapsed = time.time() - time_now
            time_now = time.time()
            min_T = lb.get_min_T()
            max_v = lb.get_max_v()

            # 当前 wood 质量 → 转化率
            wood_mass = sum(lb.species[idx_wood].S[i, j, 0] for i in range(nx) for j in range(ny))
            conversion = (total_wood0 - wood_mass) / (total_wood0 + 1e-12)
            phys_t = iteration * DT

            print(
                f"t={phys_t:7.1f}s  max_v={max_v:.5f}  min_T={min_T:.1f}K  "
                f"conversion={conversion:.4f}  [elapsed={dt_elapsed:.1f}s]"
            )

            if max_v > 1.0:
                print("  ⚠️  发散检测，跳出")
                break

        if iteration % iter_export == 0:
            lb.export_VTK_pyvista()

        lb.step()

    print(f"\n仿真完成: {time.time() - time_init:.1f}s")


if __name__ == "__main__":
    os.environ["ARCH"] = "cpu"
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.001
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    T_exp = float(sys.argv[3]) if len(sys.argv) > 3 else 673.0
    v_inlet = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05

    start = time.time()
    main(dx, dt, T_exp, v_inlet)
    print(f"总耗时: {time.time() - start:.1f}s")
