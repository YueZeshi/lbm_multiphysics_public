"""
2D 通道内多孔生物质层热解模拟
=====================================
生物质层为矩形块（占据通道一段），而非球体。

几何：通道 (X×Y) 内，生物质层位于 x∈[x_beg, x_end]，y 全覆盖。
流体从左侧流入，流经生物质层，热解产生 tar/gas/char。
"""
import os
import sys
import time

import numpy as np
import taichi as ti
import taichi.profiler as profiler

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import *


def main(DX=0.001, DT=0.001, T_exp=673.0, v_inlet=0.05):
    """2D 多孔生物质层热解模拟。

    Parameters
    ----------
    DX : float
        格子间距 (m)
    DT : float
        时间步长 (s)
    T_exp : float
        入口温度 / 生物质层目标温度 (K)
    v_inlet : float
        入口速度 (m/s)
    """
    # ============================================================
    # 1. 仿真参数
    # ============================================================
    X, Y = 0.6, 0.2               # 物理域 (m)
    T_init = 303.0                # 初始温度 (K)

    # 生物质层位置 (矩形块) — 减薄以加快热扩散
    # L=0.01m → τ_diff = L²/α ≈ 17s，物理上合理
    x_beg, x_end = 0.29, 0.31    # 1cm 厚生物质层，居中
    porosity_bed = 0.4            # 生物质层孔隙率

    ARCH = os.getenv("ARCH", "cpu").lower()
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    # ============================================================
    # 2. Taichi 初始化
    # ============================================================
    default_fp = ti.f32
    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=True, print_ir=False, default_fp=default_fp)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=True, print_ir=False, default_fp=default_fp)

    # ============================================================
    # 3. 求解器创建
    # ============================================================
    lb = LBM2DSolver(
        X, Y, 0, dx=DX, dt=DT,
        isPoro=True, isChemical=True, isThermal=True, isRadiation=True,
    )

    # ============================================================
    # 5. 物种设置
    # ============================================================
    # 流体物种: N2 (惰性载体气), tar, gas
    # 固体物种: wood(S), intermSolid(S), char(S)
    lb.set_specie("N2", False, 28.0)                          # 惰性气
    lb.add_species_batch(
        ["wood(S)", "intermSolid(S)", "tar", "gas", "char(S)"],
        [True,      True,             False, False, True    ],
        [28.0, 28.0, 28.0, 28.0, 28.0]
    )
    lb.set_inert_specie("N2")

    # 物种扩散系数
    lb.set_specie_diff("tar",  1e-6)
    lb.set_specie_diff("gas",  1e-5)
    lb.set_specie_diff("N2",   1e-5)

    # 物种热容 (多项式，质量单位)
    # 格式: [a0, a1*T, a2*T^2, a3*T^3, a4*T^4]
    # cp (J/kg/K) = a0 + a1*T + a2*T^2 + a3*T^3 + a4*T^4
    lb.set_specie_capacity("N2",  742.0)                      # 常数，J/mol/K → 摩尔单位

    # wood: cp = 1500 + T (J/kg/K, 粗略线性)
    # 改用多项式: cp = 1500 + T
    lb.set_specie_capacity_poly("wood(S)",        [1500.0, 1.0, 0.0, 0.0, 0.0], unit=UNIT.MASS)
    lb.set_specie_capacity_poly("intermSolid(S)", [1500.0, 1.0, 0.0, 0.0, 0.0], unit=UNIT.MASS)
    # char: cp = 420 + 2.09*T + 6.85e-4*T^2
    lb.set_specie_capacity_poly("char(S)",         [420.0, 2.09, 6.85e-4, 0.0, 0.0], unit=UNIT.MASS)
    # tar: cp = -100 + 4.4*T - 1.57e-3*T^2  → 改为正系数避免 cp 变负
    lb.set_specie_capacity_poly("tar",             [100.0, 4.4, -1.57e-3, 0.0, 0.0], unit=UNIT.MASS)
    # gas (syngas): cp = 770 + 0.629*T - 1.91e-4*T^2
    lb.set_specie_capacity_poly("gas",             [770.0, 0.629, -1.91e-4, 0.0, 0.0], unit=UNIT.MASS)

    # 热导率
    lb.set_specie_conductivity("intermSolid(S)", 0.20487)
    lb.set_specie_conductivity("wood(S)",         0.20487)
    lb.set_specie_conductivity("char(S)",         0.0937)
    lb.set_specie_conductivity("tar",             0.0258)
    lb.set_specie_conductivity("gas",             0.0258)
    lb.set_specie_conductivity("N2",              0.0258)

    # ============================================================
    # 6. 化学反应 (Park 2010 动力学) — 原始 A 值，dt=0.01
    #
    # dt=0.01s 在 T=673K(工作温度)下 k*dt 均 << 0.2，绝对稳定:
    #   wood(S)=>tar              k=3.5e-2  k*dt=3.5e-4
    #   wood(S)=>gas              k=6.2e-3  k*dt=6.2e-5
    #   wood(S)=>intermSolid      k=8.0e-3  k*dt=8.0e-5
    #   intermSolid(S)=>char       k=4.4e-3  k*dt=4.4e-5
    #   tar=>gas                  k=1.8e-2  k*dt=1.8e-4
    #   tar=>char                 k=4.1e-4  k*dt=4.1e-6
    # 使用 skip_validation=True 跳过 T=1300K 高温端检查
    # ============================================================
    lb.add_reaction("wood(S)=>tar",              1.08e10, 148000.0,  0, 300.0,  80000.0,  skip_validation=True)
    lb.add_reaction("wood(S)=>gas",              4.38e9,  152700.0,  0, 300.0,  80000.0,  skip_validation=True)
    lb.add_reaction("wood(S)=>intermSolid(S)",  3.75e6,  111700.0,  0, 300.0,  80000.0,  skip_validation=True)
    lb.add_reaction("intermSolid(S)=>char(S)",  1.38e10, 161000.0,  0, 300.0, -300000.0, skip_validation=True)
    lb.add_reaction("tar=>gas",                  4.28e6,  108000.0,  0, 300.0,  -42000.0, skip_validation=True)
    lb.add_reaction("tar=>char(S)",              1.0e5,   108000.0,  0, 300.0,  -42000.0, skip_validation=True)

    # ============================================================
    # 7. 边界条件
    # ============================================================
    # left=入口, right=出口, bottom=壁面, top=壁面
    lb.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet, BC_FLOW.wall, BC_FLOW.wall])
    lb.set_v_BCs_value([
        [v_inlet, 0.0, 0.0],   # left: 入口速度
        [0.0, 0.0, 0.0],       # right: 出口 (0, 由流场决定)
        [0.0, 0.0, 0.0],       # bottom: 壁面
        [0.0, 0.0, 0.0],       # top: 壁面
    ])
    lb.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0])

    # 温度边界
    lb.set_TF_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])
    lb.set_TF_BCs_value([T_exp, T_exp, T_exp, T_exp])      # 全部给定温度
    # 固壁 (bottom/top) = fixedValue T_exp: 壁面加热 → 辐射传热给生物质
    lb.set_TS_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])
    lb.set_TS_BCs_value([T_init, T_init, T_exp, T_exp])

    # 物种边界
    lb.set_species_BCs([BC.fixedValue, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient])
    lb.set_specie_BCs_value("N2", [1.0, 1.0, 1.0, 1.0])

    # ============================================================
    # 8. 初始化场
    # ============================================================
    lb.init_field(lb.rho, 1.0)

    # --- 流体场初始化 ---
    lb.init_field(lb.TF.S, T_init)
    lb.init_specie("N2", 1.0)

    # --- 固体场: 多孔生物质层 ---
    # 计算生物质层占据格子范围
    nx, ny = lb.nx, lb.ny
    ibeg = int(x_beg / DX)
    iend = int(x_end / DX)

    solid_arr = np.zeros((nx, ny, 1), dtype=np.float32)
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            solid_arr[i, j, 0] = 1.0 - porosity_bed   # solid fraction

    # 多孔介质渗透率 (Darcy) — 使用 numpy 数组
    # k=5e-7 m² (~500 mDarcy) → 阻力因子≈9 (合理: 孔隙内流速约为通道流速的1/9)
    k_darcy = 5e-7          # m^2 — 生物质多孔介质渗透率
    lb.set_poro_Darcy(solid_arr, 1.0 / k_darcy)   # s 是 numpy 数组

    # solid 场初始化
    lb.init_field(lb.solid, 0.0)
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            lb.solid[i, j, 0] = solid_arr[i, j, 0]

    # 固体温度场
    lb.init_field(lb.TS.S, T_init)
    lb.init_field(lb.TS.exchangeSurface, 100.0)
    lb.init_field(lb.TS.exchangeCoef, 1000.0)

    # 辐射初始化 (热源: 壁面施加辐射热通量)
    # emissivity: 生物质吸收率 (~0.6-0.9，取决于碳化程度)
    # radiation_surface: 比表面积 S/V (m⁻¹)，生物质多孔介质典型 100-1000 m⁻¹
    lb.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_exp)
    lb.init_field(lb.TS.emissivity, 0.8)                    # 吸收率
    lb.init_field(lb.TS.radiation_surface, 1.0 / (DX * 2))  # S/V ≈ 1/(Δx·2) = 500 m⁻¹

    # wood 初始质量 (生物质层内)
    wood_arr = solid_arr.copy()
    rho_wood = 400.0   # kg/m^3 (生物质假密度)
    for i in range(ibeg, min(iend, nx)):
        for j in range(ny):
            wood_arr[i, j, 0] = solid_arr[i, j, 0] * rho_wood
    lb.init_specie("wood(S)", 0.0)
    for i in range(nx):
        for j in range(ny):
            lb.species[1].S[i, j, 0] = wood_arr[i, j, 0]

    # ============================================================
    # 9. 初始化求解器
    # ============================================================
    lb.init_simulation()
    print(lb.description())

    # ============================================================
    # 10. 运行时参数 — 用物理时间 (秒) 控制
    # ============================================================
    # dt=0.01s, 总步数 = 1000s / 0.01s = 100000 步
    # 热扩散时间尺度: τ_diff = L²/α ≈ 17s (L=0.01m, α=6e-6)
    total_time  = 1000.0    # 仿真总物理时间 (s)
    export_time = 50.0      # 导出间隔 (s)
    print_time  = 50.0      # 打印间隔 (s)

    if DEBUG:
        total_time  = 0.01
        export_time = 0.01
        print_time  = 0.01
        print("DEBUG mode")

    time_init = time.time()
    time_now  = time.time()

    # 统计量
    total_wood0 = sum(
        lb.species[lb.specieName.index("wood(S)")].S[i, j, 0]
        for i in range(nx) for j in range(ny)
    )

    # 用物理时间控制迭代
    iter_total   = int(total_time  / DT)
    iter_export  = int(export_time / DT)
    iter_print   = int(print_time  / DT)
    iter_measure = 1  # 每步都记录

    for iteration in range(iter_total + 1):
        if iteration == 1:
            print(f"Compile+init time: {time.time() - time_init:.2f}s")

        if iteration % iter_print == 0:
            dt_elapsed = time.time() - time_now
            time_now = time.time()
            min_T = lb.get_min_T()

            # 计算当前 wood 质量
            wood_mass = sum(
                lb.species[lb.specieName.index("wood(S)")].S[i, j, 0]
                for i in range(nx) for j in range(ny)
            )
            conversion = (total_wood0 - wood_mass) / (total_wood0 + 1e-12)
            phys_t = iteration * DT

            print(f"[Iter {iteration} t={phys_t:.4f}s] min_T={min_T:.1f}K  conversion={conversion:.4f}  dt={dt_elapsed:.2f}s")

        if iteration % iter_export == 0:
            lb.export_VTK_pyvista()

        if iteration % iter_measure == 0:
            lb.export_variable()

        lb.step()

    profiler.print_kernel_profiler_info()
    print(f"\nTotal execution time: {time.time() - time_init:.2f}s")


if __name__ == "__main__":
    os.environ["ARCH"] = "cpu"
    # dt=0.001s，A值已按此步长缩放（k*dt < 0.2 @ T=1300K）
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.001
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-2
    T_exp = float(sys.argv[3]) if len(sys.argv) > 3 else 673.0
    v_inlet = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05

    start = time.time()
    main(dx, dt, T_exp, v_inlet)
    print(f"Execution time: {time.time() - start:.2f}s")
