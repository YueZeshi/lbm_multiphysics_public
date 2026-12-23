"""
单层生物质 2D 集总慢速热解
==============================
几何：矩形通道，生物质层居中占据 x∈[x_beg, x_end]，y 全覆盖（薄层近似）。
边界：四壁均为固定温度（支持线性升温、阶跃、常速率等时间曲线）。
流场：左侧入口，右侧出口。
化学反应：Park 2010 方案 (wood → tar / gas / char + 二次反应)

温度曲线用法示例：
  # 线性升温：5 K/min，上限 773K
  lb.set_TS_temperature_profile(face=2, profile=TEMPERATURE_PROFILE.LINEAR_RAMP,
                                 T_start=303.0, T_end=773.0, rate=5.0/60.0)
  # 阶跃：10s 后跳至目标温度
  lb.set_TF_temperature_profile(face=2, profile=TEMPERATURE_PROFILE.STEP,
                                T_start=303.0, T_end=773.0, t_step=10.0)

使用方法:
  python pyrolysis_biomass_layer.py                    # 默认参数
  python pyrolysis_biomass_layer.py 0.001 0.001 773   # 指定 DX, DT, T_exp
"""

import os
import sys
import time

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import *

# ─────────────────────────────────────────────
# 仿真参数（默认）
# ─────────────────────────────────────────────
DX_DEFAULT        = 0.001    # m / 格
DT_DEFAULT        = 1e-3     # s / 步
DOMAIN_X          = 0.6      # m — 通道长度
DOMAIN_Y          = 0.02    # m — 通道高度（薄层：2cm，缩短热扩散时间）
T_INIT            = 303.0    # K — 初始温度
T_EXP             = 773.0    # K — 目标温度（实验工况温度）
HEATING_RATE      = 5.0      # K/min — 默认线性升温速率
V_INLET           = 0.01     # m/s — 入口速度

# 生物质层
BIOMASS_X_BEG     = 0.29     # m — 生物质层左边界
BIOMASS_X_END     = 0.31     # m — 生物质层右边界（2cm 厚）
POROSITY_BED      = 0.4      # 生物质层孔隙率

# 物理时间
TOTAL_TIME        = 300.0    # s — 总仿真时间
EXPORT_INTERVAL   = 10.0     # s — VTK 导出间隔
PRINT_INTERVAL    = 10.0     # s — 打印间隔


def main(DX=DX_DEFAULT, DT=DT_DEFAULT, T_exp=T_EXP,
         heating_rate=HEATING_RATE, v_inlet=V_INLET,
         total_time=TOTAL_TIME):
    """运行单层生物质 2D 热解仿真。"""

    ARCH = os.getenv("ARCH", "cpu").lower()
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"

    # ── 1. Taichi 初始化 ──────────────────────
    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=not DEBUG, print_ir=False, default_fp=ti.f32)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=not DEBUG, print_ir=False, default_fp=ti.f32)

    # ── 2. 求解器创建 ─────────────────────────
    lb = LBM2DSolver(
        DOMAIN_X, DOMAIN_Y, 0,
        dx=DX, dt=DT,
        isPoro=True, isChemical=True, isThermal=True, isRadiation=False,
    )

    # ── 3. 物性 ────────────────────────────────
    lb.source_term_model = SOURCE_TERM.MICRO
    lb.force_term_model  = ForceModel.GUO
    lb.EOS               = FLUID_STATE_EQUATION.COMPRESSIBLE
    lb.set_viscosity_mixture()
    lb.set_fluid_thermal_diff_derived()
    lb.set_solid_thermal_diff_derived()

    # ── 4. 物种设置 ────────────────────────────
    SPECIES_NAMES  = ["N2", "wood(S)", "intermSolid(S)", "tar", "gas", "char(S)"]
    SPECIES_FIX    = [False, True,        True,             False, False, True    ]
    SPECIES_MASS   = [28.0,  144.0,   144.0,            144.0, 144.0, 144.0  ]
    SPEICES_COND   = {
        "N2": 0.0258, "tar": 0.0258, "gas": 0.0258,
        "wood(S)": 0.20487, "intermSolid(S)": 0.20487, "char(S)": 0.0937,
    }
    SPEICES_CAP    = {
        "N2": 742.0, "tar": 3620.0, "gas": 1270.0,
        "wood(S)": 2300.0, "intermSolid(S)": 2300.0, "char(S)": 2530.0,
    }

    lb.set_specie(SPECIES_NAMES[0], SPECIES_FIX[0], SPECIES_MASS[0])
    lb.add_species_batch(SPECIES_NAMES[1:], SPECIES_FIX[1:], SPECIES_MASS[1:])
    for name, cap in SPEICES_CAP.items():
        lb.set_specie_capacity(name, cap)
    for name, cond in SPEICES_COND.items():
        lb.set_specie_conductivity(name, cond)
    lb.set_specie_diff("tar",  1e-6)
    lb.set_specie_diff("gas",  1e-5)
    lb.set_specie_diff("N2",   1e-5)

    # ── 5. 化学反应 (Park 2010) ───────────────
    lb.add_reaction("wood(S)=>tar",            1.08e10, 148000.0,  0, 300.0,  80000.0)
    lb.add_reaction("wood(S)=>gas",            4.38e9,  152700.0,  0, 300.0,  80000.0)
    lb.add_reaction("wood(S)=>intermSolid(S)", 3.75e6,  111700.0,  0, 300.0,  80000.0)
    lb.add_reaction("intermSolid(S)=>char(S)", 1.38e10, 161000.0,  0, 300.0, -300000.0)
    lb.add_reaction("tar=>gas",                4.28e6,  108000.0,  0, 300.0,  -42000.0)
    lb.add_reaction("tar=>char(S)",             1.0e5,   108000.0,  0, 300.0,  -42000.0)

    # ── 6. 边界条件 ────────────────────────────
    # left=入口, right=出口, bottom=壁面, top=壁面
    lb.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet_convective, BC_FLOW.wall, BC_FLOW.wall])
    lb.set_v_BCs_value([
        [v_inlet, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
    lb.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0])

    # 温度边界：所有壁面多段线性升温（默认使用 LINEAR_RAMP）
    # 段格式: (t_end [s], T [K])，t=0 时温度 = segments[0][1]
    WALL_SEGMENTS = [
        (300,   T_INIT),         # 0→300s: 等温干燥期 (303K)
        (1800,  573.0),         # 300→1800s: 线性升温至 573K (~16.3 K/min)
        (2400,  573.0),         # 1800→2400s: 保温热解期
        (3600,  T_exp),         # 2400→3600s: 线性升温至目标温度
    ]
    for face in [2, 3]:  # bottom, top walls
        lb.set_TS_temperature_profile_segments(face=face, segments=WALL_SEGMENTS)
        lb.set_TF_temperature_profile_segments(face=face, segments=WALL_SEGMENTS)
    # 入口/出口：保持初始温度
    for face in [0, 1]:
        lb.set_TF_temperature_profile(
            face=face,
            profile=TEMPERATURE_PROFILE.FIXED,
            T_start=T_INIT,
        )
        lb.set_TS_temperature_profile(
            face=face,
            profile=TEMPERATURE_PROFILE.FIXED,
            T_start=T_INIT,
        )
    lb.set_TF_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])
    lb.set_TS_BCs([BC.fixedValue, BC.zeroGradient, BC.fixedValue, BC.fixedValue])

    # 物种边界
    lb.set_species_BCs([BC.fixedValue, BC.zeroGradient, BC.zeroGradient, BC.zeroGradient])
    lb.set_specie_BCs_value("N2", [1.0, 1.0, 1.0, 1.0])

    # ── 7. 初始化场 ────────────────────────────
    lb.init_field(lb.rho, 1.0)
    lb.init_field(lb.TF.S, T_INIT)
    lb.init_field(lb.TS.S, T_INIT)
    lb.init_field(lb.TS.exchangeSurface, 100.0)
    lb.init_field(lb.TS.exchangeCoef, 1000.0)
    lb.init_specie("N2", 1.0)

    # 生物质层（矩形块）
    nx, ny = lb.nx, lb.ny
    biomass_ncells_x = max(2, int((BIOMASS_X_END - BIOMASS_X_BEG) / DX))

    ibeg = int(BIOMASS_X_BEG / DX)
    iend = ibeg + biomass_ncells_x
    ibeg = max(0, min(ibeg, nx - 1))
    iend = max(0, min(iend, nx))

    solid_arr = np.zeros((nx, ny, 1), dtype=np.float32)
    for i in range(ibeg, iend):
        for j in range(ny):
            solid_arr[i, j, 0] = 1.0 - POROSITY_BED

    # 孔隙率 / Darcy 渗透率
    lb.set_poro_Darcy(solid_arr, 1.0 / 5e-7)  # K=5e-7 m²

    lb.init_field(lb.solid, 0.0)
    for i in range(ibeg, iend):
        for j in range(ny):
            lb.solid[i, j, 0] = solid_arr[i, j, 0]

    # wood 初始密度（ kg/m³ 假密度）
    rho_wood = 400.0  # kg/m³（假密度）
    lb.init_specie("wood(S)", 0.0)
    idx_wood = lb.specieName.index("wood(S)")
    for i in range(ibeg, iend):
        for j in range(ny):
            lb.species[idx_wood].S[i, j, 0] = rho_wood * solid_arr[i, j, 0]

    # ── 8. 求解器初始化 ───────────────────────
    lb.init_simulation()
    try:
        print(lb.description())
    except Exception as e:
        print(f"Solver initialized (description: {e})")
    lb.check_python()

    # ── 9. 仿真循环 ───────────────────────────
    time_init = time.time()

    total_steps = int(total_time / DT)
    export_steps    = int(EXPORT_INTERVAL / DT)
    print_steps     = int(PRINT_INTERVAL / DT)

    if DEBUG:
        total_steps   = 20
        export_steps  = 10
        print_steps   = 10
        print("[DEBUG MODE]")

    print(f"\n总步数={total_steps}, 导出间隔={export_steps}, 打印间隔={print_steps}")
    print(f"生物质层: x∈[{ibeg},{iend}) 共{iend-ibeg}格, 孔隙率={POROSITY_BED}")
    print(f"温度曲线: {heating_rate} K/min → {T_exp}K (壁面)")
    print(f"入口速度: {v_inlet} m/s\n")

    for step in range(total_steps + 1):
        if step == 1:
            print(f"  [JIT 编译耗时: {time.time()-time_init:.1f}s]")

        if step % print_steps == 0:
            phys_t = step * DT
            elapsed = time.time() - time_init
            max_v = lb.get_max_v()
            Tsurf = lb.TS.S[ibeg + 1, ny // 2, 0]  # 生物质层内某点温度
            Tfluid_avg = np.mean(lb.TF.S.to_numpy())
            print(f"t={phys_t:7.1f}s  max_v={max_v:.5f}  Tsurf≈{Tsurf:.1f}K  Tfluid_avg≈{Tfluid_avg:.1f}K  "
                  f"[elapsed={elapsed:.0f}s]", flush=True)
            if max_v > 1.0:
                print("  ⚠️  发散检测，跳出")
                break

        if step % export_steps == 0:
            lb.export_VTK_pyvista()

        lb.step()

    print(f"\n仿真完成: {time.time()-time_init:.1f}s")


if __name__ == "__main__":
    dx  = float(sys.argv[1]) if len(sys.argv) > 1 else DX_DEFAULT
    dt  = float(sys.argv[2]) if len(sys.argv) > 2 else DT_DEFAULT
    T_e = float(sys.argv[3]) if len(sys.argv) > 3 else T_EXP
    hr  = float(sys.argv[4]) if len(sys.argv) > 4 else HEATING_RATE
    vi  = float(sys.argv[5]) if len(sys.argv) > 5 else V_INLET
    tt  = float(sys.argv[6]) if len(sys.argv) > 6 else TOTAL_TIME

    start = time.time()
    main(DX=dx, DT=dt, T_exp=T_e, heating_rate=hr, v_inlet=vi, total_time=tt)
    print(f"总耗时: {time.time()-start:.1f}s")
