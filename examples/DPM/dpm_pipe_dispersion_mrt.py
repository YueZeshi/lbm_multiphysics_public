"""
3D 直管颗粒扩散 DPM 示例 — 基于 MRT-LBM 求解器（物理单位版）

本示例演示用 D3Q19-MRT 求解器驱动 DPM（离散颗粒模型）的
直管颗粒输运与扩散过程。颗粒从入口连续注入，被流体携带
向下游运动，展示对流输运、壁面反弹及尺寸分选。

单位体系
--------
dx = 5.0×10⁻⁵ m (50 μm 每格点)  — 空间步长（物理单位）
dt = 5.0×10⁻⁵ s                   — 时间步长（物理单位）
dx/dt = 1.0 → 格子速度与物理速度数值相等

LBM 输入均为物理单位，内部通过 dt/dx² 转换为格子单位。
DPM 输入均为物理单位，内部通过 inject_particles 统一转换为格子单位。

物理场景
--------
- 流体：水 (20°C)，ρ=1000 kg/m³, ν=1.0×10⁻⁶ m²/s, μ=1.0×10⁻³ Pa·s
- 计算域：8 mm × 2 mm × 2 mm（微通道，160×40×40 网格）
- 入口速度：0.02 m/s，Re ≈ 40（层流）
- 出口：对流边界条件减少反射
- 壁面：无滑移 + 颗粒反弹（restitution=0.5）
- 颗粒：
  - A 型（d=10 μm, ρ_p=1050 kg/m³）：近中性浮力，完美跟随流线
  - B 型（d=50 μm, ρ_p=1050 kg/m³）：弱惯性效应，展示尺寸分选

稳定性验证
----------
ν_lu = ν_phys × dt/dx² = 1e-6 × 5e-5 / (5e-5)² = 0.02
τ = 3 × ν_lu + 0.5 = 0.56  （> 0.505，安全裕度）
u_lu = u_phys × dt/dx = 0.02  （< 0.1，精度良好）
Ma = u_lu / 0.577 = 0.035  （< 0.1，可压缩性误差 < 0.1%）
Re = ρ × u × D / μ = 1000 × 0.02 × 0.002 / 0.001 = 40

Stokes 数预估
-------------
A 型：τ_p = 1050×(1e-5)²/(18×0.001) = 5.8×10⁻⁶ s, τ_f = 0.002/0.02 = 0.1 s, St ≈ 5.8×10⁻⁵
B 型：τ_p = 1050×(5e-5)²/(18×0.001) = 1.46×10⁻⁴ s, St ≈ 1.46×10⁻³
两者 St << 1，流线跟随良好；B 型 St 比 A 型大约 25 倍，可观察到惯性差异。

用法
----
    # 默认参数（dx=dt=5e-5）
    python examples/DPM/dpm_pipe_dispersion_mrt.py

    # 自定义网格与时间步长
    python examples/DPM/dpm_pipe_dispersion_mrt.py 5e-5 5e-5
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pyvista as pv
import taichi as ti

from LBM.DPM import DPM3D
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import *

# ═══════════════════════════════════════════════════════════════
# 物理参数设计
# ═══════════════════════════════════════════════════════════════

# --- 空间离散 ---
# 计算域物理尺寸 [m]
LX = 0.008   # 流向 8 mm
LY = 0.002   # 管高 2 mm
LZ = 0.002   # 管宽 2 mm
# 网格数
NX = 160
NY = 40
NZ = 40
# 空间步长（由 L/NX 导出）
DX = LX / NX  # 5.0×10⁻⁵ m

# --- 时间离散 ---
# 选择 dt = dx 使得 dx/dt = 1，速度数值在物理/格子系统中相等
DT = DX  # 5.0×10⁻⁵ s

# --- 流体物理属性（水, 20°C）---
RHO_F_PHYS = 1000.0        # 密度 [kg/m³]
NU_PHYS    = 1.0e-6        # 运动黏度 [m²/s]
MU_PHYS    = RHO_F_PHYS * NU_PHYS  # 动力黏度 = 0.001 [Pa·s]

# --- 流动参数 ---
U_INLET_PHYS = 0.02        # 入口物理速度 [m/s]

# ═══════════════════════════════════════════════════════════════
# 格子单位等效值（供验证，非设置值）
# ═══════════════════════════════════════════════════════════════
# DT/DX² = 5e-5 / (5e-5)² = 20000
# ν_lu = NU_PHYS × DT/DX² = 1e-6 × 20000 = 0.02
# τ    = 3 × 0.02 + 0.5 = 0.56
# u_lu = U_INLET_PHYS × DT/DX = 0.02 × 1 = 0.02
# Ma   = 0.02 / 0.577 = 0.035
# Re   = RHO_F_PHYS × U_INLET_PHYS × LY / MU_PHYS = 1000×0.02×0.002/0.001 = 40


def create_pipe_dispersion_simulation(DX=DX, DT=DT):
    """创建基于 MRT 求解器的 3D 直管颗粒扩散模拟（物理单位）。

    使用物理 dx/dt 参数，内部自动完成格子单位换算。
    选择 dt=dx 以简化速度换算（dx/dt=1）。

    Parameters
    ----------
    DX : float
        空间步长 [m]。默认 5.0e-5（50 μm/格点）。
    DT : float
        时间步长 [s]。默认 5.0e-5。

    Returns
    -------
    lbm : LBM3DSolver
        MRT-LBM 求解器。
    dpm : DPM3D
        离散颗粒模型。
    vtk_dir : str
        VTK 输出目录。
    """
    # ---- 初始化 MRT 求解器（输入均为物理单位） ----
    lbm = LBM3DSolver(LX, LY, LZ, dx=DX, dt=DT,
                       name="dpm_pipe_dispersion_mrt",
                       collision_model=COLLISION_MODEL.MRT)
    lbm.s_high = 1.5
    lbm.boundary_condition_model = BC_MODEL.NEE
    lbm.EOS = FLUID_STATE_EQUATION.INCOMPRESSIBLE

    # set_viscosity 接收物理运动黏度 [m²/s]，内部乘 dt/dx² 转为格子单位
    lbm.set_viscosity(NU_PHYS)

    # ---- 边界条件（速度值始终为格子单位；因 dt=dx，数值 = 物理值） ----
    lbm.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                 BC_FLOW.wall, BC_FLOW.wall,
                 BC_FLOW.wall, BC_FLOW.wall])
    lbm.set_v_BCs_value([[U_INLET_PHYS, 0, 0], [0, 0, 0],
                         [0, 0, 0], [0, 0, 0],
                         [0, 0, 0], [0, 0, 0]])
    lbm.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # ---- 初始化场 ----
    lbm.init_field(lbm.rho, 1.0)
    lbm.init_simulation()

    # ---- 出口对流松弛（减少反射） ----
    # 2026-09-30: `enable_convective_outlet(face=..., relaxation=...)` is gone.
    # The convective outlet still exists, addressed through the BC enum plus the
    # outflow-speed setter; the relaxation knob is now `conv_alpha` inside the
    # boundary kernels.  The old call made this example crash on setup.
    lbm.set_BC(1, BC_FLOW.outlet_convective)
    lbm.set_uconv_BC_value(1, 0.5)

    # ---- 配置 MRT 松弛参数（nu 参数需格子单位） ----
    nu_lu = NU_PHYS * DT / DX**2  # 格子运动黏度 = 0.02
    # 2026-09-30: `set_MRT_parameters(nu=..., s_high=...)` is gone; the live API
    # is setup_mrt_rates(tau=..., s_magic=...).  tau = 3*nu_lu + 0.5 for D3Q19.
    lbm.setup_mrt_rates(tau=3.0 * nu_lu + 0.5, s_magic=1.5)

    # ---- 稳定性信息 ----
    tau = 3.0 * nu_lu + 0.5
    u_lu = U_INLET_PHYS * DT / DX
    Ma = u_lu / 0.577
    Re = RHO_F_PHYS * U_INLET_PHYS * LY / MU_PHYS
    print("=" * 60)
    print("物理参数摘要")
    print("-" * 60)
    print(f"  计算域：{LX*1000:.0f} × {LY*1000:.0f} × {LZ*1000:.0f} mm")
    print(f"  网格  ：{NX} × {NY} × {NZ}")
    print(f"  dx    ：{DX:.1e} m, dt：{DT:.1e} s, dx/dt = {DX/DT:.1f}")
    print(f"  流体  ：ρ={RHO_F_PHYS} kg/m³, ν={NU_PHYS:.1e} m²/s, μ={MU_PHYS:.1e} Pa·s")
    print(f"  入口速度：{U_INLET_PHYS:.3f} m/s")
    print("-" * 60)
    print("格子参数验证")
    print("-" * 60)
    print(f"  ν_LU = {nu_lu:.4f}, τ = {tau:.4f}  {'✓ 稳定' if tau > 0.505 else '⚠ 临界'}")
    print(f"  u_LU = {u_lu:.4f}, Ma = {Ma:.4f}  {'✓ 低 Ma' if Ma < 0.1 else '⚠ 偏高'}")
    print(f"  Re   = {Re:.0f}  {'✓ 层流' if Re < 2300 else '⚠ 湍流'}")
    print("=" * 60)

    # ---- 配置 VTK 可视化输出路径 ----
    vtk_dir = os.path.join(os.path.dirname(__file__), "dpm_pipe_dispersion_mrt")
    os.makedirs(vtk_dir, exist_ok=True)
    lbm.set_vtk_path(vtk_dir)

    # ---- 初始化 DPM（物理单位流体参数） ----
    dpm = DPM3D(lbm, max_particles=3000)
    dpm.set_fluid_density(RHO_F_PHYS)          # 物理密度 [kg/m³]
    dpm.set_fluid_viscosity(MU_PHYS)           # 物理动力黏度 [Pa·s]
    dpm.set_gravity(0, 0, 0)                   # 忽略重力（关注水平输运）
    dpm.set_wall_bc(0)                         # 反弹边界
    dpm.set_restitution(0.5)                   # 恢复系数

    return lbm, dpm, vtk_dir


def inject_particles_continuous(dpm: DPM3D, n_per_injection=20):
    """从入口注入颗粒（同时包含 A 型和 B 型）。

    DPM 的 inject_from_boundary 接收物理单位：
    - vel_normal [m/s], vel_std [m/s]
    - diameter [m], density [kg/m³]

    Parameters
    ----------
    dpm : DPM3D
        离散颗粒模型。
    n_per_injection : int
        每次注入的颗粒数。
    """
    # ---- A 型：小颗粒（d=10 μm），近中性浮力 ----
    dpm.inject_from_boundary(
        boundary=0,
        n_particles=n_per_injection,
        vel_normal=0.02,       # [m/s] 与入口流速一致
        vel_std=0.002,         # [m/s] 标准差
        diameter=1e-5,         # [m] 10 μm
        density=1050.0         # [kg/m³] 略高于水
    )

    # ---- B 型：大颗粒（d=50 μm），弱惯性 ----
    dpm.inject_from_boundary(
        boundary=0,
        n_particles=n_per_injection,
        vel_normal=0.02,       # [m/s]
        vel_std=0.002,         # [m/s]
        diameter=5e-5,         # [m] 50 μm
        density=1050.0         # [kg/m³]
    )


def compute_stokes_number(d_p, rho_p, rho_f, mu_f, U, L):
    """计算 Stokes 数以表征颗粒跟随性。

    St = τ_p / τ_f
    τ_p = ρ_p × d_p² / (18 μ_f)  颗粒弛豫时间
    τ_f = L / U                   流体特征时间

    Parameters
    ----------
    d_p : float  粒径 [m]
    rho_p : float  颗粒密度 [kg/m³]
    rho_f : float  流体密度 [kg/m³]
    mu_f : float  动力黏度 [Pa·s]
    U : float  特征流速 [m/s]
    L : float  特征长度 [m]（水力直径）

    Returns
    -------
    St : float  Stokes 数
    """
    tau_p = rho_p * d_p**2 / (18 * mu_f)
    tau_f = L / U
    return tau_p / tau_f


def export_particles_vtp(positions, velocities, diameters, densities,
                         filename, time_value=0.0):
    """将颗粒数据导出为 VTK PolyData (.vtp) 文件。

    Parameters
    ----------
    positions : np.ndarray  颗粒位置 (n, 3) [m]
    velocities : np.ndarray  颗粒速度 (n, 3) [m/s]
    diameters : np.ndarray  颗粒直径 (n,) [m]
    densities : np.ndarray  颗粒密度 (n,) [kg/m³]
    filename : str  输出 .vtp 文件路径
    time_value : float  当前物理时间 [s]
    """
    n = len(positions)
    if n == 0:
        return

    radii = diameters / 2.0
    speeds = np.linalg.norm(velocities, axis=1)

    pdata = pv.PolyData(positions)
    pdata["radius"] = radii
    pdata["diameter"] = diameters
    pdata["density"] = densities
    pdata["velocity"] = velocities
    pdata["speed"] = speeds
    pdata.field_data["TimeValue"] = [time_value]

    pdata.save(filename)


class ParticlePVDWriter:
    """颗粒时间序列 PVD 文件写入器。"""

    def __init__(self, pvd_path):
        self.pvd_path = pvd_path
        self.datasets = []

    def add_vtp(self, time_value, vtp_filename):
        self.datasets.append((time_value, vtp_filename))

    def write(self):
        if not self.datasets:
            return
        with open(self.pvd_path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1" '
                    'byte_order="LittleEndian">\n')
            f.write('  <Collection>\n')
            for t, fn in self.datasets:
                f.write(f'    <DataSet timestep="{t}" part="0" file="{fn}"/>\n')
            f.write('  </Collection>\n')
            f.write('</VTKFile>\n')


def run_simulation(lbm: LBM3DSolver, dpm: DPM3D,
                   vtk_dir: str,
                   n_steps=16000, save_interval=500,
                   inject_interval=100):
    """运行直管颗粒扩散模拟并导出可视化结果。

    Parameters
    ----------
    lbm : LBM3DSolver  MRT-LBM 求解器
    dpm : DPM3D  离散颗粒模型
    vtk_dir : str  VTK 输出目录
    n_steps : int  总时间步数（16000 × 5e-5s = 0.8s 物理时间）
    save_interval : int  结果保存间隔（500 步 = 0.025 s 物理时间）
    inject_interval : int  颗粒注入间隔（100 步 = 0.005 s 物理时间）

    Returns
    -------
    results : list[dict]  各快照的颗粒数据列表
    """
    results = []
    time_init = time.time()

    pvd_writer = ParticlePVDWriter(
        os.path.join(vtk_dir, "particles.pvd")
    )

    for step in range(n_steps):
        lbm.step()
        dpm.step()

        # 每隔 inject_interval 步从入口注入一批颗粒
        if step % inject_interval == 0:
            inject_particles_continuous(dpm, n_per_injection=10)

        if step > 0 and step % save_interval == 0:
            # ---- 导出流体场 .vts ----
            lbm.export_VTK_pyvista()

            # ---- 导出颗粒 .vtp（get_particle_data 返回物理单位） ----
            data = dpm.get_particle_data()
            n_active = dpm.get_n_active()

            if n_active > 0:
                vtp_name = f"particles_{step:06d}.vtp"
                vtp_path = os.path.join(vtk_dir, vtp_name)
                t_phys = step * lbm.dt  # 物理时间 [s]
                export_particles_vtp(
                    data['position'], data['velocity'],
                    data['diameter'], data['density'],
                    vtp_path, time_value=t_phys
                )
                pvd_writer.add_vtp(t_phys, vtp_name)

            results.append({
                'step': step,
                'time': step * lbm.dt,
                'n_active': n_active,
                'positions': data['position'].copy(),
                'velocities': data['velocity'].copy(),
                'diameters': data['diameter'].copy()
            })

            elap = time.time() - time_init
            print(f"Step {step:5d}  t={step*lbm.dt:7.4f}s  "
                  f"{n_active} particles  elapsed={elap:.0f}s",
                  flush=True)

    pvd_writer.write()
    print(f"\n颗粒 PVD 已写入: {pvd_writer.pvd_path}")

    return results


def analyze_results(results, lbm):
    """分析模拟结果并输出理论对比。

    Parameters
    ----------
    results : list[dict]  模拟结果快照列表
    lbm : LBM3DSolver  MRT 求解器
    """
    print("\n" + "=" * 60)
    print("结果分析")
    print("-" * 60)

    # 物理参数
    rho_f = RHO_F_PHYS             # 1000 kg/m³
    mu_f  = MU_PHYS                # 0.001 Pa·s
    U     = U_INLET_PHYS           # 0.02 m/s
    L     = LY                      # 水力直径 = 0.002 m

    print("Stokes 数（颗粒跟随性指标）:")
    for label, d_p, rho_p in [("A 型 (d=10 μm)", 1e-5, 1050.0),
                               ("B 型 (d=50 μm)", 5e-5, 1050.0)]:
        St = compute_stokes_number(d_p, rho_p, rho_f, mu_f, U, L)
        regime = "完美跟随" if St < 0.01 else ("弱惯性" if St < 1 else "强惯性")
        print(f"  {label}: St = {St:.2e}  ({regime})")

    # 输出雷诺数
    Re = rho_f * U * L / mu_f
    print(f"\n管道雷诺数: Re = {Re:.0f} {'(层流)' if Re < 2300 else '(过渡/湍流)'}")

    # 验证 τ 稳定性（格子单位）
    nu_lu = NU_PHYS * lbm.dt / lbm.dx**2
    tau = 3 * nu_lu + 0.5
    u_lu = U * lbm.dt / lbm.dx
    Ma = u_lu / 0.577
    print(f"格子黏度 ν_LU = {nu_lu:.4f}, τ = {tau:.4f}  "
          f"{'✓ 稳定' if tau > 0.505 else '⚠ 接近极限'}")
    print(f"格子速度 u_LU = {u_lu:.4f}, Ma = {Ma:.4f}  "
          f"{'✓ 低 Ma' if Ma < 0.1 else '⚠ 偏高'}")

    # 出口截面速度信息
    v_field = lbm.v.to_numpy()
    v_centerline = v_field[:, lbm.ny // 2, lbm.nz // 2, 0]
    print(f"\n中心线速度范围（格子单位）: [{v_centerline.min():.4f}, "
          f"{v_centerline.max():.4f}] LU")
    print(f"出口截面平均速度（格子单位）: {v_field[-1, :, :, 0].mean():.4f} LU")

    # 通过时间
    t_through = LX / U
    print(f"\n理论流通过时间: {t_through:.3f} s")
    if results:
        print(f"实际模拟时间: {results[-1]['time']:.3f} s "
              f"({results[-1]['time']/t_through:.1f}× through-time)")


def main(DX=DX, DT=DT):
    """主函数。

    Parameters
    ----------
    DX : float  空间步长 [m]，默认 5.0e-5
    DT : float  时间步长 [s]，默认 5.0e-5（= DX，使 dx/dt=1）
    """
    ARCH = os.getenv("ARCH", "cpu").lower()
    if ARCH == "gpu":
        ti.init(arch=ti.gpu)
    else:
        ti.init(arch=ti.cpu)

    print("3D 直管颗粒扩散模拟 — MRT-LBM + DPM（物理单位）")
    print(f"dx = {DX:.1e} m, dt = {DT:.1e} s")

    lbm, dpm, vtk_dir = create_pipe_dispersion_simulation(DX, DT)
    print(f"\n流体场输出: {vtk_dir}/{lbm.name}_*.vts")
    print(f"颗粒输出  : {vtk_dir}/particles_*.vtp\n")

    # 运行模拟（单向耦合：流体→颗粒）
    n_steps = 16000
    results = run_simulation(lbm, dpm, vtk_dir,
                            n_steps=n_steps, save_interval=500,
                            inject_interval=100)

    # 分析结果
    analyze_results(results, lbm)

    print(f"\n模拟完成！共 {len(results)} 个快照，"
          f"物理时间 {n_steps*DT:.2f} s")
    print(f"\n可视化文件位于: {vtk_dir}")
    print(f"  - 流体场: {lbm.name}_*.vts + {lbm.name}.pvd")
    print("  - 颗粒:   particles_*.vtp + particles.pvd")
    print("  用 ParaView 打开 .pvd 文件即可查看时变结果。")
    print("  Glyph 滤镜: Scale→radius, 按 diameter 或 speed 着色。")


if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else DX
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else DT
    main(DX=dx, DT=dt)
