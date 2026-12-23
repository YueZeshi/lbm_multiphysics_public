"""UnitConverter 单元测试 — P1-7 单位转换模块。"""

import numpy as np

from LBM.util.unit_converter import UnitConverter


def test_forward_construction():
    """正向构建: 物理参数 → LU 参数。"""
    uc = UnitConverter()
    uc.set_physical_deltaX(0.001)
    uc.set_physical_deltaT(1e-5)
    uc.set_physical_length(0.1)
    uc.set_physical_viscosity(2e-5)

    assert uc.nx == 100
    assert abs(uc.dx_phys - 0.001) < 1e-10
    assert abs(uc.dt_phys - 1e-5) < 1e-10
    # nu_lu = nu * dt / dx^2 = 2e-5 * 1e-5 / 1e-6 = 2e-4
    assert abs(uc.nu_lu - 2e-4) < 1e-10
    # tau = 3 * nu_lu + 0.5 = 3 * 2e-4 + 0.5 = 0.5006
    assert abs(uc.tau - 0.5006) < 1e-4


def test_forward_construction_chain():
    """链式 API 构建。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.0005)
        .set_physical_deltaT(5e-6)
        .set_physical_length(0.05)
        .set_physical_viscosity(1.5e-5)
    )

    assert uc.nx == 100
    assert abs(uc.nu_lu - 1.5e-5 * 5e-6 / 2.5e-7) < 1e-10


def test_reverse_construction():
    """逆向构建: LU 参数 → 物理参数。"""
    uc = UnitConverter.from_lattice(nx=200, dx=0.001, dt=1e-5, nu_lu=0.02)

    assert uc.nx == 200
    assert abs(uc.dx_phys - 0.001) < 1e-10
    # nu_phys = nu_lu * dx^2 / dt = 0.02 * 1e-6 / 1e-5 = 0.002
    assert abs(uc.nu_lu - 0.02) < 1e-10
    assert abs(uc.viscosity_phys - 0.002) < 1e-10


def test_reverse_from_tau():
    """从 tau 逆向构建。"""
    uc = UnitConverter.from_lattice(nx=100, dx=0.001, dt=1e-5, tau=0.6)

    # nu_lu = (tau - 0.5) / 3 = 0.1 / 3 ≈ 0.0333
    assert abs(uc.nu_lu - 0.1 / 3.0) < 1e-6
    # nu_phys = nu_lu * dx^2 / dt = 0.0333 * 1e-6 / 1e-5 = 0.00333
    assert abs(uc.viscosity_phys - (0.1 / 3.0) * 1e-6 / 1e-5) < 1e-8


def test_velocity_conversion():
    """速度单位转换。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.001)
        .set_physical_deltaT(1e-5)
        .set_physical_length(0.1)
        .set_physical_viscosity(2e-5)
    )

    u_lu = uc.u_conv_lu(0.5)  # 0.5 m/s → LU
    # u_lu = u_phys * dt / dx = 0.5 * 1e-5 / 0.001 = 0.005
    assert abs(u_lu - 0.005) < 1e-10


def test_mach_number():
    """马赫数计算。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.001)
        .set_physical_deltaT(1e-5)
        .set_physical_length(0.1)
        .set_physical_viscosity(2e-5)
    )

    # cs_phys = sqrt(1/3) * dx / dt = 0.577 * 0.001 / 1e-5 ≈ 57.7 m/s
    # Ma = 0.5 / 57.7 ≈ 0.00866
    ma = uc.mach(0.5)
    cs_phys = np.sqrt(1.0 / 3.0) * 0.001 / 1e-5
    assert abs(ma - 0.5 / cs_phys) < 1e-4


def test_reynolds_number():
    """雷诺数计算。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.001)
        .set_physical_deltaT(1e-5)
        .set_physical_length(0.1)
        .set_physical_viscosity(2e-5)
    )

    re = uc.reynolds(0.5)  # Re = 0.5 * 0.1 / 2e-5 = 2500
    assert abs(re - 2500) < 1e-6


def test_stability_checks():
    """稳定性检查。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.001)
        .set_physical_deltaT(1e-5)
        .set_physical_length(0.1)
        .set_physical_viscosity(2e-5)
    )

    checks = uc.check_stability(u_lu=0.005)
    assert len(checks) == 3

    # tau ≈ 0.5006 > 0.5001
    assert bool(checks[0]["check"]) is True
    # u=0.005 < cs=0.577
    assert bool(checks[1]["check"]) is True
    # Re=2500 < 1e5
    assert bool(checks[2]["check"]) is True


def test_stability_unstable():
    """不稳定参数应被检测。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.1)  # 很大的格子
        .set_physical_deltaT(0.1)  # 很大的时间步
        .set_physical_length(1.0)
        .set_physical_viscosity(1e-7)
    )  # 很小的黏度

    # nu_lu = 1e-7 * 0.1 / 0.01 = 1e-6
    # tau = 3 * 1e-6 + 0.5 = 0.500003 → 非常接近边界
    assert uc.tau > 0.5

    # 使用大速度触发稳定性警告
    checks = uc.check_stability(u_lu=0.5)
    # u=0.5 < cs=0.577 → 勉强通过
    assert bool(checks[1]["check"]) is True
    # Re = u_phys * L / nu
    # u_phys = 0.5 * 0.1 / 0.1 = 0.5 m/s
    # Re = 0.5 * 1.0 / 1e-7 = 5e6 → 高 Re
    assert bool(checks[2]["check"]) is False  # Re > 1e5


def test_repr():
    """__repr__ 输出。"""
    uc = (
        UnitConverter()
        .set_physical_deltaX(0.001)
        .set_physical_deltaT(1e-5)
        .set_physical_length(0.1)
        .set_physical_viscosity(2e-5)
    )

    r = repr(uc)
    assert "UnitConverter" in r
    assert "dx=0.001" in r or "dx=0.001" in r
    assert "tau=" in r
