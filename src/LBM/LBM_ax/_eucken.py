"""LBM_ax._eucken — 修正 Eucken 气相导热 + 质量基 NASA7 Cp 的宿主参考实现。

Role:
    Pure-Python 宿主侧参考代数：质量基 NASA7 Cp 求值 + OF ``sutherlandTransport`` 的修正
    Eucken 公式 k = mu*Cv*(1.32 + 1.77*R/Cv)，Cv = cp - R。内核同一道算术在
    ``_step_sources._fluid_diffusivity`` 的 ``CONDUCTIVITY_MODEL.EUCKEN`` 分支；本模块是它的
    宿主镜像，被 ``_io._reference_conductivity``（CFL 参考界）引用，两边漂移即红。
Callers:
    LBM_ax/_io.py（EUCKEN 参考界）、tests/axisym/test_ax_eucken_*.py。

单位：``rows`` 是 Cp/Ru 的**质量基**系数（摩尔基 janaf ÷ M，M 单位 kg/mol），故
多项式(T) × R = Cp [J/(kg·K)]；``gas_constant`` 是载气**比气体常数** Ru/M，μ 是**动力**
黏度 [Pa·s]；``Trange`` 越界 raise 不外推（R24）。
"""

from __future__ import annotations

from typing import Sequence

from ..util.constant import EUCKEN_C1, EUCKEN_C2
from ..util.constant import R as R_UNIVERSAL

# N2 的 NASA7 系数（质量基 Cp/Ru = OF janaf 摩尔基 ÷ M=28.0134 kg/kmol）；OF 的
# gas/targas/N2 三个物种是同一组系数。Trange 取 OF 的 Tlow/Tcommon/Thigh
# (200/1000/5000 K)：high 行只声明到 5000 K，越界 raise（工作带 250–1200 K）。
N2_TRANGE = (200.0, 1000.0, 5000.0)
N2_NASA7 = (
    (117.75365, 0.050270228, -1.4147587e-4, 2.0138648e-7, -8.7274661e-11, -36443.274, 141.01716),
    (104.47286, 0.053116723, -2.0293003e-5, 3.6043465e-9, -2.410757e-13, -32941.307, 213.48819),
)


def nasa7_cp_mass(T: float, Trange: Sequence[float], rows: Sequence[Sequence[float]]) -> float:
    """质量基 NASA7 Cp [J/(kg·K)]；``Trange`` 严格递增，``T`` 越界 raise（不钳、不外推）。"""
    if len(Trange) != 3 or not (0.0 < float(Trange[0]) < float(Trange[1]) < float(Trange[2])):
        raise ValueError("NASA7 Trange must be [Tmin, Tmid, Tmax] with strict ordering")
    if len(rows) != 2 or any(len(row) != 7 for row in rows):
        raise ValueError("NASA7 data must contain exactly two 7-coefficient rows")
    T = float(T)
    if not float(Trange[0]) <= T <= float(Trange[2]):
        raise ValueError(f"temperature {T:g} K is outside NASA7 range [{Trange[0]}, {Trange[2]}]")
    row = rows[0] if T < float(Trange[1]) else rows[1]
    cp_over_ru_per_m = sum(float(row[i]) * T**i for i in range(5))
    cp = cp_over_ru_per_m * R_UNIVERSAL
    if not cp > 0.0:
        raise ValueError(f"NASA7 returned nonpositive Cp={cp:g} J/(kg K) at {T:g} K")
    return cp


def eucken_conductivity(
    mu: float,
    T: float,
    Trange: Sequence[float],
    rows: Sequence[Sequence[float]],
    gas_constant: float,
) -> float:
    """修正 Eucken 导热 k [W/(m·K)] = μ·Cv·(1.32 + 1.77·R_specific/Cv)。

    ``mu`` 是**动力**黏度 [Pa·s]；``gas_constant`` 必须与 ``rows`` 的 Cp 基准同源。
    """
    mu = float(mu)
    R = float(gas_constant)
    if not (mu > 0.0 and R > 0.0):
        raise ValueError("Eucken requires dynamic mu > 0 and gas constant R > 0")
    cp = nasa7_cp_mass(T, Trange, rows)
    cv = cp - R
    if not cv > 0.0:
        raise ValueError(f"Eucken requires Cv=Cp-R > 0; got Cp={cp:g}, R={R:g}")
    return mu * cv * (EUCKEN_C1 + EUCKEN_C2 * R / cv)


def mass_basis_from_molar(rows: Sequence[Sequence[float]], molar_mass: float) -> tuple[tuple[float, ...], ...]:
    """把摩尔基 janaf 系数（Cp/Ru）换成质量基（Cp/Ru/M），``molar_mass`` 单位 kg/mol。

    ``thermalPropertiesFluid.capacity.data`` 必须是本函数输出的数字（内核只乘 R）。
    """
    M = float(molar_mass)
    if not M > 0.0:
        raise ValueError(f"molar_mass must be > 0 kg/mol, got {molar_mass!r}")
    return tuple(tuple(float(c) / M for c in row) for row in rows)
