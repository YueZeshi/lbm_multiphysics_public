"""单位转换模块 — UnitConverter：物理单位 ↔ 格子单位（对标 OpenLB）。

用法：``UnitConverter()`` 逐项 set，或 ``UnitConverter.from_lattice(...)`` 逆向构建。
"""

import numpy as np

from .constant import TAU_MIN


class UnitConverter:
    """物理/格子单位转换器。核心关系（格子单位下 dx = dt = 1）：

        L_phys = NX * dx_phys;  nu_lu = nu_phys * dt / dx²;  u_lu = u_phys * dt / dx
    """

    def __init__(self):
        self._dx = None  # m
        self._dt = None  # s
        self._L = None  # m (特征长度)
        self._nu = None  # m²/s (运动黏度)
        self._cs2 = 1.0 / 3.0  # D2Q9/D3Q19 声速平方


    def set_physical_deltaX(self, dx: float) -> "UnitConverter":
        """设置格子间距 (m)."""
        self._dx = dx
        return self

    def set_physical_deltaT(self, dt: float) -> "UnitConverter":
        """设置时间步长 (s)."""
        self._dt = dt
        return self

    def set_physical_length(self, L: float) -> "UnitConverter":
        """设置特征长度 (m)."""
        self._L = L
        return self

    def set_physical_viscosity(self, nu: float) -> "UnitConverter":
        """设置运动黏度 (m²/s)."""
        self._nu = nu
        return self


    @property
    def dx(self) -> float:
        """格子空间步长 (总是 1 LU)."""
        return 1.0

    @property
    def dt(self) -> float:
        """格子时间步长 (总是 1 LU)."""
        return 1.0

    @property
    def nx(self) -> int:
        assert self._dx is not None, "dx 未设置"
        assert self._L is not None, "L 未设置"
        return int(round(self._L / self._dx))

    @property
    def dx_phys(self) -> float:
        assert self._dx is not None, "dx 未设置"
        return self._dx

    @property
    def dt_phys(self) -> float:
        assert self._dt is not None, "dt 未设置"
        return self._dt

    @property
    def nu_lu(self) -> float:
        assert self._dx is not None and self._dt is not None, "dx/dt 未设置"
        assert self._nu is not None, "nu 未设置"
        return self._nu * self._dt / (self._dx**2)

    @property
    def tau(self) -> float:
        return 3.0 * self.nu_lu + 0.5

    @property
    def omega(self) -> float:
        return 1.0 / self.tau

    def u_conv_lu(self, u_phys: float = 0.01) -> float:
        return u_phys * self._dt / self._dx

    def mach(self, u_phys: float) -> float:
        """马赫数: Ma = u / cs."""
        cs_phys = np.sqrt(self._cs2) * self._dx / self._dt
        return u_phys / cs_phys

    def reynolds(self, u_phys: float) -> float:
        """雷诺数: Re = u * L / nu."""
        return u_phys * self._L / self._nu

    @property
    def viscosity_phys(self) -> float:
        assert self._nu is not None, "nu 未设置"
        return self._nu

    def check_stability(self, u_lu: float | None = None, tau_min: float = TAU_MIN) -> list:
        """稳定性检查. 返回 {check: bool, msg: str} 列表."""
        checks = []
        tau_val = self.tau
        checks.append(
            {
                "check": tau_val > tau_min,
                "msg": f"tau={tau_val:.4f} > {tau_min} {'✅' if tau_val > tau_min else '❌'}",
            }
        )
        if u_lu is not None:
            cs = np.sqrt(self._cs2)
            checks.append(
                {
                    "check": u_lu < cs,
                    "msg": f"u={u_lu:.4f} < cs={cs:.4f} {'✅' if u_lu < cs else '❌'}",
                }
            )
        if self._L is not None and self._nu is not None and u_lu is not None:
            u_phys = u_lu * self._dx / self._dt
            Re = u_phys * self._L / self._nu
            checks.append(
                {"check": Re < 1e5, "msg": f"Re={Re:.1f} {'✅' if Re < 1e5 else '⚠️ high Re'}"}
            )
        return checks


    @classmethod
    def from_lattice(
        cls, nx: int, dx: float, dt: float, nu_lu: float | None = None, tau: float | None = None
    ) -> "UnitConverter":
        """从格子参数逆向构建."""
        uc = cls()
        uc._dx = dx
        uc._dt = dt
        uc._L = nx * dx
        if nu_lu is not None:
            uc._nu = nu_lu * dx**2 / dt
        elif tau is not None:
            uc._nu = (tau - 0.5) / 3.0 * dx**2 / dt
        return uc

    def __repr__(self) -> str:
        return (
            f"UnitConverter(dx={self._dx}m, dt={self._dt}s, "
            f"L={self._L}m, nx={self.nx}, "
            f"nu={self._nu:.2e}m²/s, nu_lu={self.nu_lu:.6e}, "
            f"tau={self.tau:.4f})"
        )
