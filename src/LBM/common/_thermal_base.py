"""Shared thermal helper functions — module-level @ti.func for LBM2D and LBM3D.

Each @ti.func takes an explicit ``tf``/``ts`` (TemperatureFluid/TemperatureSolid)
object as first parameter; Taichi inlines at compile time (zero overhead). Used by
LBM2D/_thermal.py and LBM3D/_thermal.py, whose classes inherit SINGLY from their
format's ScalarField.
"""

import taichi as ti

from ..util.constant import EPS, EUCKEN_C1, EUCKEN_C2, SIGMA, R
from ..util.flag import CONDUCTIVITY_MODEL, RADIATION_MODEL, THERMAL_DIFF_MODEL, THERMO_MODEL


@ti.func
def eucken_conductivity(tf, i):
    """Modified-Eucken gas conductivity k [W/(m·K)] — OpenFOAM ``sutherlandTransport``.

    ``k = mu(T) * Cv(T) * (1.32 + 1.77 * R_specific / Cv)``, ``Cv = cp - R_specific``,
    i.e. the same arithmetic ``LBM_ax/_step_sources.py::_fluid_diffusivity`` runs.

    mu is the DYNAMIC viscosity in Pa·s, read from ``LBM.eucken_dynamic_mu(i)``:
    2D resolves it through ``flow.viscosity`` and 3D through its own ``viscosity``
    (both of those return **kinematic** ν in lattice units, ``ν_phys*dt/dx²``, so
    the accessor converts back to ν_phys and then multiplies by ρ_g — the lattice
    value alone is not a μ). cp comes from the fluid capacity model (mass basis,
    J/(kg·K)).

    Difference from ax that this does NOT reproduce: ax weights mu over the species
    mass fractions (``_eucken_dynamic_mu``); 2D/3D carry one global Sutherland record,
    so a multi-component gas gets the carrier's mu.
    """
    mu_phys = tf.LBM.eucken_dynamic_mu(i)
    cp = tf.capacity_m(i)
    cv = ti.max(cp - tf.LBM._gas_R, EPS)
    return mu_phys * cv * (EUCKEN_C1 + EUCKEN_C2 * tf.LBM._gas_R / cv)


@ti.func
def fluid_diff_coefficient(tf, i):
    """Fluid thermal diffusivity in lattice units.

    CONSTANT: alpha*dt/dx²; PRANDTL: nu/Pr; DERIVED: kappa/(rho*cp)*dt/dx².
    ``tf`` is a TemperatureFluid instance.
    """
    D = 0.0
    if ti.static(tf.thermal_diff_model == THERMAL_DIFF_MODEL.CONSTANT):
        D = tf.thermal_diff * tf.LBM.dt / tf.LBM.dx**2
    elif ti.static(tf.thermal_diff_model == THERMAL_DIFF_MODEL.PRANDTL):
        D = tf.LBM.kinetic_viscosity(i) / tf.Pr
    elif ti.static(tf.thermal_diff_model == THERMAL_DIFF_MODEL.DERIVED):
        if ti.static(tf.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN):
            # Eucken is the OpenFOAM basis: alpha = kappa/(rho_phys*cp) and NO
            # pore-tortuosity divisor, exactly like the ax EUCKEN branch
            # (LBM_ax/_step_sources.py:509-515). Keeping the two sites on the same
            # density is what the `_fluid_capacity_density_physical` split below is for.
            D = (
                eucken_conductivity(tf, i)
                / ti.max(tf.LBM._rho_phys(i), EPS)
                / tf.capacity_m(i)
                * tf.LBM.dt
                / tf.LBM.dx**2
            )
        elif ti.static(tf.LBM._fluid_capacity_density_physical):
            # 容量簿走物理密度时，扩散率也必须是 k/(rho_phys*cp)：否则容量按
            # rho_phys、扩散按 lattice rho，同一张热容表被两个站点各读一套
            # （879 K 下 rho_phys≈0.397 vs rho_lat≈1，差 2.5×）。与
            # LBM_ax/_step_sources.py::_fluid_diffusivity 的物理密度支同算术。
            D = (
                tf.conductivity(i)
                / ti.max(tf.LBM._rho_phys(i), EPS)
                / tf.capacity_m(i)
                * tf.LBM.dt
                / tf.LBM.dx**2
            )
        else:
            D = (
                tf.conductivity(i)
                / tf.LBM.rho[i]
                / tf.capacity_m(i)
                * tf.LBM.dt
                / tf.LBM.dx**2
            )
        if ti.static(
            tf.LBM._fluid_capacity_volumetric
            and tf.conductivity_model != CONDUCTIVITY_MODEL.EUCKEN
        ):
            # 孔隙体积分母：与 LBM_ax/_step_sources.py::_fluid_diffusivity 的
            # `_capvol_diffusivity_keeps_eps` 支同一算术（alpha_g = k/(phi*rho*cp)），
            # 否则容量按孔隙、扩散率按整格，两个站点各说各话。
            D = D / ti.max(1.0 - tf.LBM.solid[i], EPS)
    return D


@ti.func
def fluid_conductivity(tf, i):
    """Fluid thermal conductivity.

    CONSTANT, POLYNOMIAL (Horner) or MIXTURE (species-weighted, non-FIX only).
    """
    kappa = 0.0
    if ti.static(tf.conductivity_model == CONDUCTIVITY_MODEL.CONSTANT):
        kappa = tf.cond
    elif ti.static(tf.conductivity_model == CONDUCTIVITY_MODEL.POLYNOMIAL):
        T = tf.physical_value(tf.S[i])
        kappa = tf.cond_poly[0] + T * (
            tf.cond_poly[1]
            + T * (tf.cond_poly[2] + T * (tf.cond_poly[3] + T * tf.cond_poly[4]))
        )
    elif ti.static(tf.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN):
        kappa = eucken_conductivity(tf, i)
    elif ti.static(tf.conductivity_model == CONDUCTIVITY_MODEL.MIXTURE):
        if ti.static(tf.LBM.chemistry):
            for specie in ti.static(tf.LBM.species):
                if ti.static(not specie.fix):
                    kappa += specie.conductivity(i) * specie.S[i]
    return kappa


@ti.func
def analytic_exchange_heat(d_t_phys, h_sav, dt, c_f, c_s):
    """局部保能解析气固交换热量。

    显式 Q=h·ΔT·dt 在刚性条件下无稳定界（a = dt·h·(1/Cf+1/Cs) > 1 反向过冲、> 2 发散）。
    解析解把温差按 exp(−a) 衰减：q = ΔT·h·dt·(1−exp(−a))/a，能量严格守恒（流体失去 =
    固体得到）、任意 a 单调衰减，a→0 退化为显式 dH。c_f/c_s 与各站点 dS 分母同一容量。"""
    a = dt * h_sav * (1.0 / ti.max(c_f, 1e-30) + 1.0 / ti.max(c_s, 1e-30))
    a_safe = ti.max(a, 1e-12)
    # f32 相消：`(1-exp(-a))/a` 在 a 小时两个 ~1 的数相减。实测（float32）
    # a=1e-5 偏高 0.14 %、1e-6 偏低 4.6 %、1e-7 偏低 40 %、1e-8 恒 0（交换被
    # 静默关掉）。a < 1e-3 用 Taylor 1-a/2+a²/6（截断误差 ~a³/24 = 4e-11），
    # a >= 1e-3 仍走原式，所以 park6 这类 a≈2.9 的算例逐位不变。
    ratio = 1.0 - 0.5 * a + a * a / 6.0
    if a > 1e-3:
        ratio = (1.0 - ti.exp(-a_safe)) / a_safe
    return d_t_phys * h_sav * dt * ratio


@ti.func
def analytic_wall_heat(d_t_phys, h_a, dt, c_f):
    """Fixed-temperature reservoir limit of ``analytic_exchange_heat`` (1/C_s -> 0).

    A pinned/adiabatic-solid wall (``geometry.<zone>.fixedWall``, README 8.78) carries no solid
    energy equation -- its heat capacity is infinite by construction -- so the exchange partner
    term ``1/c_s`` vanishes. Everything else is the same arithmetic: the gap decays as
    ``exp(-a)`` with ``a = dt*hA/c_f`` and the energy moved this step is ``dT*hA*dt*ratio``.
    Passing a large ``c_s`` to ``analytic_exchange_heat`` instead would work numerically but
    leaves a magic number in the kernel (R19); the limit is exact, so state it.

    Units: ``h_a`` = W/K (already an area-weighted conductance ``h*A``), ``c_f`` = J/K,
    ``dt`` = s, ``d_t_phys`` = K. With ``h = 2*k_g/dx`` on a ``dx``-cube the ratio degenerates
    to ``a = 2*alpha*dt/dx^2 = 2*D_lu`` per face -- unit-system independent.
    """
    a = dt * h_a / ti.max(c_f, 1e-30)
    # same float32 cancellation guard as `analytic_exchange_heat` (f32: a=1e-8 -> 0).
    ratio = 1.0 - 0.5 * a + a * a / 6.0
    if a > 1e-3:
        ratio = (1.0 - ti.exp(-ti.max(a, 1e-12))) / ti.max(a, 1e-12)
    return d_t_phys * h_a * dt * ratio


def series_interface_conductance(k_gas, k_solid, dx):
    """气固界面串联半格导热系数 h [W/(m^2 K)]（host 口径，OI-15）。

    界面两侧各半个控制体串联：1/h = dx/(2*k_g) + dx/(2*k_s)，即
    h = 2*k_g*k_s / (dx*(k_g+k_s)) = (2*k_g/dx) * k_s/(k_g+k_s)。
    缺省 `gas`（2*k_g/dx）是 k_s -> inf 的极限（只算气侧半格热阻）；
    `series` 把固相半格热阻补上，接触热阻仍不在模型内。
    单位：k [W/(m K)]、dx [m] -> [W/(m^2 K)]。
    """
    k_gas = max(float(k_gas), 1e-30)
    k_solid = max(float(k_solid), 1e-30)
    return 2.0 * k_gas * k_solid / (float(dx) * (k_gas + k_solid))


@ti.func
def series_interface_factor(k_gas, k_solid):
    """h_series / h_gas = k_s/(k_g+k_s)（无量纲，ti.func）。

    `hA` 是面导热 A*h；串联只乘在 h 上（A 不变）。k_s=0 时界面无固相导热
    -> 0（绝热，R16 语义下由配置校验兜住）；k_s->inf 时->1（退回缺省口径）。
    """
    return ti.max(k_solid, 0.0) / ti.max(k_solid + k_gas, 1e-30)


@ti.func
def fluid_capacity_m(tf, i):
    """Fluid mass-specific heat capacity [J/(kg*K)]: CONSTANT/POLYNOMIAL/NASA7/MIXTURE."""
    cm = 0.0
    if ti.static(tf.capacity_model == THERMO_MODEL.CONSTANT):
        cm = tf.cm
    elif ti.static(tf.capacity_model == THERMO_MODEL.POLYNOMIAL):
        T = tf.physical_value(tf.S[i])
        cm = tf.cm_poly[0] + T * (
            tf.cm_poly[1]
            + T * (tf.cm_poly[2] + T * (tf.cm_poly[3] + T * tf.cm_poly[4]))
        )
    elif ti.static(tf.capacity_model == THERMO_MODEL.NASA7):
        T = tf.physical_value(tf.S[i])
        if T < tf.Trange[1]:
            cm = tf.NASA_coef[0][0] + T * (
                tf.NASA_coef[0][1]
                + T * (tf.NASA_coef[0][2] + T * (tf.NASA_coef[0][3] + T * tf.NASA_coef[0][4]))
            )
        else:
            cm = tf.NASA_coef[1][0] + T * (
                tf.NASA_coef[1][1]
                + T * (tf.NASA_coef[1][2] + T * (tf.NASA_coef[1][3] + T * tf.NASA_coef[1][4]))
            )
        cm *= R
    elif ti.static(tf.capacity_model == THERMO_MODEL.MIXTURE):
        if ti.static(tf.LBM.chemistry):
            T = tf.physical_value(tf.S[i])
            for specie in ti.static(list(tf.LBM.species)):
                if ti.static(not specie.fix):
                    cm += specie.capacity_m(T) * specie.S[i]
    return cm



@ti.func
def solid_diff_coefficient(ts, i):
    """Solid thermal diffusivity in lattice units.

    CONSTANT: alpha*dt/dx²; DERIVED: kappa/(rhos_ref*cp)*dt/dx² (ts = TemperatureSolid)."""
    D = 0.0
    if ti.static(ts.thermal_diff_model == THERMAL_DIFF_MODEL.CONSTANT):
        D = ts.thermal_diff * ts.LBM.dt / ts.LBM.dx**2
    elif ti.static(ts.thermal_diff_model == THERMAL_DIFF_MODEL.DERIVED):
        # 冻结表观密度口径（与 LBM_ax/_step_sources.py::_solid_diffusivity 同口径）：
        # 配置的 conductivity 是体相有效导热（Zuk Table 6：k=0.25 与 rho_app=630 配对），
        # 分母取 t=0 表观密度 rhos_ref。换回瞬时分母会因 rhos 随热解下降把 k/(rhos·cp)
        # 抬高 8.5×（颗粒提前"热薄"、中心贴壳）；换回矩阵密度则因 k 是体相有效值而
        # 双重计数 (1−ε)。两种自洽口径数学等价，定案取体相 k + 表观分母；rhos_ref=0 → 地板。
        # `diffusivityDensity: instantaneous`（ax 先有、2D/3D 于 2026-11-22 归口）换回瞬时分母：
        # 这是 P3 焓加权导热必须的分母（源侧与扩散侧同一 C 才可能守恒焓）。
        # 两支各自把 D 完整写一遍：Taichi 只裁掉未选中支的语句，块后的临时量读不到
        # （ax `_step_sources.py:500-501` 记的同一个坑；2026-11-22 这里曾用 `dens` 变量
        # 在两支里赋值，5 s 3D 腿当场 `TaichiNameError: Name "dens" is not defined`）。
        if ti.static(ts.LBM._solid_diffusivity_density_instantaneous):
            D = (
                ts.conductivity(i)
                / ti.max(ts.LBM.rhos[i], ts.LBM.tol)
                / ts.capacity_m(i)
                * ts.LBM.dt
                / ts.LBM.dx**2
            )
        else:
            D = (
                ts.conductivity(i)
                / ti.max(ts.LBM.rhos_ref[i], ts.LBM.tol)
                / ts.capacity_m(i)
                * ts.LBM.dt
                / ts.LBM.dx**2
            )
    return D


@ti.func
def volumetric_heat_capacity_fluid(tf, i):
    """F21/#5/#6 统一口径：TF 相体积热容 = cp(J/kg·K)·ρ（格子密度）。

    三格式统一密度基准（静止格子 ρ≡1 ↔ ρ_ref = 1 kg/m³）；消费方 = 全部 TF 热源归一。

    `thermalPropertiesFluid.capacityDensity: physical` 改用 `_rho_phys(i)`（= 格子 ρ·P0/(R·T)，
    即气体的真实质量密度）——这正是 `LBM_ax._step_sources.fluid_capacity` 在 ax 战役配置里
    的口径（879 K 时 ρ_g = 0.388 ⇒ 同一 cp 下 ax 的体积热容是 2.58 倍）。默认 OFF ⇒ 归档
    2D/3D 腿逐位不变；只有声明了 `gasState` 时加载器才会置 ON（`_rho_phys` 的存在性由此保证）。

    `basic.fluidCapacityVolumetric` 再乘孔隙体积 `eps = 1 - solid`（默认 OFF）：OpenFOAM 把
    气相换热热容建在 `rho_g*Cp_g*phi` 上（volPyrolysis.C:1305），ax 侧默认 ON。2D/3D 过去把
    这个键当"仅轴对称、忽略"，而多孔壳层里气相热容因此按整格算（eps=0.4 时高 2.5×），
    LTNE 交换交给固相的热流随之偏大。同一口径、同一算术，与
    `LBM_ax/_step_sources.py::fluid_capacity` 逐行对齐。"""
    cap = fluid_capacity_m(tf, i) * ti.max(tf.LBM.rho[i], tf.LBM.tol)
    if ti.static(tf.LBM._fluid_capacity_density_physical):
        cap = fluid_capacity_m(tf, i) * ti.max(tf.LBM._rho_phys(i), tf.LBM.tol)
    if ti.static(tf.LBM._fluid_capacity_volumetric):
        cap = cap * ti.max(1.0 - tf.LBM.solid[i], 0.0)
    return cap


@ti.func
def volumetric_heat_capacity_solid(ts, i):
    """TS 相体积热容 = cp_s·rhos（F21/#5/#6 统一口径，见 fluid 版）。

    `capacityReference: true` 改用初始固相质量 rhos_ref 而不是瞬时 rhos，复现 OpenFOAM
    volPyrolysis 的常数容量 rhoCp = rho_*Cp(1-porosity)：壳层不会"热得快、烧得早"。
    默认 false = 逐位不变。"""
    if ti.static(ts.LBM._p_capacity_ref):
        return solid_capacity_m(ts, i) * ti.max(ts.LBM.rhos_ref[i], ts.LBM.tol)
    return solid_capacity_m(ts, i) * ti.max(ts.LBM.rhos[i], ts.LBM.tol)


@ti.func
def solid_capacity_m(ts, i):
    """Solid mass-specific heat capacity [J/(kg*K)]; CONSTANT/POLYNOMIAL/NASA7/MIXTURE."""
    cm = 0.0
    if ti.static(ts.capacity_model == THERMO_MODEL.CONSTANT):
        cm = ts.cm
    elif ti.static(ts.capacity_model == THERMO_MODEL.POLYNOMIAL):
        T = ts.physical_value(ts.S[i])
        cm = ts.cm_poly[0] + T * (
            ts.cm_poly[1]
            + T * (ts.cm_poly[2] + T * (ts.cm_poly[3] + T * ts.cm_poly[4]))
        )
    elif ti.static(ts.capacity_model == THERMO_MODEL.NASA7):
        T = ts.physical_value(ts.S[i])
        if T < ts.Trange[1]:
            cm = ts.NASA_coef[0][0] + T * (
                ts.NASA_coef[0][1]
                + T * (ts.NASA_coef[0][2] + T * (ts.NASA_coef[0][3] + T * ts.NASA_coef[0][4]))
            )
        else:
            cm = ts.NASA_coef[1][0] + T * (
                ts.NASA_coef[1][1]
                + T * (ts.NASA_coef[1][2] + T * (ts.NASA_coef[1][3] + T * ts.NASA_coef[1][4]))
            )
        # NASA7 系数为 Cp/R（无量纲）→ 补气体常数 R 得 J/(mol·K)，与 fluid_capacity_m /
        # specie_capacity_mole 同一约定（固体分支漏乘 R 会让热容小 8.314 倍）。
        cm *= R
    elif ti.static(ts.capacity_model == THERMO_MODEL.MIXTURE):
        if ti.static(ts.LBM.chemistry):
            T = ts.physical_value(ts.S[i])
            # 质量加权平均必须用「分子里那批物种的质量和」作分母（ax 的
            # `fix_mass_weighted` 就是 Σcp_k·S_k / ΣS_k）。原来除以 rhos：rhos 是
            # porosityEvolution 维护的 Σ is_solid FIX S（_evolution_udf.py:230-243），
            # 未开演化/有非固体 FIX 物种时与分子不同源 ⇒ 平均被静默缩放（审计 B5）。
            mass = 0.0
            for specie in ti.static(list(ts.LBM.species)):
                if ti.static(specie.fix and getattr(specie, "is_solid", False)):
                    cm += specie.capacity_m(T) * specie.S[i]
                    mass += specie.S[i]
            denom = mass
            if denom <= ts.LBM.tol:
                # 手工夹具可能没标 is_solid（config 路径在 _config_loader.py:2483 标了）：
                # 退回「所有 FIX 物种 / rhos」的历史口径，避免整格 cp 归零。
                cm = 0.0
                for specie in ti.static(list(ts.LBM.species)):
                    if ti.static(specie.fix):
                        cm += specie.capacity_m(T) * specie.S[i]
                denom = ts.LBM.rhos[i]
            cm /= ti.max(denom, ts.LBM.tol)
    return cm


@ti.func
def quartic_exchange(T, T_amb):
    """``T_amb**4 - T**4`` evaluated so the O(T^4) intermediate is never formed.

    Identity, not an approximation: Ta^4 - T^4 = -(T - Ta)(T + Ta)(T^2 + Ta^2).
    ``Trange`` is a LINEAR MAP and the normalized temperature is stored unclamped, so a
    transient state can leave the band and the direct ``ti.pow(T, 4)`` overflows f32 at
    T ~ 4e4 K -> Inf -> NaN; every factor below is O(T).

    This removes the overflow path ONLY; an unclamped path ALSO needs the volumetric
    radiation source not divided by a near-zero solid heat capacity. Both are in force
    now and must stay together — reverting either re-opens the NaN.
    """
    dT = T - T_amb
    return -dT * (T + T_amb) * (T * T + T_amb * T_amb)


@ti.func
def solid_radiation(ts, i):
    """Volumetric radiative heat source [W/m³].

    SURFACE_UNIFORM: q_vol = εσ·(S/V)·(Tamb⁴ - T⁴), S/V [1/m] = radiation_surface/dx
    (the field stores the dimensionless S/V·Δx), matching the LBM_ax reference."""
    q = 0.0
    if ti.static(ts.radiation_model == RADIATION_MODEL.SURFACE_UNIFORM):
        # quartic_exchange 而非 ti.pow(T, 4)：越界 T 会让 pow 溢出 f32 再被 Inf−Inf 变 NaN。
        T_amb = ts.Tambient[None]
        T = ts.physical_value(ts.S[i])
        quartic = 0.0
        if ti.static(ts.band_reemission):
            quartic = quartic_exchange(T, T_amb)
        else:
            # bandReemission: off -- the band never re-emits (OpenFOAM E = 0), so the
            # driver is Tamb^4 alone.  Routed through quartic_exchange with T = 0 so the
            # O(T^4) intermediate is still never formed (same f32 guarantee as above).
            quartic = quartic_exchange(0.0, T_amb)
        q += (
            ts.emissivity[i]
            * SIGMA
            * ts.radiation_surface[i]
            * quartic
            / ts.LBM.dx
        )
    return q



class ThermalFluidMixin:
    """Python-layer TemperatureFluid defaults/descriptions/wrappers (2D/3D shared).

    Subclasses inherit ``ScalarField`` AND this mixin, then call
    ``self._init_fluid_defaults()`` after ``__init__``; geq5/geq7 stay in the subclass."""

    def _init_fluid_defaults(self):
        self.is_temperature = True  # temperature BC target is the scalar itself (no rho scaling)
        self._D_phys = self.thermal_diff = 3e-5
        self.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.Pr = 0.71
        self.conductivity_model = CONDUCTIVITY_MODEL.CONSTANT
        self.cond = 0.1
        self.cond_poly = [0.0] * 5
        self.capacity_model = THERMO_MODEL.CONSTANT
        self.cm = 1000
        self.cm_poly = [0.0] * 5
        self.Trange = [0.0] * 3
        self.NASA_coef = [[0.0] * 7 for _ in range(2)]

    def description(self):
        des = "Fluid Temperature Field : \n"
        des += "  thermal diffusitivity model : "
        if self.thermal_diff_model == THERMAL_DIFF_MODEL.CONSTANT:
            des += "constant"
        elif self.thermal_diff_model == THERMAL_DIFF_MODEL.PRANDTL:
            des += f"constant Prandtl {self.Pr}"
        elif self.thermal_diff_model == THERMAL_DIFF_MODEL.DERIVED:
            des += "calculated based on the capacity and conductivity"
        else:
            des += "None"
        des += "\n  conductivity model : "
        if self.conductivity_model == CONDUCTIVITY_MODEL.CONSTANT:
            des += f"constant {self.cond}"
        elif self.conductivity_model == CONDUCTIVITY_MODEL.POLYNOMIAL:
            des += f"polynomial {self.cond_poly}"
        elif self.conductivity_model == CONDUCTIVITY_MODEL.MIXTURE:
            des += "mixture"
        else:
            des += "None"
        des += "\n  capacity model : "
        if self.capacity_model == THERMO_MODEL.CONSTANT:
            des += f"constant {self.cm}"
        elif self.capacity_model == THERMO_MODEL.POLYNOMIAL:
            des += f"polynomial {self.cm_poly}"
        elif self.capacity_model == THERMO_MODEL.MIXTURE:
            des += "mixture"
        elif self.capacity_model == THERMO_MODEL.NASA7:
            des += f"NASA7 Trange {self.Trange} coef {self.NASA_coef}"
        else:
            des += "None"
        return des + "\n"

    def __str__(self):
        return self.description()


    @ti.func
    def diff_coefficient(self, i):
        return fluid_diff_coefficient(self, i)

    @ti.func
    def conductivity(self, i):
        return fluid_conductivity(self, i)

    @ti.func
    def capacity_m(self, i):
        return fluid_capacity_m(self, i)

    @ti.func
    def volumetric_heat_capacity(self, i):
        return volumetric_heat_capacity_fluid(self, i)


class ThermalSolidMixin:
    """Python-layer TemperatureSolid defaults/descriptions/wrappers (2D/3D shared).

    Subclasses inherit ``ScalarField`` AND this mixin, then call
    ``self._init_solid_defaults()`` after ``__init__``; lattice fields and geq5/geq7 stay
    in the subclass. ``shapeFactor`` exists only in LBM2D — 3D and LBM_ax refuse the
    setter, so do not "restore parity" by adding unread storage."""

    def _init_solid_defaults(self):
        self.is_temperature = True  # temperature BC target is the scalar itself (no rho scaling)
        self._D_phys = self.thermal_diff = 3e-5
        self.thermal_diff_model = THERMAL_DIFF_MODEL.CONSTANT
        self.thermal_diff = 3e-5
        self.conductivity_model = CONDUCTIVITY_MODEL.CONSTANT
        self.cond = 0.2
        self.cond_poly = [0.0] * 5
        self.capacity_model = THERMO_MODEL.CONSTANT
        self.cm = 1000.0
        self.cm_poly = [0.0] * 5
        self.Trange = [0.0] * 3
        self.NASA_coef = [[0.0] * 7 for _ in range(2)]

    def description(self):
        des = "Solid Temperature Field : \n"
        des += "  thermal diffusitivity model : "
        if self.thermal_diff_model == THERMAL_DIFF_MODEL.CONSTANT:
            des += "constant"
        elif self.thermal_diff_model == THERMAL_DIFF_MODEL.DERIVED:
            des += "calculated base on the capacity and conductivity"
        else:
            des += "None"
        des += "\n  conductivity model : "
        if self.conductivity_model == CONDUCTIVITY_MODEL.CONSTANT:
            des += f"constant {self.cond}"
        elif self.conductivity_model == CONDUCTIVITY_MODEL.POLYNOMIAL:
            des += f"polynomial {self.cond_poly}"
        elif self.conductivity_model == CONDUCTIVITY_MODEL.MIXTURE:
            des += "mixture"
        else:
            des += "None"
        des += "\n  capacity model : "
        if self.capacity_model == THERMO_MODEL.CONSTANT:
            des += f"constant {self.cm}"
        elif self.capacity_model == THERMO_MODEL.POLYNOMIAL:
            des += f"polynomial {self.cm_poly}"
        elif self.capacity_model == THERMO_MODEL.MIXTURE:
            des += "mixture"
        elif self.capacity_model == THERMO_MODEL.NASA7:
            des += f"NASA7 Trange {self.Trange} coef {self.NASA_coef}"
        else:
            des += "None"
        return des + "\n"

    def __str__(self):
        return self.description()


    @ti.func
    def diff_coefficient(self, i):
        return solid_diff_coefficient(self, i)

    @ti.func
    def capacity_m(self, i):
        return solid_capacity_m(self, i)

    @ti.func
    def volumetric_heat_capacity(self, i):
        return volumetric_heat_capacity_solid(self, i)

    @ti.func
    def radiation(self, i):
        return solid_radiation(self, i)
