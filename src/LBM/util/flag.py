"""Model switch and configuration enum collection.

All physical/numerical model enums live here, avoiding magic numbers.
"""

from enum import IntEnum


class VISCOSITY_MODEL(IntEnum):

    NONE = 0
    CONSTANT = 1
    SUTHERLAND = 2
    MIXTURE = 3


class PORO_MODEL(IntEnum):

    SPHERICAL = 0
    DARCY = 1
    DARCYFORCHHEIMER = 2
    DARCY_HIGH = 3          # 大 Darcy 隐式阻力（2D/3D AB 专属）：阻力经 Guo 力通道
                            #  隐式注入（梯形中点速度取值），任意 coef 无条件稳定；
                            #  显式力与恢复修正均不参与（防双计数）；SLBM/AA/ET 显式拒绝。
    ERGUN = 4               # 与 SPHERICAL 显式同义词（Ergun 填充床公式：Kozeny-Carman
                            #  渗透率 + E=1.75/C=150 惯性项），内核分支等价。


class CONDUCTIVITY_MODEL(IntEnum):

    NONE = 0
    CONSTANT = 1
    POLYNOMIAL = 2
    MIXTURE = 3
    EUCKEN = 4          # 修正 Eucken（OpenFOAM sutherlandTransport 口径）：
                        # k = μ(T)·Cv(T)·(1.32 + 1.77·R_specific/Cv(T))，仅 LBM_ax
                        # 实现（_step_sources._fluid_diffusivity）。


class THERMO_MODEL(IntEnum):

    NONE = 0
    CONSTANT = 1
    POLYNOMIAL = 2
    NASA7 = 3
    MIXTURE = 4
    FUNC = 5            # 用户自定义函数物性（set_specie_capacity_func 注入）：唯一能
                        # 表达任意 cp(T, 状态) 的通道，但内核无消费者 ⇒ setter 显式拒绝。


class THERMAL_DIFF_MODEL(IntEnum):

    NONE = 0
    CONSTANT = 1
    DERIVED = 2
    PRANDTL = 3


class DIFF_MODEL(IntEnum):

    NONE = 0
    CONSTANT = 1
    SCHMIDT = 2


class SPECIE_UNIT(IntEnum):

    MASS = 1
    MOLE = 2


class REACTION_TYPE(IntEnum):

    ARREHNIUS = 0   # 阿伦尼乌斯公式（幂律质量作用速率律）
    LMH = 1         # Langmuir–Hinshelwood：速率 = k(T)·φ_ads/(1+K·φ_ads)，
                    # 一阶吸附物种（第一反应物），饱和常数 K。


class FLUID_STATE_EQUATION(IntEnum):

    COMPRESSIBLE = 0    # 可压缩（密度变化）：平衡态乘 ρ、恢复态 v 除 ρ；等温弱可压缩
                        # 理想气体 p = cs²ρ。黏度**不随 EOS 变**：visco 记的就是运动 ν_LU，
                        # tau 不再除 ρ（2026-11-26 审计，与 ax `_mu_lu` 同一本书）。
    IDEAL_GAS = 0       # 弃用别名（旧名，同一成员）：YAML 里 "ideal_gas" 仍接受（一次性告警）。
    INCOMPRESSIBLE = 1
    VANDERWAALS = 2     # 范德华 p = ρRT/(1−bρ) − aρ²（格子单位，等温）。有效压力走 Guo
                        # 施力路线：非理想压差经格点梯度进力项 F = cs²∇ρ − ∇p，a=b=0 时
                        # 与 COMPRESSIBLE 逐位一致。静水平衡斜率比连续体 ODE 平（Guo 权重
                        # (1−ω/2) 只乘力项，留 O(ω∇ρ) 伪项；实测 2% 吻合）。未接 SLBM。


class RADIATION_MODEL(IntEnum):

    NONE = 0
    SURFACE_UNIFORM = 1 # 均匀温度各向同性辐射（已实现，set_radiation）
    REAL_RADIATION = 2  # 预先烘焙的真实辐射（set_radiation 未接线，选中会被拒绝）
    P1_APPROACH = 3     # 未实现（无内核分支，set_radiation 会拒绝），纯占位成员
    ROSSELAND = 4       # 光学厚极限辐射扩散近似（2D/3D/ax）：q_r = -k_rad·∇T，
                        #  k_rad = 16σn²T³/(3β_R)，β_R 由 set_radiation(dp) 按粒径给出。


class ForceModel(IntEnum):

    NONE = 0
    GUO = 1
    # 单相 NS 体积力的二阶精确标准方案就是 Guo（Guo et al. 2002 PRE：权重 1−ω/2 +
    # 未偏移平衡态速度），本仓库的有效粘度修正也基于它；其余方案面向多相/相变。


class BC(IntEnum):
    """Generic scalar field boundary condition type."""
    # 映射：periodic=周期、fixedValue=Dirichlet、zeroGradient=Neumann(零梯度)、
    # convective=Robin、noSlip=组合 Dirichlet。枚举即基础边界的工程组合。

    periodic = 0
    zeroGradient = 1
    fixedValue = 2
    convective = 3
    noSlip = 4


class BC_FLOW(IntEnum):
    periodic = 0
    inlet = 1
    outlet = 2
    # `outlet` 的别名（同值 2）：配置串 "outlet" 与 "outlet_pressure" 都映射到这里，
    # 内核同样按零梯度出流处理；显式别名避免重复 IntEnum 成员。
    outlet_pressure = outlet
    wall = 3
    symmetric = 4
    inlet_flow = 5
    outlet_convective = 6
    axis = 7  # Axisymmetric axis (specular reflection, u_r=0)
    pressure_inlet = 8  # Fixed-density pressure inlet (NEBB/Zou-He)


class BC_MODEL(IntEnum):

    NONE = 0
    NEE = 1
    NEBB = 2
    ES = 3
    REGULARIZED = 4
    BOUZIDI = 5  # Interpolated bounce-back (curved walls)


# Valid ``boundaryCondition.<face>.flow.type`` strings — single source of truth for
# the loader (``_config_loader._load_flow_bc``) and the config validator; a leaf
# module (imports only ``enum``) so ``--check-config`` needs no Taichi. An unknown
# value is an ERROR on both paths, never warn-and-default: a typo that only warns
# leaves the face at the constructor default and runs to completion as a wall.
FLOW_BC_TYPES = (
    "inlet",
    "outlet",
    "outlet_pressure",
    "inlet_flowrate",
    "wall",
    "symmetric",
    "periodic",
    "outlet_convective",
    "axis",
)

# Valid ``basic.precision`` strings — single source of truth for the loader, the
# memory estimator (``run.preflight``) and the config validator. An unknown value
# is an ERROR, not a fallback to f32: radiation source terms lose 80-90% of their
# accuracy at f32, so a silent downgrade runs the whole simulation at the wrong
# precision while ``--check-config`` exits 0.
PRECISION_F64 = ("f64", "double", "float64")
PRECISION_F32 = ("f32", "float32", "single")
PRECISION_TYPES = PRECISION_F32 + PRECISION_F64


def normalize_precision(value) -> str:
    """Return ``"f64"`` or ``"f32"`` for a declared ``basic.precision``.

    Raises ``ValueError`` outside :data:`PRECISION_TYPES`, never resolves to f32.
    """
    token = str(value).strip().lower()
    if token in PRECISION_F64:
        return "f64"
    if token in PRECISION_F32:
        return "f32"
    raise ValueError(
        f"basic.precision={value!r} is not a supported precision: use one of "
        + ", ".join(PRECISION_TYPES)
    )


class IBM_MODEL(IntEnum):
    """Immersed Boundary Method (IBM) model selection (DIRECT_FORCING only)."""

    NONE = 0
    DIRECT_FORCING = 1


class COLLISION_MODEL(IntEnum):

    BGK = 0
    MRT = 1


class STREAMING_MODEL(IntEnum):
    """Streaming mode: AB=0 dual-buffer (f+F), AA=1 single-array alternating,
    ET=2 esoteric twist, SLBM=3 no distribution function (ρ,u only)."""

    AB = 0
    AA = 1
    ET = 2
    SLBM = 3


class TEMPERATURE_PROFILE(IntEnum):
    """Boundary temperature evolution profile.

    Not one PIECEWISE_LINEAR: LINEAR_RAMP clamps at T_end, CONSTANT_RATE is
    unbounded and STEP is a discontinuity.
    """
    FIXED = 0  # Constant value, set by s_BC
    LINEAR_RAMP = 1  # Linear ramp: T(t) = T_start + rate * t, clamped at T_end
    # 多段阶跃不支持：PIECEWISE_LINEAR 只覆盖连续段。
    STEP = 2  # Step: t < t_step → T_start, t >= t_step → T_end
    CONSTANT_RATE = 3  # Constant rate: T(t) = T_start + rate * t (no clamping)
    PIECEWISE_LINEAR = (
        4  # Multi-segment linear: set segment list via set_T*_temperature_profile_segments()
    )
