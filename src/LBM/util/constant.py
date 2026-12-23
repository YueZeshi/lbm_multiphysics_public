"""Physical constants (SI) and `MOLEMASS` (element molar mass, g/mol, uppercase keys).

Engineering approximations; override at the model level for precision.
"""

c = 299792458  # speed of light in vacuum, m/s
G = 6.67430e-11  # gravitational constant
e = 1.602176565e-19  # elementary charge
h = 6.62606957e-34  # Planck constant
NA = 6.0221367e23  # Avogadro constant
me = 9.1093897e-31  # electron mass
mp = 1.67262131e-27  # proton mass
kB = 1.380658e-23  # Boltzmann constant
R = 8.314441  # universal gas constant
F = 96484.56
SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant

# 修正 Eucken 气相导热（OpenFOAM sutherlandTransport 口径）：
#     k = μ·Cv·(EUCKEN_C1 + EUCKEN_C2·R_specific/Cv),  Cv = cp − R_specific
# C1/C2 是 OF `sutherlandTransport::kappa()` 配方系数，不是普适物理常数。单位：k [W/(m·K)]、
# μ [Pa·s]、Cp/Cv/R [J/(kg·K)]；消费者 LBM_ax/_step_sources.py、_eucken.py、_io.py。
EUCKEN_C1 = 1.32
EUCKEN_C2 = 1.77

MOLEMASS = {
    "H": 1.008,
    "HE": 4.0026,
    "LI": 6.94,
    "BE": 9.0122,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "NE": 20.18,
    "NA": 22.99,
    "MG": 24.305,
    "AL": 26.982,
    "SI": 28.085,
    "P": 30.974,
    "S": 32.06,
    "CL": 35.45,
    "AR": 39.95,
    "K": 39.098,
    "CA": 40.078,
    "SC": 44.956,
    "TI": 47.867,
    "V": 50.941,
    "CR": 51.996,
    "MN": 54.938,
    "FE": 55.845,
    "CO": 58.933,
    "NI": 58.693,
    "CU": 63.546,
    "ZN": 65.38,
    "GA": 69.723,
    "GE": 72.63,
    "AS": 74.922,
    "SE": 78.971,
    "BR": 79.904,
    "KR": 83.798,
    "RB": 85.467,
    "SR": 87.62,
    "Y": 88.906,
    "ZR": 91.224,
    "NB": 92.906,
    "MO": 95.95,
    "TC": 98,
    "RU": 101.07,
    "RH": 102.91,
    "PD": 106.42,
    "AG": 107.87,
    "CD": 112.41,
    "IN": 114.82,
    "SN": 118.71,
    "SB": 121.76,
    "TE": 127.6,
    "I": 126.9,
    "XE": 131.29,
    "CS": 132.91,
    "BA": 137.33,
    "LA": 138.91,
    "CE": 140.12,
    "PR": 140.91,
    "ND": 144.24,
    "PM": 145,
    "SM": 150.36,
    "EU": 151.96,
    "GD": 157.25,
    "TB": 158.93,
    "DY": 162.5,
    "HO": 164.93,
    "ER": 167.26,
    "TM": 168.93,
    "YB": 173.04,
    "LU": 174.97,
    "HF": 178.49,
    "TA": 180.95,
    "W": 183.84,
    "RE": 186.21,
    "OS": 190.23,
    "IR": 192.22,
    "PT": 195.08,
    "AU": 196.97,
    "HG": 200.59,
    "TL": 204.38,
    "PB": 207.2,
    "BI": 208.98,
    "PO": 209,
    "AT": 210,
    "RN": 222,
    "FR": 223,
    "RA": 226,
    "AC": 227,
    "TH": 232.04,
    "PA": 231.04,
    "U": 238.03,
}


EPS = 1e-12  # 通用数值地板/容差 (密度/浓度地板、时间/几何/收敛容差)
EPS_RHO = EPS  # 密度/浓度地板（EPS 的别名）
TAU_MIN = 0.5001  # τ 下限：BGK 稳定性要求 τ > 0.5 (ω < 2)

# BGK ω 上限 = 推导值：τ > 0.5 ⇔ ω < 1/TAU_MIN。D2Q9 与 D2Q5 都是 cs² = 1/3 ⇒ τ = 3ν + 0.5，
# 流场与标量是同一个界，不该存成两个数。不得回退成 1.8 之类「留余量」字面量：ν_lu = 0.015
# ⇒ ω = 1.83486 被压到 1.8 会抬高 ν_eff 23.5%。请求值落到界下现在是加载期响亮拒绝，内核
# 不钳位。导出 ν 地板 (TAU_MIN−0.5)/3 = 3.3333e-5 LU，全仓最紧的用例 0.015 余量 450×。
OMEGA_BGK_MAX = 1.0 / TAU_MIN
OMEGA_BGK_NU_FLOOR = (1.0 / OMEGA_BGK_MAX - 0.5) / 3.0
# 可见性仪器：scripts/experiments/ax_bgk_clamp_reachability.py、mrt_omega_cap_headroom.py。
# MRT 剪切率用 `omega = 1.0 / max(tau, TAU_MIN)`（floor τ，不钳 ω），无 MRT 专属上界。
# OMEGA_MRT_MAX RETIRED 2026-10-07（条件 b）：实测不可达（220 个存量 config 中 0 个；max ω
# 1.83486 对阈值 1.95），职责由推导值 OMEGA_BGK_MAX = 1/TAU_MIN 承担；重新引入 MRT 专属
# 余量需要推导（条件 a）。


# D2Q5 标量 ω 上限 = 上面同一个推导值，只作兜底：实测精度界 w* ∈ (1.99013, 1.99703)
# （scripts/experiments/measure_scalar_omega_bound.py），本值松 0.129 %。温度 TF/TS
# 从不被钳（`_step_sources.py` 传 ti.static(not is_specie)）。
OMEGA_SCALAR_MAX = 1.0 / TAU_MIN  # ≈ 1.9996，BGK 标量稳定界的推导值
TAU_SCALAR_MIN = TAU_MIN  # 标量 τ 下限与 BGK 同一个陈述，不再是第二个数

VELOCITY_LIMIT = 0.3  # 流场宏量速度上限 (LU)：u ≥ 0.3 时二次 feq 项 4.5u² 不可忽略
# （cs = 1/√3 ≈ 0.577）；过松弛 (ω>1) 会在数步内指数放大 → NaN。

# SLBM（速度级重构）τ 地板：可断言的重构极限是 ω ≤ 1（τ ≥ 1），1.05 是在极限之上留的
# 5% 余量，不是推导值。构造默认 visco = 1/6 低于本地板导出的 ν 下限 (1.05−0.5)/3 = 0.18333
# ⇒ 默认粘性的 SLBM 实际跑在 1.10× 粘性上（余量造成，不是物理）。请求值落地板下在首次
# 步进时响亮拒绝（_io/_evolution，与 _io._scalar_tau_omega 同一范式），不靠 ti.max 静默改写。
SLBM_TAU_FLOOR = 1.05
SLBM_NU_EFF_FLOOR = (SLBM_TAU_FLOOR - 0.5) / 3.0  # = 0.18333，拒绝文案与门共用

# SLBM 的扩散数拉力 w_pull：`w = min(SLBM_W_PULL_SLOPE * nu_lu, SLBM_W_PULL_CEIL)`，当率集
# 与力权重的参数。三处消费者（`LBM2D/_flow.py` 的 BGK 与 MRT 率集、`common/_ibm.py` 的
# IBM 力权重 W）共用本定义。⚠ 5.98 是 CALIBRATION 标定值、不是推导值（推导值 2*nu_lu，差 3×）；
# 0.95 是稳定性封顶。门 = tests/core/test_slbm_w_pull_single_source.py。
SLBM_W_PULL_SLOPE = 5.98
SLBM_W_PULL_CEIL = 0.95

# 物种库存上限的密度地板：FIX 物种库存 `specie.S` 被本地气相密度封顶
#     S <= ti.max(rho_local, RHO_INVENTORY_FLOOR)
# rho0 = 1 是格子约定；无地板时 O(Ma²) 密度下探会把合法 O(1) 固相库存裁掉 ⇒ 上限变成
# 固相质量汇。门 = tests/core/test_species_inventory_cap_single_source.py。
RHO_INVENTORY_FLOOR = 1.0

# 孔隙率倒数的上限（三格式共用）：`scale = ti.min(1.0 / (eps + EPS), INV_POROSITY_MAX)`，
# eps = 1 − solid 是气相体积分数。它是多孔平衡态二阶层 `4.5(e·u)²·scale − 1.5u²·scale`
# 与 SLBM/Guo 力项里 u²/eps 的放大因子。语义上等价于「孔隙率地板 1e-6」：没有它，一格
# eps → 0 就让 u²/eps 在 f32 里溢出，inf 经 feq 污染整场。**不是物理钳位**——工作域内
# eps 最紧的账在 `tests/axisym/test_ax_porous_advective_guard.py`（约束 ≥ O(1e-2)），
# 离本界 1e4× 以上，所以它只在奇点处接管。
# ⚠ 值 1e6 无推导：取「大到不改变任何可达工况、小到 f32 不溢出（1e6 · 0.3² ≈ 9e4 ≪ 3.4e38）」。
# 此前 16 处裸字面量（2D 7 / 3D 6 / ax 3），门 =
# `tests/core/test_inv_porosity_max_single_source.py`（全树无裸 `min(<expr>, 1e6)`）。
INV_POROSITY_MAX = 1e6

# 绝对压力地板 [Pa]：`ledger_p_abs` 的仿射映射 `p_abs = P0 + k_pa*(rho_lattice − 1)`
# 只能通过非物理瞬态（负密度过冲）走到非正，而 `rho_g = p/(R T)` 一旦拿到负压就毒化
# 下游所有质量源换算。1.0 Pa 远低于任何声明参考压（~1e5 Pa），是**奇点守卫不是物理钳位**。
# 消费者：`common/_pressure_ledger.py::ledger_p_abs`（2D 与 ax 共用，R13）。
P_ABS_FLOOR = 1.0

# vdW 共体积分母地板（仅 2D `eos_force`）：denom = ti.max(1.0 − b*rho_nb, VDW_COVOLUME_FLOOR)
# 没有地板，任何一格密度逼近 ρ = 1/b 就在 f32 里除零，inf/NaN 经力项污染整场 ⇒ 奇点
# NaN 守卫，不是物理钳位（地板上压力被界在 333.3·ρ）。值 1e-3 无推导：小到不影响工作域、
# 大到不产生 inf。门 = tests/core/test_vdw_covolume_floor_single_source.py。
VDW_COVOLUME_FLOOR = 1e-3

# Bouzidi 壁面插值权重 q 的边界（2D/3D 曲面壁）：
#     q = ti.min(BOUZIDI_Q_CEIL, ti.max(BOUZIDI_Q_FLOOR, 1 − solid))
# 按 f_miss = q·f_opp(本格) + (1 − q)·f_opp(邻格) 插值。消费者：`LBM2D/_bchandler.py`
# （曲面壁与 AA-NEBB 两条通道）与 `LBM3D/_bchandler.py`。q 是插值权重不是物理量，
# 钳在 (0,1) 内使两项都不消失；体素化 solid 在边界格常恰为 0/1 ⇒ 这道钳位是活的。
# 两个界值无推导。门 = tests/core/test_bouzidi_q_bounds_single_source.py。
BOUZIDI_Q_FLOOR = 0.01
BOUZIDI_Q_CEIL = 0.99

# 2D inlet_flow 的比例松弛增益（唯一在跑的入流闭环控制）：`update_bc_kernel` 每步只把边界
# 速度朝目标流量推 a：coef = flow_BC[0] / Σ_jk (rho[0,j,k] * v[0,j,k][0])；
# v_bc = (a*coef + 1-a)*v[1,j,k]。
# 2D 的 flow_kp/flow_ki PI 族没有任何内核读，3D 读了但全仓无人赋值 ⇒ 两侧都是死的。
# 0.01 是手调松弛率，无推导。门 = tests/core/test_inlet_flow_control_is_not_wired.py。
INLET_RELAX_GAIN = 0.01


# D2Q5 反向方向映射：q → LR[q]（0=静止, 1→3, 2→4）
D2Q5_LR = (0, 3, 4, 1, 2)


# `outputControl.vtk.interval` 的口径是物理秒。本仓「这一腿故意不要场」的写法是给一个
# 远大于任何 run 的巨值（探针/诊断腿省磁盘省时间），该约定同时被
# `scripts/experiments/fix_vtk_interval_cadence.py` 与语料门 `tests/misc/test_vtk_interval_cadence.py`
# 遵守；落在 (run, 1e6) 之间的值一律按「单位写错」处理并由 `app.vtk_cadence_advice` 报 ERROR。
VTK_INTERVAL_SUPPRESSION = 1e6  # s
