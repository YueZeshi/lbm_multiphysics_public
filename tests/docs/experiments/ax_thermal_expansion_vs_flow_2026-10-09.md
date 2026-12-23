# 不均匀温度对流场的影响（ax）：默认不产生流，唯一的膨胀开关实测不可用

Date:.  Branch `develop` @ `96f09c8e` + 本文件与那道新门。
Case: `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1.yaml`
(53 x 300、DX = 1 mm、DT = 5e-3 s、`porousModel: darcy-high` + `darcy: 6.0e10`、壁温 688 K、
颗粒初温 305 K)。仪器：`scripts/experiments/ax688_pyro_long_canary.py`（已对照 `--verify`
锚点校准）+ 新门 `tests/axisym/test_ax_thermal_pressure_coupling.py::test_strong_thermal_contrast_at_the_density_anchor_stays_finite`。

## 0. 一句话

**非均匀温度目前不驱动 ax 流场**：`eos` 在 AB-strict 上惰性、ρ 从不按 T 闭合、无浮力项。唯一
试图表达"热膨胀推流"的开关 `flowProperties.thermalPressure.TRef` **实测不可用**——把它按族内
自己的密度锚点（`P0/R = 341.25 K`，与 `gasState.referencePressure` 同一口径）武装到生产算例上，
**t = 1.25 s（250 步）就 NaN**，而同一算例开关 OFF 时 10 000 步正常；小夹具（16×32、f64）
**20 步**复现，且**多孔 Darcy 阻尼并不救它**（porous=True 第 19 步、False 第 20 步）。
机理不是"系数写错"：该力以 `cs²∇(ρ(1−θ))` **当加速度**注入，格点单位下每步注入 O(0.1) LU 的
速度而**没有任何体积源与之平衡** ⇒ 自由加速到可压缩极限。真实的"热膨胀驱动流动"是**体积源**
问题，体力只在**有重力**时才是正确模型（浮力），而本求解器既无 g 也无 β。

## 1. 现有三条 T→流场通道的现状

| 通道 | 位置 | 默认 | 它实际表达什么 |
|---|---|---|---|
| `gasState` → `_rho_phys = ρ_lat·P0/(R·T)` | `_core.py:996-1034`，唯一消费点 = 产气质量源换算（`_evolution.py:139-142`） | **ON**（本配置已声明） | 只表达"**新生**气体占多大体积"（= OF 的 `div u = mdot/ρ_g(T)`）；**加热已有气体不膨胀** |
| `thermalPressure.TRef` → `_thermal_pressure_acc` | `_flow.py:363-400`，并入 `_acceleration` / `_acceleration_at_velocity` | **OFF** | 试图表达整场的理想气体压强梯度；实测不可积分（§2） |
| `eos` | `_core.py:299` 写死 INCOMPRESSIBLE；只有 Guo 半步助手与 SLBM 读它 | 惰性 | ρ **不是** T 的函数 ⇒ 无热膨胀、无浮力 |

## 2. 实测

**(a) 生产算例 A/B（同 canary、同 DT、唯一差别是该开关）**

| 臂 | step-0 `u_max` | index 5000 | 结局 |
|---|---|---|---|
| OFF（默认） | 0.05000 | 0.08066 / T_c 661 K / gas 99.65 % | 10 000 步通过 |
| ON（TRef = 341.25 K） | 0.04961 | — | **NaN，t = 1.25 s（index 250 已非有限）** |

装载已核实：`_thermal_T_ref` = 0.0（OFF）/ 341.25（ON）。

**(b) 小夹具复现（16×32、f64、冷内部 305 K + 外侧 3 行 688 K 热带）**

| 夹具 | 结局 |
|---|---|
| TRef 不武装 | 200 步 `|v|max` ≈ 2e-9（稳） |
| TRef = 341.25、纯流体 | **step 20 非有限** |
| TRef = 341.25、**多孔** | **step 19 非有限** |

⇒ Darcy 阻尼**不**镇住它。这与生产算例（多孔、darcy-high 6e10）250 步 NaN 一致：那边强对比是
由壁面 BC 逐步扩散形成，所以炸得晚一些。

**(c) 既有门的读数（本树上）**：`tests/axisym/test_ax_thermal_pressure_coupling.py`
**4 passed / 1 xfailed（126.8 s）** —— 前四条（默认关+键武装、无温度模块拒绝、均匀 T 短窗
<1e-4、热→冷界面对流方向）全绿；新增的强对比腿以 **strict xfail** 归档。

## 3. 机理与量级（为什么不是"把系数调小"）

- **格点量级**：`a = cs²∇(ρ(1−θ))`，本例 θ 从 305/341.25 = 0.894 到 688/341.25 = 2.016
  ⇒ `|Δ(1−θ)| ≈ 1.1`；`Δx = 1` 格 ⇒ `a_LU ≈ (1/3)·1.1/1 ≈ 0.37 LU/step²`（夹具上跨 3 格
  约 0.12）。**每步注入 O(0.1) LU 的速度**，几十步就把流推到可压缩极限 ⇒ NaN。
- **物理量级**并不荒谬：`a_phys = a_LU·dx/dt² = 0.12 × 40 ≈ 5 m/s²`，正是自然对流的量级。
  ⇒ 所以问题不是"力写大了"，而是**模型形式不对**：自由体力没有被任何东西平衡；真实过程里
  压强会自适应，使**速度保持小**而**体积增长** —— 那是**体积源**，不是体力。
- **体力在什么情况下才是对的**：有重力时（浮力 `ρgβΔT`），而本求解器没有 g、没有热膨胀系数 β。

## 4. 正解路径（本次未做，与已登记项合流）

1. **体积源**：把"产气体积"与"热膨胀"都写成 `div u` 的源 —— `div u = mdot/ρ_g(T)
   − (1/ρ)·Dρ/Dt|_T`，用**不可压投影**（已有的 `pyroVolumeProjection` 是它的产气半边，默认
   OFF 且实测 t = 25 s NaN；热膨胀半边尚不存在）。
2. 与之配套：`eos` 让 ρ 真正成为 T 的函数（或显式声明 T→ρ 的闭合），否则体积源里的
   `Dρ/Dt|_T` 无处来。
3. 这正是配置里自己写的挂账项："**突破该上限需要体积源/不可压投影（即挂账的 incompressible
   EOS 开发）**"。⇒ **不要**给这个体力加限幅：限幅只会把发散压成慢发散，且把一个"模型形式
   错"的问题伪装成"数值参数"问题。
4. **跨格式**：`_thermal_pressure_acc` 的 docstring 声明与 2D/3D 的 `thermal_pressure_force`
   同构 ⇒ 2D/3D 在**强对比 + 物理锚点**下是否同样不可积分**未测**，登记。

## 5. 登记

1. 新门的摘除条件写在 xfail reason 里：体积源/不可压投影落地后该腿 XPASS ⇒ 必须摘标记。
2. 模块 docstring 覆盖的是"**均匀场 ulp 种子**被轴行模态放大"这一族；本次测到的是**另一族**
   （真实强对比下的不可积分），两者都在门文件里，别混引。
3. 作者已登记的另一项仍在：宏量重构的 Guo 半步偏移只读 uniform `ext`，热压强力的半步修正
   未入重构（二阶细化）。
4. 本报告用的 `TRef = 341.25 K` 是**族内密度锚点**（`P0/R`，N2 的 R = 296.9 J/kgK），与
   `gasState.referencePressure` 同口径；选别的锚点只改变力的整体标度，不改变"不可积分"这一
   结论（夹具上 `|Δ(1−θ)|` 始终 O(1)）。

## 6. 道次

`compileall` EXIT=0；门文件 `4 passed / 1 xfailed (126.8 s)`；生产算例两臂各 10 000 步
（OFF 175 s；ON 在 250 步内非有限）；小夹具三腿（OFF 200 步、armed 20 步、armed+porous 19 步）。
改：`tests/axisym/test_ax_thermal_pressure_coupling.py`（+1 条 strict-xfail 腿）；新增本报告。
