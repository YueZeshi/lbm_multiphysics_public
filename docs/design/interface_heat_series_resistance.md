# 气固界面换热的串联热阻（已实现：opt-in 开关）

**状态**：implemented（2026-11-30）。开关 `thermalPropertiesSolid.interfaceConductance: gas|series`，
缺省 `gas` 与旧算术逐位相同；`series` 是 opt-in。实施记录与读数见
`tests/docs/experiments/boundary_heat_unification_2026-11-30.md`。

> **验收口径不变**：任何一个验收算例从 `gas` 切到 `series`，都会改变界面 `h` 与固相升温，
> `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md` §5.65 的四个判据（C1/C2 + t879）
> 必须在该算例上**重新预注册**后才能当判据；旧 `X = 40.03/53.135` 不能与 `series` 读数直接对照。
> 本条只是把「是否加固相半格热阻」变成显式配置，不替任何判据做决定。

## 1 历史现状（`gas` 臂 = 缺省）

气固共享面的面热导只有气侧半格：

```
hA = 2*k_g/dx * dx^2 = 2*alpha_g*Cv_g*dx
```

代码位点：

| 格式 | 位点 | 说明 |
|---|---|---|
| 3D | `src/LBM/LBM3D/_evolution.py:1205`（`_solid_face_heat`） | `_h_a = 2.0 * _alpha_g * _cv_g * self.dx`；每个 `solid>=1` 面一份，气/固两侧各记反号；`series` 时乘 `series_interface_factor(k_g, k_s)` |
| ax | `src/LBM/LBM_ax/_step_sources.py:1418`（`_interface_exchange_energy`） | 同一道算术（3D docstring 明写 parity）；`h` 可被 `flowProperties.solidInterfaceH` 覆盖（显式值优先于 `series`） |
| 2D | `src/LBM/LBM2D/_interface_heat.py`（`_solid_face_heat`） | 2026-11-30 补上同一通道（B1 的 2D 版）；`hA = 2*alpha_g*Cv_g`（单位深度），`series` 同一因子 |

> 历史说明：2026-11-18 的 B1 只落 3D/ax（CHANGELOG 记「2D 不属同一缺陷」）。2026-11-30 的
> 边界热统一把 2D 的 `solid>=1` 固壁⇄气格面通道补齐，并让三格式共用同一个 `series` 因子；
> 2D 的缺省 `gas` 对「无 `solid>=1` 气邻面」的算例 census=False、整支不 launch（逐位不变）。

## 2 提议的算术

两个格心之间的一维串联热阻 = 两侧半格之和：

```
R   = dx/(2*k_g) + dx/(2*k_s)
h   = 1/R = 2*k_g*k_s / (dx*(k_g + k_s)) = h_gas / (1 + k_g/k_s)
```

`k_s` 取固相格自己的 `TS.conductivity(is_)`（随 char 化下降，`0.2046 -> 0.0936` W/(m·K)），
`k_g` 仍取气侧 `_alpha_g*Cv_g`。量级（§5.65.2）：对木料偏高 +31 %、对 char 化固相偏高 +67 %。

## 3 配置键（已实现）

`yaml
thermalPropertiesSolid:
  interfaceConductance: gas      # 缺省 = 旧的纯气侧半格，逐位不变
  # interfaceConductance: series # 串联热阻：h = h_gas * k_s/(k_g + k_s)
`

- 缺省 gas 保证历史算例物理不变（R16/R55）；series 是 opt-in。
- 未知值响亮报错并点名两个合法值（src/LBM/config/_config_loader.py 的
  load_thermal_properties_solid；src/LBM/config/_config_validator.py::_validate_thermal_section
  让 --check-config 也报 error）。三格式都接受 series（2D 现在有面通道）。
- 与 ax 既有的 lowProperties.solidInterfaceH：显式 h 覆盖优先于 series
  （用户给了数值就不再猜），同配时加载器打印信息行。

## 4 门（已全部落地）

| 腿 | 文件 | 说明 |
|---|---|---|
| host 恒等式 + k_s→inf 极限 + loader/validator 契约 | 	ests/core/test_thermal_series_interface.py（fast） | 调和平均 1/(dx/2k_g + dx/2k_s)、k_s→∞ 退化为 2k_g/dx、非法值 raise、缺省不动开关 |
| 2D 解析 booking | 	ests/scalar/test_series_interface_2d.py（slow） | h_a=h_series*DX、c=cv*DX²；两侧反号且逐位对消；比值含解析衰减因子 |
| 3D 解析 booking | 	ests/scalar/test_series_interface_3d.py（slow） | h_a=h_series*DX²、c=cv*DX³；同上 |
| ax 解析 booking + fixedWall | 	ests/axisym/test_series_fixedwall_ax.py（slow） | 环几何 2=(r_g+r_s)/2*dx；fixedWall 盖章/水库通量/零双计/20 步 |
| 2D 面通道（gas 臂） | 	ests/scalar/test_2d_solid_face_heat.py（slow） | 解析 q、两侧对账、40 步升温、ixedWall 后 census False |
| 2D fixedWall 盖章 | 	ests/scalar/test_2d_fixed_wall_stamp.py（slow） | 钉住零漂移、气侧升温、未 flag 床缓慢升温 |
| 3D/ax fixedWall 契约 | 	ests/core/test_fixed_wall_temperature_flag.py（fast） | 已扩到三格式：flag 语义/零格/形状/多 zone/K 非正/无温度模块/loader |

「缺省 gas 逐位不变」证据：3D 	est_3d_solid_face_heat.py 与 2D 	est_2d_solid_face_heat.py
仍断言 q = ΔT·h_gas·A·dt·(1−e^−a)/a（h_gas=2k_g/dx），两门在 series 代码路径加入后仍绿；
	i.static(False) 分支只做编译期剪枝。

## 5 落地记录（2026-11-30）

1. host 纯函数 series_interface_conductance / @ti.func series_interface_factor
   落在 src/LBM/common/_thermal_base.py（R13：三格式同一道算术）。
2. 3D _solid_face_heat、ax _interface_exchange_energy、2D 新模块
   src/LBM/LBM2D/_interface_heat.py 同一次改动接入 series（缺省 False）。
3. 2D 的 solid>=1 固壁⇄气格面通道（B1 的 2D 版）同时补齐，ixedWall 的 2D/ax 盖章
   与「面通道跳过墙格」一并实现；geometry.<zone>.fixedWall 现在是三格式公共能力。
4. 判据腿（C1/C2 + t879）**未重跑**：只有把某个验收算例显式切到 series 时才需要重预注册，
   本改动没有改任何验收算例的配置。

## 6 后续

- 若决定把验收臂切到 series：先量 §5.65.4 的 Q1/Q2（界面份额、真实 k_g），再重预注册四个判据。
- 2D 面通道对「有 solid>=1 气邻面」的 2D 算例是行为变化（B1 语义）；语料里若出现这类算例，
  需按 R88 的解析接触面积重核（与 B1 的退役条件相同：面通量按 dx² 记账 → 按解析接触面积）。
