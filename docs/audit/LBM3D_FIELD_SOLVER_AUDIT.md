# LBM3D 各物理场求解合理性代码审计报告

> 仓库：`D:/yzs/lbm`  
> 审计基线：分支 `feat/ax-strict-axisym`，HEAD `69f48bc`，包含当前未提交工作树修改  
> 审计范围：`src/LBM/LBM3D/`、`src/LBM/common/`、`src/LBM/app.py` 及相关测试和历史审计记录  
> 审计方式：源码逐行审查、工作树 diff、Python `compileall`、`git diff --check`；未修改求解器源码  
> 运行限制：当前 Python 环境缺少 `taichi`，未完成 Taichi JIT 或数值算例执行  
> 结论状态：**当前工作树不建议合入，不适合直接用于定量研究结果**

---

## 1. 执行摘要

LBM3D 的基础数值框架总体成立：

- 流场采用标准 D3Q19；
- 流体温度、固体温度及非固定组分采用 D3Q7；
- D3Q19 的速度集、权重和反向方向映射正确；
- D3Q7 满足 `cs²=1/4`，扩散关系 `tau=4D_lu+0.5` 正确；
- AB、AA、SLBM 三类推进链路均已建立；
- 双温、组分输运、Arrhenius 反应、反应热、辐射和多孔阻力已有耦合实现。

但当前实现存在两个确定的阻断错误，以及多项影响边界正确性、扩散物性、质量守恒和能量守恒的高风险问题。

### 1.1 配置级结论

| 配置 | 审计判断 |
|---|---|
| D3Q19 + AB + BGK + NEE | 基础路径基本合理，推荐作为当前流场基线 |
| D3Q19 + AB + MRT | 框架合理，但外力及定量一致性仍需回归 |
| D3Q19 + AA + NEE | 周期域可用；壁面流存在已知 0.3–0.7% 偏差 |
| AA + NEBB | 不建议使用，历史通道算例已有发散记录 |
| D3Q7 + AB + BGK 温度 | 基础模型合理，但低扩散稳定性和纯固体热源路径有问题 |
| D3Q7 + AA | 非周期边界、固液界面和源项时序存在高风险 |
| AA + MRT + thermal | **当前不可用：TS 碰撞调用参数错误** |
| 3D species BGK | **配置扩散率被 MRO 屏蔽，定量结果不可信** |
| chemistry interval > 1 | **当前语义错误，会重复施加多步反应量** |
| 一阶单反应物化学 | 在受限质量系数约定下可用 |
| 一般多反应物/摩尔反应网络 | 当前 analytical 路径不严格 |
| surfaceConvection 配置 | **当前 API 被破坏，无法可靠加载** |

---

## 2. 审计范围与求解链路

### 2.1 流场

主要文件：

- `src/LBM/LBM3D/_initialize.py`
- `src/LBM/LBM3D/_collision.py`
- `src/LBM/LBM3D/_evolution.py`
- `src/LBM/LBM3D/_boundary.py`
- `src/LBM/LBM3D/_bchandler.py`
- `src/LBM/LBM3D/_slbm.py`

AB 链路：

```text
collision + source + streaming
  -> Bouzidi/NEBB post-stream BC
  -> flow macro recovery
  -> scalar macro recovery
  -> NEE/regularized correction
  -> flow macro resynchronization
```

入口见 `src/LBM/LBM3D/_evolution.py:858-874`。

AA 链路：

```text
AA flow collide/stream
  -> AA scalar collide/stream
  -> source generation
  -> AA boundary correction
  -> parity toggle
  -> scalar macro recovery
```

入口见 `src/LBM/LBM3D/_evolution.py:175-197,513-566`。

### 2.2 温度场

- TF：流体温度，随局部流速对流；
- TS：固体温度，平衡态速度应为零；
- 双温换热通过 `exchangeCoef * exchangeSurface * (TF-TS)` 耦合；
- 辐射和反应热写入 `TF.dS/TS.dS`。

主要文件：

- `src/LBM/LBM3D/_thermal.py`
- `src/LBM/LBM3D/_scalarField.py`
- `src/LBM/LBM3D/_step_sources.py`
- `src/LBM/common/_thermal_base.py`

### 2.3 组分和化学场

- 非 FIX 组分：D3Q7 对流扩散；
- FIX 组分：格点局部固相存量；
- `raw_S`：输运的原始浓度；
- `S`：归一化组分比例；
- 反应源、反应热和流场密度源由 `Reactions.update_dS` 统一生成。

主要文件：

- `src/LBM/LBM3D/_chemical.py`
- `src/LBM/common/_specie_base.py`
- `src/LBM/common/_reaction_base.py`

---

## 3. 已确认合理的实现

### 3.1 D3Q19 离散正确

速度集定义于 `src/LBM/LBM3D/_initialize.py:120-138`，权重定义于 `140-158`：

\[
w_0=\frac13,\qquad w_{axis}=\frac1{18},\qquad w_{diag}=\frac1{36}.
\]

反向方向映射定义于 `src/LBM/LBM3D/_core.py:157`，与速度方向配对一致。

流场黏性关系为：

\[
\tau_f=3\nu_{lu}+\frac12,
\]

见 `src/LBM/LBM3D/_evolution.py:1469-1470`，符合 D3Q19 的 `cs²=1/3`。

### 3.2 D3Q7 标量离散正确

速度和权重定义于 `src/LBM/LBM3D/_initialize.py:160-174`：

\[
w_0=\frac14,\qquad w_{1\ldots6}=\frac18,\qquad c_s^2=\frac14.
\]

因此：

\[
D_{lu}=\frac14(\tau_s-\tfrac12),\qquad
\tau_s=4D_{lu}+\frac12.
\]

代码关系见 `src/LBM/LBM3D/_scalarField.py:101-105`。

物理扩散率换算：

\[
D_{lu}=D_{phys}\frac{\Delta t}{\Delta x^2},
\]

温度路径见 `src/LBM/common/_thermal_base.py:20-42,112-131`，组分路径见 `src/LBM/common/_specie_base.py:23-35`。

### 3.3 TF/TS 平衡态基本正确

- TF 使用局部流速：`src/LBM/LBM3D/_thermal.py:38-42`；
- TS 使用零速度：`src/LBM/LBM3D/_thermal.py:72-75`；
- 当前主初始化路径已用零速度初始化 TS：`src/LBM/LBM3D/_initialize.py:237-246`。

### 3.4 AB NEE 后重新同步宏观量

AB 在 NEE 或 regularized 修正分布后调用 `sync_macro_from_f`，见：

- `src/LBM/LBM3D/_evolution.py:867-874`
- `src/LBM/LBM3D/_evolution.py:1392-1408`

该处理避免边界分布与 `rho/v` 不一致，是合理且必要的。

### 3.5 反应浓度使用 `raw_S`

3D 非 FIX 组分的 `S` 是按气相总量归一化后的比例，不能直接作为实际反应浓度。当前 analytical reaction 使用 `raw_S`，见 `src/LBM/common/_reaction_base.py:550-563`，方向正确。

---

## 4. 阻断问题（Critical）

## C1. AA + MRT 固体温度碰撞漏传 `tau`

**位置：**

- 调用：`src/LBM/LBM3D/_step_sources.py:89-93`
- 签名：`src/LBM/LBM3D/_collision.py:286-297`

`mrt_collide_D3Q7` 需要：

```python
g_local, S_local, u, tau, dS_local,
e7, w7, M7, invM7, s_mrt
```

当前 AA TS 调用在零速度后直接传入 `self.TS.dS[idx]`，漏掉 `self.TS.tau(idx)`，造成参数整体错位并少一个实参。

**影响：** AA + MRT + thermal 首次 Taichi JIT 预计直接失败。

**修复要求：** 在零速度参数后补传 `self.TS.tau(idx)`，并增加单步 JIT smoke test。

---

## C2. `apply_surface_convection` API 被破坏

**位置：**

- `src/LBM/common/_shared_io.py:865-887`
- 调用端：`src/LBM/app.py:415-424`

`set_solid_density` 函数后出现引用下列未定义变量的代码：

```python
h_ext
border_mask
exchange_surface
```

该代码明显属于 `apply_surface_convection` 的函数体，但方法定义已不存在；配置加载仍调用：

```python
lb.apply_surface_convection(h_ext, border, exchangeSurface)
```

**影响：**

- `surfaceConvection: true` 会触发 `AttributeError`；
- 调用 `set_solid_density` 可能触发 `NameError`；
- 表面对流配置链路当前不可用。

**修复要求：** 恢复独立的 `apply_surface_convection` 方法，并将残片从 `set_solid_density` 中移出。

---

## 5. 高风险问题

## H1. 3D 物种 BGK 扩散率被 MRO 屏蔽

**位置：**

- `src/LBM/LBM3D/_chemical.py:23`
- `src/LBM/LBM3D/_scalarField.py:101-109`
- `src/LBM/common/_specie_base.py:298-301`

当前继承顺序：

```python
class Specie(ScalarField, SpecieMixin)
```

Python MRO 优先解析到 `ScalarField.diff_coefficient`：

```python
return 0.1
```

而不会使用 `SpecieMixin.diff_coefficient` 中的配置模型。因此 BGK 物种输运固定为：

\[
D_{lu}=0.1,\qquad \tau=4\times0.1+0.5=0.9.
\]

**影响：**

- `set_specie_diff` 对 BGK 不生效；
- Schmidt 模型对 BGK 不生效；
- BGK 与 MRT 对同一物种表示不同扩散物性。

**建议：** 改为 mixin-first MRO，或在 `Specie` 中显式覆盖 `diff_coefficient`。

---

## H2. D3Q7 BGK 删除 omega cap，但运行时无 `TAU_MIN`

**位置：**

- `src/LBM/LBM3D/_collision.py:272-281`
- `src/LBM/LBM3D/_evolution.py:1013-1027,1241-1250`
- `src/LBM/LBM3D/_scalarField.py:101-105`

当前修改删除了 BGK 标量的 `OMEGA_BGK_MAX` 限制，注释声称 `TAU_MIN` 已保护低扩散率；但运行时 `tau` 只是：

```python
return 4 * self.diff_coefficient(i) + 0.5
```

没有 `ti.max(tau, TAU_MIN)`。

**影响：**

- `D=0` 时直接到 `tau=0.5, omega=2`；
- 极低或非法负扩散率可能进入不稳定区域；
- BGK 不 cap，而 MRT 初始化仍 cap，形成 BGK/MRT 物性分裂。

**建议：** 明确选择“保持物性”还是“稳定性抬升”，但必须在运行时实施真实的 `TAU_MIN`，并用解析扩散算例确认有效扩散率。

---

## H3. MRT D3Q7 的局部扩散率参数没有参与碰撞

**位置：** `src/LBM/LBM3D/_collision.py:286-345`

函数接收 `tau`，但矩空间松弛实际只使用预置 `s_mrt`；局部 `tau` 未用于通量矩 `m1-m3`。

**影响：** 下列局部或状态相关扩散模型在 MRT 下可能不生效：

- PRANDTL；
- DERIVED；
- 温度相关热导率；
- 空间变化的组分扩散率。

**建议：** 在碰撞内令通量矩使用：

\[
s_{1,2,3}(i)=\frac1{\tau(i)},
\]

高阶 ghost 矩继续使用预设阻尼率。

---

## H4. AA 标量在非周期边界无条件周期回绕

**位置：**

- TF：`src/LBM/LBM3D/_step_sources.py:31-35,59-63`
- TS：`src/LBM/LBM3D/_step_sources.py:75-79,102-106`
- species：`src/LBM/LBM3D/_step_sources.py:117-121,153-158`
- 回绕函数：`src/LBM/LBM3D/_evolution.py:1410-1429`

AA 标量读写统一使用 `periodic_index`，不检查对应 face 是否真的 periodic。

**影响：** 固定值、零梯度、墙面和入口出口边界会先从对面读取或写到对面，事后 NEE 不能保证消除内部污染。

**建议：** 复用流场 `_aa_read_nb` / `_aa_write_ip` 的 boundary-aware 逻辑，为 D3Q7 建立按面周期标志读写。

---

## H5. AA TS 缺少固液界面反弹

**位置：** `src/LBM/LBM3D/_step_sources.py:75-79,100-106`

AA TS streaming 不检查目标格是否含固相，可将固体温度分布送入 pure-fluid 单元；pure-fluid 不恢复 TS，热量可能丢失。

对照：

- AB 已做界面反弹：`src/LBM/LBM3D/_evolution.py:1171-1176`；
- SLBM 已做界面反弹：`src/LBM/LBM3D/_evolution.py:714-721`。

**建议：** AA TS 对 `solid[target] <= 0` 的方向写入本格 LR 槽反弹。

---

## H6. 纯固体 TS 源项在 AB/AA 中可能完全失效

### AB

纯固体碰撞位于 `src/LBM/LBM3D/_evolution.py:1240-1250`，只执行 BGK 弛豫，没有注入 `TS.dS`。辐射等源在宏量恢复后生成于 `1383-1390`，下一步纯固体碰撞仍不消费。

### AA

源项在 `_aa_source_terms` 中生成，但 pure-solid 宏量恢复随后执行：

```python
self.TS.dS[i] = 0.0
```

见 `src/LBM/LBM3D/_evolution.py:557-566`。

**影响：** 纯固体辐射、固相反应热及其他体积热源可能永久无法进入温度分布。

**建议：** 统一源项生命周期：

```text
macro recovery -> source generation once -> next collision consumes once
```

禁止在源尚未消费时清零。

---

## H7. pure-solid 气固换热形成冻结 TF 恒温热库

**位置：**

- 换热扩展：`src/LBM/LBM3D/_evolution.py:334-355`
- TF 只在 `solid<1` 演化：`src/LBM/LBM3D/_step_sources.py:26-28`

当前修改将换热条件扩展为所有 `solid>0`，包括 `solid==1`。但 pure-solid 中 TF 不演化，TS 会与冻结的 TF 值交换热量，TF 的反向源又不被消费。

**影响：** 产生隐式恒温热库，破坏总能量守恒。

**建议：** 体积双温换热限制为：

\[
0<solid<1.
\]

纯固体表面对环境换热应使用独立表面对流/边界热流模型。

---

## H8. radiation 的 `solid>0` 限制与配置语义冲突

**位置：**

- `src/LBM/LBM3D/_evolution.py:607-614,760-767,1383-1390`
- 配置加载相关逻辑：`src/LBM/app.py:432-463`

当前修改把 radiation 限制为 `solid>0`，但配置支持流体区域的辐射交换面，可能导致 `fluidExchangeSurface` 在 pure-fluid 区域静默失效。

**建议：** 使用独立 radiation mask、`radiation_surface>0` 或辐射模型参数判定，不要直接绑定 `solid`。

---

## H9. 3D chemistry subcycle 每步重复施加 `N*dt` 反应量

**位置：**

- `dt_eff`：`src/LBM/common/_reaction_base.py:540`
- 3D 每步调用：`src/LBM/LBM3D/_evolution.py:364-366,615-635,1323-1348`
- SLBM 每步调用：`src/LBM/LBM3D/_slbm.py:495-497`

3D 中 `dt_eff = dt * chem_subcycle_interval`，但没有像 2D 那样按计数器隔 `N` 步执行。

**影响：** 当 `interval=N>1` 时，每个流场步都施加一次按 `N*dt` 积分的反应量，反应质量和热量约放大 N 倍。

**建议：** 修复前强制 `interval=1`；正式修复应增加与 2D 等价的隔步调度。

---

## H10. AA 化学源时序不统一，多孔 FIX 可能混合旧源和新源

**位置：**

- species 碰撞：`src/LBM/LBM3D/_step_sources.py:161-227`
- 源生成：`src/LBM/LBM3D/_evolution.py:491-493`
- macro 再算反应并更新 FIX：`src/LBM/LBM3D/_evolution.py:615-645`

AA 当前可能在同一物理步中：

1. 用旧 `dS` 碰撞或更新；
2. 生成新 `dS`；
3. macro recovery 再计算反应；
4. 再更新 FIX species。

重复推进主要发生在 `0<solid<1` 的多孔混合单元；pure-solid 不进入 `macro_at`，其主要问题是源项滞后而非同样的双推进。

**建议：** 每步只计算一次 reaction vector，并同时驱动 FIX、非 FIX、反应热和 `drho`。

---

## H11. AA inert 组分可能被宏量恢复覆盖为零

**位置：**

- 初始化跳过 inert：`src/LBM/LBM3D/_evolution.py:663-674`
- 点路径计算余量：`src/LBM/LBM3D/_step_sources.py:192-222`
- macro 从 G 恢复所有非 FIX：`src/LBM/LBM3D/_evolution.py:615-634`

点路径暂时计算：

\[
Y_{inert}=1-\sum Y_{active},
\]

但 inert 的 `g_comp/G_comp` 没有同步构造，后续 macro recovery 又从接近零的分布恢复 inert，可能覆盖为零。

**影响：**

- 质量分数和不为 1；
- mixture 热容、热导率、黏度错误；
- 惰性浓度参与的反应或边界不一致。

**建议：** inert 作为余量组分时不要作为独立输运场恢复；或每次计算余量后同步重建其分布。

---

## H12. analytical reaction 只严格适用于一阶单反应物

**位置：** `src/LBM/common/_reaction_base.py:98-111,512-607`

analytical integration 只使用 `first_reactant_idx`：

\[
\Delta\phi_A=\phi_A(1-e^{-k\Delta t}).
\]

因此多反应物、非一阶或一般竞争反应仅是近似。代码已对多个反应物发出 warning，但仍会继续计算。

**建议：** 配置校验应明确限制 analytical 模式的适用反应形式，或实现一般速率方程。

---

## H13. analytical 化学计量缺少摩尔质量换算

**位置：** `src/LBM/common/_reaction_base.py:243-282`

当前产品质量大体按 `consumed * stoichiometric coefficient` 分配。如果公式系数是摩尔化学计量系数，正确质量换算应为：

\[
\Delta m_j=\Delta m_{ref}
\frac{\nu_jM_j}{\nu_{ref}M_{ref}}.
\]

当前缺少摩尔质量和基准反应物系数比。

**影响：**

- 一般摩尔反应式的各物种产率必然错误；
- 某些反应的代数系数和可能碰巧为零，但产率仍错误；
- 一般方程还可能造成净质量不守恒。

**建议：** 明确区分 mass-stoichiometry 和 mole-stoichiometry，并在解析路径进行完整换算。

---

## 6. 中风险及理论一致性问题

## M1. AA 碰撞使用原始动量 `v_collide`

**位置：** `src/LBM/LBM3D/_evolution.py:390-454`

AA 在除以密度、多孔修正、速度限幅及 wall/inlet override 之前保存 `v_collide`，碰撞平衡态使用该原始量。

**影响：** 在变密度和多孔区域，AA 与 AB 不严格等价。

## M2. Guo forcing 在 AB/AA、BGK/MRT 间不完全一致

- AA BGK 的 IDEAL_GAS Guo 项缺少与部分路径一致的 `rho` 因子：`src/LBM/LBM3D/_collision.py:97-102`；
- MRT forcing 未采用完整矩空间 `M^-1(I-S/2)M Phi` 加权：`src/LBM/LBM3D/_collision.py:159-197`。

说明：宏观速度未加 `F/2` 是仓库既有约定，已在 CONTRIBUTING.md 中记录，不单独视为本次 diff 新回归；上述跨路径不一致仍需独立处理。

## M3. 固体 NASA7 热容可能缺少气体常数 R

**位置：** `src/LBM/common/_thermal_base.py:149-168`

fluid NASA7 路径会乘 `R`，solid 路径没有。如果输入系数遵循标准 `Cp/R` 约定，固体热容及所有温升源项将出现量纲错误。

## M4. analytical `fixDH=False` 反应热可能缺少反应进度因子

**位置：** `src/LBM/common/_reaction_base.py:243-282`

非固定反应焓路径直接累加 `coef * enthalpy_mole`，未明显乘实际 consumed/反应进度，需重新核对量纲和符号约定。

## M5. 稀疏初始化 TS 仍使用流速

主初始化已把 TS 改成零速度，但稀疏 helper 仍在 `src/LBM/LBM3D/_initialize.py:320-324` 使用 `self.v[i]` 初始化 TS，与主路径语义不一致。

---

## 7. 已知架构限制，不作为本次新回归

### 7.1 AA 单缓冲 NEE 半步延迟

CONTRIBUTING.md 已记录：AA 单缓冲 NEE 对壁面约束流存在约 0.3–0.7% 的系统速度偏差。周期域中 AA 与 AB 基本一致。该问题无法在保持单缓冲架构的前提下完全消除。

建议：

- 周期域或内存受限场景可使用 AA；
- 壁面精度敏感场景使用 AB。

### 7.2 AA + NEBB 历史发散

`tests/docs/experiments/lbm3d_bc_streaming_audit.md` 记录 AA+NEBB 通道算例密度发散。当前推荐 NEE，不建议将 NEBB 用于 AA 生产计算。

---

## 8. 测试覆盖评价

### 8.1 已有有效验证

- 3D Poiseuille BGK/MRT：`tests/flow/test_validation_poiseuille_3d.py`
- 3D 初始化及短步稳定性：`tests/flow/test_lbm3d.py`
- 3D 标量固定值边界及跨格式线性传导：`tests/scalar/test_scalar_boundary_cross_format.py`
- 3D z-wall chemistry 边界：`tests/scalar/test_3d_zwall_chemistry_boundary.py`
- 3D 密度源速度限制：`tests/flow/test_3d_drho_velocity_limiter.py`

### 8.2 当前覆盖不足

大量测试只检查短步无 NaN 或字段 finite，不能证明定量物性、质量守恒和能量守恒。至少缺少：

1. 3D TF/TS 高斯扩散解析解；
2. 3D species 高斯团扩散及方差增长；
3. BGK/MRT 对两组不同扩散率的物性响应；
4. CONSTANT/PRANDTL/DERIVED 的 MRT 局部扩散验证；
5. AB/AA 非周期 x/y/z 面的固定值和零梯度边界；
6. AA TS 固液界面热量封闭性；
7. pure-solid 单格/小块辐射单步温升；
8. porous 双温换热总能量守恒；
9. `chem_subcycle_interval=1/2/5` 同物理时间一致性；
10. FIX/非 FIX/inert 的逐步质量守恒；
11. 一般摩尔反应式的化学计量产率；
12. AB/AA/SLBM 多物理同算例交叉一致性。

---

## 9. 推荐验证矩阵

### 9.1 编译阻断 smoke

| 用例 | 目标 |
|---|---|
| 3D AA + MRT + thermal 单步 | 捕获 TS 漏传 tau |
| surfaceConvection 最小 YAML 加载 | 捕获 API 缺失和 NameError |
| 3D AB/AA + species BGK 单步 | 验证 MRO 修复后可编译 |

### 9.2 扩散验证

周期域高斯团：

\[
\sigma^2(t)-\sigma^2(0)=2Dt
\]

覆盖：

```text
AB/AA x BGK/MRT x TF/TS/species x 两组 D_phys
```

### 9.3 纯固体热源验证

条件：

- `solid=1`；
- 均匀 TS；
- 零导热梯度；
- 仅开启已知辐射源。

单步预期：

\[
\Delta T=
\frac{\epsilon\sigma(S/V)(T_a^4-T_s^4)\Delta t}
{\rho_sc_{p,s}}.
\]

AB、AA、SLBM 分别验证。

### 9.4 双温能量守恒

无边界热流、无辐射、无反应时验证：

\[
\Delta E_F+\Delta E_S\approx0.
\]

只对 `0<solid<1` 的多孔共存格施加气固换热。

### 9.5 化学守恒

- interval 1/2/5 同物理时间结果一致；
- 一阶 Wood -> Char + Tar 检查总质量；
- 含不同摩尔质量的反应检查各产物质量比；
- inert 始终满足 `sum(Y)=1`；
- 反应热与物种转化使用同一反应进度。

---

## 10. 修复优先级

### P0：阻断与定量基础

1. 恢复 `apply_surface_convection`；
2. 修复 AA+MRT TS 漏传 `tau`；
3. 修复 `Specie` MRO，使配置扩散率进入 BGK；
4. 为 D3Q7 BGK 建立真实运行时 `TAU_MIN`；
5. 修复 pure-solid TS 源项消费路径。

### P1：高风险耦合

6. AA 标量改为 boundary-aware read/write；
7. AA TS 增加固液界面反弹；
8. 气固换热限制为多孔共存格，纯固体使用独立表面模型；
9. 恢复 pure-fluid radiation 配置语义；
10. 实现 3D chemistry subcycle 隔步调度；
11. 重构 AA reaction source，使每步只计算和消费一次；
12. 修复 AA inert 宏量/分布一致性；
13. 使 MRT D3Q7 通量矩使用局部 `tau(i)`。

### P2：理论一致性与一般化

14. 统一 AB/AA、BGK/MRT 的 Guo force 物理约定；
15. 修正 AA `v_collide` 宏观速度定义；
16. 完善 analytical 多反应物动力学；
17. 增加摩尔—质量化学计量换算；
18. 核对 solid NASA7 和 `fixDH=False` 的量纲；
19. 统一稀疏/稠密 TS 初始化语义。

---

## 11. 最低合入门槛

当前工作树至少满足以下条件后才建议合入：

- 两个 Critical 问题已修复并有回归测试；
- species BGK 的配置扩散率已通过两组解析扩散率验证；
- pure-solid TS 辐射或体热源能在 AB/AA 中产生正确单步温升；
- AA TS 不再向 pure-fluid 泄漏；
- `chem_subcycle_interval>1` 与 interval=1 在同物理时间内一致；
- porous 双温换热通过总能量守恒测试；
- inert 组分在 AA 中持续满足质量分数闭合；
- AB/AA × BGK/MRT 至少完成两步以上的源项生成—消费时序测试。

---

## 12. 最终判断

LBM3D 的 D3Q19/D3Q7 基础离散框架合理，AB 流场基线路径具备继续使用和验证的基础。但当前工作树中的温度—组分—化学耦合及 AA 多物理路径存在阻断性和定量性错误，特别是：

- AA+MRT TS 无法正确调用；
- 表面对流 API 被破坏；
- species BGK 扩散率配置失效；
- pure-solid TS 热源无法可靠进入碰撞；
- AA 非周期标量边界和固液界面错误；
- chemistry subcycle、FIX、inert 和一般化学计量存在时序或守恒问题。

因此当前结论为：

> **当前 diff 不建议合入；在完成 P0/P1 修复和定量守恒验证前，不应使用当前 3D 多物理结果作为正式研究结论。**

---

## 13. 本次审计执行记录

- 阅读当前分支、工作树状态和 `USER.md`；
- 检查 LBM3D 当前 diff；
- 审查 D3Q19、D3Q7、AB、AA、SLBM、边界、双温、辐射、组分及化学源码；
- 查阅现有 3D Poiseuille、标量边界、化学边界和历史 BC 审计；
- `python -m compileall -q src/LBM/LBM3D src/LBM/common`：通过；
- `git diff --check -- src/LBM/LBM3D`：通过；
- Taichi JIT：未执行，当前 Python 环境报 `ModuleNotFoundError: taichi`；
- 审计过程未修改求解器源码。
