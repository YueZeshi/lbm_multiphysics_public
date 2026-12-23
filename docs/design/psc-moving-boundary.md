# PSC / IMB 动边界耦合（设计）

Status: in progress（分阶段落地，见 §9）
Branch: `feat/psc-moving-boundary`
Related: `docs/dev/boundary-condition-system.md`、`src/LBM/common/_ibm.py`、`src/LBM/GEO/_volume_fraction.py`

## 1 目标

在现有 LBM 求解器里加入 PSC（partially saturated cells，Noble & Torczynski 1998）/
IMB（immersed moving boundary）动边界耦合，覆盖：

- 格式：2D、3D、ax；
- 碰撞：BGK、MRT、SLBM。

与现有 IBM 通道并存，由配置选择，不改变任何既有算例的默认行为。

## 2 方法定义

每格一个固相体积分数 `B(x,t) ∈ [0,1]`。碰撞写成混合形式：

```
f_i^out = f_i + (1 − B)·Ω_i^F + B·Ω_i^S
```

- `Ω_i^F`：该格式/碰撞模型的常规碰撞（含现有 Guo 源项之前的部分）。
- 固体碰撞算子（Noble–Torczynski）：

```
Ω_i^S = [f_i^eq(ρ, u_s) − f_i] + (1 − 1/τ)·[f_i − f_i^eq(ρ, u_s)]
```

`u_s` 是壁面速度（刚体平动 + 转动）。`B=0` 退化为常规 LBM；`B=1` 退化为以
`(ρ, u_s)` 为平衡态的固体碰撞。

实现上不直接改写 `Ω^F`，而是用等价的**后碰撞修正**：

```
f_i^out = f_i^post + B·(Ω_i^S − Ω_i^F),   Ω_i^F = f_i^post − f_i^pre
```

其中 `f_i^pre` 是碰撞前分布、`f_i^post` 是常规碰撞（不含 Guo 力）后的分布。
这样同一个 `@ti.func` 可以接在 BGK、MRT 甚至 SLBM 的动量更新之后，不需要为
每种碰撞模型重写一遍 PSC 公式（R13 的算术单一来源）。

`τ` 取当前格式的剪切松弛时间（`3ν+0.5`；MRT 下等价于 `1/s_ν`），在文档与
测试里显式钉住；不使用单一全局 τ。

## 3 力与扭矩

固体受到的水动力（格子单位）：

```
F_s = −(Δx³/Δt)·Σ_cells B · Σ_i Ω_i^S c_i
T_s = −(Δx³/Δt)·Σ_cells B · (x − x_p) × Σ_i Ω_i^S c_i
```

（流体得到 `+`，颗粒得到 `−`，牛顿第三定律成对记账。）

轴对齐格式：

- 2D：`(x,y)` 平动 + `ω_z` 转动，`I = ½ m R²`（圆盘）。
- 3D：三轴平动 + 三轴转动，`I = 2/5 m R²`（球）。
- ax：只做轴向平动（球心在轴上；环几何下径向/转动在对称解里为零），
  与 IBM 现有约定一致（`_ibm.py` 的 ax 注释）。

颗粒积分：半隐式 Euler

```
v ← v + F/m·dt
ω ← ω + T/I·dt
x ← x + v·dt
θ ← θ + ω·dt
```

## 4 B 场

`B` 是几何量，必须按 R88 解析积分或精确簿记，不允许把采样点塞给最近单元。

- 静态固体：可直接取已有 `solid` 分数（但存进独立字段，语义与多孔 `solid` 分开）。
- 移动球：
  - 2D：圆与方格的精确交面积（弦长积分，闭式）。
  - 3D：`∫ A(x) dx`，`A` 是圆盘与矩形截面的精确交面积；对 x 用
    Gauss–Legendre，并在所有分支点切分（与 `GEO/_volume_fraction.py`
    同一套数学，移植进 Taichi）。
  - ax：`∫∫ 2πr · 1_{inside} dr dz`；对每个 z 精确积 r（`r ≤ ρ(z)`），
    再对 z 做 Gauss–Legendre，并在 `ρ = r_0, r_1` 处切分。
- 每步在 kernel 内由颗粒位置重算，只扫包围盒；不把颗粒位置读回 host。
- 多体：每个 cell 记录一个 occupant id（或对不相交球体求和）；重叠体在加载期拒绝。

## 5 接入点

公共实现放 `src/LBM/common/_psc.py`：

- `PSCManager`：字段（`B`、`u_s`、`F`、`T`、颗粒状态）、配置、B 更新 kernel、
  颗粒积分 kernel、力归约。
- `@ti.func psc_solid_omega(f_pre, rho, u_s) -> Vector`：返回 `Ω_i^S`。
- `@ti.func psc_apply(f_pre, f_post, rho, u, u_s, B, tau) -> (f_out, dF, dT)`。

各格式的接入位置：

| 格式 | BGK | MRT | SLBM |
|---|---|---|---|
| 2D | `_fp_collide_bgk`、`ab_step_fluid_bgk` | `_fp_collide_mrt`、`ab_step_fluid_mrt` | `_slbm_flow_point_BGK`：待定，见下 |
| 3D | `_evolution` AB/AA BGK | `_evolution` MRT | `_slbm.py` |
| ax | strict Guo 路径 | `_collide_mrt` | `_slbm.py` |

SLBM 只存 `rho, u`，没有 `f` 可以做分布级的 `Ω^S`。可行的口径只有**动量级**：
`ρu ← ρu + B·ρ(u_s − u)/τ`，力记账同 `−B·ρ(u_s − u)/τ`。这是 PSC 固体算子的一阶
动量形式，不是逐分布的 NT 混合；在把它与 BGK/MRT 的力读数对齐之前不得声称等价。

每个接入点都用 `if ti.static(self._has_psc)` 包住，未启用时语句序列不变（位级惰性）。

## 6 配置

新增键（拟）：

```yaml
basic:
  psc: true            # 唯一启用开关（compile-time）
geometry:
  body:
    psc: true          # 声明浸入体（与 ibm: true 互斥）
    type: sphere
    center: [.., ..]
    radius: ..
```

约束：

- `psc` 与 `ibm` 不得同时启用（响亮报错）。
- `psc: true` 但无 `psc` 几何体 ⇒ 响亮报错（不像 IBM 的空跑）。
- 3D/ax 的流送限制按现有能力矩阵登记。
- 未实现的格式/碰撞组合 ⇒ 点名 raise（R16），不得静默退化。

## 7 守恒与不变量

- 质量：`Σ_i Ω_i^S = 0`（因为 `Σ f = Σ f^eq = ρ`），PSC 混合保持质量。
- 线动量：流体与颗粒成对交换；测试里同时积分两者，检查总动量随时间只受外力。
- 角动量：带扭矩的格式（2D/3D）必须成对记账；ax 无转动，显式登记。
- 不得在固体内部重复施加重力/浮力：PSC 体的 `solid` 管线被旁路；体积力按流体分数
  `(1−B)` 施加，颗粒自身的外力单独加。

## 8 验证计划

1. **单元**：`B` 的解析积分（2D/3D/ax 对已知解析值：整格、半格、球心在角点），
   与 `GEO/_volume_fraction.py` 的 host 结果逐位/容差对比。
2. **无滑移**：静球 Stokes 拖曳，对 `D = 8, 16, 32, 64` 做网格收敛，
   拟合 `C_D = C_0 + c·D^{-p}`；与 IBM 同分辨率对比。
3. **动边界**：沉降球（Uhlmann–Dušek 基准，Re 185–365）或少量沉降，
   与 IBM 的终端速度/拖曳对比。
4. **守恒**：总动量账簿（流体+颗粒）；质量守恒。
5. **性能**：同一算例 IBM vs PSC 的 ms/step、MLUPS；必须同机、同分辨率、
   同道次，并记录机器/commit（R59/G1）。
6. **门**：以上 1、2、4 进 `tests/`；3、5 进 `tests/docs/experiments/` 或 slow 道。

## 9 分阶段状态

- [x] P1 公共 `_psc.py` + 配置链（`basic.psc`、geometry `psc`，`test_psc_config_path.py`）
- [x] P2 2D BGK（AB + AA/ET）接入 + 单元/耦合门（`test_psc_cutcell_2d.py`、`test_psc_2d_bgk.py`）
- [x] P3 2D BGK/MRT/SLBM 全部接入（SLBM 为动量级口径，见 §5）
- [x] P4 3D BGK/MRT/SLBM 全部接入（`test_psc_3d_bgk.py`；SLBM 为动量级口径）
- [x] P5 ax BGK/MRT/SLBM 全部接入（`test_psc_ax_bgk.py`；SLBM 为动量级口径）
- [x] P6 收敛/性能实验：`tests/docs/experiments/psc_vs_ibm_2026-12-21/`（Cd 差 1.5–5 %，本机 2D BGK PSC 比 IBM 快 1.13–1.17×）

每阶段完成时更新本表，并在 `docs/devlog/` 记一条。
