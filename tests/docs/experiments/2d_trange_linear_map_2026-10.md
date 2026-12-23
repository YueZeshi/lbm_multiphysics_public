# LBM2D 温度/流场耦合：移除 [0,1] 温度钳位（Trange = 线性映射），分支 `feat/ax-evo-refresh-device-only`。这是 ax 定案在 LBM2D 的落地。

## 1. 病灶

LBM2D 的宏量恢复每步把**归一化温度**写回状态场时做钳位：

```python
self.TS.S[i] = ti.min(ti.max(0.0, ts_G), 1.0)   # _step_sources.py:548/555（AB）
S_field[idx]  = ti.min(ti.max(0.0, S_local), 1.0)  # _evolution.py:586（AA）
self.TF.S[i] = ti.max(0.0, Tf) / ti.min(..., 1.0)   # _split_macro_temperature
self.TS.S[i] = ti.max(0.0, Ts) / ti.min(..., 1.0)   # _split_macro_solid_only
```

于是 `Trange = [T_lo, T_hi]` 同时是仿射映射**和**整条时间线的硬地板/天花板。
这正是"温度↔流场耦合"的缺陷：`T` 是反应速率、换热、辐射、容量的输入，被整流后的 `T`
直接驱动错误的产率与流动。

**实测代价**（ax 审计已量化，2D 同源）：下限钳位把亚炉温冷瓣的**制冷整流成净加热**
——闭合探针实测 **3.6× 假热**，冷瓣被钉死在带底、衰减率只有解析的 **64 %**；
上限钳位静默冻结炉温 + 放热超 T_max 的算例（879 K 炉 R4 放热），毒化焓账本。

## 2. 解法（物理，不是新轨道）

`Trange` 是**线性映射**，不是物理限制：`T = v_ref + S·v_scale` 在两个方向上都外插。
移除钳位后：

- 状态场 `S` 就是 D2Q5 分布的**零阶矩本身**，`S` 与 `Σ_q g_q` 不再分裂成两个量；
- 带外温度是**合法物理态**（炉温以下的冷瓣、放热过冲）；
- **读端自带保护**（不是新加的轨道）：
  - Arrhenius 读温度时钳到 `[ARRHENIUS_T_MIN, ARRHENIUS_T_MAX] = [300, 4216] K`
    （`common/_reaction_base.py:464`），冷胞**冻结到零速率**而不是溢出；
  - 换热 / 辐射 / 容量都是 T 的**连续函数**，带外外插安全；
- **失控保护由速度限幅 + 反应 scarcity scaling 承担**，不由温度钳位承担。

## 3. 改动

| 文件 | 改动 |
|------|------|
| `src/LBM/LBM2D/_step_sources.py` | AB 宏量恢复 + `_split_macro_temperature` + `_split_macro_solid_only`：4 处钳位全部移除，注释写明为何不需要轨道 |
| `src/LBM/LBM2D/_evolution.py` | AA 宏量恢复 1 处钳位移除（原先 AB/AA 不同步） |
| `tests/core/test_trange_linear_map_2d.py` | **新增门**：L1 状态场 == 分布零阶矩；L2 带底以下可表示（S 走负）；L3 带顶以上可表示（S > 1）；L4 带内腿 = 空操作 |
| `tests/core/test_trange_band_guard.py` | 更新两处陈旧记载（docstring 说 2D/3D 仍钳位；断言字面量 "clamp"） |

**钳位移除后 `tridiag` 语义的连带勘误**：加载期门 `check_Trange` / `_require_Trange` /
`_check_T_in_band` **不变、仍承重**——它们守的是"声明的输入必须在带内"这条策略，
与运行期钳位是两件事（`app.py:180-200` 的 docstring 已经这么写，本次只是把
`test_trange_band_guard.py` 里钉住旧行为的断言改成钉住现行语义）。

## 4. 证据

**活性 + 有齿**：
- 无钳位树：4 passed。
- **全钳位树**（4 处同时加回，含 AA）：**2 failed**，诊断即病灶
  （`S never left the floor (min=0)` / `S never left the ceiling (max=1)`）。
  ⇒ 门有齿。校验脚本 `_tmp/teeth_trange_gate.py`（用 Python 写盘，绝不用 PowerShell
  `Set-Content`——它会重编码 UTF-8 docstring 把源码写坏，这个事故本轮真的踩了一次）。
- ⚠ **单点加回钳位门是绿的**：因为 `step_ab_macro_scalar` 恢复一次后又调
  `_split_macro_temperature` **再恢复一次**（幂等），单点钳位被另一处掩盖。
  ⇒ 这是"门必须先证自己读到东西"的又一例，也是钳位必须**全站点**成组处理的证据。

**回归**：2D 热/标量套件 **65 passed / 0 failed**
（`test_trange_band_guard` / `test_trange_linear_map_2d` / `test_lbm2d_thermal` /
`test_lbm2d_scalar_bc_audit` / `test_diffusion_accuracy` / `test_pure_diffusion` /
`test_f21_tf_ledger` / `test_thermal_diffusivity_models`）。

**归档数字不动**：生产腿 `configs/thick_particle_2d.yaml` 3000 步的 S 区间
`[0.000, 0.573]` 在改动前后**逐位相同**——该算例从不离开带内，所以没有归档数字需要重跑。
（首轮我据"S_min 恰为 0"判"钳位生效"，那是**误判**：0 就是 300 K 的初值。真正的钳位
病态要在带外观测，本门 L2/L3 就是为此造的。）

## 5. 未做 / 登记

- **3D 未同步**：`LBM3D/_evolution.py` 同一批钳位仍在（与本轮同源）。照搬即可，
  但按仓规应单独一次提交 + 单独跑 3D 热腿。
- **ax 已有同款决策**（`_step_sources.py:1613-1628` 注释即其判据），本文件是它的 2D 版。
- **未重跑热腿归档**：因为生产算例全部在带内，数字不动；若将来有带外算例，
  需重跑（这正是移除钳位的收益：带外算例从"被整流"变成"真的跑出来"）。
- 反应速率在 T < 300 K 冻结到 300 K 速率是**读端 LUT 平台**（`ARRHENIUS_T_MIN`），
  与本次改动正交；但它是"低于 300 K 反应不为零"的一个已登记偏差，ax 侧已把
  LUT 下限平台修掉（），2D/3D 仍带——**下一批可做**。