# 产气排出的载体：三个候选，三个都被实测否掉（）

分支 `feat/ax-idealgas-expansion-source`。前序：
`ax688_flow_attribution.md`（投影退役）、`tdw_idealgas_stefanflow.md`
（Stefan 实现与短腿）、`ax_idealgas_eos_literature.md`（量级账本）。

## 0. 需求是真的，载体还没选

热解颗粒每步产出净气（688 K 档全程 3.946e-3 kg），它们必须离开系统——这是**质量守恒的
真实要求**，不是可选功能。争的是**谁来执行排出**。三个候选全部测过，全部否掉。

| 候选 | 机制 | 实测 | 判决 |
|---|---|---|---|
| **A. 弱可压压强载体** | 注入各向同性密度，靠 `p = cs²ρ` 挤出 | 需要 204 Pa/格，容量 7.6e-5 Pa/格 ⇒ **差 2.7e6 倍**（`_tmp/ax_pressure_carrier_split.py`）。物理气体只需 **2.6 %** 密度变化，格子要 **3.4e5 倍**——同一 Δp，格子声速慢 3655 倍 | **原理不可行**，且加密网格无解（`c_phys ∝ DX/DT`） |
| **B. 体积源投影** `demand: source` | Poisson 解 `∇·u = ṁ/ρ` | 1200 s 锚点腿：te10 309.36→310.21（**+0.28 %**）、te50 239.23→239.50（**+0.11 %**）、char +0.12 %；流场 6 位有效数字相同 | **保留为研究开关，不是杠杆** |
| **C. Stefan 表面外流** `basic.stefanFlow` | 注入核加动量项，`u = drho/\|∇solid\|` | 本轮退役（见 §2） | **退役** |

## 1. 为什么"量级不够"不是调参问题

三条独立读数互相印证，且都与"把参数调好"无关：

1. **产气外流的真值只有 0.057 lu**，对入口 0.05 lu ⇒ 同量级**逆流**（闭式链
   `u_surf = ṁ''/ρ_g(T)`，`ax_gas_expansion_magnitude_ledger.py`；其自身窗口/膜温带
   0.09–0.38×，0.26 是 300 s 窗口读数）。
2. **对流只占入射热的 ~17 %**（Ts = 400 K：辐射 ~10.1 kW/m² vs 对流 ~2.0 kW/m²）
   ⇒ 产气排出至多动 17 % 中的一小部分，而转化率缺口在另外 **83 %**（传导路径）。
3. **缺口形状是"烧失中期偏慢"**（`ax_h300_furnace_sweep.md` §6.1：
   te10/OF 平在 1.02–1.10×，te50/OF 从 0.985× 张开到 **1.261×**，879 K 半烧失 +26 %）
   ⇒ 这是**热传导路径**的形状，不是"气没排出去"的形状。879 K 的 te50 缺口
   需要一个能把中段压下去 26 % 的机制，而产气排出连 0.3 % 都做不到。

## 2. Stefan 流为什么退役（本轮执行）

代码在树上（`_stefan_on` 默认 False、`set_stefan_flow` / `set_stefan_velocity`、
loader 两个键），但：

- **零配置使用**（`grep stefanFlow configs/` = 0 命中）、**零门**、**无守恒门**
  （其报告 §7 第 2、4 条自述）；
- **0.1 lu 钳位未标定**，而量级账本峰值表面速度 **~0.17 lu** ⇒ 钳位会在峰值处介入；
- **600 s 生产腿结果未回填**（其报告 §7 第 5 条）；
- **短腿的"两臂相同"教训已在它自己的报告里**：1000 步窗口两臂逐位相同，因为 311 K 下
  Arrhenius 未启动、无气可输运；
- ⚠ **决定性的一条是我这轮读码看到的、它报告里没有的**：其核心算术
  `u = drho/|∇solid|` 声称来自"局部质量守恒 `drho·V = ρ·u·A_exit`，`A_exit = r·|∇solid|`"，
  但**本几何下 `solid` 只在颗粒表面那一层有梯度**（内部满固格、外部自由流体，
  `|∇solid| = 0`）⇒ `A_exit` 不是"出口面积"，而是"表面梯度的幅度"。而**产气的主要体积
  在内部多孔区**（反应区在那里）⇒ 那些格走 `sgn = 0` 的退化分支，**还是各向同性静止注入**。
  换句话说它给错了地方施加力，且这个前提不是调参能修的。

**处置**（照 `thermalPressure` / `pyroMassSourceTCalib` / `drho_cap` 的先例）：

| 动作 | 位置 |
|---|---|
| loader **改名拒绝**（任何值 raise，含 `false`；消息点名测量结论 + 需求仍在） | `_config_loader.py` |
| **删核内 `ti.static` 分支** | `_evolution.py::pyro_inject_and_reset_scalar_G` |
| **删 setter 与字段** | `_io.py` / `_core.py` |
| 键**保留在 `_BASIC_KEYS`**（故报响亮 ValueError 而非"未知键"） | `_config_loader.py:136` |
| **新门** `tests/axisym/test_ax_stefan_flow_retired.py` | 15 腿，默认道 |

**门有牙已实测**：把 loader 的 `raise ValueError` 换成 `continue`，该门 **14 failed**；
撤回后 **15 passed**。唯一保持绿的是 `hasattr` 那条——它查 solver 属性、与 loader 无关，
正确地不依赖这条种回。

**逐位惰性**：删除的是编译期 `ti.static` 分支且其字段恒为 False，**无运行期路径改变** ⇒
归档腿逐位不变。

## 3. 下一步（已定，未做）

缺口在传导侧，且**两条候选都无门**（调研结论）：

1. **TF 多孔格热容未乘流体体积**：三处热容（`_step_sources.py:1977/1984` LTNE 气侧、
   `_chemical.py:602` 气体反应热、`_chemical.py:867` 出生焓）全部按**整格体积**算，
   既不乘 ε 也不乘 solid；而 TS 侧有显式矩阵密度修正（`_step_sources.py:566-567`）。
   这是**口径缺陷**，不是已否决的标定选择。
2. **C5 平流速度口径在 TF 侧从未端到端量过**：`v_raw` 而非 `v_raw/ε`
   （`_step_sources.py:633`）；`specieAdvectionPore` 的 A/B 只测了 species，读数上限
   1.8 %，据此退役——但 TF 从未测过，而 TF 是热的主体。

⚠ **改这两处之前必须先补门**：全仓没有"多孔区平流速度口径"门；C2 的门
（`test_ax_unwired_knob_seals.py::TestC2DensityBasisWiring`）只数 flag 出现次数 ≥1，
不读配置、不跑物理。**无门改代码 = 归档锚点静默移动。**

⚠ **C2（密度基准 lattice → physical）已被实测否决，不得重跑**：char/m0 0.2041 → 0.2017，
对 OF 从 −11.29 % 扩到 **−12.34 %**（修正让锚点更远），`numerical_guard_triage_plan`
round 23。

## 4. 本轮道次

- 新门 `test_ax_stefan_flow_retired.py`：**15 passed**；种回验证 **14 failed**（有牙）
- `compileall src/LBM` EXIT=0；全仓 `ruff --select F821,F811 src/LBM` **All checks passed**
- 残留引用扫描：`src/` 内 `_stefan_on` / `_stefan_vmax` / `set_stefan_*` 仅剩**注释里的退役记录**
- 投影门（上轮）50 passed；pin 门 22 passed