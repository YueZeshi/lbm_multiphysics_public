# 生物质气化可行性调查报告（）

分支 `feat/ax-pyro-viz-report`。本轮把三个生物质气化基准逐条对到本仓的实际代码面上，
并**真跑了一遍**来验证结论，不是纸面推断。

> ⚠ **一处速率归因需在合并树上复核**（ 合并时发现；本文测于合并前的树）：
> develop 的 `3326a4c2` 改了**标量扩散率地板契约**（静默钳位 → 加载期 `ValueError`，
> 地板 4.2735e-3 → 3.3333e-5）。本文 §4.2 把「同一个 A 在 ax 上比 2D 慢约 750×」
> **全部归给气相浓度归一化不同**（ax 读 `Σg/r_field`、2D 读 `S·rho`）；但合并前
> ax 的固相扩散率还被地板**膨胀了 26.5 倍**（本算例 α_s = 8.05e-8，D__lu 远低于旧地板），
> 而 2D 侧同族地板相同 ⇒ 两边的膨胀倍率相同，该项**不解释** 750× 的差，**归因大概率
> 仍成立**，但作为定量声明应在合并树上复测一次。
> **不受影响**：§3.2/§3.3 的化学计量读数（ash/wood = 0.5000 是比值，与扩散率无关）、
> §3.1 的四物种比值 1.0000、§3.2 静默毁质量的证据、算例计算时间。

---

## 0. 一句话结论

> **气固反应在 LBM2D/LBM3D 上可跑（已实测跑通），在 LBM_ax 上被代码显式拒绝。**
> 而 ax 的拒绝**只在显式请求时生效**——不写 `kinetics: elementary` 时它**不报错、
> 静默吃掉气相反应物、然后发散并 exit 0**。这是本轮最要紧的一条。

---

## 1. 候选基准（三个类）

| # | 基准 | 形态 | 数据来源 |
|---|---|---|---|
| **G1** | **porousGasificationFoam `gasifier` 教程** | 空气部分氧化固定床：多孔床 + 800 K 点火区 | 工作区内 `_tmp/tutorials/gasifier/`（上游 <https://github.com/pjzuk/porousGasificationFoam>） |
| **G2** | **蒸汽/CO₂ 气化固定床**（水煤气 + 布多瓦） | char + H₂O → CO + H₂；char + CO₂ → 2CO | 教科书机理；本仓机理层已具备表达能力 |
| **G3** | **Park / Zuk macro-TGA 的气化变体** | 已在仓（纯热解），加蒸汽/CO₂ 即成 | `data/reference/park_macro_tga/` |

**G1 的原始参数**（全部读自本地教程文件，非记忆）：

```
domain      r ∈ [0, 43 mm], z ∈ [0, 260 mm]，wedge（axisym）
bed         z ∈ [20, 160] mm，porosity 0.4
ignition    z ∈ [155, 160] mm，Ts = 800 K
air         O2 0.233 / N2 0.767（质量分数），入口 u_z = 0.1 m/s
reaction    wood + 1.25 O2 => 0.5 ash + 1.75 CO   (A, Ea, Tmin, dH) = (5.61e9, 1.96e4, 300, -6.22e6)
solid       wood  K 0.15  Cp 2810  ρ 663
gas-solid   constCONV  h = 8 W/m²K，SAV = 468 1/m   ⇒  h·S/V = 3744 W/m³K
```

---

## 2. 能力逐条裁决

| 能力 | 状态 | 证据 |
|---|---|---|
| **气固多反应物动力学** | ✅ **LBM2D/LBM3D 有**；🔴 **ax 无** | 共享路径 `common/_reaction_base.py:775-802` 做 `rate = k(T)·Π[Bᵢ]���ⁱ` 折叠 + 摩尔化学计量；`LBM_ax/_io.py:2059` 抛 `NotImplementedError` |
| **多气相物种输运** | ✅ 三格式均有 | 本轮 9 物种（3 固 + 6 气）实跑 |
| **矩形多孔床几何** | ✅ | `geometry: {type: box}` + `initialCondition.solid[type: poro]` |
| **气固换热 h·S/V** | ✅ 且**与 OF 直接对表** | OF 的 `h=8` × `SAV=468` ⇒ 本仓 `exchangeCoef: 8` × `exchangeSurface: 468` |
| **逐区初始温度（点火薄层）** | 🔴 **缺** | `app.py::_load_thermal_ic` 每相只收一个标量，无 zone 分支 |
| **生物质固相热扩散率** | 🟡 **撞 D2Q5 地板** | α_s = 8.05e-8 m²/s ⇒ 格子扩散率 1.61e-4，比地板 4.2735e-3 **低 26.5×**，被抬高（**有响亮告警**） |
| **OF 动力学参数直搬** | 🟠 **需先定口径** | OF 的 Ea 是 J/kmol 配 RR=8314 ⇒ Ea/R = 2.36 K，**k(T)≈A 在任何温度都成立**；这个数只有在 OF 的 `diffusionLimitedReactions` 钳位下才有意义 |
| **反应速率里的 S/V 因子** | ➖ **不需要** | 两边都是体积速率；OF 的 1/SAV 已折进 A。本仓的 `SAV` 只服务辐射 |

---

## 3. 三条实测证据

### 3.1 ax：显式请求被拒绝（好）

```
configs/studies/biomass_gasifier_ax.yaml  +  kinetics: elementary
→ NotImplementedError: LBM_ax chemistry does not implement elementary
  multi-reactant kinetics. ... or run the case on LBM2D/LBM3D.
```
`--check-config` 却**通过**（PASSED）——配置校验不覆盖这一层。

### 3.2 ax：不写 `elementary` ⇒ 静默毁质量（坏）

把同一个配置四条反应的 `kinetics` 全改成 `mass-based`，跑 20 s：

| 物种 | t=0 | t=20 s |
|---|---|---|
| wood | 1.7605e-03 kg | **1.7605e-03 kg（一点没动）** |
| char | 0 | 0 |
| O2 | 2.5385e-06 kg | **2.6443e-20 kg（≈ 全部消失）** |
| ash | 0 | 9.87e-17 kg |
| CO | 0 | 0 |

**气相反应物 O₂ 被吃光 2.54e-6 kg，产物一个都没生成。** 全程：

* **零警告**——`n_reactants > 1` 的 RuntimeWarning 住在共享 `Reaction.__init__` 里，
  而 ax 用的是**自己那套 `ReactionsAxial` + 自己的 `Reaction`**（`LBM_ax/_chemical.py:298`），
  不继承共享实现，压根没有 `n_reactants` / `elementary` / `coefRate` 这三个属性。
* 随后**发散**：`Max velocity magnitude = -1e10`（撞速度限幅）、温度探针 NaN，
  而 **runner 仍然 exit 0**。

⇒ 登记两条缺陷：
* **D-gas1（高危）**：ax 上的气固多反应物反应**静默退化成对第一反应物的一阶**，
  产物按质量分数系数分配 ⇒ 凭空吃掉气相物种。**唯一的护栏是"记得写 elementary"，
  而漏写时没有任何提示。** 建议在 `ReactionsAxial.add_reaction` 里补一条与共享路径
  同款的 `n_reactants > 1` 告警（改动 ~6 行）。
* **D-gas2**：发散的算例仍然 exit 0（`--verify` 有 NaN 门，生产模式没有）。

### 3.3 LBM2D：气固气化跑通（好）

`configs/studies/biomass_gasifier_2d.yaml`，60 s，16×96 = 1536 格，
**墙钟 486.1 s（含 JIT 251.7 s）**，exit 0。

| 物种 | t=0 | t=60 s |
|---|---|---|
| wood | 7.0048e-02 kg | **4.3927e-02 kg（−37.3 %）** |
| ash | 0 | **1.3066e-02 kg** |
| O2 | 8.947e-05 kg | 5.2145e-05 kg |
| CO | 0 | 4.4088e-05 kg |
| char / CO2 / H2 | 0 | 0 |

**最硬的一条判据**：ash 是不参与输运的固相物种，它的库存**就是**累计产量，于是

```
ash / (wood_t0 − wood_t60) = 1.3066e-2 / 2.6121e-2 = 0.5002
```

对 `wood + 1.25 O2 => 0.5 ash + 1.75 CO` 的 γ = 0.5，**相对误差 0.04 %** ⇒
elementary 的**摩尔化学计量入账在气固反应上是对的**。

char / CO2 / H2 全程为 0 也是对的：本网络没有 wood→char 通道，也没有蒸汽或 CO₂ 进料，
水煤气与布多瓦两步没有反应物。气相在反应区 900 → 1050…1057 K。

场图（`_tmp/gasifier_viz/fields.png`）：转化前沿自入口（y=12 mm）向上推进，
t=60 s 时床入口处 X ≈ 0.9，O₂ 在已转化区被耗尽，CO 在同一带生成。

---

## 4. 移植时踩到的另外三件事

1. **`volumeFraction: true` 对矩形床是个陷阱。** 它把 zone 送进严格 PLIC 切割测量，
   而**正好落在格面上的 box** 会触发
   `strict STL measure correction has insufficient cut-cell capacity`（加载期 raise）。
   矩形全截面床根本没有切割界面，这个标志只喂辐射 S/V，而本算例辐射关闭。
   `configs/studies/biomass_bed_ax.yaml` 也在同类格面对齐的 box 上带着它。

2. **物种声明顺序是承重结构，不是排版。** `_reaction_base.py` 的 `first_reactant_idx`
   取**下标最小**的反应物，而它是解析积分实际消耗的那个物种。⇒ 所有固态碳必须排在
   所有气体之前，否则引擎会去积分气相浓度。两个配置里都写了注释钉住这条。

3. **`wall` 撞 `inlet` 的角格会 NaN。** 2D 上 `left/right: wall` + `down: inlet`
   0.1 LU，在第 **400 步**于格 (0,0) 出 NaN。判别腿：`module.chemistry: false`
   **同样在第 400 步同一格 NaN** ⇒ 是边界角格，不是化学。改成滑移壁 + 0.02 LU 后干净跑完。
   （此条已在 2D 配置里留注释。）

---

## 5. 结论与建议

* **要跑生物质气化 → 用 LBM2D 或 LBM3D，不要用 ax。** 能力不是"差一点"，
  是 ax 的反应管理器根本没有这套代码路径。
* **三个基准的可行性**：
  * G1（空气部分氧化）——✅ **已实测跑通**（本报告 §3.3）；
  * G2（蒸汽/CO₂ 气化）——⚠️ 表达力齐（`kinetics: elementary` + H₂O/CO₂/H₂ 物种），
    **未实测**；要真跑需要给入口加蒸汽，并且水煤气/布多瓦两步的速率要在 1000 K、
    十几 mol/m³ 的浓度下重新标定（本报告用的 A 是按 OF 的氧化步标定的，不是文献直搬）；
  * G3（macro-TGA 气化变体）——⚠️ 同 G2，另外 ax 这条路直接封死。
* **若确实需要 ax 上的气化**（轴对称对固定床很有价值），工作量是给
  `ReactionsAxial` 补上共享路径那 ~28 行的 elementary 折叠 + 摩尔化学计量
  （`_reaction_base.py:775-802` 与 `343-356`），加上 §3.2 那条告警。**未做，登记。**

---

## 6. 产出文件

| 文件 | 性质 |
|---|---|
| `configs/studies/biomass_gasifier_2d.yaml` | **可跑**的 LBM2D 气化算例 |
| `configs/studies/biomass_gasifier_ax.yaml` | 同物理的 ax 版，**用于记录那条拒绝**（`--check-config` 仍会过，跑起来才拒） |
| `scripts/experiments/plot_gasifier_fields.py` | 气化场图仪器（dr=dz 等比例、行内共色标、含转化率 X） |

复算：

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m cli -c configs\studies\biomass_gasifier_2d.yaml
.venv\Scripts\python.exe scripts\experiments\plot_gasifier_fields.py \
    --ckpt-dir ckpt_2d_gasifier --config configs\studies\biomass_gasifier_2d.yaml \
    --out _tmp/gasifier_viz/fields.png
```