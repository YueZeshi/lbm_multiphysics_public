# Park ax 腿的求解器身份与忠实度溯源（）

用户两问（）：

> **Q1** 代码库里最新的 park ax 仿真，用的是**当前**求解器吗？
> **Q2** 当时把结果对上基准，有没有因为**钳位或魔法数**？

本文只给**可复核的读数**：每个结论后面是键名 / 提交号 / 仪器命令。凡引用报告里已有的
A/B 读数，写明出处节号并标注它是哪条腿、哪棵树。仪器 =
`scripts/experiments/park_ax_leg_provenance_audit.py`（语料静态普查）、
`scripts/experiments/ax_campaign_actual_caliber.py`（战役腿实际口径）、
`scripts/experiments/ax_bgk_clamp_reachability.py` 与 `scripts/experiments/ax_omega_fleet_census.py`
（两把既有尺子，本轮复用而不是再造第三份抄本——A38 教训）。

---

## 1. Q1：格式是当前的，口径不是

**格式面 = 是。** 普查 `park_ax_leg_provenance_audit.py`（跟踪集、递归、按解析值）：

```
park/ax688 family tracked configs: 130
configs the CURRENT tree refuses to load (retired keys): 0
solver: flowFormat=strict streaming=ab collision=bgk
```

130 份 park/ax688 配置全部显式声明 strict + AB + BGK，且**没有一份**带着当前树会
`ValueError` 的退役键（`flowFormat: legacy|develop`、`pyroMassSourceCap`、
`pyroMassSourceTCalib`、`coolEnhance`、`cylCorrection`）。⇒ 这批配置在当前树上能加载、
能跑，用的就是当前唯一的生产格式（strict Guo2009 AB+BGK；legacy 体积式 删、
plain-f Zhou 删）。

**口径面 = 不是。** 「能加载」不等于「复现归档数字」。最新的 park ax 归档 =
`data/benchmark/ax_macro_tga_legs/h300_furnace_sweep/`（12 腿 / 183 件），
它自己的 README 把码树钉死 = **`a4f2e018`**（branch `refactor/solver-format-unification`，
含 `043d2ea8` 热化学钳位三修）。从 `a4f2e018` 到今天的 HEAD，**同一条腿的物理口径被改过四次**，
逐条实测（`git show a4f2e018:configs/<base> vs HEAD`）：

| 键 | 归档腿（`a4f2e018`） | 今天 | 变动性质 |
|---|---|---|---|
| `initialCondition.solid.particle.emissivity` | **`0.6`** | `emissivityUdf = 0.7+0.22·min(max((T−450)/100,0),1)` | P3，用户裁定「反射率全取文献值」 |
| `basic.pyroMassSourceTCalib` | **`305.0`** | 键已退役，声明即 raise | 改名拒绝 |
| `boundaryCondition.down.flow.velocity[2]` | **`0.005` m/s** | `0.01`（Zuk Table 10 实测值） | P5 |
| `basic.dragSeedCompensation` | 未声明（吃当时缺省 OFF） | 显式钉 `false` | 10-06 封存批；口径不变、只是不再靠缺省 |

`a4f2e018` **不含** `d1cd5b00`（09-30 把 A22 两旋钮翻为缺省 ON 那次；
`git merge-base --is-ancestor d1cd5b00 a4f2e018` = NOT ancestor）⇒ 归档腿跑的是
**bare 拖曳口径**，也就是同一天探针量出来的那个场：多孔球内 **10 % 密度洞**（ρ=0.902）、
颗粒两缘轴行 **v_z ±0.055 LU 尖峰**、`v_r(0)` 沿 z 正负交变 ±6e-3（物理轴对称应 ∂v_z/∂r=0）。
今天钉的 `false` 保住的正是这个口径。

⇒ **Q1 的完整回答**：格式 = 当前；数字 = 归档在那棵树上，而今天那三个键的口径都已
按裁定改向「文献值 / 推导量」。**归档 te/char/T_eff 不可在当前树上复现，且这是授权的
口径修正（P7 重跑义务），不是回归。**

---

## 2. Q2 上半：钳位——一条都不咬这批腿（实测）

「有没有靠钳位把结果对上」这一半，答案是**没有**，而且可以逐条量出来。

| 钳位 | 当前值 | 这批腿的工作点 | 余量 | 判据 |
|---|---|---|---|---|
| BGK 流动 ω 上限 `OMEGA_BGK_MAX` | 1.8（ax 才对齐） | ν_lu = 7.5e-2（冷族 DT=5e-3）→ ω **1.379**；ν_lu = 2.25e-2（热族 DT=1.5e-3）→ ω **1.762** | 2 %…30 % | `ax_bgk_clamp_reachability.py`：全仓 166 条有粘度的 ax 腿里**只有 3 条**会被夹，且**一条都不是 park/h300 锚点腿**（夹的是 `ax688_diag_surf_dtr2p5e4` / `_finedt2` / `thick_particle_ax_pipe_grid_coarse`，均 ν_lu=0.015 → ω 1.83486 → ν_eff **+23.5 %**） |
| TF/TS 标量 ω | **ax 温度通道从不钳** | TS  declared α → ω **1.99013**（DT=5e-3）/ **1.997028**（DT=1.5e-3） | — | 归档树 `a4f2e018:_flow.py:1669` 就写着 `ti.static(not is_specie)  # uncapped omega for TF/TS`；核内 `ti.min(omega, OMEGA_SCALAR_MAX)` 只在 `if ti.static(not uncapped)` 里 |
| 物种 ω | 1.95 → 已删（10-05，代数恒等） | D=1e-5 m²/s → D_lu = 0.05（DT=5e-3）→ ω **1.538**；DT=1.5e-3 → ω 1.786 | ≥ 8 % | 全队 482 个物种场最大 ω **1.88679**（`ax_scalar_omega_cap_removed` 的经验孪生） |
| 标量扩散率地板 | 3.3333e-5（`5ccf164e` 从 0.0042735 降下来） | 见上，TS 的 d_lu = **8.267e-4** | 地板低于工作点 25× | 方向要说清：**降地板 = 取消了一次静默抬高**，不是新增钳位。若把旧的 1.95 上限套到 TS，等效扩散会被抬 **4.9×**（`constant.py:168-170` 记载的实测反事实），那才是「靠钳位对上/对不上」的那一条 |
| `drho_cap` 产气节流 | **已删**（） | 归档腿中它只放行烧失窗口 **3.66 %** 的质量给流场（峰值 34.8× cap） | — | 这是一条**曾经承重**的非物理钳位：`ax688` 网格无关性复查里 cap 1e-4→0.05 使 te50 **304→233 s**、中心峰温 **+72 K**、char 0.203→0.173 |

数值精度界的另一件事要如实说（它不是钳位，但影响「对上」的可信度）：
`ax_omega_fleet_census.py` 用实测精度界 ω\* ∈ (1.99013, 1.99703) 排全仓，
旗舰腿的 TS 正好坐在界上——688 档 **1.99013**（同 d_lu 实测最差 RMS 0.05993，过 0.06 门但只剩
**0.12 %** 余量），热族 **1.997028**（距上界 2e-6；该 d_lu 实测 RMS **0.06037 已越门 0.6 %**）。
⇒ 固相温度**剖面**是临界分辨的读数；te/char 这类积分量不受此影响，但引用剖面时要带上这条。

两条普查顺带**排除**的嫌疑（写下来免得下一轮又被当成候选）：战役腿的辐射是
`surfaceAreaMode: analyticSphere` 且**没有** `surfaceSV` / `absorptionCoeff` 键
（`park_ax_leg_provenance_audit.py` 逐腿打印），所以 **`surfaceSV=13` 与 `abs=180` 那两枚
标定等效值不在旗舰口径里**——它们属于 `*_plic_*` / `*_bl_*` / `park_macro_688` 那一支。
同理逐腿打印 `species max omega = 1.53846`（D_lu 0.05），对 1.95 与 1.9996 两个上限都**远离**。

---

## 3. Q2 下半：把结果对上买的是什么——逐旋钮判决

判决分三类：**[合法约束]** = 文献值；**[标定等效]** = 用一条腿上的数当量，替代某个没实现的机制；
**[非物理]** = 破坏守恒/对称性或无出处。每个数给出处。

1. **[标定等效] 产气体积源的 T 标定 `pyroMassSourceTCalib: 305`（已退役）。**
   这是密度口径的替身：lattice ρ=1 的不可压口径 vs OF 孔隙气 ρ_g(688 K) ≈ 0.44 kg/m³。
   单旋钮实测（报告 `of_macro_tga_benchmark.md` §"ofalign 腿全程完成"）：
   同树同几何只差 TC ⇒ 烧失窗 **180→245 s**；te10/OF 从 **0.83×**（nocap）变 **1.11×**（ofalign）
   ⇒ **这一个旋钮挪动 te10 约 100 s = 33 %**，把「太快」翻成「太慢」，并把 char/OF 从 0.88× 拉到
   0.958×。两档把 OF 夹在中间 ⇒ 报告当时就写明「源口径已证实为**主导系统差**」。
   今天它**已被退役**（声明即 raise）⇒ 归档的 te 锚点在当前树上不可产生，且这是裁定要的。
2. **[标定等效 → 已按文献替换] 发射率。** 归档腿用 `emissivity: 0.6`；而 `4c9c4ad9`（）
   本仓自己判过 0.6「**无出处，隐式补偿了过快的加热**」。文献值 = Park Table 7 的 ε_w=0.7 /
   ε_c=0.92 + Eq.15 的 450→550 K 爬坡。六炉温扫描的**同判据**实测（报告
   `ax_h300_furnace_sweep.md` §结论 2）：base（ε=0.6）支 te10/OF =
   1.018/1.090/1.098/1.092/1.080/1.067 六档，**换成 Eq.15 后 te10 被推到 0.90–0.94× OF**，
   斜率只动 +0.009 K/K，T_eff 系统性更热 +2.7…+5.4 K，char 对 OF 从 −1.5…−6.5 % 拉大到 −4.8…−8.0 %。
   ⇒ **这是 Q2 最硬的一条**：ε=0.6 那档「贴着 OF」里约 10 % 是它买的；取文献值之后前沿反而**偏快**。
   而且这条纠正**没有传播到子代**：`ax_campaign_actual_caliber.py` 实测 10 条 h300 战役腿里
   **8 条仍是 `emissivity: 0.6`（const）**，只有 688 的两条装了 Eq.15 ⇒ 六炉温趋势里混着一个
   发射率断点（与 §25.5「0.9 纠正从未传播到子代」同族，这次是反向）。全仓今天仍有
   **9 份跟踪配置**写 `emissivity: 0.6`：那 8 条战役腿 + `park_macro_ax_m3_688_plic_dry_radoff`
   （后者是故意关辐射的诊断腿 ⇒ 属合法例外，不是第 10 处口径缺口）。
3. **[标定等效] 入口载气速度。** 归档 = 0.005 m/s，实测（Zuk Table 10）= 0.01 m/s ⇒ **一半**。
   688 旗舰已由 P5 改到 0.01；**8 条 T 系列战役腿今天仍是 0.005**
   （实测计数：10 条战役腿里 8 条 u_in=0.005；17 份带该入口注释的跟踪配置里 **9 份已 0.01 /
   8 份仍 0.005**——这两个数是不同分母，引用时必须写清是哪个集合，本轮我先数错过一次）。
   已量到的效果：P5 单旋钮 @120 s ⇒ TS_center **+2.4 K**、char 峰值 **+7.5 %**；
   而「气侧对流 62× 只动 te 2.6 %」是既有记载 ⇒ 这条是**小 te、中 char** 的偏置。
4. **[标定等效，仍在役] Darcy `darcy: 2.5e6`。** 真实木颗粒床（ε≈0.4、2 mm 颗粒，
   Carman-Kozeny）折算到 Zuk 约定是 **8e14 m⁻²** 量级；文献两篇自己的取值差 4 个量级而都复现
   实验 ⇒ 阻力对 te 影响小、其物理意义在内部压力与滞留时间。
   忠实值 **6e10 在 ax 上不可用**，两条独立死亡通道实测（`ofalign_nan_probe.py` 三腿矩阵）：
   力通道 β 从 0.075 涨到 1800 ⇒ NaN@600；TC 开时孔内对流冻死（δ=1/√(εD_lu)=0.0065 格）
   ⇒ ρ 堆到 3.93 后 NaN@800。上限 = 弱可压格子声速 c_phys = 0.115 m/s vs 真实 ~440 ⇒
   **压强容量差 1.5e7 倍**。⇒ 「2.5e6」是**载体能力**逼出来的标定值，不是物性；正解 =
   体积源/不可压投影（挂账的 incompressible 开发）。
5. **[非物理，已删] `drho_cap` 产气节流 / `coolEnhance` ×5 / `cylCorrection`。**
   `drho_cap` 见上表（只放行 3.66 % 质量给流场）。`coolEnhance` 只对 T⁴ 交换的**冷却支**乘 5
   ⇒ 破坏基尔霍夫/详细平衡；`cylCorrection` 在恢复场上再加一道 `-(1/r)dT/dr`，而 mode-20
   逐链接记账**已隐式施用 C_r**（`test_ax_cr_operator_identity` 实测到 f32 舍入 1.9e-6）⇒ 双重计入。
   两者 退役，且**位级中性可证**（缺省下它们是 `ti.static` 假分支：双树 4000 步
   旗舰腿 11/11 场 SHA256 全等）⇒ 归档数字没被它们买过，只是被它们「装在旁边」。
6. **[已知偏置，仍在役] 固相热扩散率常数 `1.6534e-7`。** 它 = `0.25/(630·2400)`，用的是**表观**
   密度 630；`b40ab751`（）用**独立验证**（不是拟合）判明正确值是
   `0.25/(1050·2400) = 9.92e-8`——Park 688 K 实验的球心-壳面梯度按升温解反演
   α ≈ **9.2e-8**（距矩阵密度值 7 %，距我们这枚 5.5 倍）⇒ 现役常数**快了 1/(1−ε)=1.67 倍**。
   同次重跑（688 K、darcy-high 6e10、1200 s 那条腿，注意**不是**旗舰口径）给出：
   t=100 s 球心 **447.4→388.8 K**（实验 382.0）、te50/OF **0.767→0.901**、
   te10/OF **0.703→0.809**、char/实验 **0.828→0.848**、T_eff−OF **+21.7→+18.0 K**。

   **家族内部现在有两种固相口径**（`ax_campaign_actual_caliber.py` 实测 10 条腿）：

   | 腿 | `thermalPropertiesSolid.thermalDiff` | d_lu_S | ω_S | 后果 |
   |---|---|---|---|---|
   | `688..._ofalign`（扫描基配置） | **derived** | —（核内算） | — | 吃到 `b40ab751` 的修正 ⇒ 与归档不同 |
   | `688..._ofalign_kt`（旗舰）+ 8 条 T 腿 | **constant 1.6534e-7** | 8.27e-4（DT=5e-3）/ 2.48e-4（DT=1.5e-3） | **1.99013 / 1.99703** | `constant` 直接吃这枚值 ⇒ **1.67× 快值仍在役** |

   ⇒ 归档六炉温扫描用 `..._ofalign` + derived ⇒ **它的固相内部导热快了 1.67 倍**（修复前）；
   而旗舰 kt 腿今天仍以 `constant` 吃同一枚快值。**两条路都还欠一次统一**：要么全切 `derived`
   （P7 重跑时的正解），要么把这枚常数改成 `9.92e-8`。改它 = 动已发表 te/char ⇒ 用户裁定。
7. **[合法约束] `surfaceAreaMode: analyticSphere`、`Trange`、κ(T) 多项式、Park model-3 动力学、
   Table 5/6 逐相 cp/k、Zuk 的 ρ_s=630 表观口径。** analyticSphere 是精确 4πR² 的几何量；
   选它而非 strictGeometry 的**实测**理由 = PLIC 割格热容对比 106× 使固相能量当步多得
   1.30→2.22 倍（§21 判决），不是审美。气相 α(T) 走 N2 表 κ(T)×T/305 的推导链，
   已把 te10 从 **1.11×**（恒 α=1e-4）带到 **1.007× OF**
   （`*_ofalign_kt`，报告 §"κ(T)/α(T) 腿全程完成"）。恒 α=1e-4 相对它**自己**声明的 k/(ρcp)
   快多少，取决于密度基准——同一把尺子换基准给两个数，两个都合法：
   格子基准 ρ=1 ⇒ **1e-4 / 2.58e-5 = 3.88×**；gasState 物理基准
   ρ = 101325/(296.9·305) = 1.11877 kg/m³ ⇒ **4.34×**（远端文献里那句 4.65× 是
   ρ=1.119 的 300 K 版）。恒 α 那条腿的 d_lu_F = **0.5** > mode-20 窗 0.25
   ⇒ 子循环 m=2 自动武装，也是同一枚标定量的代价。
8. **[非物理，已结案] 2200 石英错填（口径事件，非这批腿）** 与 **[口径] `initialCondition.solid.rho`
   的表观/骨骼混淆**：后者在本仓已两次被判「630 是表观、骨骼 = 1050」（Zuk §5.3 逐字），
   `055d3968` 把 quartz 的 2200 改成 110 就是把同一枚判据推到别的材料上。

**结论（Q2）**：这批腿的「对上」**不是靠内核里的静默钳位**（钳位一条都不咬，逐条量过）；
是靠**声明值里的三枚标定量**：`pyroMassSourceTCalib`（+33 % te10，已退役）、
`emissivity 0.6`（约 10 % te10，已被文献值替换，但**没传播到 8 条战役腿**）、
入口速度取实测的一半（char +7.5 %，**10 条腿未改**）；另有两枚**仍在役**的标定/偏置
= Darcy 2.5e6（载体能力所致）与固相 α 常数 1.6534e-7（被独立测量判明快 1.67 倍）。

---

## 4. 本轮新增的三条口径缺陷（都是数出来的，不是读出来的）

1. **P3 发射率未传播**：10 条 h300 战役腿里 **8 条仍 `emissivity: 0.6`**（全仓跟踪集里共 9 份，
   含 1 份关辐射诊断腿）。仪器 = `scripts/experiments/ax_campaign_actual_caliber.py`
   （打印每条腿**实际**的入口值/发射率形态/αS·αF 类型与 d_lu·ω/Darcy/A22 钉位）。
2. **P5 入口速度未传播，且注释在两个方向上说反话**：17 份带该注释的文件里 **9 份已是 0.01、
   8 份仍是 0.005**，而那 4 行注释逐字写着「这里是物理速度 0.005 … 故不改值、只登记」——
   对 9 份是假（值已改），对 8 份是「把没做的事写成刻意不做」。
   **把判据写成通用规则之后，破损面比这个数字大三倍**：全语料扫「入口注释断言的速度口径 !=
   该文件解析出来的值」共 **49 份跟踪配置**，其中 32 份是另一型谎言——注释说「这里是**格子速度**
   （LU），非 m/s，0.01 = 5e-3 m/s = 忠实值的一半」，而文件声明 `basic.units: si`
   ⇒ loader 会换算，那条腿实际跑的是 **0.01 m/s**（口径从 LU 时代抄来的注释没跟着 SI 迁移改）。
   另外 12 份注释里 `u_lu = 0.025` 那半也是错的（dx2000 腿是 0.1、三份 `_dt1p5e3` 是 0.0075、
   0.01 腿是 0.05）。修复 = `scripts/experiments/repair_inlet_velocity_comments.py`
   （文本外科、幂等、`--check`、逐文件「解析树不变 + 只动注释 + 行数不变」收敛检查），
   门 = `tests/misc/test_inlet_velocity_comment_honesty.py`（8 腿，含把 **8 条 kt 腿仍在 0.005**
   钉成登记项的腿：将来把它们改成 0.01 时这条必须红，不许静默漂移）。
   **独立证据**（不用 applier 自己的收敛检查）= `scripts/experiments/prove_comment_only_diff.py`
   ⇒ 49 files / 434 changed lines inspected / **0 problems**：每份的**解析树逐字段相同**、
   每条改动行的**代码部分相同**、行数不变；`git diff --numstat` 49 files **217+/217−** 逐文件配对。
   **值本身一个没动**（改它们 = 让 8 条腿第一次真的按实测入口跑，属物理变更，归 P7）。
3. **同一家族里两套固相 α 口径并存**：扫描基配置 `..._ofalign` = `derived`（已吃到 `b40ab751`
   的 1.67× 修正），旗舰 `..._ofalign_kt` 与 8 条 T 腿 = `constant 1.6534e-7`（**没吃到**）。
   ⇒ 「同一家族只改一个旋钮」的 A/B 阶梯在这条键上其实改了**两个**东西（格式 + 口径）。

---

## 5. 仪器与门（本轮新增/复用）

| 件 | 用途 | 读数 |
|---|---|---|
| `scripts/experiments/park_ax_leg_provenance_audit.py` | 130 份 park/ax688 的格式/退役键/自洽/地板/钉位普查 | 130 / 0 退役键；`!! … D_lu → OLD-floor band` 点出被 `5ccf164e` 换档的声明 |
| `scripts/experiments/ax_campaign_actual_caliber.py` | 战役腿**实际**口径（解析值，不信注释） | 10 条腿；8 条 ε 仍 `const:0.6`；8 条 u_in 仍 0.005；9 条 αS `constant`；3 条 ω_S 贴在实测精度界上 |
| `scripts/experiments/ax_bgk_clamp_reachability.py`（既有） | BGK ω=1.8 可达性 | 166 腿 / 3 会被夹 / 0 条锚点腿 |
| `scripts/experiments/ax_omega_fleet_census.py`（既有） | 标量 ω 排实测精度界 | 旗舰 TS 坐界上；3 条 OUTSIDE（`biomass_gasifier_ax` 等） |
| `tests/misc/test_inlet_velocity_comment_honesty.py` | 注释与解析值不得互相打脸 | 见文件 |

**引用纪律**：本文任何 te/char/T_eff 都是**报告记载读数**，绑定它自己的腿与树
（`a4f2e018` / `b40ab751` / 旗舰 kt），不是当前树上的读数；当前树上要拿数，必须按 §3.6 的
`derived` + Eq.15 + 0.01 入口重跑（P7）。
