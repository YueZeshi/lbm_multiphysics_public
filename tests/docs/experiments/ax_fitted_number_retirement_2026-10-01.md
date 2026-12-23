# ax/2D/3D 拟合数退役与忠实口径 · 第一批（P0/P1a/P3/P5，）

用户裁决（本轮）：「拟合数不管在不在用都移除、精简代码；反射率全部修复成文献值然后再进行仿真；
入口速度等有实验值的量保持实验值；辐射必须保证物理；构造默认用规整数不要用真实数据；
chemical 需要修复；pyromass 从物理角度评估；优先保证 AB。」
四项细案裁决 = Eq.15 爬坡 / 全家族重跑替换 / pyroMass 先推导再判 / 范围含 2D-3D 共享层。

代码范围：`refactor/solver-format-unification`，起点树 `a4f2e018`（含 `043d2ea8` 钳位修复）。
本轮**未提交**（用户未要求提交）。

- 上一轮的扫描/判据 = `ax_h300_furnace_sweep.md`（本文件改的就是它那六条腿的口径）
- 迁移仪器：`scripts/experiments/migrate_emissivity_park_eq15.py`、
  `migrate_inlet_velocity_measured.py`（都可复跑、幂等、默认 dry-run）
- 新门：`tests/core/test_emissivity_udf_seed_guard.py`（4 项，两处原位篡改验过有牙）

---

## 1. P0 两个标定乘子退役（`cylCorrection`、`coolEnhance`）

| 键 | 内核位置（唯一一份，在 `_step_sources.py` 不在 `_flow.py`） | 为什么不物理 |
|---|---|---|
| `cylCorrection` → `TS_cyl_correction` | `_step_sources.py:1643-1652` | 在恢复出的 TS 场上再加一道 `-(1/r)dT/dr` 源；而 mode-20 的**逐链接面通量记账已经把 C_r 隐式施用**（`tests/axisym/test_ax_cr_operator_identity.py` 实测隐式算子与圆柱 FV 预言逐格吻合到 f32 舍入 1.9e-6）⇒ 开着就是**双重计入**；且它登记在 `radiationProperties` 名下却根本不是辐射项 |
| `coolEnhance` → `TS_cool_enhance` | `_step_sources.py:1699-1706` | 只对 T⁴ 交换的**冷却支**（TS<Tamb）乘 5、加热支不动 ⇒ 破坏基尔霍夫/详细平衡与固相能量账；5.0 是在**一条**腿（cool5）上调出来的 |

落地：两字段、两内核分支、loader 两块删除 ⇒ **改名拒绝**（`drho_cap` 先例，任何值包括 0/1 都 raise，
消息写明为什么退役）；4 个配置摘键并注明「本腿现=无旋钮基腿」；
`tests/axisym/test_ax_cyl_correction_knob.py` 与 `scripts/probe/probe_ax_cyl_correction_knob.py`
整文件删除（随能力退役，同 legacy 仪器先例）；`scripts/test_mode16.py` 去掉那行赋值；
两棵门的腿改成正向拒绝矩阵（`test_ax_format_hygiene` 5 参数 + `test_config_loader` 2 参数，
后者用**没有该字段的** solver 证明拒绝不再被 `hasattr` 门控 ⇒ 2D/3D 不再只发「无效果」警告）。

**位级证据**（`ax_thermochem_guard_bitwise.py`，双树各 4000 步、旗舰 h300 ofalign 配置）：
11/11 场 SHA256 全等、**所有场最大绝对差 = 0**；活性自检通过
（TF_S 归一 0.027→0.215、ρ∈[0.884,1.016]、wood 库存有量 ⇒ 辐射/换热/化学路径都真跑）。
⇒ 缺省下这两支是 `ti.static` 假分支，删除对生产链完全惰性。

## 2. P1a 死码：`rho0 = 1.185`（2D/3D 各一份）删除

全仓 `.rho0` 零读取者（porosityEvolution 的 `rho0` 是同名局部量，不相关）。
**未删** `TS_Pr`：它虽无内核读者，却是 `_core._MODEL_ATTRS` 里 `"Pr"` 的别名靶点——
删字段而留别名 = 写入落到被丢弃的代理上 = 本仓「物性属性桥」红线点名的静默丢键路径。
它归 P1b 处理（默认 0.71 → 规整 + 用到才要求声明）。

## 3. P3 发射率全部取 Park 文献值（Eq.15 爬坡）

现状普查（189 configs / 191 个标量 + 53 个 UDF 声明）：

| 机制 | 数量 | 出处 |
|---|---|---|
| 标量 `emissivity: 0.6`（particle 区） | 124 | **无出处**；`4c9c4ad9` 已判「隐性补偿过快的加热」并把父配置改成 0.9，纠正从未传播到子代（AGENTS §25.5） |
| 标量 `0.9` / `0.7` / `1.0`（particle） | 28 / 3 / 2 | 半修正 / Park ε_w / border-layer 字面复刻 |
| `emissivityUdf: "0.6 + 0.32*…"` | 52 | Park **形状**、锚在同一个无出处的 0.6 上（补偿写进了爬坡本身） |
| 其他材料的区（wall/plate/plug/wool/biomass/sample） | 53 | 钢/陶瓷/保温棉等有据声明值 ⇒ **有意不改**（改成木/炭律本身才是不物理） |

仪器按**辐射口径**分三桶（不是按数值）：

- **A · ax 表面口径 121 个** → `emissivityUdf: "0.7 + 0.22*min(max((T-450)/100,0),1)"`，
  并**删掉**被遮蔽的标量（ax 内核 `_emissivity_local` 在用处直接算 ε(T)，字段只是 OFF 路径）。
- **A2 · 2D/3D 表面口径 13 个** → 同一爬坡 **外加** `emissivity: 0.7` 种子，原因见 §3.1。
- **B · Zuk border-layer 口径 2 个**（`absorptionLayerThickness` 在）→ 标量 **ε = 1.0、无 UDF**：
  Eq.20 用同一个 `a_s` 管发射与吸收，Kirchhoff 已把 ε 折进 `a_s`（`_bl_e1_dry` 腿本来就是 1.0），
  这里装爬坡 = ε 计两遍。

结果：136 files / 189 键行替换 / 收敛自检 0 residual。

### 3.1 本轮抓到的静默口（台账 **A39**）

ax 与 2D/3D 的 ε(T) 是**两套生效机制**：

- ax = 内核内求值（`_step_sources.py::_emissivity_local`）⇒ 只需要 UDF；
- 2D/3D = 宿主**逐步刷新 `TS.emissivity` 场**，而刷新只改写「标量已经播过种（>0）」的格
  —— 那枚 mask 就是表面辐射的沉积 mask（strictGeometry/analyticSphere 只给辐射格播种）。

⇒ 在 2D/3D 上删掉标量只留 UDF，场恒为 0、刷新无处落地、**辐射静默关闭、不报错不警告**
（= A4/A8/A9 那一族「键写了不生效」）。迁移本身会踩中它（13 个 2D/3D 配置）。

处置 = 变成硬失败：`common/_evolution_udf.refresh_evolution_fields` 在 UDF 已武装而场全零时
raise，消息点名修法（保留 `emissivity: 0.7` 作种子）。
门 `tests/core/test_emissivity_udf_seed_guard.py`（纯 numpy、默认道、4 项）钉三件事：
未播种必须 raise / 播种格按局部 T 取到 0.7↔0.92 两端（活性）/ **未播种格必须保持 0**
（钉的是 mask 语义本体，防「顺手改成全场写」）。两处原位篡改各自打红一条腿。

### 3.2 生效性实测（读内核，不读代理）

旗舰 h300 ofalign、同夹具只换发射率，@t=120 s：

| 量 | ε=0.6（归档口径） | Eq.15 | Δ |
|---|---|---|---|
| TS_center | 454.133 K | 470.278 K | **+16.1 K** |
| TF_center | 458.044 K | 474.537 K | +16.5 K |
| wood 库存 | 5.16025e-3 kg | 4.99601e-3 kg | ×0.968（更快） |

方向与上一轮六温度扫描 §7 的独立读数一致（Eq.15 ⇒ te10 −13…−14 %、T_eff +2.7…+5.4 K）。

## 4. P5 入口速度取实测值（Zuk 2022 Table 10 = 0.01 m/s）

家族自 SI 迁移前就跑**一半**（0.005 m/s），旗舰配置自己的注释记着
「忠实值 = 0.01，本家族历史腿跑的是它的一半…故不改值、只登记」——
登记是诚实的，但这个偏差随后**传播到 91→110 个配置**、成了隐含基准。
本轮 88 个配置 0.005 → 0.01；**22 个刻意变流量的诊断腿保留原值**并列出
（`ax688_diag_*`、`*_slow*`、`*ofvel*`、`*darcy*`、`vv_*`、`*_probe*`、`*_grid_*`）——
它们的主题就是扫流量，改了等于毁掉判据；`ofvel` 那一支本来就跑 0.01。
效果 @120 s：TS_center 470.3 → **472.7 K**（+2.4 K），char 峰值 +7.5 % ——
与登记的「气侧对流 62× 只动 te 2.6 %」同量级。

## 5. P1b 的前置普查：靶子比清单上小得多（而且清单是仪器读的，不是我估的）

新仪器 `scripts/experiments/property_inheritance_census.py`——**不手抄 loader 的分支逻辑**
（手镜像会漂移），而是走生产路径 `SimulationRunner._load_all() + _load_initial() +
init_simulation()`（不步进），然后**读内核实际读的字段值**（AGENTS「读内核而不是读代理」），
把「该分支是否被这个算例武装」交给 loader 自己解析出的 model 枚举判定。
每配置一子进程（Taichi 同进程 ~9 个求解器即崩的既有记载）。读数 =
`docs/audit/property_inheritance_census.json`。

189 配置扫过，182 加载成功，7 失败（** 下午复跑 = 186 / 3**，四条已在 §9 修好，
下面的 7 条是首轮读数，逐条状态见 §9.1）：

- **6 个是既有**（同一台仪器在 HEAD 配置树上跑出同一错误逐字确认）：
  `compare_3d_pyrolysis` / `thick_particle_3d_cylinder`（`porousModel: None`）、
  `park_open_2d`（mass_fraction 开放面需封闭壁）、`park_macro_ax_m3_zukic`
  （analyticSphere 与 absorptionCoeff 冲突）、`biomass_bed_ax`（STL cut-cell 容量不足）、
  **以及 `..._h300_nocap_zukprop` 仍带 `basic.pyroMassSourceCap`** ⇒ 该腿今天**加载即死**
  （09-28 删键时漏摘这个后来新建的配置；修法 = 摘键，但会动那条腿的归档口径，与 P7 一并做）。
- 1 个是未跟踪的草稿文件 `configs/my_case.yaml`（无 HEAD 基线，且 `Trange [0,1]` 的
  老毛病；本轮迁移**没碰过它**——它只有注释行里有 emissivity）。

普查的两条实质读数：

1. **纯「静默继承库默认」只剩 1 例，而且是我自己的假阳性**：
   `..._ofalign_kt` 被读成「继承 TF_conductivity=0.0258」，实际它走 POLYNOMIAL κ(T) 分支、
   标量根本不进内核 ⇒ 谓词补上「标量只在 `conductivity.type: constant` 时被读」后归零。
   ⇒ **诚实结论**：库里的材料默认几乎不被读到，因为配置基本都显式声明了物性；
   P1b 的量级远小于 §7 清单的观感。
2. **真正活着的一条 = 逐相表的「半声明」**：4 条腿（ofalign / ofalign_kt / zukcp / zukfull）
   声明 `solidCp: {wood 2400, intermediate 1500, char 1500}` 三相，而内核表是
   **四相**——`moisture=4200` 由库表补上（配置从未声明过它）。
   在这四条**干木**腿上惰性（moisture 0.0 ⇒ 权重 0），但那 8 条**湿腿**
   （moisture > 0）的蒸汽热容就是**从库里掉下来的 Zuk 值**。⇒ 这条与「湿腿重跑」是同一件事，
   正解 = 表不再带材料默认 + 缺一相即点名拒绝 + 配置把四相写全。

⇒ P1b 因此收窄成三件小事实：库表清空并把值写回配置（位级不变，双树 A/B 证）、
四个标量默认换中性哨兵 + 「用到才要求声明」、给「半声明的逐相表」加拒绝门。
`TS_Pr` 因是 `"Pr"` 别名靶点而保留（删字段留别名 = 静默丢键那条红线）。

## 6. 仪器的共同教训：批量改配置一律文本外科

先用 ruamel round-trip 写了发射率迁移，实测附带伤害：**2 个文件掉了与发射率无关的注释块**
（注释挂在被删键上，随键一起消失）、**2 个文件的 `author:` 标量被重新折行**。
`migrate_yaml_units_si.py` 当初选文本外科正是为此。⇒ 两个迁移都改成逐行手术 +
「parse 定位、count 校验、歧义即拒写」，终态差异审计 = **140 files / 越界行 0**。
另一处自纠：迁移函数的 `edit()` 算出替换却漏了写回，靠「写完必须重新判定」那条自检
在第一份文件上就中止（零污染）⇒ **迁移器必须自带「改完再判一次」的收敛检查**。

## 7. 归档数字的状态（用户裁决 = 全家族重跑替换）

自本提交起，`data/benchmark/ax_macro_tga_legs/**` 与 `h300_furnace_sweep/` 的
全部 te / char / T_eff / tec99 读数在**当前配置**下**不可复现**（ε 与入口速度都变了）。
这不是回归，是授权的口径修正；重跑排在本文件 §8 剩余项之后（P6 还会再动一次物理，
过早重跑要花两遍机时）。

## 8. 仍开放（顺序即下一步）

1. **P1b 构造默认去「真实数据化」**（量级见 §5，比清单观感小得多）：靶子——
   `TS_conductivity 0.20487`(校准) / `TS_species_cp·cond`(Zuk Table 6 整表当库默认，
   仅 10/8 配置显式声明) / `TS_capacity 1500` / `TF_conductivity 0.0258` /
   `common/_thermal_base 3e-5` / `_reaction_base.ref_mmass 0.028`(不可配置、±36× 反应热账) /
   `TF_Pr 0.71` / `LBM3D drho_cap 1e-4`(逐案稳定性常数升成库默认，且 2D 不钳、3D 钳) /
   Sutherland `As=1e-6,Ts=70`、Rosseland `dp=1e-3`、`app.py surfaceNu 7.1/charLen 0.026`。
   方案 = 库默认换**中性规整哨兵值 + 用到才要求声明（raise）**，
   同时把「此前静默继承材料数据」的配置**显式写明它们当下实际在用的值**
   ⇒ 迁移本身位级不变（双树 A/B 证明），变的只是谁声明。
2. **P2 化学**：`_chemical.py:516-517` 等温驱动 600 K 占位（无温度模块时 Arrhenius 吃的温度，
   189 配置无一能声明）→ 改显式要求；A21（多反应腿 drho 只到物种净产气 48.8 %）用步精确双台账结案；
   `_chemical.py:605` 用紧凑非 FIX 序号读全序号 `sp_isInert` 的 latent 一行修。
3. **P4 辐射物理性**：单侧乘子已删；剩 `ab=180` / `surfaceSV=13` 那对历史等效值退役、
   `Σ(S/V)·V=A` 恒等式腿、以及 ax Rosseland 分支读**静态场**（`_step_sources.py:487`）而表面
   块读 UDF 的不自洽（0 配置在用，登记）。
4. **P6 pyroMass 口径**：`pyroMassSourceTCalib=305` 让 ρ 账 ×2.26 而物种/焓账不乘
   ⇒ 三本账不再共享同一质量恒等式。先写三账步精确台账 + 预登记预测，再跑加/不加两腿判退役或推广。
5. **P7 重跑替换**：以上落地后，六炉温 ×{忠实 ε, 实测入口} 一整套 + ax688/park 承重腿，
   旧归档移入 `legacy-calibrated/` 并出对照表。

## 9. 配置参数整理：加载期警告才是台账（12 类 / 312 条，普查带 warning 捕获复跑）

§5 那版普查只读「物性落到哪个字段」，没读加载期 warning。把 `_Quiet` 换成
`_Recording`（继承 `logging.Logger`，收下 loader 每条 warning/error）之后重跑全 189 条：
**186 加载成功 / 3 失败**（§5 记的 7 条里 4 条已修），
**12 类警告形状 / 312 条实例**。这才是「旧参数」的实测清单——不是我以为的那份。

| 类 | 条数 | 判读 | 处置 |
|---|---|---|---|
| `chemical fixedValue` 反应物种回落 zeroGradient（A8 告示） | 142 | 只列 N2 的入口面写法，全家一致 ⇒ 告示在、行为是「零穿透」 | 未动（真水库语义 = 用户决策项） |
| `vtk interval … exceeds the run length: only the step-0 field` | 119 | **§25.7 的根因还躺在配置里**：interval 口径 = 物理秒，dt=1 时代的 10000/20000 在 DT=1e-3 腿上 = 万年 | **P7 的前置**（不改就跑完仍然没场可复核）；机械规则需人定 N，不猜 |
| `surfaceAreaMode auto -> volumetricSV fallback` | 10 | 球区 auto 偏好已判**错**（AGENTS ②「未翻默认」），这 10 条正在吃错的那一支 | 逐条显式声明（analyticSphere / 有意 volumetricSV），属 P4 |
| `basic.pyroMassSource: false` = pre-A19 死存储（+「chemistry 写了 drho 但这条路径不消费」） | 7 + 7 | **合法**：§28.4 裁决钉 OFF 保归档，两条告示就是钉位的回声 | 不动，P7 重跑时按裁决解钉 |
| `pyroMassSourceEnthalpy: false 不带出生焓` | 3 | 合法：同上，焓伴生项的 OFF 钉位告示 | 不动 |
| **`pyroMassSourceEnthalpy=… is not a recognized basic-section key`** | **7 + 1** | **新缺陷 A40**：键在 loader 被读（`basic.get("pyroMassSourceEnthalpy")`）却没登记进 `_BASIC_KEYS` ⇒ 8 条**承重归档钉位**的配置被告知其钉位无效 | **已修 + 已加门**（见下） |
| `initialCondition.solid not specified (module.porous_media=True)` | 5 |  porous 开而无固相区：`_vv_sphere_viz_nos`/`vv_poiseuille_inout` 是纯流可视化，`pine_bed_3d_*` 三条待判 | 登记，未动 |
| `basic.scalarOutflowIncomingOnly` deprecated（正字 = `flowProperties.*`） | 5 | 双入口收敛后的旧拼写，仍接受 | 机械迁移，未动（改了零行为差，但不属于本轮判据面） |
| `reaction …: deltaH 声明 mole-based 而活性路径按 J/kg 入账` | 6（1 个配置） | `compare_ax_pyrolysis.yaml` 的 255000/−300000 就是 Park 的 **J/kg** 数 ⇒ 落账正确、声明说反话；该配置今天**加载即死**（porousModel 缺失），属另一条 | 归 P2：改法有两条（`unit: mass-based` 或摘 deltaH 走 fixDH=False），**先查 `add_reaction(unit=)` 还有没有别的消费者**再动 |

### 9.1 A40 = `_BASIC_KEYS` 与代码读过的键失联（双向都可能，已做成常驻门）

`units` 那次（ 之后，153 配置被告知「NO effect」而 loader 正在换算速度）是单向事故；
这次 AST 双向扫出来 **4 处漂移**：

- **读了没登记**（假警报）：`pyroMassSourceEnthalpy`（8 条腿，其中 3 条是 §28.1 的
  `_drho*` 归档钉位——警告等于叫用户把自己保复现性的键摘掉）、`darcyExactIntegrator`
  （0 配置在用，但报告 §12 把它写成逐腿 opt-in 的正道 ⇒ 第一条腿一写就挨喊）。
- **登记了没读**（接受即忽略 = 这条警告存在的理由本身）：`offlineCache` 与 `advOpt`。
  `offlineCache` 是 明令移出的，`basic.ibm` 那次合并冲突取**并集**把它和 `advOpt`
  一起带了回来，还留下一个 `"advOpt"` 写两遍、`"ibm"` 写两遍的重复字面量 ⇒ 判决记录被合并
  静默作废，且**文件里的注释仍在宣称它已被移除**（注释与代码互相打脸）。

修法 = 键登记补齐 + 摘掉两枚未消费键 + 注释重写为「两半都是同一类漂移」+ 常驻门
`tests/core/test_basic_key_registration.py`（默认道、零 JIT、AST 纯 stdlib，5 条腿）：
① 两个扫描各自自证读到 ≥15 个名字（门必须自证读到了东西，`has NO TEETH` 那族）；
② 消费未登记 ⇒ 红；③ 登记未消费 ⇒ 红；④ 点名 `pyroMassSourceEnthalpy` /
`darcyExactIntegrator` / `units` 三枚必须**同时**在册且被读（下次删读取点而不摘键、或反之，
都会红在这里）；⑤ 双向篡改探针（摘 `units` ⇒ 只有 ② 红；塞 `offlineCache` ⇒ 只有 ③ 红）。
`_BASIC_KEYS` 里出现非字面量元素 ⇒ 直接 `AssertionError`（门读不到就不出绿判据）。
`author/date/type` 是刻意的元数据白名单，写死在门里并给了理由。

复验：单配置走生产路径重跑（`property_inheritance_census.py --one
configs/ax688_long_strictzh_drho.yaml`）⇒ 假警报消失，**该留的那条告示还在**
（「false injects the pyrolysis gas … WITHOUT its birth enthalpy」）。

顺带一条同源读数（同一次扫键摸到的）：`app.py::aot_fingerprint` 的 `"solver"` 字段读
`basic.get("solverType", basic.get("solver", "lbm"))`，而全仓正字是 `basic.solver_type`
（`runner.py:258` 读它并对越界值 raise），两个别名**没有任何配置声明** ⇒ SLBM 算例在指纹里
恒记成 `lbm`，即**两个不同二进制共享同一指纹**，`AotMismatchError` 该响时不响。
已改为读 `solver_type`（0 配置声明任一拼写 ⇒ 对现存算例逐位惰性，判据面零变化）。

## 10. 测试集合精简：第一批只删「可证自己不死」的

清点仪器 = 只读 Explore 走 `--collect-only`（两条道次分别计数，264 个 `.py`、
2200 项展开计数），结论表落在这里；**判据级合并（形状门 / 配置校验族那种）只列不做**，
因为那些是「一个判据的多份抄本」，删之前要按缺陷名逐条给归属证据（仓规）。

**实测骨架**（清理**后**复测，绑当前工作树）：`tests/` 全集 **2199** 项，默认道 **1423**、
slow 道 **776（35.3 %）**；清理**前**同一条 `--collect-only` 报 2200 / 1424 / 776，
与「删掉 6 项」的算术差 5 项未逐项归因（清点用的是 `grep -c` 的 defs 列 + 递归列表的
default 列，两套口径不同源 ⇒ 引用任何一个数都要写是哪一棵树）。
**99 个模块在默认道一项都不收集**。AGENTS 记的「53 % 是 slow」与「axisym 131/250 = 52 %」两条
现在都不成立（axisym 含 strict = 315/474 = **66.5 %**，全仓 = **35.3 %**）⇒ 道次账要绑树读。
另一条与记载相反的实测：`tests/axisym/test_ax_temperature_mapping.py` **没标 slow**，
它的两条 120 000 步生产腿是**默认道里最大的单项**（AGENTS 自己也写了「快道最大单项」，
只是把它算进「慢道占多数」的叙述里）。

已执行（三类，全部可证零覆盖损失）：

1. **8 个「名字叫 test_ 但两道次都收 0 项」的脚本移出测试树** ⇒ `scripts/probe/`
   （`ax_interface_probe.py` / `ax_poiseuille_profile_fit.py` / `ax_slbm_poiseuille_experiment.py` /
   `complex_geometry_sparse_matrix.py` / `ibm_cylinder_probe.py` / `ibm_smoke_probe.py` /
   `ibm_stokes_probe.py` / `radiation_model_probe.py`）。
   它们全是 `if __name__ == "__main__":` 手工脚本、零 `def test_`。留在 `tests/` 里的代价是
   **具体的**：AGENTS 记的那次 8b2f0fb4 IBM 全路径 NaN 活了两个月，起因就是「三个 IBM 测试
   全是 `__main__` 脚本、零 pytest 覆盖」，而 README 当时正把它们列成
   `test_ibm_cylinder.py | Re=20 cylinder, CD=2.22 (ref ~2.04)`（一个不再可复现的数）。
   ⇒ README 的 IBM 验证表改指真正会跑的三门（`test_ibm_cylinder_guard` /
   `test_ibm_3d_guard` / `test_ax_ibm_guard`），手工探针单列并标「pytest 收 0 项」；
   `docs/dev/sparse-macro-fields.md` 的复选框同步改路径。dated 报告里的旧路径按仓规不回写，
   读本节当映射表。
2. **`tests/flow/test_mrt_inlined_matrices.py` 删除**：整个文件是一条
   `@pytest.mark.skip` + `def ...: pass`，判定内容 = 0；它自己的 docstring 点名接管者
   （`tests/core/test_mrt_D2Q9_matrix.py`），而 `test_mrt_inlined_matrices_3d.py:6` 早就写着
   「following the 2D precedent, **removed in 7036f41**」⇒ 删掉是让树追上已经记了的账，
   顺带走掉默认道里一条恒 SKIP 行。
3. **`tests/test_mrt_matrices.py` 删除**（5 项，`tests/` 根上的孤儿，两道次都跑）：
   两条判据都被**严格更强**的实现覆盖 ——
   D2Q9 半边被 `tests/core/test_mrt_D2Q9_matrix.py`（导入源码 `mrt_transform_D2Q9` 并与参考表比，
   另含「旧系数必须不闭合」的回归腿）覆盖；D3Q19/D3Q7 半边被 `tests/flow/test_mrt_inlined_matrices_3d.py`
   覆盖（除了 `M@invM=I` 还钉 `invM7 == np.linalg.inv(M7)`）。
   而且 `docs/archive/audit-snapshots/THEORY_ANALYSIS_REPORT_REVIEW.md:161` 早就判过它这一族
   的弱：**独立重建矩阵的 roundtrip 通过了却没抓到源码系数 bug**。
   连带两处指针改指 keeper：`src/LBM/LBM2D/_collision.py` 模块头的
   「verification lives in tests/test_mrt_matrices.py」与 `scripts/select_tests.py` 里
   `kernels` 道为「tests/ 根下没有目录道」而点名该文件的那条特例（根目录现在没有测试模块了）。

未做（列出来给裁决，**不顺手删**）：

| 候选 | 重叠证据 | 为什么这轮不动 |
|---|---|---|
| 13 个 ax AA/MRT/SLBM 模块级 `skip`（同一句 决策） | 一条都不跑 | 那是「组合待开发」的**再启用面**，AGENTS 判的是 skip 不是 delete |
| 2D Poiseuille 形状门 ×6 文件 | 同一判据（归一化 R²）在 NEE/NEBB/AA-NEBB/Bouzidi/Regularized/wall_bc 各抄一份 | Bouzidi/Regularized 各自**只有这一处**有形状门（A36 还记着 3D Bouzidi 从未编译）⇒ 删一个就少一个 BC 模型 |
| `test_pure_diffusion` 的 stable/decayed 腿 | `test_diffusion_accuracy` 同题给 R² + 收敛阶 | 前者是 NaN 门、后者是精度门；NaN 门在 slow 道，删了就没有「扩散算子不炸」的廉价腿 |
| `test_mrt_split_poiseuille` | 自述「剖面匹配由 validation_poiseuille_2d 覆盖」，5 条全是有界性 | 与 `test_mrt_split_stability` 二选一才谈得上合并，两者组合不同，需实测 |
| `test_force_full_weight` 的两条幅值腿 | 与 `test_force_momentum_gold` 的同名判据同源 | 另两条（默认极性 / setter 往返）是 API 契约，不能连坐 |
| 配置校验族 5 文件 / ~249 项（`config_robustness` 115 + `fuzz_catalog` 49 是语料枚举） | 一个判据族：坏配置 raise、好配置加载 | 默认道最大体量；先量「删 N 项后覆盖率是否仍 = 全规则集」再动 |
| `make test-sweep` | `sweep` 标记在 pyproject 与 Makefile 都在，**0 个文件携带** | 道建了、降级从未执行 ⇒ 要么把多点阶梯真挪进去，要么删道；这是取舍不是清理 |
