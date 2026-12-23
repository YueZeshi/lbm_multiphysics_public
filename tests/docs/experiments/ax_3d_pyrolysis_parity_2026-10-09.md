# 3D 热厚颗粒 vs ax：22.4 K 球心温差在一棵树上是没了，但差在壳层

> **勘误横幅（2026-11-15 加，正文不回写）**：本报告的读数绑在合并树 `379d01ef` 上，**已不可复现**。
> 2026-11-15 用同样的三份配置逐字复制重跑（`configs/_parity20261115_{ax_off,ax_on,three_d}.yaml`，
> 只改输出路径），t=20 s `TS_center` 得到 **ax_off 511.06 / ax_on 511.06 / 3D 644.25 K**，而本报告记的是
> 584.66 / 584.32 / 582.63 K——两个方向都漂了（ax −73 K、3D +61 K）。⇒ 「3D 与 ax 只差 2 K」**不能**
> 再当一致的证据引用；现行判据见 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §8.4–§8.6.2
> 与 `docs/devlog/2026-11/2026-11-15.md` 的 e-2026-11-15-09。本文件以下内容保持原样，只作历史。

日期：　分支：`feat/ax-idealgas-expansion-source`
合并：`379d01ef` = `gitee/develop@c034307b` ⊕ 本支（分叉性质先证：merge-base `078f645f`，
本支 +17 / 对方 +23 ⇒ 内容分叉；`merge-tree` 预览零文本冲突）
仪器：`scripts/cases/run_parity_legs.py`（本轮新建，三腿串行、一腿一进程、清单落盘）
　　　`scripts/cases/compare_pyrolysis_2d_ax_3d.py`（配对判据台，壳/心探针同射线版）
　　　`scripts/experiments/lbm3d_slab_conduction_rms.py` +
　　　`tests/core/test_lbm3d_conduction_analytic.py`（本轮新建的解析导热第三方尺）
读数目录：`_tmp/parity/{ax_off,ax_on,3d}/`（CSV + final.json + manifest.json）

## 0. 结论先行

**用户的直觉成立，而且比预想的更接近：在同一棵合并树上，3D 与 ax 的球心温度只差
1.69 K（0.29 %）。** 报告 §12.3 记的那条 **22.4 K** 已经不复存在，
而**消失的方式是 ax 侧移动了，不是 3D 侧**：

| 时刻 | ax TS_c（10-01 归档） | ax TS_c（本树） | 3D TS_c（10-01 归档） | 3D TS_c（本树） |
|---|---|---|---|---|
| t=20 s | 605.1 | **584.3** | 582.6 | **582.6** |

3D 的球心读数**不变**（582.6 → 582.63），ax 自己降了 **20.4 K**。
⇒ 「3D 与 ax 不一致」从来不是 3D 的缺陷，而是**跨树引用读数**的产物——本仓已经
写过这条纪律（「任何『逐位』声明绑定码树 commit」、「跨腿引用前必须核 DT 与步数」），
这一次是它在一个 22 K 量级的判据上兑现。

**ax 那 20.4 K 的归因：本腿上仍未做，但上游刚提供了一条强候选（不同腿）。**
第二次同步（合并 `gitee/develop@7c5f836a`，合并提交 `e1ff95bc`）带进来
`tests/docs/experiments/ax_pyro_version_attribution.md`：四树 × 50 000 步
判决「这一批里唯一真正动了 ax 热厚颗粒热解结果的是**逐族径向-FV 子步记账修复**
`31fc35e6`」（修复前气相账整程读到初存的 **119–136 %**、颗粒烧失快约 2 倍），
同批的 `e51b55f7`（解析球面辐射面积按格体积分摊）只动早期流动/热瞬态
（u_max@25 s 0.08047→0.13985）而账本与烧尽轨迹基本不动，**其余全部逐位中性**
（含 TODO#1–#9 重构）。
那是在 `park_macro_ax_m3_688..._ofalign_kt_ab1`（DX=1 mm、DT=5e-3、darcy-high
6e10、辐射开）上量的，**不是本腿**（本腿 DX=DT=5e-4、darcy 2.5e6、无辐射）。所以
正确表述是：**头号候选已由上游证据指认为 `31fc35e6`，但它在
`thick_particle_ax_dt5e4` 上的 20.4 K 位移仍未实测归因**。判它只需两棵树跑本腿一次
（ax 腿 40000 步 ≈ 220 s，代价低），列为 §7 第 4 项。

## 1. 三条腿，以及为什么需要第三条

`thick_particle_ax_dt5e4` 与 `thick_particle_3d_axmatch` 这对「DT 匹配腿」在
**气体源物理上并不匹配**，而且是配置层面的不匹配，不是求解器的：

- ax：`basic.pyroMassSource: false`（§28.3/28.4 的归档钉位）⇒ 产气不进连续性方程；
- 3D：**没有这个开关**——`rho[i] += drho` 无条件消费，`basic.pyroMassSource` 在 3D
  只是记一条 warning 的空操作。

所以第三条腿 `thick_particle_ax_dt5e4_pysrc.yaml` = 只改 `pyroMassSource: true`
（焓伴生项**刻意继续 OFF**，因为 3D 同样没有出生焓对手项 = 台账 A16，开它就把一
处匹配换成另一处不匹配）。叶级差分实测该配置与父配置只差四个叶子
（`basic.name`、`basic.pyroMassSource`、`outputControl.vtk.path`、
`outputControl.snapshot.path`），两份 `validate_config` 均 rc=0。

七段物理参数（flowProperties / thermalPropertiesFluid / thermalPropertiesSolid /
chemicalProperties / module / initialCondition / timeControl）在合并树上**逐段
identical**，初木质量 `4.523893399645167e-05`（ax）对 `4.523893221630715e-05`（3D）
—— 第 8 位起差，与 10-01 的「逐位一致到第 8 位」同口径。

| 腿 | TS_c | TS_s | 壳−心 | conv | u_max | 逃逸 syngas |
|---|---|---|---|---|---|---|
| ax_off | 584.66 | 595.37 | +10.70 | 2.741e-3 | 1.82e-6 | 0 |
| ax_on（与 3D 同构） | 584.32 | 595.04 | +10.72 | 2.721e-3 | **4.20e-4** | 0 |
| 3D | 582.63 | 589.26 | +6.63 | 2.113e-3 | 1.89e-4 | 3.86e-9 kg |

**产气源不是那 22 K。** `u_max` 从 1.8e-6 涨到 4.2e-4（**230 倍**，产气确实在驱动
孔隙流），而球心只降 0.34 K、转化率只降 0.7 %，且 `ax_off` 与 `ax_on` 的整条轨迹
在 t ≤ 17 s 逐位重合（差 ≤0.1 K）。§12.4 的头号候选因此被**实测否掉**——transpiration
冷却在这个尺寸/这个转化深度（conv≈0.3 %）上是 0.3 K 量级，而不是 688 K 战役腿上
量出的 55–100 s 拖慢。

## 2. 解析导热门：3D 落在 ax 自己的带里（本轮最硬的一条判据）

10-01 报告 §12.4 明确拒绝继续互比，并把「把 ax 已有的解析固相导热验收移植到 3D」
列为 item 1（"最便宜、最锋利的一把尺"），因为 3D 此前**零覆盖**。本轮建了这把尺。

协议与 ax 门**逐字共用**（同一 band、同一 T_I/T_1、同一 D_lu=0.05、同一 L=48、
同一格心网格与近面掩蔽、同一参考级数——级数从 `tests/conduction_oracle.py` **导入**
而不是抄第二份，见 §4）。实测（本树）：

| 协议 | Fo=0.03 | Fo=0.05 | Fo=0.10 |
|---|---|---|---|
| 3D 声明式 `fixedValue`（= 加载器路径，**门的基准**） | | | **0.01173** |
| 3D 分布层播种（ax 门那种） | 0.02360 | 0.02119 | 0.01848 |
| ax 归档带（门 0.06） | 0.012 | – | 0.025 |

⇒ **3D 的固相导热算子与 ax 同精度**（两种协议都落在 ax 的带内），阈值直接**继承 ax
自己的 0.06** 而不是新调一个数——共享的尺才叫第三方。这条判据把「3D 内部传热算子
错」从名单上划掉，因此 §1 剩下的差异（壳层低 5.8 K、壳−心梯度弱 4 K）**不是**导热项，
只能落在壳层的**热输入**侧：气固换热在壳格的沉积、S/V 口径、以及 cut-cell 的固相
分数（3D 球面是 PLIC 割格，ax 的径向是 33 格球）。

顺带一条有用的排序：**声明式闭合比 ax 式的暴力播种更准**（0.01173 vs 0.01848）。
机理与本仓在开口 z 面上量过的那条同源——NEE 重建只补「不可能从内部到达」的那一个
来向槽、保留已经流送到达的出流槽，而把 7 个槽一律改写成 rest 态是更粗的边界。

## 3. 造这把尺的过程里，仪器错了四次（写死，别再犯）

第一次读数 RMS = 0.176 / 0.275 / 0.535 / 1.144（Fo 0.03→0.2），且绝热背面
`theta = 3.23` ⇒ 换算回物理是 **T ≈ −977 K**。看起来是「3D 固相输运造冷」的重大
缺陷。**它四次都是仪器自己的错**：

1. **两个写者抢同一面。** 纯固体格的 TS 越界行为是按**流动** BC 判定的
   （`_evolution.py:1666-1700` 读 `self.bc[...]`，不是标量场自己的 BC），而我让
   z 面流动 `periodic`（种群跨缝回绕）**同时**又要求标量面 `zeroGradient`（NEE
   重建也写这面）。判据台 `lbm3d_solid_ts_diagnosis.py` 把它分离出来：
   - A（流动 periodic + 声明式 BC）：`sum(S)` 在 4608 步后**保持不变**（总焓不动），
     而头部 theta=0、尾部 theta=2.24 ⇒ 缝在**搬运**焓而不是传导；
   - B（背面改 periodic）：无负温度、剖面平滑；
   - 正解 = z 面流动用 `wall` ⇒ 输运在边界反弹 = 真绝热，标量闭合成为唯一写者。
2. **「声明式 `thermalSolid: fixedValue` 完全不起作用」这条一度被写成生产缺陷，
   已被本轮自己的 E/F 段推翻。** 同一个「wall 流动 + 声明 fixedValue」，
   差别只在**什么时候**把 z 面变成 wall：
   - 在 `init_simulation()` **之后**翻（我这台仪器的做法）⇒ 全场 theta≡1、
     `sum(S)` 精确 0.0、RMS 0.41778，**面确实没加热**；
   - 在 `build()` **之内**（= 加载器 `_load_flow_bc` 先于 `init_simulation` 的顺序）
     ⇒ 正常加热，RMS **0.01173**。
   `F` 段另证：三变体的「两本账」在面格上**全部一致**（`S == Σg`），所以本仓为 ax
   记过的那条「只有 S 的重播进不了输运」**在 3D 不成立**——不要把它当普适规律搬过来。
   教训：**判「某个键没生效」之前，先按加载器真实的赋值顺序构造一次**；否则把
   仪器的构造顺序读成求解器的缺陷，正好是 A9 那条纪律的反向用法。
3. **「小扩散率 = 不运动」在 LBM 里是错的。** 牙齿腿第一版用 `alpha = 1e-9`，把标量
   弛豫推到 `omega = 1/(4e-9+0.5) = 2`——正是本仓为 D=0 标量记过的**恰好临界**那一角
   （3D 的 TF/TS 按 裁定不钳 ω）——场上出现的不是冻结而是**周期-2 ringing**
   （头五格 theta = 1.00/1.67/2.11/1.96/2.01）。改成与弛豫无关的负对照：**撤掉热面
   本身**（face4 也 zeroGradient）。规矩：负对照不许借道「被控量的极端值」，
   要借道「输入的有无」。
4. **播种先按 host 侧 numpy 写**（14 次数组往返/步），实测 **0.205 s/步 vs 求解器本身
   0.0016 s/步 = 128 倍**，这道门会变成 55 分钟。搬到独立 device 核后 4608 步 15 s，
   且 **RMS 与 numpy 版逐位同（0.01848）**。同 ax 演化刷新那次（2.68×）同一个教训的
   第二次兑现：诊断可以走独立核，但**别走宿主**。

另有两处更早的、同样是「先证明仪器能看见东西」的自纠：

- 特征模腿第一版注入 `sin(mode·π·z)` —— 那是**半正弦**（均值 2/π，在周期域上根本
  不是本征模），把一个正确算子读成「扩散快 7.7 倍」。改成真周期模
  `sin(2π·mode·i/nz)` 后：实测衰减 / 解析 `exp(−D k² n)` = **0.9964**（D3Q7 固相
  扩散系数算子正确，0.36 % 残差）—— 这条是 §2 结论的独立支撑。
- `describe()` 把 theta 当成归一化态 S 去乘 `v_scale`，印出的「T(K)」偏了 ~1300 K。
  theta 与 S 是两回事，换算式已改成 `T = T_REF + (S1 + theta·(S0−S1))·PHYS`。
- 单调腿极性写反（theta 随离热面距离**增大**），探针列打的 `monotonic=False` 把它
  在提交前拦下来了。

## 4. 那条「声明式 `thermalSolid` 不生效」已经撤销

上一版本这里写的是「E 的现象是真实的、18 处配置可能受影响」。**E/F 段把它否掉了**
（见 §3 第 2 条）：在加载器真正的赋值顺序下，`flow: wall` + `thermalSolid:
fixedValue` **正常工作**（RMS 0.01173）；我量到的「一点都不加热」来自我在
`init_simulation()` 之后才把流动面翻成 wall。两本账（`S` 与 `Σg`）在三种构造下都
一致，所以也不存在 ax 那条「只有 S 进不了输运」的对应物。

普查仍然保留为仪器（`scripts/experiments/thermal_solid_face_exposure.py`，跟踪集
239 份、按 YAML 解析值分类、递归）：

| 格式 | 「非周期流动面 + 声明的固相温度 BC」站点数 |
|---|---|
| 3D | **18** |
| ax | 25 |

本轮**没有**判这 18 处是否贴面。按台账 A9 的纪律，「键写了」不等于「这条路活着」，
必须读被 stamp 那一格的 `solid`：抽查两份的证据都指向**惰性**——
`compare_3d_pyrolysis.yaml` 的圆柱半径 3 mm 埋在域内（不贴面），
`pine_bed_3d_A_base.yaml` 的 `initialCondition` 里没有 solid 区（全场 gas，而 TS
只在 `solid>0` 的格里输运）。既然闭合在生产顺序下有效，**这里没有要修的缺陷**；普查
留下的价值是两件别的事：①它给出「哪些 3D 算例真的在用固相壁温」这张表（做壁面热
边界相关改动时的射程清单）；②登记一条**本轮量到的构造顺序敏感性**——同一个
`wall + fixedValue` 组合，`init_simulation()` 之前设 wall 生效、之后设 wall 完全不生效
（§3 第 2 条）。这条顺序差**未定位到代码行**，也**未判**加载器之外是否还有别的调用序
会踩到它（runner / checkpoint 重启 / 测试夹具都可能自建顺序），登记为下一轮项。

## 5. 现在还能说出口的 3D-vs-ax 残差（都是量出来的，不是推的）

1. **壳层低 5.8 K**（589.26 vs 595.04）而球心只低 1.69 K —— 差的主体在表面热输入。
2. **壳−心梯度弱 4.1 K**（6.63 vs 10.72），且从 t=2 起全程如此（10-01 也是
   6.6 vs 10.5）⇒ 稳定形状，不是瞬态。§2 已排除内部导热算子。
3. **转化率低 22 %**（2.113e-3 vs 2.721e-3），但绝对值都还在点火前（<0.3 %），
   按 A15 这条量级**不支持**任何「谁对」的结论——要对它下判据得跑到 conv≈10 %。
4. **出口账不对称**：3D 逃逸 syngas 3.86e-9 kg，ax 两腿都 0。
   ax 这腿的开口面/产气口径与 3D 不是同一套（§1 的 pysrc 只统一了连续性源，
   没统一外排）。这条与台账 #18 / openZScalarBC 一族直接相关。
5. **本轮未跑**：2D 腿（同一 harness 支持，`--format 2d`）。三格式互检需要它，
   且 `park_macro_2d_m3`/`park_open_2d`/`thick_particle_2d` 三份 2D 配置的固相
   区**覆盖 0 格**（ 已登记），所以 2D 腿现在跑的是「没有颗粒」的算例。

## 6. 复用方式

```powershell
# 三条配对腿（串行、一腿一进程；清单落 _tmp/parity/manifest.json）
.venv/Scripts/python.exe scripts/cases/run_parity_legs.py                 # 40000 步 = t=20 s
.venv/Scripts/python.exe scripts/cases/run_parity_legs.py --legs ax_on,3d

# 解析导热第三方尺：阶梯读数 / 门
.venv/Scripts/python.exe scripts/experiments/lbm3d_slab_conduction_rms.py --fo 0.03,0.05,0.1
.venv/Scripts/python.exe -m pytest tests/core/test_lbm3d_conduction_analytic.py -q -m "slow or not slow"

# 边界闭合判决台（A 声明式+回绕 / B 背面周期 / C 变扩散率 / D 全周期本征模 / E 壁面反弹 / F 两本账）
.venv/Scripts/python.exe scripts/experiments/lbm3d_solid_ts_diagnosis.py --sections D,E,F

# 暴露面普查（纯 Python）
.venv/Scripts/python.exe scripts/experiments/thermal_solid_face_exposure.py
```

绑树：本报告全部读数取自 `379d01ef`（合并）+ `7429f487`/`12f56fe7`/`e44b7129`（合并门
修复）之上的工作树；跨树引用前先看对方是否动过夹具读的默认值（本仓老规矩）。

## 7. 下一步（按判据锋利度排序，不是按方便）

1. **壳层热输入侧**：3D 表面比 ax 低 5.8 K 而内部导热已证明同精度 ⇒ 嫌疑集中在
   壳格的 S/V 口径与 cut-cell 固相分数（3D 球面 PLIC 割格 vs ax 33 格径向）。
   判据 = 同一分析里把 `Σ(S/V)V` 与 `4πR²` 对账（ax 侧 `analyticSphere` 已有此腿，
   3D 侧走 `surfaceAreaMode`），**不是**继续调 α。
2. **构造顺序敏感性的根因**：`wall + 声明式 fixedValue` 在 `init_simulation` 前后
   设置结果相反（§4）。定位到具体分支（怀疑在 `init_kernel` 的分布播种与
   `_scalarField.boundary_condition_scalar` 的 `ti.static(self.BC[face])` 特化缓存
   交界处），并判定除加载器之外还有没有别的调用序会踩到。这是**可达性**问题，
   不是已知缺陷。
3. **2D 腿**：前置 = 那三份 2D 配置的空固相区先修（属物理变更，需单独裁决）。
4. ax 侧 **20.4 K** 位移在本腿上的两树 A/B —— 上游已把头号候选指认为
   `31fc35e6`（四树 × 50 000 步，但是在 h300 旗舰腿上量的，见 §0），本腿未实测。）
