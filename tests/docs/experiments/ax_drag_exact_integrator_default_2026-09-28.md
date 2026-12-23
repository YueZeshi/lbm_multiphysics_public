# LBM_ax：`darcyExactIntegrator` 翻为生产默认（）

> **标题的状态 = 已被本文自己的判决撤销（同日）。** 本文按预登记的 §6 阶梯实测后
> **G2 判负** ⇒ 缺省**已回退为代数隐式映射（OFF）**，指数腿保留为 opt-in 研究开关。
> 标题与 §4/§5 的「已翻」措辞**逐字保留**（它们是当时的动作记录，不是当前事实）；
> 当前事实与判决、归因、回退清单一律看 **§11**，逐文档的同步记账看 §9 末的
> 「当日回退后的同步」表。读者若只想取结论：**两枚拖曳钩子（速度口径
> `dragSeedCompensation` / 时间积分口径 `darcyExactIntegrator`）现在都是缺省 OFF**，
> λR=30 那端被实测支持的旋钮是**前者**。

分支 = `feat/ax-drag-expint-default`（worktree `D:/YZS/lbm-wt-expint`），基线树 =
`42fae096`（`docs(audit): §9.9 收口…`）。

用户裁定 = **「ax：把 darcyExactIntegrator 翻默认」**，并明确其代价：
「翻默认需要 #19 性质的验收重跑（λR=30/β 阶梯 + 归档腿重标定），属专项会话」。
本文 = 那次验收的**预登记**文件：机制、语料扫描、钉位清单，以及**在跑之前就写死**的
判据与判决规则（§6）。实测阶梯由任务 #21 串行跑完后填进 §6 的「Verdict」列，
**不改口径**（沿用本仓「跑前把预测写进 docstring、跑后不改口」的纪律，见
AGENTS「ax 守恒账的口径」第 2 条）。

---

## 1. 机制：一步**实际**映射，不是不动点

strict 多孔阻力在步内以**代数隐式**方式解线性 Darcy：

```
u  = (u0 + eps*F/2) / (1 + beta/2),      beta = eps * nu_lu * D_lu
a  = eps*F - beta*u                       （交给 Guo 源的加速度）
```

它的**不动点**是对的：`a = 0 ⇔ u = F/beta` = Darcy 端速，Brinkman 幅值门在
`delta >= 4` 格上量到 3 % 以内（AGENTS「ax 多孔介质对 Brinkman 理论界的验收」）。
但「换力形式必测一步实际映射」（ 立的规矩，源自漏掉 Guo **半步**
约定那次：不动点两种写法完全一样，30 倍的错误看不出来）要求看的是
**合成之后**每步把「偏离不动点的那部分动量」乘了多少：

```
A_pade(beta) = (1 - beta/2) / (1 + beta/2)          ← 代数解 ⊕ Guo 半步
```

`beta > 2` 时它**为负** = 动量被**反射**而非耗散（周期-2 签名）。实测：beta=8
预测 −0.600、量到 −0.59999（`scripts/experiments/ax_porous_high_beta_blowup_trace.py`
的 `factor` 表），逐位对上 ⇒ 这是真的正确性缺陷，不是稳定裕度问题。

精确积分 `du/dt = F - beta*u`  over 一个格子步：

```
u1 = exp(-beta) u0 + (1 - exp(-beta)) F/beta
a  = w * (F - beta*u0),      w = (1 - exp(-beta)) / beta        （小 x 用级数 1 - x/2 + x^2/6）
```

 realized map = `A_exp(beta) = exp(-beta) ∈ (0, 1]`，**永不翻号**，不动点同一个
 `F/beta`。两个口径的关系：

| beta | A_pade | A_exp | 相对差 | 判读 |
|---|---|---|---|---|
| 0.0075 | 0.99253 | 0.99253 | 2.8e-8 | 速率级，远低于 f32 信号 |
| 0.015 | 0.98509 | 0.98511 | 2.8e-7 | 同上 |
| 0.045 | 0.95593 | 0.95599 | 7.6e-6 | 同上 |
| 0.15 | 0.87179 | 0.86071 | 2.8e-4 | 同上 |
| 0.2 | 0.81818 | 0.81873 | **6.7e-4** | 同上（语料上界档） |
| 0.6 | 0.53846 | 0.54881 | **1.9 %** | 速率可见（BORDER 档） |
| 1.25 | 0.23077 | 0.28651 | **24 %** | 速率显著（BORDER 档） |
| 2 | 0 | 0.13534 | — | 代数腿恰好一步打死 |
| 8 | −0.600 | 0.000335 | 翻号 | **缺陷区**（实测 −0.59999） |
| 30 | −0.875 | 9.4e-14 | 翻号 | **缺陷区**（P1 归档 NaN@687） |
| 495 | −0.9920 | 1.1e-215 | 翻号 | **缺陷区**（micro TGA 家族） |
| 4.8e6 | −1.0000 | 0 | 翻号且**零耗散** | **缺陷区**（parkDarcy UDF 上界） |

小 `beta` 侧有闭式：`A_pade = 1 - beta + beta^2/2 - beta^3/4 + …`、
`A_exp = 1 - beta + beta^2/2 - beta^3/6 + …` ⇒ **相对差 = `-beta^3/12`**。
含义写死：翻默认改的是**弛豫速率**，不改**渐近的 Darcy 定态**，直到 `beta` 接近 2。
`beta >> 1` 时 `w -> 1/beta` ⇒ `a = F/beta - u0` ⇒ 一步就落到不动点，
这正是高阻区**该有**的行为（塞流极限），而代数腿在那里给出 `A_pade -> -1`
= 每步把动量偏差**原幅反射**，等于完全不阻尼。

**它不是高阻发散的解药**（ 实测，仍成立）：Brinkman 边界层只占
`delta = 0.5` 格那条腿，指数腿把存活从 350 步抬到 1600 步（4.6×）之后**照样炸**。
`delta = 0.5` 的失败由「边界层用几格解析」控制（AGENTS 同节 更正），
不由时间积分控制 ⇒ §6 的阶梯不许把「指数腿治好高阻」当预期。

## 2. 合成形式：`expint` ∘ derived 阻力速度（任务 #19）

两枚开关是**正交的两个口径**，不是一组互斥选项：

- `dragSeedCompensation`（A22 正解）= **WHICH velocity**：阻力作用于重构式
  反解出的物理径向速度
  `u_drag_r = f*(u0r + s)`，`s = 1/(6 r_lu)`、`f = r_lu/(r_lu + tau_paper/3)`；
- `darcyExactIntegrator` = **HOW integrated**。

⇒ 二者**同开是生产缺省**。合成腿的内核形式（`src/LBM/LBM_ax/_flow.py`
`_acceleration` 的 seed 分支）：

```
beta_r = beta * f        # 重构只碰径向分量 ⇒ 径向速率被 f 阻尼
a_r = w_r * (F_r - beta_r * (u0r + s)),   w_r = (1 - exp(-beta_r))/beta_r
a_z = w_z * (F_z - beta  * u0z),          w_z = (1 - exp(- beta))/beta
u   = [(u0r + s + 0.5*a_r)*f,  u0z + 0.5*a_z, 0]      # Guo 半步，两分量各自的速率
```

径向用 `beta*f` 而不是 `beta` 是**推导**而非调参：`a_r ≡ 0` 给出
`u_r* = F_r/beta`（与 `f` 无关），两种时间积分的不动点因此逐字相同，
而 `f` 只进速率 ⇒ 合成不引入新的定态偏差。对照：代数腿在同一个 seed 分支上
实现的是 `A_pade(beta*f)`，即 **A22 那 16 条生产配置的径向分量一直带着同一个
翻号缺陷**（`beta*f` 更小，所以只有 `beta*f > 2` 的区显形；census 里三条 FLIPS
全部 `dragSeedCompensation=True` 或未开）。

`axisDragPhysical` = derived 形式的 `f = 1` 近似前身，**没有**精确腿
（它的掩码在 derived 形式下成为推论），因此仍与两枚开关互斥（setter 级
`ValueError`）。它把互斥矩阵降为「两枚速度口径互斥 + axis 与两枚都互斥」，
`expint ⊕ seed` 从「静默丢弃 seed（A22-b）」变成**受支持且默认**。
复现归档的 `axisDragPhysical` 腿必须**先** `set_drag_exact_integrator(False)`
再开 `axis`，否则在 setter 就炸（这是刻意的：旧走法会造出一个不存在的口径）。

`_acceleration_at_velocity`（壁面 ghost 外推 / init 种子路径）收到的**已是**物理
速度 ⇒ 按推导不做 `+s`，它有自己的精确腿 `a = w*(a - beta*u)`。
（当年给它加 `+s` 就是 Gate B 域质量账从「汇」翻成「源」的解释。）

Forchheimer（`gamma > 0`）单元保留二次隐式解并打警告——速度平方阻力没有标量
积分因子，这不是遗漏而是**不存在**。

## 3. 语料 `beta` census（#18 实测，翻默认的作用域）

`beta = eps * nu_SI * Darcy * dt` —— **`DX` 相消**，所以翻默认的作用域是一张
`beta` 分布，不是一份配置清单。仪器 = `scripts/experiments/ax_drag_beta_census.py`
（含活性自检：零多孔区会打印 `0/0/0/0`，出现即说明扫描坏了而非语料干净）。

**180 条多孔区**：

| verdict | 条数 | 成员（config / zone / beta） |
|---|---|---|
| **FLIPS**（`beta > 2`，`A_pade < 0`） | **3** | `ax688_diag_strict_parkdarcy` / particle / 2.4e4~4.8e6（A_pade −1.0000）· `park_micro_tga_ax` / sample / 495（−0.9920，`dragSeedCompensation=True`）· `park_micro_tga_ax_v1leg` / sample / 495（−0.9920） |
| **BORDER**（`0.2 < beta <= 2`） | **3** | `ax_strict_conservation` / particle / 1.25（+0.2308 vs 0.2865）· `ax688_diag_surf_darcy` / particle / 0.003~0.6（0.5385 vs 0.5488）· `ax688_diag_surf_slowdarcy` / particle / 0.003~0.6（同） |
| **OK**（`beta <= 0.2`） | **174** | 全部生产热解族：`thick_particle_ax*` 0.00375~0.015、`park_macro_ax_m3` 0.015、`vv_creeping_sphere_ax` 0.025、`thin_layer_tube_ax*` 的 wall 区 0.1875（最大 OK 档）、biomass/plug/plate 3.4e-5~1.6e-3 |
| UNKNOWN | 0 | — |

判读：

1. **三条 FLIPS 全部早已被记为 DIVERGED / strict 轴线病理**（AGENTS：
   `park_micro_tga_ax` 家族「strict 流送 NaN（轴线种子病理）」；
   `ax688_diag_strict_parkdarcy` 的 `darcyUdf` 上界 4.8e6 ⇒ 代数腿每步
   **原幅反射**、零耗散）。翻默认对这些腿是**修缺陷**，不是改行为；
   它们的归档读数本来就没有可信的物理量可以保住。
2. **174 条 OK 腿的位移上界 = `beta^3/12`**（0.2 档 6.7e-4、生产主力 0.0075~0.015
   档 3e-8~3e-7/步）——但**不许**据此宣称「逐位不变」：本仓已两次实测
   「加了零值的算术也不等价」（§30⑤、`wall_pair_probe` 的「生产内核零接触是硬约束」），
   语句序列变化经 LLVM 重排 f32 会把轨迹推到 ulp 带。**逐位是量出来的，不是推出来的**，
   且逐位主张必须绑定码树 commit（§30⑤ 的规矩）。
3. **零条配置需要编辑**：`configs/` 里 `darcyExactIntegrator` 与 `axisDragPhysical`
   两个键**一处都没写**（census 的 hooks 列 + grep 双证），16 条写了
   `dragSeedCompensation: true` 的配置在新缺省下自动落到 §2 的合成腿。
   ⇒ 翻默认不需要任何迁移性配置改动；需要的是**读数重标定**（§7）。

## 4. 落地清单（代码 / 开关 / 加载器 / 道次）

| 位置 | 内容 |
|---|---|
| `src/LBM/LBM_ax/_core.py:398-410` | `self._drag_exact_expint = True`，注释给 Padé 推导、`A_exp`、`beta^3/12`、Forchheimer 例外 |
| `src/LBM/LBM_ax/_flow.py:186-278` | 合成块（seed ⊕ expint，径向 `beta*f` / 轴向 `beta`）；standalone 精确腿的门写成 `ti.static(_drag_exact_expint and not _drag_seed_compensation)`，防止 A22-b 型静默吞钩 |
| `_flow.py:302-347` | `_acceleration_at_velocity` 的精确腿（输入已物理 ⇒ 无 `+s`，按推导） |
| `_io.py:553-619` | `set_drag_exact_integrator` docstring 改「PRODUCTION DEFAULT since」+ 逃生舱语义 + census 数字 + 合成段；守卫只留 `axis` |
| `_io.py:518-551` | `set_axis_drag_physical` 拒绝消息点名「expint 现已默认 ON ⇒ 复现归档 axis 腿要先摘它」 |
| `_io.py:665+` | `set_drag_seed_compensation` 守卫改为只挡 `axis`，并记载与 expint 可组合 |
| `src/LBM/config/_config_loader.py:1162-1292` | `load_axis_closures`：`darcyExactIntegrator` 缺席 → INFO（说明默认 ON、与 seed 合成于 `beta*f`）；显式 `false` → WARNING（点名 census 脚本与三条翻号区）；应用顺序在 `dragSeedCompensation` **之前**；门 `hasattr(lb, "set_drag_exact_integrator") and lb._strict_flow`（该 setter 只存在于 ax ⇒ 2D/3D 与 `_StubLb` 夹具走 `hasattr` 短路，不会触 `_strict_flow`） |
| 道次 | `tests/axisym` 的守恒/量纲/精度门**全部** `slow`；默认道 `-m 'not slow'` 会把本文件的验收腿**整文件 deselect** ⇒ §10 的命令一律带 `-m slow` |

## 5. 归档口径的钉位清单（谁保住代数腿，谁吃新缺省）

分类规矩（本轮建立，长期适用）：

- **(a) 钉回代数腿** `darcy_exact_integrator=False`：读数是**该映射特有**的
  —— NaN 步号、漂移斜率、ρ 区间、剖面 L2 表、以及一切「off/seed 对照」的
  对照腿。
- **(b) 声明「吃缺省」**：判据是**口径不变量**的 —— 不动点、有限性、
  均匀密度、反射对称，以及 `beta < 0.2` 档位上的速率无关断言。

| 腿 / 仪器 | 类别 | 现状 |
|---|---|---|
| `strict/test_guo2009_porous_darcy_range.py`：P6a/P6b（seed 机制与幅度） | (a) | 显式钉 `False`——唯一自变量是速度口径 |
| 同：P7 成对腿（off 仍是汇 + derived 闭合质量账） | (a) | 两腿都钉 `False`；「off = 缺省」这个身份已死 |
| 同：`xfail(strict)` 的 `test_p7_mass_ledger_converges_to_one` | (a) | 钉 `False` ⇒ 挂账说的是代数映射上的缺陷，不因翻默认自动失效 |
| 同：**新增** `test_p6_composed_default_lane_is_finite_at_high_darcy` | 硬门 | 唯一吃缺省的新腿（G2，见 §6） |
| 同：`test_drag_velocity_hooks_are_rejected_in_combination` | 契约 | 重写为 4 向拒绝 + 3 向接受（raise 腿配 accept 腿） |
| `strict/test_guo2009_axis_drag_physical.py::_channel` | (a) | `_build` 后 `set_drag_exact_integrator(False)`——不钉则「代数 axis 腿」静默变指数腿 |
| `scripts/probe/probe_axis_drag_physical.py` | (a) | 同上 |
| `strict/test_guo2009_axis_symmetry.py` | (b) | **不钉**，docstring 给出 `beta`=0.045/0.15 与 360τ 预算的口径不变量论证；`xfail(strict)` 反射对称腿是 canary |
| `strict/test_guo2009_axis_closure_parity.py` | 契约 | `KEYS` 加入 `darcyExactIntegrator`；接受腿改写为「装反值再装回来」（默认已 True ⇒ 只写 True 的腿对静默 no-op 不设防）+ 新增默认位读腿 |
| `test_ax_drag_exact_integrator.py` | 混合 | 默认 ON 断言、两向合成接受腿、axis 拒绝腿、Forchheimer 警告腿；纯 Python 合成代数门；`slow` 的 realized-factor 表 + 「合成不改轴向映射」+ 不动点 parity |
| `scripts/experiments/ax_darcy_range_oracle.py`：`HOOK_LEGS` | (a)+(b) | 三枚旗标的 3-元组表（`off`/`axis`/`seed`/`expint`/`seed+expint`），`off` 明写「归档基线（代数映射，旧缺省）」；非法的 `seed+axis` 腿删除 |
| 同：Gate B `COUPLED_LEGS` + `coupled()` | (a)+(b) | 三腿 = `off`(F,F) / `seed`(T,F) / `seed+expint`(T,T)；§34 归档的逐面交付 0.41…0.64 %、`dM_ring/dstep ≈ (3.3…4.2)e-4·beta`、λR=25/off NaN@1268 全部由前两腿保住；新增 **P8e** = 纯时间积分差（上报不设门） |
| 同：Gate C `coupled_thermal()` | (a)+(b) | 同一腿表；**P9d** 的 A22 热签名**只在 off/seed 两条代数腿之间取**（否则混进口径差）；新增 **P9e** = 时间积分的热签名（上报）；P9a 纯导后腿 `darcy=0` ⇒ `beta=0`，两映射恒等 ⇒ 与口径无关 |
| 同：`run_source_channel` / `run_radial_heat_dipole` | 接口 | 都加了 `darcy_exact_integrator: bool \| None = None`（`None` = 吃缺省），`_build` 里在速度钩子**之前**应用 |
| `scripts/experiments/ax_porous_high_beta_blowup_trace.py` | (a) | `factor` 表按 `ex` 显式钉；MODE 分发逐模式钉位（新增 `seed_alg` = 合成前的旧 seed 腿） |

## 6. 预登记验收阶梯（跑前写死；#21 只许填 Verdict）

**判决总则**：G1 与 G2 是**发货下限**——任一红 ⇒ 翻默认不成立，回退默认并保留
研究开关；G3–G7 是**重标定**，红不阻塞发货，但必须落进 §7 的台账，不许改口径消气。
每条门的门限来源都写出来：*theory* = 解析/恒等式给出，*floor* = 实测 f32 量化地板，
*archived* = 既有归档读数带，*measured* = 必须由 #21 本轮量出（**这类门现在不许有数**，
只许有判决规则）。

| ID | 判据 | 门限及来源 | Verdict（#21 填） |
|---|---|---|---|
| **G0** 一步实际映射 | 合成腿 realized map = `exp(-beta*f)`（径向）/ `exp(-beta)`（轴向）；代数腿 = `A_pade`；不动点两口径逐字相同 | *theory*：`-0.59999 vs -0.600` 既有实测；`slow` 表 β∈{0.2,0.8,2,8} | **过（回退树上复验：3 passed / 8 deselected，226.7 s，道次 `-m slow`，`_tmp/revert_gate_g0.log`）**。三腿在循环内**显式**钉 `exact=False/True` ⇒ 与缺省方向无关，回退不影响其可判性；本轮首次执行时（缺省仍 ON）同一表给出 §1 的两条映射与合成腿的径向 `β·f`，与 *theory* 一致 ⇒ **映射层主张从头到尾成立**，判负的只是它「足以翻默认」那半 |
| **G1** 逃生舱逐位复现归档 | 钉 `False` 的 (a) 类腿在本树复现 §34/§35/P1–P7 归档读数 | *archived*：末位打印精度；主张必须**绑定码树 commit**（§30⑤）；先做 `git archive` 干净树 A/B | **未跑**。G2 判负即触发回退 ⇒ 发货下限不再需要 G1 的「新缺省之下仍可复现旧数」主张：回退后缺省**就是**代数腿，(a) 类钉位降级为「对未来默认变更的免疫」而非「复现前提」 |
| **G2** 新缺省腿 λR=30 有限 | `test_p6_composed_default_lane_is_finite_at_high_darcy`：bare default（expint ON、seed OFF）在 nr=16/λR=30 全程有限 | *theory*：`A_exp ∈ (0,1]` 不反射 ⇒ 周期-2 通道消失；**只预登记有限性**，幅值不预登记 | **红 ⇒ 按总则回退**。实测：nr=16/λR=30（β=0.7031）精确指数腿 **NaN@1958**，代数腿 **NaN@687** ⇒ 两腿都炸，翻默认换不到它承诺的那一条判据。**判负的成因是判据可达成性错误（A15 同族），不是容差过严**：该夹具 β=0.7031 < 2 ⇒ `A_pade=+0.4798` **本来不翻号**、周期-2 通道在此不存在 ⇒ 指数积分在这里没有可修的缺陷，NaN 来自另一条机制（A22 速度口径 / 边界层格数 δ=0.53）。归因表见 §11；判据文本与门限**一字未动**（不改口） |
| **G3** 挂账腿 XPASS 显形 | 三条 `xfail(strict=True)`（λR=10 的 ρ 塌陷、λR=30 的 NaN、P7→1）在新缺省下若转绿会以 XPASS 报错 | *archived* 档位；XPASS = 修复可见 ⇒ **转硬门**并按实测给带，不许直接删标记 | **0 XPASS**（新缺省腿 `test_guo2009_porous_darcy_range.py` 道次 `-m slow`）⇒ 精确指数腿**没有**修掉任何一条挂账腿，与 G2 的红互相印证（同一结论的两条独立证据：G2 抓有限性、G3 抓「该修好的有没有偷偷变绿」）。标记保留原样，回退后仍按代数腿语义成立。**回退树上复跑 = 18 passed / 7 xfailed / 0 XPASS / 2 setup errors（690.01 s，独立子进程，`_tmp/revert_gate_darcy.log`）**：xfail 由 6→7 条的差额正是退役后以 `xfail(strict=True)` 入册的 G2 腿，0 XPASS 这个判决在两个缺省方向上同结论；2 条 setup error 按仓规隔离单跑复验为环境级（1 passed，见 §11.1） |
| **G4** 理论锚点三门（`strict/test_guo2009_porous_brinkman_bounds.py`） | (i) 固定 λR 时 `u(eps=.9)/u(eps=.5)` = 1.8000（四位）；(ii) λR=0.4 加密一阶收敛 0.100→0.055→0.029；(iii) δ≥4 塞流 0.968/0.975 | *theory*：(i) 是 ε 记账恒等式、(ii) 是收敛阶、(iii) 是网格无关读数 ⇒ **全部与时间积分口径无关**，红 = 行为变了，必须解释 | **未跑**（G2 红即回退）。记录它**为何仍值得单独跑一次**：这三条是 §1 末「低阻端 `A_pade(β)≈1−β+β²/4` vs `e^{−β}` 差 `−β³/12`」的唯一数值落点——回退后它们回到归档缺省，不再是翻默认的前置 |
| **G5** Gate B 耦合通道 | P8a 逐面交付 `|dF/(S_r q) - s_j/q| < 0.05`（**三腿同一带**；*theory*：定态连续性契约，与 Dc、与时间积分口径都无关）；P8b λR=12.7 三腿有限；P8d ρ 极差随 λR 单调；P8e `Δ交付`/`ΔM`（seed vs seed+expint）上报 | 0.05 = *archived*（§34 实测 0.41…0.64 % 在其上 8 倍）；新腿硬判据 = 有限性 + 同一条 0.05 | **未跑**。P8e 的「上报」语义在回退后仍保留（它比较的是 seed vs seed+expint 两条**显式**腿，与缺省无关） |
| **G6** Gate C 热账 | P9a 纯导后腿剖面 `< 2 %`（*theory*：闭式反演自洽）；P9b `|H−T0|/amp < 0.10`（*floor*：f32 随机行走 `sqrt(steps)·eps32·T0/amp ≈ 0.02` 的 5 倍）；P9c 三腿有限；P9d A22 热签名仍只在两条代数腿间取；P9e 上报 | 0.10 = *floor*；P9d 档位（0.05/0.20）= *archived* 判决档，**不许**接到 expint 腿上 | **未跑**。§39 已把 P9d 的口径钉在 off/seed 两条代数腿、P9e 只报不判 ⇒ 这套口径在回退后**逐字仍然成立**（缺省回到代数腿是 P9d 的原始前提），无需改判据 |
| **G7** census 复核与告示 | 重跑 `ax_drag_beta_census.py` 确认 3/3/174 未随 `nu`/`dt` 链改动漂移；确认加载器 INFO/WARNING 两腿（缺席 INFO、显式 false WARNING 且点名翻号区）都发得出 | *archived*：180 区读数；raise/accept 同族规矩 | **部分执行**：census 读数 3/3/174 未改（§3 的普查在翻默认之前完成，回退不动它）；加载器两腿文案已随回退改写（缺席 = INFO 说明当前缺省是代数映射并指出组合仍可显式开；显式 `true` = WARNING 点名 Padé 翻号区 + 明写「不修高 Darcy 速度口径墙」，实测 λR=30 NaN@1958）⇒ **raise/accept 同族规矩的 accept 半在本轮补齐**（`seed ⊕ expint` 双序接受 + `default ⊕ axis` 接受 + 归档 axis 腿的 sanctioned 走法）|

**G2 之外的「measured 类」门**——幅值、质量账闭合、剖面 L2 在新缺省腿上的**数值**
——本文**故意不给数**：给了就是编。它们的判决规则已写死：
先在同一次跑里跑「钉 `False` 的同一夹具」作参照（配对而非跨会话比数），
再按 `beta^3/12` 的**速率位移上界**判它落在 f32/LLVM ulp 带还是行为带
（§30⑤ 的三条论证：可达性、早期帧间隙是否逐字相同、间隙是否非单调且回到 0），
只有后者才允许改判据。改判据时必须在 §7 记下：旧数、新数、门限、以及**为什么**旧数
在新口径下不可比。

## 7. 逐族重基线清单（归档读数不再逐位可复现的部分）

| 族 | beta | 预期位移（`beta^3/12`） | 需要的动作 |
|---|---|---|---|
| `park_micro_tga_ax` / `_v1leg` | 495 | **一阶**（旧腿每步反射 0.992） | 重跑；G2/G3 的直接证据源；归档 DIVERGED 判读按新腿改写 |
| `ax688_diag_strict_parkdarcy` | 2.4e4~4.8e6（`darcyUdf`） | **一阶**（旧腿零耗散反射） | 重跑；`darcyUdf` 演化腿的 `beta` 会跨 `A_pade=0`（beta=2），旧「单调衰减」叙事需复核 |
| `ax_strict_conservation` | 1.25 | 速率 +24 %/步 | 该腿是 A19/#31 的**守恒台账**夹具（14 门，全 `slow`）⇒ 重跑并核对每条绝对残差地板；`M_ring`/焓账的旧读数带需重标 |
| `ax688_diag_surf_darcy` / `_slowdarcy` | 0.003~0.6 | 速率 +1.9 %/步（0.6 档） | 重跑诊断腿；空管/角格地板类判读（§25.7.10）应不变，但**比较腿必须钉 `False` 或整族换数** |
| 174 条 OK 腿（`thick_particle_ax*`、`park_macro_ax_m3`、`thin_layer_tube_ax*`、`vv_*`） | ≤ 0.1875 | ≤ 6.7e-4/步，主力 ≤ 3e-7/步 | **不必**重跑物理对标读数；但任何「逐位一致」主张一律按 G1 的「绑定 commit + 实测」写法，不写「按量级推定」 |

## 8. 未结与风险

**（ 当日状态更新）**本节写于翻默认之前，描述的是「若晋升则这些是风险」。
§6 阶梯执行后 G2 判负、默认已回退（判决与归因 = **§11**）⇒ 本节第 1/3/4 条
从「晋升的风险」变成「研究开关的适用域说明」，第 2 条（strict 轴线种子病理）与
第 5 条（2D/3D 是否照搬）仍是开放项，且新增一条：**λR=30 的正解是速度口径
（`dragSeedCompensation`），其翻默认需另一次裁决** —— 见 §11.5。
另有合并面预判（与 `feat/ax-remove-drho-cap`：文本零冲突，但**一支孤儿
`set_drho_cap` 调用**会让两个 source-channel 门在合并树上建立即红）—— 见 §12。

1. `delta = 0.5` 的高阻发散**不在本口的射程内**（§1 末），指数腿只把寿命 ×4.6；
   边界层格数仍是控制量。翻默认**不许**被引用成「高 Darcy 已可用」。
2. strict 轴线种子病理（AGENTS「问题④归因」= 高 τ 轴行入口，`nu_lu=0.4/eps=0.05/darcy=0`
   NaN@474 那族）与本次正交，仍属「r=0 闭合再推导」线。
3. Forchheimer 单元仍是隐式二次解（无积分因子），翻默认对其**无效**；
   带 `coefForchheimer` 的腿不在验收射程内。
4. AA 相位（strict AA）上的精确腿尚未验证：AGENTS 记载 ax 只有 **AB+BGK** 为受支持
   组合，其余 WIP ⇒ 本口不主张 AA。
5. 2D/3D 的同族机制（`common/_reaction_base.py` 的 F05 `drho_cap`、2D/3D Darcy 阻力
   通道）在 `feat/2d3d-darcy-drag-advisory` 上是**显式稳定性告示**而非指数积分；
   2D/3D 是否照搬精确积分，需各自的一步映射实测（3D 三条通道已量，见 #15）。

## 9. 与既有文档的关系（本轮已同步；改法 = 追加按语，不覆盖任何归档读数）

统一原则：旧文档里的「默认 OFF」是**当时的事实**，一律保留原文并按日期追加修正，
读者在任何一支旧文档上都能立刻得知新缺省 + 位级复现的钉法。逐份记账：

| 文档 | 本轮改了什么 |
|---|---|
| `CONTRIBUTING.md` | 「LBM_ax 阻力时间积分的过冲与指数开关」节标题改为「 引入 → ** 翻为生产缺省**」并指向本口为本节的权威结论载体（Padé 缺陷、`β³/12` 发货判据、逃生舱、β census 174/3/3、正交合成、钉/吃新缺省分类、"不是高阻解药"、换力形式必测一步映射、仪器与回归、道次规则）；A22-b 条目换成收窄后的互斥矩阵（`axisDragPhysical` ⊕ 另两条；`dragSeedCompensation` ∘ `darcyExactIntegrator` 为生产缺省组合）|
| `ax_sphere_seed_artifact.md`（出生地）| 开关介绍句加日期按语；「⇒ 处置」段**标签改为「处置（ 当日）」**并保留原文，其后追加 三条前置的逐条裁决（①晋升理由 = 翻号本身，"指数开关不是解药"在新缺省下依然成立且必须继续引用；②轴格闭合仍未做；③复基线已预登记为 G0–G7 且腿未跑）+ 明确本表 δ=0.5 的 NaN@350、δ=4 的 3.562e-3 是**代数腿**读数，复现须钉 `darcyExactIntegrator: false` |
| `ax_interface_eigenmode.md` | 第 6 条加修订：打印的分母是代数解，新缺省换成**同不动点**的精确 `β·f` 积分 ⇒ 读数语义仍成立、位级复现须钉；并注明该条「默认 OFF」指的是 `dragSeedCompensation`（仍 opt-in）。第 7 条换成收窄矩阵。§6 第 1 条加「（ 部分结案）」：时间积分那一半已翻，合成后 16 条 derived 配置跑「物理速度 + 精确积分」，仍开放的是速度口径本身（#21 阶梯未跑），判据腿全部 `slow` |
| `of_macro_tga_benchmark.md` | 新增 **§39**：`COUPLED_LEGS = (off, seed, seed+expint)` 的定义与「静默换腿是本轮扫出的最大面」；P9d 缩小为 off/seed 代数对、新增只报不判的 P9e（seed vs seed+expint 环均值差）与 `darcy=0 ⇒ β=0 ⇒ A_pade(0)=A_exp(0)=1`；A22 台账行把「默认」拆成 WHICH（仍 opt-in）/HOW（已翻）并给出 `u_r* = F_r/β`；A22-b 行注明矩阵收窄 + raise 必须配 accept 的规矩；λR=30 判据主体变更（旧 xfail 钉在代数映射上；新缺省腿 = `test_p6_composed_default_lane_is_finite_at_high_darcy`，只判有限性）。两条台账行**行尾追加**修正语，原文（含「6 组合，零模拟成本」）逐字保留 |
| `docs/audit/ax_to_2d3d_migration_triage.md` | §7 第 2 条加现状按语：expint 已默认 ON、与 seed 正交、矩阵收窄为 `axisDragPhysical` ⊕ 另两条；该条当初让位的 2D/3D 候选判据已由该文档 §9 结案；并写入纪律——2D/3D 若将来采用精确积分，必须先按本口 §5 做「钉 / 吃新缺省」分类。核对过：该 §7 第 3 条登记为缺口的告示在本树已存在（`common/_shared_io.py` 的 `EXPLICIT_DRAG_UNSTABLE_BETA = 2.0`）|
| `ax_axis_cell_fv_derivation.md` | `axisDragPhysical` 那段（原文「默认 OFF；生产算例 A/B 未跑，翻转默认前必须做」）之后追加复现前提：它**没有精确腿**、现在与另两条互斥、复现其任何读数须**先** `set_drag_exact_integrator(False)`（顺序反了是 `ValueError` 而非静默降级）、零配置 arm 它；未结项（把种子从读出-源反馈链解耦）不变 |
| `ax_hyperparameter_audit.md` | §2 代码侧旋钮表**新增一行**：`darcyExactIntegrator` = **可推导**（精确积分因子，不动点仍是 `F/β`），处置 = 翻为生产缺省 ON。表下加按语三条：它不属于该审计「拟合数须默认 OFF」那一类（翻默认 = 去掉已证的正确性缺陷）；对本审计的后果 = 当前码树不再逐字复现代数腿读数，差异由 `−β³/12` 界定（生产 `dc=2.5e6` ⇒ β≈0.19，~6e-4 级、只搬弛豫速率），位级复现钉 `basic.darcyExactIntegrator: false`；§1 的 **Darcy 失配**条目不受影响且仍开放（翻的是"怎么积分"，不是"β 该是多少"）|
| `ax_axis_symmetry_derivation.md` | 配置接入段后加轻量口径提示：本节读数属**速度口径**（仍 opt-in 未翻），但生产验证腿今后多走精确积分 ⇒ 位级复现需同时钉 `darcyExactIntegrator: false` |

**尚未同步、且刻意不同步**：`data/benchmark/` 归档 CSV 与已归档腿的 README
provenance 段——它们的数字属于那次运行，不由本口改写；重基线只在 §6 阶梯
执行后（#21）按 §7 逐族登记。

**（ 当日回退后的同步记账）**上表记录的是「翻默认」那一半的同步；
G2 判负后同一批文档又各自**追加**了一段「当日再修正」，把「缺省已翻」的语句
撤销而**不删除**原文。逐份现状（与上表叠加读，两份都 dated、都不覆盖对方）：

| 文档 | 回退后追加的内容 |
|---|---|
| `CONTRIBUTING.md` | 节标题改为「 引入；**缺省 OFF**， 翻默认尝试已预登记并判负回退」；正文重写为判负记录（G2 数字、①–⑤ 归因、G3 = 6 xfailed/0 XPASS、census ⇒ 指数腿是**逐腿 opt-in** 而非全局缺省、唯一落地能力 = 组合、静默换腿**方向无关**、仪器与回归、遗留正题 = `dragSeedCompensation` 需自己的 #19 式裁决）；第 1 行的组合句改为「二者当前都是缺省 OFF 的研究钩子，组合腿需显式双开」|
| `of_macro_tga_benchmark.md` | §39 之后新增 **§39.1「当日回退」**（保留/撤销清单 + G2 腿改名）；A22 台账行行尾追加撤销语：两半口径**都**是 opt-in ⇒ 位级复现不再需要钉位（显式钉 `False` 只是对未来变更的免疫），并写明 λR=30 的正解是速度口径（代数 NaN@687 / 指数 NaN@1958、seed 一开两腿跑满）；A22-b 行的矩阵描述仍按收窄后的互斥关系（`axisDragPhysical` ⊕ 另两条）成立——回退**不改**互斥矩阵 |
| `ax_sphere_seed_artifact.md` | 原「（ 晋升已发生…）」三段加「当日再修正」：③「重跑归档读数」的**影响面按缺省回退而归零**（新缺省 = 代数腿 = 归档腿本身），①「不是解药」的判决**继续成立且现在由 G2 直接证明**，②轴格闭合仍未做；「复现本文件代数腿读数必须显式钉 `False`」降级为「当前缺省即代数腿，钉位只为未来」|
| `ax_interface_eigenmode.md` | 第 6/7 条与 §6 第 1 条的「时间积分那一半已翻」加当日撤销按语：该口**未**部分结案，`dragSeedCompensation` 与 `darcyExactIntegrator` 都是 opt-in，16 条 derived 配置在新缺省（=代数）下回到 §34/§35 归档腿；#21 阶梯的判据级腿仍未执行 |
| `ax_axis_cell_fv_derivation.md` | `axisDragPhysical` 复现前提那段追加：回退后「必须先 `set_drag_exact_integrator(False)` 再开 axis」这条**顺序要求仍在**（expint 仍是 opt-in 钩子、互斥关系不变），但不再是复现归档读数的必要条件 |
| `ax_axis_symmetry_derivation.md` | 口径提示段追加：本节读数属速度口径且时间口径**也已**回到缺省 OFF ⇒ 无需再钉 `darcyExactIntegrator: false` |
| `ax_hyperparameter_audit.md` | 表格行改为「**仍为缺省 OFF 的研究开关**（ 翻默认尝试按预登记判据判负并回退）」并按语重写 |
| `docs/audit/ax_to_2d3d_migration_triage.md` | §7 第 2 条追加：expint 判负回退 ⇒ 2D/3D 侧的「照搬精确积分」候选**降级为按腿 opt-in**，且该文档 §9 的 2D/3D 稳定性告示（`EXPLICIT_DRAG_UNSTABLE_BETA = 2.0`）不受影响 |

## 10. 复现命令（串行；每条都要标道次）

内存与用户求解腿腾出后由 #21 执行；**严禁并行 pytest/JIT**；
串行环境变量 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0`；
输出前置 `PYTHONIOENCODING=utf-8`（Windows 控制台 GBK）。

```powershell
# G0/G3/G5 的判据台（oracle，非 pytest）
.venv/Scripts/python.exe scripts/experiments/ax_darcy_range_oracle.py hooks
.venv/Scripts/python.exe scripts/experiments/ax_darcy_range_oracle.py coupled
.venv/Scripts/python.exe scripts/experiments/ax_darcy_range_oracle.py coupled_thermal
# 一步实际映射表（G0）
.venv/Scripts/python.exe scripts/experiments/ax_porous_high_beta_blowup_trace.py factor 8 0.5 400
# G7 census 复核
.venv/Scripts/python.exe scripts/experiments/ax_drag_beta_census.py
# §11.3 归因表（每腿显式钉 exact/seed ⇒ 与缺省方向无关；判负的主证据源）
.venv/Scripts/python.exe scripts/experiments/ax_drag_expint_lam30_attribution.py
# 门（全部 slow 道；默认道 -m 'not slow' 会整文件 deselect）
.venv/Scripts/python.exe -m pytest -m slow tests/axisym/test_ax_drag_exact_integrator.py `
    tests/axisym/strict/test_guo2009_porous_darcy_range.py `
    tests/axisym/strict/test_guo2009_porous_brinkman_bounds.py `
    tests/axisym/strict/test_guo2009_axis_drag_physical.py `
    tests/axisym/strict/test_guo2009_axis_symmetry.py `
    tests/axisym/strict/test_guo2009_axis_closure_parity.py -q
# G1 的干净树 A/B（逐位主张必须绑定 commit）
git archive 42fae096 src tests | tar -x -C ../_ab_pretree
```

## 11. 判决执行与回退记录（ 当日；判据一字未动）

本节是 #21 的执行记录。分两半：**判决**（G2 红 → 触发 §6 总则的回退分支）与
**归因**（为什么红、红在判据还是红在主张）。回退不是「重试一次换个门限」，
是把预登记的规则忠实执行一遍。

### 11.1 判决

- **G2 红**：`test_p6_composed_default_lane_is_finite_at_high_darcy`（bare default =
  expint ON、seed OFF、nr=16/λR=30）在**有限性**这一条唯一预登记的硬门上失败——
  精确指数腿 **NaN@1958**，同夹具代数腿 **NaN@687** ⇒ 翻默认换不到它承诺的判据。
- **G3 佐证**：新缺省腿上 `test_guo2009_porous_darcy_range.py` 的三条 `xfail(strict=True)`
  挂账腿**没有一条转绿**（0 XPASS）⇒ 「指数积分修好了 λR 阶梯」这个主张被两条
  独立判据同时否决（G2 抓有限性、G3 抓「该修好的有没有偷偷变绿」）。
- 按 §6 总则（G1/G2 是发货下限，任一红 ⇒ 回退默认并保留研究开关）执行回退；
  G1、G4–G7 因 G2 判负而**不再继续跑**（它们的前提是「新缺省成立」）。
- **跑法登记（环境级，非判据）**：把两个模块放进**同一条** pytest 进程
  （`test_ax_drag_exact_integrator.py` + `test_guo2009_porous_darcy_range.py`，
  `-m slow`）在跑到第 22 项时 `Windows fatal exception: access violation`
  （EXIT=139，`_tmp/revert_gate_slow.log`）——与 AGENTS 记的
  「进程累积多个场/JIT 状态后稀疏 SNode 物化 access violation、单测试节点恒过」
  同族 ⇒ 属本机环境，不是回退引入的回归。处置 = **逐模块独立子进程**重跑
  （G0 = 3 passed 226.7 s，`_tmp/revert_gate_g0.log`；darcy_range 见
  `_tmp/revert_gate_darcy.log`），并把「判据腿的绿/红」与「进程能装几个求解器」
  分开记账。
- **回退树上的 G3 复验（判决已按新缺省重取，不改判据）**：
  `tests/axisym/strict/test_guo2009_porous_darcy_range.py` 整模块 `-m slow` 独立子进程
  = **18 passed / 7 xfailed / 2 setup errors，690.01 s**。两条读数要分开说：
  ① xfail 由 6 条变 **7 条**、**0 XPASS** —— 多出的那一条正是退役后的 G2 腿
  （`test_p6_exact_integrator_lane_is_not_finite_at_high_darcy`，`xfail(strict=True)`
  把判负入册），所以「挂账腿没有一条在新缺省下偷偷变绿」这个原判据**仍然成立**；
  ② 2 条 setup error 是 `test_p5_*` 的
  `TaichiCompilationError: assert len(args.args) == len(ctx.argument_data)`，
  回溯栈指向 `_source`/`ab_step_fluid` 的行号**与当前文件不符**（= 陈旧源码快照），
  且早于本轮对 `_flow.py` 的唯一改动（那处只改 docstring）。按仓规
  「失败节点先原样单跑一次再判回归」隔离复跑：**1 passed，78.63 s**
  （`_tmp/p5_single_rerun.log`）⇒ 同进程装 20 个求解器后的环境级编译错，
  **不是回退引入的回归**，与上条 access violation 同族。
- **回退树上其余道次**：`test_guo2009_axis_closure_parity.py` = **8 passed / 3 skipped**
  （含改写后的缺省方向门 `test_drag_exact_integrator_default_is_the_algebraic_map`），
  `test_ax_drag_exact_integrator.py -m "not slow"` = **8 passed / 3 deselected**
  （`_tmp/revert_gate_parity.log`）。两者都绿 ⇒ 本轮扫出的五处「缺省 ON」陈旧叙述
  （`_flow.py` docstring + 三支测试/仪器注释 + 那条**真的在断言缺省为 True** 的门）
  已全部改为与缺省方向无关的写法，并补上一枚显式钉住「缺省 = 代数映射」的门。

### 11.2 归因：判据的可达成性错误（A15 同族），不是容差问题

夹具恒等式（`ax_darcy_range_oracle.py`，单一来源）：`β = ν·(λR/nr)²`、`δ = nr/λR`
⇒ `β = ν/δ²`。在 `ν = NU_LU = 0.2` 下 **β>2 ⇔ δ<0.3162**。于是：

- λR=30/nr=16 那档 **β = 0.7031 < 2 ⇒ `A_pade = +0.4798` 本来就不翻号**、
  周期-2 反射通道在该夹具上**不存在** ⇒ 时间积分口径在那里没有可修的缺陷，
  NaN 来自另一条机制（A22 拖曳速度口径 / 边界层只有 δ=0.53 格）。
- **这就是判据写错主体**：预登记时把它写成「翻号的解药」的验收，却落在一个
  不翻号的档位上——与本仓台账 A15（门限比解析上限大 10 倍，长期红被读成
  「求解器换热不足」）同族。登记方式 = 保留原文 + 本节说明，**不改判据文本、
  不改门限、不改夹具**（不改口）。
- 该档若要真测翻号区，必须抬 `ν`（`β = ν/δ²`）；`ν=3.0` 的 c4 腿给出
  「翻号 ∧ δ≥1」的同时可达的夹具形状 ⇒ 结论见下面的归因表。

### 11.3 归因表（仪器 `scripts/experiments/ax_drag_expint_lam30_attribution.py`）

每腿显式钉 `exact`/`seed` ⇒ 读数与缺省方向无关；`CAP = 3000` 步；
「存活」= `NaN@步号`，`3000` 表示跑满未炸。

**回退树上整表复跑 = 逐条相同**（`_tmp/revert_attr_lam30.log`，，同一
14 条腿单进程跑完）：c1 687/1958、c1b 两腿跑满、c2 516/1958/3000 对 3000/687/3000、
c3 3000 对 550、c4 23/18、c4b 两腿跑满，判读行 c1「both-NaN」、c3/c4 `False` 也逐字
复现 ⇒ 归因表**不是**「缺省 ON 时代的产物」，它与缺省朝向无关（这正是每腿显式钉两枚
旋钮的设计目的，见 §11.4 的「二次清扫」行）。

| 腿 | 几何 | seed | β | δ | `A_pade(β)` | `e^{−β}` | 代数腿存活 | 指数腿存活 |
|---|---|---|---|---|---|---|---|---|
| c1 | nr=16, λR=30, ν=0.2 | False | 0.7031 | 0.533 | **+0.4798**（不翻号） | 0.4950 | **NaN@687** | **NaN@1958** |
| c1b | 同上 | **True** | 0.7031 | 0.533 | （径向 `A_pade(β·f)`） | — | **跑满 3000** | **跑满 3000** |
| c2 | nr=8, λR=30 | False | 2.8125 | 0.267 | −0.1688 | 0.0601 | 跑满 3000 | **NaN@516** |
| c2′ | nr=16（=c1） | False | 0.7031 | 0.533 | +0.4798 | 0.4950 | NaN@687 | NaN@1958 |
| c2″ | nr=32, λR=30 | False | 0.1758 | 1.067 | +0.8384 | 0.8388 | 跑满 3000 | 跑满 3000 |
| c3 | nr=16, λR=60（**翻号区内**） | False | 2.8125 | 0.267 | −0.1688 | 0.0601 | **跑满 3000** | **NaN@550** |
| c4 | nr=32, λR=32, **ν=3.0**（δ=1 ∧ β>2） | False | 3.0000 | 1.000 | −0.2000 | 0.0498 | NaN@23 | NaN@18 |
| c4b | 同几何，ν=0.2（β 不翻号） | False | 0.2000 | 1.000 | +0.8182 | 0.8187 | 跑满 3000 | 跑满 3000 |

四条独立判决（全部与预登记判据文本无关，只是把「为什么红」钉成数）：

1. **c1 的 NaN 与「翻号」无关**：该档 `A_pade=+0.4798` 恒正 ⇒ 被修通道在此不存在，
   两腿仍都炸 ⇒ 指数腿对 λR=30 的贡献只有「寿命 ×2.85」（687→1958），**不是**有限性。
2. **c2 阶梯非单调**（exp：516/1958/3000 对 alg：3000/687/3000）⇒ 不存在
   「β 越坏、指数腿越受益」的序；两腿在 δ 两端**交叉**（nr=8 代数干净而指数炸，
   nr=16 反之）= 该旋钮不是这条墙的控制量。
3. **c3 在真翻号区内指数腿更差**（代数腿在 β=2.8125、`A_pade=−0.1688` 处干净跑满，
   指数腿 NaN@550）⇒ 「Padé 反射 = 该腿病灶」这一读法被实测否决：反射率 −0.1688 的
   周期-2 模**可以被阻尼住**，而 `e^{−β}=0.0601` 的强耗散配上该档 δ=0.267 格边界层
   反而先破。G0 的映射层主张（ realized map 逐字 = `A_pade`/`e^{−β}`）仍成立 ——
   **映射对 ≠ 该映射在此工况更稳**。
4. **c4/c4b 说明「为翻号区准备健康夹具」这条路本身走不通**：唯一
   δ=1 ∧ β>2 的档两口径都 20 步内 NaN（c4b 只改 ν ⇒ 两腿干净 ⇒ 仪器与几何无过错），
   即该参数区落在求解器稳定域之外，**没有可验收的夹具**。
5. **c2 与 c3 是同一个 (β, δ) 点的两条网格**（β=2.8125、δ=0.267；nr=8/λR=30 对
   nr=16/λR=60）⇒ 二者读数**同号同侧**（代数腿都跑满、指数腿都炸，516 对 550 步）
   = 该判决不是单格巧合，是 (β, δ) 位置的性质。

**已成立的结论（不依赖未跑的腿）**：`dragSeedCompensation`（**速度口径**）打开后
λR=30 的**两条时间积分腿都跑满**（c1b）⇒ 这一端的正解是速度口径，不是时间积分口径；
而速度口径的翻默认是 #19 性质的另一场验收（见 11.5）。

### 11.4 回退的执行清单（代码 / 加载器 / 门 / 仪器 / 文档）

| 位置 | 回退动作 | 保留的东西 |
|---|---|---|
| `LBM_ax/_core.py` | `_drag_exact_expint = False`；注释记录判负（NaN@1958 vs NaN@687）并指向本节 | 精确积分实现本体、`_axis_drag_physical`/`_drag_seed_compensation` 的 c1b 归因注释 |
| `LBM_ax/_io.py` | `set_drag_exact_integrator` docstring 改为「RESEARCH SWITCH, default OFF；晋升已预登记并判负」并点名改名后的腿 | 组合语义、`set_axis_drag_physical` 的**顺序**报错文案（先关 expint 再开 axis） |
| `config/_config_loader.py` | `load_axis_closures` 缺省 OFF；缺席 = INFO 说明当前是代数映射；显式 `true` = WARNING 点名 Padé 翻号区 + `ax_drag_beta_census.py` + 「不修高 Darcy 速度口径墙（λR=30 NaN@1958 实测）」 | 两枚开关正交可组合的文案 |
| `tests/axisym/test_ax_drag_exact_integrator.py` | 模块 docstring 回「opt-in, default OFF」；缺省腿断言 `_drag_exact_expint is False`；告示腿文案断言随改 | 三条 `slow` 腿**循环内显式钉 `exact=False/True`** ⇒ 缺省任何方向都不影响其可判性（G0 的稳健写法） |
| `tests/axisym/strict/test_guo2009_porous_darcy_range.py` | G2 腿退役为 `xfail(strict=True)` + `test_p6_exact_integrator_lane_is_not_finite_at_high_darcy`（判负入册）；契约腿首行显式钉 `darcy_exact_integrator=None` 并断言缺省仍是代数映射（**缺省再翻会立刻红在这里**） | 4 向拒绝 + 2 向组合接受 + 归档 `axis` 腿的 sanctioned 走法（raise 腿必配 accept 腿） |
| `scripts/experiments/*` | `ax_darcy_range_oracle.py` 文案（钉位 = 对未来默认变更的免疫；`None` = 吃缺省 = 代数）；`ax_porous_high_beta_blowup_trace.py` 逐模式显式钉 + 新增 `seed_exp` 模式 | `(off, seed, seed+expint)` 三条腿的定义（§39 的钉位仍有价值） |
| 七份文档 | 见 §9 表的「当日再修正」追加；A22/A22-b 台账行行尾追加撤销语并指向 `of_macro_tga_benchmark.md` §39.1 | 全部归档读数原文（含被判负前写的「已翻」语句）逐字保留 |
| **二次清扫（§9 那轮没访问到的五处，回退后再扫全文才抓到）** | `_flow.py::_acceleration` 的 docstring 仍写「It is the production default」⇒ 改为「OPT-IN research switch（default OFF），晋升已于 预登记并判负」；`strict/test_guo2009_axis_closure_parity.py` 里**真的在断言** `_drag_exact_expint is True` 的那条门反转为 `test_drag_exact_integrator_default_is_the_algebraic_map`（缺省再翻会立刻红在这里，且报红信息写明要重跑本节阶梯）；`strict/test_guo2009_axis_symmetry.py`、`strict/test_guo2009_axis_drag_physical.py`、`ax_porous_high_beta_blowup_trace.py` 三处叙述改为**与缺省朝向无关**（钉位不是为了当前缺省，是为了下一次变更）| 「静默换腿**方向无关**」这条纪律的实证：ON→OFF 的回退会和 OFF→ON 的翻默认一样改写仪器与文档读数，只有显式钉位与「缺省=代数映射」的门不受影响 |

### 11.5 需要**另一次裁决**的正题

翻 `darcyExactIntegrator` 判负之后，λR=30 那一端真正被实测支持的动作是翻
**`dragSeedCompensation`**（速度口径；c1b：它一开则两条时间积分腿都跑满、
且 §34/§35 归档读数显示它把质量账从「汇/源」带到 `ρ_mean=1.000001`）。
但它的代价比本次更大：16 条生产配置已开它 ⇒ 翻默认 = **#19 性质的归档重跑**
（λR 阶梯 + β 阶梯 + 全部 derived 腿的热化学读数），且它改变的是**力打在哪个速度上**
（不是怎么积分）。⇒ 该项**不由本节代作决定**，需要用户单独裁决并另立预登记阶梯；
当前状态 = 两枚开关都是 opt-in、正交可组合、组合腿用径向速率 `β·f`。

#### 11.5.1 追加按语（ 同日，裁决前的**影响面实测**）

上面那句「16 条生产配置已开它」当时引用的是 §3 的语料口径。本轮把它换成
**按 YAML 解析数出来的完整划分**（仪器
`scripts/experiments/ax_drag_seed_default_census.py`，纯 Python / 零 Taichi /
零求解器构造 ⇒ 内存受限时也能跑；不变式门
`tests/misc/test_ax_drag_seed_default_census.py`，整道
`tests/misc` 在本分支工作树复跑（已含 §12.1 的合并门与 §13.2 的三条账单/文案腿）。
**读数链（每项都标对象，旧数不覆写）**：

- 279 → **+3** = 合并孤儿门；→ **+1** = 族账单腿；→ **+2** = 读数级账单 + 文案面；
  → **+1** = class (a) 分账腿 = **286 passed / 1 skipped / 4 deselected，92～98 s**
  （两次实测 92 / 98 s）。
- §13.2 的**文档半并入不抬这条数**：它是把第 8 腿**扩写**成「代码 + 文档两半 + 按后缀
  分账」，没有新增测试函数 ⇒ 286 复验仍成立，变的是腿的内容与模块耗时
  （4.4 s → 四次实测 4.6 / 4.7 / 4.9 / 5.6 s，量级不变、读数本身有抖动 ⇒ 引用范围
  而不是单点）。**同日稍后的极性层（`polarity`）同样落在第 8 腿里**，腿数与 286 都不变。
- 286 → **+1**（第 9 腿 `test_polarity_probe_is_two_sided`，把 §13.2 的两支反向篡改探针
  从一次性脚本落成常驻门）= **287 passed / 1 skipped / 4 deselected**，两次实测
  94 / 95 s；模块自身从 8 项 4.6～5.6 s 变 **9 项 ~6 s**（实测 5.96 s）。
  ⚠ 这两条**不是「口径漂移」**而是腿数真的加了：前面写「腿数不变」的两处（文档半、
  极性层）各自成立，第 9 腿是**其后**再加的，引用「286」时必须绑到它对应的腿集合。
- 287 → **+1**（第 10 腿 `test_surface_probe_covers_doc_half_guards`，把第 8 腿文档半的
  三条篡改探针同样落成常驻门，见 §13.2）= **288 passed / 1 skipped / 4 deselected**，
  实测 **98.63 s**；模块自身 **10 项 6.8～7.7 s**（三次实测 7.64 / 6.81 / **7.70** s——
  单点有抖动，引用范围；⚠ 本行原先写的是「6.8～7.6 s（两次实测 7.64 / 6.81）」，第三次跑
  **当场越过上界** ⇒ 正是本节上面那条口径（「读数本身有抖动 ⇒ 引用范围而不是单点」，
  第 8 腿那一条）的活样本：区间不是量好的常数，会被下一次跑顶开。区间与实测次数
  已同步改成 6.8～7.7 / 三次（全文五处引用一并改，含 S0 行与 §13.2 末的本节门）。同一件事在腿内做了两处收口：文档半三条
  守卫的「本轮实测有齿」从一次性叙述改成常驻读数，`_doc_files` 的还原由腿末的复扫自检
  钉住。⚠ 模块耗时从 9 项 ~6 s（实测 5.96 s）到 10 项 6.8～7.7 s 的涨幅**比第 9 腿
  那一次大**，因为本腿
  多跑四遍全文档扫描（`surface_probe` 的四个 mode 各扫一次语料）——这是常驻探针的
  真实代价，引用「~5～6 s」的那两处（S0 行、本节门）从此要按 10 项读。
  ⚠ 上面两条的「286 / 287」都要绑各自的腿集合，第 10 腿之后引用「287」同样不成立。
- 288 → **287 passed / 1 failed / 1 skipped / 4 deselected，107.8～111.6 s**
  （两次实测 107.82 / 111.57 s；两次**同一枚腿**红，第二次把上界顶开 3.7 s ⇒ 引用范围）。
  **这两次正好夹住本轮的文案改动**：第一次在 §13.2 数字 sweep **之后**、§12.2 / 本链跳 /
  排名行改正**之前**，第二次在全部写完**之后**，读数同为 287/1 ⇒ 这条红与本分支语面
  无因果，是实证而不只是推断。环境级附注：第二次跑在 pytest 摘要打印**完毕后**于解释器
  退出段 SIGSEGV（bash 报 `Segmentation fault`，摘要与计数完整落盘）——本仓既有先例
  （Taichi/VTK DLL 在进程 teardown 崩溃，AGENTS「Windows-Native」节），非本轮引入，
  且**不影响**上面的判决计数。
  **这条链的第四跳不是腿数变化，是对方 ref 前进**：红的腿 = `test_merge_orphan_call_scan`
  （合并孤儿调用静态门），`gitee/develop` 从 `42fae096` 前进到 `fffa5a76`、把
  `a1b8e611` 的 `set_drho_cap` **定义删除**带进了合并树，而本分支 `HEAD` 仍保留定义且
  `scripts/experiments/ax_darcy_range_oracle.py:227` 的调用是承重的 ⇒ 门在 `HEAD ⊕ develop`
  合并树（`1c78682e`）上**正确变红**。本分支语料/文案本轮全部改动（含 §13.2 的数字 sweep、
  第 10 腿）**与这条红无因果**——同树同门的复跑与取证见 **§12.2**。
  ⇒ 引用本节的「288 passed」时必须绑 develop 的那一枚 commit；这正是 §12.2 末那条
  「合并前静态门的读数必须绑定对方 ref」的由来。

全仓 180 条 yaml 全部可解析，分成五类且**互斥穷尽**：

| 类 | 计数 | 含义（翻默认的代价落在哪一侧） |
|---|---|---|
| `a-armed-explicit` | **16** | 显式写 `dragSeedCompensation: true` **且**阻力真的活着 ⇒ 翻默认**位中性** |
| `b-exposed` | **130** | 未写该键、但阻力口径活着 ⇒ **今天吃旧缺省，翻默认即改行为** |
| `c-pinned-off` | **0** | 显式钉 `false` 的腿 ⇒ **零** |
| `ax-no-drag` | 7 | 轴对称但没有阻力 ⇒ 不受影响 |
| `not-ax` | 27 | 2D/3D 或非轴对称 ⇒ 不受影响 |

三个要点，都是原句没给的：

1. **真正的账不是 16，是 130**。类 (a) 那 16 条翻默认前后逐位相同（它们本来
   就开着）；需要 #19 性质重跑的是类 (b) 的 **130** 条。且它高度集中在**归档
   OF 锚点所在的两族**：`park_macro_ax_m3*` **51** + `ax688*` **48** = **99/130**
   ⇒ 这次翻默认动的正是 `data/reference/park_macro_tga/` 与 `data/benchmark/`
   两套锚点腿赖以成立的读数，不是外围诊断算例。
   **（同日 §13.2 更正这条的后半）**按 git 跟踪的归档目录逐条数出来后，「有归档
   读数」只落在 `ax688` 一族（**30 条腿 / 747 个文件**），`park_macro_ax_m3` 的
   51 条**一条磁盘归档都没有**——它的发表量只存在于报告表格里，本仪器看不见。
   同一把尺子量位中性那一侧（class (a) 的 16 条显式 ON 存量）也是 **0 条 / 0 文件**
   ⇒ **逐位风险 100 % 落在 class (b)**，S1「逃生舱逐位复现」的靶子据此改写
   （§13.2 推论 3 + §13 表 S1 行）。
2. **没有防御层**（`c-pinned-off = 0`）。这与本仓已有先例**不同**：
   `pyroMassSource` / `pyroMassSourceEnthalpy` / `darcyExactIntegrator` 在翻默认
   或改默认时都**先把要保住旧行为的腿显式钉 OFF**再动缺省（AGENTS
   「归档数字靠钉不靠警告」），而这个旋钮今天**一条 OFF 钉位都没有**。⇒ 预登记
   阶梯必须先补「钉位清单」，否则事后无法把判决与「谁变了」分离。**清单现在机读**：
   `pin_checklist()`（`--emit-pin-list` 打印逐条）给出 **130 条 / 28 族** 的账单，
   族归并恒等式（`sum(count) == class (b)`、不漏不重不混别类）由门里第 5 条钉住；
   预登记阶梯与钉位策略见 **§13**。
3. **类 (b) 是上界代理，不是逐位判据**。活力度用的是**解析出的键**
   （`darcyUdf` 非空 / `darcy > 0` / `0 < porosity < 1`），它回答「这段配置声明了
   阻力」，不回答「被 stamp 的那一格 `solid` 是否 >0」——正是台账 **A9**
   （「配置里写了这个键 ≠ 这条代码路径活着」）的本征限制。⇒ 130 应读作
   **「最多 130 条的暴露面」**；逐条活跃性要在有内存的会话里按格读 `solid`
   才能收口，别在 1.9 GB 可用的当下把它当成已判定数。

顺带记仪器自证的一列（同一份计数用三种口径量的差）：递归 `grep -rn` = 16、
注释内 = 0、**非递归 glob `configs/*.yaml` = 6**（静默漏掉 `configs/studies/`
的 10 条）、YAML 解析 `seed=true` = 16、其中阻力活着 = 16。⇒ 这类「谁受影响」
的计数**必须按解析值数**。

**文本口径的 133-vs-153 差分已定位（同日追查，不是悬案）**：按行分离三种写法 ⇒
含 `axisym: true` **逐字**的 = **133** 条，写成**对齐列** `axisym    : true` 的 =
**20** 条（133+20 = 153 = 解析数），另 13 条含 `axisym` 但值非 true（= 解析的
`{False: 13}` 逐字对上）、14 条无该键（= 解析的 `{(): 14}`）⇒ 180 全 reconcile，
**解析侧与文本侧在补上空白变体后互相验证**。先前记的「已排除非字面布尔」只排除
了**布尔写法**（`yes`/`1`），没排除**键值间距**——本仓的 yaml 迁移工具刻意做逐行
文本外科、保留 `name      :` 的手工列对齐，那 20 条正是它。
该对账已进仪器成为常驻腿（`reconcile_axisym_marker()`，随
`ax_drag_seed_default_census.py` 每次运行打印四桶 + 「对账闭合」），并由
`tests/misc/test_ax_drag_seed_default_census.py::test_axisym_text_scan_reconciles_with_parse`
钉住三条：`逐字 + 列对齐 == 解析 True`、`含键非 true == 解析 False`、
以及**列对齐腿的活性自检**（`spaced > 0` ⇒ 语料若被重排成统一格式，这条会红，
届时应删掉本警告而不是留着当装饰，而不是等它静默失效）。
⚠ **射程恰好压在本次议题上**：这 20 条含 `thick_particle_ax*`（4 条）、
`compare_ax_pyrolysis`、`_vv_darcy_scan_base`、`ax_strict_conservation`、
`studies/biomass_bed_ax` ⇒ 任何按 `grep "axisym: true"` 数的 ax 统计都会**系统性
漏掉这批生产/验收主力**。规矩由此从「计数按解析值数」升级为
**「凡按文本数 yaml 键，必须允许键与值之间的空白，且必须与解析数对账到 0 差」**。

## 12. 合并面预判：与 `feat/ax-remove-drho-cap`（c7a4ece1）的合并树

**证据形式与限制（先声明）**：可用内存 1.9 GB ⇒ 本节全部是**静态 + 合并树**检查
（`git merge-tree` / `git grep` / `compile()`），**没有**构造任何求解器、**没有**跑
任何 JIT 道次。下面标「必跑」的两条门是合并时的前置，不是已完成的裁决。

- **合并本身干净**：共同祖先 = `42fae096`（= `gitee/develop`），
  `git merge-tree --write-tree --name-only b6545e01 c7a4ece1` 只回树 oid
  （`fdd2ff55…`）、**零文件冲突**。共享改动文件 5 个：`CONTRIBUTING.md`、
  `LBM_ax/_core.py`、`LBM_ax/_flow.py`、`LBM_ax/_io.py`、
  `config/_config_loader.py`；合并树里这四份源码 `compile()` 全过。
- **行位重叠已逐条核实为不同函数/不同键**：他们删 `_core.py` 的 `drho_cap`
  （原 367–371）+ 新增 `species_diffusion_form`（621）⇒ 我的
  `_drag_seed_compensation = False` / `_drag_exact_expint = False` 在合并树里
  逐字保留（397 / 417，只是整体上移 5 行）；两侧都在 `load_axis_closures` 内
  动加载期日志与命名拒绝，涉及的键互不相交。
- **唯一真碰撞 = 一支孤儿调用**：`scripts/experiments/ax_darcy_range_oracle.py:225`
  在 `if pyro_source:` 分支里仍然调 `s.set_drho_cap(1e9)`，而 c7a4ece1 已把该
  API 整体删除，并且它自己的新门 `test_ax_pyro_mass_source.py::test_the_cap_is_gone`
  断言 `not hasattr(s, "set_drho_cap")`。
  `git grep set_drho_cap c7a4ece1 -- src scripts tests configs` 的**全部**命中只剩
  这一处调用（其余是新门的断言与文档记载）⇒ 在**他们的树上现在就**是坏腿，
  合并树同样坏；任何 `pyro_source=True` 的腿在求解器构造期即 `AttributeError`。
- **射程（两个 slow 门模块，不是脚本级小事）**：
  `run_source_channel()` 无条件 `pyro_source=True`（686），
  `run_radial_heat_dipole()` 按 `pyro_source=flow`（901）⇒
  `tests/axisym/strict/test_guo2009_porous_source_channel.py`（**全部**腿，
  它只有一个入口 `bench.run_source_channel`）与
  `tests/axisym/strict/test_guo2009_porous_source_channel_thermal.py`（flow 腿）
  在合并树上建立即红 —— 正是 AGENTS 合并验收记录里
  「source-channel（含 thermal）8+8 passed / 2+3 xfailed」那两条道。
- **修法与归属：不在本分支修**。本分支上 `drho_cap` 仍然存在（缺省 1e-4），
  在这里摘掉调用会把 P5/§39 的 pyro 腿从「不钳位」变成「钳到 1e-4」= **改物理**
  （§20.1 量过的 3.7 % 节流）。正确处置 = 由**删除方**（`feat/ax-remove-drho-cap`）
  或合并提交摘掉那两行（注释 + 调用），并在合并后**必跑**上述两个模块。
- **规矩（本轮学费，写死）**：**删公共 API 的分支必须 `git grep` 全仓调用点。**
  `scripts/` 下的仪器与探针不进 CI，只有 grep 才看得见它们；本仓已有「归档数字
  靠显式钉位、不靠警告」的先例，这是同一件事的另一半 —— **存在性靠测试钉，
  调用点靠 grep 清**。测试断言 `not hasattr(...)` 只证明 API 没了，
  不证明没人叫它。

### 12.1 把这条规矩做成常驻门（同日追加；零 JIT）

手工预判只对了一个已知对撞点，不足以覆盖「下次合并再撞一个新的」。本轮把它
一般化成**合并前静态门**：仪器 `scripts/experiments/merge_orphan_call_scan.py`
+ 门 `tests/misc/test_merge_orphan_call_scan.py`（3 项，12 s，默认道，实测**无 skip**）。
候选名不是任意图标识符，而是「相对 merge-base **被某一方删除**的 src/LBM 定义名
（方法名 + `self.X =` 字段名）」⇒ 噪声被结构压死（本仓 src 定义名 1874 个，
删除候选只有 0–2 个），且「字段被删」这一整类碰撞也在射程内。

**三对分支的实测读数**（全部 = 文本零冲突 + `git archive` 导出四棵树后静态扫描）：

| 对 | 合并树 | 相对 base 的删除 | 孤儿调用 |
|---|---|---|---|
| `HEAD` ⊕ `feat/ax-remove-drho-cap` | `ae9c1f1b` | A 侧 0 / B 侧 **2** | **1 = `set_drho_cap`** |
| `HEAD` ⊕ `gitee/develop` | `2c2ac32f` | 0 / 0 | **0**（本分支造不出孤儿）⚠ 该行读数**绑当时的 develop**（`42fae096`）；该 ref 前进后本行由 §12.2 复跑改判 |
| `feat/ax-remove-drho-cap` ⊕ `gitee/develop` | `a13ac40d` | A 侧 **2** / 0 | **1 = `set_drho_cap`** |

三条新事实，手工预判没有给：

1. **孤儿不在我这一支**。第 3 对里 `gitee/develop` 自己就带着
   `ax_darcy_range_oracle.py` 的调用点 ⇒ **sibling 直接合进 develop 现在就把
   两个 source-channel slow 门打红**，与本分支无关。§12 原文「他们的树上现在就
   是坏腿」由此从推断升级为**测量**。
2. **行号随树变**：同一处调用在 develop 副本 = **225**，在本分支/合并树 = **227**
   （本分支在该函数里加过钉位注释）⇒ 引用来历必须写树，别抄行号当常数
   （与 AGENTS §30「逐位要绑定码 commit」同族，只是这次是行号）。
3. **本分支相对 develop 零删除**（第 2 对）⇒ 回退那一批改动没有摘掉任何公共
   定义，「删 API 的人负责清调用点」这条规矩对本支**构造性满足**，门把它钉成
   永久断言（下次谁在这支删 `src` 里的公共名而留下调用点，门即红）。

门的单元半刻意先证明**探测器有识别力**（合成树上 `def` 行与注释行必须被排除、
`self.X =` 字段名必须被收进定义集）：AGENTS 的「每条 (b) 门配活性自检」在这里
同样适用 —— 否则「零孤儿」的绿可能只是扫描器看不见东西。
踩到的环境坑一并记：**Windows 上 `subprocess.run(..., text=True)` 按 locale（gbk）
解码捕获流**，仪器打印中文即在 reader 线程抛 `UnicodeDecodeError`（测试先红在
这里而不是红在判据）⇒ 凡是捕获子进程输出的地方一律显式 `encoding="utf-8"`。

### 12.2 那条预测在同一天兑现：`gitee/develop` 前进 ⇒ `HEAD ⊕ develop` 变红（同日追加；零 JIT）

- **事实链**：`git reflog gitee/develop` = `42fae096 → 4a793db2 → fffa5a76`
  （三条都是 `update by push`，最新一条 ** 22:47 +0800**），而 develop 现在
  **带着** `a1b8e611`（±drho_cap 钳位整体删除；`git log -S "def set_drho_cap"` 在
  `fffa5a76` 的 `_io.py` 历史上给出「加入 `9ee6a9a5` / 删除 `a1b8e611`」两条）。
  ⇒ §12.1 表第 2 行「`HEAD` ⊕ `gitee/develop` = 0 孤儿」的前提（develop 尚未含删除）
  已经不存在。
- **门复跑读数（本轮实测）**：合并树 `1c78682e`（**零文件冲突**）、相对 base
  `42fae096` 的删除 A 侧 2 / B 侧 2、孤儿调用 **1 = `set_drho_cap`**
  （`scripts/experiments/ax_darcy_range_oracle.py:227`；另有 3 处字符串形式 = informational）
  ⇒ `tests/misc` 道次 = **287 passed / 1 failed / 1 skipped / 4 deselected，
  107.8～111.6 s**（两次实测，夹住本轮文案改动 ⇒ 该红与语面无关；见 §11.5.1 第四跳；
  本支 census 门自身 **10 passed / 6.8～7.7 s**，不受影响）。
- **红在哪一层必须说清**：这条门比的是**两棵树合并后的静态性质**，B 侧是一枚
  remote-tracking ref ⇒ 它红**不代表本分支的树坏**。本分支仍然**定义** `set_drho_cap`
  （缺省 1e-4），那两行调用在本支合法且**承重**（P5/§39 的 pyro 腿靠它做到不钳位）；
  分支内其余 misc 全绿即证。
- §12.1 三条新事实的第 1 条（「孤儿不在我这一支；sibling 直接合进 develop 现在就把
  两个 source-channel slow 门打红」）由此**从推断升级为已兑现的测量**：删除已进
  develop ⇒ 任何把本支合进 develop 的提交都带着这支孤儿。
- **归属不变，代价变了**：修法仍归 #24（合并提交里摘掉注释 + 调用两行，合并后**必跑**
  `test_guo2009_porous_source_channel{,_thermal}`）。变的是它**不再可选**——删除进
  develop 之前「合并后红不红」取决于谁先合，现在合并必红 ⇒ #24 从「合并时顺手」升级为
  **合并提交的前置条件**。
- **补一条规矩**：合并前静态门的读数必须**绑定对方 ref 的那一枚 commit**。§12.1 的表
  在写下的当下是对的，同一条门在 ref 前进后给出不同答案——不是门漂了，是语料变了
  （与 §30「逐位主张绑码 commit」、§13.2「读数绑改写前/改写后」同族）。

## 13. `dragSeedCompensation` 翻默认的**预登记**阶梯（裁决前写死；本轮不跑）

§11.5 的裁决正题是速度口径（力打在**哪个速度**上），不是本轮判负的时间积分口径。
G2 那次判负的直接教训是**判据的可达成性没有先验**（A15 同族：把「Padé 翻号区」
误当成 λR=30 那一端的缺陷），所以这一节的每条门都标明门限来源，其中带数的
**全部**来自已经跑过的 ON 腿（*prior-measured*），不是许愿；不带数的写成
*measured* = 判决规则先写死、数值等跑（§6 的同一纪律：**给了数就是编**）。

**作用域声明（写成文字，免得又按方向脑补）**：`dragSeedCompensation` 的掩码是
derived 阻力速度 `u_drag_r = f(u0r + 0.5·ε·ext_r + s)/(1 + βf/2)` 的推论，
`s = 1/(6 r_lu)` **每行都过**（含轴行），与夹具几何无关。它的主战场在**高 β 端**
（λR=30 那一端实测支持的动作就是它），不是低阻收敛阶问题。

| ID | 判据 | 门限及来源 | Verdict（裁决后填） |
|---|---|---|---|
| **S0** 语料不变式（常驻、零 JIT） | census 五类**互斥穷尽** + 文本/解析对账闭合 + `pin_checklist()` 之和 ≡ class (b) + 读数级账单 ⊆ class (b) 且目录层命中配置名、**目录不被两条腿双认领** + **class (a) 单独成账且与 (b) 的目录集不相交** + 文案面覆盖 loader/solver/test/**docs**（代码 `*.py` 与记载 `*.md` 两半，按后缀分账）+ **「提及」与「断言缺省极性」两层同时活着且不塌成一层** | *theory*：划分恒等式；门 = `tests/misc/test_ax_drag_seed_default_census.py`（10 项，默认道 6.8～7.7 s；第 9/10 项 = 极性口径的双向篡改探针 + 文档面三条守卫探针的常驻化） | **常驻已绿**（本轮）：16 / 130 / 0 / 7 / 27，账单 = **130 条 / 28 族**（`park_macro_ax_m3` 51 + `ax688` 48 = 99 条落在两条 OF 锚点族上）；**读数级**账单 = **30 条 / 747 个跟踪文件**，class (a) 侧 = **0 条 / 0 文件**（§13.2） |
| **S1** 逃生舱逐位复现 | **靶子已按 §13.2 推论 3 更正**：class (a) 那 16 位在保守匹配口径下**没有任何落盘归档** ⇒ 逐位复现的对象只剩「本轮新钉 `dragSeedCompensation: false` 的锚点腿」，而它们要复现的读数正是 class (b) 侧那 **30 条 `ax688` 归档 / 747 文件**；其余暴露面（含 `park_macro_ax_m3*` 51 条）只有报告表格口径，结构上无法逐位比对 | *archived*：逐位主张必须**绑定码树 commit**；比较用 `git archive` 隔离树，跨会话只配「同探针对的腿间 Δ」；机读守卫 = `test_class_a_archives_bill_separately_from_exposure`（两类分账 + 目录集不相交，篡改探针已实测其有齿） | 待跑 |
| **S2** λR=30 有限 + 无密度漂移（G2 的**可达成版**） | `_vv_darcy_scan_base` 夹具 nr=16/λR=30：全场有限 + `abs(ρ_mean − 1) ≤ 1e-6` | *prior-measured*：derived 腿实测「λR=30 有限 + ρ∈[1.0000,1.0000] + 剖面 L2 5.65 %」「β=0.1 3000/8000 步 ρ_mean=1.000001」⇒ **通过线不是许愿**（这正是 G2 缺的那一步） | 待跑 |
| **S3** 口径不变的极限 + 方向自检 | (i) β→0 时 ON 腿与代数腿差 `O(β)`；(ii) `off` 腿**必须仍然是汇**、derived 腿必须仍然是闭合（`+s` 近似腿才是「源」——wall/init 路径重复计 `s` 的已登记签名）| (i) *theory*：`s` 项与 β 无关、阻尼率 `β/2`；(ii) *archived*：`feat/ax-darcy-range` §34 Gate B 的 off-vs-seed 反号带 + P7 的双钉写法 | 待跑 |
| **S4** Gate C 热账（A22 在温度场是**一阶**） | periodic source-pair 健康夹具 + ax688 诊断腿：`|H−T0|/amp` 仍在带内；且 ON 腿相对 off 的位移**方向**必须落在预登记上 | 带 = *floor*（沿用 §39 的 0.10 档，来源 = f32 随机行走 `sqrt(steps)·eps32·T0/amp ≈ 0.02` 的 5 倍）。**预登记方向（写死，跑后不改口）**：阻力打在物理速度上 ⇒ 穿透流减弱 ⇒ 产物滞留变久 ⇒ **前沿降温、te 推后**；实测反号 ⇒ 不判负，但必须先给出机制解释才可发货 | 待跑 |
| **S5** 归档重跑账单 = 真正的成本 | 两半别混：**磁盘归档账单**（翻默认后不再逐位可复现的**已落盘**发表量）= `ax688` 的 **30 条腿 / 747 个 git 跟踪文件**（§13.2，`archived_readings()` 机读）；**报告表格账单**（`park_macro_ax_m3*` 51 条，磁盘无归档目录，数字只活在 §13-§15/§25 的表里，仪器看不见）= 只能按判据口径重跑，不能声称逐位比对。最低发货集 = `ax688_long_oftransport`（当前唯一进 OF ±10 % 带的 ax 腿）+ 两族 `te / char / b / T_eff` 判据 | *archived*：OF ±10 % 带（基准报告 §17/§18 的判据口径）；**任一锚点腿越带即判负**，不许改判据消气 | 待跑 |
| **S6** 拒绝矩阵与文案随缺省改写 | `seed ⊕ axis`、`seed ⊕ expint` 同开仍 setter 级 `ValueError`；加载器「缺席 INFO / 显式 `false` WARNING」文案必须**翻转语义**（翻默认后缺席 = ON，显式 `false` = 钉住归档），且**补上「unset 也报出实际生效值」的缺席腿**（该键今天缺席零日志）| raise/accept 同族规矩（AGENTS：raise 腿必须配 accept 腿）；现有腿见 `test_ax_drag_exact_integrator.py` 拒绝矩阵；**改写点位 = §13.2 的 `default_text_sites()` 清单，两半分账：代码 16 文件 / 114 次（loader/solver/test/instrument）+ 文档 10 文件 / 147 次（docs：CONTRIBUTING.md 与 9 篇报告）；第三层才是实际改写对象 = 其中断言缺省极性的 90 处 / 14 文件（代码 14 / 5、文档 76 / 9）** | 待跑（翻默认时同批改写，否则代码文案与**记载**同时在说反话；文档面是本轮新纳入的射程，极性层把「叙述某条腿开了什么」从清单里剔除） |

**钉位策略（预登记的裁决建议，不是决定）**：仓库对「翻默认 + 保归档」的既有先例
是**只给带已发表判据的夹具逐个显式钉 OFF**（`pyroMassSourceEnthalpy` 四夹具、
`pyroMassSource` 四夹具，见 AGENTS #32/§28.4），**不是**给全部暴露面钉。
本轮普查给出的量化理由：class (c) = **0** ⇒ 现在没有任何防线；而 130 条里 99 条
集中在两族，其余 31 条是诊断/网格/UDF 派生腿（无归档判据，重跑即可）。
**读数级再收一次（§13.2）**：99 条两族腿里在仓库**有落盘归档**的只有 `ax688` 的
**30 条**（747 个跟踪文件），`park_macro_ax_m3*` 的 51 条磁盘上一格归档目录都没有
⇒ 钉位清单的**判据级**一半（`te/char/b/T_eff`）只有 30 条腿可比对历史落盘量；
另 51 条要重跑报告表格口径，不能声称逐位防线。
⇒ 建议动作 = 翻默认 + 给 OF 锚点族钉 `false` + 把 31 条派生腿登记为重跑而非钉位。
**代价必须在裁决时声明**：翻默认使两族归档读数属「#19 性质」——**不可与新腿逐位
对比**，且 AGENTS 要落一条同族记载。

**本轮不跑 S1–S6 的理由（写下来免得被读成拖延）**：S2–S5 全是 `slow` 道判据级腿
（起 JIT、单腿数百秒到数十分钟），而裁决尚未下达；在未获授权的动作上消耗内存与
会话预算 = 上一次 #21 排队等的正是这个。S0/S6 的**常驻半**已在默认道绿。

### 13.1 回退树原位复验 + 一处仪器缺陷（同日，零新增 JIT 面）

- **缺省回退后的原位读数**（本支工作树 `D:/YZS/lbm-wt-expint`，HEAD=`4051279b`，
  道次 = 默认 `-m 'not slow'`）：`tests/axisym/test_ax_drag_exact_integrator.py`
  = **8 passed / 3 deselected（72.6 s，逐条 PASSED 已核）**；
  `tests/axisym/strict/test_guo2009_porous_darcy_range.py` = **默认道 0 collected**
  （整模块 `slow`，与 §6 的 G3 读数同一口径；两文件同进程合跑 = 8 passed /
  30 deselected / 57.1 s，exit 0）。⇒ 「缺省 = 代数映射」这条回退主张在**当前树**
  上原位成立，且不依赖任何 slow 腿。判据级腿（G0/G3 的 `-m slow`）仍是回退当时
  的读数，本轮不重复烧 JIT。
- **仪器缺陷（已修，读数不变）**：`_family()` 此前只按 `"/"` 切路径，而 rows 里的
  文件名来自 `relative_to(ROOT)` ⇒ **Windows 上给反斜杠**，整条路径被当文件名，
  族键带上 `configs\` 前缀（`configs\park_macro_ax_m3`）。归并表的**条数**恰好没变
  （28 族 / 130 条，top 仍是 51 + 48），所以是「看着对、键却按目录分裂」的静默
  形态：同一族若一部分落在 `configs/studies/` 就会被拆成两行，账单被系统性读歪。
  修 = 两种分隔符都剥。教训与 A9 同族：**路径口径也要按解析后的形态判**，
  `split("/")` 在 Windows 上不是「无害的写法差异」。

### 13.2 账单的第二层：落盘归档读数面 + 缺省文案面（同日，零 JIT；同日晚些把文案面并成代码 + 文档两半，再晚些把「提及」与「断言缺省极性」分成两层）

S5 的「130 条」是**配置条数**，不是**发表量条数**；S6 的「文案要改写」也不能靠回忆
列点位。本轮把账单拆成两层并各自做成机读 + 常驻门（仪器同一支脚本，
`archived_readings()` / `default_text_sites()`，`--emit-pin-list` 打印逐条明细）。

**读数级账单（class (b) 里在仓库真有归档读数的腿）= 30 条 / 747 个 git 跟踪文件，
全部落在 `ax688` 一族**：`data/benchmark/ax_macro_tga_legs/<配置名>/` 逐字命中，
诊断腿 23-25 个文件、1200 s 长腿 26-30 个文件（明细见 `--emit-pin-list`）。
三个必须写下来的推论：

1. **`park_macro_ax_m3*` 的 51 条 = 磁盘归档 0 条**。它的发表量（te / char /
   `T_eff` 那些表）只存在于 `tests/docs/experiments/` 的报告正文里，不在
   `data/` 下 ⇒ 本仪器对它**结构上看不见**。所以 S5 的账单必须分两半读：
   「不再逐位可复现的落盘读数」= 30 条 ax688 腿；「要按判据口径重跑的表格量」=
   51 条 park 腿 + 其余派生腿。**原先那句「99/130 落在两套锚点腿上」已被本条更正**
   （见 §11.5.1 按语 1），`data/reference/park_macro_tga/`（52 个文件）是
   **OF/实验侧参考数据**，不是 LBM 腿的归档，翻默认不碰它。
2. **匹配规则刻意保守**：只认「目录分量逐字等于配置名」，不做前缀模糊匹配。
   归档目录带后缀的那些（`*_ofcal`、`*_t600`、`__RHO-BLOWUP_t194s_KILLED`）**不算**
   这条配置的归档——把它们并进来会把账单读成回忆。代价是账单是**下界**：
   一条腿若把读数控在带后缀的目录里，本轮看不见它。
3. **class (a)（显式 ON = 翻默认位中性）的落盘归档 = 0 条 / 0 个文件**——同一条
   `archived_readings()` 换 `cls="a-armed-explicit"` 数出来的，仪器现在把这一行直接
   打印。**这改掉的是 S1 的靶子**：S1 原写「翻默认后 **(a) 类 16 条** 与新钉 `false`
   的锚点腿各自复现归档读数」，而那 16 条在保守口径下**一条同名归档目录都没有**
   ⇒ 逐位复现的对象只剩「新钉 `false` 的那批锚点腿」，而它们要复现的读数正是
   class (b) 侧那 30 条 `ax688` 归档。⇒ **逐位风险的落点全部在 class (b)**，
   翻默认的逐位账单 = 30 条腿 / 747 个文件，一条不多一条不少（S1 行已照此改写）。
   ⚠ 门**没有**写成 `assert not bill_a`（那等于把一次读数锁进测试，语料一变即假红）；
   它钉的是**集合关系**——`(a) 账 ⊆ class (a)` 且与 `(b) 账` 的文件集/目录集都相交为空。
   活性用篡改探针实测（本轮）：令 `cls` 过滤失效、恒按 class (b) 数 ⇒
   `files_a ⊄ armed`（30 条 b 腿 vs 16 条 a 文件）与「目录集相交」**两条判据同时变红**
   ⇒ 今天的 0 是「过滤真的在换账目」的读数，不是空集蒙对。

**缺省文案/断言面（S6 的静态半，`default_text_sites()`）= 26 个文件 / 261 次出现**，
仪器分两半打印：**代码面 `*.py` = 16 文件 / 114 次**（`dragSeedCompensation` 44、
`axisDragPhysical` 26、`darcyExactIntegrator` 44；instrument 6 / loader 1 / solver 2 /
test 7）+ **文档面 `*.md` = 10 文件 / 147 次**（63 / 27 / 57；本分支权威报告 51、
`ax_interface_eigenmode.md` 21、CONTRIBUTING.md 19、`of_macro_tga_benchmark.md` 18、
`ax_sphere_seed_artifact.md` 与 `ax_to_2d3d_migration_triage` 各 9、
`ax_axis_cell_fv_derivation.md` 7、`ax_axis_symmetry_derivation.md` 与
`ax_hyperparameter_audit.md` 各 6、`LBM3D_STATIC_AUDIT.md` 1）。

⚠ **这一面的总量不是常数，是读数链**：同一条链上它从 257（补上文档半那一次）
经 258（写完第三层口径那一次）到 **261**（把文档面守卫落成 `surface_probe()` + 第 10 腿
那一次），代码半 **114 一位未动** ⇒ 增长全部来自「记载自己也是语料」这一半，
机理见下面「同一次复跑把自证做了」那段。

> **文档半是本轮补的缺口，它替掉一句旧口径**：本节原先写「射程只覆盖
> `src|tests|scripts` 的 `*.py` ⇒ md 文档不在内」。那个排除是**没有理由的**——
> 「Both default OFF」这类记载翻转后同样说反话，而 `*.md` 比日志**更难被发现**
> （没人会在翻默认前重读一遍全部记载）。代码 glob（`*.py`）与文档 glob（`*.md`）
> 互斥，故不存在同一文件计两遍；yaml 仍由 census 自己按解析数，不在此面内。

**第三层：「提及一次钩子」≠「会说反话」（`polarity`，同日再收一次）**

上面那一面的提及数是 S6 改写面的**上界**，不是它的清单。绝大多数提及只是在叙述某条腿
**开了哪个钩子**（「derived 腿把 `dragSeedCompensation` 打开后 ρ_mean=1.000001」），
翻默认对那种句子毫发无损；真正翻完变成反话的是**断言缺省极性**的那几句。口径 =
钩子名旁 ±220 字内出现「default OFF / 缺省 OFF / opt-in / is False / 历史行为 /
不设键 / 未设键」这类说法（`_polarity_hits()`），写下本层时的那一次读数：

| 面 | 提及 | 其中断言缺省极性 | 文件（提及 → 断言） |
|---|---|---|---|
| 代码 `*.py` | 114 | **14** | 16 → **5** |
| 记载 `*.md` | 143 | **72** | 10 → **9** |
| 合计 | 257 | **86** | 26 → **14** |

⚠ **上表是读数链的第一环，不是当前值**。当前值 = **261 提及 / 90 断言 / 14 文件**
（文档半 147 提及 / **76** 断言 / 9 文件；代码半 **114 / 14 / 5 在整条链上一位未动**），
链 = 提及 257 → 258 → **261**、断言 86 → 87 → **90**、文档断言 72 → 73 → **76**；
三跳的来源全部见下面两段自证，全部落在文档半。

全局面点位最多的五处（**断言/提及**，按提及排；19 一档有两处并列）：本分支权威报告
**21/51**、`src/LBM/LBM_ax/_io.py` **0/23**、`ax_interface_eigenmode.md` **13/21**、
`CONTRIBUTING.md` **11/19**、`tests/axisym/test_ax_drag_exact_integrator.py` **6/19**；
第六名 = `of_macro_tga_benchmark.md` **7/18**。
**_io.py 那一行是两层口径必须分开的最好例证**：它是全局第二大点位（23 次），而极性读数
**精确 0** ——它只登记 setter/字段名，翻默认后一个字都不会变成反话；把它按「提及」算进
S6 的改写清单就是白工。
按**断言**排是另一张表：21 / 13 / 11 / **7** / **7** —— 第四、五名**并列 7**，
`of_macro_tga_benchmark.md`（9 提及文件之外，它 18 提及）与
`ax_sphere_seed_artifact.md` **7/9** 同数，差别全在提及量：后者提得少、
但几乎每处都在说缺省极性。排名有并列时只能写成并列，不要按 sort 的稳定序把第二名说成
「换人的第五名」。仪器把这层直接印成分账小计，
`--emit-pin-list` 的逐点位行改成「`N` 次提及 / `M` 处断言缺省」两列。

**同一次复跑把自证做了**（上表之后的读数）：26 文件 / **258** 提及（文档面 144、
代码面 114），极性 **87** 处 / 14 文件（文档面 73、代码面 14/5 **一位未动**）
⇒ 抬高的三处全部落在文档半，而抬它的动作正是本节自己——这就是下面「当定位表不当
常数」那条口径的实测例证，不是修辞。
⚠ **但自增是有条件的**：在其后一轮（把两支探针落成 `polarity_probe()` + 第 9 腿、
并同步改写本节与 `CONTRIBUTING.md` 的记载）复跑，读数**停在 258 / 87 未动**，本报告自己
仍是 48 提及 / 18 断言。机理 = 口径以**钩子名**为锚点，只写「缺省 OFF / 断言缺省极性」
而不点名 `dragSeedCompensation`/`axisDragPhysical`/`darcyExactIntegrator` 的句子
**不进面**。所以「写下的字会抬高清单」只对**点名句**成立，不是任何记载都自动计数。
⚠⚠ **而那句「停在未动」本身已被下一轮实测推翻**：把文档半三条探针落成
`surface_probe()` + 第 10 腿、并改写本节与 `CONTRIBUTING.md` 之后复跑 = **261 提及 / 90 断言**
（文档半 144→**147**、文档断言 73→**76**，代码半 114 / 14 **一位未动**）。抬高的恰好
是上段那句自带三个钩子名的 ⚠——**它自己就是那 +3**，且带窗口内的「缺省 OFF」使断言层
同步 +3。教训不是「前面的读数是假的」，而是：**「未动」只对测量那一刻的语料成立，
而记载写完之后的语料才是下一条测量的起点**；凡是「复跑没变」的自证，必须写明它测的
是改写前还是改写后，否则读者会把它当成对**本节文字**的断言。本报告自身在这条链上 =
47 → 48 → **51** 提及 / 17 → 18 → **21** 断言（文档半总量 143 → 144 → **147**）。
**链尾之后不再有自增**：把本节与 `CONTRIBUTING.md` 的记载全部改成上述「链式写法」之后再复跑
= 仍 **261 / 90**（两半分账 114/147、14/76 一位未动）⇒ 本节的当前读数就是它自己的
终态读数，上面那条机理（不点名不进面）这一次被用作**终止条件**而不只是解释。
**同一终止条件在下一轮拿到第二次独立确认**：本节新增的合并面链跳（§11.5.1 第四跳）、
排名行的改正，与 `CONTRIBUTING.md` 新增的 §12.2 注册三处一起写完之后复跑 = 仍
**261 / 90 / 26 文件**，本报告自身仍 **51 提及 / 21 断言**、`CONTRIBUTING.md` 仍 **19 / 11**
⇒ 链已闭合，后续再写记载只会移动**提及面**而不会移动**断言面**，除非那句点名钩子。

两条必须一起读的口径限制（否则「90 处」会被当成「改 90 个地方」）：

1. **它是下界**：跨句/换段写的断言不计——先点名钩子、隔三行才写「默认 OFF」的那类
   措辞会漏。窗口 220 字是本轮定的，收紧或放宽都会移动读数 ⇒ 与两半提及数同样
   **当定位表用，不要当常数抄**。
2. **按文件读，不按名读**：一句「Both default OFF」盖住两枚键时在两个钩子名下各计
   一次，所以同名相邻的措辞会双计；实际改写对象是**那一句**，比这一层数（90）还小。

判别力用两支反向篡改探针实测（本轮）：①清空 `_POLARITY_PATTERNS` ⇒ 全局极性 > 0、
loader 极性 > 0、docs 有极性点位**三条活性腿同时红**（口径死亡）；②把词表换成命中
一切（`("e",)` + 窗口 1e6）⇒ 只有「两层不得塌成一层」（`any(polarity < total)`）红，
那三条活性腿照样绿（口径膨胀）。两组职责不重叠：一组抓清单变空，一组抓清单退化回
「所有提及」。**诚实记载第三条**：`0 <= polarity <= total` 以当前实现（逐次提及最多
命中一次）是**结构恒真、今天零判别力**，它防的是将来把计数基准换成按窗口/按文件数
那一次改动，不是今天的读数——写在这里是为了不让它被读成一条有齿的门。

**这两支探针已落进版本控制**（本仓规矩：判决探针写 `_tmp/` = 清理即蒸发）。仪器里
新增 `polarity_probe(root)`：同一进程内按 baseline / dead / inflated 三态各跑一遍
`default_text_sites()`，用 `globals()` 换词表与窗口、`finally` 无条件还原；
`--probe-polarity` 打印三态读数表，第 9 腿把它钉成常驻门。实测读数（三态同语料；
本表 = 落成常驻后的当前树复跑，与链尾 **261 / 90** 同一时刻——探针在 `finally` 里还原，
所以三态读的是同一份语料，不是三份语料）：

| mode | 提及 | 断言 | 断言文件 | loader 断言 | docs 有断言 | 两层分明 |
|---|---|---|---|---|---|---|
| baseline | 261 | 90 | 14 | 5 | True | True |
| dead（词表清空） | 261 | **0** | 0 | 0 | **False** | True |
| inflated（`("e",)` + 窗口 1e6） | 261 | **261** | 26 | 11 | True | **False** |

⇒ dead 行让三条活性判据同时变假、inflated 行只让「两层分明」变假，两组的红/假
**互不重叠**，正是上面「一组抓清单变空、一组抓清单退化回所有提及」的可执行版本。
第 9 腿另外钉三件仪器自己的自洽：**提及数在三个 mode 下必须相同**（口径串了就红）、
**inflated 态下活性三条必须仍为真**（职责重叠了就红）、**探针跑完后模块状态必须已还原**
（漏了 `finally` 就红——否则后面的腿读到的是被篡改的语料）。

做成常驻时发现一个 Python 侧的假绿：**默认参数在 `def` 期绑定**，所以
`_polarity_hits(text, names, window=_POLARITY_WINDOW)` 让「改常量做膨胀实验」这类
monkeypatch **静默无效**（词表能换、窗口换不动 ⇒ inflated 态看起来只动了半套）。
正解 = 形参改 `window: int | None = None`、在**调用期**读全局。这条本身也被写进
`_polarity_hits` 的 docstring，因为它是「探针自己可能是假的」这一类缺陷的又一实例。

**同一轮把文档半的三条守卫也做成了常驻探针**（存在理由与上一条完全相同：那三条
探针此前只写在本文与门注释里，是本仓规矩「判决探针必须落在版本控制里」的欠账）。
仪器新增 `surface_probe(root)`：换掉模块全局 `_doc_files`（`default_text_sites` 在
**调用期**按名解析，故 monkeypatch 有效——正是上一条那个 `def` 期绑定坑的反面用法），
四个 mode 各扫一遍语料，`finally` 无条件还原；`--probe-surface` 打印读数表，
第 10 腿 `test_surface_probe_covers_doc_half_guards` 钉成常驻门。实测读数（语料 =
本轮改写后的当前树，与上表不同时刻）：

| mode | 提及 | 代码半 | 文档半 | 文件 | 有 docs 角色 | AGENTS 在册 | 重复文件 | 角色↔后缀错配 |
|---|---|---|---|---|---|---|---|---|
| baseline | 261 | 114 | 147 | 26 | True | True | 0 | 0 |
| docs_empty（文档认领清空） | 114 | 114 | **0** | 16 | **False** | **False** | 0 | 0 |
| py_in_docs（把 loader 的 `*.py` 塞进文档认领） | 272 | 114 | 158 | 27 | True | True | **1** | **1** |
| no_root_guide（只认 `docs/**`，不认仓库根指引） | 242 | 114 | 128 | 25 | True | **False** | 0 | 0 |

⇒ 三条守卫各自被打红的方式**互不相同**，这正是「守卫不是装饰」的判据：
`docs_empty` 让**角色集合**失去 `docs`（第 8 腿那条「docs 里有极性断言」的活性判据
当场没有对象）；`py_in_docs` **同拍**给出重复文件与角色↔后缀错配两条签名（说明
「同一文件不得双计」与「按后缀分账」都真的在看文件）；`no_root_guide` 只让
`CONTRIBUTING.md` 掉出而 `docs` 角色仍活 ⇒ 它与 `docs_empty` **可区分**，两条守卫不重叠。
第 10 腿另钉两件仪器自洽：**代码半提及数在四个 mode 下必须逐字相同**（本探针只动
文档半；不同 = 两半串口径）与**跑完后 `_doc_files` 必须已还原**。

点名两处翻默认时必须一起改的地方：

- `src/LBM/config/_config_loader.py`（loader 角色唯一一条，11 次出现）。三处必须
  随缺省翻转改写，且其中一处是**今天还不存在的腿**：
  ① docstring 1125-1134 逐字写着「**Both default OFF**（solver defaults）pending
  production-family validation; explicit config keys are the sanctioned opt-in」
  ——翻默认后这句直接变反话；这正是本仓「加载器文案必须随缺省翻转改写」的规矩对象，
  也是它为什么**不会让任何测试变红**、只能靠清单。
  ② 应用块只有 `if drag_comp is not None: lb.set_drag_seed_compensation(...);
  logger.info(...)`（1298-1300）⇒ **缺席时零日志**。同一函数里 `pyroMassSource`
  与 `darcyExactIntegrator` 都各有「unset 也照常报出实际生效值」的 INFO
  （§28.3 的可观测性规矩），这个键没有 ⇒ 翻默认必须**补上缺席腿**，否则日志在
  暴露面那 130 条上完全沉默，事后无法判断某条腿跑的是哪套代数。
  ③ 1264-1271 的 INFO（「`darcyExactIntegrator` unset = the algebraic implicit
  drag solve, the archived map」）**属于时间钩子、本轮判负后仍是真话**，勿顺手
  改成 ON 口径——它和 seed 键同姓不同事（§11 的回退裁决）。
- `src/LBM/LBM_ax/_io.py`（solver 两条之一，23 次）：setter 守卫 + 三钩子互斥的
  `ValueError` 文案（715/718 行）里以「默认 OFF = 历史行为」为前提的措辞同批改写。
- **断言的缺省极性**（test 角色 7 个文件；点位最多的三处）=
  `tests/axisym/test_ax_drag_exact_integrator.py` 19、
  `strict/test_guo2009_porous_darcy_range.py` 13、
  `strict/test_guo2009_axis_drag_physical.py` 5。后两条里挂着 P7 / Gate B 那族
  「**off 腿必须仍然是汇**」的双钉（§13 S3）——它们今天按「不设键 = 旧口径」构造
  基底；翻默认后同一个基底变成 ON，**off 与 seed 两腿的角色要显式对调**，否则
  门照样绿而钉的是另一件事（= 本轮 §11.4 记载的「静默换腿」的同族形态）。
  这些是 `slow` 道判据级腿，本轮不跑，只登记为 S6 的改写对象。

⚠ **这条清单会随改动自增**：census 仪器自身与它的门都提及这三个键（本轮加两条腿
就把面从 15/112 抬到 16/114）；文档面自指得更厉害——**本节所在这篇报告自己就是
文档面里点位最多的一条**（47 次），写下「47」这个数的动作就会把它抬高。
**极性层自指得更狠**：本段自己就在写「缺省 OFF / 默认 OFF」这类措辞，所以它同时抬高
本报告的提及数与断言数（上表的 17/47 是**写本段之前**的读数）。
⇒ 引用时把两半的提及数与极性数全部当**下界与定位表**，不要当常数抄；要常数就重新跑仪器。

**本节的门（现 10 项，默认道 10 项 6.8～7.7 s；并入文档半与极性层都是**扩写第 8 腿**而不是
加腿，腿数不变；把下面那两支反向篡改探针落成版本控制常驻时**才**新增第 9 腿
`test_polarity_probe_is_two_sided`；把文档半三条守卫同样落成常驻时新增第 10 腿
`test_surface_probe_covers_doc_half_guards`，见 §11.5.1 的读数链）**，
各钉一个「看着对但数错」的形态：

- `test_archived_readings_bill_only_counts_tracked_legs`：账单 ⊆ class (b)、路径必须
  是 git 口径 posix、每条命中目录的**末级 == 配置名**、`n_files` 在测试里
  **独立重算**（不复用仪器表达式）。它的存在理由 = 本条开发时真踩过一次**前缀差一层**
  （`parts[:k+1]` 把命中截在归档根 `data/benchmark/ax_macro_tga_legs`），于是每条腿都
  报 `n_files = 1000`（整个 `data/benchmark` 的文件数）而**族表看起来完全正常**，
  账单被系统性放大一个量级。修 = `parts[:k+2]`，读数从「130 条 × 1000」回到
  30 条 / 747。**另配活性自检**：若语料/归档布局变动使账单为空，这条门红并写明
  「应删掉本腿与 §13 S5 的读数级账单，而不是留着当装饰」（§13.1 列对齐腿同一纪律）。
  **同日补第二条判据（重复认领）**：逐腿 `n_files` 各自正确、加总仍可能把同一批读数
  文件数两遍——两个同名配置认领同一目录，或一条腿的归档目录嵌套在另一条之内。
  判据 = 目录→腿所有权唯一 **且** 逐腿读数之和 == 目录并集的文件数（并集去重，
  所以嵌套同样会红）。今天 30 条 / 747 通过 = 两半同时为真。
- `test_class_a_archives_bill_separately_from_exposure`（第 8 项，同日补）：把账单按
  `cls` **分账**跑——class (a) 的落盘归档单独成账，且与 class (b) 的文件集、目录集
  都相交为空。钉的是 **S1 的靶子是否还在**（见上推论 3：今天 (a) 侧 = 0 条）。
  今天的**非恒真半** = `cls` 参数真在换账目：若 `archived_readings` 退回恒按 class (b)
  数，`(a) 账 ⊆ class (a)` 立即假（30 条 b 腿 ⊄ 16 条 a 文件）⇒ 红。已用篡改探针实测
  两条判据同时变红，故这不是空集蒙对的绿灯。
- `test_default_text_sites_covers_loader_solver_and_docs`（原名 `..._loader_and_solver`，
  并入文档半后改名）：点位面非空、全局按文件升序、**文件不重复**、
  `total == sum(counts) > 0`、每个点位指向真实文件、**角色与后缀一一对应**
  （`docs` ⇒ `.md`，其余 ⇒ `.py`），且角色集合必须**同时含 loader / solver / test /
  docs**（缺一项 = 翻默认要改写的文案面被低估）。单点加载器守卫 = `loader` 角色里
  `dragSeedCompensation` 出现次数 > 0；若加载器不再提该键 ⇒ 键的读取点已迁移，
  S6 的清单需重新定位而不是沿用本表。文档半的活性守卫 = **`CONTRIBUTING.md` 必须在认领表里**
  （记载面若迁移位置，这条红并写明「本腿与 §13 S6 的文档半同时失去对象，
  应删掉而不是留着当装饰」）。
  三条篡改探针**已落成常驻的第 10 腿**（仪器侧 = `surface_probe()` + `--probe-surface`，
  docs_empty / py_in_docs / no_root_guide = 261→114、272、242 提及，读数表见本节上方）：
  ① 令文档面为空 ⇒ 角色集合缺项红；
  ② 把一个已在代码面里的 `*.py` 塞进文档认领 ⇒ 「同一文件出现两次 = glob 重叠双计」
  **与**角色↔后缀错配**同拍**红；
  ③ 只认 `docs/**` 而不认根指引 ⇒ `CONTRIBUTING.md` 守卫红、而 `docs` 角色仍活（与 ① 可区分）。
  第 10 腿另钉「代码半提及数四 mode 相同」+「跑完还原 `_doc_files`」两条仪器自洽。
  **极性层（同日再加，仍在这条腿里，腿数不变）**：每点位 `0 <= polarity <= total`、
  全局极性 > 0、loader 极性 > 0、docs 存在极性点位、`any(polarity < total)`
  （两层不得塌成一层）。前四条抓「口径死亡」，最后一条抓「口径膨胀」；两支反向探针
  （清空词表 / 词表命中一切）**已落成常驻的第 9 腿**
  `test_polarity_probe_is_two_sided`（= 上面那两条「见上节」的探针从一次性脚本变成
  每轮都跑的门，读数见上表）。

顺带一条排序纪律：`default_text_sites()` 起初按顶层目录（src→tests→scripts）出表，
跨目录不全局有序 ⇒ 门里的 `sorted` 自检直接红。改成末尾全局排序。**仪器输出「看着
对」不构成顺序无关**——清单是要被人逐行抄进改动计划的，字典序是它能被比对的前提。
