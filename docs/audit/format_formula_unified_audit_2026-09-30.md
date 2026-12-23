# 统一公式审计：代码 → 公式 → 审计（三格式全量）

Author: Qoder agent | 日期: | 码树: `a4f2e018`（分支 `refactor/solver-format-unification`，工作树新增三个未跟踪文件 = 本报告 §1 的仪器与门）

方法提出者 = 用户（）：**「根据代码写公式，然后审计公式——看是否足够简洁、
是否满足数值格式与守恒」**。这条判据路线与仓内既有的三条互补且不可互相替代：
`compileall`（语法层）、`ruff F821`（名字层）、位级腿（轨迹层）。三者都看不见
**算式本身是否同一道**，而本仓最贵的缺陷类恰是「同一角色三格式各写一遍」
（09-29 入流面闭合 2D/3D 各一份 + ax 第三套；A1 改名把这条暴露成 21 处记载）。

---

## 0. 判据（审计公式时问的六个问题）

| # | 问题 | 本仓的失效签名 |
|---|---|---|
| Q1 | **同一角色的算式在三个格式里是不是同一道？** | τ/ω 四套、力权重三套、d_lu 口径两套 |
| Q2 | **每步逐格精确守恒的是什么量？**（写出恒等式，不写「守恒」） | 「能量闭合」门实闭 `Σ r·φ`（A2/A10）；物种账读 `S` 而非 `Σg` |
| Q3 | **格式是否成立**（梯形半步/偏移速度/资金钳制/上下风格）？ | A17（`uv` 在 Guo 半步前算）；周期-2 模（ω 钳位） |
| Q4 | **量纲**：每一项是格子量还是物理量？`r` 还是 `r/dx`？ | 面半径 `i` vs `i·dx`（2000×）；κ 的 `1/dx²` |
| Q5 | **可达成性**：判据是否落在格式的能力域内？ | A15（门比解析上限大 10 倍）；plain + 轴向 wall |
| Q6 | **简洁性**：同一道算术有几份抄本？死码/孤儿几处？ | feq 内联 48 处；`geq9_axial_ic` 零调用者 |

**证据等级**（本报告每条判读都标）：
`核` = 本轮我逐行读过该行；`器` = 抽取器 census/diff 输出；`转` = 分组转写、行号经抽查。

---

## 1. 仪器（用户裁定：抽取器 + 人工判读都要）

### 1.1 `scripts/experiments/extract_kernel_formulas.py`（新增，纯 stdlib、零 JIT）

按 `ast` 走 `@ti.kernel`/`@ti.func`，把每条赋值/增强赋值/`if` 门/`return` 落成一行公式，
并按 **ROLE 词表**（20 类）分类。核心是**形状签名**：抹掉变量名与下标、保留有效常数——
`self.w[q]*(1+3*eu)` 与 `r_q*(1+3*alpha)` 同形，`a/6.0` 与 `a/5.0` 异形。
叶子（Name/Attribute/Subscript）一律折成 `<v>` 是有意的取舍：跨格式比对要的是
「同一道算术」，而 `F_comp[k][ip]` 与 `f[q]` 是同一道流送；代价 = 格位算术
（`H1(k)` vs `H1(k+1)`）在本层不可分辨 ⇒ 那一层用 `dump`（逐字表达式）。
⇒ 「跨格式同一角色是否同一道算术」变成可重跑的机读判据，而不是靠人记住 48 处内联。

子命令：`dump`（公式底稿）/ `census`（角色 × 格式矩阵 + 缺位清单）/
`shapes ROLE`（该角色的全部不同算式形状）/ `diff A.py B.py`（两侧交集是否为零）/
`compare dirA dirB`（两棵树的角色覆盖率，合并门用）。

门：`tests/misc/test_extract_kernel_formulas.py`（**11 passed，默认道**，5.5 s）。
双向篡改探针都在：摘掉 `equilibrium` 规则 ⇒ 该角色归零（口径死亡可见）；
词表命中一切 ⇒ 塌成一桶（口径膨胀可区分）。覆盖率腿要求 `DEFAULT_FILES`
全部存在——内核搬家会让仪器**静默少扫一个文件**而照出一张完整的表。

**本仪器自己交了一条学费（写进来因为它正是本报告的方法论）**：第一版 `diff` 的
「算式形状零交集」标记**恒不触发**（把角色名拿去和形状集合做成员测试 ⇒ 永远 False），
输出永远报「零交集角色数 = 0」，看着是一张干净的表而实际什么都没判。是合成对双向门
（同形对照腿 + 异形判罚腿）把它抓出来的。⇒ 规矩推广到仪器本身：
**任何「比对类」判据都要有一条「故意让它该红」的腿**。

### 1.2 census 读数（本树，`器`）

```
ROLE                                   LBM2D      LBM3D      LBM_ax      common
acceleration-drag                         21        23        106          0
axis-closure                              13         1         1          0
boundary-closure                         607       580       250         22
collision-bgk                            294       182        99          0
collision-mrt                            156       153       113          0
diffusivity-model                          0         0        43         17
equilibrium                               62        64        26         12
face-exchange-accounting                   0         0        61          0
force-injection-weight                      4         4         5          0
macro-recovery                           281       343       173          0
source                                    15        37       145          0
source-injection-chemistry                46        64       170        213
source-injection-exchange                  0         0        20          3
source-injection-radiation                  0         0         4          5
storage-convention                          0         0        31          0
streaming                                124        97       106          0
subcycle                                    0         0        34          0
trange-normalization                        0         0         2          2
unclassified                             850       646       388        183
```

**本表是两次仪器修正之后的复测读数**（首版在树上直接少算：2D streaming 110→**124**、
3D 79→**97**、两侧 boundary-closure 各 +10，全部漏进 `unclassified`）：
`ti.static(self.f_comp[LR[q]])[ip] = fq` 这种仓内常见流送形态的目标名解析为空——
`ti.static` 是 **Attribute** 而不是 Name，第一版只认 `Name('static')`。
⇒ 规矩：**「某格式该角色行数少/为 0」在复核仪器解析力之前不构成缺位证据**。
第二条修正 = `compare`/`diff` 把 `unclassified` 桶排除（否则一侧多一条未分类行
就被报成「角色缺位」= 假信号）。两条各有一腿：
`test_target_names_unwrap_ti_static_writes`、`test_compare_ignores_the_unclassified_bucket`
（门现 **13 项**，默认道）。

读这张表要先读它的**失明**（§4.4），否则会把「0」当「不存在」：
2D/3D 的换热/辐射/扩散率代码住在 `common/_thermal_base.py` 与融合宏量核里，
写的是同一个 `*_dS` 累加器 ⇒ 按目标名分不出源项三兄弟，全落进化学区间。
**这条失明本身是判读**：源项没有各自的函数名 = 事后能量账必须扣分母才能闭合
（§29 的焓伴生项「写进同一个 `TF_dS` 且无 TS 对手」= 同一结构的后果）。

### 1.3 `scripts/experiments/lbm3d_double_drag_probe.py`（新增，判决台）

跑前把预测写进 docstring（仓规），跑后只追加读数。见 §6 F-1。

**运行纪律（本轮两次踩坑换来）**：给多个模式名时**自动一腿一子进程**——
5 腿同进程连开 5 个 3D 求解器撞 `MemoryError: bad allocation`（AGENTS 早已记载
「每腿一个子进程：同进程建多个求解器会涨内存且崩溃即丢缓冲输出」）；
子进程输出捕获必须显式 `encoding="utf-8"`（Windows `text=True` 缺省 gbk）；
本机实测内存 96 % 占用时，JIT 腿会被整棵进程树杀掉且**不写 EXIT 行**——
「日志停在表头之后」= 被杀，不是判据失败。判据腿请排到有余量时串行跑，
必要时 `TI_ADV_OPT=0` 压 LLVM 峰值。

---

## 2. 统一公式表（角色 × 格式）

符号：`H`=存储的种群，`e_k/w_k`=格子速度/权重，`cs²`=1/3（D2Q9/D2Q5）或 1/4（D3Q7），
`ν`=lattice 粘度，`ρ`=格子密度，`r_i=(i+½)dx`（米），`r_lu=r_i/dx`，`β=ε·ν·K`。

### 2.1 ROLE: storage-convention —— 同一步在存什么？

| 格式 | H 的含义 | r 因子 | 证据 |
|---|---|---|---|
| 2D AB/AA/ET | `f_comp[q]` = 纯 f | 无 | `核` `LBM2D/_core.py:687-703` |
| 3D AB/AA | `f_comp`(碰撞后/流送前) + `F_comp`(流送后) | 无 | `核` `LBM3D/_core.py:227-230` |
| ax **strict** | `G = r_米 · f`（体积式） | **米制 r** | `核` `_flow.py:76,373` |
| ax **plain** | 纯 f（同一数组名 `G_comp`） | 只用 `r/dx` | `转` `_flow.py:1242,1266` |
| ax SLBM | **无分布函数**（只有 `rho,v,u_slbm`），且 `_slbm.py` 内**不含任何 r/dx** | 无 | `转` `_slbm.py:62-63` |
| 2D/3D SLBM | 同上，纯 Cartesian | 无 | `核` `LBM2D/_flow.py:1357-1385` |

⇒ **同一个数组名 `G_comp` 在 strict 装 `r·f`、在 plain 装 `f`**；这是
「旧 legacy checkpoint 可被 strict 无警告 import」病根的同族（已按 metadata
`flow_format` 标签收口）。ax SLBM 的模块 docstring 声称有 `r_nb/r_local` 重标，
代码里没有 ⇒ 见 A29。

### 2.2 ROLE: equilibrium —— 一份二阶展开，四份抄本

统一式（所有格式共享的部分，`器`）：

```
F_eq_k = w_k · ρ · [ 1 + 3(e·u)/cs²-normalized + (4.5(e·u)² − 1.5 u·u) · scale ]
scale  = min(1/max(ε,EPS), 1e6)   ← 只乘二阶组，不乘一阶组
```

差异全部在**喂进去的速度**和**乘不乘 r**：

| 格式 | 平衡态吃的 u | 额外 r/ε | 证据 |
|---|---|---|---|
| 2D AB-BGK / AA / ET | `u* = u + F/2`（guo_shift） | scale(ε) | `核` `_flow.py:318-350,895` |
| 2D AB-MRT / AA-MRT | 物理 u（不偏移） | scale，但 **AB-MRT 传 eps=1.0**、AA/ET-MRT 传真实 ε | `转` `_flow.py:447-449,993` ⇒ A27 |
| 3D AB-BGK | `u*` | scale | `核` `_collision.py:99-127` |
| 3D AB/AA-MRT | 物理 u，矩空间源 | scale | `核` `_collision.py:178-265` |
| 3D SLBM | `u*` | scale | `核` `_slbm.py:139-152` |
| ax strict | **重构后的物理速度** `u_r=(u0_r+½a_r+1/(6r_lu))·r_lu/(r_lu+τ/3)` | `Geq = r·w·ρ·[…]` | `核` `_flow.py:76,383` |
| ax plain | `u_s = u + ½F/ρ` | 纯 f，无 r | `转` `_flow.py:1285-1290` |

⇒ 同一角色**七种 u 口径**。Q3 的判据是：源项的梯形权重 `(1−ω/2)` 只在
**平衡态吃偏移速度**时才是精确注入 F 的那一半；ax strict 用「重构速度 + 1/(6r_lu) 种子项」
这条第三口径，是 A22 的机理本体（已 derived 结案）。

### 2.3 ROLE: relaxation-rate —— 一个 `visco` 符号，四套 ω

| 格式 | ω / 率 | 上限 | 证据 |
|---|---|---|---|
| 2D BGK | `1/(3ν+0.5)` | 1.8 | `核` `_flow.py:321-325` |
| 2D MRT | `s_mrt[7]`（setup 期烤死，`set_viscosity` 才同步） | 1.8 | `核` `_evolution.py:92-103` |
| 3D BGK | `1/(3ν+0.5)` | 1.8 | `核` `_collision.py:99` |
| 3D SLBM | `w_pull = min(5.98ν, 0.95)`（不是 1/τ！） | — | `核` `_flow.py:1356` |
| ax strict BGK | `1/(3ν/ρ + 0.5)`（**分母带 ρ**） | 无 | `核` `_flow.py:480-483` |
| ax strict MRT | `s7=s8=min(1/(3ν+0.5),1.8)`（**不带 ρ**） | 1.8 | `核` `_io.py:324-327` |
| ax plain | `1/(3ν+0.5)` | 无 | `转` `_flow.py:1255` |
| ax SLBM | `1/max(3ν/ρ+0.5, 1.05)` | τ 下限 | `转` `_slbm.py:71` |

三条独立后果（都是 Q1 型失效）：
1. **同粘度不同格式不同有效粘度**：ax strict 的 ω 随 ρ 走、MRT 率集不随 ρ 走 ⇒
   同一算例 BGK↔MRT 的 ν_eff 差 `(ρ−1)·∂ω/∂ρ` 一阶；ρ=1.04 时 ω 差约 0.9 %。
2. **扩散率下限三个值**（同一角色三个常数，`核`）：
   2D 全标量 τ≥1/1.95 ⇒ `D_floor=0.0042735`；ax 物种 ω≤1.95 ⇒ 同值；
   **3D 物种 ω≤1.8 ⇒ `D_floor=(1/1.8−0.5)/4 = 0.013889`**（D3Q7 的 4 而非 3）。
   且 3D/ax 的 **TF/TS 无上限**、物种有 ⇒ `D→0` 时两族不同带（仓内已记「未立案」，本轮立案 = A26）。
3. **3D SLBM 的 ω 语义不是 1/τ** ⇒ IBM W 的 SLBM 分支（§6 F-2）抄的就是这套之外的公式。

### 2.4 ROLE: force-injection-weight —— 净动量注入的代数（Q3 主战场）

设源项权重 `m`、平衡态是否偏移 `σ∈{0,1}`。每步净动量注入：

```
σ=1 (feq 吃 u+F/2):  Δ(ρu) = ω·(ρF/2)·(1) + m·F  →  m=(1−ω/2) 时 = ρF 精确（教科书 Guo）
σ=0 (feq 吃 u):       Δ(ρu) = m·F                →  m=1 才等于 F
```

| 格式 | σ | m | 净注入 | 证据 |
|---|---|---|---|---|
| 2D AB-BGK / AA / ET | 1 | `1−ω/2` | **F** | `核` `_flow.py:340-356` |
| 2D AB-MRT | 0 | **1.0**（矩空间守恒模 margin=1） | **F** | `核` `_flow.py:450-455` |
| 2D SLBM-BGK | 0 | **1.0**（无偏移！） | **F** | `核` `_flow.py:1398-1400` |
| 2D SLBM-MRT | 0 | `1.0`（否则 `1−0.5·s_mrt[7]`） | F | `核` `_flow.py:1481-1483` |
| 3D AB/AA BGK | 1 | `1−ω/2` | F | `核` `_collision.py:101-127` |
| 3D AB/AA MRT | 0 | 矩空间逐模 `(1−s_i/2)`，守恒模=1 | F | `核` `_collision.py:248-265` |
| **3D SLBM** | 1 | `1−ω/2`，**再做质量归一 `×ρ_local/ρ_new`** | **(1−ω/2)F·scale** | `核` `_slbm.py:139-157` |
| ax strict | 1（重构速度） | `1−ω/2` | F | `核` `_flow.py:507` |
| ax plain | 1（`u_s=u+½F/ρ`） | `1−0.5/τ` | F | `转` `_flow.py:1198-1211` |
| **ax SLBM** | 0 | `1−0.5/max(3ν+0.5,1.05)`，opt-in 可置 1.0 | **亏 (1−ω/2)** | `转` `_slbm.py:116-118` |

⇒ 两处不对称：**3D SLBM 的归一化把力打了折**（`_slbm.py:153-157` 逐字：
`scale = rho_local/max(rho_new,EPS)`，`rho_new = rho_local`，`rho_u_new *= scale`），
**ax SLBM 需要 `bodyForceFullWeight` 才不亏**。二者都是「格式不成立但能跑」的签名。
**再加一条同角色的互补写法**：2D 的 SLBM 用「不偏移 + 权重 1.0」，3D 的 SLBM 用
「偏移 `u+F/2` + 权重 `(1−ω/2)`」⇒ 两格式的「SLBM Guo」各取教科书的一半，
名字相同、代数不同（`核` `_flow.py:1391-1400` vs `_slbm.py:141-142`）。
IBM 的 W 约定（`common/_ibm.py`）必须与本表**逐行同构**——它不同构 ⇒ F-2。

### 2.5 ROLE: streaming 与回绕谓词

```
2D/3D AB:  F_comp[k][i+e] = post_k，OOB: 该面 periodic ⇒ wrap，否则弹回 LR[k]@i
2D/3D AA:  单缓冲，偶相位写 LR[q]@i+e / 奇相位就地；OOB: periodic ⇒ wrap，否则 **DROP**
ax strict: 纯位移，**z 回绕无条件**（`nj±nz`），非周期面靠 apply_flow_BC/ZH 覆写 3 个入流槽
ax plain:  纯位移，z 回绕无条件；定向面在 `_evolution.py:313-320` **显式拒绝**
ax 标量:   纯位移 + 逐链接面通量记账（唯一行为；mode 动物园已删）
```

**`核` 的两条**（`_evolution.py` 3D/2D 与 ax `_flow.py:1304-1307,518-555`）：
- AA/ET 的 OOB 是 **DROP**（丢出域），AB 是弹回 ⇒ 同一 BC 在两格式下通量语义不同；
  2D 的 AA+非周期 x 面 = 已记载的 NaN/棋盘（`test_lbm2d_nebb_aa` xfail）。
- **ax plain 的 z 回绕无条件 + 只拒「定向面」** ⇒ 把 z 面写成 `wall` 时**静默当周期面**，
  Q5 违反（未支持配置应当显式拒绝，与 09-26 hygiene「未知值 → raise」同规矩）⇒ A28。

### 2.6 ROLE: face-exchange-accounting（只有 ax 有，`器` census=61 / 2D=0 / 3D=0）

ax 标量的逐链接闭合（`tests/docs/experiments/ax_flux_closure_units_fix.md` 推导，
本轮只复核算式落点，`核`）：

```
F_des(i±½) = −d_lu · r_face · (φ_i − φ_nb) + u_face · r_face · φ_face        （TS 无对流项）
r_face = i·dx   ← 米，不是索引
δ_i = F_des − (H1c_nb − H3)；  q3 −= δ ，q0 += δ ；资金钳制 −H0 ≤ δ ≤ H3
```
两半判读：
- 均匀场 ⇒ `F_des` 的对流项非零 ⇒ 靠 `γ` 望远镜相消，`Σδ=0` 精确（`器`：该角色只在 ax 有）。
- **融合记账用邻居 τ 折出的 `d_lu`，子步两遍核用自己的 `τ_i`** ⇒ 同一角色两套算术
  （`转` `_flow.py:2390-2391` vs `:2574-2579`）⇒ A30 的一半。
- 子步腿**不带**碰撞侧的 `(1−ω/2)·w5·Y·(e_z·∂_z ρ)` 质量分数修正（`转`）⇒ A30 另一半。

2D/3D 没有面通量记账：它们的标量扩散就是 D2Q5/D3Q7 裸输运，
在笛卡尔坐标下算子即正确（无 `1/r` 病灶）⇒ **不是缺位缺陷**，
但 2D/3D 的多孔 `mass_fraction_porous` 走的是 `R=ε·ρ_g` 容量口径，
其面闭合仍欠（台账 A8/A9 家族，见 §5.3）。

### 2.7 ROLE: macro-recovery —— 「精确守恒什么」的答案表（Q2）

| 格式 | ρ | 动量 | 每步逐格精确守恒量 | 证据 |
|---|---|---|---|---|
| 2D AB | `ΣF` | `ΣeF`（无额外半力） | `Σ_q f_q`（碰撞后=流送后，仅 drho/rect 例外） | `核` |
| 3D AB | `max(ΣF,tol=1e-8)` | `ΣeF`，IDEAL 才 `/ρ` | 同上 + `limit_velocity(0.3)` | `核` `:1710-1737` |
| 3D AA | `max(ρ,tol)` | `Σef`，**碰撞吃 `v_collide`（未整除、未限幅、未覆写）** | 分布和；`Σe f` 与落盘 v 不同源 | `核` `:441` ⇒ A25 |
| ax strict | `max(ΣH/r, EPS)` | `ΣeH/(rρ)` **+ `1/(6r_lu)` 种子 + `r_lu/(r_lu+τ/3)`** | `Σ_k H_k = r·ρ` 精确 | `核` |
| ax plain | `max(Σf,EPS)` | `Σef/ρ + ½a_ext`（几何项按设计丢） | `Σ_q f_q` | `转` |
| 标量 ax | `ΣH/r`（轴行同式） | — | `Σ_i H_i` 望远镜精确（§2.6） | `核` |
| 标量 2D/3D | `phi=ΣG`；`S=phi/ρ`（mf 形式）或 `phi/R`（porous） | — | **`Σ_q g_q`**，不是 `S`（A11 的读数纪律） | `核` |

三条必须写死的读数口径（都是 Q2 型）：
1. `S` 是被混合物总量除过的归一化量 ⇒ **守恒账只能读分布层 `Σ_q g_q`/`raw_S`**（仓规沿用）。
2. 3D AA 的碰撞速度与落盘速度**不同源**（`v_collide` 在整除/限幅/BC 覆写之前捕获，`:441` 有注释）⇒
   任何「AA 的 v 读数」与「AA 的动力学」不是一回事 ⇒ A25。
3. ax strict 每步用**两个 τ**：重构/阻力吃 `τ_guess`（来自上一步落盘 ρ），ω 吃 `3ν/ρ_new` ⇒
   同角色两值 ⇒ A24。

### 2.8 ROLE: boundary-closure —— 五套壁面闭合的算式族

```
2D/3D NEE(1 阶): f_q|b = feq(ρ_b,u_b) + [f_q|nb − feq(ρ_nb,u_nb)]
2D NEE(2 阶, 仅 AB-BGK, 默认 ON): fneq_w = 2·fneq₁ − fneq₂
2D/3D NEBB:      f_miss = f_opp ∓ ⅔ρu ；对角 ±½ρw + ⅙ρu ；ρ = (Σ₀+2Σ_opp)/(1∓u)
ax NEES:         stamp_q = Geq(ρ,u_w,r_w,ε) + (1−ω)·neq_q + (1−ω/2)·S_q(r_w,u_w)
                 neq_q = δ(H_q−Geq_q(u_iw,r_iw)) + (1−δ)(H'_q−Geq'_q),  δ=½
ax ZH 开口面:    只重建 3 个入流槽，(⅔,⅙,⅙) 由三条精确矩约束；出口 D = rrho·u0r − (H1−H3)
```

三条不对称（`核`/`转`）：
- 2D 的二阶 NEE 修复**门控在 `collision==BGK`**（`_boundary.py:407-410`）⇒
  AA/ET/AB-MRT 的壁面永远一阶，那条 −1.14 %→−0.28 % 的幅值级修复**只在一格式生效**（A27）。
- 3D 的 inlet：AB 走 19 方向 NEE，**AA 走 ES（全格平衡态）** ⇒ 同 BC 同角色不同阶。
- 3D 的 **AA** 对 REG/BOUZIDI **静默回落 NEE_AA**（`_evolution.py:567-572` + 一次性 warning）
  —— 09-26 hygiene 红线要求未知值 raise，这是已知的「键写了不生效」口。
  **AB 不回落**，其中 BOUZIDI 更糟：调用点与 helper **arity 不匹配**（13 参 vs 16 传），
  首次 trace 即失败 ⇒ 上面代码块里的 Bouzidi 式属 **`[未编译验证]`**（只有读码证据，从没跑过），
  见 F-15/A36。

---

## 3. 守恒判据表（把 Q2 的答案集中一张）

| 不变量 | 2D | 3D | ax | 备注 |
|---|---|---|---|---|
| 流场质量 `Σf`/`ΣH/r` | 精确 | 精确 | 精确 | 例外：rectification/`drho` |
| 流场动量（每步净注入 = F） | 精确 | AB/AA 精确；**SLBM 亏 (1−ω/2)·归一** | strict/plain 精确；**SLBM 亏** | §2.4 |
| 标量输运不变量 | `Σ_q g_q` | `Σ_q g_q`（`raw_S`） | `Σ r·φ`（**不是能量**） | A2 |
| 能量（`Σ ρc_p T dV`） | — | A16/A11 型泄漏 | A2：`Σ(r·T)` ≠ `Σ(ρc·T)` | 焓腿 xfail 挂账 |
| 逐链接交换 | n/a | n/a | **望远镜精确**（构造性） | §2.6 |
| 气相质量源 `drho` | BGK 各向同性；**MRT 走 meq ⇒ 带动量**；SLBM 仅 IDEAL 分支 | AB-BGK/AA 显式 `ρ+=drho`；**MRT 靠矩恢复**；**SLBM 读进来又被 `ρ_new=ρ_local` 归一丢掉**（`_slbm.py:153-155`，`核`） | strict post-stream `+r·drho·w9`（Δρ=drho 精确）；plain `+drho·w9`（无 r、无 T 标定）；SLBM 仅 IDEAL | 同一角色 **6 份实现** ⇒ A25 |
| 步初/步尾 vintages | AB 读 `f_comp`(NEE 前)、`sync` 在步尾 | 3D 的标量宏量用「NEE 前 ρ/v」⇒ 驱动通道下 `|ρY−Σg|` 开口面 5e-2 | ax 标量宏量读 post-stream/post-substep 的 G buffer | 已登记量级 |

---

## 4. 简洁性审计（Q6：几份抄本 / 死码 / 冗余）

1. **`feq` 的 48 份内联抄本（2D）**：`_flow.py`×14、`_collision.py`×4、`_bchandler.py`×30
   （`器` census equilibrium=62），只有 IC 播种走 `common/_eq.py`。3D 相反：
   共享 `_eq.py` + AB 融合核内联 + `_bchandler._feq19_inline`（**无 scale、无 EOS 分支**）三份并存。
   ⇒ 改二阶系数要改 48 处；且 `_eq.py` 的 f32 返回签名截断（A18）只落在其中一份路径上。
2. **孤儿**（`核`，grep 计数含定义行以外）：`geq9_axial_ic` **0 个调用者**、`geq9_axial` 1 个；
   `TAU_MIN` 在 ax `_flow.py:11` 被 import 但内核不用；`OMEGA_SCALAR_MAX/TAU_SCALAR_MIN` 同类。
3. **同角色两遍**：ax strict 的 `_geq` 在碰撞侧传 ε、在 `_source` 侧传 `1.0`
   （已定量结案 ≤0.05 %，记「已知不自洽、不动」）；`1/(6r_lu)` 有 `r_lu` 式与 `dx/(6r_field)` 式两种写法（等价，但两种写法）。
4. **抽取器的失明 = 一条结构判读**：换热/辐射/化学在 2D/3D 共写 `*_dS` 一个累加器，
   无各自函数名 ⇒ census 上 2D/3D 的 `source-injection-exchange/radiation` 恒 0。
   **修法不是给仪器加规则，而是给源项各自的贡献开独立字段**（否则每次事后能量账
   都要靠「扣解析预测」的门来分家，正是 §29/A17 的写法负担）。⇒ A31（登记）。

---

## 5. 量纲审计（Q4）

### 5.1 `basic.units: si` 的覆盖面（`核`/`器`）
换算只接了四个点：inlet velocity、`outlet_convective.uconv`、IC velocity、`bodyForce`
（`_config_loader.py:509-516` + `app.py:107-146,773`）。**未接**：`flowrate`（任何格式都不换，
消费端还按 LU 除 `ny*nz`）、`rho` BC/IC、`vdw:{a,b}`、化学 `fixedValue` 浓度。
⇒ 写 `units: si` 给人「全部键都是 SI」的错觉，属可执行的误导 ⇒ A32（登记）。

### 5.2 渗透率两条入口（`核`）
`initialCondition.solid.darcy` 走 setter ⇒ `coefDarcy·dx²`；
`porousMedia.darcy` 直写 ⇒ **原样 LU 不乘 dx²**（`_config_loader.py:747-756`）。
同一物理量两种量纲入口，DX=1e-3 时差 **1e6 倍** ⇒ A33（登记，修法 = 单一路径 + 键级校验）。

### 5.3 molemass：同一个 yaml 键跨格式差 **1000 倍**（`核`，本轮最干净的量纲发现）

```
loader 单点调用:   lb.set_specie(name, False, mmass)        _config_loader.py:1577
2D/3D:  set_specie → add_species → Specie(Mmass) → molemass = Mmass/1000   _specie_base.py:229
ax    :  set_specie → species_objs.append(... molemass=molemass)  ← 不除   _io.py:2026
```
后果（ax 内消费点）：`h_unit = enthalpy/molemass`（`_chemical.py:117,140,273,284`）⇒ J/mol→J/kg
的换算差 10³；`ds = kr·coef·dt·molemass` 类记账同向。
**当前暴露 = 0**：全仓 167 条配置的反应全是 `unit/kinetics: mass-based` + 显式 `deltaH`（J/kg），
`mole-based` = **0 条** ⇒ 数值上今天不咬人，但**任何 mole-based 反应从 2D/3D 迁到 ax 即 1000×**，
且 `_shared_io.add_species` 的报错文案写着「must be > 0 **kg/mol**」而实现按 g/mol 除 1000 ⇒
文案与口径互相打脸。⇒ **A34（登记）**。

### 5.4 扩散率下限：三个不同「同 D 不同带」（`核`，见 §2.3）
`D_floor`：2D 0.0042735 / ax 物种 0.0042735 / 3D 物种 **0.013889**；3D 与 ax 的 TF/TS 无上限。
⇒ 跨格式比扩散率时必须先问「有没有撞地板」。⇒ **A26**。

### 5.5 Stefan-Boltzmann 常数三份（`核`）
`util/constant.py:22 = 5.670374419e-8`（2D/3D 的 `_thermal_base`、`LBM2D/_thermal` 用它）；
`LBM3D/_thermal.py:53` 类内遮蔽 `SIGMA = 5.67e-8`；ax `_flow.py:1972,3177` **硬编码 5.67e-8**。
相对差 **6.6e-6** ⇒ 无物理后果，但「同一常数三份」正是 Q6 ⇒ A35（ hygiene，随触碰随改）。

### 5.6 Trange 归一化与钳位分布（`核`，本轮精确计数）
`ti.min(ti.max(0, Σg), 1)` 式钳位：**2D 2 处 / 3D 12 处 / ax 0 处**（与 AGENTS 旧记
「2D `_step_sources.py` + 3D `_evolution.py` ~14 sites」同向，计数按模式精确化）。
ax 早在 09-22 判为「线性映射不是物理限制」⇒ 无 floor/ceiling；2D/3D 仍在钳 ⇒
跨格式比温度必须先问「这条腿碰过栏杆没有」。沿用既有裁定：**移出 2D/3D 钳位属
行为变更，需专项 + 重归档，不在本轮**。

---

## 6. 缺陷清单与台账续号

> 状态含义：**登记** = 已核机理未动码；**可直改** = 行为对本树归档腿惰性；
> **需验收** = 改动会使归档数字移动。

### F-1 = 3D 多孔阻力**双重计数**（2D 的裁定从未移植到 3D）— `核`
机理：3D 同时有两条拖曳通道——碰撞的 Guo 力 `darcy_force`（`_evolution.py:2197-2232`）
**和** 宏观恢复整除 `v /= 1+ε ν Dc/2`（`_ab_macro_flow_sparse:1713-1732`；AA 同款 `:442-458`）。
2D 已删后者（`LBM2D/_flow.py:538-551` 逐字记载「实测 AB/NEBB −45 %」）。
**可见性条件 = 边界模型**：`sync_macro_from_f`（无整除）只在 NEE/REGULARIZED 被调用
（`:1134-1141`）⇒ NEE 腿整除被覆写 = 隐形；**NEBB/BOUZIDI/ES 腿整除存活 = 入账**。
代数（`_run_porous` 同夹具，β=ε ν K=0.1）：整除反馈进状态时定态
`v = (v+F−βv)/(1+β/2)` ⇒ **u = F/(1.5β)** ⇒ 幅值 **−33.3 %**，与 β 无关。
判决台：`scripts/experiments/lbm3d_double_drag_probe.py`（预测已写进 docstring）。
**预登记判据**（跑后只追加读数，不改口）：

```
夹具 NX,NY,NZ=12,8,8 · 全周期面 · ε=0.5 · K=2.0 · ν_lu=0.1 · F_x=1e-4 · 3000 步 · AB+BGK
beta = 0.1
单通道预言     u = F/β    = 1.000000e-03
双重计数预言  u = F/1.5β = 6.666667e-04   ⇒ 预测 ratio = 0.6667
NEE / REGULARIZED 腿 ⇒ 应落在 1.0e-3 档（sync 覆写 = 缺陷隐形）
NEBB / BOUZIDI / ES 腿 ⇒ 应落在 6.67e-4 档（整除入账 = 缺陷显形）
```

**读数状态 = 探针在跑，尚未回**（ 本轮：5 腿 × 3D 融合核冷 JIT；
`_tmp/double_drag_probe.log`）。**未跑完之前本条不得称「已实测」**——
上面的代数与可见性条件是 `核`（逐行读过），只有那三个 ratio 数字是待填项。
补记位置 = 本节末尾，追加而不改写。

#### 补记（同日，探针回读；不改写上面的预登记预测）

一腿一进程（同进程跑 3 个求解器撞 `MemoryError: bad allocation` = 本仓已记载的环境级，
不是判据失败）。夹具与上面的预登记完全一致。

| 边界模型 | 实测 `⟨u_x⟩` | ÷ 单通道 F/β | ÷ 双重 F/1.5β | 判决 |
|---|---|---|---|---|
| NEE（缺省） | 9.9537e-4 | **0.9954** | 1.4931 | 落在单通道档 ⇒ **缺陷被 `sync_macro_from_f` 覆写 = 隐形** ✓ 预测中 |
| REGULARIZED | 9.1585e-4 | **0.9158** | 1.3738 | 同上（该腿也调 sync；−8 % 属 REG 边界处理本身的量级，非双重计数档）✓ 预测中 |
| ES | 6.4206e-4 | **0.6421** | **0.9631** | **落在双重档**（距 F/1.5β 仅 3.7 %）⇒ **缺陷显形并定量** ✓ 预测中 |
| NEBB | **未跑成**：单进程涨到 **2.24 GB**、25 分钟无读数 ⇒ 为腾出内存主动停掉 | — | — | 判据不依赖它（ES 腿已给出决定性比值）。诚实记载 = 这一档只有**代数 + 可见性机理**（`核`，`sync` 不调用）而没有实测；ES 已代测同一机理 |
| BOUZIDI | **编译不过** ⇒ 见 F-15 | — | — | **该腿作废**（不是判据失败，是这条路径本身死路） |

**`ratio ES/NEE = 0.6421/0.9954 = 0.645` 对预登记的 0.6667 差 3.3 %** ⇒ A23 由「读码推断」升为
**实测成立**：同一夹具、同一算例，只换边界模型，动量移除就从 1×β 变 1.5×β。
缺省 NEE 那条**幅值级** Darcy 门（`rel<5 %`，`test_lbm3d_vv_ladder.py`）对此结构性失明——
它验的正是被 sync 覆写掉的那个量。
**「NEBB/BOUZIDI/ES 都该落双重档」这一半里 ES 已回并命中；Bouzidi 不是反例而是另一条缺陷**
—— 3D AB 的 Bouzidi 路径在本树**根本编译不过**（arity 不匹配，见 F-15/A36），
所以它从来没有承载过任何判据；NEBB 腿重跑中。**未回之前不得称三腿全中**。
**为什么既有门看不见**：`tests/flow/test_lbm3d_vv_ladder.py::TestPorousDarcyAmplitude3D`
用全周期面 + **缺省 NEE**（`_core.py:147`）⇒ rel<5 % 恒绿，且这是「幅值级」的门——
它验的正是这条被 sync 覆写的量。oracle 类型 (a) 解析 + (d) 格式互等。
修法 = 删 `_ab_macro_flow_sparse` 与 AA 的整除块（保留 DARCY_HIGH 的注释理由），
门 = vv_ladder 加 `bc_model ∈ {NEBB, ES}` 双腿（同夹具两腿必须同值，否则红）。
状态 = **需验收**（NEBB/BOUZIDI/ES 的 3D 归档腿会移动；NEE/REG 位级惰性——需双树 A/B 实证）。
台账 = **A23**。

### F-2 = IBM 力权重 W 的 SLBM 分支按 **ax** 的核内约定写，而 IBM 只在 **2D** 活着 — `核`
`common/_ibm.py:174-179`：先判 SLBM ⇒ `W = 1−0.5/max(3ν+0.5,1.05)`，**不看 `guo_shift`**；
2D 的 SLBM 核在缺省 `guo_shift=True` 下权重 = **1.0**（`_flow.py:1398-1400` BGK、
`:1481-1483` MRT）。⇒ 标记力被预除 1/W ≈ **1.91×**（ν=1/6 时 W=0.5238），
滑移过修正 + 水动力反力读数同倍偏小。`guo_shift=False` 逃生舱也对不上：
2D SLBM-BGK 用 `1−0.5·w_pull`（`w_pull=min(5.98ν,0.95)`）、SLBM-MRT 用 `1−0.5·s_mrt[7]`，
两个都不是 τ-floor 式 ⇒ **三种 ω 源全不匹配**。
AGENTS 的 W 表把 τ-floor 式记为「SLBM：核内 guo_margin」——那是 **ax** 的核，
共享 mixin 把它当成三格式通用 ⇒ 记载与代码各对一半。
覆盖缺口：`tests/flow/test_ibm_cylinder_guard.py::test_force_weight_matches_kernel_convention`
只在 **AB** 上断言（`:38,87` 钉 `streaming_model=AB`）⇒ SLBM 腿为零。
这与 8b2f0fb4 事故**同一机理**（翻默认时 IBM 通道未跟随），只是这次不 NaN 而是静默偏 1.9×。
**已修（ 本轮，用户裁定 = 只动这一条，行为惰性）**：`common/_ibm.py` 新增
`_slbm_kernel_weight`，SLBM 分支改走它，并按格式分派——
2D（有 `guo_shift`）⇒ `guo_shift=True` 给 **1.0**、否则按碰撞模型取
**该核自己的 ω 源**（BGK=`w_pull`、MRT=`s_mrt[7]`）；ax（无 `guo_shift`）⇒
保留 `_force_full_weight` opt-in 与 τ-floor 式。判定的**顺序**改为「先格式再 streaming」，
文档同时写明 ax 那条今天不可达（`_has_ibm` 恒 False）而非 unused。
门两半（缺一即自证）：
- `tests/flow/test_ibm_cylinder_guard.py::TestSlbmForceWeightTable`（**7 passed，快道，零步进**）——
  表值对四组合 + AB 对照 + ax stub 两档 + 一条「不许与 ax 梯形分不开」的判别腿。
- `tests/flow/test_force_momentum_gold.py::test_slbm_measured_weight_equals_ibm_table`
  （slow）——**实测**核内注入权重（周期均匀体力下 `u(t)=W·g·t` 的斜率/g）与同一求解器的
  表值对比，两半都必须成立；缺省档另加活性自检「与旧 τ-floor 差 > 0.3」。
⇒ 规矩延续：**「拿公式对公式」的门不算门**，W 这类约定必须有一侧来自实测。
状态 = **已修**（今天 0 配置 / 0 测试走 SLBM+IBM ⇒ 归档数字零移动）。惰性的证据是**枚举**而非假设：`grep -rln "_kernel_force_weight|guo_factor|_force_weight"`
的全部 IBM 入口 = `test_ibm_cylinder.py:63` / `test_ibm_stokes.py:61` /
`test_ibm_smoke.py:15` / `test_ibm_cylinder_guard.py`（+ `eos_vdw*` 与本改无关），
**四处全 `STREAMING_MODEL.AB`**；`configs/` 内 `ibm` 键命中 0 条 ⇒ 没有任何腿消费过这条分支。
台账 = **A24**。

#### 实测读数（同日补记，`test_slbm_measured_weight_equals_ibm_table`）

金标准 = 完全周期 + 均匀体力，`slope/g` 即核每步真正打进动量的权重：

| 档 | 核内算式（`_flow.py:1398-1400`） | **实测 slope/g** | 修复前 W 表 | 修复后 W 表 |
|---|---|---|---|---|
| `guo_shift=True`（缺省） | 1.0 | **0.99944** | 0.5238 ❌ | **1.0** ✓ |
| `guo_shift=False`（逃生舱） | `1−0.5·w_pull`，w_pull=min(5.98ν,0.95)=0.299 | **0.85003** | 0.5238 ❌ | **0.8505** ✓ |

两腿各一进程、`-m slow` ⇒ **6 passed**（2 新 + 4 既有回归），`13 passed` 抽取器门，
`9 passed` IBM guard 默认道。⇒ 修复方向与「镜像的 ω 源」都被实测确认，不是公式对公式。

**夹具教训（第三条自己踩的，见 §7）**：第一次跑这两腿时**两档都给 1.0000**，
一度读成「SLBM 不吃 `guo_shift` 旗标」。真相是腿漏了 `s.slbm.init_slbm`——
SLBM 的核读 `_slbm_nu`，该场**只由 `init_slbm` 从 `visco` 同步**；漏掉 ⇒ `_slbm_nu=0`
⇒ `w_pull=0` ⇒ 逃生舱权重 `1−0.5·w_pull` 在数学上恰好 = 1.0 ⇒ 两档不可分辨。
关掉离线缓存 + 一档一进程复测才暴露这是夹具而非代码。
⇒ 规矩：**建 SLBM 夹具必须显式 `init_slbm`，并在读数里打印 `_slbm_nu`**
（打印出来这一行直接杀死了那次误判）。登记 **A37**（静默 ν=0 无警告）。

### F-3 = ax strict 每步用两个 τ（重构/阻力吃陈旧 ρ，ω 吃新 ρ）— `核`
`_macro_local` 的 `τ_guess` 来自上一步落盘 `rho[i,j]`，同一 kernel 内 ω 用 `3ν/ρ_new`。
⇒ 同一角色两值；ρ→1 时相消，产气/强压缩腿（`|ρ−1|~0.01`）给一阶差。
与 A22 derived 阻力口径同族（derived 形式已把 `f=r_lu/(r_lu+τ_paper/3)` 定为一半）。
状态 = **登记**（修法需重推 strict 宏量恢复的单 τ 一致性，动融合核语句序列 ⇒ 位级腿必跑）。台账 = **A24-b**。

### F-4 = 3D SLBM 的力注入被质量归一打折；ax SLBM 需 opt-in 才不亏 — `核`
3D `_slbm.py:139-157` 注入 `(1−ω/2)F` 再乘 `ρ_local/ρ_new`（代码自认，注释在 `:109-110`）；
ax SLBM 的 Guo 源在**未偏移速度**下仍乘梯形，靠 `bodyForceFullWeight` 才置 1.0。
⇒ 两格式的 SLBM 都不是「格式成立」的力方案；`_slbm` 的验收数字不可与 AB 并列引用。
状态 = **登记**（既有裁定：SLBM 属 WIP 组合）。台账 = 归入既有「组合支持矩阵」裁定 + **A24-c**。

### F-5 = 标量 ω 钳位三套 ⇒ 同 D 不同带 — `核`
见 §5.4；3D/ax 的 TF/TS 无上限而物种有 ⇒ 同一场内两族撞不同地板。
状态 = **登记**。台账 = **A26**。

### F-6 = ax plain 的 z 向 `wall` 面 = 静默周期 — `核`
流送无条件回绕 + 只拒定向面 ⇒ Q5 违反。修法 = 在 `_evolution.py:313` 的同处
把「非周期 z 面（含 wall）」一并 raise，文案指向 `flowFormat: strict`。
状态 = **可直改**（0 配置用 plain+wall z 面；需 `--check-config` 白名单腿 + 一条 raise/accept 对腿）。台账 = **A28**。

### F-7 = 二阶 NEE 壁面修复只在 AB-BGK；AA/ET/AB-MRT 永远一阶 — `核`
`_boundary.py:407-410` 门控 ⇒ 那条 −1.14 %→−0.28 % 的幅值级修复**不跨格式**；
且 AA 的壁面偏移本就是单缓冲架构极限（AGENTS 有独立结论），二者耦合 ⇒
「AA/ET 也上二阶」不是纯移植，需精度验收。状态 = **登记**。台账 = **A27**。

### F-8 = 同一 `drho`（气相质量源）六份实现 — `核`/`转`
BGK 各向同性 / MRT `×meq/ρ`（**带动量**）/ 3D 显式 `ρ+=drho` 后被恢复覆写 /
ax strict post-stream `+r·drho·w9` / ax plain 核内 `+drho·w9`（无 r、**不吃 T 标定**）/
SLBM 仅 IDEAL_GAS 分支（2D）/ 读后按质量归一丢弃（3D）。⇒ `pyroMassSourceTCalib` 这类键在 plain/SLBM 上是 no-op（键写了不生效）。
状态 = **登记**（A19/#24/#25/#32 已裁定 strict 那一半；本条把「六份实现」写成机读事实）。台账 = **A25**。

### F-9 = `_axis_readout_authoritative` 在本支已不存在，CONTRIBUTING.md:745 仍在建它 — `核`（grep：src 零命中，仅 docs/报告）
⇒ 记载面失真（本仓已有「记载面必须在认领表里」的门）；修法 = 把该节改写为
「轴行读出 = `ΣH/r_0` 的当前实现位置」并核实现存实现。状态 = **可直改（文档）**。台账 = **A29-b**。

### F-10 = ax SLBM 的 docstring 声称 r-ratio 重标，代码里**没有任何 r 或 dx** — `核`
本轮实测：`grep -c "r_field|/ dx|/dx|* dx|dx**" src/LBM/LBM_ax/_slbm.py` = **0**，
而同文件 `:6-7` 写着「For axisymmetric, accounts for r-ratio in radial streaming:
`ρ_new = Σ[(1−ω)·(r_nb/r_local)·f^eq(ρ_nb,u_nb) + ω·f^eq(ρ_local,u_local)]`」、
`:26` 写着「r-ratio applied to account for cylindrical cross-section change」。
⇒ 该格式在 ax 上其实是**笛卡尔 2D SLBM 跑在 (r,z) 网格**上，轴对称只靠
「径向外邻越界退回本格宏量」= 零径向梯度（`_slbm.py:87-92`）。
写在类文档里的圆柱修正**一项都没实现**。任何引用 ax SLBM 的轴对称结论都要先读这条。
缓解事实：ax 的组合支持矩阵早已判「仅 AB+BGK 受支持、SLBM 属 WIP」⇒ 非生产路径，
但**文档与代码的落差本身**是本仓最贵的失效型（「键写了不生效」的文档版）。
状态 = **登记**（修法 = 要么按 §2.6 的逐链接闭合推 SLBM 的径向修正并验收，
要么把 docstring 改成「当前不含 r 修正，退化为笛卡尔」+ 一条 raise/拒绝腿）。台账 = **A29**。

### F-11 = molemass 1000×（§5.3）/ §5.2 渗透率双入口 / §5.1 `units: si` 覆盖面 —— 三条量纲
台账 = **A34 / A33 / A32**，全部「当前 0 配置暴露，迁移即坏」型。

### F-12 = σ 三份、`feq` 48 份抄本、孤儿 `geq9_axial_ic`、`TAU_MIN` 空 import（§4/§5.5）
台账 = **A35**（hygiene 族，随触碰随改）。

### F-13 = 2D/3D 源项共写 `*_dS` 一个累加器（§4.4，抽取器的失明即判读）
台账 = **A31**。

### F-14 = ax 面通量记账：融合腿与子步腿的 `d_lu` 不同源 + 子步缺 mf 修正（§2.6）
台账 = **A30**。

### F-15 = 3D AB 的 `BC_MODEL.BOUZIDI` = **编译期即坏**（arity 不匹配），零测试覆盖 — `核`
本轮探针为了验 A23 的「可见性条件」逐个换边界模型，BOUZIDI 腿直接把 Taichi 编译打断。
实测计数（`ast`，非目测）：

```
def apply_bouzidi_flow_face_3d   src/LBM/LBM3D/_bchandler.py:596  params = 13
   (face,i,j,k, rho,v,solid,f_comp, v_BC,rho_BC, bc_is_wall,bc_is_inlet,bc_is_outlet)
call  _boundary.py:629 / 650 / 671                      args = 16  each
   多出 e19, w19 与第四个旗标 bc_is_pressure_inlet
对照  def apply_NEBB_flow_face_3d                    params = 15  ← 调用点是照这个抄的
```
⇒ 位置从第 11 个起全部错位（`e19` 绑到 `bc_is_wall`…）且多传 3 个 ⇒ 首次 trace 即失败。
**逐字报错**（`TI_ADV_OPT=0` 重跑 BOUZIDI 腿取得，trace 期静态检查，与 BC 取值无关）：

```
TaichiSyntaxError:
  _evolution.py:1119 in ab_step_fluid:  self.boundary_condition_bouzidi
  _boundary.py:695   in boundary_condition_bouzidi:  self._bouzidi_3d_face_x(0, 0, j, k)
  _boundary.py:629   in _bouzidi_3d_face_x:  bchandler.apply_bouzidi_flow_face_3d(...)
  Too many arguments. Expected (face, i, j, k, rho, v, solid, f_comp, v_BC, rho_BC,
  bc_is_wall, bc_is_inlet, bc_is_outlet), got 16 个
  ⇒ 第 11 项起错位：<3x1 Matrix.field>(e19) 去绑 bc_is_wall，w19 绑 bc_is_inlet，
     旗标绑 bc_is_outlet，第四个旗标越界
```
⇒ 这条路径**在任何算例上都无法被 trace**（不是「参数取错才坏」，是数量就不对）
⇒ `BC_MODEL.BOUZIDI` 在 3D **AB** 上从来不可用；AA 侧另有「静默回落 NEE_AA」的既有记载
（`_evolution.py:567-572` + 一次性 warning）。
覆盖面：`grep -rn "BC_MODEL.BOUZIDI" tests/` 只命中 **2D** 两个文件
（`test_lbm2d_bouzidi_aa.py`、`test_lbm2d_wall_bc_regression.py`）⇒ 3D 一条腿都没有。

**这条是本报告方法论上最值钱的一条**：分组转写和我自己逐行读码都把 Bouzidi 当成在用实现
（AGENTS 与既有审计文档都按「Bouzidi stamp 发生在流宏量之前」叙述，
`_bchandler.py:568-592` 的算式也写得完整），**只有真跑一次才暴露它编译不过**。
⇒ 读码/公式审计对「从未被执行的分支」系统性失明。规矩补充：
**公式表里凡来自未编译路径的条目，必须显式标 `[未编译验证]`**（本报告 §2.8 的 Bouzidi 行即属此类）。
修法 = helper 补 `e19, w19, bc_is_pressure_inlet` 三参（并决定 pressure_inlet 用哪条闭合），
或调用点摘掉多余三参；门 = 3D 加一枚「每种 `BC_MODEL` 各步进 1 步」的**编译冒烟腿**
（零物理判据，只保证路径可 trace——它同时会照亮 AA/ET/SLBM 的同类死角）。
台账 = **A36**。

### F-16 = SLBM 夹具漏 `init_slbm` ⇒ **静默 ν=0**，且力权重退化到不可分辨 — `核`+实测
`SlbmSolver2D` 的类文档（`_flow.py:1308`）写明「Call `solver.init_slbm`，且必须在 `set_BC` 之后」，
但没有任何运行期检查：`_slbm_nu` 是 `ti.field(float, shape=)`（`_core.py:727`），缺省 **0**，
只有 `init_slbm`（`:1752`）或 `set_slbm_viscosity`（`:1710`）会写它。
手工夹具走 `init_python/init_kernel` 而不调 `init_slbm` 时，**求解器照样跑**，
但流动粘度 = 0：
- `w_pull = min(5.98·0, 0.95) = 0` ⇒ 拉普混合完全失效（`f_total = f_local`，无输运）；
- 力权重 `1 − 0.5·w_pull = 1.0` ⇒ **逃生舱与缺省档读数完全相同**（本轮就是这样误判过一次）；
- MRT 率集 `s_mrt[i] = 1 − w_pull = 1.0`、标量 `ω = 1/max(0.5,1.05) = 0.952` 也全部失真。

本轮实测对照（`scripts/experiments/lbm2d_slbm_guo_shift_probe.py`，离线缓存关、一档一进程）：

```
漏 init_slbm：  true 1.00000  /  false 1.00000      ← 两档不可分辨（假「旗标 inert」）
补 init_slbm：  true 0.99944  /  false 0.85003      ← 与核内算式逐位同向
```

⇒ 与 A4/A8/A9 同族的**静默降级口**，只是这次咬的是测试夹具而非配置。
修法候选 = `SlbmSolver2D.step_bgk/step_mrt` 首步检查 `_slbm_nu[None] == 0` 而 `visco != 0` 时
`logger.warning` 指路「call init_slbm」（A8 模式，一次性、有测试钉）。
门（已建，本轮）= 两腿读数里**打印 `_slbm_nu` 与 `w_pull`**，把夹具有效性写进读数本身。
状态 = **登记**。台账 = **A37**。

---

## 7. 本轮踩到的仪器级教训（写进记载，因为它改进了一条既有门）

提交纪律里那条「**AST 重复 def 扫描**」（A1 事故换来的门，原文限定在
「同类 class body 内两个同名 `def`」）本轮又抓到一次同类遮蔽，而且**是我自己刚写的代码**：

```
tests/flow/test_force_momentum_gold.py: 两次编辑各插了一个 _momentum_slope_and_solver
  ⇒ 后者（默认 with_ibm=False）遮蔽前者（默认 True）⇒ A24 的实测腿会拿不到 IBM 管理器
```

两条改进由此定形（已按此实施）：

1. **作用域必须含模块级**，不只 class body。测试/仪器文件的helper 大量是模块级函数，
   遮蔽后果与类内一模一样（后定义者赢、前定义者静默死亡）。
2. **`@overload` 存根必须跳过**，否则假红把门变成装饰：
   `src/cantera_tool/_types.py::add_args_to_signature` 的 4 个同名 def 是
   `@overload`×3 + 实现×1 = 合法 typing 惯用法。

顺带扫出的**既有**遮蔽（登记，不改——两个 body 语义不同，删哪个是作者意图问题）：

```
scripts/experiments/lbm3d_flow_layer_split.py  _vsp_cell @ 124, 138
  124: out = np.zeros_like(arrs[0])                       doc「种群真读数」
  138: out = np.zeros((L.NX, L.NY, L.NZ))                 doc「N2 造质量的逐格定位用」
  ⇒ 124 那份从未生效；该脚本的逐格账实际跑的是 138 那份
```

⇒ 这条扫描的现成实现已经在本报告 §1 的仪器旁边（15 行 `ast` 脚本），
下批次可考虑并入门（它同时能抓模块级，且需带 `@overload` 豁免表）。

**第三条本轮自caught：读数相同 ≠ 代码 inert。**
`guo_shift` 两档实测都给 1.0 时，最省事的结论是「SLBM 不吃这个旗标」——
那会直接把一条真缺陷写成一条假记载。真相是夹具漏了 `init_slbm` ⇒ `_slbm_nu=0` ⇒
权重表达式**在数学上退化**到两档不可分辨（F-16/A37）。
判据 = **把夹具的有效性变量打进读数本身**（这里加打印 `_slbm_nu` 与 `w_pull`，一行字杀死了那次误判）；
配合「关离线缓存 + 一档一进程」排除缓存复用这条替代解释。
⇒ 通用规矩：**任何「两档读数相同」的结论，必须先证明两档都活在有梯度的参数点上**
（本仓同族先例 = 判别腿必须配活性自检）。

## 8. 与既有六问判据的闭环（本轮自测：哪些问真的答上了）

| 问 | 本轮答卷 | 未答上 |
|---|---|---|
| Q1 同角色同算式？ | §2.2/2.3/2.4（τ 四套、u 口径七套、力权重表）| 3D/2D 的 AA 面通量语义是否等价（未推） |
| Q2 精确守恒什么？ | §3 表 + `drho` 六份实现 | A2/A11/A16/A17 的能量账仍挂账 |
| Q3 格式成立？ | **A23 实测 0.645 vs 预言 0.667**、A24 已修并实测 | 3D SLBM 的归一化是否可救（WIP） |
| Q4 量纲？ | §5（molemass 10³、darcy 双入口 1e6、D_floor 三值）| `flowrate` 消费链未追到底 |
| Q5 可达成性？ | A28（plain + wall z 面）、§2.5、**A36（3D Bouzidi 不可编译）** | 该模型的可见性判据只能靠 NEBB/ES 两腿 |
| Q6 抄本数/死码？ | §4 + §7（`_vsp_cell` 遮蔽、孤儿 `geq9_axial_ic`）| `feq` 48 份内联未合并 |

## 9. 下一步（按「收益/风险」排序）

1. **A23（3D 双重拖曳）** —— 判据已**实测成立**（ES 腿 6.4206e-4 = F/1.5β 的 96.3 %；
   NEE 腿 9.9537e-4 = 单通道的 99.5 % ⇒ 同一夹具只换边界模型，动量移除从 1×β 变 1.5×β）。
   余下 = NEBB 腿回读；**Bouzidi 腿作废**（该模型不可编译 = A36，不是判据失败）
   → 双树 A/B 证「NEE/REG 位级惰性」
   → 删 `_ab_macro_flow_sparse:1713-1732` 与 AA `:442-458` 的整除块 → 给 vv_ladder 加
   `bc_model ∈ {NEBB, ES}` 双腿（两腿必须同值，否则红）。**会使 NEBB/Bouzidi/ES 的 3D 归档腿移动。**
2. **A24（IBM SLBM W）** —— **本轮已修**（用户裁定 = 只动这条；0 配置走 SLBM+IBM ⇒ 归档零移动）。
   门两半：快道表值 7 腿 + 慢道「实测注入 = 表值」腿。教训见 §7。
3. **A28（ax plain wall z 面 raise）** —— raise 腿必须配 accept 腿（本仓规矩），一次到位。
4. **A25/A30/A31** —— 都是「同一角色多份实现」，属 B 批次（B1 物种输运层去重 / B2 BC setter 词表）
   的**公式面判据**；建议把 §2 的表当 B 批次的验收单用：**同一角色的算式形状交集必须非空**，
   这条能由 `extract_kernel_formulas.py diff` 机读。
5. **合并门加一层**：`compare dirA dirB`（两棵树角色覆盖率）——它是
   compileall(语法) → F821(名字) → 孤儿调用扫描(定义名) 之后的第四层，专抓
   「合并把某角色的实现整块搬走」这种文本零冲突的语义碰撞。

### 与本支 A1 改名的接口
A1 统一的是**外层名字**；本报告统一的是**角色 → 算式的映射**。二者正交：
名字对上了，算式仍可能不同（§2.3 的 τ 四套就是证据）。因此 B1–B4/C1 每批的验收
应加一句「census 矩阵与本表 §2 一致，且 `diff` 无新增零交集角色」。
