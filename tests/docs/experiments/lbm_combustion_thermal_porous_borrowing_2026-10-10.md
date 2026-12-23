# 做燃烧/热多孔耦合的 LBM：能借鉴什么（）

问：「有一些做燃烧的 LBM，看看可不可以借鉴」。答：**可以，而且最有价值的东西就在我们自己 `docs/ref/`
里那八篇没被读过的 PDF 里**——其中两篇（Rong-Guo-Chai-Shi 2010、Liu-He-Li 2014）就是
**轴对称 + 温度 + 多孔介质**的 LBM，与我们的求解器同一道题；它们给的**不是**某个具体公式，
而是三个我们尚未采用的**结构性选择**，每一个都直接对上本支当前挂账的一个阻塞点。
外部文献（燃烧 LBM 的 TDW 先例、低压 Mach 反应流格式、混合方法、燃烧验证阶梯）只做背景核对，
下表严格区分「读过原文并摘出」与「仅确认标题/出处」。

⚠ **本轮顺带查到的工具事实（先记，因为它决定了"我们拥有但用不上"这件事，而且我最初的解释是错的）**：
`docs/ref/` 里 8 个 PDF 全部对 `Read` 工具报 "password-protected"。
**实测机理**：这 8 份都是 **owner/权限加密且用户密码为空**（`doc.needs_pass == 0`，
`authenticate("")` 返回真但**并非必需**），所以真正起作用的是 **pymupdf 对权限加密文件的读取策略**，
不是"空密码解密"——我先前写的"用空密码即可解密"把因果关系记错了，已改。
⇒ pymupdf 逐页抽出 8 篇全部成功（本次抽到 `_tmp/ref_txt/`，实测 **15 673 … 67 804 字符/篇**）。
⇒ 我们的文献此前对 grep/AST 门**完全不可见**；仓里唯一的 `.txt` 伴生文件
（`PhysRevE.79.046708-axisymmetric-lbm.txt`）说明以前也撞上过同一堵墙，只是没人把这条处理固化下来。
⇒ 仪器里那个 `needs_pass` 分支留给"真的有用户密码"的一类（本架上一份都没有），
门里用**两种各造的 PDF**（owner-only / 真密码）把 `ok` 与 `needs-password` 两条判决都种出来。

---

## 1. 来源清单与阅读深度

| 来源 | 是什么 | 深度 |
|---|---|---|
| **Rong, Guo, Chai, Shi**, IJHMT 53 (2010) 5519–5527（本地 `1-s2.0-S0017931010003728`）| 轴对称**热流 + 多孔介质** REV 尺度 LBM；D2Q9 流场 + D2Q4 温度场；孔隙率进平衡态 | **已读，且关键句已被机检**（`tests/misc/test_extract_reference_text.py`）：引言两句缺陷陈述、式 (8) 的权重声明、表 2 的 Nu 数值 |
| **Liu, He, Li**, arXiv:1409.5929 | **MRT** 轴对称不可压热流 + 多孔（Brinkman–Forchheimer–Darcy + LTE）；源项进**矩空间** | **已读，且关键句已被机检**：摘要的"源项无梯度"、"广义轴对称 N–S 被正确恢复"、"矩空间"、模型名 D2Q9-MRT + D2Q5 |
| **Liang, Li, Chen, Xu**, arXiv:1810.09299（本地文件名 `04-Chen-2019-IJHMT-...`）| 轴对称**大密度比**多相（Allen–Cahn 相场）：两条演化方程 + 专门设计的力分布函数 + MRT 提升稳定性 | **已读**（摘要与引言级）。⚠ 本地文件是 **arXiv 预印本**，第一作者是 **Liang**；文件名里的 `Chen` 是第三作者、`IJHMT 2019` 是我此前的**未证推断**，已撤回 |
| **Guo, Han, Shi, Zheng**, PRE 79, 046708（本地，含 .txt）| 我们 strict 格式的出处；"源项不含速度梯度、比其它 LBE 模型简单"是其自述卖点 | **已读**（摘出摘要三条卖点） |
| Wang, Guo, Zheng, Comput. Fluids（本地 `1-s2.0-S0045793010001131`）| 轴对称 **MRT**（无热）——标题已机检为 "Multi-relaxation-time lattice Boltzmann model for axisymmetric flows" | 已抽出文本，**未细读** |
| Premnath & Abraham 2005；Reis & Phillips 2007；Zhou 2008（本地）| 轴对称多相 / 修正模型 / 我们 `plain` 格式 | 未细读（Zhou2008 已在本仓裁决中退役为研究格式） |
| **Looije & Gillissen**, Combust. Flame 195 (2018) "Introducing a variable speed of sound in single-component LBM simulations of thermally driven flows" | **TDW 的先例**：为救低 Ma 下的精度损失，在单组分热驱动流里引入可变声速（改平衡态权重系数，不改格子速度） | **仅确认标题/出处 + 摘要级**（两次尝试抽正文均失败）⇒ 它的**约束/窗口**与**边界温度处理**必须自己读，不能引我的转述 |
| arXiv:2207.11567 "Low Mach number LBM model for turbulent combustion" | 混合式低压 Mach：只有动量/压强/密度用 `g_i`，能量与组分用差分；`ρu = (1/cs²)Σc_i g_i`；热膨胀与组分生成折成一个 `Λ` 量改平衡态；**密度预条件**（用 ρ 归一化种群以消掉矩的密度依赖）+ **cumulant MRT** | **已读**（摘出方法段与验证数字） |
| arXiv:2101.01702 "Reactive mixtures with the lattice Boltzmann model" | 可压多组分：**M+2 条**分布（M 组分 + 混合质量/动量 + 总能量），理想气体闭合，Stefan–Maxwell 扩散，格架各向异性修正项，Chemistry 由 **Cantera** 逐步更新 | **已读**（摘出方法 + 两个验证的数） |
| **Tolleneere/… 综述 "LBM methods for combustion applications"**, arXiv:2309.07517 / Prog. Energy Combust. Sci. 2023 | 燃烧 LBM 的分类：低压 Mach / 可压多速度高阶 / 混合焓 / 被动标量；**熵碰撞**给出"无条件线性稳定"；验证案例清单 | **已读**（分类与稳定性/验证条目） |
| 其它识别到但未读：Hybrid regularized LBM premixed flame（HAL-02346556, 2019）、weakly-compressible reacting-flow LBM（C&AM 2017, HAL-01947480）、Benchmarking a LBM solver for reactive flows（PoF 33, 071703, 2021, HAL-03276189）、PRE 95, 053301 (2017) 液滴燃烧扩展格式、PoF 36, 127145 (2024) 多组分多孔燃烧 | — | 仅标题/出处 |

（本地那份 `docs/ref/` 的 PDF 抽文本方法见本文末 §5；`_tmp/` 会被清，脚本要落版本控制。）

---

## 2. 四条可借鉴的结构性选择，逐条对上我们的挂账

### B1 「别把温度放进权重，放进制动力/独立分布」——直接对上任务 #13

我们 TDW 的实测阻塞是：**静止权重 `w0 = 1 − 5θ/9` 在 θ→1.8 处趋零**，于是边界一个温度阶跃
（879 K ⇒ θ=1.758，`w0=0.0233`；域内 305 K ⇒ θ=0.61，`w0=0.6611`）就要求**一步之内静止权重缩 28 倍**，
而 `OMEGA_BGK_MAX=1.8` 是过松弛 ⇒ 静止槽一步变负、两步整行归零、三步踩 `EPS` 地板、四步 2.4e33
（测量：`ax_tdw_first_step_trace.py`，见设计文档 §10.2）。

本次读到的四份材料里，**没有一份**把这个耦合放进单一分布的权重：

* **Rong 2010（已机检）**：流场平衡态式 (8) 的权重声明逐字是
  *"the weight coefficients with ξ0 = 4/9, ξ1~4 = 1/9, ξ5~8 = 1/36 in D2Q9 model"*
  ——**标准 D2Q9 权重一个不动**；温度与孔隙率都不进权重。它带的是宏观量 `q`
  （文中 *"The fluid density q … are computed by q = (1/r)Σf_i"*、初值写作 *"the density q = 1.0"*），
  孔隙率出现在**二次项分母**里；温度场另用 **D2Q4**（文中自评"much simpler than others"）。
* **Rong 的圆柱几何项在力里，不在重构速度的种子里**（式 (9)）：
  `F_i = ((c_i − u)·ã / cs²) g_i^eq`，其中 `ã_r = a_r + (RgT/r)(1 − 2 s_f u_r/r)`。
  对照我们：同样的 `(1 − 2 s_f u_r/r)` 形状出现在 `_acceleration` 的 `at_r`，
  但**另有一枚 `s = cs²/(2 r_lu)` 加在 `strict_raw_velocity` 重构出的速度上**（= A22 那条
  "阻力打在种子矩上"的账，`dragSeedCompensation` 的来历）。⇒ 文献的做法是**把半径项全放进力**，
  不给宏量重构加种子；这条对任务 #10（轴×入口角的密度自涨）与 MRT 矩空间源挂账都是直接可用的结构。
* **Liu 2014（已机检）**：*"The source terms of the model are simple and contain no velocity and
  temperature gradient terms"*；*"the linear and nonlinear drag forces … are incorporated into the
  model by adding a source term into the MRT-LB equation **in the moment space**"*；
  且**孔隙率进的是平衡态矩**（"The porosity is included into the equilibrium moments"）。
* Chen/Liang 2018（arXiv:1810.09299）处理**大密度比**的方式是**两条演化方程**（一条界面/相场，
  一条水动力）+ "a simple and efficient **forcing distribution function**" —— 密度变化不碰权重。
* arXiv:2207.11567 用**密度预条件**："normalizing the populations with the density and thus
  eliminating the density-dependence of the moments"，再配 cumulant MRT；热膨胀与组分生成
  折成一个 `Λ` 量改平衡态，**而不是改 cs²**。

⚠ **一条必须写下来的读法纠正（与 `?` 有关，也与我们自己的门有关）**：
上面这些句子此前看起来"被 MuPDF 打成问号"，实测**全文只有 1 个字面 `?`**——
其余问号是我**自己的控制台**（GBK/ascii-replace）造成的显示假象，文件里是真的 Unicode 连字
（U+FB01 ﬁ / U+FB02 ﬂ / U+FB03 ﬃ 共 245 处）。⇒ 结论：**引文可机检，公式不可**：
连字用 NFKD 可展开（`tests/misc/test_extract_reference_text.py` 的 `_readable()` 就是干这个的），
而**数学字体**的括号/算符被映射到无关字母（U+00F0 ð、U+00FE þ、U+00DE Þ、U+00BC ¼），
不读字体 CMap 就无法还原——本仓的 mojibake 规矩明文禁止"猜字写进引文"，
所以式 (8) 的分母只作为**人工核读**记载：可读 token 为 `uu`、`cici`、`c2sI`、`2ec4s`，
即形如 `(uu : (c_i c_i − cs² I)) / (2 e cs⁴)`。

顺带一个**对 TDW 系数判决的文献侧印证**（不是新证据，是把已测的代数对上写法）：
Rong 的分母 `2 e cs⁴` 是教科书写法 `1/(2 cs⁴)` 带上孔隙率；在 `cs² = 1/3` 下它与
`1/(2 W4)`（`W4 = (1/3)Σ_q w_q c_qx⁴`）**是同一个数**，因为 D2Q9 上 `Σ w c_x⁴ = Σ w c_x² = cs² = 3cs⁴`。
TDW 把 `cs²` 改成 `θ/3` 之后这个巧合**消失**（`Σ w c_x⁴ = θ/3` 而 `3cs⁴ = θ²/3`，差 `1/θ`），
这正是本支量到的"平衡态二阶矩偏 `ρuu` 0.555/0.889"的来源。⇒ **文献不能替我们判这件事，
它的写法在自己的假设下是对的**；判据仍然是 `ax_tdw_moment_audit.py` + AST 门。

⇒ 具体下一步（可判定、不需要新常数）：**给 TDW 造一条对照道**——温度不改 `_w9`，而是
(a) 把 `ρ_g(T)` 与 `div u = ṁ/ρ_g + 膨胀` 交给已有的 `pyroVolumeProjection`（`demand="source"`
的圆柱守恒算符已经建好），或 (b) 把热膨胀折进 `source_vec` 的矩空间源（Liu 的写法）。
两条都保留 `cs² = 1/3` ⇒ **`w0→0` 那类退化按构造不存在**。这正好是 §13 三条候选里
(a) 的落地形式，而且它不需要用户先裁"要不要 ramp 入口温度"。

### B2 「`τ` 与半径无关 + 源项无梯度」是文献的显式设计目标——对上任务 #10 与 MRT 挂账

Rong 2010 引言逐字点名两个它要避开的缺陷：Li et al. 的模型"**dimensionless relaxation time is
dependent on the radius of the pipe**, which would increase the computational complexity"，
Chen et al. 的"source term contains gradient terms that may induce numerical instability"，
并说 Zheng et al. 的模型避开了它们。

我们恰好**两条都占**：`_macro_local`/`_source` 里 `s = cs²/(2 r_lu)`、`at_r = a_r + (cs²/r_lu)(1 − 2 sf u_r/r_lu)`
是半径显式项；`set_axis_bc` 的轴行与 `1/(6 r_lu)` 种子极化就是 A22 那条"阻力打在种子矩上"的账
（`dragSeedCompensation` 的来历），而 AGENTS 里挂着的三件未结项——**strict 轴线/入口角 NaN 家族**、
**ax MRT 在驱动长程下坏（需为 strict 源推导精确矩空间源）**、**掩码+强梯度下输运层轴心创造**——
全在这两句话的射程内。Liu 2014 给的解法是**矩空间 MRT + 几何项并入源**（不是并入重构速度的种子），
而"给 strict Guo2009 轴对称源推导精确矩空间源"正是我们 AGENTS 里写着"属研究级推导，需专门会话"的那条。
⇒ **那份推导有现成的样板可照抄结构**（同一 D2Q9、同一圆柱变换、MRT 率表 `diag(s0…s8)`），
比我们从零推便宜一个量级；且它是**MRT 道**的钥匙，不是 BGK 道的（BGK 已验收）。

### B3 「密度不进种群、由 EOS 给」= 我们挂账的根修的已发表版本——对上 #7 与密度口径 #22

我在 审计里给用户的结论是：弱可压格子**载不动** `ρ(T)`（压强容量比 `(c_phys/c_lat)² = 1.53e7`），
正解是**双密度分裂**（热力学 `ρ₀(T)=p₀/(RT)` 只进系数，机械涨落留在格子 `ρ`）。本次读到的两份低压 Mach
燃烧材料把这条做成了完整格式：`ρ` 不来自 Σf，动量取 `ρu = (1/cs²)Σc_i g_i`，
压强/密度由 `g_i` 与 EOS 闭合，且 arXiv:2207.11567 声称**绕开压力 Poisson 步**（该点我只从摘要级
抽取拿到，**引用前须核对原文 §3**）。这与 `porousGasificationFoam`（OF 基准）的 `pEqn` 路线同源，
也解释了我们量到的"darcy 6e10 不可用"与"`pyroMassSourceTCalib`/`gasState` 只能把源打到 0.42×"——
不是参数没调好，是**载体选错**。⇒ 若 B1 的 (a) 路线跑通，根修与 B3 是同一条路；TDW 则退为
"在弱可压包络内的近似"，其适用边界要用 `Ma(θ) = VELOCITY_LIMIT/sqrt(θ/3) < 1`（本支已推导落地的地板）
来标，而不是靠 `9/5` 权重正性。

### B4 稳定性装置：用**熵/矩/cumulant** 替代拟合钳位——正对「无魔法数」

2023 燃烧 LBM 综述里明确：熵碰撞最小化带约束的熵泛函，给出**与展开阶数无关的无条件线性稳定**；
可压高速方案普遍用 MRT + regularized；2207.11567 用 cumulant MRT + 密度预条件。
对照我们手上：**`OMEGA_BGK_MAX = 1.8`（拟合）、`VELOCITY_LIMIT = 0.3 LU`（拟合，且其 Mach 含义随 θ 漂）**、
`TAU_MIN=0.5001`（用户裁定保留兜底）。这三枚正是本轮"无魔法数"令下的靶子，而替代物不是"再调一个数"，
是换一个**判据**：熵/矩约束下的弛豫率是**由局部分布算出来的**，不含可调常数。
⇒ 建议把它排进 P7 常数批：先量"把 ω 上限换成熵判据"在旗舰腿上的位差与判据差，
再决定 `OMEGA_BGK_MAX`/`VELOCITY_LIMIT` 的退役——**同一批评测能一次给三枚常数各自的 ulp 代价**。

---

## 3. 不能照搬的部分（同样重要，免得下一轮走回头路）

* **Boussinesq / 重力浮力**：Rong 2010、Liu 2014 的热耦合是 `Ra·T` 浮力项（自然对流，多孔 annulus）。
  本问题无重力、载流是** imposed + 产气 induced**，且用户 已裁 Boussinesq 路线出局
  （`Δρ/ρ = 0.557` 不是小量，且它抹掉的正是 C1/C3）。⇒ 借**结构**（两条分布 / 矩空间源 /
  半径无关 τ），**不借**它们的耦合项。
* **`thermalPressure` 那条体力度** 本支已按用户裁定在 ax 退役（，实测 250 步非有限、
  Darcy 阻尼救不了）；文献里它只在有重力时合法。别再把它当"借鉴来的第三条路"提出来。
* **火焰面厚度问题**（flame thickening / TACD / 人工减速化学 / 90 个火焰厚度域）不适用于当前
  热解工况：我们的反应是**多孔固相内**的集总 3 步动力学，无输运主导的薄反应面；
  若将来真做气相燃烧再取 arXiv:2101.01702 那一套（M+2 条分布 + Cantera）。本仓已有
  `src/LBM/cantera_tool/`，那条路不算从零。
* **可压多速度格式**（D2Q25/D3Q43 一类的总能量分布）代价是种群数与内存，且我们的 ax 网格是
  二维子午面；先不引入，除非 B1/B3 两条都被实测否决。

---

## 4. 直接可落的验证腿（本次最有用的"借"：现成的绝对判据）

我们的 ax 门里**绝对量（解析/实验表）判据偏少**，大量是形状 R²、互等 parity 与"不 NaN"。
这两篇本地论文给的 bench 恰好是轴对称 + 多孔 + 热的绝对判据：

1. **多孔圆管内热充分发展流**（thermally developing flow in a porous pipe）——**Liu 2014 就是这个 bench，且参数已机检到**：
   入口 `u = U_in, T = T_in`，出口零梯度，内壁无滑移 + `T = T_w`；
   局部 Nu 定义 `Nu = D_i T_w/(T_b − T_w)`（式 40），体温度 `T_b` 为环加权积分（式 41）；
   取 `Pr = 0.7`、孔隙率 `ε = 1`（即自由流体极限）、`F_ε = 0`、`Re = 100`（LU），网格 `81×648`、`A = H/r_i = 16`。
   ⇒ 这条可以**原参数**做我们的绝对判据（Nu 沿程曲线 + Da 扫描趋势"Da 减小 ⇒ Nu 增大"），
   直接考 TF↔流动↔孔隙三链路的**幅值**，是 `test_ax_conduction_analytic` 的对流版补充。
2. **多孔 annulus 自然对流：平均 Nu vs Ra\*、内竖壁 `Nu_i = ∫₀¹ (∂T/∂R)|_{x=i} dR`**
   ——**Rong 2010 表 2 有逐条数值（已机检）**：Ra\* = 2000 → 文献数值 23.04 / 实验 23.71 / 本文 23.29；
   2560 → 25.07/26.10/25.54；4217 → 29.12/30.14/30.52；6309 → 34.66/36.52/34.82。
   注意这与本仓 `ax688` 家族"环隙 Gr/Re² = 450…1150 若开浮力会主导"的量级讨论同一几何，
   但**开浮力是模型类变更（C4，用户未裁）** ⇒ 这条 leg 只作为"若做浮力则验收锚点"入册，
   不作为今天的门（数值已入上面这条门的机检范围，改天可直接引用而不用再开 PDF）。
3. **Brinkman–Forchheimer–Darcy 广义模型可被格式恢复**（Liu 2014 自述"generalized axisymmetric
   Navier-Stokes equations for axisymmetric flows in porous media are correctly recovered"，已机检）
   ——我们已有 `test_guo2009_porous_brinkman_bounds` 与 `test_rong2010_forchheimer_four_format`；
   把 Liu 的**含热**版本作为四格式 parity 的第 5 条腿，补上"热 + 多孔 + 轴对称"这一角（本仓现无覆盖）。
4. **Rong 2010 的五个 bench 清单**（摘要级，已机检到"five benchmark problems"一句）：
   (1) 多孔介质中恒力驱动的流动、(2) 管壁恒速的多孔管热流、(3) 多孔填充环的自然对流、
   (4) 竖直圆柱内的 Rayleigh–Bénard 对流、(5) 封闭圆柱环多孔自然对流。
   ⇒ (1)(2) 与我们已有门重叠可作**互等**判据，(4)(5) 需要浮力（C4 未裁）⇒ 只入册不作门。
5. 综述清单里的可压验证（shock–vortex Ma 1.2/0.25、Ma 0.5 衰减湍流、二维 Riemann）
   ——只在 B1(b)/B3 走向可压格式时才需要；现在登记不作门。

**上面这些"已机检"三个字有实装**：`tests/misc/test_extract_reference_text.py`（默认道、零 JIT、
16 腿、1.9 s）在跑的时候**重新抽出 8 篇 PDF 的文本**并核对本文引用的每一句是否真在原文里，
含一组判别对（同一句在 Rong 有、在 Liu 无；一句两篇都没有的话题必须两处都 MISS）——
所以"引文与原文不符"从今天起是**红灯**而不是争论。

---

## 5. 顺手固化的一件事：让 `docs/ref/` 对工具可见

抽出 `.txt` 的做法在仓里本有先例（`PhysRevE.79.046708-axisymmetric-lbm.txt`），本轮把它脚本化并配门：

- **仪器** = `scripts/experiments/extract_reference_text.py`（pymupdf + 空密码 `authenticate("")`；
  `MIN_CHARS = 2000` 把"抽到字"与"抽到文本层"分开；三种失败判决 `needs-password` / `empty` /
  `error:<kind>` 互不相同；`--check` 非零退出，普通跑只报告；默认输出 `_tmp/ref_txt/`（**不跟踪**）；
  控制台输出走 ASCII 转写——本机判决台是 GBK，标题里的连字符会在**全部计算跑完之后**抛
  `UnicodeEncodeError`，那是本仓记过多次的同族坑）。
- **门** = `tests/misc/test_extract_reference_text.py`（默认道、零 JIT、16 腿 / 1.9 s）。
  两半：**A 组**自证读到 ≥8 篇 + 每篇都过地板 + 三枚失败判决各由**种下的 PDF** 触发
  （空白 PDF ⇒ `empty`；真密码 PDF ⇒ `needs-password`；空目录 ⇒ `NO TEETH` exit 1；
  同一枚坏 PDF 在 `--check` 下 exit 1、无 `--check` 下 exit 0 ⇒ 模式差异钉死）；
  **B 组**把本文引用的句子逐条查回原文，并带一组判别对防"恒真查找器"。
  种回验证已做：摘掉 `MIN_CHARS` 那一步 ⇒ **2 腿红**，恢复后 sha256 与备份**逐字节相同**、15 passed。
- ⚠ **`pymupdf` 不在 `pyproject.toml` 的依赖组里**（`dev` 只有 pytest/pytest-timeout/ipykernel/
  ruff/mypy/radon/vulture/pre-commit），它只是本机 `.venv` 里恰好装着。⇒ **决策项**：
  若这台仪器要成为常驻门，须把它声明进 `dev` 组（受 `docs/dev/dependency-envelope.md` 的数字上界
  纪律约束，不是随手 `uv add`）；在此之前该模块在无 pymupdf 的机器上**整模块 SKIP**，
  门 docstring 明写"SKIP 不是绿"。本批**没有**擅自改依赖包络。
- ⚠ 本轮我自己又踩了一次 GBK 控制台坑（打印含连字的 repr ⇒ `UnicodeEncodeError`），
  与 `_gbk_print_scan` 的记载同族：**任何把原文往外打的探针都必须先 ascii 转写**。
- 版权与体积：是否把 8 份 `.txt` 纳入版本控制由用户定；纳入的好处是 B 组门可以不再每次重抽 PDF，
  坏处是把出版商正文放进仓库。当前状态 = **不纳入**，门每次自己抽（1.9 s，可接受）。
