# AMR / 块结构加密 / OSI 与 AA：可行性与术语调研（2026-12-05）

> 状态：可行性调研快照（历史证据，非现行规则；按 `docs/INDEX.md` 约定，带日期的设计说明不进索引）。
> 范围：LBM 自适应网格加密（AMR）、块结构（block-structured / patch-based）加密、粗细界面与时间子循环；
> OSI（one-step index）与 A-A / A-B 更新模式的关系；在本求解器（2D / 3D / ax × BGK / MRT / SLBM × AB / AA / ET）内落地的代价。
> 方法：公开文献检索 + 当前代码树实测（分支 `develop`，2026-12-05）。代码事实按 G1 实测优先标注路径。

---

## 0 结论速览

1. **AMR-LBM 是成熟方向，但块结构加密不是"多开一个配置键"**：需要多级场、粗细界面插值/平均、时间子循环（常见 r=2，Δt 同比缩放）、层级元数据与守恒门。代表实现 AMReX/SAMR、waLBerla、p4est/octree、GPU-native 自适应。**最小可行路线 = 静态两级、固定加密区、r=2、仅 2D D2Q9 + BGK + AB**，动态自适应与全格式铺开属人年级别工程。
2. **本仓已有"单层块激活"的稀疏网格，不是 AMR**：`common/_snode.py` 的 `pointer(...).dense(blk)` 只做"激活/未激活"二值，所有已激活块同一 Δx、同一 dt；`docs/dev/sparse-macro-fields.md` 记录其语义与大量坑，且"热/化学 × 稀疏仍不支持（显式 warning）"（§8）。它能作为多块存储的经验来源，不能直接当多级网格用。
3. **"OSI 是 AA 更新的更普遍名称"不成立**：OSI = **one-step index**，Ma/Wang/Jiang/Liu 的专名算法（CPC 283 (2023) 108603，2022-11 在线）。摘要逐字写"derived from the conventional A-B pattern"，且卖点之一是"不需要奇偶步同步"；本仓 AA 恰好**依赖 even/odd 奇偶步**（`_fp_read_aa` / `_fp_write_aa`）。OSI 与 AA 只是"单网格、融合单步、每方向读写各一次"的效果相似；OSI 不是 AA 的上位概念。

---

## 1 AMR-LBM 文献地图（块结构为重点）

分类（[arXiv:2512.01251](https://arxiv.org/html/2512.01251v1) 逐字）：AMR 分为 **block-structured (SAMR)** 与 **tree-based**；近期也按 patch- / block- / cell-based 分，block-based 是 SAMR 中 patch 尺寸规则的特例，cell-based 即树状逐单元加密。GPU-native 方案把整棵网格留在 GPU，用 index recycling + defragmentation 在固定内存内反复加/粗化，要求 **2:1 balance**（相邻块尺寸比 ≤2 / 树深差 ≤1）。

| 类别 | 代表工作 | 与本仓的相关性 |
|---|---|---|
| 块结构 / SAMR（AMReX 等） | MARBLES（[OSTI](https://www.osti.gov/doecode/biblio/114490)、[GitHub](https://github.com/NREL/marbles)）；IBM-AMR LBM（[CPC 314 (2025) 109674](https://doi.org/10.1016/j.cpc.2025.109674)） | 最接近"补丁式"加密；后者明确 cell-centered FV-LBM 保质量、固体只放最细层、各层不同 dt |
| 八叉树 + 块森林 | Schornbaum & Rüde, SIAM SISC 40(3) C358（[doi](https://epubs.siam.org/doi/10.1137/17M1128411)、[论文](https://core.ac.uk/download/618229106.pdf)） | 无中心 master、每进程元数据有界；动态自适应/负载均衡的完整方案 |
| 单元基树 | p4est / t8code | GPU-native 基准显示 cell-based 在索引被打乱后性能退化，块结构几乎与排列无关（[arXiv v3](https://arxiv.org/html/2308.08085v3)） |
| 非一致 / overset | quadtree overset LBM（[C&F 289 (2025) 106522](https://publications.polymtl.ca/61963/1/2025_ElSherbiny_Integration_Lattice_Boltzmann-overset_Method_Non-conforming.pdf)） | 插值只施于不落在 link 上的节点，实现复杂 |
| 体素 / 近壁加密 | GPU-native 体素化 + 近壁自动加密（[arXiv:2512.01251](https://arxiv.org/html/2512.01251v1)） | 与"表面加密"诉求接近：先体素化再局部加密 |

**指定谱系核对**：Tölke/Freudiger/Krafczyk 2006（[Comput. Fluids 35:820](https://doi.org/10.1016/j.cfd.2005.11.006)）；Stiebler/Tölke/Krafczyk 2008 用 **staggered timestepping + 时空插值 + scaling** 保证跨界面宏观量连续（[索引](https://scholar.archive.org/work/2dqtfiyd5jhilpecyx3apipy2a)）；Rohde et al. 2006（[IJNMF 51:439](https://onlinelibrary.wiley.com/doi/abs/10.1002/fld.1140)）采用体积形式 LBM，让粒子在传播步直接跨越粗细格，从而在**不做时空插值**的前提下强加质量守恒（[ZbMATH](https://zbmath.org/1276.76060)）。用户提到的"Tölke & Krafczyk 2008"精确条目本轮未抓到，以 2006 + Stiebler 2008 为准。

**GPU-native 现状**：Jaber/Essel/Sullivan（[CPC 2025](https://www.sciencedirect.com/science/article/pii/S0010465525000463)、[arXiv v3](https://arxiv.org/html/2308.08085v3)）把整棵网格与自适应都放 GPU，消除 CPU↔GPU 频繁传输；等效分辨率 2048、根网格 256²/512²/1024² 下加速 9.6/6.6/4.2×。其寄存器分析：**D2Q9 单精度可做，D3Q27 双精度重标定需 432 个寄存器、超过 255 上限**——对本仓 D3Q19/D3Q27 是硬约束提示。多架构 Kokkos 版本见 [CEA](https://instn.cea.fr/wp-admin/admin-ajax.php?action=get_pdf&type=these&id=1419572&lang=en)（Kalypso-lbm）。

---

## 2 粗细界面与时间推进（必须解决的四件事）

1. **格点角色**：GPU-native 论文分 ghost（由细插值得到）/ interface（细→粗平均）/ interior / solid / boundary；同步顺序是"先由最细层向根平均，再由根向最细插值，保证 ghost 最新"（[arXiv:2512.01251](https://arxiv.org/html/2512.01251v1)）。AMROC/SAMR 描述为 halo 层 + 细层整层流送、内部碰撞、ghost 用插值入流、平均后回写粗格（[论文](https://eprints.soton.ac.uk/397242/1/paper_2_1.pdf)）。CPC 2025 特别指出其 ghost/interface 都参与碰撞与流送，与 Rohde 方案不同。常见工程做法是界面两侧各 1 层 interface + 1~2 层 ghost（取决于 stencil），文献未给统一固定层数。
2. **非平衡外推**：`f_i(x_b) = f_i^eq(x_b) + f_i^neq(x_b)`，`f_i^neq` 取上游 `f_i(x_f) − f_i^eq(x_f)`，二阶精度，平衡部分由外推宏观量 (ρ,u) 重建（[S0898122115005647](https://www.sciencedirect.com/science/article/pii/S0898122115005647/pdfft)）。MRT/SLBM 的非平衡重建需额外矩/场，风险显著高于 BGK。
3. **子循环**：r 级细化同时缩放 Δx 与 Δt（Δt_l = Δt_{l−1}/r），粗网格走 1 步、细网格走 r 步，保持 CFL 与声速一致（[Titech](https://t2r2.star.titech.ac.jp/rrws/file/CTT100929290/ATD100000413/)）；AMReX 递归先推粗层再推细层（[HAL](https://theses.hal.science/tel-04502737/document)）。层级差限制为 1（2:1 balance）——否则无法同步时间积分。
4. **守恒与精度陷阱**（对本仓 R32 直接相关）：仅空间插值不够，JCP 2014 用时空插值 + 约束最小二乘保证守恒，误差更小（[doi](https://www.sciencedirect.com/science/article/abs/pii/S0021999113008012)）；壁面 cut-link 造成质量泄漏（[Xu 2022](https://ir.nwpu.edu.cn/bitstream/39AN3IGR/362959/1/Xu-2022-A%20theoretical%20analysis%20of%20mass%20leakage.pdf)）；自适应界面会有伪反射波/声阻抗失配（[HAL 博士论文](https://theses.hal.science/tel-04266822/document)）。**任何"守恒"门必须点名不变量与容差地板**。

---

## 3 本求解器现状（代码实测，2026-12-05 / develop）

| 事实 | 位置 | 对 AMR 的含义 |
|---|---|---|
| streaming 模式枚举 AB=0 / AA=1 / ET=2 / SLBM=3 | `src/LBM/util/flag.py:203-210` | 已有分派骨架，但分派对象是"模式"不是"层级" |
| `step()` 逐模式分派 `_step_ab/_step_aa/_step_et/_step_slbm`，并按 `STEP_SYNC_INTERVAL` 同步 | `src/LBM/LBM2D/_evolution.py:195-229`、`src/LBM/LBM3D/_evolution.py:163-205` | 每步融合单核（R10），插入跨级 orchestration 会触碰全部三格式入口 |
| AA 是原地 pull/push + 反向槽反弹，**even/odd 奇偶步** | `src/LBM/LBM2D/_flow.py:671-695`（`_fp_read_aa`）、`src/LBM/LBM2D/_flow.py:1056-1098`（`_fp_write_aa`） | OSI 声称消除的正是这种奇偶不对称 ⇒ 不能用"OSI 是 AA 的新名字"来绕过 |
| 已有单层块稀疏 `pointer(...).dense(blk)`；Taichi 1.7.4 pointer 子节点 T∈{3,6,7} 漏访需构造期拒绝 | `src/LBM/common/_snode.py:14-57` | 是"块激活"不是"块多级"；可作为块元数据/Ghost 经验的起点 |
| 稀疏语义：写入即激活块→退化稠密；padding/非 blk 倍数 nz 需守卫；`_LiveSNode` 晚放置重建树 | `docs/dev/sparse-macro-fields.md:54-139`、`docs/dev/sparse-macro-fields.md:218-281` | 多级场若沿用稀疏树，须逐条复核这些坑；"稀疏 + 热/化学"已显式不支持 |
| 配置键 `streaming_model`：`ab|ab-pattern|""`、`aa|aa-pattern`、其余 SLBM | `src/LBM/config/_config_loader.py:279-284`、`src/LBM/config/_config_validator.py:397-398` | 新 AMR 键须同时登记 schema、`_BASIC_KEYS`、文档（R49） |
| 每步 @ti.func 必须内联进单个 @ti.kernel；2D/3D/ax 同一角色同一算术 | CONTRIBUTING.md R10 / R13 | 界面 kernel + 子循环会迫使重新设计 kernel 边界，位级门需重锚（R69/R70） |
| 单位 SI、Δt 不是自由旋钮；改 Δt 必须折入入流 LU | CONTRIBUTING.md R20 | 细层 Δt/r 必须同步缩放所有 LU 入口/源项，不能只改时间步 |
| checkpoint 带 `flow_format`/`species_form` 标记 | CONTRIBUTING.md R43 | 多级 checkpoint 需加层级结构、各层场与时间戳（扩展 R43） |

**现成可复用的基础**：`common/_snode.py` 的块式 SNode 布局与块激活经验；`_activate_fluid_blocks` 的"边界 + 界面 ghost"激活思路（可类比 AMR 的 halo）；`docs/dev/sparse-macro-fields.md` 记录的 Taichi 稀疏语义与 segfault 教训；多格式分派骨架。

---

## 4 OSI 与 AA：术语澄清

**OSI 精确书目**：Kuang Ma, Yaning Wang, Maoqiang Jiang, Zhaohui Liu, "A Simple One-step Index Algorithm for Implementation of Lattice Boltzmann Method on GPU", *Computer Physics Communications* **283** (2023) 108603；DOI [10.1016/j.cpc.2022.108603](https://doi.org/10.1016/j.cpc.2022.108603)；2022-11-21 在线、2023 卷期（[Crossref](https://api.crossref.org/works/10.1016/j.cpc.2022.108603)、[OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.cpc.2022.108603)、[ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0010465522003228)）。

逐字摘要要点：single grid system；**"derived from the conventional A-B pattern"**；memory addresses fixed；streaming 由重标 (time steps, spatial coordinates, directions) 索引隐式完成；**读/写各一次**；**"does not require the synchronization of odd and even time steps"**；SoA；D3Q19 顶盖腔验证；A100 上 CUDA 8.4 / OpenACC 8.1 GLUPS；512 GPU 弱扩展效率 >0.98。Highlights 另确认 collision+streaming 融合在单步单网格完成。

| 模式 | 内存/读写 | 奇偶步 | 出处 |
|---|---|---|---|
| A-B / two-grid | 两套 PDF；奇偶步互换读写 | 需换缓冲 | [Lehmann, Computation 2022](https://www.mdpi.com/2079-3197/10/6/92) |
| One-Step Pull/Push | **双缓冲**的融合版本，≠ OSI | 随 A-B | [同上](https://www.mdpi.com/2079-3197/10/6/92)、[Wittmann 2013](https://doi.org/10.1016/j.camwa.2012.05.002) |
| A-A / in-place | 单套 PDF；奇偶步不对称 | **必须分奇偶** | Lehmann 原文："asymmetric for even and odd time steps, so it has not been widely adopted" |
| A-A 后续变体 | SSS / Esoteric Twist / Pull / Push | 各自方案 | [Geier 2017](https://doi.org/10.3390/computation5020019)、[Kummerländer 2023](https://doi.org/10.1002/cpe.7509) |
| **OSI** | 单网格、地址固定、隐式索引重标、读写各一次 | **不要奇偶同步** | [Ma et al. 2022/2023](https://doi.org/10.1016/j.cpc.2022.108603) |

**判定**：用户猜测"OSI 是 AA 更新的更普遍名称"**应否定**。理由：① 原论文自述来自 A-B；② AA 的奇偶不对称正是 OSI 声称消除的缺点，属实质差异；③ 检索 OSI 的引用文献未见把它当 AA/Esoteric/SSS 的通称；④ 本仓 AA 实现明确依赖奇偶步（见 §3）。折中表述：**OSI 是与 AA-pattern 并列的另一种单网格隐式流送实现，不是 AA 的上位概念**；它在内存效果上像 AA、在算法谱系上自称来自 A-B。置信度：中高（原论文全文为 Elsevier 付费，索引变换的具体公式未核实）。

**与本仓的关系**：本仓无 OSI 实现，且未发现 Taichi / OpenLB 的 OSI 实现（"未发现"非"不存在"）。FluidX3D 用的是 Esoteric Pull 一族，不是 OSI（[README](https://github.com/Bhaskarpsu/FluidX3D)）。OSI 与 AMR 的唯一强联系：2025 年 IBM-AMR 论文（[CPC 314](https://doi.org/10.1016/j.cpc.2025.109674)）参考文献含 OSI 原文且作者高度重叠，但摘要未写"we use OSI"，**不能断言该 AMR 求解器用了 OSI**。

---

## 5 落地方案与代价（明确建议）

### 方案 A（推荐先做）：静态两级、固定加密区、r=2、2D D2Q9 + BGK + AB 概念验证
- 把单个 dense field 拆成 level-0 全域 + 若干个 level-1 固定矩形 patch（每块仍是规则 dense field，沿用现有融合 kernel）；新增块元数据（level、父子、halo/interface mask）。
- 新增界面 kernel：细→粗平均、粗→细非平衡外推；时间循环改递归子循环（粗 1 步 / 细 2 步）。
- 验证：单圆柱绕流或顶盖腔；界面质量守恒门（点名不变量与容差地板，R32）；不同加密区位置/大小的稳定性；与均匀细网格的二阶收敛对比。
- **不做**动态 regridding / index recycling / 负载均衡（这些是 GPU-native 论文的核心复杂度）。
- 代价：数周～数月研究任务；触碰 `_evolution.py` 分派、checkpoint（R43）、配置登记（R49）、位级门重锚（R69/R70）。

### 方案 B：先做"更省算但不叫 AMR"的复用
- 用现有单层稀疏激活做局部计算/内存节省，或做**均匀加密对比**（已有 1.0 vs 0.5 mm 的 dx 对照，见 `docs/devlog/2026-10/2026-10-25.md:320`）。这是廉价替代，但不能宣称多分辨率精度；热/化学 × 稀疏目前显式不支持。

### 方案 C：动态块结构 AMR（AMReX 式）
- 全格式（2D/3D/ax）× BGK/MRT/SLBM × AB/AA × IBM/多孔/热/物种 + 动态自适应 + 负载均衡 + 守恒门。
- **AA 路径比 AB 更难**：经典 in-place 在悬挂节点/非一致块上极难；MRT/SLBM 非平衡重建需额外场；D3Q27 双精度重标定寄存器超限。
- 代价：人年级别工程；大量既有位级/守恒门被迫重锚。**不建议现在启动**。

### 关于 OSI 是否要引入
- 不为了"更现代的 AA"而引入 OSI：它不是 AA 的替代名，本仓 AA 的奇偶语义与边界/壁 stamp 已经稳定（ax AA 边界偏移已结案，CONTRIBUTING.md L02）。
- 若目标是减少 AA 的奇偶边界复杂度，OSI 是一个候选**独立模式**（新 `STREAMING_MODEL` 值），但论文公式未取得、无 Taichi 参考实现，风险高于收益；应先读全文确认索引映射与边界/bounce-back 语义，再决定是否做单格式 POC。

---

## 6 建议的门禁清单（若启动方案 A）

1. 界面质量守恒门（细→粗平均前后 Σmass 差值，容差高于差分量化地板；R32）。
2. 界面动量/通量一致性门（R30 口径：环积分 vs 面和不可混列）。
3. 子循环不变量：CFL 与声速跨层一致；Δt/r 必须同步缩放所有 LU 入口/源项（R20）。
4. 二阶收敛：加密区位置变化不污染解的收敛阶；界面反射波监控。
5. 三格式一致性（R13）：若只做 2D，须显式登记"为什么只做一处"。
6. checkpoint 多级读写（扩展 R43）+ 稀疏/热化学能力矩阵更新（R55）。
7. 热闸与预算（R92）：多级子循环会拉长单步时间，须分段跑。

---

## 7 不确定性

- OSI 原论文正文（索引映射公式、bounce-back 语义）为付费内容，未核实；"OSI 用于 2025 IBM-AMR 工作"属推断。
- "Tölke & Krafczyk 2008"精确条目未抓到；以 2006/2008 Stiebler 为准。
- ghost 层数无统一文献数字；r=2 与层级差 ≤1 有确证。
- Taichi 1.7.4 的多级 SNode 行为未实测；`docs/dev/sparse-macro-fields.md` 的坑是单层稀疏经验，不能直接外推。
- 本调研未做任何代码改动；上述可行性判断基于文献 + 代码阅读，未做概念验证实验。
