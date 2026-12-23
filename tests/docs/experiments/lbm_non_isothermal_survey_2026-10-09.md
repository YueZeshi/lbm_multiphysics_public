# 调研：非等温温度场→流场在 LBM 里怎么做，我们能不能实现（含多孔介质）

Date:.  Branch `develop` @ `97063643`.
目的：为 AX「生物质热厚颗粒热解」补上"温度/产气→流场"的耦合，使内部升温速率更接近实验。
本文件 = 调研 + 可行性判定 + 实现顺序；实现与算例复跑是后续轮次（已立目标）。

## 0. 文献里其实有四族做法，别混

| 族 | 代表文献 | 温度进入哪里 | 代价 / 适用 |
|---|---|---|---|
| **(1) Boussinesq 浮力体力** | [One-step SLBM of thermal flows under the Boussinesq approximation, PRE 108 045305](http://harvest.aps.org/v2/journals/articles/10.1103/PhysRevE.108.045305/fulltext)；[Darcy number effects on natural convection around a porous cylinder, PMC11897185](https://pmc.ncbi.nlm.nih.gov/articles/PMC11897185/) | 不进平衡态：`F = ρ g β (T − T_ref)` 作体力（Guo 力项 / 平移速度 `u_s = u + F/(2ρ)`） | **最便宜、最稳**；但只在**有重力**的自然对流里是主机制 |
| **(2) 平衡态里带温度（TDW/TDV）** | [Philippi et al., physics/0506064](https://ar5iv.labs.arxiv.org/html/physics/0506064)；[Feng–Sagaut–Tao, JCP 2015](https://www.sciencedirect.com/science/article/abs/pii/S0021999115005926)；[Parametric LBM, arXiv:1402.5487](https://arxiv.org/pdf/1402.5487v1) | **进平衡态**：`f^eq = (e^{−C²}/π^{D/2})(m/2kT)^{D/2} Σ_θ a^eq_θ Ψ_θ`，`C = (m/2kT)^{1/2} c`；等价地 `cs²(T) = RT` 的**温度相关权重**（TDW）或**温度相关速度**（TDV） | 这就是你说的"把温度放进平衡态、用 u_s/温度表示密度变化"那一族。但：TDV 让粒子数密度 `n` 依赖 T（论文自称宏观行为 **"still in progress"**）；TDW 需要**随 T 变的权重/声速** ⇒ 换格子/换平衡态；且文献自述热 LBM 的稳定性受**局部速度**限制（Lallemand–Luo 的经典评述） |
| **(3) 双分布（能量另开一套分布）** | He et al. 两分布模型（`f` 管流动、`g` 管内能，粘性耗散耦合） | 不进动量平衡态：能量由第二套分布 + `g^eq` 承担 | **我们已经有这一半**：TF/TS 的标量 LBM 就是能量场，而且**已经有两套温度场**（LTNE） |
| **(4) 低马赫 + 体积源/压力演化** | 热解 CFD 的正统做法：[Cuervo Rodriguez 学位论文](https://hal.univ-lorraine.fr/tel-01754596v1/preview/DDOC_T_2015_0300_CUERVO_RODRIGUEZ.pdf) 的颗粒内压力方程 `∂P/∂t = (RT/ε)[Σ_i (1/M_i) ∂ρ_i/∂t − …]`；[Energy & Fuels 综述性算例](https://pubs.acs.org/doi/pdf/10.1021/acs.energyfuels.5c04362) | 不进平衡态：**多孔动量方程 + 理想气体密度 ρ = PM/(RT) + 质量源**，体积响应由**压力演化/投影**给出 ⇒ `div u = mdot/ρ_g(T) + (1/ρ)Dρ/Dt|_T` | 物理上**正是热解该用的**（产气→压力→对流，把焓带走）；代价 = 需要投影/压力求解器 |

**多孔介质那一侧**：文献的标准组合 = **Darcy/Forchheimer/Brinkman 动量 + LTNE（两温度）能量 + 界面换热项**。
代表：[TRT-LBM for convective heat transfer in porous media under LTNE, Langmuir](https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/10.1021/acs.langmuir.6c00187)（TRT + 双温度）、
[IITI 学位论文的 LTNE 方程组](https://dspace.iiti.ac.in/bitstream/123456789/1213/1/Th_139_VIJAYBABU_1501103003_Ph.D_Thesis.pdf)。
**热解颗粒尺度**的最近工作：[Mechanisms of heat and mass transfer regulation in biomass particle arrays
during pyrolysis: a lattice Boltzmann study, ATE](https://www.sciencedirect.com/science/article/abs/pii/S135943112602764X)（LBM+生物质热解+传热传质）、
[ACS Sustainable Chem. Eng. 高分辨颗粒尺度热解](https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/pdf/10.1021/acssuschemeng.6b01020)、
[Energy & Fuels 颗粒级快速热解工况预测](https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/pdf/10.1021/acs.energyfuels.6b02445)、
[单颗粒热解-气化的辐射效应](https://efre2026.hcei.ru/upload/iblock/f60/u8j961xqbp64kptayynr1ajvg67qrrqz/N4-O-034301.pdf)。

## 1. 我们求解器的现状对照（自带前几轮实测）

| 位置 | 现状 |
|---|---|
| 能量侧 | **已有**：TF/TS 标量 LBM（= 双分布的"第二套分布"半边） |
| 多孔界面换热 | **已有**：`exchangeSurface` / `exchangeCoef`（= LTNE 的界面项） |
| 多孔阻力 | **已有**：`porousModel: darcy-high` + `darcy: 6.0e10`（+ dragSeed/exact-integrator 车道） |
| 产气质量源 | **已有**：`drho` 严格路径默认 ON（零动量、各向同性注入） |
| 产气体积→密度 | **半有**：`_rho_phys = ρ_lat·P0/(R·T)` 只用于"质量→密度"换算（= OF 的 `div u = mdot/ρ_g(T)`） |
| 密度↔温度 | **无**：`eos` 在 AB-strict 上惰性、ρ 从不按 T 闭合、无浮力 |
| "膨胀"体力 | **有但不可用**：`thermalPressure.TRef`（实测：生产算例 t=1.25 s NaN、小夹具 20 步、**多孔不救**，见 `ax_thermal_expansion_vs_flow.md`） |
| 体积投影 | **默认 OFF**：`pyroVolumeProjection`（产气半边；DT=5e-3 下 t=25 s NaN，见 `ax_pyro_volume_projection_dt_envelope.md`） |

⇒ **多孔这一侧我们几乎齐了**（阻力 + LTNE + 源项），缺的**只有"密度随 T/产气变化并反过来驱动流动"**这
一条 —— 与文献对照，缺的正是第 (4) 族的"压力/体积响应"。

## 2. 可行性判定（三选一 + 多孔）

- **路线 1（推荐）= 体积源 + 理想气体密度 + 不可压投影**（= 第 (4) 族，热解文献的正统做法）。
  物理机制：颗粒内产气 → `div u = mdot/ρ_g(T)`，**气体被强制排出**，对流把焓带出内区（也让挥发分
  更快离开反应区），并在多孔介质里由 Darcy 阻力把速度限制在 Darcy 尺度 ⇒ 内部升温**变慢**。
  骨**架已有**（源项 + `ρ_g(T)` 换算 + 投影的一半）；难点 = ①投影在 DT=5e-3 下的稳定性（实测 NaN，
  需诊断是迭代数/边界处理还是 DT 分辨率）②**热膨胀半边**（`(1/ρ)Dρ/Dt|_T`）③与 Darcy 阻力项的
  相容（源项与阻力必须在同一个动量口径上，否则 sin-源会被阻力吃掉或放大）。
  可行度：**中高**，工作量最大，但**唯一与实验对得上的机制**。
- **路线 2（便宜、作为对照腿）= Boussinesq 浮力体力**：`F = ρ g β (T−T_ref)` 走 `ext_f`/`_acceleration`。
  一个体力项 + 一道门，**按构造稳定**（幅度由 `g` 控制，不会像 `cs²∇(ρ(1−θ))` 那样每步注入 O(0.1) LU）。
  但 12.7 mm 颗粒内热解的主机制是**产气压力驱动的对流**而非浮力 ⇒ 对"升温变慢"的贡献需**实测判定**，
  不预设。可行度：**高**（可作为第一条落地物 + 对照）。
- **路线 3（不做）= 把温度放进平衡态（TDW/TDV、`cs²(T)`）**：需要换格子/换平衡态，且热 LBM 的高 u
  不稳定是文献里的未解难题；我们是**定格点不可压**求解器，做它等于重写流动求解器。**登记为不做**，
  除非将来要模拟强可压/高声速过程。

## 3. 与"让热解升温慢下来、更像实验"的关系（为什么这条线能对上）

我们的现状**系统性地弱化了对流带焓**：产气只加密度（**零动量**）、体积位移**默认关**、热膨胀**不存在**
⇒ 内区被"困住"，升温偏快。文献里颗粒内产气→压力→**强制对流**正是把热带走的通道。
所以路线 1 不只是"更完整"，它是**把这个偏差的方向改正**：加体积源 ⇒ 内区气体被排出 ⇒ 有效输运变
对流主导 ⇒ 升温曲线变缓。

## 4. 下一步（实现顺序，已立目标）

1. **诊断投影不稳**：`pyroVolumeProjection` 在 DT=5e-3 下 NaN 的成因（Jacobi 迭代数 / 边界 / DT 分辨率），
   用同一 canary 做 A/B；先在小夹具上把它做稳（含多孔）。
2. **补热膨胀半边**：让 ρ 显式依赖 T（或等价地给 `div u` 加 `(1/ρ)Dρ/Dt|_T` 项），与产气半边同一口径。
3. **多孔相容**：源项与 Darcy/Forchheimer 阻力在同一动量口径上验证（含 `darcy-high` 6e10）。
4. **算例复跑**：AX 热厚颗粒热解算例 A/B（OFF vs armed），报 `T_c(t)`、`solid`、`te10` 与实验锚点
   （Park 688 K 中心-壳层梯度、`ax_thick_particle_darcy_high.md` 的 te10 = 255 s 口径）。
5. **路线 2 对照腿**：Boussinesq 浮力在同算例上的贡献，判定其是否可忽略（诚实登记）。
6. 全程：默认路径**位级不变** + 新门钉住契约 + 读数绑 commit（仓规）。

## 5. 引用（本报告用到的全部 URL）

- 热 LBM 平衡态带温度：<https://ar5iv.labs.arxiv.org/html/physics/0506064>
- 标准格子上的热可压 LBM：<https://www.sciencedirect.com/science/article/abs/pii/S0021999115005926>
- 参数化 LBM（变密度/变粘）：<https://arxiv.org/pdf/1402.5487v1>
- Boussinesq 一步 SLBM：<http://harvest.aps.org/v2/journals/articles/10.1103/PhysRevE.108.045305/fulltext>
- LBM 综述（平衡态作为宏观速度的泛函）：<https://onlinelibrary.wiley.com/doi/pdfdirect/10.1029/2008RG000263>
- 多孔自然对流（Darcy 数）：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11897185/>
- TRT-LBM + LTNE 多孔对流换热：<https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/10.1021/acs.langmuir.6c00187>
- LTNE 方程组（学位论文）：<https://dspace.iiti.ac.in/bitstream/123456789/1213/1/Th_139_VIJAYBABU_1501103003_Ph.D_Thesis.pdf>
- 热解颗粒内压力演化（学位论文）：<https://hal.univ-lorraine.fr/tel-01754596v1/preview/DDOC_T_2015_0300_CUERVO_RODRIGUEZ.pdf>
- 生物质颗粒阵列热解的 LBM 研究：<https://www.sciencedirect.com/science/article/abs/pii/S135943112602764X>
- 高分辨颗粒尺度热解：<https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/pdf/10.1021/acssuschemeng.6b01020>
- 颗粒级快速热解工况预测：<https://pubs-acs-org-443.webvpna.lzu.edu.cn/doi/pdf/10.1021/acs.energyfuels.6b02445>
- 单颗粒热解-气化辐射效应：<https://efre2026.hcei.ru/upload/iblock/f60/u8j961xqbp64kptayynr1ajvg67qrrqz/N4-O-034301.pdf>
- 生物质颗粒演化（收缩/转化）：<https://core.ac.uk/download/595567991.pdf>
