# 轴对称 LBM → LBM_ax 集成计划（仅计划，本文档不含任何 src/LBM 改动）

日期： ｜ 状态：**计划稿（未实施）**
依据：`docs/ref/` 文献精读（Reis & Phillips PRE 75/77、Zhou PRE 78、Zhang PRE 95 力格式分析、Li PRE 81）+
numpy 原型实测（`scripts/experiments/axisym_poiseuille_numpy.py`，结果见
`tests/docs/experiments/axisym_numpy_poiseuille.md`）。

> **范围声明**：按 批准的计划，本文档只列集成方案，不改动 `src/LBM` 任何代码。
> 阶段 A 的 numpy 原型已实施并跑通论文级基准；本页是阶段 B 的交付物。

> ## ⚠️ 勘误与实施结果（，必读）
>
> 本计划的期 1/期 2 已按 Zhou 2008 格式实施并 A/B 实测（实现=两个 flag 钩子 +
> `scripts/experiments/ax_zhou_format_ab.py`，完整结果见
> `tests/docs/experiments/ax_zhou_format_ab.md`），**结论为负收益，保持默认 OFF**：
>
> 1. **期 1（Guo 宏观速度修正 ρu=Σef+FΔt/2）在 legacy 体积式路径上过冲 +69~71%**——
>    体积式 G + r-ratio 的离散平衡不携带 plain-f 方案的 (1−1/(2τ)) 驱动缺额，
>    该修正只对 plain-f 模式必要，而 strict 路线 `_guo2009_flow` 家族的
>    `_guo2009_macro_local` **已经实现**了它。
> 2. **期 2（几何力）过修正 −11~−35%**——用矩重构变体独立复现 的
>    α≈0.78 双重计数结论。进一步的连续性分析：**对流几何项（−u_iu_r/r）与 θ 质量源
>    被体积式 G 形式（G=r·f + r-ratio 流送 + G 平衡）精确吸收**，本就不该显式添加；
>    黏性项 (ν/r)∂u/∂r 已被离散携带 ~78%（剩余为分辨率依赖的离散化伪影，非缺失物理项）。
>    本计划 §1.2 "F_cyl 文档承诺未兑现" 应重新表述为：**该承诺对体积式方案是多余的**
>    （plain-f 文献的先入之见），`__init_.py:62-64` 的 "added later" 应删除而非兑现。
> 3. **基线精度已经足够好**：粘度补偿（）落地后 Poiseuille 误差
>    AB_BGK −1.7e-2（AB 壁面 R_eff 效应，ν_eff 精确 0.1999）/ AB_MRT +2.0e-3 /
>    AA_BGK −4.9e-4 / AA_MRT +1.1e-3。
> 4. **Zhou 格式的价值已由 strict 路线兑现**：plain-f 风格 + 完整几何力 + Guo 耦合
>    = `_guo2009_flow` 家族（含 NEES 壁面、Rong2010 多孔、MRT），不需要第三套实现。
>
> 以下原文保留作为决策过程记录；§2.1/§2.3/§3 中与上述冲突的表述以本勘误为准。

---

## 1. LBM_ax 现状地图（集成点的精确位置）

### 1.1 已实现 vs 未实现

| 项 | 状态 | 证据 |
|---|---|---|
| 体积式 G=r·f（含 r 重标定流动、宏观 /r） | ✅ | `_core.py:27-40`（W9/E9/OPP）、`_flow.py` 各核 |
| 轴线 staggered r=(i+0.5)dx、镜面 spec_r、u_r=0 | ✅ | `_core.py:256-258,279`、`_flow.py:88-94`（AB）、AA 读侧镜像 |
| Guo 体力注入管道（8 条路径全通） | ✅ | 下表 |
| **几何源项 F_cyl（-ρu_r²/r、-ρu_ru_z/r）** | ❌ 未实现 | `_force()`（`_flow.py:699-718`）只返回 `ext_f` + 多孔阻力 |
| **黏性几何修正（ν/r·∂u_i/∂r 系）** | ❌ 未实现 | `__init_.py:63-64` "added later"（承诺未兑现） |
| **Guo 宏观速度修正 ρu = Σef + FΔt/2** | ❌ 未实现 | 宏观恢复 `_flow.py:243-247,653-657,1361-1363` 全是纯矩；而 `__init_.py:69` 文档**已写了** "[Guo velocity correction]" —— 文档与代码不一致 |
| 现有验证覆盖 | 仅 u_r≡0 稳态 Poiseuille | `tests/axisym/`（恰好让全部缺失项=0，见 §2.3） |

### 1.2 八条 Guo 注入点（未来几何源项的统一接入处）

| 路径 | `_force`/F_cyl 调用 | Guo 注入 |
|---|---|---|
| AB+BGK | `_flow.py:50` | `_flow.py:62-72` |
| AB+MRT | `_flow.py:175` | `_flow.py:177-187` |
| AA偶+BGK | `_flow.py:512` | `_flow.py:518-520` |
| AA奇+BGK | `_flow.py:624` | `_flow.py:630-633` |
| AA偶+MRT | `_flow.py:1294` | `_flow.py:1297-1307` |
| AA奇+MRT | `_flow.py:1401` | `_flow.py:1404-1414` |
| SLBM+BGK | （直接用 `ext_f`，`_slbm.py:112`；不含多孔阻力） | `_slbm.py:111-133`（动量式） |
| SLBM+MRT | （同上 `_slbm.py:304`） | `_slbm.py:303-331`（动量式） |

共享 helper：`guo_force_term_axial`（`_collision.py:57-82`，几何无关、带 (1−ω/2) margin）。
MRT 路径的 r 可整体提出（`mrt_collide_D2Q9_axial`，`_collision.py:134-148`，先 G/r 再乘回），
因此**几何源项在 BGK/MRT 两条路径的实现完全相同**——加在碰撞后、注入点处即可，不需要改矩空间。

## 2. 原型实测结论（对 ax 的直接输入）

原型在纯 numpy（f64）上按论文原样实现了 R&P07/08（源项式）与 Zhou 08（力源式）并复现论文级
Hagen–Poiseuille（详见 A 报告）。与 ax 相关的硬结论：

### 2.1 【高优先级发现】Guo margin 缺宏观速度修正 → 稳态幅度按 (1−1/(2τ)) 缩放

实测（原型对照实验）：体力驱动稳态 Poiseuille 中，Guo 格式注入但宏观恢复用纯矩 `Σef/ρ` 时，
有效驱动力 = (1−1/(2τ))·g（τ=1.1 时偏差 **45.5%**，实测 0.043630 vs 解析 0.08，且 margin=1 时精确
0.079989）。补上 `ρu = Σef + FΔt/2`（进入 feq 与 Guo 耦合项）后，幅度精确（0.0799886，误差 1.4e-4，
来自壁面离散）。

**ax 正处于这个状态**：`guo_force_term_axial` 带 margin，但所有宏观恢复（含 SLBM 的
`rho_u += e_q·r·guo_term` 路径）都不做 +FΔt/2。凡是 `ext_f`/drho 参与定常平衡的工况
（如浮力驱动、定常体积力），其稳态幅度会被系统性低估约 (1−1/(2τ))。
`__init_.py:69` 文档已承诺此修正——**兑现它属于"修文档-代码不一致"，不是新物理**。
注意 SLBM 路径（`_slbm.py:294` 类比 Guo2009 native 参考实现
`tests/axisym/strict/native_guo2009_axisym.py::macro_ghat`——它已正确实现 `+0.5*acc`，可直接对齐）。

### 2.2 轴线布置：源项式必须 axis-at-node；ax 的 staggered 是正确且应保留的

R&P 式源项含 1/y·Q 结构与大系数 (1−12ν)，配 mid-link 轴线的镜面填充非平衡矩会自激
（原型实测：axis-row 源项 200 步内 1e83 发散）；R&P 论文本身就把轴线放节点上（y=0，洛必达→S=0）。
Zhou 式力源与体积式（Guo09、ax 的 G=r·f）在 mid-link 轴线上无此问题（Zhou 论文原文即 mid-link；
原型 zhou 在 mid-link 上 ν_eff=0.200000 精确）。**结论：ax 保持现有 staggered + spec_r 不动；
这是方案选型层面的约束（若将来引入 R&P 族源项才需要 axis-at-node）。**

### 2.3 ν_eff=0.1835 vs 0.2 之谜：与 halfway 壁面无关，是 ax 内部问题

原型 clean 基线：mid-link 壁面 halfway BB 下 ν_eff 反演=0.200000（zhou，六位精确）、
R_eff=40.005（R=40）。因此 `tests/docs/experiments/axisym_slbm_poiseuille_finding.txt` 里
nu_eff=0.1835（−8.3%）**不能**归因于 halfway 壁面约定，而是 ax 内部（体积式 G 记账 / 镜面注入 /
Guo 注入差异）所致。定位手段见 §3 期1。

另注：CONTRIBUTING.md 禁令依然有效——不得给 SLBM 重构加 r-ratio（历史上破坏质量守恒）；
finding 文件中"SLBM 需要 r-ratio 壁面"的建议与该禁令冲突时，以禁令为准、走 bounce-back 路线。

### 2.4 力格式纪律（Zhang 2017 / README checklist）

轴对称源项**必须**梯形法则/半隐式积分（直接力格式被证明导出错误宏观方程）。ax 现有
`guo_force_term_axial` 的 (1−ω/2) 就是梯形格式 ✅。原型还实测：Zhou 字面格式
（θΔt + e·F/(Ke²) 直接加）在稳态同样幅度缩放——后续任何新源项进 ax 都要走统一 Guo 管道，
**不要**新开注入格式。

## 3. 分期集成方案

### 期 1（零物理改动，建议先做）：宏观速度修正 + 基线对齐

1. 在宏观恢复处实现 `ρu = Σef + F·Δt/2`（8 条路径各自的宏观点；F 用该格点当步总体力，
   含 ext_f/drho 之后的 F_cyl 一并计入；SLBM 走动量路径的对应修正如 Guo2009 native 参考实现）。
   开关：`guo_velocity_correction: bool = False` 起步（配置项），回归全绿后再默认 True。
2. 新增 ax↔原型 profile-diff 工具：跑同一组参数（nr=40, nz=20, ν=0.2, F=2e-5, 50k 步），
   将 ax 的 u(r) 与原型 `output_axisym_numpy/profile_repo_zhou.csv` 逐行对比，
   定位 ν_eff=0.1835 偏差的来源行（轴线/壁面/内部）。
3. 回归：`tests/axisym/`（含 strict/ 新套件）+ `test_smoke_ax_drho.py` 6 组合有限性/质量守恒。

### 期 2（径向流需要时）：F_cyl 几何源项

前置条件：出现 u_r≠0 的工况（注入/膨胀、液滴、密实颗粒绕流径向分量）。Poiseuille/Womersley
不需要期 2（u_r=0 时 F_cyl 恒为 0——这正是 ax 至今未暴露问题的原因）。

1. 共享 `@ti.func`：`cyl_geometric_force(rho, u, r, nu) -> F`（先只做对流几何项
   -ρu_r²/r、-ρu_ru_z/r；黏性几何修正需要速度梯度，进场 2b）。
2. 在 §1.2 八个注入点把 `F_cyl` 并入 `_force()` 返回值（BGK/MRT 天然同构，见 §1.2）。
   `ti.static` 开关门控（`geometric_source: bool`，默认 False 保持现行为）。
3. 期 2b（黏性几何修正）：需要 ∂u/∂r。两条路线：
   a. Zhou08 式矩重构（原型 `source` 里 Eqs.51-52：非平衡矩 + 一个 ∂u_r/∂x FD，无新场）——推荐，
      与 numpy 原型逐行同构、已验证；
   b. 中心差分全场（需邻域读，破坏 kernel 局部性，与 CONTRIBUTING.md 融合核原则冲突）。
4. 验证：Womersley 或径向 MMS（manufactured solution）pytest（slow 标记）；
   原型已有 numpy 参考实现可做 oracle（`run_case` 直接产出解析对照）。

### 期 3（文档与守护）

1. `__init_.py` docstring：兑现或删除 "added later"；修正 r = i·dr 过时描述（实际 (i+0.5)dx）。
2. CONTRIBUTING.md 增补：Guo 速度修正条目、力格式纪律（所有轴对称源项走统一 Guo 管道）、
   轴线布置约束（源项式→axis-at-node，体积/力源式→mid-link）。
3. 回归守护：把原型判据固化为 pytest（slow）：ax Poiseuille `R²≥0.9999`、
   `|umax/解析−1|≤1%`、`|ν_eff/ν−1|≤0.5%`（期 1 完成后应远优于该限）。
4. 与并行 `tests/axisym/strict/`（native Guo 2009 系列）的关系：本计划的期 2 几何源项
   与 Guo09 的 G_i forcing 在宏观层面等价（三方案恢复同一轴对称 NS）；strict/ 套件继续作为
   Guo09 路线的参考实现，ax 内核若按期 2 接入 Zhou08 式矩重构，需增加与 native_guo2009
   参考实现的周期轨迹一致性测试（`native_axisym_aa_diagnostics.compare_periodic_trajectory` 已有）。

## 4. 工程约束清单

- CC<30 复杂度门禁、ruff/mypy（仅 src/tests 受门禁，scripts/ 原型不受但保持整洁）。
- f32：ax 是 f32，原型是 f64；判据按 f32 可达水平制定（≤1% 足够宽松，原型 zhou 达 2.7e-4）。
- 2D Taichi JIT 便宜（秒级-分钟级）；遵守"多 solver 实例分进程"的 Windows LLVM 约定。
- 所有 8 条路径逐一 smoke（复用 `test_smoke_ax_drho.py` 模式）。
- **明确不做**：多相（真 Chen 2019 缺失；Liang 2019 在库可选后续）、ET 模式、
  AA NEE 0.3–0.7% 已知时滞（Womersley 相位敏感场景建议 AB）、SLBM 重构 r-ratio（禁令）。

## 5. 结论

- ax 的体积式骨架与注入管道是对的、齐的；缺的是三件明确、局部、可开关的小改动：
  ①宏观速度 +FΔt/2 修正（文档已承诺）、②F_cyl 对流几何项（8 注入点统一并入 `_force()`）、
  ③黏性几何修正（建议 Zhou08 矩重构式）。期 1 零物理风险可先行；期 2 等径向流需求触发；
  原型（numpy，已论文级）作为永续 oracle 与回归基准。
