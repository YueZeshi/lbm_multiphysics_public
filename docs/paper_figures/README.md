# 论文/报告候选图库（publication-grade figures）

**整理日期**： ｜ **数量**：38 张（37 张位图 + 1 张 GIF）｜ **体积**：约 19 MB

本目录把散落在仓库各处（`_tmp/`、`_viz_*/`、`docs/audit/`、`data/benchmark/`、
`tests/docs/experiments/figs/`、`docs/figures/`、仓库根目录）中**适合写进文档 /
论文 / 报告**的图集中到一处，统一命名（字母分组 + 编号），每张配**内容描述**与
**建议图题（英文）**，便于直接引用。

- 命名规则：`<组号><序号>_<内容>.png`，组号见下。
- 所有图均为**副本**；原始文件仍在原处（个别超大图已降采样到 1600 px 宽并压平
  透明通道，原图保留在 `docs/figures/`）。
- 复刻/重新生成：`_tmp/pack_paper_figures.py`（幂等，重跑即刷新副本）。
- ⚠️ 标注"**已登记缺陷/开放项**"的图，其数值结论尚未结案，引用时请连同限定一起写。

---

## A. 受限层流圆射流（ax strict 路径检验， ~ 10-15）

基础工况：2 mm 中心喷口 / 15 mm 半径圆管，Re = 12.5（层流），强受限，
151 × 1500 格（dx = 0.1 mm），50 万步。这是后续"射流 + 多孔介质耦合"课题的基线算例。

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `A01_jet_flowfield_final.png` | 六面板终版：全流域 u_z + 分区、近场 zoom、\|v\| + 流线、u_r（壁面卷吸/回流）、轴线衰减、剖面族、密度场（含喷口角点 ρ 伪影标注） | Confined laminar round jet (2 mm nozzle, 15 mm-radius tube, Re = 12.5): full-field axial velocity with zone partition, near-field zoom, velocity magnitude with streamlines, radial velocity showing wall entrainment/recirculation, centerline decay, profile family, and density field |
| `A02_jet_long_domain_150mm.png` | 150 mm 长程流场（`outlet_pressure` 出口版，收口已消除）：射流在 ~20–50 mm 内衰减并被管壁夹持，远场退化为弱循环管流 | Long-domain (150 mm) confined jet: jet core penetration, wall confinement and far-field weak recirculation |
| `A03_jet_units_similarity.png` | 物理 ↔ 格点单位链相似缩放：SI / 缩放律 / LU 三栏 + 不变量核对 + Mach 代价权衡（Re 唯一必须匹配；Ma 用 0.5% 人工可压误差换 36× 算力） | Lattice-unit similarity scaling chain: SI ↔ scaling-law ↔ LU columns, invariant audit, and the Mach-number cost trade-off |
| `A04_jet_velocity_section.png` | 速度截面随入口距离演化：u_z(r,z) 全场热力图 + 5 个站位径向剖面 + 中心线与截面面积平均速度随 z；标注喷口下游 ~2 U₀ 的 vena contracta 收缩峰 | Axial-velocity cross-section evolution with distance from the inlet: field heatmap, radial profiles at selected stations, and centerline/area-averaged velocity decay |
| `A05_jet_flux_conservation.png` | ✅ ** 已结案**（原标「已登记缺陷/开放项」）。控制体通量守恒诊断：沿程 Q(z)/Q_in 单调爬到出口 **1.219**。判决 = **未完成的瞬态填充残差，不是内部源**：算例只跑了 2.96 % 个流动周期（10.67 s / 360 s），域内质量台账显示存量变化 −0.0066 %（钉住不动），盈余全部住在远端环隙而 z ≥ 75 mm 近壁回流尚未翻过来 | Control-volume audit: cross-section flux ratio vs axial position (outlet surplus +21.9%) — **adjudicated as an unfinished transient fill** (2.96 % of one flow-through; domain inventory flat at −0.0066 %), not an interior source |
| `A06_jet_massflux_evolution.png` | ✅ ** 已结案**（原标「已登记缺陷/开放项」）。沿程质量通量演化 + 固定站点盈余随时间变化。**原结论「50 万步后盈余几乎不松弛 ⇒ 准稳态源」已作废**：那用了错误的时间尺度（10.7 s 相对粘性时间是长的，相对 360 s 的流动周期只有 3 %）。同族稳态探针跑到 1.25 个流动周期时发展段跨度仅 **0.2366 %** | Along-axis mass-flux evolution — **the earlier "quasi-steady source" reading is retracted** (wrong time scale: 10.7 s is 3 % of one flow-through); the steady probe at 1.25 flow-through measures a 0.24 % developed span |
| `A07_jet_longtime_evolution.gif` | 50 万步长时演化动画（非线性/幂律配色 + 每帧线性对照条） | Long-time evolution of the confined jet over 500 k steps (animation) |

**配套文档**：`docs/audit/jet_confined_laminar_validation.md`（完整检验报告）。

---

## B. NACA 0012 翼型极曲线（IBM 直接力，低 Re 验证）

⚠️ **方法学限定**：Re = U₀·c/ν 受 BGK/MRT 稳定性墙约束（τ→0.5 崩），本沙箱实际
**Re ≈ 3×10² – 7×10²**。这是"经验证的低 Re 极曲线"，**不能当作 Re ~ 10⁶ 全尺寸
极曲线**阅读（低 Re 失速更早、Cl_max 更低）。IBM 力路径与圆柱 Cd 探针同源：
`f_ibm` 是网格场、全场求和；`W = guo_factor` 必须最后一次 `set_viscosity` 后从
求解器读。

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `B01_airfoil_polar_full_sweep.png` | Cl / Cd 随攻角 α 的极曲线（攻角扫描 + 失速检测）；含 α = 0 零升力对称性自检 | NACA 0012 polar (Cl, Cd vs angle of attack) at validated low Reynolds number, 2D IBM direct forcing |
| `B02_airfoil_vorticity_attached_vs_stall.png` | 涡量场对比：最佳升阻比攻角（附着流）vs 最深失速攻角（分离流），Re = 300 | Vorticity field at the best lift-to-drag angle (attached) and the deepest stalled angle (separated) |
| `B03_airfoil_vs_experiment.png` | 与实验数据对比 | Comparison with experimental polar data |

---

## C. 圆柱绕流 V&V / 卡门涡街（IBM 扩散界面 vs 固体掩码）

两条**机制独立**的力测量路线互为交叉验证：IBM 扩散界面 vs 固体掩码阶梯反弹 + MEA。
判据量 Cd / Cl / St 与文献无 confinement 参考带对比；两路线均值互差 3.1%(Re=20) /
1.7%(Re=100)。回归门：`tests/flow/test_ibm_cylinder_guard.py`。

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `C01_cylinder_ibm_vorticity_re100.png` | IBM 扩散界面圆柱 Re = 100 涡量场（卡门涡街） | Vorticity field around a cylinder at Re = 100 (IBM diffusive-interface route): Kármán vortex street |
| `C02_cylinder_clcd_timeseries_re100.png` | Cl / Cd 时间序列（Re = 100 涡街周期振荡） | Lift and drag coefficient time series at Re = 100 (vortex-shedding oscillation) |
| `C03_cylinder_solid_vorticity_re20.png` | 固体掩码圆柱 Re = 20 定常尾迹涡量（ steady wake，无涡街） | Steady wake behind a cylinder at Re = 20 (solid-mask bounce-back route) |
| `C04_karman_panel.png` | 卡门涡街多面板汇总 | Kármán vortex street: multi-panel summary |
| `C05_karman_boundary_zoom.png` | 涡街 / 圆柱近边界放大 | Near-boundary zoom of the vortex street |

**配套文档**：`tests/docs/experiments/lbm2d_cylinder_vv.md`。

---

## D. 轴对称 688 K 热解基准（LBM vs OpenFOAM）

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `D01_bench_vs_openfoam_688k.png` | LBM 与 OpenFOAM 在 688 K 算例上的定量对比（温度 / 组分 / 失重曲线） | Quantitative benchmark of the axisymmetric solver against OpenFOAM (688 K case): temperature, species and mass-loss curves |
| `D02_fields_snapshot_688k.png` | 多物理场快照（温度、组分、速度） | Multiphysics field snapshot (temperature, species, velocity) |
| `D03_ax688_field_snapshots.png` | 688 K 轴对称流场快照 | Axisymmetric flow-field snapshots (688 K) |
| `D04_ax688_quantitative.png` | 688 K 算例定量曲线 | Quantitative curves for the 688 K axisymmetric case |
| `D05_mesh_convergence_ax.png` | ax 算例网格无关性：L1–L4 四级 + L4loc 局部加密 + Richardson 外推。**产率类指标末两级收敛到 0.1% 内**（观测收敛阶 p ≈ 4.9）；瞬态温度类指标末两级差 0.7–2.2% | Grid-independence study of the axisymmetric case (four refinement levels + local refinement + Richardson extrapolation) |
| `D06_flow_only_steady.png` | 纯流动定态场（flow-only） | Steady flow-only field |
| `D07_tga_char_yield.png` | TGA 腿 焦炭产率曲线 | Char yield curves (TGA leg) |

**配套文档**：`mesh_convergence_ax/mesh_convergence.md`、
`tests/docs/experiments/ax688_flow_attribution.md`。

---

## E. 射流参数探索（Re 阶梯 / 扩张半角 / 多孔床）

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `E01_jet_angle_vs_re.png` | 射流扩张半角随 Re 的变化 | Jet spreading half-angle vs Reynolds number |
| `E02_jet_reynolds_ladder.png` | Re 阶梯流场对比 | Flow fields across the Reynolds-number ladder |
| `E03_jet_angle_convergence.png` | 半角收敛性 | Convergence of the jet spreading angle |
| `E04_jet_cone_development.png` | 射流锥（剪切层）发展 | Development of the jet shear-layer cone |
| `E05_jet_bed_case1_flowfield.png` | 射流 + 多孔床 case 1 流场 | Jet impinging on a porous bed: flow field |

---

## F. 2D 教科书基准（V&V）

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `F01_poiseuille.png` | Poiseuille 抛物线剖面（中心线 2× 关系、形状 R² ≥ 0.9966） | Poiseuille profile validation (parabolic shape, 2× centerline-to-mean ratio) |
| `F02_lid_driven_cavity.png` | 顶盖驱动空腔（对照 Ghia 等基准解） | Lid-driven cavity flow benchmark |
| `F03_taylor_green_decay.png` | Taylor–Green 涡衰减（实测 ν_eff/ν = 1.000，粘度通路精确） | Taylor–Green vortex decay (measured effective viscosity matches input exactly) |
| `F04_diffusion.png` | 标量扩散基准 | Scalar diffusion benchmark |

**配套文档**：`tests/docs/experiments/2d_theory_benchmark.md`、
`benchmarks/vv2d/`。

---

## G. 方法学 / 求解器架构示意

⚠️ 这 5 张已从 2048 × 2048 原始渲染降采样到 1600 px 宽并压平透明通道以控制体积；
**原始高分辨率版本在 `docs/figures/`**。

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `G01_lattice_velocity_sets.png` | 格子速度集（D2Q9 / D3Q19 等）示意 | Lattice velocity sets (D2Q9, D3Q19) |
| `G02_bgk_vs_mrt.png` | BGK 单松弛 vs MRT 多松弛碰撞模型对比 | Single-relaxation (BGK) vs multi-relaxation-time (MRT) collision models |
| `G03_boundary_nee.png` | 边界非平衡外推（NEE）处理示意 | Non-equilibrium extrapolation (NEE) boundary treatment |
| `G04_solver_architecture.png` | 求解器整体架构 | Solver architecture |
| `G05_axisymmetric_packed_bed.png` | 轴对称填充床算例示意 | Axisymmetric packed-bed configuration |

---

## H. 爬流球 / 交叉格式（ax vs 2D-3D）

| 文件 | 内容 | 建议图题 |
|---|---|---|
| `H01_sphere_creeping_flow.png` | 爬流球绕流（Re ≈ 0.08，对照 Haberman–Sayre 解析解）。**如实登记**：φ4 粗格界面读数偏高（D/D_HS ≈ 1.18–1.40），细腿两把独立尺子互差随分辨率从 15.7% 收到 4.6% | Creeping flow past a sphere (Re ≈ 0.08) benchmarked against the Haberman–Sayre solution |
| `H02_ax_vs_2d3d_axis_compare.png` | ax 与 2D/3D 路径轴线量对比（交叉格式一致性） | Cross-format consistency: axisymmetric vs 2D/3D solver paths |

**配套文档**：`tests/docs/experiments/ibm_3d_ax_wiring.md`、
`docs/audit/ax_3d_cross_format.md`。

---

## 引用注意

1. **A05 / A06 的「开放缺陷」标注已于 撤销**。沿程 ~22 % 盈余经域内质量台账
   判决为**未完成的瞬态填充残差，不是内部源，也不是速度入口 ES 泄漏**（那条量化嫌疑
   同案撤销；结构性判断仍成立）。理由链：算例只跑了 **2.96 % 个流动周期**
   （10.67 s / 360 s）；存量变化 **−0.0066 %** 钉住不动；稳态探针在 1.25 个流动周期时
   发展段跨度仅 **0.2366 %**；盈余全部住远端环隙且 z ≥ 75 mm 近壁回流尚未翻过来。
   判决全文：`tests/docs/experiments/jet_surplus_verdict.md`。
   远场通量与速度绝对水平**仍不作为定量依据**，但理由改为「定态未到（需 ≥ 3 个流动周期
   ≈ 1.1e7 步，CPU 不可达）」——要求的是算力，不是改代码。速度形态（远场为管流剖面、
   不趋于 0）可信。
2. **B 组是低 Re 极曲线**（Re ≈ 3×10²–7×10²），不是全尺寸极曲线。
3. **D 组为 688 K 热解基准**（LBM vs OpenFOAM）；产率类指标已网格收敛（≤0.1%），
   瞬态温度类指标网格敏感性 0.7–2.2%。
4. **H01 的 φ4 粗格界面读数系统性偏高**，定量对标需更高分辨率。
