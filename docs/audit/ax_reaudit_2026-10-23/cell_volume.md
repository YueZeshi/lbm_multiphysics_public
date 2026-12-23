# ax 环形单元体积（2πr·dx²）与 r 加权记账审计

- 日期：
- 范围：ax + AB 流送 + BGK（`src/LBM/LBM_ax/*.py`、`src/LBM/common/*.py` 的 ax 分支、`src/LBM/sampling.py` 的 ax 环加权、`src/LBM/app.py` 的 ax 表面/体积路径）
- 树：HEAD `d3b5555f`（工作树有 22 个改动：另一会话正在加 `flowProperties.viscosity.basis: kinematic|dynamic` 臂）。**本文所有行号绑这棵树**；`_flow.py/_core.py/_io.py/_config_loader.py` 正在被另一会话编辑，行号会漂移，引用时先按符号名定位。
- 只信代码：结论全部来自源码行、真求解器探针、`git ls-files configs benchmarks` 语料统计，注释/docstring 只用于「它声称什么」的对照。
- 新门：`tests/axisym/test_ax_cell_volume_book.py`（14 条，默认道 **14 passed, 8.04 s**，见 §6）。

> **勘误 2026-11-01（新树 `02dcf562` + 工作树；正文 §6 保持 2026-10-23 读数不变，按 R72）**。
> §6 里 `test_r_weighting_census_requires_registration` 的「163 个 r 记号 / 48 个 2π 记号 / 15 个
> 有命中文件」与 `test_census_detects_an_unregistered_station` 的「98 → 99」是 2026-10-23 树的读数。
> 之后再经过 5c302959（注释与 docstring 精简 51.7 %）、c78bd802、d369346e、44f0be9a，以及
> `_slbm.py` 合并进 `__init__.py`——普查读的是**源码文本**（含注释/docstring），逐文件计数因此漂移。
> 当前树实测 **147 个 r / 55 个 2π / 16 个有命中文件**：`_flow.py` 104（r）、`app.py` 0/32（2π）、
> `sdf.py` 0/3（新文件，首次登记）、`__init__.py` 2、`_io.py` 0/1、`sampling.py` 7/4、`_step_sources.py` 19、
> `_core.py` 8、`_collision.py` 2、`_evolution.py` 1、`common/_ibm.py` 4/3、`GEO/{_mesh_measures,_plic,
> _surface_area,_volume_fraction}` 0/{2,2,4,4}；`_slbm.py` 现 0/0 已从 `_CENSUS` 移除（文件仍在，只是不再含
> r 记号）。`_CENSUS` 与两条 `sum` 断言已按实测重钉；门仍带非空腿（文件 ≥35、源码字节 >200 000、r 与 2π
> 两类计数都非零）。
>
> **勘误 2026-11-05（`e60fd054` 之后）**。3D `analyticSphere` 表面面积簿从「斐波那契采样 + 最近下角格」
> 换成**解析逐格球面片积分**（`GEO/_volume_fraction.py::cartesian_sphere_patch_areas`，见 README §7.18），
> 两个文件的 2π 记号数因此对调式漂移：`GEO/_volume_fraction.py` 0/4 → **0/7**（圆弧角测度与面板积分里的 π），
> `src/LBM/app.py` 0/32 → **0/29**（退役的采样器删掉了三处 π）。全仓 `Σ r = 147 / Σ 2π = 55` **不变**，
> 所以总量口径没变、只是站点搬家；`_CENSUS` 已按实测重钉。这条不是 ax 记账的变化，是普查登记表跟着代码走。

## 0 结论摘要（按用户的两个怀疑）

**怀疑②「ax 格子实际体积随 r 线性升高，检查是否考虑了」——是，考虑了，而且口径自洽。**

1. **体积元只有一个定义**：`r_field[i] = (i+0.5)·dx`（`_core.py:789-791`），环体积 `2π·r·dx²`；轴向均匀时 `Σ_i 2πr_i dx²·nz = π(nr dx)²(nz dx)`（实测 f32 相对误差 2.8e-8）。
2. **内核不乘 2π，而是乘 r**：分布量存 `G = r·f`（`_core.py:1481-1486` 初始化、`_flow.py:1177` 质量源注入、`_evolution.py:168`）、标量存 `H = r·φ`（`_step_sources.py:1266/1698/2454-2465`、`_collision.py:161`），宏观恢复除 r（`_flow.py:669`、`:1461`、`_collision.py:187`、`_chemical.py:109`）。2π·dx² 是**所有格子共有的常数因子**，只在 host 端汇总时乘一次（`sampling.py:471/557/661`、`app.py` 表面路径）。⇒ 内核省掉 2π 是对的，不是漏乘。
3. **全局积分没有漏 2πr**：`global_integral`、`source_integral`、轴向面通量、IBM 合力四处都乘 `2πr`（§2.3/§2.8）。唯一不乘的是**诊断口** `_io.wall_momentum_flux`（返 G 单位，docstring 要求调用方自己乘 `2π(r_face/r_iw)`）——它不是账。
4. **轴心 r=0 不存在**：轴行 `r = dx/2`，`1/r` 有限（`1/r_lu = 2`）；几何重构项 `1/(6 r_lu) ≤ 1/3`，实测轴行读回 **0.25 LU**（默认 ν=1/6）。生产路径由 `init_flow_strict` 的 `G = geq − 0.5·source`（`_flow.py:905`）写入 `u0r = −1/(6 r_lu)` 的静止不动点抵消（`tests/axisym/test_ax_rest_state_is_a_fixed_point.py` 已钉）。

**怀疑①「有的物理量和网格体积需要乘，但被冻结了，需要放开」——分两类：per-total-volume 的强度量本来就不用乘 r；真正的体积账冻结项有 4 条，其中 2 条建议放开（§4）。**

5. **固体/交换/辐射都是 per-total-volume**：`solid=(1−ε)·occ`、`rhos=ρ_s·occ`、`SAV_field=SAV·occ`（`common/_shared_io.py:1307-1335`），辐射面存 `S/V·dx`（`:1368-1403`）——它们乘的是环体积，**不需要再乘 r**；标量源也按每总体积除 `cp_s(T)·rhos(t)`（`_step_sources.py:2163-2182`），与唯一一处 `r·dS` 注入（`:318`）配对。
6. **冻结量不是「漏乘体积」，是口径选择**：`rhos_ref`（t=0 快照）、`coefDarcy=Dc·dx²`、`porosity/solid`、`_p_rho_g_ref`、`TS_radiation_surface` —— 逐条登记在 §3，都有代码级来源，其中 3 条已有 loader 放开键且被真配置用过（约 17 份）。
7. **真正建议放开的（按影响排序）**：(a) `fluidCapacityVolumetric` 默认 OFF ⇒ 多孔区气体热容按整格气体算，ε=0.4 时高估 **2.5×**（6 份配置已打开）——**工作树里已按本报告 §4(a) 翻开**（`_core.py:513-525`，`DEFAULT CHANGED`，未提交；HEAD 仍是 False， 之前归档的腿全是旧口径）；(b) 辐射 **band** 支缺 `solid/occ` 权重 ⇒ 同一层内低固体格的单位质量辐射偏高（surface 支已于 按 `solid_i·V_i` 分 share，band 没跟）；(c) `rhos_ref` 冻结与三个固体源的瞬时 `rhos` 混账（已验证是 736 K 下 129 vs 630 的两本账），放开键存在但默认不放开；(d) `_io.wall_momentum_flux` 诊断口把 2πr 推给调用方，易错（非账）。

### 0.5 task 点名的五问直答

| # | 问题 | 结论 | 依据 |
|---|---|---|---|
| ① | 辐射 `analyticSphere` 是否用 `2πr·dx²`；`rad_surf/dx` 是否与 `S/V·dx` 存法一致；`band` 的 `_border_layer_sv` 在 ax 上是否该有 r 权重 | 体积**是** `2πr·dx²`；存 `S/V·dx` + 用点除 dx **自洽**；`band` 的 `sv=a_s·layer/dx` **不需要 r**（它是 per-volume 强度量），但**缺 solid/occ 权重**（surface 支已按 `solid_i·V_i` 修正，band 没跟） | `app.py:1490/1513-1517/1557-1567`、`_shared_io.py:1368-1403`、`_step_sources.py:2169-2182`、`app.py:1780-1819` |
| ② | `exchangeSurface`(SAV) 是否应 `2πr` 加权；是否在别处被当「每单元面积」 | **不应**（它是 SAV，per-total-volume）；全仓没有把它当每单元面积用；它还兼任辐射 `S/V` 默认值，同为强度量 | `_shared_io.py:1307-1335`、`_step_sources.py:2149`、`app.py:2014` |
| ③ | 全局积分是否漏 2πr；kernel 内直接 `+=` 的全局量 | 采样/IBM/app 的全局量**全带 2πr**；kernel 内**没有**全局累加器（只有 atomic_max 与写逐格 `f_ibm` 的 atomic_add）⇒ 无遗漏；唯一不带的是诊断口 `wall_momentum_flux` | `sampling.py:471/557/661`、`common/_ibm.py:359/586`、`_core.py:1533/1540`、`_io.py:4246-4263` |
| ④ | `rhos_ref`、`coefDarcy=Dc·dx²`、`_p_rho_g_ref`、`TS_radiation_surface`、`solid/porosity` 的冻结语义 | `rhos_ref`/`_p_rho_g_ref`/`TS_radiation_surface` 是**冻结**（参考量/几何）；`coefDarcy` 是**单位换算**不是冻结（不该含 r）；`solid` 随 `porosityEvolution` 刷新、其余冻结 | §3 表 |
| ⑤ | 轴心 r=0 行、`/r` 下限、`r_field` 一致性 | 无 r=0 行：轴行 `r=dx/2`，`1/r` 有限，`1/(6r_lu)≤1/3`；`r_field=(i+0.5)dx` 全仓一致；轴行种子 0.25 LU 由 `init_flow_strict` 的 `−1/(6r)` 不动点抵消 | `_core.py:789-791`、`_flow.py:669/679-681`、`_flow.py:905/935`、`tests/axisym/test_ax_rest_state_is_a_fixed_point.py` |

## 1 方法与树状态

| 手段 | 做法 | 读数 |
|---|---|---|
| 站点普查 | 正则/符号扫描 `LBM_ax/*.py`、`common/*.py`、`sampling.py`、`app.py`、`GEO/*.py` | `_flow.py` 75 处 r 站点、`_step_sources.py` 29 处、`sampling.py` 约 12 处、`app.py` 约 20 处 |
| 真求解器探针 | `LBM2DAxialSolver(Lx=7,Ly=8,nz=8,dx=dt=1,AB,BGK)`（`isThermal=True,isPoro=True` 加场） | §2.1/§2.4 读数 |
| 语料统计 | `git ls-files configs benchmarks` + `tests/config_corpus.py` | 582 份 tracked YAML，528 份 `axisym: true` |
| 既有门核对 | 读并跑 `test_analytic_radiation_area.py`、`test_execute_sampling.py`、`test_ax_radial_weight_closure.py`、`test_ax_fluid_capacity_volumetric.py`、`test_darcy_drag_lane_host_scalar.py` | 48 passed（后 4 个） |
| 机制自证 | r 场/存储/恢复全部用真内核跑，不用 mock | 见 §2.1 |

## 2 代码事实（逐项）

### 2.0 一张表：存储量/源项/积分量的 r 与冻结状态

「乘 r」= 存储或汇总时乘了环半径；「冻结」= 加载期定成常数/标量后不再随 t 变。

| 量 | 存储处 | 乘 r? | 加载期冻结? | 正确口径 / 实测 |
|---|---|---|---|---|
| 流动分布 `G_comp/G_buffer` | `_core.py:1481-1486`、`_flow.py:1177`、`_evolution.py:168` | **是**（`G=r·f`） | 否 | 恢复除 r（`_flow.py:669`）；实测 `ΣG=rρ` 9.5e-7、`ρ` 还原 1.2e-7 |
| 标量分布 `H`（TF/TS/物种） | `_step_sources.py:1266/1698/2454-2465`、`_collision.py:161` | **是**（`H=r·φ`） | 否 | 恢复除 r（`_collision.py:187`、`_chemical.py:109`） |
| 质量源注入 `drho` | `_flow.py:1177`、`_evolution.py:168` | **是**（`r·drho·w_k`） | 否 | pyro 密度增量 |
| 标量源 `dS/dH` | `_step_sources.py:318`（唯一注入点） | **是**（`r·dS`） | 否 | `ΣH_out=ΣH_in+r·dS`；源本身 per-volume |
| `solid` | `_shared_io.py:1310-1315` | 否（per-volume） | 几何冻结（`porosityEvolution` 可刷新） | `(1−ε)·occ` |
| `rhos` / `rhos_ref` | `_io.py:188`（快照）、`_evolution.py:458-505`（刷新） | 否（per-volume） | **`rhos_ref` 冻结**（扩散分母默认用它） | 放开键 `diffusivityDensity`（3 份配置用） |
| `exchangeSurface`（SAV） | `_shared_io.py:1329-1332`（`SAV·occ`） | 否（per-volume） | 几何量 | 也作辐射 `S/V` 默认（`app.py:2014`）；两个用途都是强度量 |
| `exchangeCoef` | `_shared_io.py:1333-1335` | 否 | 常数 | `h·occ` |
| `radiation_surface` | `_shared_io.py:1368-1403` | 否（存 `S/V·dx`） | 几何量（t=0 几何） | 用点除 dx；kernel 不写（门扫描） |
| `coefDarcy/coefForchheimer` | `_io.py:3027/3154` | 否（`1/K` 强度量） | 单位换算 `Dc·dx²`、`Fc·dx` | r 由环体积携带，不该含 r |
| `_p_rho_g_ref` | `_config_loader.py:1121` | 否（密度） | `sourceDensity: fixed` 时冻结 | 与体积无关 |
| `_ax_rings` | `sampling.py:419-434` | **是**（环半径） | 否 | `global_integral/source_integral` 用 |
| `global_integral/source_integral` | `sampling.py:471/661` | **是**（`2πr dx²`） | 否 | ✓ |
| 轴向面通量 | `sampling.py:549-557` | **是**（`2πr dx²/dt`） | 否 | ✓ |
| IBM 合力/环力 | `common/_ibm.py:359-360/586-588` | **是**（`2πr`） | 否 | R23 环加权 |
| 交换/辐射热源 | `_step_sources.py:2149-2182` | 否（per-volume，除 `cp_s(T)·rhos(t)`） | 否 | 与 `:318` 配对 |
| 反应热 | `_chemical.py:591-637` | 否（per-volume） | 否 | 固相除 `cp_s·rhos(t)` |
| `wall_momentum_flux`（诊断） | `_io.py:4246-4263` | **否**（G 单位原样） | — | 仅诊断；调用方乘 `2π(r_face/r_iw)` |

### 2.1 r 场与环体积元

- `_core.py:789-791`：`r_field=ti.field(nr)`、`r_field[i]=(i+0.5)*dx`；`_io.py:4296-4299 read_r_field` 是唯一读入口。轴行 `r=dx/2>0` ⇒ **不存在 r=0 的行**，`1/r` 不会发散（这是历史选择的 cell-centred 口径，与「轴线 r=0」相差 O(dx²)）。
- 环体积恒等式（我跑，`r_field` f32）：`Σ_i 2πr_i dx² = π(nr dx)²` 逐层成立，乘 `nz` 后对解析圆柱体积相对误差 **2.8e-8**；与笛卡尔口径的比值 = `π·nr`（=25.13，夹具 nr=nz=8），分离度足够，所以本门能判出「漏 r」，弱夹具判不出。
- 内核求和全部是 `r·` 形式，不出现 2π（`2π` 只在 host）；`_flow.py:1461` `rho_new = ΣG/r_field[i]`、`_core.py:1481-1486` `G_comp/G_buffer = r·w9·rho_i`。

### 2.2 分布量存储与恢复（G=r·f、H=r·φ）

| 站点 | 代码 | 口径 |
|---|---|---|
| 初始化 | `_core.py:1481-1486` `G_comp[i,j][k] = r·w9[k]·rho_i` | f32 实测 `|ΣG − r·ρ|max = 9.5e-7` |
| 宏观恢复 | `_flow.py:669` `rho=max(ΣG/r,EPS)`；`:670-671` `u0=(ΣeG)/(r·ρ)` | 实测 `|ρ − ρ_in|max = 1.2e-7`；漏 `/r` 会差 r 倍 |
| 几何重构 | `_flow.py:679-681` `ur=(u0r+a/2+1/(6r_lu))·r_lu/(r_lu+τ/3)`；`_radial_recon:683-692` | 轴行读到 0.25 LU 种子（≤1/3 上界） |
| 边界 stamp | `_flow.py:2197-2213 strict_raw_velocity` 的逆像 `+1/(6 r_lu)` | docstring 自述「否则轴行读回 0.25 LU 假径向种子」 |
| 质量源注入 | `_flow.py:1177`、`_evolution.py:168` `G_buffer += r·drho·w_k` | pyro 密度增量 |
| 标量源注入 | `_step_sources.py:318` `H_collided[0] += (in_sum + r·dS) − col_sum` | **唯一** r·dS 站点；`_collision.py:161 H_out += r·invar·dS` |
| 标量恢复 | `_step_sources.py:1728/1875/72/2192-2197/2259` `φ*=1/r`；`_collision.py:187 g_std=H_local·inv_r` | 注：旧树是 `g_std = Hrow*(1/r_nb)`，本树已改名 `inv_r`（登记表按本树钉） |
| 绝对浓度 | `_chemical.py:109` `c·(1/r_field[i])·lam`，`lam=_rho_phys/rho` | 气体状态换算，**不是 ε** |

### 2.3 采样器（`src/LBM/sampling.py`）

| 量 | 站点 | 环加权 |
|---|---|---|
| `global_integral` | `:419-434` 挂 `_ax_rings=r_field`；`:464-477` `vol=2π·_ax_rings·dx²` | ✓ |
| `source_integral` | `:646-661` `vol=(2π·_ax_rings·dx²)[:,None]` | ✓ |
| 轴向面通量 | `:549-557` `ring=2π·r_row[i]·dx²/dt` | ✓ |
| 物种边界台账 | `:250 _boundary_scale=2π·dx²`（`sp_boundary_H` 随 legacy AA 删除 ⇒ 现行走手算面通量） | ✓（回退路径） |

`tests/core/test_execute_sampling.py` 已钉 `source_integral` 必须走环体积（并断言 row0 权重 = row3 的 1/4、`expected > cartesian*10`）；本报告不重复该腿。

**「kernel 内直接 `+=` 的全局量」普查（对应 ③）**：`src/LBM/LBM_ax/*.py` + `src/LBM/common/*.py` 里 `atomic` 全仓只有 9 行——

- `_core.py:1533/1540` `ti.atomic_max(max_v/max_T)`（最大值，与体积权重无关）；
- `common/_ibm.py:543/563/565` `ti.atomic_add(f_ibm, …)`（写**逐格**场，host 端再乘 `2πr`）；
- `common/_shared_io.py:365/372/379` `ti.atomic_max/min`（同上）。

⇒ **没有任何 kernel 级全局累加器**，所以不存在「kernel 内忘记乘 2πr 的全局量」；所有总量求和都在 host（sampling/app/io），且已乘 2πr（唯一例外是 §2.9 的诊断口）。

### 2.4 app 侧表面/体积（`src/LBM/app.py`）

- `_axis_sphere_cell_areas:1451-1568`：`radii=(arange(nr)+0.5)·dx`（:1483）、`cell_volume=2π·radii·dx²`（:1490）、Archimedes 带面积 `2πR(z_hi−z_lo)`（:1513-1517）、按 `solid_i·V_i` 分 share（:1557-1567，总和 4πR² 精确）。
- `_analytic_sphere_surface_sv:1598-1629`：ax 走上面，`local_sv=cell_area/cell_volume`（:1628-1629）⇒ **强度量**，乘环体积后总和 = `fraction·Σ4πR²`。
- `axialCylinderShell:1822-1899`：`cell_area=2π·r_built·dx`、`cell_volume=2π·radius[:,None]·dx²`（:1888-1894）。
- `_border_layer_sv:1780-1819`：`sv=a_s·layer/dx`（**per-volume**，无 r、无 solid）——见 §4(b)。
- strictGeometry 路径 `:1699`：`cell_volume=2π·radius[:,None]·dx²`。

### 2.5 固体/交换/辐射（per-total-volume，`src/LBM/common/_shared_io.py`）

- `set_porous_solid:1307-1335`：`occ=_occupancy_fraction(mask)`；`solid_frac=(1−porosity)·occ`；`rhos += ρ_s·occ`；`TS_exchangeSurface = max(旧, SAV·occ)`；`TS_exchangeCoef = max(旧, h·occ)`。⇒ **SAV 与 h 都是每总体积**。
- `apply_surface_convection:1350-1366`：`coef_surf = h_ext·rad_surf/(dx·SAV)`（比式，r 无关）。
- `set_radiation_surface:1368-1403`：存 `S/V·dx`（无量纲）；surface 支 `rad_surf += exchange_sv·mask·dx`；**band 支** `rad_weight=dx·a_s·exp(−a_s·distance·dx)`，`rad_surf += rad_weight·mask` —— **没有 solid/occ 权重**。
- `_thermal_base.py:246-275 solid_radiation`：用点除以 dx 还原物理 S/V。
- **`exchangeSurface` 兼任辐射 `S/V` 的默认值**：`app.py:2014 rad_sv = rad_cfg.get("surfaceSV", solid.get("exchangeSurface", 1))`（`app.py:1994-2026` 有说明）。两处都是 per-total-volume 的强度量 ⇒ 同一个量两用不产生 r 账差；但配置里若把它当「每单元面积」写就会错（它会被乘环体积）。
- 结论（对应 ②）：`exchangeSurface/SAV` 与 r 无关是对的——它是「每单位总体积的面积」；全仓没有把它当「每单元面积」再用（上面 `TS_exchangeSurface` 的读者只有 `h_sav = coef·SAV`、checkpoint/输出、辐射默认值三处）。

### 2.6 源项读侧（`src/LBM/LBM_ax/_step_sources.py`）

- 交换：`:2146` 门 `solid>0 and rhos>tol` → `:2149 h_sav=TS_exchangeCoef·TS_exchangeSurface`（W/m³K，per total volume）→ `:2156-2162 analytic_exchange_heat` → `:2163-2165 TS_dS += dH/(cp_s(T)·rhos(t)·TS_v_scale)`、`:2166-2168 TF_dS -= dH/(fluid_capacity·TF_v_scale)`。
- 辐射：`:2169-2182 rad = ε_local·5.67e-8·(TS_radiation_surface/dx)·quartic_exchange`，`TS_dS += rad·dt/(cp_s(T)·rhos(t)·TS_v_scale)`。
- ⇒ 两源都**按每总体积**写，没有 r、没有 ε；环体积只在 `:318` 的 `r·dS` 注入出现一次 ⇒ 一对一带体积。
- 反应热：`_chemical.py:591-637`，固相 `dT=−dH_solid/(cp_s·rhos·TS_v_scale)`、气相 `dT=−dH_gas/(fluid_capacity·TF_v_scale)`（同为每总体积）；`:850-861` FIX 写 `sp_FIX_dS=dS`（kg/m³ 总体积）、非 FIX 在 `_gas_p0>0` 时 `dS_non/lam`（气体状态换算，**不是** 1/ε）。

### 2.7 IBM（`src/LBM/common/_ibm.py`）

- `:319-329 ring_volume_weight_lu` 返回 `lbm.r_field.to_numpy/dx`（活 r）；`:359-360 total = 2π·einsum("i,ijk->k", r_lu, f)`（合力，R23 口径）；`:586-588` 环力 `f_total += f_ibm·(2π/dx·r_field[i])`。⇒ 两处都乘 r ✓；ax 力权重 W=1（`_flow.py` `a+=f_ibm/rho`）。

### 2.8 几何（`src/LBM/GEO/*`）

- `_surface_area.py:84-114`：`full = π((r0+dx)²−r0²)dx`（=2πr_c dx² 精确）、`fraction = 2π dx²·area·(r0+dx·centroid)/full`、直段 patch 用 Pappus `2π·½(r_start+r_end)·length`；文件头声明 `Σ(S/V)·V_cell = A_total` 契约。`_volume_fraction.py:59` 球单元体积 `2π·radius[:,None]·dx²`；`_mesh_measures.py:101/104` `r_face=2π(i dx)dx`、`z_face=π(2i+1)dx²`（均精确）。

### 2.9 诊断口

- `_io.py:4246-4263 wall_momentum_flux`：host 端按 G 单位**原样**求和，不乘 2πr；docstring 要求调用方乘 `2π(r_face/r_iw)`。⇒ 仅诊断，不进任何守恒账；但**是漏乘 r 的唯一活站点**，已在门里登记为「不允许进账」。
- `_info.py`（57 行）只有描述文本，无总量。

## 3 冻结量清单（口径选择，不是「漏乘 r」）

| 量 | 存储/默认 | 冻结点 | 放开键（loader 路径） | 语料命中 | 对体积账的影响 |
|---|---|---|---|---|---|
| `rhos_ref` | t=0 快照 `rhos` | `_io.py:188`（唯一 `from_numpy`） | `thermalPropertiesSolid.diffusivityDensity: reference(默认)/instantaneous`（`_config_loader.py:1491-1511`；读 `_step_sources.py:710-714`） | 3 | 固体扩散分母冻结；与三个固体源的瞬时 `rhos` 混账（736 K 129 vs 630） |
| `coefDarcy` | `Dc·dx²`（LU） | `_io.py:3027`（`coefDarcy *= dx**2`）、forchheimer 乘 `dx`（`:3154`） | 无（单位换算，不该放开） | 563 | 与 `β=ε·ν_lu·Dc` 配套；不是体积权重 |
| `porosity`/`solid` | `solid=(1−ε)·occ` | `_shared_io.py:1310-1315` | 配置的 `porosity` 初值 | 564 | per-total-volume；ANALYTIC 口径 |
| `_p_rho_g_ref` | `P0/(R·T_ref)` | `_config_loader.py:1121`（`sourceDensity: fixed` 时；读 `_flow.py` pyro 密度增量） | `flowProperties.gasState.sourceDensity: fixed` | 4 | 密度参考量，与体积无关 |
| `TS_radiation_surface` | `S/V·dx` | `_shared_io.py:1368-1403`（kernel **不写**，门扫描确认） | `surfaceAreaMode: analyticSphere/volumetricSV/...` | 495 | per-total-volume；用点除 dx |
| `solid` 的 `max` 累积 | `add_solid` 累加 | `_shared_io.py:310-315` | — | — | 重叠 mask 会累加（setter 契约，非 r 账） |
| `_fluid_capacity_volumetric` | **工作树 True（HEAD False）** | `_core.py:513-525`（`DEFAULT CHANGED`，`_step_sources.py:123/803` 读） | `basic.fluidCapacityVolumetric`（`_config_loader.py:2146`；`false` 逐位回退旧口径） | 6 | True = 只算孔隙体积（物理正确）；False = 整格当气体 ⇒ 多孔区气体热容高估 1/ε（ε=0.4 → 2.5×）。注意 `_step_sources.py:94` 的 docstring 还写 "default OFF"，是未同步的陈旧注释 |
| `capacityReference` | False | `_config_loader.py` 写 `_p_capacity_ref` | `thermalPropertiesSolid.capacityReference` | 1 | 反应热分母切到 t=0 `rhos_ref` |
| `fluidDiffusivityDensityBasis` | 仅 ax | `_config_loader.py:957-961` | 同名键 | 6 | 气相扩散分母用的是 lattice ρ 还是 `_rho_phys` |

## 4 「需要放开」清单（按影响排序，附判据）

1. **`fluidCapacityVolumetric`（气相热容的孔隙体积因子）— 已实施（未提交）**：`_core.py:513-525` 已把默认从 False 翻成 True（`DEFAULT CHANGED`，注释直接引用本报告 §4 item 1），`_step_sources.py:123/803` 为消费点，`basic.fluidCapacityVolumetric: false` 保留逐位回退。**影响**：`ρcp_gas` 在多孔球内降 `ε` 倍（ε=0.4 ⇒ 2.5×），气体热惯性下降 ⇒ 交换/辐射的气相响应变快、升温更快。**必须重跑**：所有 之前归档的 736 K/879 K 腿都是旧口径（`tests/axisym/test_ax_fluid_capacity_volumetric.py` 的两条旧断言也随之要翻正，见 §9 交接）。**判据**：A/B 看 `T@100` 与 `te50` 方向 + 能量闭合残差。
2. **辐射 `band` 支缺 `solid/occ` 权重**：同一 band 层内 `S/V = a_s·exp(−a_s·d·dx)` 与固体量无关，低固体格单位质量辐射偏高（surface 支 已按 `solid_i·V_i` 分 share，band 未跟）。**判据**：band 支乘 `occ`（或按 `solid_i·V_i` 再分配）后，`Σ(S/V)·V` 不变、球内 `TS` 径向剖面变化 <1 K；门：扩展 `test_ax_cell_volume_book.py::test_radiation_surface_is_stored_as_sv_times_dx` 的 band 腿。
3. **`rhos_ref` 冻结 vs 三个固体源的瞬时 `rhos`**：两本密度账（736 K 比值 2.148，见 energy 审计）会让固体扩散率与反应/交换/辐射热源不一致。放开键已存在（`diffusivityDensity: instantaneous`，3 份配置）。**判据**：`diffusivityDensity` 两臂在 736 K A/B，看 `T@100` 与 `te50`；同时确认 `test_ax_rhos_refresh_reach.py` 的 envelope gate 在腿上为真。
4. **`_io.wall_momentum_flux` 的 2πr**：诊断口把 `2π(r_face/r_iw)` 推给调用方。**判据**：加断言或在文档里点名；不进守恒账，优先级最低（非账）。

## 5 与既有门的关系（不重复）

| 既有门 | 已钉什么 | 本门补什么 |
|---|---|---|
| `tests/core/test_analytic_radiation_area.py`（279 行） | ax/3D `Σ=4πR²`（rel 1e-13）、`Σ local_sv·ring_volume = target`、solid 加权 share | 不重复 app 面积；只钉「band 支无 solid 权重」+ 源项 per-total-volume |
| `tests/core/test_execute_sampling.py`（518 行） | `source_integral` 必须走 `2πr dx²`、row 权重比、分离度守卫 | 不重复；只钉 `global_integral` 端到端与 `_ax_rings` 挂载 |
| `tests/axisym/test_ax_radial_weight_closure.py`（83 行） | 任意 w 的一步位移映射机器精度、圆柱势项不可由重加权消除 | 不重复算子闭合 |
| `tests/axisym/test_ax_fluid_capacity_volumetric.py`（473 行） | 容量体积账四消费点同进同退、OFF 惰性 | 只登记默认值。**当前该门的两条旧断言因默认翻转而红**（见 §9），不是我改的 |
| `tests/core/test_darcy_drag_lane_host_scalar.py`（128 行） | 拖曳车道 host 侧判据 | 本门不动 |

## 6 新门 `tests/axisym/test_ax_cell_volume_book.py`

14 条，默认道 **14 passed, 1 warning in 8.04 s**：

| 腿 | 钉什么 | 读数 |
|---|---|---|
| `test_ring_radii_are_cell_centred_and_strictly_positive` | `r=(i+0.5)dx`、`r>0`、`1/(6r_lu)≤1/3` | 轴行 r=0.5 |
| `test_ring_volume_integral_is_the_analytic_cylinder` | `Σ2πr dx²=π(nr dx)²`、逐层、与笛卡尔比 `π·nr` | f32 2.8e-8 |
| `test_storage_carries_r_and_macro_recovery_divides_it_out` | 真内核 `init_kernel`+`ab_macro_from_G`：`ΣG=rρ`、`ΣeG=0`、`ρ` 还原 | 9.5e-7 / 1.2e-7 |
| `test_axis_row_reconstruction_seed_is_bounded_not_singular` | 轴行种子 0.25（≤1/3），不是奇异 | 0.25 |
| `test_porous_solid_books_are_per_total_volume` | 真 setter：`solid=(1−ε)occ`、`rhos=ρ_s·occ`、`Σring·SAV=SAV·V_mask`、vs 解析球 5.5% | R=4dx 26 格 |
| `test_radiation_surface_is_stored_as_sv_times_dx` | surface 支 `=sv·dx`、`Σ(S/V)V` 闭合；band 支 `=dx·a_s·e^{−a_s d dx}` 且**与 solid 无关** | 精确 |
| `test_radiation_and_exchange_sources_are_per_total_volume` | 源除 `cp_s(T)·rhos(t)`、`h_sav=coef·SAV`、分母无 `r_field` | 源扫描 |
| `test_species_and_scalar_books_recover_divide_by_r` | `φ=ΣH/r` 的 4 个站点（化学浓度、`phi_nb/phi_own/Tf/Ts`） | 源扫描 |
| `test_r_weighting_station_registry` | 20 条站点正则精确计数（存储/注入/恢复/采样/app/IBM） | 20/20 |
| `test_registry_has_teeth_under_single_token_deletion` | **种回**：删掉命中串里的 r 记号 ⇒ 同正则计数 −1 | 20/20 |
| `test_r_weighting_census_requires_registration` | **普查**：37 个 ax 源文件的 r 记号（`r_field[`/`r_lu`/`inv_r`/`_ax_rings`）与 2π 记号逐文件精确计数，新站点/删站点即红 | 163 个 r 记号 / 48 个 2π 记号 / 15 个文件有命中 |
| `test_census_detects_an_unregistered_station` | 普查的牙：往真实 `_flow.py` 文本里插一个 `r_field[i]` ⇒ 计数 +1（否则空命题） | 98 → 99 |
| `test_frozen_volume_books_and_their_release_knobs` | `rhos_ref` 唯一快照、`diffusivityDensity`/`capacityReference`/`fluidCapacityVolumetric` 键在位、`coefDarcy*=dx²`、kernel 不写辐射面 | 源扫描 |
| `test_frozen_knobs_are_reachable_in_the_yaml_corpus` | 582 份 tracked YAML、528 ax；`porosity`>100（活性）；5 个放开键命中≥1；2 个「形态」键≤2 | 见 §3 |

牙口说明：①`test_registry_has_teeth_under_single_token_deletion` 对每条登记做「删掉那个 r 记号」的种回验证——若某条靠周边文字而不是 r 命中，删 r 后计数不降，该条即红；②`test_r_weighting_census_requires_registration` 反向保证「没登记的站点不会悄悄出现」——新增 r/2π 站点 ⇒ 计数漂移 ⇒ 红，必须同时登记到报告与 `_CENSUS`；③`test_census_detects_an_unregistered_station` 用真实源码文本插桩证明普查器有牙（不是空等式）。

## 7 未解决/存疑

1. **band 支是否该有 `occ` 权重**：当前契约（无权重）在 surface 支已被推翻（ 改按 `solid_i·V_i`），band 没跟；这是**口径问题**不是 r 账，需要用户裁定。
2. **`solid`/`SAV` 的 `max` 累积**：重叠 mask 下 `TS_exchangeSurface = max(旧, SAV·occ)` 不累加——多区重叠时总 SAV 会被低估；`add_solid` 却是累加。这是 setter 契约不一致，影响体积账（不是 r）。
3. **`rhos_ref` 冻结点与年代**：`_io.py:188` 快照发生在 `set_porous_solid` 内，若用户之后改 `rhos`（`porosityEvolution`），`rhos_ref` 仍是 t=0 值——这是设计（冻结参考），但报告必须写明「不是漏乘体积」。
4. **轴心 r=dx/2 与真实 r=0**：`1/r` 有限靠 cell-centred 口径；对 O(dx²) 的轴心通量会有系统偏差（`test_ax_rest_state_is_a_fixed_point` 只证静止态不动点，不证通量二阶精度）。
5. **`_pressure.py`/`_pressure_ledger.py` 无体积积分**（只有仿射 p(ρ)、`rho_g=p/(RT)`、权重函数）⇒ 不需要 2πr；若将来加 p 的体积账要重新过本门。
6. **默认翻动要同步两处**：本报告 §3 的登记值与 `tests/axisym/test_ax_cell_volume_book.py` 的 `_fluid_capacity_volumetric = True` 断言。工作树当前已按 §4(a) 翻开；`_step_sources.py:94` 的 docstring 仍写 "default OFF"（陈旧注释，非代码问题）。
7. **并行会话**：`_core.py/_flow.py/_io.py/_config_loader.py` 在本审计期间被另一会话编辑（viscosity basis 臂 + 上述默认翻转）。本报告行号绑 05:3x 的工作树；站点普查门会在站点漂移时红并指出文件。

## 8 复现

```powershell
# 新门（14 条）
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_cell_volume_book.py -q -m "not slow"

# 邻近既有门（48 条）
.venv\Scripts\python.exe -m pytest tests/core/test_darcy_drag_lane_host_scalar.py `
  tests/core/test_analytic_radiation_area.py tests/core/test_execute_sampling.py `
  tests/axisym/test_ax_radial_weight_closure.py -q -m "not slow"

# 语料统计（git 语料 + ruamel 解析）
.venv\Scripts\python.exe -c "import sys; sys.path[:0]=['tests']; from config_corpus import shipped_configs; print(len(shipped_configs), len(shipped_configs(subdir='benchmarks')))"
```

## 9 并行会话与交接

1. **默认翻转已落地（未提交）**：`_core.py:513-525` 把 `_fluid_capacity_volumetric` 从 False 翻成 True，注释直接引用本报告 §4 item 1。随之 `tests/axisym/test_ax_fluid_capacity_volumetric.py` 的 `test_off_is_the_constructor_default` / `test_off_reproduces_the_archived_expression_exactly` 两条旧断言**变红**——这是默认翻转的预期代价，需由做翻转的会话翻正那两条（本报告已把新默认登记进门）。
2. **需要重跑的腿**： 之前所有 ax 736 K / 879 K 归档腿都是旧口径（整格当气体）；重跑后用 `basic.fluidCapacityVolumetric: false` 作逐位对照。
3. **本报告不再改 src**：站点普查门（`test_r_weighting_census_requires_registration`）会在 `_flow.py/_step_sources.py/_core.py` 的 r/2π 站点漂移时红并列出文件与计数；改站点的会话必须同步 `_CENSUS` 与本报告 §2 的站点表。
4. **`docs/INDEX.md` 未加条目**（task 限两个文件），由 lead 补。

## 勘误（2026-12-08）：站点普查重新登记

> 本报告是 2026-10-23 的 dated 审计，正文不回写；以下为新树的实测登记（R72 横幅式勘误）。
> 实测命令：`pytest tests/axisym/test_ax_cell_volume_book.py::test_r_weighting_census_requires_registration`。

- `src/LBM/LBM_ax/_step_sources.py`：r 记号 19 → **24**（2026-11 之后的已提交优化/修复新增的 `r_field` 读取，逐行 git blame 均为径向几何读取）。
- `src/LBM/LBM_ax/_solid_fv_ax.py`：**新增文件，首次登记 (1, 0)**（固相有限体积导热的一处径向几何读取）。
- `src/LBM/app.py`：2π 记号 29 → **30**（新增的一处仍是 ax 表面/体积几何）。

`_CENSUS` 已按上表重钉。

- 全仓合计：Σ r 147 → **153**、Σ 2π 55 → **56**（同上三条来源）；两条总量断言已同步。

## 勘误（2026-12-09）：AA 定向 z 面闭包的 1 个新 r 站点

> 本报告是 2026-10-23 的 dated 审计，正文不回写；以下为新树的实测登记（R72 横幅式勘误）。
> 实测命令：`pytest tests/axisym/test_ax_cell_volume_book.py::test_r_weighting_census_requires_registration`。

- `src/LBM/LBM_ax/_flow.py`：r 记号 104 → **105**。新增的一处是 `_aa_z_face_closure`
  的 `r = lbm.r_field[i]`（strict AA 定向 z 面的 Zou-He 闭包，与 AB 的
  `open_z_missing_pop_bc` 同一角色、同一径向几何读取；2026-12-09 的 AA z 面支持）。
- 全仓合计：Σ r 153 → **154**、Σ 2π 56 → **56**（不变）。

`_CENSUS` 已按上表重钉。