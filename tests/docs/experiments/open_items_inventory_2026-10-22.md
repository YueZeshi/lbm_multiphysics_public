# 开放项增量（）—— 之后的**新增与变更**

本文件**不是**全库重审。它只登记 那份全库清单
（[`open_items_inventory.md`](open_items_inventory.md)）之后**新增、关闭或口径变更**的条目。
口径完全沿用 版：**一条「当前时态的事实陈述」若与代码/台账矛盾，或它所登记的缺陷已被修（STALE），才是问题**；
dated 记载与刻意保留的注记不算。

登记格式沿用 CONTRIBUTING.md §10 尾注：**现状 + 处置 + 退役条件**。没有退役条件的条目不进本表。

本轮来源：① `internal_reports/format_audit.md` 的处置状态表；② 推送前复核（`docs/devlog//.md`
条目 `e--7` / `-8`）；③ 受影响快道在 develop@9a0e7538 上的实测归因。

| ID | 现状 | 处置 | 退役条件 |
|---|---|---|---|
| **OI-01** | `porousMedia.model: darcy-high` 与显式 `basic.dragSeedCompensation: false` 冲突时，**显式键赢**（有效约定 BARE），而 `initialCondition.solid.<zone>.porousModel: darcy-high` 路径上**lane 赢、显式键被丢弃**（有效约定 DERIVED）—— 同一语义、两条声明路径效果相反（实测：`src/LBM/run/runner.py:294` / `:315` / `:389` 的装载顺序）。**在库语料零条**走 `porousMedia` 路径（104 条 darcy-high 配置全部走 `initialCondition` 路径）⇒ 升级为 `ValueError` 是语料安全的。 | 本轮只做了**响亮告警**（`src/LBM/config/_config_loader.py:39` 的 ax 分支，点名两个键、冲突值、实测装载顺序与修法），**没有**升级为 raise（避免在没有语料样本的路径上引入新失败）。两条路径的有效约定已分别写进告警文案。 | 把 `porousMedia` 路径也升级为 `ValueError`（+ 门腿），或先造一条走该路径的配置当语料样本。 |
| **OI-02** | `initialCondition.solid.<zone>.porousModel: darcy-high` + 显式 `dragSeedCompensation: false` 时，**显式键被静默丢弃**（lane 赢 ⇒ DERIVED）。在库 **54 条**配置撞这个组合（grep 交集 55，其中 `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_dh6e10.yaml` 只在注释里提到 false，其键本身是 `true`）。 | 加载期告警已覆盖（点名"这个钉子会被丢弃，有效约定是 DERIVED"）。**没有**改在库 54 条配置，也没有改运行期语义。 | 让两条声明路径的**效果对齐**（显式键赢，或 lane 赢但报出来），并给 54 条配置做一次性迁移（改键或改注释）。 |
| **OI-03** | darcy-high × 无生焓的 T 扫描（633/688/736/783/831/879 K 六条腿）的读数是**工作区运行**，没绑任何提交：五条新腿 03:14:39 启动，而「密度簿收成唯一一本」那个提交 `31a02eaf` 是 03:33:24 提交的 —— 提交时间不等于代码改动时间，**跑的时候树里到底是什么代码不可从历史推导**。 | 报告 `ax_ngs_dh_nb_tscan.md` 顶部挂了 ⚠ 横幅，逐腿写明运行窗口与该腿绑定的树状态；读数表由 `scripts/experiments/ax_ngs_dh_nb_tscan_readings.py` 生成（每行可被脚本否证）。 | 在一个**绑定的 commit** 上重跑六条腿，把读数表重写成 commit 绑定版。 |
| **OI-04** | T 扫描的 633 K 与 688 K 两条腿在 800 s 时木头还没烧完（wood_center 终值 375.86 / 630 = 剩 59.7 %，104.05 / 630 = 剩 16.5 %），且 TS_center 在 t_end 时仍在爬（579.54 K @ 800 s、623.94 K @ 800 s）⇒ **800 s 对这两条是时间截断，不是收敛**。 | 报告与五个配置头都写明这条边界；没有把这两行当"烧完"的结论用。 | 延长 `endTime`（或改成「烧完即停」判据）后重跑 633/688 K。 |
| **OI-05** | ax 新格式（`basic.pressureEvolution` 一族）的只读审计里**仍开**的条目：D1-②（单位簿链条上的 ρ 刻度）、D2、D4、D5、D6、D7（结论与逐条处置状态见 `internal_reports/format_audit.md` 的「处置状态」表；D1/D3/D8/D10 已由 `31a02eaf` 修掉）。 | 审计报告已入库并挂了处置状态表；本文件只做索引，不复制叙述。 | 逐条按审计报告给出的「定点实验建议」验证后关闭。 |
| **OI-06** | 受影响快道（332 模块，串行 runner）在 develop@9a0e7538 上有 **12 个模块失败**，全部与本轮改动**无关**（逐条归因见 `docs/devlog//.md` 条目 `e--8`）：源码计数断言型（`test_ax_bgk_omega_clamp` 的 EXPECTED_SITES==8）、依赖 local-only 资产型（`test_extract_reference_text` 的 10 条腿缺 `docs/ref/*.pdf`）、进程级崩溃型（`test_cad` 3 passed 后堆损坏）、语料/环境型（`test_ax_h300_of_compare` 的 12 条归档腿在 pre-push 树上同样红）、以及 devlog 已登记的存量红（`test_guo2009_mrt`、`test_guo2009_aa_single_buffer_restart`）。 | 只登记，不在本轮修（都不是本轮引入）。归因方法：把可疑门放到 pre-push 隔离树（`git worktree add --detach`）上各跑一遍对照。 | 逐条修（计数断言型要随代码改动更新期望值；资产型按 R77 把引用证据落到仓内可复核位置）。 |
| **OI-07** | `tests/misc/test_dead_solver_calls.py::test_no_dead_solver_calls[scripts]` 红：死调用点 `scripts/experiments/compare_park_macro_tga_scan.py:391` 调用了已不存在的 `.metrics()`。该文件**不在**本轮改动范围。 | 登记。 | 修掉那个死调用点（或删掉该脚本）后转绿。 |
| **OI-08** | `tests/misc/test_extract_reference_text.py` 的 10 条腿依赖 `docs/ref/` 下的 PDF，而 R77 规定 PDF **不入库**（local-only）⇒ 在任何 clean clone 上必然红；「引用前必须落地到可复核位置」这条规则与「PDF 不入库」这条规则在测试层面互相打架。 | 登记（与 OI-06 的第二类同源）。 | 二选一：把被引文本落到仓内可复核位置（`tests/docs/experiments/` 摘录），或把该门改成「有本地 PDF 时才跑」并登记为 ENV-DEPENDENCY。 |
| **OI-09** | ax 与 3D 的热解**实现**分歧（audit `docs/audit/ax_vs_3d_pyrolysis_consistency_2026-11-18.md` §4）：**B1/B2/B4/B5/B6/B7 六处已全部修入（2026-11-18）**，各带常驻门 —— B2 `Reactions.skip_pure_solid`（devlog `e-2026-11-18-04`）、B1 `_apply_solid_interface_flux` 面通量（`e-2026-11-18-05`）、B4 多反应物 `Π[S]^ν` 折叠 + `ds/=ν_first`、B5 固相 `MIXTURE` cp 分子/分母同为 `Σ is_solid S`、B6 ax `dH = deltaH·consumed`（去掉 `·first_coef`）、B7 SLBM 只算一次化学 + FIX 库存先于 `update_dS`（后三条见 `e-2026-11-18-08`）；**B3 决定不移植、改按 `k·dt` 定界**（`e-2026-11-18-06`，退役条件：出现 `k·dt ≳ 0.1` 的算例时再移植）。park6 颗粒 `solid=0.6` ⇒ 这些修复不改变本算例读数。 | 只登记 + 只读审计 + 三个快道门：`tests/core/test_ax_3d_reaction_rate_parity.py`（9 腿，99.6 s）、`tests/core/test_solid_mixture_capacity_parity.py`（2 腿）、`tests/core/test_slbm_gas_solid_ledger.py`（3 腿）。 | **剩**：B1 的面通量按接触面积记账门（与 R88/L19 一起）；`k·dt ≳ 0.1` 时把竞争组移植到 ax；`biomass_gasifier_{2d,ax}.yaml` 两个算例按新口径（B4 幂律 + B6 热源减半）重跑基线；SLBM 未开 `isPoro` 时 `rhos` 恒 0 的初始化契约（`_evolution.py` 的 `rhos` 只在 `poro` 分支写）。 |
| **OI-13** | 3D 与 ax 的 park6 热解在**同一网格**（dx = 0.8 mm, t = 150 s）上差 **+17.471 K**（`TS_center`）/ **+3.665 pp**（`X`），是 C3/C4 容差（2.0 K / 1.5 pp）的 8.7 / 2.4 倍（判据 C5/C6，审计 §5.5、README §8.94、`e-2026-11-21-20`）。C3/C4 的 PASS 是**跨网格弦线**口径（ax 参考臂恒 1.0 mm），不能读成格式等价。已排除：辐射（关辐射后 ax 网格敏感度不降反升，球心 −18.4 vs −17.3 K）、`apply_solid_interface_flux` 的 1/dx 通道（本算例无 `solid >= 1` 格）、固体导热稳定性（D_lu ≈ 8.6e-4 ≪ 0.25） | 用 `scripts/experiments/lbm3d_acceptance.py pivot` 复跑（`--dx` 与两腿横幅必须一致）；下一步按审计 §7 做壳层逐深度剖面（`T_solid`、`T_gas`、`T_solid−T_gas`），把差落到导热/换热/反应路由的具体一项 | 同网格差落进 2.0 K / 1.5 pp（C5/C6 转绿），或两侧同网格收敛序列 ≥3 点后改用收敛阶判据（ax 0.66 mm 目前 NaN，`L18`）。**2026-11-22 已拆解**：同网格差 = 离散接触面积比 1.17（0.2–1.0 mm 不放松，审计 §5.32）× 单位面积强度（两格式互差 1 %，§5.31.1）⇒ C5/C6 改为**诊断项**，不再追绿；泄漏本体另立 OI-14 |
| **OI-14** | 气固界面有一条**未建模的标量输运泄漏**：固相焓升里 34–48 % 不经任何体源（换热/辐射）进来，而是固相导热把「温度」而不是「焓」跨容量对比搬动 —— 面通量 `C_i·D·ΔT` 与 `C_j·D·(−ΔT)` 不互为相反数，差 `(C_i−C_j)·D·ΔT` 凭空入库（审计 §5.26/§5.36）。份额按**离散接触面积**记账（3D/ax = 1.194，§5.28/§5.32）⇒ 同一份物理在两套网格上得到不同固相入热，也是 C5/C6 不能当判据的一半原因。 | **机制 2026-11-22 更正（审计 §5.35/§5.36）**：① §5.34 的 `2783` 是「面积均匀 + `solid=1e-6`」两个夸张叠出来的，park6 的排列（`exchangeSurface ∝ occupancy`）在同类夹具上只漏 1.0–4.6 %，量级随容量对比与 ΔT 增长；② 帧差里的「份额随时间衰减」是**容量簿记**（末窗 ax −159.3 J / 3D −292.5 J），去掉后 ax 36.2–48.2 %（均值 39.6）、3D 46.1–53.6 %（均值 48.1），同刻格式差稳定 +5.4…+12.4 pp。修法已预注册为 **P3**（审计 §5.37）：固相导热改焓加权（面通量 `k_face·ΔT`、更新除以本格 `C_i`），2D/3D/ax 同改。**2026-11-22 夜：P3 的路线 A（加源项 `S_corr = D·∇lnC·∇T`）被证伪**（审计 §5.39：该项在壳层容量跳变处按 `1/dx` 发散，`|S_corr|` p99/p50 ≈ 1e16、能量积分 1e10 W 对实测 10.9 J/s）⇒ 只剩路线 B（逐面容量）。**2026-11-22 深夜：路线 B 的参考算子写出来了（审计 §5.40），但它把前提也打掉了**：封闭域里逐面容量的焓守恒到 1.5e-16，而今天的温度算子在容量台阶（C 比 1e4）上跑 2000 步也只漂 2.2e-7 ⇒ **算子不守恒解释不了 34–48 %**，下一候选是「`dS` → `ΔT` 的换算口径」（求解器把 `dS` 当温度增量注入，账面用 `cp·rhos` 折成焓）；下一步实验 = 同一帧逐格比 `Σ_window dS` 与 `ΔT`。**2026-11-22 收工前已做完**（审计 §5.41，`scripts/experiments/solid_enthalpy_ledger.py`）：ax 1.0 mm 0–5 s `dE` 98.802 J 里源项字段只解释 67.417 J（缺口 31.8 %），0.8 mm 缺口 24.5 % ⇒ 缺口随加密变小、与 §5.27 的预算同量级同号；配上 §5.40（固–固导热守恒到 1e-16），机制定死为「焓穿过气固界面、跟着共享标量格子走」。修法方向因此不是重构固相导热，而是把界面通量记进账（对齐 `_apply_solid_interface_flux` 的做法），OI-14 保持开放。**2026-11-22 深夜第二读**（审计 §5.42）：同一份账在两格式各跑一次，未记账通道的**单位面积通量格式无关**（1.0 mm：ax 4.1798e+05 / 3D 4.3231e+05 J/m²，差 +3.4 %），总量差（+23.5 %）就是接触面积差（+19.4 %，§5.28）；而建模换热 `booked` 的单位面积 3D 反而低 25.7 % ⇒ 「3D 更热」的载体就是这条通道。0.8 mm 的量级检验：ax 单位面积通量 × 3D 接触面积 = 1030.2 J，比 ax 多 168 J ⇒ /固相容量 9.6 J/K = 17.5 K，对实测同网格 +17.471 K。可证伪判据：把界面通量记进账后 0.8 mm 的 3D `booked` 应补上约 168 J。 | 夹具（含 1e6 与 10 两种容量对比、h_mult 1/100、20/60 步）比值全部 1.00 ± 0.02，且 park6 `transp_dT` <10 %、3D−ax 份额差 <3 pp；C1–C4 必须在改完的树上重测（旧 `lbm3d_acceptance_legs*.csv` 不得混用）。否证：改完夹具仍 >1.05 或 park6 仍 >20 % ⇒ 归因重来 |
| **OI-10** | park6 的 3D 支撑实验里有一部分 **3D 臂是闭式炉**：配置把 `boundaryCondition.down`（y 法向）写成 `inlet` + `velocity [0,0,0.01]`，法向入流恒 0（R91），而对照的 ax 臂是开管（ax 的 `down` = z-min，真入流）⇒ 两臂不是同一装置。**2026-11-19 逐条核过日志横幅**：`mesh/`（dx 0.5/0.66/2/4 mm、dt）与 `depth/`（0.66/1/2 mm、box106）两批 3D 臂都是 `bottom: INLET` / `forward: WALL` ⇒ **§8.60（加密）与 §8.35（深度剖面）两条排除不成立**；而盒尺寸 §8.39 的 48/68 mm 两腿（`pp_3d_box48_30s.log`、`pp_3d_box68_30s.log`）横幅是 `forward: INLET` / `back: OUTLET` ⇒ **开盒，「残差不是盒尺寸」仍然成立**。六温度 150 s 表与 300 s 长程腿全部是 `_judge`（开盒）**不受影响**。普查共 343 个日志：66 条正确 port、81 条 `bottom: INLET`、1 条反向、4 条无出流（`*_closed*`）。 | 六个 base 配置 2026-11-19 改到 `forward`/`back`（`--check-config` 由 1 warning 变 PASSED），从 `legacy_tangential_inlet_baseline.txt` 删掉这 6 条（95 → 80）；冻结的 `depth/`/`mesh/`/`variants/`/`_bench_*` 不动；口径写进 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §8.82。 | 重导 `dx = 0.66 / 1 mm` 两条**开盒**腿（53 mm 盒、`forward: inlet`）后再导 §8.60；§8.35 深度剖面同样要开盒腿；§8.39 盒尺寸不用重导（三腿都已是开盒）。或在同装置（都闭式炉）下重做 A/B。 |

**更新（2026-11-20）**

- **OI-10 重导完成**：开盒 `dx = 0.66 mm` 的 T879 30 s 腿跑完（`e-2026-11-20-02`、README §8.86）。结论
  **不是**「加密后残差仍在」，而是「**表面温度本身不是 1 mm 上的收敛量**」：0.34 mm 加密让 `TS_surface`
  降 32.5 K（≈ +96 K/mm），3D−ax 的表面差从 +18.6 K 翻成 −14.0 K；`TS_center` 只动 0.003 K。
  因此 §8.60 的旧结论按「表面不可判」改写，后续判据一律用球心/同位转化率/物种积分。
- **OI-11 已按 C-06 关闭**：几何无关（§8.85，圆管≡方盒）已定；表面不可判（§8.86）已定；
  球心/转化率差**也是 3D 离散化**——0.66 mm × 150 s 腿跑满后 `TS_center` 由 +9.48 K 翻成 −6.47 K、
  `X` 由 +4.12 pp 翻成 −0.93 pp（§8.88、`e-2026-11-20-04`），三个格式候选全部不需要动。

**更新（2026-11-21）**

- **OI-13 新增（2026-11-21 夜）**：同网格枢轴把 C3/C4 的「弦线 PASS」拆开——同网格上两格式差 +17.471 K / +3.665 pp，C5/C6 FAIL。判据不放宽，结论按口径分开写（审计 §5.5 / §7）。
- **OI-12 关闭（C-07）**：分段续跑的根因是两个初始化缺口（BC profile 不重建 + `rhos_ref` 不进 ckpt），不是 checkpoint 本身；修后在真实热解帧上逐位忠实（README §8.92）。因此 0.8 mm × 150 s 验收腿可以用 `scripts/experiments/run_segmented.py` 分段跑。

## 已关闭（**不要再当开放项**）
- **C-08 `rhos_ref` 在 2D/ax 同样缺失 + 2D 标量分布从未入档（2026-11-21 关闭）**：`runner._load_initial` 重启时跳过
  `load_initial_conditions`，2D/ax 的 `rhos_ref` 同样回到 0；2D `export_checkpoint` 归档的是稠密镜像 `scalar.g`
  （两步之间全是 0）而内核流 `g_comp`，形状 `(nx,ny,1)` 与 2D 场 `(nx,ny)` 不符 ⇒ 导入直接 `ValueError`。
  两处已修（README §8.93，devlog `e-2026-11-21-06`），门 `tests/core/test_restart_rhos_ref_archive.py` 4 腿 /
  `tests/core/test_restart_rhos_ref_runtime.py` 3 腿。顺带修掉 2D 无热档 `init_simulation` 的 `AttributeError`
  （引入 `48bb30d4`）与 `test_export_snapshot.py` 里钉旧文案 `step-0` 的陈旧断言。
- **C-07 OI-12 关闭：3D 的 `--restart auto` 不忠实，是两个初始化缺口，不是 checkpoint 缺陷**（2026-11-21）：① `init_boundary()` 的唯一调用点在 `init_simulation()` 里，重启路径只跑 `init_python()` ⇒ `v_bc_profile`/`rho_bc_profile` 恒 0 ⇒ 进/出口两面在第一个 `step_ab_bc_tail()` 就被清零（逐格差异只出现在 k=0 与 k=299，其余 k=1…298 完全相同）；② `rhos_ref` 没进 ckpt ⇒ `derived` 固相扩散率分母落 `tol` 地板，壳层导热被冻死。修后 204 个数值场在「续 2 步 / 续 200 步」两种 A/B 下**全 0 差异**（README §8.92）。旧门 `test_restart_continuity_3d.py` 一直绿，因为它的夹具是闭盒（无 inlet/outlet）+ 12 步 + 无 derived 导热。
- **C-06 OI-11 关闭：3D 与 ax 的 park6 残差不是格式级物理差，是 1 mm 网格的离散化**（2026-11-20）：150 s 等深度下 1.0 mm 的 3D 对 ax 是 +9.48 K（`TS_center`）/ +4.12 pp（`X`），而同一条腿把 `dx` 收到 0.66 mm 后变成 **−6.47 K / −0.93 pp**（`e-2026-11-20-04`、README §8.88）——**符号翻转**，格式级差不会这样。`TS_center` / `X` / `TS_surface` 三条量的零交点都落在 `dx ≈ 0.72…0.80 mm`，是干净的 O(`dx`) 行为 ⇒ 两格式在连续极限一致。OI-11 原先列的三个候选（气侧容量口径 `fluidCapacityVolumetric` + `capacityDensity: physical` / ax 面通量 `h = 2k_g/dx` / 标量输运算子）**全部不需要动**。同时保留两条限制：表面读数在任何单一网格上都不可判（L18/§8.86），ax 侧无法对齐加密（1.0 → 0.5 mm 直接 NaN）。（**更正 2026-11-22**：末段「两格式在连续极限一致」撤回——同阶外推极限 3D [415, 434] K 与 ax [366, 404] K 不相交，0.72–0.80 mm 是**交叉**不是收敛，见审计 §5.9。）
- **C-01** `ti.reset()` 杀掉会话级 Taichi runtime（`tests/core/test_darcy_drag_lane_host_scalar.py`）⇒ 本轮修（`9e2368ed`）：夹具改为探测会话 runtime 并断言它活着。修前两模块同进程跑 5 failed/4 passed，修后 23 passed。
- **C-02** `fluid_capacity` 的单位注释写错两个身位（写成 "per CELL [J/K] … × VOLUME"，实现是 `cp_f(T)·ρ_L`）⇒ 本轮修（`9e2368ed` + 同轮 docstring 订正），并把「生焓伴随项与派生扩散率分母也吃这个函数」的旧说法一起删掉（它们读 `_rho_phys`）。
- **C-03** `_chemical.py` 的注释与公式互斥（注释写 `T_s·drho/rho`，实现是 `(T_s − T_f)·drho/rho`）⇒ 本轮修（`9e2368ed`，只改注释，一行计算未动）。
- **C-04** `--of-json` 静默忽略（`scripts/experiments/park3_of_aligned_compare.py`）⇒ 本轮修（`94d3dcbf`）。
- **C-05** devlog 新条目缺 `<a id=…>` 锚点 ⇒ `docs/devlog/INDEX.md` 漏计 ⇒ 本轮修（`94d3dcbf`，索引 155→156→157 条）。

**更新（2026-11-22）**

- **C-06 的「连续极限一致」结论撤回**：`scripts/experiments/park6_dx_convergence.py` + 门 `tests/core/test_park6_dx_convergence.py` 给出斜率与阶的实测——五个 series 在同一批网格上拟合出 p = 0.95 / 2.31 / 0.94 / 0.05 / 3.05（1.5 倍的窗口测不出阶），同阶假设下 `TS_center` 的极限 3D 415–434 K、ax 366–404 K **不相交**；`X` 的外推给出负转化率（不可信）。⇒ C1/C2 仍是测量结论，C3/C4 的 PASS 只表示两个离散误差在 0.8 mm 上抵消（审计 §5.9）。

**更新（2026-11-22 夜）**

- **OI-13 拆解完成、C5/C6 降为诊断（2026-11-22 午）**：接触面积阶梯（审计 §5.32）把 3D/ax 面积比推到
  0.2 mm，仍在 1.146–1.195 之间摆动、无下行趋势，两侧绝对值 `A/A_sph` 也只走到 1.527 / 1.309 ⇒ 同网格对比里
  恒夹 ~17 % 几何项，加密不消。1.0 mm 的 transport 比 1.1633 逐位 = 面积比 1.1942 × 单位面积比 0.9741，链条
  闭合。验收口径仍按 C1–C4 的跨网格括号；泄漏本体登记为 **OI-14**。探针
  `scripts/experiments/park6_contact_area_ladder.py`，门 `tests/core/test_park6_contact_area_ladder.py`
  （快道 3 passed / 3.40 s，慢道 2 passed / 144.81 s）。
- **OI-13 载体下推到「化学前的气→固入热」**（审计 §5.24 / §5.25）：ax 的 0.8 / 0.9 / 1.0 mm 在 t = 25 s 的
  固相存能是 488.730 / 598.064 / 565.738 J，而容量库存三点逐位相同（`C_tot` 相对离散 9.6e-8）⇒ 凸起生在
  化学点火之前。关辐射后反向更大（318.800 / 355.831 / 243.399 J）⇒ 辐射不是载体；同网格 1.0 mm 上 3D 存
  613.862 J 对 ax 565.738 J（+8.5 %，容量相同）⇒ 格式差在同一条通道。**附带**：`park6_channel_budget.py`
  的 `Q_ex`（0.12 J）比关辐射的守恒账（355.831 J）小三个量级，残差 356.31 J 就是那条非辐射入热 ⇒ 审计
  §5.9 的「`Q_ex` 仅 0.02 %」作废，份额表在账本对齐前不引用。
  - 处置：先让账本的 `Q_ex` 与「开−关辐射」的差在 1 % 内对齐，再拆「体积换热 vs TS 导热」两路。
  - 退役条件：账本对齐，且 C5/C6 的同网格差被归到某一路并给出可判据的量。
- **OI-13 载体进一步收窄到「气固界面的输运通道」**（审计 §5.27–§5.29.5、README §8.119–§8.122）：
  `park6_channel_budget.py --windows` 把固相焓升拆成「求解器写进 `TS_dS` 的显式源项」与残余的输运通道。
  同 dx = 1.0 mm、0–150 s 累计：3D 输运 1076.912 J（43.8 %）对 ax 925.768 J（37.7 %），而总 `dE` 只差
  0.16 % ⇒ 总热量相同、通道分账不同；ax 加密 1.0→0.8 mm 时显式源项只降 2.4 %、输运项降 35 %。
  `park6_interface_area.py` 量出几何载面：同 dx、`V_solid` 与 `Σ exchangeSurface·V` 逐位相同的两条腿上，
  3D 的接触面 **1.1942×** ax（3.3540e-03 对 2.8086e-03 m²）；把速率拆成「面积 × 单位面积速率」后，
  1.0 mm 上 3D 3924 对 ax 3884 J/(s·m²)（**差 1.0 %**）⇒ 格式差几乎全由离散出来的接触面积承担，
  网格响应落在单位面积速率（泄漏强度）上。0.9 mm 的凸起也由这条通道逐焦耳解释（+32.85 预测对 +32.326 实测）。
  - 处置：3D 稠密 5 s 腿（`configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe5s_ckpt1p0.yaml`、
    `..._probe5s_dx0p80_ckpt2p5.yaml`）跑完后按审计 §5.28.3 的 P1/P2 判：P1 `A(3D,0.8)/A(ax,0.8)` 与 1.194
    相差 ≤0.03；P2 `transport(3D,0.8)/transport(ax,0.8)` ∈ [1.10, 1.30]。
  - 退役条件：同网格差落进 2.0 K / 1.5 pp，或界面输运通道被并入显式源项后差值消失。

- **密度书归口（审计 §5.38）**：`diffusivityDensity` 与 `capacityReference` 不再是 ax 专属，2D/3D 也能选
  「冻结 `rhos_ref`」或「瞬时 `rhos(t)`」，默认仍是冻结（归档腿逐位不变）。这是 P3（§5.37 焓加权固相导热）
  的前置条件：扩散侧与源侧必须能用同一个 `C`。门 `tests/core/test_solid_diffusivity_density_book.py`
  （6 passed，含两条真编译腿）。仍欠：P3 的 `S_corr = D·∇lnC·∇T` 本身未实现；`capacityReference: true`
  在「没有任何固相播种」的算例上仍会读到全零 `rhos_ref`（`tests/core/test_capacity_ref_three_family_parity.py`
  的 xfail 腿照旧），需要一条「开键但无固相 ⇒ 响亮报错」的加载期守卫。

- **OI-14 的机制坐实（审计 §5.45，2026-11-22 深夜）**：差额不是「神秘的界面传导」，而是**标量算子扩散
  温度、不扩散焓** —— 每格 `D = k/(cp*rhos)`，容量台阶上零源也漏。闭合夹具三条臂（`--h-mult 0`、400 步、
  同一线性初值）：均匀容量 `+9.887695e-06 J`（控制组，守恒到舍入）、冷半域容量 1/10 `−4.003341 J`、
  镜像到热半域 `+4.003352 J`（两臂和 1.1e-5 J）⇒ 符号只由低容量在哪一侧决定，而 park6 烧空的壳层正好
  贴在热燃气侧 ⇒ 正号 gap。容量比 2/5/10/20 对数饱和、步数 100/200/400 快速饱和；带源臂 transport
  share 108 %（可压过源项）。消融腿 flow +45.72 % / noflow +45.37 % / norad +67.21 % 同性质。
  - 门：`tests/scalar/test_scalar_capacity_step_energy.py`（slow，3 passed / 31.57 s）。
  - 仍未做（登记 AGENTS **L23**）：把守恒量换成 `cp*rhos*S` / 容量加权界面扩散系数的焓形式算子，三格式
    同步 + 位级 A/B + 全部门重跑。这是 OI-14 唯一的实质修法；在此之前，固相焓账的 `gap` 只能作诊断量，
    不能当误差预算。
- 2026-11-22（更晚）：3D 与 ax 的 5 s 稠密腿同协议对读（审计 §5.46）——总焓差 +0.8 %、未记账界面输运 3D 高 16.4 %，而 16.4 % = 接触面积比 1.1942 x 单面积强度比 0.9746 ⇒ OI-14 的格式差载体是气固接触面积，单位面积泄漏强度两格式同数。修法（标量改焓形式，L23）仍置顶。
- **L23 的修法被原型否掉（审计 §5.49，2026-11-22）**：原计划「把 TS 的矩从 T 换成 h = C·T」在 numpy D3Q7 上不成立 ——
  裸换矩在 10× 容量台阶的闭合盒里守恒到 2.4e−16 却把 `T_max` 从 442 K 推到 1118 K，对 FV 面算子差 1394 K（现行温度矩 2.6 K）；
  一阶 `k·T·∇lnC` 修正只抵掉约一半（588 K）且自己开始破坏守恒。对比度扫描 2/5/10/20× 给 221/748/1394/2339 K，与 `dt` 无关 ⇒ 结构性。
  修法必须走面通量格式（FV 式）或界面容量平滑 + TRT，不是换 88 处矩触点。门 `tests/core/test_enthalpy_moment_prototype.py`（5 passed）。
- **L23 定量收口（审计 §5.50，2026-11-22）**：真实 park6 容量场上温度形式算子每秒造 3.2005 J/s（ax 1.0 mm）、
  2.4534（ax 0.8 mm）、4.7446（ax 1.0 mm @25 s）、8.4835（3D 1.0 mm），守恒面通量形式 ≤1.1e−13 J；
  对应未记账焓的 61 % / 138 % / 43 %。修法 = 面通量格式 + 刚性定价（3D 最坏格 89 子步）。门 `tests/core/test_capacity_drift_real_field.py`。

- **容量地板的定价（审计 §5.51，2026-11-22 夜）**：守恒面通量格式的显式稳定性由最坏格决定，3D park6 的壳层里
  被体素化成「几乎是气」的格子 `C_min = 3.82e+01 J/(m^3*K)`（纯木料 `1.134e+06` 的 3.4e-5）⇒ 要 **89 个子步**；
  同样场的 ax 腿（柱面环格抹得均匀）`C_min >= 4.4e+03` ⇒ **1 个子步**。把容量地板取 `f*C_max` 后：`f=3e-3` 只需 1 子步、
  被抬 144 格只持有容量 **0.0013 %**，能量格 max|dT| **0.021 K**，逐面恒等式残差 +1.26e-03 J 是缺陷（0.106 J/0.0125 s）的
  **1.2 %**（20 步 = 0.05 s 时 1.78e-03 J，0.42 %）。**决定**：取 `f = 3e-3*C_max` 作配置键（R19），落地后按 P1
  （`Sigma C_eff*T` 守恒 ≤1e-9*E0）/ P2（残差 ≤ 缺陷 2 %）/ P3（energy 格 max|dT| ≤0.1 K @0.0125 s）判。
  门 `tests/core/test_capacity_floor_tradeoff.py`（快道 6 passed / 1.11 s、慢道 1 passed / 26.50 s）。仍未做：
  面通量算子本身、150 s 累积的地板换算例、地板是否也只该抬容量而不抬导热、对 Arrhenius 的影响未量。

- **2026-11-22 深夜（审计 5.52）**：把 §5.51 的地板沿 `runs/park6_six/T783_3d150`、`runs/_mesh_open/T783_3d150_dx0p80c`、
  `runs/_axprobe/T783_ax150_eqdepth{,_dx0p80_ck}` 逐窗积分 ⇒ 温度形式的未记账能量是台账缺口的
  **45.0 / 49.4 / 84.2 %**（ax1.0 / ax0.8 / 3D1.0），地板化后残差 **1.96 %**（3D1.0）、3.12 %（3D0.8 单窗）。
  地板必须是纯容量地板（`--floor-k` 残差翻倍、子步不省）。机械修法仍是 L23 第一段，未实现。

- 2026-11-22 round 48：固相熵账探针的容量漏洞（审计 §5.57）—— `dE` 由 `Σ c_s(a)·ΔT·V` 改为状态口径，
  与 `--dense` 吻合 <0.1 %；879 K 的 `gap` 份额 15.7 %（ax）/ 33.4 %（3D）、单位面积 1.08e+05 / 1.61e+05 J/m²。
  新开放项：879 K 上求解器自写的 `TS_dS` 比其闭合式少 12.8 %（关辐射腿逐帧闭合到 −0.00 ⇒ 残差全在辐射项），
  判别实验（10³ 均匀多孔、`Tamb ≫ Ts`、单帧 400 步）已预注册、**未执行**。

- 2026-11-22 round 49：**撤回上一条的「辐射少记 12.8 %」（审计 §5.58）** —— 判别实验做了：10³ 均匀多孔、换热系数与面积
  置 0、跑一步，四臂（305/1200、900/1200、1200/305、880/879）的内核辐射与 `eps*sigma*(S/V)*(Tamb^4-T^4)` 相对差
  `+6.60e-05 / +6.60e-05 / -6.60e-05 / -6.37e-05` ⇒ 3D 辐射代数精确到 f32，含近-Tamb 相消区。
  根因是探针只算了两个通道：`src/LBM/LBM_ax/_chemical.py:470` 的 `_route_reaction_heat` 也写 `TS_dS`，
  即 `TS_dS = 体积换热 + 辐射 + 反应热`，所谓 `rest` 就是反应热列。逐格拟合 α=0.74982 / β=0.74836 而逐格比值
  p50=1.05（坏格全是低 solid 带状表面格）⇒ 系数没错、缺的是第三通道。
  连带：`--windows` 的 `transport` 列要读作「反应热 + 界面输运」，不能整列当界面泄漏；`gap = dE - booked` 不受影响。
  门 `tests/scalar/test_radiation_book_is_exact.py`（慢道 2 passed / 17.34 s、快道 2 passed / 0.30 s）。仍未做：
  ax 侧的同型一步夹具（不需要它结案，已登记）。

- 2026-11-22 round 49 续：879 K 三通道账簿（审计 §5.59）——辐射是唯一大正项（1652.3 / 1543.2 J，
  占 `ΣdS` 111 % / 135 %），交换净额反号（ax +129.8 / 3D −91.4 J），反应热 −94.2 / −108.7 J 但按
  单位转化量归一为 43.5 / 37.8 kJ/kg（3D 低 13 %）；3D 可记账热少 23 % 却更热 ⇒ 供热仍只能来自
  界面输运泄漏。预注册 P6（面通量落地后 3D `ΣdS` ≥1339 J、`|Q_rxn|`/kg 差 ≤5 %、缺额份额 ≤10 %）。
  顺带修 `--sources` 重复 flag 静默覆盖（门 18 passed）。
- 更新（2026-11-22 夜，round 50）：L23 第一段落地为独立模块 `SolidFvConduction`（未接线），算子级守恒 3.250e-07 对 LBM 的 -4.003341 J；接线计划与 P1-P4/P6 判据见审计 5.60.4。
