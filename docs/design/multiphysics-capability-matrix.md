# 多功能组合开发矩阵与开发进展

> 基线：`develop @ 6bed5cc16`，读数现场取于 2026-12-01；行号引用均绑该 commit。
> 2026-12-02 增量：`develop @ 2ead55474` 新增 2-D 解析 S 管复杂几何壁面（**纯 DEM / 2D-only /
> 未接 LBM 耦合**）；新读数见 `tests/docs/experiments/dem_s_pipe_2d.json`，其余格子的既有绑定不变。
> 同日 `develop @ 0d1283457` 新增 2-D DEM–LBM 单向（one-way）耦合「流场 + 颗粒」联合可视化：真实
> LBM 通道流逐帧驱动 DEM 颗粒，产出 64 帧 GIF 并经独立验收（8 项全 PASS）；**2D-only / CPU /
> 未做 3D、热解 deposit、双向反作用**。读数见 `tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`
> 与 `..._verify_...json`。
> 同日 `develop @ 9834e860d`（本次实现已提交推送，commit 落点见 `git log --oneline -3`）新增 2-D **零重力顶盖
> 驱动腔体** DEM–LBM one-way 随涡算例：`up` 面 inlet 顶盖、`gravity: [0,0]`、颗粒零初速，
> 21 帧 GIF + 四门（G-ZERO/G-LID/G-FINITE/G-FOLLOW）+ 独立验收全 PASS；**2D-only / CPU /
> one-way**，机制证据非定量 Stokes 对标。证据 `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md`
> 与同目录三份 `dem_lid_cavity_*.json`。**不改既有通道算例的重力**。
> 同日 `develop`（本次收尾提交，`git log --oneline -3` 查落点）新增可选 `demModel.delay`
> （SI 秒，默认 0）：只门控 DEM 颗粒物理推进，时钟/耦合器照走；2D 门 12 项全绿，3D 走
> `DEMSystem` 通用实现但未单独跑门，ax 不支持 DEM。门 `tests/dem/test_dem_delay.py`；
> 事故经过与重力问题的明确回答见 `../devlog/2026-12/2026-12-02.md` 的 `e-2026-12-02-03`。
> 本文是**现状活文档**（R72）：只写「能力 × 格式 × 验证状态」与证据落点，不写事故经过、
> 不写一次性读数原文；历史与判决细节按 R71 放 `docs/devlog/`、`tests/docs/experiments/`、`docs/audit/`。
> 权威规则仍以 [`../../CONTRIBUTING.md`](../../CONTRIBUTING.md) 为准，本文不得与它冲突。

## 1 为什么需要这张矩阵

DEM 落地后，`src/LBM/` 从「三格式 LBM 求解器」变成「三格式 LBM + 颗粒子系统 + 颗粒内模型」，
能力边界散落在 README、各设计文档、规则书 L01–L23 与实验报告里。问「2D 能不能跑 DEM+热解」
要在四处翻文档。本文把每个功能组合压到一行、每个格子给出一个可复跑的门或明确的债。

状态词（先读口径再看表）：

| 记号 | 含义 | 能据此说什么 |
|---|---|---|
| ✅ | 有常驻门且门读到了东西（R62），读数绑定 commit | 可以说「已验证」；引用前按 R59 标道次/commit |
| ◐ | 代码路径存在，但门不全 / 有登记债 | 只能说「部分」，不能说「通过」 |
| ○ | 离线可用，未接在线管线 | 只能单独跑，不能当耦合结果 |
| ✗ | 未实现 / 未接线（原文没有对应字段或 deposit） | 「不支持」，不是「没跑」 |
| — | 该格式下不成立 | 不要跨格式套用（R29/R30） |

## 2 模块职责与入口（现场目录）

| 包 / 文件 | 角色 | 入口或关键文件 |
|---|---|---|
| `src/LBM/LBM2D/` | 2D 流 + 标量 + BC + 源项 | `app.py` → `lbm -c <case.yaml>` |
| `src/LBM/LBM3D/` | 3D 流 + 标量 + BC + 源项 | 同上 |
| `src/LBM/LBM_ax/` | 轴对称（strict Guo 2009 单格式） | 同上；无 `flowFormat` / `scalarStreamMode`（R40） |
| `src/LBM/common/` | 跨格式 mixin：平衡态、IBM 公共、共享 IO | `_eq.py`、`_ibm.py`、`_shared_io.py` |
| `src/LBM/config/` | 唯一配置入口 + 算例工厂 | `_config_loader.py`、`_case_factory.py`（R49） |
| `src/LBM/run/` | 运行编排、稳定检测、checkpoint、热闸 | `runner.py`、`thermal_guard.py`（R56/R92） |
| `src/LBM/GEO/` | STL / 解析几何 | `src/LBM/GEO/` |
| `src/LBM/util/` | 常量、枚举、checkpoint/单位/校验工具 | `constant.py`、`flag.py`、`checkpoint.py`（R19） |
| `src/LBM/sampling.py` | 场/表面/环体积采样（仓根单文件，不在 `util/`） | `src/LBM/sampling.py`（L17 的点采样缺陷在此） |
| `src/LBM/transport/` | 规定孔隙率下的离线 D2Q5 标量输运研究求解器（未接生产配置路径） | `porous_scalar.py`；生产多孔标量走 `LBM2D mass_fraction_porous` |
| `src/DEM/` | Taichi 颗粒力学子系统（v1） | `python -m DEM -c <yaml>`；`_couple.py` 是唯一 LBM 桥 |
| `src/DEM/_wall.py` | 可选 2-D 解析 S 管壁面（复杂几何 DEM）：严格配置解析 + 有符号距离 oracle + Taichi 投影内联进单步 kernel | `parse_wall_geometry` / `pipe_project` / `wall_project_2d`；门 `tests/dem/test_s_pipe_walls.py` |
| `src/DEM/_couple.py` | DEM 唯一 LBM 桥：流场→颗粒阻力采样（`one-way`；`lb.v`/`lb.rho`） | 联合可视化算例 `configs/dem_flow_coupled_2d.yaml`；门 `scripts/experiments/verify_dem_flow_gif.py` |
| `scripts/figures/make_dem_flow_gif.py` | 按 `lb.step()→dem.step()` 同序步进、逐帧读回 `lb.v`/`lb.rho`+颗粒位置，渲染 2-D 流场+颗粒 GIF | 产出 `docs/figures/dem_flow_coupled_2d.gif` + 元数据 JSON |
| `scripts/experiments/verify_dem_flow_gif.py` | 独立验收：GIF 帧数/尺寸、JSON↔GIF SHA256、耦合生效双探针（coupled vs `mode=off`） | 读数 `tests/docs/experiments/dem_flow_coupled_gif_verify_2026-12-02.json` |
| `configs/dem_lid_cavity_2d.yaml` | 零重力顶盖驱动腔体（up=inlet 顶盖、其余 wall、`gravity: [0,0]`、one-way）算例 | `lbm -c configs/dem_lid_cavity_2d.yaml`；门 `tests/dem/test_dem_lid_cavity.py` |
| `scripts/figures/make_dem_lid_cavity_gif.py` | 按 `lb.step()→dem.step()` 同序步进、逐帧读回流场+颗粒，色标取所有 inlet 最大速度 | 产出 `docs/figures/dem_lid_cavity_2d.gif` + 元数据 JSON（含对齐 cos/位移） |
| `scripts/experiments/verify_dem_lid_cavity_gif.py` | 独立验收：JSON↔GIF SHA256、零重力+随涡三臂探针（coupled / `mode=off` / 重力负控） | 读数 `tests/docs/experiments/dem_lid_cavity_verify_2026-12-02.json` |
| `tests/dem/_lid_cavity.py` / `tests/dem/test_dem_lid_cavity.py` | 零重力/顶盖 BC/有限性/随涡四门（`DEM_GATES=1` 跑重门）；`gate_lid_cavity` 的 `config=` 可选参数为 long 算例复用同一门体 | 门报告 `tests/docs/experiments/dem_lid_cavity_gate_2026-12-02.json` |
| `configs/dem_lid_cavity_2d_long.yaml` | 同零重力顶盖腔体的长时 / 60 颗版本：`endTime=2.0 s`（200000 步）、`maxParticles=64`、注入区放大到 11 列×6 层；其余工作点全部冻结 | `lbm -c configs/dem_lid_cavity_2d_long.yaml --check-config`；门 `tests/dem/test_dem_lid_cavity_long.py` |
| `tests/dem/_lid_cavity_long.py` / `tests/dem/test_dem_lid_cavity_long.py` | long 算例的刻度/冻结工作点快门 + 复用未改判据的 25 项物理门（`DEM_GATES=1`） | 门报告 `tests/docs/experiments/dem_lid_cavity_long_gate_2026-12-02.json` |
| `src/LBM/DPM/` | 旧颗粒通道（实验性，硬耦合 `lb.v`/`lb.solid`） | `docs/dev/dpm-experimental-decision.md` |
| `src/LBM/particle1d/` | 离线球对称颗粒内热解（P0，纯 NumPy） | `LBM.particle1d.Particle1D` / `BatchedParticle1D` |

## 3 主矩阵：能力 × 格式

> 门列只给**路径**；要引用「绿」必须自己按 R59 重跑或引用同 commit 的台账。
> 本轮（2026-12-01）全新重跑的只有 §6 列出的命令，其余单元格的 ✅ 是既有门状态，不代表本轮重跑。

| 能力 / 组合 | 2D | 3D | ax | 证据门 / 说明 |
|---|---|---|---|---|
| 流场 BGK | ✅ | ✅ | ✅ | `tests/flow/`、`tests/axisym/`；ax 为 strict 变换 Guo 2009 |
| 流场 MRT | ✅ | ✅ | ✅ | `tests/flow/test_mrt_full.py`；MRT+IBM Re≥100 失稳（L03） |
| 流送 AB / AA / SLBM | ✅ AB/AA/SLBM | ✅ AB/AA | ✅ AB/AA；SLBM 禁用 | R40；`scripts/experiments/extract_kernel_formulas.py shapes`。ax AA 自 2026-12-09 起支持定向 z 面（inlet/inlet_flow/outlet；outlet_convective 仅在 `outletConvectiveMassConserving` 下），其余定向类型响亮拒绝；单缓冲奇偶纹波是已知限制（见 devlog 2026-12-09） |
| 温度场（被动 / 变密度） | ✅ | ✅ | ✅ | `tests/scalar/test_trange_unclamp_2d3d.py`、`tests/core/test_trange_linear_map_3d.py`；Trange 是仿射不是钳位（R24） |
| 化学 / 物种 | ✅ 浓度 + 质量分数 | ✅ 仅 `concentration` | ✅ 浓度 | R31 / L11；3D 写 `mass_fraction` 响亮失败 |
| 多孔（Darcy / Forchheimer） | ✅ 单通道 | ◐ 双计未修 | ✅ 单通道 | R27 / L05；3D 门 `tests/axisym/test_ax_cr_operator_identity.py` 管 ax |
| 辐射（流体/表面） | ✅ | ✅ | ✅ | R77；表面温度在 1 mm 网格不收敛（L18），判据用球心/等深度 |
| IBM（直接力，Guo 力项） | ✅ | ◐ AB 路径 | ◐ AB 路径 | R22/R23；`tests/flow/test_ibm_cylinder_guard.py`；ax/3D 合力口径不同 |
| DPM 颗粒（旧通道） | ◐ 实验性、硬耦合、未知键静默 | ✗ | — | `docs/dev/dpm-experimental-decision.md`；2D 之外未接 |
| DEM 纯力学（无流体） | ✅ | ✅ | — | `tests/dem/run_benchmarks.py` 23 门 0 FAIL @ `1c46938e0` |
| DEM Taichi 后端选择（`basic.arch` → `DEMSystem(arch=)`） | ✅ cpu | ◐ 通路径、无单独 GPU 门 | — | `src/DEM/_backend.py` 严格闭集 `cpu\|cuda\|gpu\|vulkan`；静默回落 x64 响亮失败；默认 CPU 逐位不变；`tests/dem/test_dem_arch.py` 默认道。本机无 GPU，GPU 路径上限**未实测**（SKIP，禁止伪造读数），见 `docs/design/dem-module.md` §9 |
| DEM 延迟启动 `demModel.delay` | ✅ 12 门 | ◐ 通用实现、无单独门 | — 不支持 DEM | `tests/dem/test_dem_delay.py`（7 配置 + 5 physics，`DEM_GATES=1`）；`DEMSystem.set_delay` 只门控 `_advance_kernel`，时钟/耦合器照走、延迟期 two-way 反作用为 0；默认 0 与缺键逐位兼容；门绑本次收尾提交（`git log`），上游验收全绿。**不改重力**（耦合算例仍 `gravity: [0.0, -9.81]`） |
| DEM 接触 / 堆积 / 壁面 | ✅ | ✅ | — | G5 两维 PASS；滚动摩擦无门（`docs/design/dem-module.md` §6） |
| DEM 复杂几何壁面（2-D 解析 S 管） | ✅ | ✗ 解析器拒绝 | — 不支持 | `tests/dem/test_s_pipe_walls.py`（逐帧 `max(\|s\|+r−W)` 门）+ `tests/docs/experiments/dem_s_pipe_2d.json` @ `2ead55474`；算例 `configs/dem_s_pipe_2d.yaml`。**纯 DEM / 2D-only / 未接 LBM 耦合**：硬准入 `walls.bc=project` 且 `coupling.mode=off`，其他组合 `ValueError` |
| DEM ↔ 流场 单向（阻力） | ✅ | ◐ 代码同路径、无单独门 | — | 2D 门 `gate_one_way_non_reacting`；独立双探针证实耦合生效（coupled Δvx=+1.14e-6 vs control `off`=0.0，`tests/docs/experiments/dem_flow_coupled_gif_verify_2026-12-02.json` @ `0d1283457`），但拖曳幅值小、非定量对标（设计文档 §6） |
| 流场 + 颗粒联合可视化（one-way 逐帧 GIF） | ✅ | ✗ 未做 | — 未做 | 真实 LBM 通道流逐帧读回 + 颗粒叠加，64 帧 / 1056×572；生成 `scripts/figures/make_dem_flow_gif.py`、独立验收 `scripts/experiments/verify_dem_flow_gif.py`（8 项 PASS）；图 `docs/figures/dem_flow_coupled_2d.gif`、算例 `configs/dem_flow_coupled_2d.yaml`。**2D-only / CPU / 单向；未做 3D / 热解 deposit / 双向反作用** |
| DEM 零重力顶盖腔体随涡（one-way） | ✅ | ✗ 未做 | — 未做 | `configs/dem_lid_cavity_2d.yaml`（up=inlet 顶盖 / `gravity:[0,0]` / 零初速）；四门 `tests/dem/test_dem_lid_cavity.py`（默认道 5+1，`DEM_GATES=1` 6 passed）；GIF 21 帧、独立验收 PASS，位移 0.673 L_x、cos 0.892、`off` 对照 0、重力负控 Δy=−2.92e-3 m。报告 `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md` @ `9834e860d`。**机制证据非定量 Stokes 对标；2D-only / CPU / one-way** |
| DEM 零重力顶盖腔体随涡**长时 / 60 颗**（one-way） | ✅ | ✗ 未做 | — 未做 | `configs/dem_lid_cavity_2d_long.yaml`（只改 `endTime=2.0 s` / 200000 步、注入 60 颗、`maxParticles=64`、注入区放大到 11 列×6 层；工作点/种子/材料/零重力冻结）；同一门体 `tests/dem/_lid_cavity.py::gate_lid_cavity(config=…)` + `tests/dem/test_dem_lid_cavity_long.py`（`DEM_GATES=1`）；GIF 41 帧 / 1.08 MB、`verdict=PASS`（18 项 JSON 检查 + 三臂探针）、位移 0.876 L_x、cos 均值 0.716、`off` 对照 0、重力负控 Δy=−2.16e-3 m；**物理门 25/25 PASS**（首轮 F4 全段拟合 −1.3786e-3 FAIL；按回环反馈只把严格分支 F4 测量窗口改为充分发展后半段，得 +1.3511e-3 m/s；阈值 −1e-4 与 25 项检查未放宽，已提交）。`t_end/τ_v=4.608` **才启用严格 F1–F5 口径**（短算例 0.46 只做初期）。证据 `tests/docs/experiments/dem_lid_cavity_long_report_2026-12-02.md`。**机制证据非定量 Stokes 对标；2D-only / CPU / one-way** |
| DEM ↔ 流场 双向（冲量记账） | ✅ | ✗ 记账门 v2 债 | — | 2D `ledger_residual=8.57e-4`、`booked_residual=5.74e-11` @ `1c46938e0` |
| DEM ↔ 温度场 `T` | ✗ | ✗ | — | DEM 核无颗粒温度字段；`_couple.py` 只采 `lb.v` |
| DEM ↔ 组分场 `Y` / 挥发分注入 | ✗ | ✗ | — | 无 deposit 通道；气固同相位记账另见 `tests/core/test_gas_solid_ledger_2d3d_ax.py`（管连续相） |
| DEM ↔ 辐射热流 | ✗ | ✗ | — | 无颗粒热流采样；现有辐射只作用网格相 |
| 颗粒内热解 `particle1d` | ○ 离线 | ○ 离线 | ○ 离线 | `tests/particle1d/`；与 DEM 无连接 |
| DEM + 在线热解（颗粒失重→气相） | ✗ | ✗ | — | 本文 §5 的 P3 目标，尚未开工 |

### 读表注意

- ✗ 是「没有代码字段/通道」，不是「测试没跑」；例如 DEM 的 `_core.py` 字段清单里没有 `T`/`Y`，
  补一个测试不会让它变 ✅。
- 2D 按单位深度记账（`m`、`dx²`），3D 用标记级/环体积加权；两套读数不能直接比（R23）。
- ax 的标量出口补偿不带 `r`、环积分分母 `Σ2πr`（R30）；2D 的墙 on-grid 与 ax cell-centred 不可互套（R29）。
- 复杂几何 DEM 只有 2-D 解析 S 管一条路（`src/DEM/_wall.py`）：3D/ax 不支持，准入硬钉
  `walls.bc=project` + `coupling.mode=off`。它是**纯 DEM 几何能力、未接 LBM 耦合**，不能当
  DEM ↔ 流场的阻力/换热结果引用（配置严格性门 `tests/dem/test_s_pipe_walls.py`）。
- `demModel.delay` 只是 DEM 的**启动时刻**开关（默认 0）：只跳过颗粒推进，不改重力/初速/流场；
  3D 虽走同一份 `DEMSystem` 实现但无单独门，不能把 2D 的 12 门绿读成 3D 已验证。重力问题的
  完整回答（耦合算例 `configs/dem_flow_coupled_2d.yaml:79` = `[0.0, -9.81]`、SI、delay 不触碰它）
  见 `../devlog/2026-12/2026-12-02.md` 的 `e-2026-12-02-03`。

## 4 组合级验收状态（用户视角的「能跑什么」）

| 组合 | 状态 | 跑法 / 证据 |
|---|---|---|
| 2D 流 + 热 + 化学 + 多孔 + 辐射 | ◐（各能力门分列，组合未整体验证；无「一键全开」总门） | `configs/` 算例 + `tests/core`、`tests/flow`、`tests/scalar`；R63 要求逐能力判据 |
| 3D 流 + 热 + 化学（+ 多孔/辐射） | ◐ 多孔双计 L05 未闭 | 3D 慢道；`tests/core/test_capacity_floor_tradeoff.py` 等 |
| ax 流 + 热 + 化学 + 多孔 + 辐射 | ◐ 生产热解迁移进行中（README §Development Status） | `tests/axisym/`；L16–L19 限制须一并读 |
| 纯 DEM（2D/3D，无 LBM） | ✅ | `.venv/Scripts/python.exe -m DEM -c configs/dem_freefall_2d.yaml --steps 50`（本轮默认道复跑 exit 0，输出见本轮产出 `changes.md`） |
| 纯 DEM 2-D 复杂几何（S 管壁面，无 LBM） | ✅（逐帧壁面门六项全过 @ `2ead55474`） | `.venv/Scripts/python.exe -m DEM -c configs/dem_s_pipe_2d.yaml --steps 900`；图 `docs/figures/dem_s_pipe_2d.png`；读数 `tests/docs/experiments/dem_s_pipe_2d.json`。**2D-only；未接 LBM 耦合** |
| DEM + 2D 流场单向（流场+颗粒联合可视化） | ✅（独立验收 8 项全 PASS @ `0d1283457`） | `.venv/Scripts/python.exe scripts/figures/make_dem_flow_gif.py` + `verify_dem_flow_gif.py`；算例 `configs/dem_flow_coupled_2d.yaml`；图 `docs/figures/dem_flow_coupled_2d.gif`（64 帧/1056×572）；读数 `tests/docs/experiments/dem_flow_coupled_gif_verify_2026-12-02.json`。**2D-only / CPU / one-way；未做 3D / 热解 / 双向**；拖曳量级极小属明示非缺陷注意项 |
| DEM 延迟启动（`demModel.delay`，默认 0） | ✅ 2D（12 门全绿；默认 0 逐位兼容 @ 本次收尾提交） | `tests/dem/test_dem_delay.py`（7 配置 + 5 physics，`DEM_GATES=1`）；`.venv/Scripts/python.exe -m pytest tests/dem/test_dem_delay.py -q` 与 `DEM_GATES=1 ... -q`。只门控颗粒推进，时钟/耦合器照走；**3D 走通用实现但未单独跑门**，ax 不支持 |
| DEM + 2D 流场单向（零重力顶盖腔体随涡） | ✅（四门 PASS @ `9834e860d`；GIF 21 帧 + 独立验收 PASS） | `.venv/Scripts/python.exe scripts/figures/make_dem_lid_cavity_gif.py` + `verify_dem_lid_cavity_gif.py --probe-steps 4000`；算例 `configs/dem_lid_cavity_2d.yaml`；图 `docs/figures/dem_lid_cavity_2d.gif`；报告 `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md`。**2D-only / CPU / one-way；零重力；未做 3D / 热解 / 双向；非定量 Stokes 对标** |
| DEM + 2D 流场单向（零重力顶盖腔体**长时 / 60 颗**） | ✅（GIF 41 帧 + 独立验收 `verdict=PASS`；物理门 25/25 PASS，见 `dem_lid_cavity_long_gate_2026-12-02.json`） | `.venv/Scripts/python.exe scripts/figures/make_dem_lid_cavity_gif.py --config configs/dem_lid_cavity_2d_long.yaml --steps 200000 --frame-every 5000 --gif docs/figures/dem_lid_cavity_2d_long.gif --meta tests/docs/experiments/dem_lid_cavity_long_gif_2026-12-02.json`；`verify_dem_lid_cavity_gif.py --config … --gif … --meta … --out tests/docs/experiments/dem_lid_cavity_long_verify_2026-12-02.json --probe-steps 4000`；`DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem/test_dem_lid_cavity_long.py -q`。**2D-only / CPU / one-way；零重力；非定量 Stokes 对标** |
| DEM + 2D 流场双向 | ✅（2D 记账门） | `tests/dem/_gates.py::gate_coupling`、`gate_coupling_control` |
| DEM + 3D 流场双向 | ◐ 记账门缺 | 代码路径在 `_couple.py`，3D 未单独验证 |
| DEM + 热 / 组分 / 热解 | ✗ | 本文 §5 的后续阶段；现状图见 `docs/figures/dem_coupling_status_2026-12-01.png` |

## 5 开发进展与路线（规划 vs 实绩）

原路线见 [`lbm-dem-biomass-pyrolysis.md`](lbm-dem-biomass-pyrolysis.md) §5：
P0 离线 1D → P1 在线批量 1D → P2 修正 0D 查表 → P3 床层闭合/3D 接线 → P4 接触力学。
实际交付次序与规划不同，这是本次整理最需要写清的事实：

| 阶段 | 规划内容 | 实绩（develop @ 6bed5cc16） | 下一步 |
|---|---|---|---|
| P0 | 离线 1D 球对称热解 | ✅ `src/LBM/particle1d/`；P0 验收 `c6c5525d5` | 保持离线 oracle |
| P1 | 在线批量 1D（参考实现，DPM 通道） | ✗ 未接；旧 DPM 仍是实验性硬耦合 | 若走 DPM 路线先补 P1a 管道与账本 |
| P2 | 修正 0D 查表（生产） | ✗ 未开始 | 依赖 P1 的 1D 结果生成修正表 |
| P3 | 床层水动力 / 3D 接线 / 挥发分注入 | ✗ 未开始 | 先补 3D 双向 DEM 记账基线（v2 债） |
| P4 | 接触力学与非球形 | ✅ 力学部分 v1（DEM 23 门）；非球形 ✗ | 滚动摩擦门、非球形另行提案 |
| 新增 P3' | DEM ↔ 热 / 组分 / 热解 | ✗ 未接线 | 见 `docs/design/dem-module.md` §6 与本文 §3 末四行 |
| P5 | 代理（S1–S4，标签须来自已过 P1 的 1D） | ✗ 未开始：仓库无训练/推理代码 | 先过 P1 的 1D 验收，再谈 S1 标签与 S2/S3/S4 |

> 口径：路线编号沿用原设计文档，不因实绩顺序改名；「P4 力学先落地」是已发生的事实，
> 不要据此宣称 P1–P3 已完成。

## 6 本轮整理做了什么 / 怎么复验

本轮是**文档与结构整理**，没有改任何求解器或公共接口（团队约定第 3 条）：

1. 补本文（能力矩阵 + 进展表 + 证据落点）。
2. README 的 `src/LBM/` 结构图补 DEM/DPM/particle1d/transport/sampling，Format matrix 段补
   「颗粒子系统入口」小表与本文链接。
3. `docs/INDEX.md` §6 挂链；顺手修正该节把 `design/README.md` 误标为「设计文档索引」的旧描述
   （该文件实为前端控制台设计资产索引）。
4. `CHANGELOG.md` `[Unreleased]` 记一条行为无变的文档条目（R71/R85）。
5. 验证命令与读数写在本轮产出 `.workflow-lite/runs/20261201-135141-bf97/out/changes.md`；
   本矩阵不承载一次性读数（R72）。

复验清单（任何引用「绿」之前重跑，标注道次/commit）：

```bash
make lint                                   # 语法 + ruff + doc-links
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem -q
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 300
.venv/Scripts/python.exe -m pytest tests/dem/test_dem_delay.py -q          # DEM delay 配置 7 门
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem/test_dem_delay.py -q  # DEM delay 全 12 门
.venv/Scripts/python.exe -m pytest tests/dpm -q
.venv/Scripts/python.exe -m pytest tests/particle1d -q
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --help  # 列出门名与选项（--isolate / --strict 等）
```

全量快道在本机曾以 R60 的 access violation 中断（读取见 CHANGELOG 的 DEM 条目），
按 R59 不写「全量绿」；慢道未跑的腿一律标未跑。

## 7 已知限制（与本矩阵直接相关）

| 限制 | 影响格子 | 退役条件 |
|---|---|---|
| L03 MRT+IBM Re≥100 失稳 | 2D/3D 流场 MRT + IBM | MRT+IBM 在 Re≥100 稳定复现 |
| L05 3D 多孔阻力双计 | 3D 多孔 | 单通道修复 + NEE/REG 位级 A/B |
| L11 3D 不支持质量分数扩散 | 3D 化学 | 3D 质量分数扩散实现 + 门 |
| L18 表面温度 1 mm 网格不收敛 | 三格式辐射/表面 | 球心/等深度判据 + ≤0.5 mm 同网格复跑 |
| L20 ax 组分边界通量无求解器账簿 | ax 化学通量 | 恢复分布级账簿 |
| L21 3D AA 标量单缓冲方向偏置 | 3D AA 标量判据 | 判据用 `streaming: ab`；双缓冲落地 |
| L23 标量输运不守恒焓 | 三格式热判据 | 跨网格括号；面通量 + 容量地板 |
| 3D DEM 双向记账门缺（v2 债） | DEM+3D 双向 | 补门并与 2D 账本对齐 |
| 3D DEM delay 门缺（2D 12 门已绿，3D 仅通用实现） | DEM 延迟启动在 3D 的可信度 | 3D 专测 + 位级 A/B；同步更新本文 §3/§4 |
| 复杂几何 DEM 为 2-D-only 且未接 LBM 耦合 | DEM 复杂几何壁面（S 管）；3D/ax 格子标 ✗/— | 3D/ax 解析壁面 + 耦合模式下壁面投影接通后，同步更新本文 §2/§3/§4 对应格子 |
| 流场 + 颗粒联合可视化为 2-D-only / CPU / 单向 | DEM ↔ 流场单向可视化格子；3D/ax 标 ✗/— | 3D/ax 联合可视化 + 双向反作用接通后，同步更新本文 §2/§3/§4 对应格子 |
| 零重力顶盖腔体随涡为 2-D-only / CPU / 单向且非定量 Stokes 对标 | DEM 零重力顶盖腔体随涡格子；3D/ax 标 ✗/— | 3D/ax 或双向反作用接通、或做了定量 Stokes 对标后，同步更新本文 §2/§3/§4/§8 与本条 |
| 长时零重力顶盖腔体（2.0 s / 60 颗）同样是 2-D-only / CPU / one-way / 零重力、非定量 Stokes 对标；60 颗依赖放大注入区与 `seed=20261202` | DEM 长时随涡格子；3D/ax 仍 ✗/— | 3D/ax、双向反作用或定量 Stokes 对标落地后，与上一行一起更新；换种子/注入区须重出长时证据 |

## 8 相关文档

- [`dem-module.md`](dem-module.md)：DEM 公共接口、闭集键、门判据、验证缺口。
- [`../figures/dem_lid_cavity_2d.gif`](../figures/dem_lid_cavity_2d.gif)：2-D 零重力顶盖驱动腔体
  「流场 + 颗粒」随涡可视化（21 帧 / 1056×572，`up` 面 inlet 顶盖、`gravity:[0,0]`、零初速）。
  **2D-only / CPU / one-way；机制证据非定量 Stokes 对标**。生成脚本
  [`../../scripts/figures/make_dem_lid_cavity_gif.py`](../../scripts/figures/make_dem_lid_cavity_gif.py)，
  独立验收 [`../../scripts/experiments/verify_dem_lid_cavity_gif.py`](../../scripts/experiments/verify_dem_lid_cavity_gif.py)，
  报告 `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md`，算例 `configs/dem_lid_cavity_2d.yaml`。
- [`../figures/dem_lid_cavity_2d_long.gif`](../figures/dem_lid_cavity_2d_long.gif)：同一零重力顶盖腔体的
  **长时 / 60 颗**版本（200000 步 / 41 帧，`endTime=2.0 s`，放大注入区容纳 60 颗；其余工作点冻结）。
  **2D-only / CPU / one-way / 零重力；机制证据非定量 Stokes 对标**。算例
  `configs/dem_lid_cavity_2d_long.yaml`，门 `tests/dem/test_dem_lid_cavity_long.py`，
  验收 `tests/docs/experiments/dem_lid_cavity_long_verify_2026-12-02.json`。
- [`src-restructure-2026-10.md`](src-restructure-2026-10.md)：求解器内部结构重构的分阶段方案（S1–S4）。
- [`lbdem_pyrolysis_acceptance_design_2026-11-30.md`](lbdem_pyrolysis_acceptance_design_2026-11-30.md)：热解验收判据（P0–P5 阶段门）。
- [`../dev/dpm-experimental-decision.md`](../dev/dpm-experimental-decision.md)：旧 DPM 的实验性边界。
- [`../figures/dem_coupling_status_2026-12-01.png`](../figures/dem_coupling_status_2026-12-01.png)：颗粒通道连接现状图；图头读数分别绑 `1c46938e0`（23 门）与 `c64591c84`（pytest），当前树未重跑门。
- [`../../scripts/figures/make_dem_status_diagram.py`](../../scripts/figures/make_dem_status_diagram.py)：该图的生成脚本（可复现，读数出处写在 docstring）。
- [`../figures/dem_s_pipe_2d.png`](../figures/dem_s_pipe_2d.png)：2-D S 管颗粒轨迹（纯 DEM / 2D-only，未接 LBM 耦合）；生成脚本
  [`../../scripts/figures/make_dem_s_pipe_figure.py`](../../scripts/figures/make_dem_s_pipe_figure.py)，
  读数 `tests/docs/experiments/dem_s_pipe_2d.json`，算例 `configs/dem_s_pipe_2d.yaml`。
- [`../figures/dem_flow_coupled_2d.gif`](../figures/dem_flow_coupled_2d.gif)：2-D DEM–LBM 单向耦合
  「流场 + 颗粒」联合可视化（真实 LBM 通道流逐帧驱动 DEM 颗粒，64 帧/1056×572）。**2D-only /
  CPU / one-way；未做 3D / 热解 / 双向反作用**；拖曳量级极小属明示非缺陷注意项。生成脚本
  [`../../scripts/figures/make_dem_flow_gif.py`](../../scripts/figures/make_dem_flow_gif.py)，
  独立验收 [`../../scripts/experiments/verify_dem_flow_gif.py`](../../scripts/experiments/verify_dem_flow_gif.py)，
  读数 `tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json` 与
  `tests/docs/experiments/dem_flow_coupled_gif_verify_2026-12-02.json`，算例 `configs/dem_flow_coupled_2d.yaml`。
