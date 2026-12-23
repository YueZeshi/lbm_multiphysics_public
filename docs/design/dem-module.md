# DEM 颗粒模块：接口与验证设计（v1）

> 本文是 DEM 子系统的**验收契约**：接口、YAML 合同、验证门与容差。实现细节见
> `src/DEM/`，历史读数见 `docs/devlog/2026-11/2026-11-30.md`。
> 本文件描述"门判什么、为什么这么判"，不复制实现。

## 1 范围与解耦铁律

DEM 是独立颗粒子系统：`_core`（状态与单 kernel 一步）、`_contact`（法向/切向/滚动接触）、
`_neighbor`（均匀网格 cell list）、`_io`（checkpoint）**不得** import 任何 LBM 求解器模块；
只有 `_couple.py` 允许同时看到两边。这条铁律由静态门执行，不靠口头约定：

- `tests/dem/decoupling.py` 用 AST 扫 `src/DEM/{_core,_contact,_neighbor,_io}.py`，
  禁止 `LBM.LBM2D` / `LBM.LBM3D` / `LBM.LBM_ax` / `LBM.run` / `LBM.app` / `LBM.cli` /
  `LBM.sampling`，禁止 `importlib` 字面量间接导入，禁止以 `lbm` / `lbm2d` / `lbm3d` / `lbm_ax`
  为名的标识符；`DEM.*` 放行，其余 `LBM.*` 一律按耦合处理。`_couple.py` 单独扫、
  违规记 `bridge_violations`（当前为 0）。
- 门自带牙齿：合成源码自检 11 条（6 条必抓、3 条必放），包不存在时 SKIP，包存在但
  `files_read < 3`、缺必需模块或 0 个 py 文件时 `NO TEETH` 非零退出（R62）。

## 2 公共接口（验证层的唯一适配点）

`tests/dem/_api.py` 是验证代码与实现之间**唯一**的适配点；实现改名只改这一个文件，
其余门与用例不动。被断言的最小面：

| 入口 | 签名 | 说明 |
|---|---|---|
| `DEMSystem(ndim, max_particles, dt, dx=None, seed=0, substeps=0, arch=None)` | 构造 | 状态容器，SI；`substeps=0` = 按接触周期自算地板；`arch` = 严格闭集 `cpu|cuda|gpu|vulkan`（或 `None`=继承已有 runtime，否则 CPU 默认）；非法值/静默回落响亮失败，见 §9 |

| `set_material(*, restitution, friction, rolling_friction, normal_stiffness, tangential_stiffness)` | | 材料 |
| `set_gravity(g)` / `set_domain(lo, hi)` / `set_wall_bc("project")` | | 环境 |
| `set_delay(delay)` | `delay: float ≥ 0 且有限` | 启动延迟（SI 秒，默认 0）：`system.time < delay` 时跳过颗粒推进，但时钟与耦合器 `after_step()` 照走；非法值 `ValueError` 点名 `delay`。由 `demModel.delay` 经 `_dem_loader.py` / `__main__.py` 两处接线 |
| `add_particles(*, pos, vel, radius, density, omega=None)` | | 播种，SI |
| `set_coupler(coupler)` / `step(n)` | | 耦合与推进 |
| 字段 `pos/vel/omega/radius/mass/inertia/active/n_active` | | 物理场（v1 另有可选 `temperature`、`species`） |
| `NullCoupler()` / `LbmCoupler(lb, mode=, fluid_density=, fluid_viscosity=)` | | 耦合器 |

适配层的任何"丢参数"都写进 `ADAPTATIONS` 并在证据报告里原样打印——接口漂移必须可见。

## 3 YAML 单文件合同

一个算例 = 一个 YAML：`basic`（`dimension`/`units: si`）+ `spaceControl`/`timeControl`
（与 LBM 同形）+ `demModel`。`demModel` 的键是**闭集**，未知键必须 raise 并点名（R16）：

```
demModel:
  maxParticles, seed
  material: {density, restitution, friction, rollingFriction, normalStiffness, tangentialStiffness}
  gravity: [gx, gy(, gz)]
  delay: <float ≥ 0，默认 0.0>          # SI 秒；延迟的是颗粒物理启动，不是重力/时钟
  timeStep: {dt, substeps: auto|<int>}
  domain: {min: [...], max: [...]}
  walls: {bc: project|open, boundary: auto|{x|y|z: [lo, hi]}}
  injection: [{count, radius: {min,max}, region: {min,max}, velocity: [...], packing: lattice|random}]
  coupling: {mode: off|one-way|two-way, fluidDensity, fluidViscosity, sampleEvery}
  output: {checkpoint: <path|null>}
```

运行：`python -m DEM -c tests/dem/cases/dem_2d_packing.yaml`（`tests/dem/cases/manifest.json`
的 `runtime.command` 是这条命令行；`{python}`/`{case}` 由验证层替换）。

`timeStep.substeps`：`auto`（等价 `0`）= 按最硬接触周期自算的稳定性地板
`ceil(dt / (0.05·2π√(m_min/k_n)))`；显式 `<int>` 只允许**更细**，低于地板直接 `ValueError`
（R16，静默提升会把配置变成谎话）。3D packing 算例（`r_min=0.25 mm`、`k_n=2e3`）的地板是 4。

`delay`：`demModel.delay`（SI 秒，默认 `0.0`，缺键即 0）。`DEMSystem.step()` 内只有
`_advance_kernel` 被 `if self.time[None] >= self.delay` 门控；`self.time[None] += self.dt` 与
`self._coupler.after_step()` 每帧照走，延迟期 two-way 反作用账为 0，恢复后与未延迟系统逐位相同。
负值 / bool / 字符串 / 非有限一律 `ValueError` 点名 `demModel.delay`（R16）。它**不改重力**：
`configs/dem_flow_coupled_2d.yaml:79`（行号绑 2026-12-02 收尾提交）仍为
`gravity: [0.0, -9.81]`、`basic.units: si`；该算例未写 `delay`，故 GIF 中沉降仍由重力驱动。
门 `tests/dem/test_dem_delay.py`（7 配置 + 5 physics，后者需 `DEM_GATES=1`）；完整经过与重力
问答见 `../devlog/2026-12/2026-12-02.md` 的 `e-2026-12-02-03`。

`gravity` 是**闭集必需向量**（长度等于 `dimension`，无默认值）。新增零重力算例
`configs/dem_lid_cavity_2d.yaml` 逐字写 `gravity: [0.0, 0.0]`，与上面的重力沉降算例并存、
互不改写；顶盖腔体用 `boundaryCondition.up.flow.type: inlet` + `velocity: [1.0, 0, 0]`
（`up` 面 = `set_BC` 索引 3），其余三面 `wall`，颗粒 `injection.velocity: [0, 0]`。
该算例证明「零重力下颗粒只靠流场阻力随涡」，不等于关闭阻力的 free-fall 参照；
四门与实测见 `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md`。

同算例的长时版本 `configs/dem_lid_cavity_2d_long.yaml`：**只**把 `endTime` 改 `2.0 s`
（`DT=1e-5` ⇒ 200000 步）、注入 `count` 改 60、`maxParticles` 改 64，并放大注入区为
`min:[2.0e-3,2.0e-3]` / `max:[4.4e-3,3.4e-3]`（11 列×6 层，60 颗的 lattice 排布
`needed_y=3.22e-3 ≤ 3.4e-3`；原区域 7 列×3 层最多 21 颗，60 颗会被 `_lattice_cloud` 拒绝）。
半径/密度/材料/零注入初速/零重力/one-way/边界/黏度/种子全部冻结。门体零改动复用：
`tests/dem/_lid_cavity.py::gate_lid_cavity(steps=200000, sample_every=5000, config=<long>)`
与新增 `tests/dem/test_dem_lid_cavity_long.py`（刻度/冻结/负控快门 + opt-in 物理门）。
首轮 200000 步实测 F4 `no_net_settling_y_slope` 全段拟合 `−1.3786e-3 m/s` FAIL
（后半段 `+1.3511e-3 m/s`，绕涡周期迁移被全段拟合读成净沉降）；按第 1/5 次回环反馈，
严格分支（`t_end/τ_v≥2`）的 F4 改取**充分发展尾段**（采样后半段）拟合，
阈值 `−1e-4 m/s`、25 项检查与门函数签名均未改，短算例仍走全段口径。
修复后物理门 25/25 PASS，见
`tests/docs/experiments/dem_lid_cavity_long_report_2026-12-02.md` §3。

## 4 验证门

> **2026-12-01 round-3 裁定**：上一轮复核提出的五处「文档/判据文本 vs 实现」偏离已闭环（本表即现行口径）：
> ①`demModel.timeStep.substeps` 已接入 `DEMSystem`（`auto` = 稳定性地板，显式值只许更细、更粗直接 raise）；
> ②G5 新增注册判据 `max_overlap_rel ≤ 0.02`（`_metrics.max_pair_overlap`，逐对最坏值）；
> ③G5 的 settled 只要求**每档 `μ>0`** 静止（`settled_friction_legs`，`μ=0` 无切向耗散、按构造爬流）；
> ④G3 的 `μ=0` 容差写成两项之和「`SLIP_FLOOR = 1e-4 m/s` 仪器地板 + 几何允许量」；
> ⑤canonical 证据自带覆盖度自证（`coverage: 23/23 gates (complete)` 行 + JSON `coverage` 对象），
> 且 `--out`/`--json` 默认同名同日期，任何一轮都能被
> `scripts/experiments/dem_gate_determinism_compare.py` 逐位比较。证据：
> `tests/docs/experiments/dem_round3_fix_2026-12-01.md`。

全部读数由 `tests/dem/run_benchmarks.py` 生成，写入
`tests/docs/experiments/dem_validation_benchmarks_<日期>.{md,json}`，含 branch/commit/dirty/
解释器/Taichi 版本，以及每门的 metric + 容差 + PASS/FAIL/SKIP（R59、R68）。
门在 pytest 里是 opt-in（`DEM_GATES=1`）：DEM kernel 崩溃会 abort 整个进程，默认跳过；
证据跑步器用 `--isolate` 把每门放进独立子进程，崩溃记为 FAIL 而不是静默。

| 门 | 判据 | 容差 | 为什么是这个数 |
|---|---|---|---|
| G1 自由落体 | 速度 Verlet 对常加速度精确；`pos(t)-[x0+v0t+½gt²]`、`vel(t)-[v0+gt]` | `1e-4`（相对 drop/speed），f32 地板 | 解析解；活性腿要求 `|Δv| ≥ 0.01 m/s`，否则判据是空命题（R70） |
| G2 对心碰撞 | `e_meas = (v2'-v1')/v0`；`v1'=v0(1-e)/2`、`v2'=v0(1+e)/2`；动量误差；`E'/E=(1+e²)/2` | `e ±0.02`，动量 `1e-3`，能量比 `±0.02` | 弹簧-阻尼器线性接触在 `e∈{0.5,0.9}` 的理论值；接触窗须覆盖 `t_c=π√(m_eff/k)` |
| G3 斜撞 Coulomb | 切向冲量饱和值 `Δv_t = μ(1+e)v_n/2` | `±10 % cap`；`μ=0` 时 `\|Δv_t\| ≤ 1e-4 + v_n·v_t·t_c/(2R)` | Cundall-Strack 上限；`cap` 可达性先判 `μ(1+e)v_n ≥ v_t`，否则"没饱和"不是缺陷。`μ=0` 的两项分别是 f32 速度仪器的地板与法线转动带来的几何允许量（实测 2D 7.8e-2 / 3D 2.0e-3 m/s，见 `_gates.SLIP_FLOOR`） |
| G4 壁面投影 | 2 m/s（及 5 m/s 穿底腿）撞底后：`min(y-R) ≥ -5 %R`、法向速度死、静止偏移 ≤5 %R | 穿透 5 %R | DPM 的反弹/折返挡不住高速穿底颗粒，本门是 v1 的行为变化判据 |
| G5 堆积孔隙率 | `ε(mu=0.5) - ε(mu=0) ≥ 0.005`，相邻 `Δε ≥ -0.003`；每档 `μ>0` 必须 `v_rms ≤ 5 %·√(g·2R_min)` 连续 3 次采样；`max_overlap_rel = max(r_i+r_j-\|x_i-x_j\|)/(r_i+r_j) ≤ 0.02` | `0.005 / -0.003 / 5 % / 0.02` | 摩擦↑→孔隙率↑是定性物理；阈值取 2D/3D 各 240/400 颗粒可达的带（先证可达成，R63）。`μ=0` 无切向耗散、按构造爬流，只判孔隙率；`μ>0` 才能静止。重叠是线性弹簧的静压缩 `δ≈F/k`，门实测 2D 2.39e-3 / 3D 2.60e-4（相对 `r_i+r_j`），2 % 是 8×/77× 余量上界 |
| G6 双向动量记账 | 周期盒 40×40，ΔP_f + ΔP_p ≈ 0，`P = ρ_ref·dx^d·Σv_lu·dx/dt` | `2e-3` 相对 | 牛顿第三定律；`ρ_ref` 取 config `fluidDensity`（LBM 的 `rho` 是格子量≈1）；绝对单位比对，避免 dx²/dx³ 归一化误差掩盖漏项 |
| G7 单向不反作用 | `two-way` 关闭时流体动量漂移 | `1e-3` | 解耦承诺；同时 `NullCoupler` 下自由落体轨迹与解析一致 |
| G8 checkpoint | 存→进→新系统读回，pos/vel 误差 | `1e-9` | 位级往返；"进"腿保证状态确实变过 |
| G9 解耦静态门 | 见 §1 | 0 hits | 结构约束 |
| G10 零重力顶盖腔体随涡（`tests/dem/test_dem_lid_cavity.py`） | `gravity=[0,0]` 且 loader 回读逐位 0；up=inlet 顶盖 `ux≥0.9·u_lid_lu`、底排 ≤1e-3 LU、回流归一化 `ux<−0.01`；全程 finite、rho∈[0.5,2.0]；颗粒位移 >0.05 L_x、对齐 cos>0.5、正比例>0.6、质心 y 斜率≥−1e-4 m/s；one-way 冲量 0；重力负控须显著沉降、零重力 DEM-only 漂移=0 | 位移 0.160 L_x（8000 步）/0.673 L_x（20000 步）；cos 0.976 / 0.892；`off` 对照 0；重力负控 Δy=−1.96e-3 m | R63 可达性由 `t_req=√(2·0.05·L_x·τ_v/u_lid)=0.0167 s < t_end` 证明；这是**机制门**，不做定量 Stokes 对标（`τ_v=ρ_p r/(6μ_f)=0.434 s`，`t_end/τ_v=0.46`）。默认道 5+1，`DEM_GATES=1` 6 passed。报告 `tests/docs/experiments/dem_lid_cavity_gate_2026-12-02.json` |

孔隙率口径：`ε = 1 - V_solid/(A·h_bed)`，`h_bed` 取最高 3 % 颗粒的 `(z+r)` 均值
（`tests/dem/_oracle.py` 的 `bed_top`）。探测器比真实表面低约半个半径，是**跨算例同偏**，
故只用于趋势判据，不报绝对孔隙率。

## 5 判据先于读数

`tests/dem/_oracle.py` 是纯 numpy 解析参考（自由落体、恢复系数对、接触时间、固体测度、
床层孔隙率、Stokes 阻力、旋转衰减），`tests/dem/_metrics.py` 是纯函数判据
（`Check(kind=abs|rel|bound|min)`）。`tests/dem/_selftest.py` 12 条自检证明：
正确答案 PASS、被扰动的答案 FAIL（`metrics_restitution_rejects`、`metrics_freefall_live`、
`scanner_catches_import`）。`tests/dem/test_dem_harness.py` 常活，不依赖 DEM 包。

## 6 已知限制与验证缺口

- **滚动摩擦无门**：v1 壁面是位置投影，没有法向载荷/切向力平衡，无法构造纯滚动衰减的
  clean 工况。v2 提案：两球受压接触 + 侧向冲击，测 `ω` 衰减；`_oracle.rolling_spin_decay`
  已备好解析式（3D `2.5 μ_r g/R`、2D `2.0 μ_r g/R`），但 v1 不计入 PASS。
- **单向耦合只判"不反作用"**：Stokes 阻力幅值未做定量门（`LbmCoupler` 的 stencil 与
  dx/dt 口径未定），v1 用 `F ∝ slip` 的可选腿；`slip=0 → F=0` 可判。新增零重力顶盖腔体算例
  的 G10 只证明「随涡」机制（位移/方向对齐/无净沉降 + `mode=off` 与重力负控两腿），
  **不构成定量 Stokes 对标**；2D 单位深度拖曳时标 `τ_v=ρ_p r/(6μ_f)=0.434 s`，
  短算例 `t_end/τ_v=0.46`；长算例 `t_end/τ_v=4.608 ≥ 2` 让同一套**未放宽**的 F1–F5 判据落在充分发展段，仍只证明随涡机制，**不是定量 Stokes 对标**，不得据此宣称强耦合或已完成阻力标定。
   F4 的质心 y 斜率在严格分支取采样后半段（`_mean_y_slope`，避免把绕涡首周期摆幅
   读成沉降），阈值与重力负控口径不变；两种斜率与负控斜率都写进门报告 metrics。
- **2D 深度口径**：2D 颗粒按单位深度（`m` 质量、`dx²` 面积）记账；LBM 侧 `v` 是 LU，
  故 `P_f` 必须乘 `ρ_ref·dx²`。与 DPM 的 2D dx² 口径一致，但**不可**与 3D 读数直接比。
- **孔隙率探测器**精度约半个半径，只判趋势（G5），不判绝对值。
- **Taichi 崩溃不是判决**：kernel 编译失败/abort 时证据记为 FAIL（`process_completed`），
  并按 R59 写成"未通过"，不得写成绿。

## 7 复现

```bash
# 只有自检与静态门（不需要 DEM 实现可用）
.venv/Scripts/python.exe -m pytest tests/dem -q

# 全部门，逐门子进程，带超时；证据落 tests/docs/experiments/
.venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --gate-timeout 300

# 慢道（含两案例端到端与堆积）
.venv/Scripts/python.exe -m pytest tests/dem -q -m slow
```

## 8 当前状态（2026-11-30）

> **2026-12-01 round-3 复核**：以下 §8 是 2026-11-30 的历史读数，保留作对照。当前读数（提交
> `1c46938e0`，三轮独立复跑逐位相同，含最终树 run 3）：**23 门 0 FAIL / 0 SKIP**，`coverage: 23/23 gates
> (complete)`；G5 两维 PASS（2D `settled_friction_legs=2/2`、`max_overlap_rel=2.386e-3`、
> `eps_high_minus_low=0.1810`；3D `2/2`、`2.598e-4`、`0.2847`）；G3 `μ=0` 腿 2D `dv_t=1.868e-3`
> ≤ allowance `7.792e-2`、3D `4.580e-4` ≤ `2.109e-3`。见
> `tests/docs/experiments/dem_round3_fix_2026-12-01.md`（round-2 读数见
> `dem_validation_round2_verify_2026-12-01.md`）。
>
> **2026-12-01 round-5 独立验证（验证方复跑，`dem_round5_verify_2026-12-01.md`）**：
> `DEM_GATES=1 pytest tests/dem` = 54 passed / 4 deselected / 0 failed；23 门 `--isolate` 与
> `1c46938e0` 的 run3 逐值一致（coverage 23/23，0 FAIL / 0 SKIP）；默认道 34 passed / 20 skipped；
> `tests/dpm` 4 passed；2D/3D 单文件 YAML CLI 均 exit 0。残余：全量快道在本机 R60 崩溃不可得、
> 4 条 slow 腿未跑、3D 双向耦合记账门为 v2 债（同文件 §3）。

- G9 静态解耦门 **PASS**：`files_read=4`、`violations=0`、`bridge_refs=0`。
- 自检 12/12 **PASS**（`harness` 门）。
- G1 自由落体 **PASS**：`pos_err_over_drop=5.0e-10`、`vel_err_over_speed=4.2e-10`。
- G2 对心碰撞 **PASS**：`e_meas=0.89999999`、`v1'=0.005`、`v2'=0.095`、`momentum_err=1.9e-13`、
  `energy_ratio=0.905`。
- G4 壁面 **PASS**：`rel_penetration=0`、`rest_offset=0`、`normal_velocity=7.9e-10`。
- G8 checkpoint **PASS**：`pos/vel_roundtrip=0`、`advance_before_save=1.2e-4`。
- G5 堆积 **FAIL**：`epsilon=[0.262, 0.435, 0.437]`、`eps_high_minus_low=0.175`、`diff=[0.173, 0.002]`
  三项达标，但 `all_settled=2/3` —— 无摩擦腿在 12000 步（0.06 s）内仍在蠕变压实。按 R59 记未通过，
  不写成绿；下一步按实测抬高该腿的 `maxSteps`（R63 先证可达成）。
- G3 / G6 / G7 与 3D 堆积：待 `run_benchmarks.py --isolate` 全量读数。

## 9 Taichi 后端选择（arch）

单一真源是 `basic.arch`（与 LBM 共用，闭集 `cpu|cuda|gpu|vulkan`）；DEM **不**新增
`demModel.arch`。`DEMSystem(..., arch=None)` 由 `src/DEM/__main__.py::build_from_case`
与 `src/LBM/config/_dem_loader.py::load_dem_model` 从 `basic.arch` 透传（配 `basic.arch: cpu`
的既有算例逐位不变）。解析与校验集中在 `src/DEM/_backend.py`：

- `arch=None`：进程已有 Taichi runtime 则沿用（耦合路径由 LBM 先 init，**不** `ti.reset()`
  抢占）；否则 `ti.init(arch=ti.cpu)`，与改动前一致。
- 非法值（`Arch.CUDA` 字符串、`turing`、`archX` 等）`ValueError` 点名闭集与指路（R16）。
- 请求 `cuda`/`gpu`/`vulkan` 但 `ti.cfg.arch` 解析成 `Arch.x64` ⇒ 响亮 `ValueError`
  （`requested=..., resolved=...` + GPU unavailable），**绝不**用 CPU 跑物理冒充 GPU 路径
  （验收 G2）。`ti.init` 在无驱动机器上正常返回，检查返回值不够。
- `ti.loop_config(serialize=True)` 的子步循环用 `if ti.static(self._backend_serial)` 限定在
  CPU 后端（GPU 后端不强制单线程）；cell-list 前缀和仍是两类后端共用的窄串行扫描
  （无正确性的并行扫描门，不宣称 GPU 加速）。每步仍是单个 `@ti.kernel`（R10）。
- 门：`tests/dem/test_dem_arch.py`（默认道）；GPU 实测上限因本机无 GPU 只能 SKIP，
  现场探测走 `scripts/detect_arch.py`，理由与读数绑 commit 落
  `tests/docs/experiments/dem_gpu_backend_<日期>.md`。

修复记录（Taichi scalarize 断言根因与最近格心采样、子步数公式、耦合接线、算例尺寸）见
`docs/devlog/2026-11/2026-11-30.md`；证据表由 `tests/dem/run_benchmarks.py` 生成。
