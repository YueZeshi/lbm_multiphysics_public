# DEM 验证复核（round-2 独立复跑）
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

- 日期：2026-12-01 05:16–05:32（Asia/Shanghai）
- 树：`develop` @ `c6c5525d5`，工作树 dirty（`src/LBM/DEM`、`tests/dem` 整体未跟踪）
- 环境：python 3.12.12 / taichi 1.7.4 / Windows-11-10.0.26200
- 判据：`docs/design/dem-module.md` §4（G1–G9）；上游同轮修复说明见
  `tests/docs/experiments/dem_round2_fix_2026-12-01.md`
- 原始读数：`dem_validation_round2_verify_2026-12-01.json`（run1，05:16:05）与
  `dem_validation_round2_verify_2026-12-01_run2.json`（run2，05:26:15），均由
  `tests/dem/run_benchmarks.py --isolate` 生成；本页表格逐门列出两份 JSON 里的
  check（name/value/target/tol/kind/ok）与 metrics，可被脚本复核
- 上一轮基线：`dem_verification_independent_2026-12-01.json`（03:38，同一个 runner，16 PASS / 7 FAIL）

> **round-3 处置（2026-12-01 05:40 后）**：本文 §5 提出的 5 处偏离已闭环——G3/G5 的判据文本改到与
> 实现一致、G5 补 `max_overlap_rel` 腿、`demModel.timeStep.substeps` 接入 `DEMSystem`、
> canonical 证据补全到 23/23 门。裁定与复跑读数见
> `tests/docs/experiments/dem_round3_fix_2026-12-01.md`（本页正文不回写，仅此横幅）。

## 1 结论

1. **23 门全跑（逐门隔离子进程），0 FAIL / 0 SKIP**；同命令第二轮复跑与第一轮逐位相同（§7）。
   上一轮 7 项 FAIL 涉及的判据项全部转 PASS（§3），且**没有放宽任何判据**：`settled_legs` 的
   target=`len(runs)-1` 在 03:38 的旧证据里已是 2（§5.1 单独讨论该判据与文档不符，属既有偏离）。
2. 修复点确实落在产品代码：`src/LBM/DEM/_core.py:380` 与 `:408` 把位置钳位块收进
   `if self.wall_mode[None] == 1:`，`WALL_MODES` 把 `none/open` 映射为 0（`:27`、`:187`）。
   不经门夹具的探针复现了行为（§6）：`none` 下颗粒穿出域且保持 0.1 m/s；`project` 下反射比
   0.900000（`e=0.9`）。
3. 仍有 5 处「契约/文档 vs 实现」不一致，**不影响本轮读数成立**，但需验收阶段裁定（§5）：
   G5 的 settled 判据（文档「每档」vs 实现 `n-1`）、G5 的 overlap 判据（文档/注释有、实现无）、
   G3 的 μ=0 容差口径、`demModel.timeStep.substeps` 死键、canonical 证据文件只覆盖 10/23 门。
4. 未覆盖项照旧：3D 双向耦合记账门不存在、滚动摩擦与单向力的反作用只有定性描述（§8）。

## 2 门表（run1 = run2）

| 门 | checks | 结果 |
|---|---|---|
| harness | 13/13 | PASS |
| freefall 2D | 5/5 | PASS |
| null-coupler 2D | 5/5 | PASS |
| restitution 2D [e=0.9] | 9/9 | PASS |
| restitution 2D [e=0.5] | 9/9 | PASS |
| coulomb 2D | 6/6 | PASS |
| coulomb-mu0 2D | 4/4 | PASS |
| wall 2D | 4/4 | PASS |
| checkpoint 2D | 4/4 | PASS |
| coupling 2D | 5/5 | PASS |
| coupling-control 2D | 2/2 | PASS |
| one-way 2D | 2/2 | PASS |
| freefall 3D | 5/5 | PASS |
| null-coupler 3D | 5/5 | PASS |
| restitution 3D [e=0.9] | 9/9 | PASS |
| restitution 3D [e=0.5] | 9/9 | PASS |
| coulomb 3D | 6/6 | PASS |
| coulomb-mu0 3D | 4/4 | PASS |
| wall 3D | 4/4 | PASS |
| checkpoint 3D | 4/4 | PASS |
| decoupling [core=`_contact/_core/_io/_neighbor`, bridge_refs=0] | 3/3 | PASS |
| packing 2D [case=`dem_2d_packing`, max_steps=12000] | 5/5 | PASS |
| packing 3D [case=`dem_3d_packing`, max_steps=14000] | 5/5 | PASS |

## 3 上一轮 7 项失败 → 本轮

| 门 | 判据 | 03:38 读数 | 05:16 读数 | 容差 |
|---|---|---|---|---|
| coupling 2D | `ledger_residual` | 0.844118 | 8.56932e-4 | 2e-3 |
| coupling-control 2D | `process_completed`（abort 路径的合成判据） | 0（子进程 abort） | —（正常退出；改判 `seeded_flow` 1.920e-6、`momentum_drift` 0） | — |
| restitution 3D [e=0.9] | `contact_window` | 2.75e-4 | 8.03719e-6（= `t_contact`） | 1.607e-4 |
| restitution 3D [e=0.5] | `e_measured` | 0.45968 | 0.503686 | 0.02 |
| restitution 3D [e=0.5] | `v1_post` | 0.027016 | 0.0248157 | 2e-3 |
| restitution 3D [e=0.5] | `v2_post` | 0.072984 | 0.0751843 | 2e-3 |
| restitution 3D [e=0.5] | `contact_window` | 4.85e-4 | 8.03719e-6 | 1.607e-4 |
| coulomb 3D | `normal_impulse` | 0.275362 | 0.253570 | 0.015 |
| coulomb-mu0 3D | `normal_impulse` | 0.275045 | 0.253297 | 0.015 |
| packing 3D | `settled_legs` | 0 | 2 | 0（`min`，target=2） |
| packing 3D | `diff_1` | -4.16273e-3 | 5.04801e-8 | 3e-3（下界 `-3e-3`） |

> 3D packing 的旧行 note 写 `max_steps=20000`，新行 `14000`：`manifest.json` 的
> `dem_3d_packing.maxSteps` 本轮由 20000 改为 14000，旧读数是在旧 manifest 下跑的。
> 2D 门的**物理读数**与 03:38 逐位相同（`e_measured`、`v1_post`、`v2_post`、`momentum_err`、
> `steps` 全同）；变的只有 `contact_window` 的口径（旧：离开 1 % 速度带的帧；新：`dist ≤ 2r`
> 的接触帧，2D 现为 3.125e-4 = `t_contact`）。3D 的 restitution/coulomb 与 coupling/packing
> 因门夹具重标（`_pair_dt`、算例重建、`seed_shift=0`）必然变化。

## 4 packing 逐腿读数（本轮）

- 2D `dem_2d_packing`（120 颗粒，dt=5e-6，12000 步上限）：
  `eps=[0.261691, 0.442709, 0.442713]`，`settled=[False, True, True]`，
  `steps=[12000, 8800, 8800]`，`ratios=[0.203152, 0.0172731, 0.0170697]`，
  `tops=[6.84e-3, 9.06e-3, 9.06e-3]`，`diffs=[0.181018, 3.5101e-6]`
- 3D `dem_3d_packing`（400 颗粒，dt=1e-5，14000 步上限）：
  `eps=[0.514992, 0.799655, 0.799655]`，`settled=[False, True, True]`，
  `steps=[14000, 5200, 5200]`，`ratios=[0.0497638, 0.0204924, 0.0192541]`，
  `tops=[2.0e-3, 4.84e-3, 4.84e-3]`，`diffs=[0.284663, 5.048e-8]`

两条读数值得写进口径：

1. `μ=0` 腿在两维都不静止（2D `ratio=0.203` = 4.06× 阈值，床顶 6.84 mm vs 有摩擦腿 9.06 mm；
   3D 0.0498 刚好卡在阈值下但**未满 3 个连续采样**，`_gates.py:534`）。无摩擦堆积没有稳定的
   静摩擦支路，本身就不该期待静止——但见 §5.1。
2. `μ=0.25` 与 `μ=0.5` 的 ε 逐位近同（3D 差 5.0e-8、2D 差 3.5e-6）。`seed_shift=0` 让三条腿
   同一初始装料后，ε 仍能差到 5e-8 量级，说明这两档的切向力从未到 Coulomb 上限（μ=0.25 与
   μ=0.5 的接触行为相同）。所以本门实际区分的是「有/无摩擦」，而不是「摩擦大小」——判据
   `eps_high_minus_low ≥ 0.005` 在这个意义上成立，但不能读成「μ 越大力学响应越单调」。

## 5 判据 vs 实现偏离（需验收裁定；不改变 §2/§3 的读数）

1. **G5 settled：文档「每档」、实现「n−1 档」。** `docs/design/dem-module.md:73` 写
   「每档必须 `v_rms ≤ 5 %·√(g·2R_min)` 才算 settled」，`tests/dem/_gates.py:576` 的判据是
   `settled_legs ≥ len(runs)-1`（target=2/3）。该 target 在 03:38 的旧证据里已是 2 ⇒ **不是
   本轮放宽**。按文档字面口径，本轮 3D 的 `μ=0` 腿（0.0498 vs 阈值 0.05、连续采样不足）与
   2D 的 `μ=0` 腿（0.203）都会让 G5 变红。建议二选一：把文档改成「有摩擦档必须静止」，
   或把 `μ=0` 腿从 settled 判据里排除并写清理由（无摩擦无静摩擦支路）。
2. **G5 overlap：判据不存在。** `tests/dem/_metrics.py:220 packing_metrics()` 只返回
   n/top/epsilon/phi/solid/bed_volume/fraction；`_gates.py:570-575` 的注释称
   「the registered V3.4 criteria are porosity and overlap」、`tests/dem/test_dem_packing.py:9`
   的文案也写 overlap。`overlap` 一词在 `src/LBM/DEM` 只出现在接触力计算
   （`_contact.py:105` 的 `overlap = r_sum - dist`）与注释里，判据侧只有壁面
   `wall_penetration`——没有颗粒-颗粒重叠的读数或判决。量化风险：3D `k=2e3`、
   单接触载荷 ~`m·g`=3.5e-6 N ⇒ 静态重叠 δ≈F/k≈1.8e-9 m（可忽略），所以当前不是假绿；
   但「porosity-only」必须写进文档，或补 `max_pair_overlap` 判据。
3. **G3 μ=0 容差口径。** `docs/design/dem-module.md:71` 写「`μ=0` 时 `|Δv_t| ≤ 1e-4`」，
   实现 `_gates.py:413` 用几何允许量 `|v_n||v_t|·t_c/(2R)`（2D≈7.78e-2、3D≈2.01e-3 m/s），
   实测 1.868e-3（2D）/4.580e-4（3D）——若按文档字面口径，2D 会红。代码 docstring 的物理
   论证（法向系随滑移旋转，切向速度守恒）成立，是文档没跟上。
4. **`demModel.timeStep.substeps` 是死键。** `src/LBM/DEM/_config.py:233-245` 解析并校验
   （`"auto"`→0、整数≥0），`:338` 存进 `DempModel.substeps`，但全仓无消费者：
   `src/LBM/DEM/_core.py:263 _substeps()` 恒按 `ceil(dt/(0.05·2π√(m_min/k)))` 自算。
   显式整数被静默忽略（R16 味道）。连带 `tests/dem/cases/dem_3d_packing.yaml:29-30`、
   `:93-94` 的注释「85 us contact period … 6 substeps per frame」与代码不符：
   `m_min=2.5e-4, k=2e3` ⇒ period 5.68e-5 s、needed=4；85 µs 是平均半径的全周期。
5. **canonical 证据文件覆盖不足。** `tests/docs/experiments/dem_validation_benchmarks_2026-12-01.md`
   （05:12:51，155 行）只有 10 行门表（restitution/coulomb/coulomb-mu0 × 2 维 + coupling +
   coupling-control），且没有同名 `.json`；它不能单独支撑「23 门全绿」。本页的两轮全量 JSON
   补上了这一块，但 runner 的默认输出路径仍会覆盖它——建议默认写
   `--out tests/docs/experiments/dem_validation_benchmarks_<date>.md --json <同名>.json`
   并让 md 带「覆盖门数/总门数」一行。

## 6 修复的独立验证（不经门夹具）

- **无回归**：与 03:38 的旧证据逐项比对，freefall / null-coupler / wall / checkpoint / one-way
  （两维）与 decoupling 共 10 门，全部 check 与 metric **逐位相同**。这 10 门都不依赖 `none`
  模式（缺省即 `project`），说明 `wall_mode` 收口对 `project` 路径是位级无关的（只有
  `none/open` 的行为变了），与「旧行为 → 新行为」的改动声明一致。

- **wall 模式探针**（`scripts/experiments/dem_wall_mode_probe.py`）：
  2D 单颗粒、域 `[0,1e-3]²`、`R=5e-5`、起点 `x=9.5e-4`、`v_x=0.1`、`dt=1e-5`、`e=0.9`。
  - `none`：200 帧后 `x_max=1.15e-3 > 1e-3`（出域），`v_x` 全程 0.1（无壁面作用）。
  - `project`：`x_max=9.494e-4 ≤ hi−R=9.5e-4`，首次反向 `v_x: 0.1 → -0.09`
    ⇒ `e_measured=0.900000`。
  - 未知模式：`set_wall_bc("bogus")` → `ValueError`（文案含 "unknown wall mode"）。
  - 坑：起点贴壁时反射发生在第 0 帧，探针最初把 `first_negative==0` 当失败，已修。
- **CLI 端到端**：`python -m LBM.DEM -c tests/dem/cases/dem_2d_packing.yaml --steps 50`
  → `120 particles, t=2.5e-4 s, mass=0.151538 kg`，exit 0；
  3D 同命令 `--steps 20` → `400 particles, t=2e-4 s, mass=1.56753e-4 kg`，exit 0。
  （验证设计上一轮报的「`__main__.py` 不存在」已关闭。）
- **快道**：`pytest tests/dem -q` → **31 passed, 20 skipped, 4 deselected in 7.10 s**
  （skip 均为 `DEM_GATES` opt-in 腿，R58 默认道口径）。
- **仓库门**：`ruff check src tests` All checks passed；`scripts/check_syntax.py` 0 error；
  `scripts/check_doc_links.py` OK（70 known）；`module_role_inventory.py --check` 50 modules OK。

## 7 确定性

`scripts/experiments/dem_gate_determinism_compare.py` 比较两轮 JSON：门序列、每门 status、
每项 check 的 `(name, value, target, tol, kind, ok)`、全部 `metrics` —— **0 差异，exit 0**。
两轮间隔 10 分钟、各门独立子进程（`--isolate`），所以「同树同命令重跑读数一致」成立。
`environment.date` 是唯一允许不同的字段。

## 8 未覆盖与限制

- **3D 双向耦合记账门不存在**（G6 只有 2D）；`_fluid_momentum` 的 2D 口径是「单位深度」，
  3D 复用需重标定单元体积。
- 滚动摩擦无门；单向耦合只判「流体不受颗粒反作用」，其量值无判据（设计文档 §6 已登记）。
- `μ=0` 腿的边缘性（§4/§5.1）：3D 0.0498 是「差一点就静止、但没满连续 3 采样」，
  2D 0.203 是真不静止。G5 的通过依赖「允许一档不静止」这条未写进文档的实现选择。
- 未跑 slow 道（`-m slow`）与 `make test-fast` 全量：本轮改动面只有 `src/LBM/DEM` 与
  `tests/dem`，DEM 之外无改动；已跑的快道与仓库门如上。
- **未提交**：`src/LBM/DEM`、`tests/dem` 与本文档均为未跟踪文件；工作树另有 150 余项与
  DEM 无关的改动，按 R84 应显式 `git add`，本步不越权提交。

## 9 复跑

```bash
DEM_GATES=1 .venv/Scripts/python.exe -m tests.dem.run_benchmarks --isolate --strict \
    --out tests/docs/experiments/dem_validation_round2_verify_2026-12-01.md \
    --json tests/docs/experiments/dem_validation_round2_verify_2026-12-01.json
.venv/Scripts/python.exe scripts/experiments/dem_gate_determinism_compare.py \
    tests/docs/experiments/dem_validation_round2_verify_2026-12-01.json \
    tests/docs/experiments/dem_validation_round2_verify_2026-12-01_run2.json
.venv/Scripts/python.exe scripts/experiments/dem_wall_mode_probe.py
.venv/Scripts/python.exe -m pytest tests/dem -q
```

## 10 本步改动（验证层，不改 `src/` 与 `tests/dem/` 的判据/算例）

- 新增 `tests/docs/experiments/dem_validation_round2_verify_2026-12-01.md`（本页）
- 新增 `tests/docs/experiments/dem_validation_round2_verify_2026-12-01.json`（run1）
  与 `..._run2.json`（run2）
- 新增 `scripts/experiments/dem_wall_mode_probe.py`：壁面模式行为探针（PASS exit 0 / FAIL 1）
- 新增 `scripts/experiments/dem_gate_determinism_compare.py`：两轮 JSON 逐位比较（同 exit 约定）
- 修改 `docs/design/dem-module.md` §4 / §8：各加一条 2026-12-01 勘误横幅，不回写正文（R72）
