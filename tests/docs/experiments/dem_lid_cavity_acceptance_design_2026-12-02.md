# 顶盖驱动流 + DEM 零重力算例 — 验收设计 v1

Role: 本文件是「验证设计」节点的交付物，消费方为下游「验证开发成果」节点。
它定义**判据**，不替实现节点产出 config/GIF，也不替下游跑门或写 verdict。
Callers: 下游按 §7 顺序执行并把结果填入 §8 模板；Lead 据此判整条任务是否可收口。

判据纪律（CONTRIBUTING.md）：R59 每次「通过」必须写 道次 + 收集/通过数 + commit/树名；
R62 门要有牙（自证读到东西、带无牙守卫）；R63 门槛必须写来源并先证可达成；
R68 证据落 `tests/docs/experiments/` 或 `scripts/experiments/`，不用 `_tmp/`。

---

## 1. 交付物存在性清单

| 交付物 | 期望路径（若实现改名，以实际路径为准，但必须登记在报告中） | 存在性验收 |
|---|---|---|
| 新 config | `configs/dem_lid_cavity_2d.yaml`（或同类 `configs/*lid*cavity*dem*.yaml`） | `glob` 命中且 `load_config` 不抛异常 |
| 四道门的实现 | `tests/dem/test_dem_lid_cavity*.py` 或 `scripts/experiments/dem_lid_cavity_*gate*.py` | 门源码可读，且 `grep` 能定位到 §2 的四条判据名 |
| 可视化证据 | GIF（`docs/figures/dem_lid_cavity_2d.gif`）或 PNG 帧目录 + JSON | 见 §3；至少 1 个 GIF 或 ≥2 张 PNG 与其 JSON |
| 中文报告 | `tests/docs/experiments/dem_lid_cavity_report_2026-12-02.md`（或 devlog 条目） | 含 §8 全部字段与实测数字 |
| 提交 | develop 上一个 commit，仅含本次显式 add 的文件 | `git log --oneline -3` + `git show --stat` 核对 |

**红线**：`configs/dem_flow_coupled_2d.yaml`、`docs/figures/dem_flow_coupled_2d.gif`、
`tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json` 三件既有产物**不得被覆盖或改写**；
以 `git diff -- <三路径>` 为空为准（见 §4）。

---

## 2. 四道必需门（逐条判据）

记新 config 解析后的量：`dim=2`、`u_lid`（顶盖速度 SI）、`L_x, L_y`、`dx, dt`、
`ρ_p, r, ρ_f=fluidDensity, ν_f=fluidViscosity`、`N` 注入颗粒数、`t_end=endTime`。

### G-ZERO — 零重力（EXPLICIT gravity=[0,0]）

| 项 | 判据 |
|---|---|
| 静态 | `demModel.gravity` 在新 config 中**显式存在**且逐分量 `== 0.0`（不接受缺键；R16 缺键必须响亮失败，不能靠 DEMSystem 默认 0 蒙混） |
| 动态 | `load_config` → `load_dem_model` 后 `np.asarray(dem.gravity[None])` 与 `[0,0]` 逐位相等 |
| 物理 | 关闭顶盖（`up.flow.velocity=[0,0]`）+ 注入初速 `[0,0]` 的 600 步探针：颗粒质心 `Δy` 满足 `|Δy| < 1e-6 m`（无沉降），且 `|Δx| < 1e-6 m`（无自发漂移） |
| 无牙守卫 | 把同一 config 的 gravity 改成 `[0,-9.81]` 后，上面的物理探针必须**失败**（`Δy < -1e-5 m`）；否则 G-ZERO 是空命题 |
| 命令 | 新增门脚本，或 `.venv/Scripts/python.exe -c "from LBM.config import load_config; c=load_config('<cfg>'); assert c['demModel']['gravity']==[0.0,0.0]"` |

### G-LID — 顶盖 BC 与涡结构

| 项 | 判据 |
|---|---|
| 静态 | `boundaryCondition.up.flow.type == inlet` 且 `velocity[0] = u_lid > 0`；`left/right/down.flow.type == wall`；**不得**出现 `outlet_pressure`（封闭腔） |
| 载荷映射 | 允许 `up`→BC index 3（与 `tests/flow/test_lid_driven_cavity.py` 的 `s.set_BC(3, BC_FLOW.inlet)` 同口径）；loader 已 `si_velocity_to_lattice` 换算，禁止在 config 里写 LU 值 |
| 场证据（复用既有门口径） | 顶排 `max|u_x| > 0.9·u_lid_lu`；左右壁与底壁 `max|u| < 1e-3 LU`；下半区中心线 `u_x < -0.01 LU`（证明是回流涡而非整体平移） |
| 无牙守卫 | `u_lid=0` 的对照腿必须使「顶排运动」与「下半区回流」两条**失败** |
| 命令 | `pytest tests/flow/test_lid_driven_cavity.py -q`（默认道，须记录收集/通过数）；新 config 的顶盖腿可参数化复用该文件的 `_run_cavity` |

### G-FINITE — 无 NaN / 有界

| 项 | 判据 |
|---|---|
| 全程 | 全 run 每步 `lb.v`、`lb.rho`、`dem.pos`、`dem.vel` 全有限；`meta.all_frames_finite == true` 且帧表每行 `finite == true` |
| 有界 | `rho ∈ [0.5, 2.0] LU`；`max|u_lu| < 0.3`（BGK 稳定余量）；颗粒质心始终在 DEM domain 内 |
| 道次 | 默认道（`make test-fast` = `-m "not slow"`）绿；若跑慢道须显式标注（R59），不得把默认道绿写成「物理正确」 |
| 无牙守卫 | 帧表行数必须等于 `frames` 且 `frames ≥ 2`（`verify_dem_flow_gif.py::check_json` 已有此腿）；`frame_steps_contiguous` 为真 |
| 命令 | `pytest tests/flow/test_lid_driven_cavity.py -k no_nan -q` + 可视化 JSON 的 `all_frames_finite` / `frame_table` |

### G-FOLLOW — 颗粒随涡运动而不沉降（核心门）

物理前提（必须先证可达成，R63）：Stokes 松弛时间
`τ_p = 2·ρ_p·r² / (9·μ_f)`，`μ_f = ρ_f·ν_f`。
现有通道算例 `ρ_p=2500, r=1e-4, μ=3.6e-5` ⇒ `τ_p≈0.154 s`，而 `t_end=0.02 s` ⇒ `t/τ_p≈0.13`，
因此其 GIF 颗粒运动主要来自注入初速+重力（`verify_dem_flow_gif.py` 已自承这点）。
**本算例不能沿用该参数口径**：必须报告本 config 的 `τ_p` 与 `t_end/τ_p`，并要求 `t_end/τ_p ≥ 2`
（或给出等效的、由实测数据支撑的「已跟随」证明）。推荐路径：减小 `r`（≤3e-5 m）、减小 `ρ_p`
（≤1000 kg/m³）或延长 `endTime`；改半径/密度后须同步核对 DEM 子步数不爆炸（`DEMSystem._substeps()`，R16 显式 `substeps` 低于下限会 raise）。

| 项 | 判据（全部从同一帧序列读回，逐帧记录原始量） |
|---|---|
| F1 非静止（有牙） | 至少一个颗粒全程位移 `> 0.05·L_x`；若所有颗粒几乎不动，G-FOLLOW 直接 FAIL，不得以「方向一致」蒙混 |
| F2 方向跟随 | 每帧在颗粒格点取与 `_drag.exchange` 同口径的最近格流体速度 `u_f`，与颗粒速度 `u_p` 算夹角；有效帧上 `mean(cos θ) > 0.5`，且 `cos θ > 0` 的样本占比 `> 0.6` |
| F3 涡向 | 顺时针涡（顶盖 +x）满足：`corr(u_p,x, y_p − y_mid) > 0` 且 `corr(u_p,y, x_mid − x_p) > 0`（各取有效样本）；两式至少一条 `> 0.2` 才算有涡向证据 |
| F4 不沉降 | 质心 `y` 对 `t` 的线性回归斜率 `≥ −1e-4 m/s`，且全程 `min(y_p) > 0`（未穿底壁）；与 `gravity=[0,-9.81]` 的同构对照腿必须出现显著负斜率（无牙守卫） |
| F5 one-way 不受反作用 | `coupler.two_way == false` 且 `exchange_impulse_si() == 0`（与既有 verify 脚本同口径）；同 config 的 `mode=off` 对照腿流场逐位/≤1e-9 LU 一致 |

### 附加门（防回归，必须一并跑）

- `pytest tests/dem/test_dem_coupling.py tests/dem/test_dem_config_cases.py tests/dem/test_dem_decoupling.py -q`
- `DEM_GATES=1` 下 G1–G9 至少 `test_one_way_coupling_does_not_react_on_the_flow`、`gate_one_way_non_reacting`、`test_delivered_package_has_no_solver_imports` 绿（R10 解耦：src/DEM 中只有 `_couple.py` 可引用 LBM）。
- `make lint`（新门/文档改动的最小集，R7.3）。

---

## 3. 可视化证据验收

1. **GIF 路径**：文件存在、PIL 可打开、`format == GIF`、`n_frames ≥ 8`（比既有 64 帧下限宽松，但须 ≥8 才算动画）。
2. **JSON↔GIF 一致**：复用 `scripts/experiments/verify_dem_flow_gif.py::check_gif/check_json` 的全部 9 项 checks（`gif_sha256_matches_file`、`config_sha256_matches_file`、`frames_field_matches_gif`、`frame_table_len_matches`、`frame_steps_contiguous`、`all_frames_finite`、`coupling_non_off`、`one_way_ledger_zero`、`img_paths_recorded`）。
3. **颜色标尺必须绑顶盖**：既有 `make_dem_flow_gif.py:192-197` 只读 `boundaryCondition.left.flow.velocity` 定标；顶盖算例 `left` 是 wall ⇒ `vmax=1e-9` ⇒ 全场饱和。**实现必须把标尺来源改成实际驱动速度（`up` 的 `u_lid`，或取所有 inlet BC 速度最大值），并在 meta 里写明规则**。验收：`meta.colour_scale_si[1] ≈ 1.6·u_lid`（若沿用 1.6 headroom），且每帧 `speed_field_max_si ≤ colour_scale_si[1]`、至少一帧 `≥ 0.5·colour_scale_si[1]`（防饱和/塌缩）。
4. **颗粒可见**：帧表 `n_active > 0` 全程守恒（无泄漏），PNG 抽样帧的白色颗粒像素数 `> 0`（`verify_dem_flow_gif.py::check_gif` 的 `white_px`）。
5. **证据可复算**：meta 记录 `config`、`config_sha256`、`coupling_mode`、`two_way`、`steps`、`frame_every`、`frames`、`gif_sha256`、`field_source`、`particle_source`、`step_order`、`all_frames_finite`。**新增要求**：`gravity`（或 `gravity_si`）字段与 `frame_table` 每行的 `particle_mean_xy`（或 `particle_centroid`）与 `particle_mean_vxy` —— 否则 §2 G-FOLLOW 无法从证据复算，只能靠脚本临时跑。
6. 若交付的是 PNG+JSON 而非 GIF：每组 PNG ≥2 张、步长连续、JSON 提供与上述等价的帧表字段。

---

## 4. 既有 GIF/DEM 行为不回归

| 项 | 判据 |
|---|---|
| 既有三件产物字节不变 | `git diff --exit-code -- configs/dem_flow_coupled_2d.yaml docs/figures/dem_flow_coupled_2d.gif tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`（exit 0） |
| 既有 GIF 脚本仍可跑 | 对原 config 带 `--gif <临时路径> --meta <临时路径>` 重跑 `make_dem_flow_gif.py`，产出仍满足：`coupling_mode=one-way`、`two_way=false`、`frames=64`（2000 步 / frame_every 32）、`colour_scale_si[1]≈0.32`、`all_frames_finite=true`。允许 `commit` 字段变化（标题栏），其余语义字段须与基线一致 |
| 既有 verifier 仍绿 | `verify_dem_flow_gif.py` 对原三件默认路径返回 `verdict=PASS`（exit 0） |
| 门集合无回退 | `git diff` 中不得删除既有 DEM 门或放宽其阈值（R86：旧契约翻极性而非删腿） |

---

## 5. 配置 / 文档 / 提交验收

- 配置语义：`lbm -c <新cfg> --check-config` exit 0；`make preflight CASE=<新cfg>` 非 BLOCK；
  `pytest tests/misc/test_config_corpus_helper.py tests/core/test_ax_fixture_operating_point.py -q`（R7.3 配置语义/新键）。
- 新键登记：若引入新 config 键，须同时进 schema、`_BASIC_KEYS`（如适用）与文档（R49）。
- 文档：中文报告含 假设 → 参数（含 `τ_p`、`t_end/τ_p`）→ 四门实测数字 → 证据路径 → commit/日期/机器；
  按 R71 追加 `CHANGELOG.md [Unreleased]` 一条，并追加 `docs/devlog/2026-12/2026-12-02.md`（再由
  `python scripts/maintenance/split_legacy_devlog.py --index-only` 刷索引，勿手改 INDEX）。
- 提交（R84/R85/R79）：当前分支 `develop`；**只** `git add` 本次显式路径（新 config、新门、新/改 GIF 脚本、
  GIF 或 PNG+JSON、meta/verifier JSON、报告、CHANGELOG、devlog 条目及索引）；
  工作区现存大量无关改动（src/LBM/*、scripts/experiments/* 等）**一律不 add**；
  `git diff --cached --stat` 复核后提交；`git push origin develop`；
  `git log --oneline -3` 与 `git remote -v` 核对落点（唯一远程 origin）。

---

## 6. 门槛来源速查

| 门槛 | 来源 |
|---|---|
| `gravity == [0,0]` | 用户指令「EXPLICIT gravity=[0,0]」 |
| `t_end/τ_p ≥ 2` | Stokes 松弛时间解析式；现有通道算例 `verify_dem_flow_gif.py` 的 `drag_note` 已证 0.13 时跟随失败 |
| 顶排 `>0.9 u_lid` / 壁 `<1e-3 LU` / 下半区 `<-0.01 LU` | `tests/flow/test_lid_driven_cavity.py` 既有门口径 |
| `Δvx > 1e-9 m/s`、`impulse == 0` | `scripts/experiments/verify_dem_flow_gif.py` 的机制检测地板（f64 Taichi 噪声 ~1e-18） |
| GIF checks 九项 | `verify_dem_flow_gif.py::check_json` |
| `colour_scale ≈ 1.6 u_lid` | `make_dem_flow_gif.py:192-197` 的 headroom 规则 |
| rho `[0.5,2.0]`、u `<0.3 LU` | BGK 稳定性余量；须以实测先证可达（R63） |

---

## 7. 下游执行顺序

1. `make lint` → 2. 配置语义与 preflight → 3. `pytest` 附加门（默认道，记录收集/通过数）
→ 4. `DEM_GATES=1` 目标门 → 5. 四道门逐条跑并记录原始数字 → 6. 重跑 GIF 生成 + verifier
→ 7. 既有三件产物 `git diff` 为空 → 8. 填 §8 模板 → 9. 只 add 本次文件、提交、推送、核对。

## 8. Verdict 模板（下游填写，缺一不可）

```
结论: PASS / FAIL  (commit <sha>, develop)
道次: <make test-fast / pytest 路径>; 收集 N / 通过 M; 是否跑 slow: <是/否>
交付物路径: config=<...>; 门=<...>; GIF/PNG=<...>; JSON=<...>; 报告=<...>
四门实测:
  G-ZERO   gravity=<...>; |Δy|=<...>; 负控 Δy=<...>  -> PASS/FAIL
  G-LID    顶排 max|ux|=<...>; 壁 max|u|=<...>; 下半区 ux=<...>  -> PASS/FAIL
  G-FINITE finite=<...>; rho=[...]; max|u_lu|=<...>; frames=<...>  -> PASS/FAIL
  G-FOLLOW τ_p=<...> s; t_end/τ_p=<...>; F1位移=<...>; F2 mean cos=<...>;
           F3 corr=<...>; F4 dy/dt=<...>; F5 impulse=<...>; 负控斜率=<...>  -> PASS/FAIL
证据: colour_scale=<...>; gif_sha256=<...>; config_sha256=<...>; 九项 checks=<...>; 颗粒可见 white_px=<...>
防回归: 既有三件 git diff 为空=<是/否>; 原 config GIF 重跑 verdict=<...>; DEM 门集合=<...>
提交: git add 清单=<...>; commit=<...>; origin/develop 已推送=<是/否>
未通过项/阻塞: <...>
```
