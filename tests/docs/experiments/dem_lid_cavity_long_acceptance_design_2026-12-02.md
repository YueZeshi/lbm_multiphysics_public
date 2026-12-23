# 顶盖驱动流长时版（×10 时长 / ×5 颗粒）— 验收设计 v1

Role: 本文件是「验证设计」节点的交付物，消费方为下游「验证开发成果」节点。
它只定义**判据**，不替实现节点产出 config/GIF，也不替下游跑门或写 verdict。
Callers: 下游按 §7 顺序执行并把结果填入 §8 模板；Lead 据此判整条任务是否可收口。

判据纪律（CONTRIBUTING.md）：R59 每次「通过」必须写 道次 + 收集/通过数 + commit/树名；
R62 门要有牙（自证读到东西、带无牙守卫）；R63 门槛必须写来源并先证可达成；
R68 证据落 `tests/docs/experiments/`，不用 `_tmp/`；R86 旧门翻极性而非删腿。

---

## 0. 基线与放大口径（先证可达成，R63）

基线 = 已交付 `configs/dem_lid_cavity_2d.yaml`（短版：`endTime=0.2 s` / 20000 步 / 12 颗粒 /
zero gravity / one-way / `u_lid=1.0 LU`）。下表「可变」= 用户要求放大的量；「冻结」= 明确不得改。

| 量 | 短版 | 长版目标 | 处置 |
|---|---|---|---|
| `timeControl.endTime` | 0.2 s | **2.0 s** | 可变（×10） |
| 步数（`endTime/DT`） | 20000 | **200000** | 可变；`DT=1e-5 s` 与 `DX=1e-4 m` 冻结 |
| 注入 `count` | 12 | **60** | 可变（×5） |
| `demModel.maxParticles` | 32 | **≥60**（建议 64） | **必须改**：`src/DEM/_config.py:312-317` 在 `total > maxParticles` 时 raise，否则加载即失败 |
| 注入 `region` | `[2.4e-3,2.8e-3]→[4.0e-3,3.6e-3]` | 必须放大 | **必须改**：原区域 lattice 最多容纳 21 颗（算见下），60 颗会在 `src/DEM/_config.py:398-404` raise。region 不在冻结清单内，允许改 |
| `seed` | 20261202 | 20261202 | 冻结（可复算/确定性） |
| material / `radius` / 注入 `velocity` / BC / gravity / ν / coupling.mode | 原值 | 原值 | 冻结（R16 响亮失败，不许靠默认蒙混） |
| `frame_every` | 1000（20 帧） | **5000（41 帧）** | 建议；控制体积，帧步 `0,5000,…,200000` |

**关键算例数字（下游必须用新 config 复算并核对，不得直接抄本表）**：
- `ρ_p=2.0, r=1e-4 m, ρ_f=fluidDensity=1.2, ν=6.4e-5 m²/s`。
- 二维拖曳响应时标 `τ_v = ρ_p·r/(6·ρ_f·ν) = 0.434028 s`（`src/DEM/_core.py` 的二维 drag 口径，
  与 `tests/dem/_lid_cavity.py:171` / `scripts/figures/make_dem_lid_cavity_gif.py:251` 同式）。
  **`t_end/τ_v = 2.0/0.434028 = 4.608 ≥ 2`** —— 这就是用户所述「≈4.6」，长版可走**严格分支**
  （F1–F5 用完整阈值，不再需要短版的「机制级等效证明」豁免）。
- 勿与 Stokes 球弛豫混淆：`τ_sphere = 2ρ_p r²/(9ρ_f ν) = 5.787e-5 s`，`t_end/τ_sphere≈34560`。
  两者口径不同，报告只报 `τ_v` 并注明二维拖曳律；**不作定量 Stokes 对标**。
- R63 可达性：`a=u_lid/τ_v`，`t_req=√(2·0.05·L_x·τ_v/u_lid)=0.01667 s ≪ 2.0 s`（`L_x=6.4e-3 m`）。
- 注入容量：`spacing=2·r·1.02=2.04e-4 m`；原区 x 向可用跨度 `1.6e-3−2e-4=1.4e-3` ⇒ 7 列，
  原区 y 向最多 `floor(0.6e-3/2.04e-4)+1=3` 层 ⇒ **21 颗上限**；60 颗需 9 层 ⇒
  `needed_y=2.8e-3+2e-4+8·2.04e-4=4.632e-3 m > 3.6e-3 m`（原区装不下）。
  放大 region 后须重算 `n_active==60`。

---

## 1. 交付物存在性清单

| 交付物 | 期望路径（实现改名须登记进报告） | 存在性验收 |
|---|---|---|
| 新 config | `configs/dem_lid_cavity_2d_long.yaml` | `glob` 命中；`load_config` 不抛；`parse_dem_model` 的 `maxParticles≥60` 且 60 颗可注入 |
| 长时门 | `tests/dem/test_dem_lid_cavity_long.py`（+ `_lid_cavity_long.py`）或**显式参数化** `_lid_cavity.py` 指向新 config | 门源码可读；`grep` 能定位 §2 判据名；报告 `note` 点名 long config（防「静默跑短版」） |
| GIF | `docs/figures/dem_lid_cavity_2d_long.gif` | §3；41 帧、sha 对齐 |
| 生成/验收脚本 | 新脚本或复用 `scripts/figures/make_dem_lid_cavity_gif.py` / `scripts/experiments/verify_dem_lid_cavity_gif.py`（两者已有 `--config/--steps/--frame-every/--gif/--meta/--out` 参数） | 复用时必须在命令里显式传长版路径，不得改短版默认值 |
| 四件证据 | `tests/docs/experiments/dem_lid_cavity_long_{gif,verify,gate,report}_2026-12-02.{json,md}` | 均落盘、可解析；`report` 填 §8 全部字段 |
| 文档增量 | `CHANGELOG.md [Unreleased]`、`docs/devlog/2026-12/2026-12-02.md` 新 anchor、`docs/design/multiphysics-capability-matrix.md`、`docs/design/dem-module.md`、`docs/devlog/INDEX.md`（由 `split_legacy_devlog.py --index-only` 重生成，勿手改） | 每项存在且语义对应长版；INDEX 由脚本产出 |
| 提交 | `develop` 上一个 commit，仅含本次显式 add 的新文件 | `git log --oneline -3` + `git show --stat` + `git diff --cached --stat` 核对 |

**红线（必须逐字节不变）**：短版三件 `configs/dem_lid_cavity_2d.yaml`、
`docs/figures/dem_lid_cavity_2d.gif`、`tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json`；
以及通道三件 `configs/dem_flow_coupled_2d.yaml`、`docs/figures/dem_flow_coupled_2d.gif`、
`tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`。
判据：`git diff --exit-code -- <六路径>` 为空。工作区其余无关改动一律不 add（R84）。

---

## 2. 六道必需门（逐条判据，全部带无牙守卫）

记长版 config 解析后的量：`dim=2, dx=1e-4, dt=1e-5, t_end=2.0, u_lid=1.0 m/s (=0.1 LU)`、
`L_x=6.4e-3 m, ρ_p=2.0, r=1e-4 m, ρ_f=1.2, ν=6.4e-5, τ_v=0.434028 s, N=60`。

### G-ZERO — 零重力（EXPLICIT）

| 项 | 判据 |
|---|---|
| 静态 | `demModel.gravity` **显式存在**且逐分量 `== 0.0`（不接受缺键；R16 不许靠 DEMSystem 默认 0） |
| 动态 | `load_config → load_dem_model` 后 `np.asarray(dem.gravity[None])` 与 `[0,0]` 逐位相等 |
| 物理 | 顶盖置零 + 注入初速 `[0,0]` 的短探针：质心 `|Δy|<1e-6 m` 且 `|Δx|<1e-6 m` |
| 无牙守卫 | 同 config 改 `gravity=[0,-9.81]` 的 DEM-only 对照腿必须 `Δy<-1e-5 m`（`_dem_only_gravity_leg`，`tests/dem/_lid_cavity.py:136-151`）；否则空命题 |

### G-LID — 顶盖 BC 与涡结构

| 项 | 判据 |
|---|---|
| 静态 | `boundaryCondition.up.flow.type==inlet` 且 `velocity[0]=u_lid>0`；`left/right/down.flow.type==wall`；不得有 `outlet_pressure`（封闭腔） |
| 载荷映射 | `up`→BC index 3（与 `tests/flow/test_lid_driven_cavity.py:57` 的 `set_BC(3, BC_FLOW.inlet)` 同口径）；loader 已做 SI→LU，config 禁写 LU 值 |
| 场证据 | 顶排 `max|u_x|>0.9·u_lid_lu`；左右/底壁 `max|u|<1e-3 LU`；下半区中心线 `u_x<-0.01 LU`（回流涡） |
| 无牙守卫 | `u_lid=0` 对照腿必须使「顶排运动」与「下半区回流」两条失败 |

### G-FINITE-FULL — 全程无 NaN / 有界（长版核心）

| 项 | 判据 |
|---|---|
| 全程 | 41 帧帧表**每行** `finite==true` 且 `meta.all_frames_finite==true`；帧表须含 `rho_min/rho_max/u_max_lu/u_max_si/speed_field_max_si/n_active/step` |
| 有界 | 全程 `rho∈[0.5,2.0] LU`、`max|u_lu|<0.3`、颗粒质心在 DEM domain 内；`dem.pos/dem.vel` 也须全有限（帧表 `finite` 目前只覆盖 speed/rho，须由门补断言） |
| 帧数 | `frames==41`，`steps==200000`，`frame_every==5000`，帧步严格等于 `0,5000,…,200000`（`verify_dem_lid_cavity_gif.py:83` 的 `expected` 口径） |
| 无牙守卫 | 帧表行数 ≠ `frames` 或缺行 ⇒ FAIL（既有 `check_json` 的 `frame_table_len_matches`/`frame_steps_contiguous`）；rho/u 越界须有显式断言，不能只写在 `readings` 里 |
| 道次 | 默认道标注；**不跑** slow/sweep/全量，不写成绿（R59） |

### G-N60 — 60 颗粒容量与守恒（长版新增，防「改了 count 没改容量」）

| 项 | 判据 |
|---|---|
| 配置 | `demModel.maxParticles ≥ 60`；`injection[0].count==60`；`radius.min==max==1e-4 m`；`velocity==[0,0]`；`seed==20261202` |
| 注入可行 | 放大后的 region 通过 `parse_dem_model`（`src/DEM/_config.py:155-159` 每轴 `>2r`、`:398-404` lattice 层数足够 / `:446` random 可放置）；material/BC/ν/gravity/coupling 与短版逐键相同（用脚本 diff 两 config 的冻结键） |
| 守恒 | 41 帧每行 `n_active==60` 且 `max|n−60|==0`；GIF 抽样帧白色颗粒像素 `>0` |
| 无牙守卫 | 把 `maxParticles` 改回 32 或把 region 改回原值 → `load_config`/`parse_dem_model` 必须 raise；否则 G-N60 空命题 |

### G-FOLLOW-STRICT — 随涡（严格分支，`t_end/τ_v=4.608≥2`）

全部从**同一帧序列**读回，逐帧记录原始量；阈值不得因「长时更充分」而放宽：

| 项 | 判据 |
|---|---|
| F1 非静止 | 至少一颗颗粒全程位移 `>0.05·L_x=3.2e-4 m`；若全体几乎不动直接 FAIL |
| F2 方向跟随 | 最近格流体速度 `u_f`（与 `_drag.exchange` 同口径）与 `u_p` 夹角：有效帧 `mean(cos θ)>0.5` 且 `cos θ>0` 占比 `>0.6` |
| F3 涡向 | 顺时针涡（顶盖 +x）：`corr(u_p,x, y_p−y_mid)>0` 且 `corr(u_p,y, x_mid−x_p)>0`，取充分发展末帧，两者至少一条 `>0.2`（`tests/dem/_lid_cavity.py:205-223` 口径；60 颗样本比 12 颗更稳，但不得改为「>0 即过」） |
| F4 不沉降 | 质心 `y(t)` 回归斜率 `≥−1e-4 m/s` 且全程 `min(y_p)>0`；`gravity=[0,-9.81]` 同构对照须显著负斜率 |
| F5 one-way | `coupler.two_way==false` 且 `exchange_impulse_si()==0`；同 config 的 `mode=off` 对照腿流场逐位 / `≤1e-9 LU` 一致 |
| 可达性 | 报告必须给出 `τ_v=0.434028 s`、`t_end/τ_v=4.608`、`t_req=0.01667 s`；三者缺一即 FAIL（R63） |

### 双独立探针（确保判据有牙，长版强制）

必须同时具备两条**互相独立**的读数链，且结论一致：

1. **GIF/门侧链**：`make_dem_lid_cavity_gif.py` 的 `frame_table`（`_particle_probe` 从 live `lb.v` 最近格 + `dem.vel` 算 alignment）与 `gate_lid_cavity` 的 F1–F5 / F3 相关。
2. **验收侧链**：`verify_dem_lid_cavity_gif.py` 的三臂 live 探针——`coupled` / `mode=off` / `gravity=[0,-9.81]+lid=0`，
   断言 `coupled_particle_gains_speed > 1e-9`、`coupled > control + 1e-9`、
   `coupled_field_speed_std > 1e-4`、`one_way_no_reaction_impulse`、`control_has_no_fluid_drag`、
   `gravity_negative_control_settles`（`verify_dem_lid_cavity_gif.py:243-250`）。

交叉核验：末帧 `particle_mean_vxy_si` 的符号/量级须与 coupled 探针 `particle_mean_vx/vy_si` 一致
（同号；`>1e-9 m/s`）。负控（off / gravity）必须按设计失败——若负控也「通过」，判整套门无牙。

### 附加门（防回归，一并跑）

- `pytest tests/flow/test_lid_driven_cavity.py -q`（默认道，记录收集/通过数；勿跑 slow）。
- `pytest tests/dem/test_dem_coupling.py tests/dem/test_dem_config_cases.py tests/dem/test_dem_decoupling.py -q`。
- `DEM_GATES=1` 下至少 `test_one_way_coupling_does_not_react_on_the_flow`、`gate_one_way_non_reacting`、
  `test_delivered_package_has_no_solver_imports` 绿（R10 解耦：src/DEM 只 `_couple.py` 可引用 LBM）。
- `make lint`；`lbm -c configs/dem_lid_cavity_2d_long.yaml --check-config` exit 0；`make preflight` 非 BLOCK。

---

## 3. 可视化证据验收

1. GIF 存在、PIL 可开、`format==GIF`、`n_frames==41`（下限 8）、`size_px` 记录；41 帧覆盖 `t=0…2.0 s`。
2. 复用 `verify_dem_lid_cavity_gif.py::check_json` 的全部 checks（含 `gravity_is_exactly_zero`、
   `colour_scale_from_lid`、`speeds_inside_fixed_scale`、`some_frame_needs_headroom`、
   `n_active_conserved`、`particle_disp_exceeds_5pct_box`、`align_cos_mean_positive`、
   `align_positive_fraction`、`nonzero_frames_have_pairs`），新增 `n_active==60` 断言。
3. 色标绑顶盖：`meta.colour_scale_si[1]==1.6·u_lid==1.6 m/s`；每帧 `speed_field_max_si ≤ scale_hi`，
   至少一帧 `≥0.5·scale_hi`（防饱和/塌缩）。`_lid_speed` 取所有 inlet 面最大速度，不得读 `left`（wall）。
4. 颗粒可见：41 帧 `n_active==60` 全程守恒，抽样帧白色像素 `>0`。
5. meta 必含 `config/config_sha256/gravity_si/lid_speed_si/u_lid_lu/nu_si/tau_lbm/
   particle_response_time_s/run_time_over_tau/coupling_mode/two_way/steps/frame_every/frames/
   gif_sha256/field_source/particle_source/step_order/exchange_impulse_si/all_frames_finite/frame_table`；
   每行含 `particle_mean_xy_m`、`particle_mean_vxy_si`、`particle_max_disp_m`、`align_cos_mean`、
   `align_frac_positive`、`align_pairs`、`n_active`、`finite`、`rho_min/rho_max`、`u_max_*`。
6. 控制体积：GIF 文件大小设软上限（建议 ≤ 8 MB）并在报告登记 `gif_bytes`；若超限须说明调帧率/分辨率的理由。

---

## 4. 既有行为不回归

| 项 | 判据 |
|---|---|
| 六件既有产物字节不变 | `git diff --exit-code -- configs/dem_lid_cavity_2d.yaml docs/figures/dem_lid_cavity_2d.gif tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json configs/dem_flow_coupled_2d.yaml docs/figures/dem_flow_coupled_2d.gif tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`（exit 0） |
| 既有 verifier 仍绿 | `verify_dem_lid_cavity_gif.py` 对短版默认路径返回 `verdict=PASS`（exit 0）；若复用脚本改默认值，须证明短版命令仍可跑 |
| 门集合无回退 | `git diff` 中不得删除既有 DEM 门或放宽阈值；短版 `test_dem_lid_cavity.py` 仍绿（R86） |
| 红线判定 | 任一红线文件出现在 `git diff` 或本次 `git add` 清单 ⇒ 整单 FAIL |

---

## 5. 配置 / 文档 / 提交验收

- 配置语义：`lbm -c configs/dem_lid_cavity_2d_long.yaml --check-config` exit 0；`make preflight CASE=<cfg>` 非 BLOCK；
  `pytest tests/misc/test_config_corpus_helper.py tests/core/test_ax_fixture_operating_point.py -q`（R7.3 配置语义/新键）。
- 新键：若引入新 config 键须同时进 schema、`_BASIC_KEYS`（如适用）与文档（R49）；本设计期望**不引入新键**。
- 冻结键 diff：用脚本逐键比较长/短版 `material/radius/velocity/BC/gravity/nu/coupling.mode/seed`，空差异才算通过。
- 文档：报告含 假设 → 放大口径（§0 全部数字）→ 六门实测 → 证据路径 → commit/日期/机器；
  `CHANGELOG.md [Unreleased]` 一条；`docs/devlog/2026-12/2026-12-02.md` 新 anchor（建议标题含
  「顶盖驱动流长时版 ×10 时长 / ×5 颗粒」并链到本报告）；能力矩阵与 dem-module 增量陈述「长时/60 颗粒」；
  再跑 `python scripts/maintenance/split_legacy_devlog.py --index-only` 刷 INDEX（勿手改）。
- 提交（R84/R85/R79）：分支 `develop`；**只** `git add` 本次显式新文件（新 config、新/改脚本、GIF+meta、
  verify/gate JSON、报告、本设计文档、CHANGELOG、devlog 条目及 INDEX）；
  `git diff --cached --stat` 复核 → `git commit` → `git push origin develop`；
  `git rev-parse HEAD` 与 `git ls-remote origin refs/heads/develop` 相等才算推送成功（唯一远程 origin）。

---

## 6. 门槛来源速查

| 门槛 | 来源 |
|---|---|
| `gravity==[0,0]`、count 12→60、`t_end` 0.2→2.0 s | 用户指令原文（长时版）；短版 config 基线 |
| `τ_v=0.434028 s`、`t_end/τ_v=4.608≥2` | `τ_v=ρ_p r/(6 ρ_f ν)`；`tests/dem/_lid_cavity.py:171`、`make_dem_lid_cavity_gif.py:251`；用户「≈4.6」即此口径 |
| `t_req=0.01667 s` | R63：`√(2·0.05·L_x·τ_v/u_lid)`，`tests/dem/test_dem_lid_cavity.py:74` |
| `maxParticles≥60`、region 放大 | `src/DEM/_config.py:312-317`、`:398-404`；原区 lattice 上限 21 颗（实测算） |
| 顶排 `>0.9 u_lid` / 壁 `<1e-3 LU` / 下半区 `<-0.01 LU` | `tests/flow/test_lid_driven_cavity.py` 既有门口径 |
| rho `[0.5,2.0]`、u `<0.3 LU` | BGK 稳定余量；须以实测先证可达（R63） |
| 位移 `>0.05 L_x`、`mean cos>0.5`、`corr_max>0.2` | `tests/dem/_lid_cavity.py:235-241` + 设计 v1 §2（严格分支阈值，不放宽） |
| 探针地板 `1e-9 m/s`、`impulse==0` | `verify_dem_lid_cavity_gif.py:233`（f64 Taichi 噪声 ~1e-18） |
| 帧数 41、步 `0,5000,…,200000` | `frame_every=5000`、`steps=200000`，`verify_dem_lid_cavity_gif.py:83` 的 `expected` |
| `colour_scale==1.6 u_lid` | `make_dem_lid_cavity_gif.py:252` headroom 规则 |
| 证据落盘 | R68；`tests/docs/experiments/dem_lid_cavity_long_*_2026-12-02.*` |

---

## 7. 下游执行顺序

1. `make lint` → 2. 配置语义 / `--check-config` / preflight / 冻结键 diff →
3. 默认道相关门（`tests/flow/test_lid_driven_cavity.py` + DEM 附加门，记录收集/通过数） →
4. `DEM_GATES=1` 目标门（长版四/六门 + 既有 lid 门）→ 5. GIF 生成（一次 200000 步）+ meta →
6. verifier 三臂探针（短 probe，`--probe-steps` 保持 4000 量级，**不要**再跑 200000 步）→
7. 六件既有产物 `git diff` 为空 → 8. 文档增量与 INDEX 重生成 →
9. 填 §8 模板 → 10. 只 add 本次新文件、提交、推送、核对 HEAD=ls-remote。
全程不跑 `make test-slow` / `test-sweep` / `test-all`；未跑即如实写「未跑」，不得写成绿。

---

## 8. Verdict 模板（下游填写，缺一不可）

```
结论: PASS / FAIL  (commit <sha>, develop)
道次: <make test-fast / pytest 路径>; 收集 N / 通过 M; 是否跑 slow: 否
树名/commit: <rev-parse --short HEAD>; HEAD==ls-remote: <是/否>
放大口径: endTime=<2.0 s>; steps=<200000>; count=<60>; maxParticles=<?>; region=<?>; seed=<20261202>
         τ_v=<0.434028 s>; t_end/τ_v=<4.608>; τ_sphere=<5.787e-5 s>; t_req=<0.01667 s>; 冻结键 diff=<空/非空>
交付物路径: config=<...>; 门=<...>; GIF=<...>; gif_meta=<...>; verify=<...>; gate=<...>; report=<...>
六门实测:
  G-ZERO    gravity=<...>; |Δy|=<...>; 负控 Δy=<...>  -> PASS/FAIL
  G-LID     顶排 max|ux|=<...>; 壁 max|u|=<...>; 下半区 ux=<...>  -> PASS/FAIL
  G-FINITE  帧数=<41>; all_finite=<...>; rho=[...]; max|u_lu|=<...>; 粒子 pos/vel finite=<...>  -> PASS/FAIL
  G-N60     maxParticles=<...>; n_active 集合=<{60}>; region 可注入=<...>; 负控 raise=<...>  -> PASS/FAIL
  G-FOLLOW  F1位移=<...>; F2 mean cos=<...>; F3 corr_x/y/max=<...>; F4 dy/dt=<...>; F5 impulse=<...>; 负控斜率=<...>  -> PASS/FAIL
  双探针     末帧 mean_vxy=<...>; coupled mean_vxy=<...>; off 控=<...>; gravity 控 Δy=<...>; 一致性=<...>  -> PASS/FAIL
证据: gif_sha256=<...>; config_sha256=<...>; colour_scale=<...>; gif_bytes=<...>; checks 全项=<...>; white_px=<...>
防回归: 六件 git diff 为空=<是/否>; 短版 verifier verdict=<...>; DEM 门集合=<...>
提交: git add 清单=<...>; commit=<...>; origin/develop 已推送=<是/否>
边界: 2D-only / CPU / one-way / 零重力; 不作定量 Stokes 对标; 未跑 slow/sweep/全量
未通过项/非阻断提示: <...>
```

---

## 9. 边界与非阻断提示（报告须原样带上）

- **边界**：2D-only、CPU、`one-way`（仅流→颗粒拖曳，反作用恒 0）、零重力；颗粒接触为 DEM 自身解算。
  3D/ax、温度/组分/辐射/热解 deposit、双向反作用均不在本轮；`τ_sphere` 口径不同，**不作定量 Stokes 对标**。
- **非阻断提示（记录但不判 FAIL）**：200000 步长跑的墙钟时间随机器/室温变化（R92 现场测），
  不得跨机搬运；60 颗粒在同一 region 内碰撞频率高于 12 颗，F3 相关统计更稳但可能出现瞬时离群帧，
  判定以「末帧 + 全程阈值」为准；放大 region 会改变种子排布，报告须登记新 region 与 seed，便于复算。
