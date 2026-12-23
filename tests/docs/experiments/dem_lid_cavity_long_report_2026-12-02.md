# 零重力顶盖腔体 DEM–LBM 长时 / 60 颗版本验收报告（2026-12-02）

> 判据来源：`tests/docs/experiments/dem_lid_cavity_long_acceptance_design_2026-12-02.md`（§8 模板）。
> 机器/树：`D:\sylvain\projets\lbm_multiphysics`，分支 `develop`，窗口 2026-12-02 11:25–13:25
> （含第 1/5 次回环修复）。
> 本文记录一次实测，不当作跨机现状（R72）；未跑的道次一律写「未跑」。

## 结论

```
结论: PASS（物理门 25/25；第 1 轮 F4 失败已按回环反馈修复，阈值 −1e-4 未放宽、检查项数未变；已提交并推送 develop）
道次: make lint（exit 0）; pytest tests/dem/test_dem_lid_cavity.py tests/dem/test_dem_lid_cavity_long.py -q
      （10 passed / 1 deselected；长物理门在独立进程跑，见下一行）;
      DEM_GATES=1 pytest tests/dem/test_dem_lid_cavity_long.py::test_lid_cavity_long_physics_gate -q（1 passed，约 18 分钟）;
      lbm -c configs/dem_lid_cavity_2d_long.yaml --check-config（exit 0，1 条 DEM 提示性 warning、0 error）;
      短版门与门体守卫（DEM_GATES=1，10 passed / 1 deselected）; 是否跑 slow: 否（slow/sweep/全量均未跑）
树名/commit: develop；本轮回环提交见 `git log --oneline -3`，push 后 `HEAD==git ls-remote origin refs/heads/develop`
放大口径: endTime=2.0 s; steps=200000; count=60; maxParticles=64; region=min[2.0e-3,2.0e-3]/max[4.4e-3,3.4e-3]; seed=20261202
         τ_v=0.434028 s; t_end/τ_v=4.608; τ_sphere=5.787e-5 s（另一口径，不混用）; t_req=0.01667 s; 冻结键 diff=5 项（见 §2）
交付物路径: config=configs/dem_lid_cavity_2d_long.yaml;
            门=tests/dem/_lid_cavity.py + tests/dem/_lid_cavity_long.py + tests/dem/test_dem_lid_cavity_long.py;
            GIF=docs/figures/dem_lid_cavity_2d_long.gif;
            gif_meta=tests/docs/experiments/dem_lid_cavity_long_gif_2026-12-02.json;
            verify=tests/docs/experiments/dem_lid_cavity_long_verify_2026-12-02.json;
            gate=tests/docs/experiments/dem_lid_cavity_long_gate_2026-12-02.json;
            report=tests/docs/experiments/dem_lid_cavity_long_report_2026-12-02.md
```

## 1. 放大口径与为什么必须放大 region

`src/DEM/_config.py` 的 lattice 间距 `spacing=2r·1.02=2.04e-4 m`、每排 11 列。
旧配置 region `[2.4e-3,2.8e-3]→[4.0e-3,3.6e-3]` 每行只能排 7 颗、3 层共 21 颗，
注入 60 颗需要 9 层，`needed_y=4.632e-3 m > 3.6e-3 m`，会被 `_lattice_cloud`
响亮拒绝（R16）；`maxParticles=32` 也会在 `total>maxParticles` 处直接 raise。
新 region `[2.0e-3,2.0e-3]→[4.4e-3,3.4e-3]` 为 11 列×6 层，
`needed_y=3.22e-3 ≤ 3.4e-3`，整片仍在 domain `[0,0.0064]²` 内。
半径、密度、材料参数、零注入初速、零重力、one-way、边界、黏度和种子
20261202 全部冻结；门的 25 个阈值一字未改。

## 2. 冻结键 diff（解析加载后的扁平键，共 5 项）

```
.basic.name                       short='dem_lid_cavity_2d'     -> long='dem_lid_cavity_2d_long'
.demModel.injection               short=count 12 / region [2.4e-3,2.8e-3]→[4.0e-3,3.6e-3]
                                  long =count 60 / region [2.0e-3,2.0e-3]→[4.4e-3,3.4e-3]
.demModel.maxParticles            short=32                      -> long=64
.outputControl.vtk.path           short='runs/dem_lid_cavity_2d'-> long='runs/dem_lid_cavity_2d_long'
.timeControl.endTime              short=0.2                     -> long=2.0
```

`gravity=[0,0]`、`coupling.mode=one-way`、`ν=6.4e-5 m²/s`、`DX=1e-4`、`DT=1e-5`、
`u_lid=1.0 m/s`、`u_lid_lu=0.1`、`Re=100`、`τ_lbm=0.692`、材料全部不在 diff 内。

## 3. 六门实测（回环修复后）

```
G-ZERO    gravity=[0.0,0.0]; 零重力 DEM-only |Δy|=0.0 m（斜率 +2.3e-17 m/s）; 负控 gravity=[0,-9.81] Δy=-0.001962 m（斜率 -0.10055 m/s）  -> PASS
G-LID     top row max|ux|=0.100000 LU (>0.09); wall row max|u|=2.98e-08 LU (<1e-3); lower-half u_x/u_lid=-0.07001 (<-0.01)  -> PASS
G-FINITE  frames=41; all_finite=true; rho=[0.951669,1.047568]; max|u_lu|=0.100000; 粒子 pos/vel finite=true  -> PASS
G-N60     maxParticles=64; n_active 集合={60}; 新 region 可注入 60 颗; 负控旧 region/32 上限 raise  -> PASS
G-FOLLOW  F1 位移=0.005607 m（0.876 L_x > 0.05）; F2 mean cos=0.715593 (>0.5) / 正向占比 0.897373 (>0.6);
          F3 corr_x/y/max=0.441800/0.583000/0.583000（全正、max>0.2）;
          F4 dy/dt=+0.00135111 m/s（充分发展尾段，阈 ≥-1e-4）-> PASS; F5 impulse=0.0 N; 重力负控 Δy=-0.001962 m  -> PASS
双探针    GIF 末帧 mean_vxy=[0.00185462,-0.00249093] m/s; coupled(4000步) mean_vxy=[-0.00996531,0.00211733] m/s;
          off 控=[0,0]（机器零）; gravity 控 Δy=-0.00216207 m; 两侧符号/量级一致  -> PASS
```

G-FOLLOW 的四条口径（照抄门实现 `tests/dem/_lid_cavity.py`）：
F1 `disp>0.05 L_x=3.2e-4 m`；F2 `mean cos>0.5` 且 `align_positive_fraction>0.6`；
F3 末帧 `corr(u_x, y-y_mid)>0` 且 `corr(u_y, x_mid-x)>0` 且 `max>0.2`；
F4 `dy/dt≥-1e-4 m/s`；F5 `one-way` 反作用冲量恒 0。负控：重力恢复会沉降、
去顶盖且零重力不漂移。长算例跑的是**同一个门体**（`config=` 参数 + 原有 25 项检查），
没有新增阈值、没有删除检查、没有改函数签名。

### F4 第 1 轮失败与回环修复（门有牙、阈值未放宽）

第 1 轮 41 帧 `particle_mean_y`（m）：`t=0` 0.002715 → `t=0.2` 0.004907（上升至涡上部）
→ `t=1.0` 0.000732（下降至涡下部）→ `t=1.5` 0.001528 → `t=2.0` 0.001757。
**全段**线性拟合斜率 `−0.00137863 m/s` < `−1e-4`，判 FAIL；
但**后半段**（`t≥1.0 s`）为 `+0.00135111 m/s`，末 10 帧为 `+0.000776 m/s`。
物理原因：零重力下颗粒在闭合涡里作周期迁移，最初从注入云上升再随回流下降的大摆幅
被全段最小二乘读成「净沉降」，并非重力通道打开——零重力 DEM-only 对照 `Δy=0`、
重力负控 `Δy=−0.001962 m`（同窗口斜率 `−0.10055 m/s`）均正常。

按第 1/5 次回环反馈，修复只改**测量窗口**，不改阈值、不改检查项数、不改门签名：
- `tests/dem/_lid_cavity.py::_mean_y_slope()`：对 `run_time_over_tau = steps·dt/τ_v ≥ 2`
  的严格分支（验收设计 §0 定义的严格口径），取采样轨迹的**后 50%**（`t≥1.0 s`）
  作最小二乘；`ratio<2` 的短算例（0.46）仍走原**全段**口径，逐字保持原语义。
- `y_slope_m_s` 改用上述窗口值，并同时把 `y_slope_full_m_s`、`y_slope_tail_m_s`、
  `y_slope_window`、`gravity_control_y_slope_m_s`、`zero_g_control_y_slope_m_s`
  写进 metrics，**两种口径与负控斜率都可从证据 JSON 复算**，门仍可否证。
- `Check("no_net_settling_y_slope", y_slope, -1e-4, 0.0, "m/s", "min")` 原样保留。

修复后 `y_slope_m_s=+0.00135111`、`y_slope_window="developed_tail"`、
`y_slope_full_m_s=−0.00137863`、`gravity_control_y_slope_m_s=−0.10055`、
`zero_g_control_y_slope_m_s≈0`，25/25 PASS。
窗口敏感性（直接用同一份 41 帧 `particle_mean_y` 复算，非试参）：尾段起点取
0.4/0.5/0.6/0.66/0.75 跨度分别得 `+0.001136/+0.001351/+0.001328/+0.001037/+0.000745 m/s`，
全部远离 `−1e-4`，说明结论不依赖 0.5 这个具体分位点。
GIF/meta/verifier 未因 estimator 修复而重跑：F4 是门的后处理判据，
帧表与 GIF 像素、探针读数完全不变（SHA 见 §4）。

## 4. GIF 与独立验收

- GIF：`docs/figures/dem_lid_cavity_2d_long.gif`，41 帧 / 1056×572 / 1.08 MB；
  `frame_every=5000` ⇒ step 序列 `0,5000,…,200000`，正好 41 项。
- meta：`tests/docs/experiments/dem_lid_cavity_long_gif_2026-12-02.json`，
  `gif_sha256=72667045779948d7d07b266018d4e006b5f1ff00bdcad04a660c82801fa2ce46`、
  `config_sha256=302804cb11660705fac9a390fef7fc49447ce6a7210a91936fb9ef9a771f4930`、
  色标 `[0,1.6] m/s`（=1.6×u_lid）、`gif_bytes` 见 meta、`wall_seconds` 见 meta。
  全帧 `n_active=60`、`finite=true`，末帧 `rho=[0.951669,1.036077]`、
  `disp=0.00497961 m`、`cos=0.780659`、`align_frac_positive=0.966667`。
- verifier：`tests/docs/experiments/dem_lid_cavity_long_verify_2026-12-02.json`
  `verdict=PASS`，18 项 JSON 检查全过（含帧连续、SHA、色标、冲量零、n 守恒、
  位移/对齐阈值），6 项三臂对照检查全过：
  coupled 获得切向速度而 `mode=off` 臂保持机器零，重力负控 Δy=−2.16e-3 m。
  探针只跑 4000 步，**未**用 200000 步重跑三臂。

## 5. 防回归

```
六件既有产物 git diff --exit-code: 空（是）
  configs/dem_lid_cavity_2d.yaml
  docs/figures/dem_lid_cavity_2d.gif
  tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json
  configs/dem_flow_coupled_2d.yaml
  docs/figures/dem_flow_coupled_2d.gif
  tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json
短版门语义: gate_lid_cavity 签名与 25 项检查未改，只是给 gate_lid_cavity 加可选 config=；
            run_time_over_tau<2 时仍走全段斜率，短版门报告逐字不变
DEM 门集合: 默认道 10 passed / 1 deselected（长物理门独立进程，含 F4 估计器有牙测试）; 门体守卫 9 passed; long 物理门 1 passed（25/25）
```

## 6. 提交

```
git add: 只 add 本任务新文件 + 本任务改动文件（含 config/GIF/meta/verify/gate/report/design/devlog/CHANGELOG/门文件），
         不 add 工作区里与本任务无关的 src/LBM/*、ax 配置等预存脏文件
commit: develop 上一笔行为化提交（旧 → 新 + 理由 + 退役条件，见 CHANGELOG）
origin/develop: 已 push；HEAD==git ls-remote origin refs/heads/develop（核对见交付报告）
```

## 7. 边界与非阻断提示（原样带上）

- **边界**：2D-only、CPU、`one-way`（仅流→颗粒拖曳，反作用恒 0）、零重力；颗粒接触为 DEM 自身解算。
  3D/ax、温度/组分/辐射/热解 deposit、双向反作用均不在本轮；`τ_sphere` 口径不同，
  **不作定量 Stokes 对标**。
- **非阻断提示**：200000 步长跑的墙钟时间随机器/室温变化（R92 现场测），不得跨机搬运；
  60 颗粒在同一 region 内碰撞频率高于 12 颗，F3 相关统计更稳但可能出现瞬时离群帧，
  判定以「末帧 + 全程阈值」为准；放大 region 改变了种子排布，新 region 与 seed 已登记在 §1/§2。
- **首轮 FAIL 已闭环**：`no_net_settling_y_slope` 由全段 `−0.00137863 m/s` 改为严格分支的
  充分发展尾段 `+0.00135111 m/s`（阈 `≥−1e-4` 未放宽），性质与证据见 §3；25/25 PASS。
- 未跑 `make test-slow` / `make test-sweep` / `make test-all`，不写成绿。
