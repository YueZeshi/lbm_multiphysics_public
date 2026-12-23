# 2-D 零重力顶盖驱动腔体 DEM–LBM 随涡算例：验收报告（2026-12-02）

> 状态：**PASS**。读数绑 `develop @ 9834e860d`；本次成果已在 `develop` 上提交并推送 `origin`
> （commit 落点见 `git log --oneline -3`，仓库有大量预存脏文件、只 add 本清单显式路径）。
> 本文件是一次性实验报告（R71/R72）：只承载本轮判决与证据落点，规则与设计口径以
> `../../CONTRIBUTING.md`、`../../docs/design/dem-module.md`、
> `../../docs/design/multiphysics-capability-matrix.md` 为准。

## 1 结论

在**不改动任何 LBM/DEM 内核与既有算例**的前提下，新增一条可复跑的 2-D 零重力顶盖驱动腔体
DEM–LBM one-way 算例：顶盖（`up` 面，`set_BC` 索引 3）以 `u_lid=1.0 m/s` 驱动方腔，
`gravity: [0.0, 0.0]`，颗粒零注入初速。12 颗颗粒在 0.2 s（20000 步）内被阻力带着沿腔体环流
运动（最大位移 0.00431 m = 0.67 L_x，逐帧速度对齐 cos 均值 0.892），无净沉降；`mode=off`
对照臂位移/速度为机器零，重力负控臂显著沉降（Δy=−2.92e-3 m）。关节通过，独立验收集
`verdict=PASS`。这是**机制性证据**，不是定量 Stokes 对标；不宣称强耦合、双向反作用、
3D/ax 或热解 deposit 能力。

## 2 交付物路径

| 类型 | 路径 |
|---|---|
| 算例配置 | `configs/dem_lid_cavity_2d.yaml` |
| GIF 生成脚本 | `scripts/figures/make_dem_lid_cavity_gif.py` |
| 独立验收脚本 | `scripts/experiments/verify_dem_lid_cavity_gif.py` |
| 门实现 | `tests/dem/_lid_cavity.py` |
| 门测试 | `tests/dem/test_dem_lid_cavity.py`（5 快 + 1 `DEM_GATES=1`） |
| GIF | `docs/figures/dem_lid_cavity_2d.gif`（21 帧 / 1056×572 / 473,703 B） |
| GIF 元数据 | `tests/docs/experiments/dem_lid_cavity_gif_2026-12-02.json` |
| 独立验收 JSON | `tests/docs/experiments/dem_lid_cavity_verify_2026-12-02.json` |
| 门报告 JSON | `tests/docs/experiments/dem_lid_cavity_gate_2026-12-02.json` |

## 3 工作点与道次

- `basic.units: si`、`dimension: 2`、`arch: cpu`、`collision: bgk`、`streaming: ab`；
  `geometry=[0.0064, 0.0064] m`、`DX=1e-4 m`、`DT=1e-5 s`、`endTime=0.2 s`（20000 步）。
- `u_lid=1.0 m/s` ⇒ `u_lid_lu=0.1`；`ν=6.4e-5 m²/s` ⇒ `ν_lu=0.064`、`τ_lbm=0.692`、
  `Re=u_lid_lu·nx/ν_lu=100`。`gravity=[0,0]`；颗粒 `r=1e-4 m`、`ρ_p=2.0 kg/m³`、
  `ρ_f=1.2 kg/m³`、`μ_f=7.68e-5 Pa·s`、`coupling.mode=one-way`、
  `fluidViscosity=6.4e-5`、`sampleEvery=1`。
- 2D 拖曳律下颗粒响应时标 `τ_v=ρ_p·r/(6μ_f)=0.434 s`；R63 可达性：由 `a=u_lid/τ_v`
  推得跨越 5 % 腔宽所需 `t_req=√(2·0.05·L_x·τ_v/u_lid)=0.0167 s < 0.2 s`；
  另记录球坐标口径 `τ_sphere=2ρ_p r²/(9μ_f)=5.79e-5 s`。

## 4 四门实测（`tests/dem/_lid_cavity.py::gate_lid_cavity`，8000 步，默认道）

| 门 | 实测 | 判据 |
|---|---|---|
| G-ZERO | 配置 `gravity=[0,0]`，解析 loader 回读 `dem.gravity[None]` 逐位 0；DEM-only 零重力 2000 步 Δ=0；重力负控 Δy=−1.962e-3 m | 零重力漂移 = 0，负控显著负（活对照） |
| G-LID | `up.flow.type=inlet, velocity=[1,0,0]`；其余三面 `wall`；顶排 `max\|ux\|=0.1000000089 LU`；底排 `3.725e-8 LU`；下半区归一化 `ux=−0.06983` | 顶排 ≥0.9·u_lid_lu、底排 ≤1e-3、回流 <−0.01 |
| G-FINITE | 全程 `lb.v/lb.rho/dem.pos/dem.vel` finite；`rho∈[0.96171, 1.05095] LU`；帧表 9 行、step 连续 | finite、rho∈[0.5,2.0]、u_max≤0.3 LU |
| G-FOLLOW | `max_disp=1.024e-3 m` = 0.160 L_x；`align_cos_mean=0.97585`、`align_frac_positive=1.0`；质心 y 斜率 +0.00413 m/s；`one-way` 反作用冲量 0 | 位移>0.05 L_x、cos>0.5、正比例>0.6、y 斜率≥−1e-4、冲量=0 |
| F3 涡向 | 末帧空间 Pearson `corr(u_p,x, y_p−y_mid)=+0.836`、`corr(u_p,y, x_mid−x_p)=+0.956`，max=0.956（逐帧序列见门 JSON） | 两式均>0，且至少一条>0.2 |

门报告：`tests/docs/experiments/dem_lid_cavity_gate_2026-12-02.json`，`status=PASS`、0 FAIL、
25 项 check 全 ok。F3 为**瞬时空间相关**：逐帧在有效样本（`sp>1e-9`）上算 Pearson 后取充分发展的
末帧（8000 步），避免跨帧池化把颗粒系综时间漂移混进空间信号（早期帧 corr_x 为负是阻力启动瞬态，
第 5000 步起转正、末帧 +0.836）。
G-FOLLOW 的 R63 可达性在 8000 步（t=0.08 s）仍满足 `t_req=0.0167 s < 0.08 s`。

完整 20000 步 GIF 帧表：`max_disp=0.00430889 m`（0.673 L_x）、`align_cos_mean=0.8915`、
逐帧 `align_frac_positive=1.0`；`u_max=1.0 m/s` 全程顶格，`rho∈[0.9576, 1.0510] LU`。

## 5 独立验收（`scripts/experiments/verify_dem_lid_cavity_gif.py --probe-steps 4000`）

- `verdict=PASS`，18 项 JSON 检查全过；GIF 21 帧、SHA256 `998729d6…` 与元数据一致；
  `config_sha256=a18f5ebc…`；帧表 21 行、step 连续、`all_frames_finite=true`。
- 色标固定 `[0, 1.6] m/s`（=1.6·u_lid），取自**所有 inlet 面最大速度**而非写死 left 面
  （原通道脚本的 left 面在本算例是 wall，会得 1e-9 全饱和）；实测场最大 1.0000001 m/s ≤ 1.6。
- 三臂活对照：coupled 颗粒获得速度 `0.01189 m/s`（vx 为 **−0.011347 m/s**，因播种在涡左半侧的
  回流区，方向与局部流一致）、`mode=off` 对照 `0.0`、重力负控 Δy=−0.00291826 m。
  one-way 反作用冲量两臂均 0。**不宣称 +x 方向的位移**：判据是「获得非零切向速度并与局部流对齐」，
  通道流算例的「Δvx>0」不适用于闭环涡。
- 证据：`tests/docs/experiments/dem_lid_cavity_verify_2026-12-02.json`。

## 6 道次与验证命令（R59）

```
.venv/Scripts/python.exe -m pytest tests/dem/test_dem_lid_cavity.py -q
    # 默认道（not slow）：5 passed, 1 skipped, 0.57 s (develop @ 9834e860d)
DEM_GATES=1 .venv/Scripts/python.exe -m pytest tests/dem/test_dem_lid_cavity.py -q
    # 物理门：6 passed, 114.07 s (develop @ 9834e860d)
.venv/Scripts/python.exe scripts/figures/make_dem_lid_cavity_gif.py
    # 21 帧 GIF + JSON，EXIT=0
.venv/Scripts/python.exe scripts/experiments/verify_dem_lid_cavity_gif.py --probe-steps 4000
    # verdict=PASS, EXIT=0
```
未跑 slow / sweep / 全量道，不写成绿（R59）。

## 7 证据与防回归

- 红线：`configs/dem_flow_coupled_2d.yaml`、`docs/figures/dem_flow_coupled_2d.gif`、
  `tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json` 的 `git status --short` 为空；
  未复用旧文件名、未改旧算例的重力与注入初速。
- 提交纪律：开发树预存大量脏文件（含 `src/LBM/util/flag.py` 被修改）；只 `git add` 本文清单中的
  新文件与本次文档增量，禁止 `git add -A`（R84）。
- 已知边界：2D-only、CPU、`one-way`（仅流→颗粒阻力）；未做 3D/ax、双向反作用、温度/组分/
  热解 deposit。不改动既有 GIF/DEM 行为。
- 退役条件：3D/ax 或双向反作用接通、或做了定量 Stokes 对标后，同步更新能力矩阵 §2/§3/§4/§7/§8
  与 `CHANGELOG.md` 本条边界句。
