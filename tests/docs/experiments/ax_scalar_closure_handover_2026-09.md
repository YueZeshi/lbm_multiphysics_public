# ax 标量输运修复：进展交接（，分支 `fix/ax-scalar-transport-derivation`）

本文件交接"在不引入拟合参数前提下修复 ax 轴对称标量（TS/TF/物种）输运"的工作。
分支基于 `feat/ax-strict-axisym` 的 `e7dffeb9`（你的 8 个提交之上），共 **13 个提交**，
工作树干净；**未推送**（远程仍是你 `e7dffeb9` 之前的状态）。

## 1. 一句话结论

耦合算例的"过热/反应过快"根因**不是**量纲错、也**不是**记账公式错，而是
**通量闭合跑在推导 CFL 窗口之外**（DT=1e-3 时 TF 的 `d_lu=0.4 > 1/4`）。
把配方改到窗口内（DT=5e-4）+ 用 mode 20 后，ax 与 3D 基线的加热轨迹一致到
**−3.4 % / −2.5 %**，转化率之差可由 Arrhenius 完全解释。

## 2. 真正落地的两处代码/配置修复

| 提交 | 内容 | 验收证据 |
|---|---|---|
| `170bd4cf` | **F2**：记账复制邻居 q1 时用**与碰撞同源**的 τ（原来 mode 20 用 τ≥2/3，而 TF/TS 实际碰撞用不封顶的物理 τ≈0.504，D_eff 差 40 倍） | z 本征模 `D_eff/D_cfg`：mode 20 **3.8047 → 1.0074**（与 mode 21 逐位一致，R²=1.000000，双尺度一致） |
| `a823d3ac` | 生产配方自洽化：`configs/thick_particle_ax_dt5e4.yaml` 显式 `flowFormat: strict` + 注释写明 CFL 窗口/模式选择/验收数字 | 窗口内 20 s：conv 1.92 %、TS_c 619.4 K、TS_s 637.0 K（3D 4.08 %/641.7/653.4） |
| `8f71e155` | `configs/thick_particle_2d.yaml` 钉死 `diffusionForm: concentration`（合并把默认改成 mass_fraction，2D 生产算例第 1 步即崩 `flags=32`） | 200 步 smoke + 20 s 跑通（conv 0.04 %、TS 550/556 K） |

`src/LBM/LBM_ax/_flow.py` 的净改动只有 F2 + 大量现场注释（推导、实测数字、复现命令），
**没有留下未验证的行为改动**（一次候选修复已实现→测量→撤回，见 §4）。

## 3. 无拟合量测工具（4 件，已入库）

| 工具 | 量什么 | 关键用法 |
|---|---|---|
| `scripts/probe_ax_scalar_mode_decay.py` | **轴向** D_eff（z 正弦本征模衰减，无边界层） | `... 20 21 --steps 4000`；也可 `--lattice` 做 dx=dt=1 对照 |
| `scripts/probe_ax_scalar_radial_eigenmode.py` | **径向** 本征模（离散 FV 参考本征值，同一 stencil，无拟合） | 逐格对比用 `probe_ax_scalar_face_flux.py` |
| `scripts/probe_ax_scalar_face_flux.py` | 逐面 H 交换（由 ΣH 望远镜展开，**不插桩内核**）；`--profile uniform/linear` 试金石；`--average N` 晚期平均 | 均匀场必须是固定点；`--eigenmode` 取径向模 |
| `scripts/probe_ax_scalar_booking_budget.py` | 记账预算（`F_des`/`E_nat`/池/`delta`）+ 轴链路分解（交付 vs 复制 vs 目标） | 判定"钳制是否生效""复制是否等于交付" |
| `scripts/make_zero_kinetics_config.py` | 生成零动力学副本（A=0），隔离"加热"与"化学反馈" | `--format ax` 对比不同 mode/DT 的纯加热轨迹 |

回归：`tests/axisym/test_ax_scalar_closure_operator.py`（slow，3 passed，~2.7 min）
钉住三条无拟合判据：均匀场固定点、轴向 `D_eff/D_cfg=1±2.5 %`、径向逐面
`booked/target=1±5 %`（且轴链路 `1±10 %`、复制=交付 `±2 %`）。

## 4. 四次自我纠正（都很重要，避免后人重走）

| 曾经的判断 | 结论与证据 |
|---|---|
| `F_des` 缺 `dx` 度量因子 | **否定**：代数证明 `F_des=-d_lu·r_face·Δφ` 的隐含逐格算子 `= dt·D·L`（物理 FV 算子）；加 dx 的形式只有 `dx` 倍，且会把径向本征模冻死 |
| 钳制（clamp）截断导致残差 | **否定**：`delta_need ~1e-7` vs 局部池 `~5e-5`（1000 倍余量），从不触发 |
| 径向慢 4 倍（0.24×） | **撤回**：我的夹具 λ 记账不一致（解析列与 summary 用的 λ 差 4.5 倍） |
| 轴面只交付目标的 1e-4~1e-2 | **撤回**：探针跨运行混合状态（目标取自 mode 16 的场、E 取自 mode 20）。自洽后轴链路 **0.995**（mode 20），复制/交付 **1.0000** |
| 候选修复：把轴格反射 q3 计入复制 | 实现→测量（轴通量翻成 −1.8e-8，目标 +2.4e-7）→**撤回**；真因是流送把出域种群写进**本格输出缓冲的反向槽**，当步不跨 (0,1) 面 |

## 5. 当前验收状态（全部有夹具/测试证据）

| 判据 | 结果 |
|---|---|
| 轴向 `D_eff/D_cfg` | **1.0075**（R²=1.000000，mode 20/21，dx=1 与 dx=5e-4 一致） |
| 径向逐面 `booked/target` | **mean 0.990 / median 0.975**（d_lu=5e-3 下测，std 0.077）；生产 d_lu 下逐格读 0.88–0.99 属 **f32 相消噪声**（通量放大 4 倍后 scatter 由 std 0.35 降到 0.08）⇒ 系统偏差 **≈1–2 %** |
| 轴链路 | **0.995**（mode 20）；复制=交付 **1.0000** |
| 均匀场 | 固定点（|Δφ|/AMP ~5e-11/步，机器级） |
| 双尺度 | 径向 mean 0.979（dx=dt=1）vs 0.990（dx=5e-4/dt=1e-3）；轴链路 1.0057 vs 0.9965 ⇒ 尺度不变 |
| 耦合 20 s（窗口内，mode 20） | conv 1.92 %、TS_c 619.4 K、TS_s 637.0 K（两次独立运行**逐位相同**） |
| 3D 基线 | conv 4.08 %、TS_c 641.7 K、TS_s 653.4 K（`baseline3d/`） |
| 既有套件回归（本轮复跑） | `test_ax_aa_scalar_closure` 9、`test_ax_config_flow_format` 5、`test_guo2009_taichi_convergence` 2、`test_ax_axis_readout_consistency` 2 —— **全绿** |

## 6. 未完成 / 需要决策（交接重点）

1. **mode 21 的 TF 轴镜像**（`_flow.py` ~1811-1831）：TF 的 d_lu≈0.4 太大，mode 21 用"轴格镜像重置"
   代替逐链路记账，导致本算例**过热 36 % 转化率**。建议：要么把 TF 也统一到精确通量记账（需在
   窗口内验证 TF 的 d_lu 是否可行），要么在文档/配置里明确"本算例用 mode 20"。
2. **生产配置 `configs/thick_particle_ax.yaml` 仍是 DT=1e-3（窗口外）**：只加了 `flowFormat: strict`。
   要在该配置上得到可信结果，应把 DT 降到 5e-4（endTime 45 s → 90000 步），或实现推导式
   **时间子循环**（m = ceil(4·d_lu) 个子步）以保持 DT=1e-3。
3. **径向 ~1–2 % 系统偏差**的来源未定：候选是 D2Q5 在**径向**的离散截断项（z 方向为 +0.75 %），
   可用 τ、λ 的解析展开核对；不影响工程结论。
4. **mode 16（纯位移）按设计无圆柱闭合**：径向算子不是扩散算子（逐格符号振荡、基模增长），
   因此"erfc 夹具 D_eff/D=1"这条判据只适用于 mode 20/21（已在测试 docstring 写明）。
5. **未做的事**：CONTRIBUTING.md 与 `tests/docs/experiments/ax_flux_closure_units_fix.md`
   尚未写入本轮结论（本文件即交接稿）；本分支**未推送、未合并**。

## 7. 复现命令（最小集）

```powershell
# 轴向算子（应 ≈1.007）
.venv\Scripts\python.exe scripts/probe_ax_scalar_mode_decay.py 20 21 --steps 4000

# 径向逐面（应 mean ≈0.99；--d-lu 5e-3 才在 f32 噪声之上）
.venv\Scripts\python.exe scripts/probe_ax_scalar_booking_budget.py --mode 20 --d-lu 0.005 --settle 500 --average 50

# 窗口内耦合验收（20 s，应 conv≈1.9%、TS_c≈619 K）
.venv\Scripts\python.exe scripts/compare_pyrolysis_2d_ax_3d.py --format ax `
  --config configs/thick_particle_ax_dt5e4.yaml --steps 40000 --arch cpu --scalar-mode 20

# 回归
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_scalar_closure_operator.py -q -m slow
```

## 8. 后续进展（，同分支续作）

- **§6.2 已解（子循环路线）**：径向-FV 子循环 `m = ceil(4·d_lu)` 落地并在
  mode 20/21 上对 CONSTANT 扩散率自动武装——生产配置 `thick_particle_ax.yaml`
  （DT=1e-3）耦合 20 s 复现窗口内轨迹（conv 1.86 %/624.0/634.5 vs
  1.92 %/619.4/637.0），步数减半；m=1 路径逐位不变（dt5e4 基线复跑逐位一致）。
  全套证据与口径：`ax_scalar_subcycle.md`；回归
  `tests/axisym/test_ax_scalar_subcycle.py`。
- **§6.1 随之收敛**：TF 记账在子循环下任意 d_lu 可用，本算例不存在"必须用
  mode 21 轴镜像"的场景——生产配方维持 mode 20，mode 21 保持研究模式。
- **§6.3 部分观察**：径向本征模（k=8 变体）衰减率在 d_lu=0.1（窗口内、
  m=1）即已慢 ~25×，与本轮改动无关（详见子循环报告 §4）——开放项 3 的
  范畴扩大了候选机制清单。
- §6.4（mode 16 无闭合，按设计）与 §6.5（文档）照旧；§6.5 的 CONTRIBUTING.md
  与配置注释已随本轮更新。
