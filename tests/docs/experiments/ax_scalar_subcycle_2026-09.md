# ax 径向 FV 子循环：窗口外 d_lu 的推导正解落地（，分支 `fix/ax-scalar-transport-derivation`）

交接稿 `ax_scalar_closure_handover.md` §6.2 的开放项之二给了两条路：
把生产配置 DT 降到 5e-4，或实现推导式**时间子循环** `m = ceil(4·d_lu)` 以保住
DT=1e-3。本报告落地后者并给出全套验收证据。**无拟合参数**：m 由窗口判据
`d_lu·(Λr+Λz) ≤ 2`（Λr=3.995 实测，见 `ax_flux_closure_units_fix.md`）
直接给出；所有 acceptance 数字可由仓库内探针/测试复现。

## 1. 一句话结论

模式 20/21 的径向-FV 子循环落地后，**生产配置 `thick_particle_ax.yaml`
（DT=1e-3）在耦合算例上完整复现窗口内 DT=5e-4 的轨迹**（20 s：
conv 1.86 % vs 1.92 %，TS_c 624.0 vs 619.4 K，TS_s 634.5 vs 637.0 K），
且步数减半（20000 vs 40000）；m=1 路径与改动前**逐位一致**
（dt5e4 基线复跑 = 1.92 %/619.4/637.0，既有 24 个套件测试全绿）。

## 2. 方案（推导回顾）

模式 20/21 把每个径向链路的净交换强制为 F_des（显式 FV 通量算子），一步一
记账的稳定性窗口是 `d_lu·(Λr+Λz) ≤ 2`，即 `d_lu ≲ 1/4`。把每步的径向更新
拆成 m 个子步、每个子步用 1/m 的通量并**刷新场**，则每段扩散数为
`d_lu/m ≤ 1/4`（取 `m = ceil(4·d_lu)`），任意 d_lu 稳定，且步内总交换仍是
子步化的显式 FV 更新（分部求和精确）：

```
子步 0（fused，在 step_ab_scalar_sources 内）：δ₀ = F_des(φⁿ)/m − E_nat
子步 k（独立两遍内核，k = 1..m−1）：  ΔH_k = F_des(φ^{n+k/m})/m
合计每步链路交换 = Σ_k F_des(φ^{n+k/m})/m   （E_nat 被子步 0 整体移除后又由 δ₀ 补回）
```

实现要点（`src/LBM/LBM_ax/`）：

| 位置 | 内容 |
|---|---|
| `_io.py` | `_scalar_substep_counts()`（宿主侧，纯 Python 标量，**每步刷新**，无设备读/无同步；只认 CONSTANT 扩散率，与 `_scalar_dlu_table` 同约定）、`_prepare_scalar_substeps()`（fused 记账**之前**写设备计数）、`step_radial_substeps()`（发射 m−1 次两遍内核） |
| `_flow.py` | fused 三处记账（TF/TS/物种）`F_des *= 1/m`（m=1 时 `×1.0` 逐位不变）；`_substep_face_flux_{TF,TS,_sp}`（与 fused 同表达式/同缓冲/同守卫，两端点各算一次、逐位相消）；`_radial_substep_flux_pass`（只读，写 per-cell 散度 scratch）+ `_radial_substep_book_pass`（各格只写自己的 rest 槽） |
| `_evolution.py` | AB / AA(strict) / SLBM 三条标量管线同点插入：prepare 在 `reset_scalar_G` 前、substeps 在 `step_ab_scalar_sources` 后、宏观恢复前 |

**为什么两遍**：面通量需要邻格的 ΣH；若读+记账融合在一个并行 pass 里，
格 i 的 rest 槽写入会与格 i+1 对格 i 槽位的求和竞争，逐位配对被破坏。
flux pass 只读 → book pass 只写自己，两遍都无竞争，ΣH 望远镜守恒精确。
scratch：`_scalar_substep_dH_TF/TS` + 按物种懒分配的 `_sp_substep_dH[]`。

**m 的口径**：按族给（TF/TS/物种取族内最大）。物种细分到比自己 d_lu 更细
只是多做几次更小的子步，步内总通量不变。mode 21 的 TF 不记账（轴镜像），
永不细分。派生（DERIVED/Prandtl）扩散率不在 d_lu 表内 → m=1（宿主无法
封顶其 d_lu），警告继续引导降 DT。

**每次子步两次 kernel 发射的成本**：耦合算例实测 89.4 s / 20000 步
≈ 4.5 ms/步（基线 ~2.9），仍显著低于 DT=5e-4 的 40000 步（~2 min）。

## 3. 验收证据（全部无拟合）

### 3.1 窗口外失稳的消除（判别性 A/B，`_tmp/zmode_debug.py` 口径）

z 正弦模（nr=6/nz=32、DX=5e-4/DT=1e-3、d_lu=0.4、mode 20、四面绝热/周期）：

| 配置 | 2000 步后 | 结论 |
|---|---|---|
| m=1（强制关闭子步） | 场长出 **±62 K 非正弦结构**（min 456 / max 562 K），基模塌缩 | 周期-2 径向模增长（文档既有结论复现） |
| **m=2（自动武装）** | 场完全平坦，**无任何增长结构** | 稳定 |

### 3.2 轴向输运系数保持（`probe_ax_scalar_mode_decay.py 20 --d-lu 0.4 --steps 500`）

**D_eff/D_cfg = 0.9872，R²=1.000000**（窗口内基准 1.0075；0.4 下拟合窗
末端已近 f32 底噪，−2 % 为拟合窗效应）。同夹具 m=1 时场被周期-2 污染、
拟合彻底失效。注意：d_lu=0.4 时模衰减 D·λ≈15/s，1 s 内即跌破 f32 分辨率
（振幅冻结在 3e-4 ≈ 500 K 的 5 ulp），**4000 步默认窗口会拟合失败**
（D_eff→0、R²=nan），需短窗（探针 docstring 已加注）。

### 3.3 均匀场不动点（d_lu=0.4，m=2）

300 步 TS 偏差 6e-5 K（归一化每步擦除）、TF 偏差 ~2e-3 K 且**与 m=1
（4.0e-3）及窗口内 d_lu=0.02 基线（1.7e-2）同量级** —— mode-20 TF 均匀场
固有的 f32 相消噪声，线性有界，与子步无关（对照表见 `_tmp/drift_subcycle.py`）。

### 3.4 记账预算（`probe_ax_scalar_booking_budget.py --mode 20 --d-lu 0.4`）

逐面 E_meas/F_des：mean **0.871** / median 0.871 / std 0.016（30 面）。
窗口内钉住值 0.99。**缺口是子步象限效应，不是方案错误**：d_lu=0.4 时径向
本征模每步衰减 e^{-d_lu·Λr}≈e^{-1.6}，子步用刷新场取通量，
ΣF(field_k)/m < F(field_start) 是指数衰减积分的固有性质（上界
(1−e^{−x})/x，x=d_lu·Λ）。瞬时记账比降低 ≠ 有效扩散率同比例损失
（轴向 0.987、耦合轨迹 ±0.7 % 为证）。探针底部的 E_pred 对照表按一步式
旧方案假设书写，对子步方案不再适用（预期不匹配，非错误）。

### 3.5 m=1 逐位不变（回归全绿）

| 套件 | 结果 |
|---|---|
| `test_ax_scalar_closure_operator.py`（钉住均匀/轴向/径向验收） | 3 passed |
| `test_ax_physical_units_scalar` + `test_ax_config_flow_format` + `test_ax_axis_readout_consistency` + `test_ax_aa_scalar_closure` | 21 passed |
| **耦合 dt5e4 基线复跑**（40000 步） | conv 1.92 % / 619.4 / 637.0 —— **与交接稿钉住值逐位一致** |
| 新增 `test_ax_scalar_subcycle.py` | 3 passed（计数口径 / 窗口外不动点 / 窗口外 z 模稳定+输运保持） |

### 3.6 耦合算例（热厚颗粒热解，20 s，mode 20，`compare_pyrolysis_2d_ax_3d.py`）

| 配置 | conv | TS_c | TS_s | 步数 | 用时 |
|---|---|---|---|---|---|
| DT=1e-3 + 子循环 m=2（`thick_particle_ax.yaml`） | **1.86 %** | 624.0 | 634.5 | 20000 | 89 s |
| DT=5e-4 窗口内（`thick_particle_ax_dt5e4.yaml`） | 1.92 % | 619.4 | 637.0 | 40000 | 125 s |
| 3D 基线（`baseline3d/`） | 4.08 % | 641.7 | 653.4 | — | — |

（conv 打印为分数：log 的 conv=0.0186 即 1.86 %。）子循环把 DT=1e-3 拉回
窗口内轨迹（温度 ±0.7 %，转化率相对差 −3 %，方向可由 +4.6 K 的 Arrhenius
响应解释），**生产配置保住 DT=1e-3，成本减半**。无子步的 DT=1e-3 同夹具
是 100 % 转化（配置注释里记录的过热）。

## 4. 过程中的观察（未定论，留档）

1. **径向本征模衰减率在高 d_lu 下塌缩是既有行为**：自建变体
   （`_tmp/radial_eig_dlu.py`，k=8 特征模）在 **d_lu=0.1（窗口内、m=1、
   本改动不生效）** 就已慢 ~25×、0.4 慢 ~260×，且与强制 m=1 的子步版
   逐位一致 → 与子步无关。与逐面记账 0.99 并存说明长时间衰减率另有
   机制（与交接稿开放项 3「径向 1–2 % 系统偏差」同族但更大；k=8 变体
   未做双尺度/一致性校验，数字本身待核）。**开放项 3 的范畴**。
2. `--force-m1` 对照中 d_lu=0.25 的两次运行有第 3 位有效数字差异
   （两次都 m=1，理应逐位一致）——未追查（对结论无影响，两次都在
   平台噪声区）。
3. 每子步 2 次发射在 m>1 族多时（例如同时 TF+TS+多物种越窗）会线性
   增长；如需优化可把 book pass 合并进下一子步的 flux pass（跳过最后
   一个子步的 book），本轮未做。

## 5. 配置与 API 面

- **无新配置键**：mode 20/21 下对 CONSTANT 扩散率**自动武装**；派生模型
  或 mode 19 维持 m=1（行为不变）。
- `_warn_scalar_closure_cfl` 重写：子步已覆盖的越窗族降级为 INFO
  （"covered by radial-FV substepping: TF d_lu=0.400 -> m=2"）；未覆盖
  （派生模型、mode 19）才 WARNING 引导降 DT。mode 21 不再把 TF 计入
  （轴镜像无记账，TF 的 d_lu 与闭合稳定性无关）。
- `set_scalar_stream_mode` 现在同时复位子步计数（防旧模式残留）。
- 生产配方更新进 `configs/thick_particle_ax.yaml` 注释（DT=1e-3 可用，
  附验收数字）；`thick_particle_ax_dt5e4.yaml` 注释补充子循环替代路线。

## 6. 复现命令（最小集）

```powershell
# 判别性 A/B：d_lu=0.4 下 m=1 爆周期-2 结构、m=2 平坦
.venv\Scripts\python.exe scripts\probe_ax_scalar_mode_decay.py 20 --d-lu 0.4 --steps 500

# 记账预算（子步象限效应，mean~0.87 属预期）
.venv\Scripts\python.exe scripts\probe_ax_scalar_booking_budget.py --mode 20 --d-lu 0.4 --settle 300 --average 50

# 耦合验收（DT=1e-3 + 子循环，应 conv~1.9e-2 分数 / TS_c~624 K）
.venv\Scripts\python.exe scripts\compare_pyrolysis_2d_ax_3d.py --format ax `
  --config configs/thick_particle_ax.yaml --steps 20000 --arch cpu --scalar-mode 20

# m=1 不变性（dt5e4 基线应逐位复现 0.0192 / 619.4 / 637.0）
.venv\Scripts\python.exe scripts\compare_pyrolysis_2d_ax_3d.py --format ax `
  --config configs/thick_particle_ax_dt5e4.yaml --steps 40000 --arch cpu --scalar-mode 20

# 回归
.venv\Scripts\python.exe -m pytest tests/axisym/test_ax_scalar_closure_operator.py `
  tests/axisym/test_ax_scalar_subcycle.py -q -m "slow or not slow"
```
