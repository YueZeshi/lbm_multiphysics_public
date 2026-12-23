# LBM3D 理论解对标阶梯（，分支 `feat/lbm3d-dev`）

> 五维度（纯流场 / 多孔介质 / 扩散场 / 化学反应 / 多场耦合）**幅值级**理论解
> 对标。此前 3D 覆盖全部是归一化形状 R²（`test_validation_poiseuille_3d` 只
> 断言 R²，幅值从不验证；benchmark_suite 同），本阶梯补幅值判据，并在搭建
> 过程中**发现并修复两个新缺陷**（MRT 力注入、AB 化学一步滞后）、量化一个
> 已知面（SLBM 标量欠扩散）。
>
> 测试：`tests/flow/test_lbm3d_vv_ladder.py`（12 项，slow）。金判据回归：
> `test_force_momentum_gold_3d.py` 新增 MRT 腿。

## 0. 结果总览

| 维度 | 理论解 | 腿 | 结果 | 判据 |
|---|---|---|---|---|
| 纯流场 Poiseuille | u_max = F·H²/(8ν)，H=NY−1（on-grid 壁） | BGK | **u_max 偏差 <3% ✓**，R²>0.999，ν_eff +?%（曲率拟合） | 幅值 3% |
| | | MRT | 修复前 **−63%（=1−1/2τ 精确签名）→ 修复后 <3% ✓** | 同上 |
| 多孔 Darcy | u = F/(ε·ν·K) | AB | **<5% ✓** | 5% |
| | | SLBM | 阻力未接入（超 200×）→ **显式拒绝**（§2 发现 #4） | 拒绝契约 |
| 多孔 Forchheimer | 二次根 u=[−B+√(B²+4AF)]/2A | AB | **<5% ✓** | 5% |
| 扩散 高斯热斑 | σ²=σ0²+2Dt、峰值 (σ0/σ)³ | AB | **D_eff/D = 1.02 ✓**（探针 t=300 精测） | 3% |
| | | SLBM | 修复竞态后 **D_eff/D = 1.015 ✓**（§3） | 3% |
| 化学 exp(−kt) | S(t)=S0·exp(−kt)，k=A·T^b·e^(−Ea/RT) | AB | 修复前 **+7.01% = exp(k·dt)−1 精确签名**（一步滞后）→ 修复后 <2% ✓ | 2% |
| | | SLBM | <2% ✓（订量即应用，无滞后） | |
| 耦合 0-D 约化 | 逐步 Euler 镜像 + 积分能量闭合 ΔT=−ΔH·Δφ/(cp·ρ) | AB | 温度时序修复后轨迹双腿 ✓；**能量闭合 <1.5% ✓** | §5 |

复现：

```bash
OMP_NUM_THREADS=1 .venv/Scripts/python.exe -m pytest tests/flow/test_lbm3d_vv_ladder.py -m slow
OMP_NUM_THREADS=1 .venv/Scripts/python.exe _tmp/probe_mrt_force_gold.py
OMP_NUM_THREADS=1 .venv/Scripts/python.exe _tmp/probe_diff3d_deff.py
```

## 1. 发现 #1（已修）：3D MRT 力注入缺失 (1−1/2τ) 补偿

**现象**：Poiseuille 幅值 BGK <3% ✓ 而 MRT **−63%**（形状 R² 一直 >0.99——
归一化基准完全掩盖幅值）。金判据探针（周期均匀力 d⟨u⟩/dt=g）：

| | BGK | MRT |
|---|---|---|
| 3D 修复前 | 1.00036 | **0.23077 = (1−1/2τ) 精确** |
| 3D 修复后 | 1.00036 | **1.00000** |
| 2D（同一探针） | 1.00001 | **0.23076——同缺陷未修** |

**根因**：BGK 的教科书补偿链是"feq 用偏移速度 u*=u+F/2（注入 +ωρF/2）+
速度空间源乘剪切 margin (1−ω/2)（注入 −ωF/2）"——两通道相消的**前提是
动量矩以 ω 向 ρu* 弛豫**。MRT 动量矩守恒（s=0 不弛豫），第二条通道不存在，
净注入只剩 (1−1/2τ)F。3D MRT 的 `guo_shift` 分支照抄 BGK 加了 feq 偏移，
对守恒动量是 no-op。

**修复**（`LBM3D/_collision.py::mrt_collide_D3Q19`）：guo_shift=True 改为
教科书 Guo-MRT——feq 用物理 u，力源投影到矩空间逐模施加 (1−s_i/2)
（守恒/动量模 margin=1 → 每步净动量 = F 精确；剪切模 (1−ω/2)；ghost 模
(1−s_mrt/2)）。guo_shift=False 逃生舱保留旧行为。AB/AA 共用该函数，一并
修复。回归：`test_gold_criterion_mrt_moment_space_source`（新增）+
Poiseuille MRT 幅值腿。

**遗留**：**2D MRT 同缺陷**（探针 gold 0.23076）——2D 力在碰撞外施加于
`step_ab_fluid_MRT`/`step_AA_kernel_MRT`/ET 三个内核，修复需把逐模矩空间
源移植进去（工作量一个 PR）；AGENTS 顶部 的"AB_MRT Poiseuille
精确"表格是力重构（96c9ba6e/c2017db9，）之前的测量——重构给 BGK
修好了补偿、疑似给 MRT 引入了本缺陷，建议排期核查。

## 2. 多孔介质（Darcy / Forchheimer）

均匀多孔块（ε=0.5，LU），体积力驱动至稳态。注意 `set_poro_Darcy` 第一参数
是**激活 mask 数组**（孔隙率运行时取自 `solid` 场）——benchmark_suite 的
`bench_poro_darcy_3d`/`bench_poro_forchheimer` 传标量 `1.0` 会在
`_io.py:160` IndexError（脚本过期，未进 CI；本阶梯用 ndarray mask）。

- **发现 #4（已按约定显式拒绝）**：`_slbm.py` 完全没有 darcy/poro 分支——
  SLBM 流场步从未接入多孔阻力，SLBM Darcy 实测 u=0.1996 vs 理论 1e-3
  （**超 200×，阻力完全失效**）。AB（<5% ✓）与 Forchheimer AB
  （理论二次根，<5% ✓）正常。修复：`set_poro_Darcy*` 对 SLBM 抛
  NotImplementedError（不静默降级）；测试断言该拒绝契约。SLBM 多孔阻力
  接线列为后续项。

## 3. 发现 #2（已修）：SLBM 标量欠扩散 D_eff/D ≈ 0.74 → 1.02

零流高斯热斑闭盒松弛（D_lu=0.02, τ=4D+0.5=0.58, 33³, 300 步）：

| t | D_eff/D (AB) | D_eff/D (SLBM 修复前) | D_eff/D (SLBM 修复后) |
|---|---|---|---|
| 100 | 1.058 | 0.759 | 1.02 |
| 200 | 1.028 | 0.743 | — |
| 300 | 1.018 | 0.737 | — |

**根因**：`slbm_macro_recovery` 单 kernel 内「流送写邻居 G_comp」与「宏量读
本格 G_comp」跨格竞态——CPU 调度序固定使 −x/−y/−z 三方向源格后执行、宏量
读到旧值，等效三方向不流送（单步追踪：+方向 RMS=0 逐位一致、−方向保持
旧值；G 最终态全对、g 负方向陈旧）。修复 = 拆两遍 kernel（写 G → 读 G），
`slbm_macro_recovery()` 保留为编排入口。修复后 SLBM D_eff/D=1.015（同批
AB 1.029）、质量 1.00000。完整分析：`docs/audit/CROSS_FORMAT_CONSISTENCY.md` §4。回归：`test_diffusion_theory_slbm`（理论门，兼作竞态
哨兵）。

## 4. 发现 #3（已修）：AB 化学反应一步滞后（场轨迹恒少一次应用）

**现象**：等温一阶衰减 AB 腿 rel err = **7.010%**，k·dt=0.0678 →
exp(k·dt)−1 = 7.017%——精确的一步滞后签名；SLBM 同夹具 <2% ✓。

**根因**：AB 把 FIX 物种消费放在碰撞相（`_css_scalar_collide_source` 读上
一步宏量订的 dS）——订量（step N 宏量，读 φ_N）与应用（step N+1 碰撞）
分离一个状态更新，场轨迹 φ_n = exp(−k(n−1)dt)。SLBM/AA 都是订量同相位
应用（SLBM macro 订完即用；AA macro_at 订完即用）。

**修复**（`LBM3D/_evolution.py`）：消费移入 `macro_scalar_dense` 的
`update_dS(i)` 之后（镜像 SLBM，含存量钳制）；`_css_scalar_collide_source`
的 MRT(k==0)/BGK(k==0) 两处消费删除。生产影响：Park 工况 k·dt~1e-2 下
偏差 ~1% 量级被消除；3D 热解轨迹会有 ≤1% 相位前移。

## 5. 多场耦合（多孔 + 化学 + 反应热反馈）

均匀多孔盒（ε=0.4，rhos=cp=400/1500，h=0 热量全留固相），Wood 初始
400 kg/m³、ΔH=−2.25e5 J/kg（放热）、T0=500 K、k(500)·dt=0.027：
Arrhenius(T)→消耗→温升→加速的正反馈 80 步（T→~647 K，无失控）。

- **发现 #5（已修）**：`macro_scalar_dense` 的温度恢复块在化学块**之后**，
  `update_dS` 读到上一步恢复的 T——Arrhenius 反馈相位滞后一步，放热工况
  消耗偏少（wood 轨迹对 Euler 镜像单调偏差至 +5.09%，T 偏低 −0.87%→
  −0.05% 衰减；等温工况无影响）。修复 = TF/TS 恢复前移到化学块之前
  （尾部块保留 exchange/radiation 订量，幂等重算同一恢复值）。
- **积分能量闭合**（离散无关判据）：ΔT_sim vs −ΔH·(φ0−φ_f)/(cp·ρ)：<1.5% ✓。
- **轨迹 vs 逐步 Euler 镜像**：滞后修复后全部门内 ✓（wood/T 均过）。
- 教训：**化学-热正反馈对源项读取时序极端敏感**——单步 T 读值滞后在
  k(T) 翻倍的轨迹上放大成 5% 级偏差，等温对标完全无法暴露。多场耦合的
  0-D 约化镜像是暴露这类时序缺陷的最低成本手段。

## 6. 结论与后续

1. **幅值级对标是必需的**：MRT −63% 与 SLBM −26% 扩散都被形状 R² 掩盖。
   建议把本阶梯纳入 `make test-all`，并为 2D 建立同款。
2. 2D MRT 力注入修复（同缺陷探针证据在 §1 表）——P1。
3. SLBM D3Q7 标量扩散重建核查——P1（缺陷锚已钉）。
4. benchmark_suite 的 `bench_poro_darcy_3d`/`bench_poro_forchheimer`
   mask 参数过期修复——P3。
