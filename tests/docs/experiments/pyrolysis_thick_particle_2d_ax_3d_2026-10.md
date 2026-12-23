# 生物质热厚颗粒热解: 2D / 2D_ax / 3D 数值差异检验 

## 1. 目标

在 Taichi-LBM 框架中做**生物质热厚单颗粒热解**仿真（Park 2010 机理,
6 反应 Arrhenius 网络, 多孔介质气固换热, 闭炉传导加热), 同一物理算例分别用
**LBM2D(平面) / LBM_ax(轴对称) / LBM3D(全三维)** 三个格式运行, 检验三者数值差异,
分析正确性并修复发现的问题。

## 2. 算例设置

| 项 | 值 |
|---|---|
| 域 | 16 mm (3D 立方 / ax 半径×轴向 / 2D 方形), DX=0.5 mm → 32 格 (ax: nr=33) |
| 颗粒 | 半径 R=3 mm (6 格): 3D 球 / ax 球(中心在 r=0 轴) / 2D 圆(=无限长圆柱截面) |
| 材料 | wood 表观密度 400 kg/m³, 孔隙率 0.4 (solid 分数 0.6), Darcy 2.5e6, 交换面 100 m²/m³, 交换系数 1000 W/m²K |
| 气体 | ν=1.5e-5, α=1e-4 m²/s (873 K 高温 N2 的合理值), ρ=1 |
| 固相导热 | α_s = 3.4e-7 m²/s (k=0.20487/(400·1500)); r²/α ≈ 26 s → 热厚 |
| 边界 | 全部壁面: 流动无滑移, TF 定值 873 K (炉温), 物种零梯度; ax 的 r=0 面为对称轴 |
| 初值 | T=300 K, wood=400 kg/m³ 于颗粒内, N2=1 |
| 时间 | DT=1e-3 s, 45000 步 = 45 s |
| 机理 | Park 2010: R1 wood→tar, R2 wood→syngas, R3 wood→intermediate, R4 intermediate→char, R5 tar→char, R6 tar→syngas |

观测量 (由 `scripts/compare_pyrolysis_2d_ax_3d.py` 输出):
- 颗粒中心/表面固相温度 TS(t) — 热厚判据 (表面快、中心滞后)
- wood 转化率 X(t) = 1 - M_wood/M_wood0
- char/tar/syngas 产率 (占初始 wood 质量分数)
- 质量积分 ( 修订, 单位约定见 §3.10):
  2D: FIX ΣS·dx²; 非 FIX Σρ·S·dx² (S=phi/rho 分数)
  ax: FIX ΣS·2πr·dx²; 非 FIX Σρ·S·2πr·dx²
  3D: FIX ΣS·dx³; 非 FIX Σraw_S·dx³ (raw_S=Σg 原始浓度, S 是 Yall 归一化分数)

## 3. 发现并修复的缺陷 (正确性分析)

### 3.1 LBM2D/LBM3D: 温度扩散系数被静默忽略 (热物理错误)

**症状**: 配置的 `thermalProperties* .thermalDiff` (constant 2e-5 / 1e-4 / 3.4e-7)
对 TF/TS 的扩散行为**完全没有影响** — 气体始终按默认 3e-5 m²/s 扩散,
固相也按 3e-5 (本应为 3.4e-7, 差 88 倍)。闭炉算例中气体导热慢 3~30 倍。

**根因**: `TemperatureFluid(ScalarField, ThermalFluidMixin)` 的 MRO 中
`ScalarField.diff_coefficient` 先被解析, 返回硬编码 `_D_phys·dt/dx²`
(_D_phys 默认 3e-5); 而模型感知的实现 `fluid_diff_coefficient`
(CONSTANT/PRANDTL/DERIVED) 在 `ThermalFluidMixin` 中**成为死代码**。
`set_fluid_thermal_diff/set_solid_thermal_diff` 只写 `thermal_diff` 不写 `_D_phys`。
Park 2010 验证算例用 `derived` + 辐射加热, 该缺陷被辐射主导的传热掩盖。

**修复**: LBM2D/LBM3D `_thermal.py` 四个类的基类顺序改为 mixin 在前
(`TemperatureFluid(ThermalFluidMixin, ScalarField)`), 让模型感知的
`diff_coefficient` 生效 (CONSTANT 读 `thermal_diff`, DERIVED 由 k/(ρcp) 推导)。
回归测试 `tests/axisym/test_ax_config_path.py::test_temperature_diff_coefficient_mixin_mro`。

### 3.2 LBM_ax: 物种标量输运指数爆炸 (数值不稳定)

**症状**: 闭炉壁面 + 物种零梯度 BC + ω=1.61 (D_lu=0.04) 下, N2 场 400 步内
均值涨到 ~1e9, tar 同步爆炸; 粒子中心位置 (r=0 轴) 墙角最严重。

**根因** (三层):
1. `_ab_scalar_stream` 在 q=0 已流送**之后**才把越界群体折叠进 q0 → 壁面质量汇;
2. AB 标量流送缺少 r 比缩放 (`H_dst = H_src·r_dst/r_src`, AA 路径有, AB 没有) →
   梯度输运的径向误差在 ω>1 过松弛下被整流放大;
3. `apply_scalar_BC` 覆写壁面 S 后, 物种 `g_comp` 从不重同步 (TF/TS 有
   `sync_scalar_g_at_boundary`, 物种没有) → 墙角 H-S 失配被 ω>1 放大。

**修复** (`LBM_ax/_flow.py`):
- 流送前先折叠越界群体入 q0 (守恒无通量);
- 流送按目标半径缩放 H;
- `sync_scalar_g_at_boundary` 扩展: 物种 (及 TF/TS 零梯度面) 在每个非周期
  BC 面用 BC 后的 S 重播种 g_comp。
修复后 N2 守恒 ±0.01% (2000 步), tar 无爆炸。
回归测试 `test_species_conservation_and_finite` (BGK+MRT)。

### 3.3 LBM_ax: tLattice 在 AB/AA 模式不递增

**症状**: AB/AA 的 `step()` 只推进 `t[None]`, `tLattice` 恒为 0 →
生产模式 `while tLattice <= end_lu` 永不退出, 时间戳/采样/导出全失效。

**修复**: `_step_ab`/`_step_aa` 末尾补 `self.tLattice += 1` (SLBM 已有)。
回归测试 `test_tlattice_advances_ab_and_aa`。

### 3.4 LBM_ax: 配置驱动路径缺口 (集成正确性)

| 缺陷 | 修复 |
|---|---|
| `load_time_and_output_control` 访问 `lb.PVD.exportPath`, ax 的 PVD=None → 崩溃 | app.py 加 `getattr(lb,"PVD",None)` 守卫 |
| `spaceControl.geometry [Lr,Lz]` 经 `initialize_lbm_solver` 传给 ax 的第三个位置参数是 **nz 格数**而非长度 → 轴向只有 1 格 | `_config_loader` 对 ax 用 `nz=round(Ly/dx)` |
| LBM_ax 无 `load_stl` → 配置路径 `geometry` 崩溃 | 实现 ax `load_stl` (STL 在 y=0 平面体素化到 (nr,nz), 边界补齐) |
| 共享 `init_specie` 写 `species[idx].S` (ax 无此面) | ax 覆盖: FIX→`sp_FIX_S`, 非 FIX→`sp_S` (含 FIX/非FIX 索引映射) |
| 共享 `set_porous_solid` 读 `TS.exchangeSurface` (ax 为 `TS_exchangeSurface`) | ax 覆盖 |
| 共享 `_param_to_ndarray` 生成 (nx,ny,nz) 数组, ax 场为 (nr,nz) 二维 | ax 覆盖为 (nr,nz) |
| app.py 掩码 `np.zeros((nx,ny,nz))` 对 ax 形状错误 (nz=格数) | `_field_mask_shape()` 辅助函数 (ax→(nr,nz)) |
| 物种透出兼容面: 采样/诊断用 `lb.species[idx].S/.fix` (ax 无) | `_AxSpecieProxy` + `self.species` 列表 |
| ax `sp__D` 按全物种索引存, 内核按非 FIX 紧凑索引读 → tar/syngas D 错位 (τ=0.5) | `_nonfix_sp_idx` 映射 |
| ax 标量 ω 上限 1.8 (LBM2D 为 1.95) → 低扩散标量有效 D 被抬高 4 倍 | 统一 `OMEGA_SCALAR_MAX=1.95` (BGK 碰撞 + MRT 速率) |
| ax TF/TS τ 下限 `max(...,1.0)` (LBM2D 为 TAU_MIN) → TF 有效扩散 2 倍于 2D | 统一 TAU_MIN |
| 配置 BC `symmetric` 用于 r=0 轴面, ax 流送内核只认 `axis` | `set_BC` 映射 symmetric→axis (face 0) |

### 3.5 LBM_ax: TS 固相温度泄漏进流体 (热物理错误, 表面温度冻结)

**症状**: 闭炉加热时颗粒**表面温度低于中心** (径向梯度倒置), 表面冻结在 ~302 K,
整个粒子加热比 2D 慢 ~10 倍, 45 s 内零转化。探针显示粒子外一格 (流体) 的 TS 有值
(如 307.7 K), 且无交换源 — 固相温度"漏"进了流体。

**根因**: AB 标量流送把 TS 群体写进**非固相邻格** (流送无固相约束)。颗粒表面层
每步把热量排进周围流体, 表面被抽空; 中心靠体积交换加热 → 梯度倒置。
(AA 标量路径存在同类泄漏 — 本报告算例用 AB, AA 修复列为后续工作。)

**修复**: `_ab_scalar_stream` 对 TS (dest=-2) 增加固相约束: 目标格非固相(或越界)
时反弹回本格 LR 槽 (与 LBM2D `_split_temperature_stream` 的 bounce-back 一致)。
修复后粒子表面>中心 (正常梯度), 与 2D 加热速率同量级。
回归测试 `test_ts_confined_to_solid_cells`。

**注**: 气固交换的流体侧响应是固相侧的 ~500 倍 (rho·cp 差 600 倍) — 在无外部热
供给的均匀场中交换会同时抽干 TF/TS (物理上正确: 流体热容极小)。真实炉况由热壁面
持续供给, 不触发。测试中关闭交换以隔离输运行为。

### 3.6 LBM_ax: 非 FIX 物种质量分数无界 → 闭炉质量虚增

**症状**: 闭炉 45 s 后物种总质量从 4.8e-5 增至 2.2e-4 kg (+362%), syngas "质量"
达初始 wood 的 4.4 倍 (不可能)。根因链: 反应源按 kg/m³ 增量加进质量分数场
(分数 += dS/ρ, ρ≈1-3) → 分数可超 1; 且惰性物种 N2 不重算 (2D 为 `N2=1-Σothers`)。
同时 `drho` 注入被截断 1e-4/步, 流动密度上升远慢于分数 → ρ·Y 虚增。

**修复** (镜像 LBM2D): 非 FIX 分数恢复后截断到 [0,1]; 惰性物种重算
`N2 = 1 - Σothers`。修复后 45 s 总质量 4.77e-5 (99.2%, f32 舍入)。

### 3.7 LBM3D: FIX 物种消耗无上限 → wood 变负/NaN (高温失控)

**症状**: 3D 在 t≈30 s (粒子 ~800 K 高温失控段) wood 总和变负 (-4.3e-5), char NaN,
TS 归零。BGK 路径 `specie.S[i] += specie.dS[i]` 无消耗上限; 多个反应
(R1/R2/R3) 各自从同一 wood 用指数自限消耗, 高温下 Σconsumed 可超存量。

**修复** (镜像 LBM2D/ax): BGK 与 MRT 两处 FIX 更新前加
`if dS<0 and -dS > S: dS = -S`。wood 最低钳在 0, 不再 NaN。

### 3.8 LBM3D: 闭炉挥发物质量源 → 壁面射流 → BGK 失稳 → NaN (3D 崩溃根因)

**症状**: 修复 3.7 后 3D 仍在 t≈23.43 s 崩溃 — char NaN、TS 归零、一切冻结。
探针 (逐 step 场 dump) 定位: **首个 NaN 出现在流体密度 rho (格点 (31,10,12),
壁面邻接流体格), 不是化学场**。字符序列: t≈22.5 s 时 rho_max≈2.0、v_max≈0.02
(平滑); 23400→23427 步 v_max 0.61→16.7→3.1e4→9e15→rho NaN — 指数爆炸仅 ~4 步。
char 的 NaN 是下游: NaN rho → 反应物浓度 phi=S·rho NaN → dS_char NaN → FIX char
无自愈 (S += NaN 永驻)。

**根因链**:
1. 闭炉 (全部壁面) + 挥发物质量源 drho 注入 (3D 唯一的无上限注入格式; 2D 同机制
   但转化率低 29%, ax 的 drho 被钳在 1e-4/步) → 盒内 ρ 1→3.5 (23 s);
2. 压差驱动射流在 x 壁 (x=0/31, y≈14-17, z≈10-17) 加速, v (动量, 不可压约定)
   越过 BGK 稳定边界 (cs=1/√3≈0.577; 失稳阈值 |u|≳0.5·cs);
3. D3Q19 BGK 过松弛 (ω≈1.51) + feq 二次项 (4.5(e·u)²−1.5u·u) → 超音速扰动
   每步指数放大 → NaN。

**修复**: 新增 `collision.limit_velocity` (VELOCITY_LIMIT=0.3 LU, 远低于 cs,
远高于物理挥发物外流 2D 的 u_max≈0.03), 在 LBM3D 全部宏量恢复点钳制 |v|:
AB `macro_flow_sparse`/`sync_macro_from_f`、AA `step_aa_kernel`
(替换原先粗暴的 `|v|>1→清零` 守卫)、SLBM `_step_bgk/_mrt_kernel`。
回归测试 `tests/flow/test_3d_drho_velocity_limiter.py`: 16³ 闭盒 + 中心 8 格
每步 drho=0.2 → 修复前 2577 步 NaN, 修复后 3000 步 v≤0.3 全有限 (AB+AA)。

**三格式质量源处理不一致** (跨格式正确性): 2D 无上限注入但速率温和; ax 注入
钳在 1e-4/步 (`LBM_ax/_chemical.py`, u_max=1.9e-5); 3D 无上限 → 唯一崩溃格式。
3D 崩溃本质上是"不可压流动 + 闭盒净质量源"的病态设置下 BGK 超音速失稳,
非 3D 物种归一化系统缺陷 (原 §4.4 假设有误)。

### 3.9 LBM3D: 限幅后的二次失控 — 闭盒质量膨胀 + 温度无上限 (3D 修复收尾)

**症状**: 仅加速度限幅 (3.8) 后 3D 不再 NaN, 但 t≈24-26 s 出现二次失控:
ρ→8e7 (气体总质量 330 kg, 初始 wood 仅 4.2e-5 kg — 质量膨胀 ~8e6 倍),
char→2e14 (初始 wood 的 590 倍), TS→9000 K (TS.S≈9, 超出 Trange 上限)。

**根因链**:
1. 闭盒挥发物质量源 (drho) 仍无限注入, 而速度限幅使射流无法泄压 → ρ 持续增长;
2. 反应浓度用 `S_fraction·ρ` — ρ 膨胀使浓度随之膨胀 → R5/R6 速率虚高 → dS 虚高
   → drho 虚高 → 正反馈;
3. 3D TS/TF 恢复只有 `max(0, ·)` 下限, **没有 2D 的 `min(·, 1.0)` 上限** → T 超出
   Trange (300-1300 K) 后 Arrhenius LUT 饱和, 失控加速。

**修复** (镜像已验证的 2D/ax 处理):
1. **drho 注入上限** (与 ax 的 1e-4/步一致): 共享 `update_dS` 写 drho 时钳到
   `solver.drho_cap` — 3D `LBM3D/_core.py` 设 1e-4, 2D 设 1e30 (无操作, 行为不变,
   已重跑验证 2D 结果逐位一致);
2. **3D TS/TF 上限钳制** `min(S, 1.0)` (镜像 2D `_split_macro_temperature`):
   AB `macro_scalar_dense`、AA `_aa_tf/_aa_ts_point`、SLBM 各恢复点。
   修复后 3D 全程有界: TS_c 峰值 887 K (< 1300), char_mf 0.138, 与 ax (0.136)
   一致 — **3D 球与 ax 球跨格式互验成功** (见 §4.2)。

### 3.10 LBM3D: 非 FIX 物种核算单位与反应物浓度约定 ( 收尾)

**A. 质量核算单位修正** (`scripts/compare_pyrolysis_2d_ax_3d.py`):
原 3D 非 FIX "质量" 用 `ΣS·dx³`, S 是 Yall 归一化**质量分数** (phi/Yall) — 不是
kg。改为 `Σraw_S·dx³` (raw_S = Σg 物种分布原始浓度, kg/m³)。2D 非 FIX 同样修正
为 `Σρ·S·dx²` (2D 的 S=phi/rho, ρ·S=phi 精确); ax 原已正确。修正后对比表中
3D 气体产率反映真实浓度。**发现新问题**: 3D 气体相在失控段 (t≈22.5-35 s)
质量不守恒 — 终态物种总量仅为初始 wood 的 23% (char 路径与 ax 一致, 气体相
亏空 77%, 见 §4.4)。

**B. 反应物浓度约定统一** (`common/_reaction_base.py` + 两核心):
`update_dS` 对非 FIX 反应物浓度: 3D 的 S 是 phi/Yall 分数, 原用 `S·rho` 偏离真实
浓度 phi (=raw_S); 现按 `solver.use_raw_S` 静态分支 — 3D (True) 用 `raw_S[i]`
(精确), 2D (False) 保持 `S·rho` (其 S=phi/rho 数学等价 no-op)。稀缺缩放 avail
同步修正。AA 路径消耗上限 `-dS_raw > S_local` (原误与分数 S 比较, 单位差 ~Yall
因子)。回归测试 `tests/scalar/test_reaction_concentration_convention.py`。
修复后 3D 重跑 (45 s, AB): char 5.84e-6 (char_mf 0.139), 与修复前 0.138 及
ax 0.136 一致 — **浓度约定修正不破坏 ax 互验**。

## 4. 结果

(修复后最终运行: 3 格式 × 45000 步, 输出 `output_cfg_compare/`)

### 4.1 颗粒中心固相温度 TS_c(t) 与转化率 X(t)

| t (s) | 2D TS_c (K) | ax TS_c (K) | 3D TS_c (K) | 2D X | ax X | 3D X |
|---|---|---|---|---|---|---|
| 1 | 312 | 312 | 322 | 0 | 0 | 0 |
| 3 | 341 | 340 | 373 | 0 | 0 | 0 |
| 6 | 386 | 385 | 439 | 0 | 0 | 0 |
| 10 | 440 | 440 | 515 | 0 | 0 | 0 |
| 15 | 499 | 504 | 591 | 0.00 | 0.003 | 0.002 |
| 20 | 550 | 562 | 650 | 0.000 | 0.026 | 0.042 |
| 30 | 627 | 657 | 721 | 0.028 | 0.643 | 0.688 |
| 45 | 657 | 823 | 875 | 0.291 | 1.000 | 1.000 |

图: `output_cfg_compare/compare_pyrolysis.png` (TS_c / TS_s / X 时间曲线)。

### 4.2 终态 (t=45 s)

| 格式 | 转化率 | char 产率 | TS_c | u_max (LU) | 备注 |
|---|---|---|---|---|---|
| 2D (无限长圆柱截面) | 0.291 | 0.003 | 657 K | 3.0e-2 | 挥发物外流(弱可压)→ 二次反应弱 |
| ax (球) | 1.000 | 0.136 | 823 K | 1.9e-5 | 闭炉滞留挥发物 → 二次反应放热失控 |
| 3D (球) | 1.000 | 0.138 | 875 K | 8.2e-8 | 修复后与 ax 一致 (char 差 <1.5%) |

ax 质量守恒: 45 s 物种总质量 = 初始的 99.2% (f32 舍入) — 修复 3.6 后。
3D 修复链: 3.7 消耗上限 → 3.8 速度限幅 (防 NaN) → 3.9 drho 上限 + T 钳制
(防二次失控)。

### 4.3 差异分析

1. **0-15 s 加热段**: 2D ≈ ax (499 vs 504 K), 3D 高 ~90 K — 边界拓扑效应 (3D 立方 6 面
   热壁 vs ax 圆柱 3 面 vs 2D 方形 4 面), 非求解器缺陷。ax 与 2D 的传导一致性验证了
   ax 修复后的热输运 (3.1 修复前 ax/2D 都按 3e-5 而非配置值扩散)。
2. **15-30 s 反应段**: 2D 滞后 (0.028 vs ax 0.643 / 3D 0.688) — 球 (S/V=3/R) 与
   无限长圆柱 (S/V=2/R) 的几何差异 + 2D 的挥发物流 (u_max=0.03) 带走热量与挥发物。
   **ax 与 3D (同为球) 的 X(t) 高度一致**: 30 s 0.643 vs 0.688, char 0.136 vs 0.138
   — 轴对称格式与全三维格式互验通过。
3. **30-45 s**: ax/3D 失控至 100% — 闭炉 + 挥发物滞留 + 二次反应 (R4/R5/R6, 放热) 的
   正反馈; 2D 因挥发物外流冷却而停滞在 29%。3D 修复后 TS_c 峰值 887 K (<1300 上限),
   45 s 冷却回炉温 875 K (反应结束后与 873 K 壁面达成热平衡)。两端的真实行为应在
   开炉/带出口工况之间。

### 4.4 3D 崩溃根因 (已解决, 后续)

早期报告把 3D 崩溃归因于"3D 分数归一化物种系统的深层缺陷"。专项探针
(`scripts/probe_3d_crash.py`, 逐 step 场 dump) 推翻了该假设:

- **首个 NaN 在 rho (流体密度), 格点 (31,10,12) — 壁面邻接流体格, 步 23430
  (t=23.43 s)**, 早于任何物种 NaN; char NaN 是其下游 (rho NaN → phi=S·rho NaN
  → dS_char NaN → FIX char 无自愈)。
- 失稳轨迹: t≈22.5 s 起 v_max 从 0.02 平稳增长, 23427 步起 v_max
  0.61→16.7→3.1e4→9e15 → rho NaN (BGK 过松弛 ω≈1.51 的超音速指数放大)。
- 驱动: 闭炉挥发物质量源 (drho 注入) 使 ρ 1→3.5, 压差射流在 x 壁越过
  BGK 稳定边界。2D 同机制但转化率低 (29%), ax 的 drho 被钳在 1e-4/步 —
  3D 是唯一崩溃格式 (见 §3.8 与 CONTRIBUTING.md 条目)。
- **修复链 (3 层)**: ① 3.7 FIX 消耗上限 (wood 不转负); ② 3.8 VELOCITY_LIMIT=0.3
  速度限幅 (消除 NaN 崩溃); ③ 3.9 drho 注入上限 1e-4 (同 ax) + TS/TF 上限钳制
  [0,1] (消除闭盒质量膨胀与 T 失控的二次膨胀)。回归测试:
  `tests/flow/test_3d_drho_velocity_limiter.py`。

修复后 3D 全程 45 s 无 NaN、有界, 且与 ax 球互验 (char 0.138 vs 0.136,
X(30s) 0.688 vs 0.643)。剩余建模层面的局限 (闭炉挥发物滞留) 已通过
**开炉+辐射基准工况** (Park 2010, §6) 部分闭环; 3D 气体相在闭炉失控段的
质量亏损 (77%) 为剩余数值问题 (见 §4.5)。

### 4.5 3D 气体相质量亏损 (已定位并修复)

A 修正 (3.10) 后 3D 物种核算用 raw_S 浓度 — 但逐时质量收支显示: 闭炉失控段
(t≈22.5-35 s) 3D 物种总质量从初始的 100% 跌到 23%, **亏损 77%**。

**定位 (逐 step 收支探针 `scripts/probe_3d_mass_balance.py`)**: ΣdS≈0 (反应
源-场守恒) 且无非 FIX 负浓度 (钳制假设排除) — 亏损在**场应用/输运环节**。
根因: **壁面 NEE 标量 BC 的振幅 pin** (`_bchandler_scalar.py`
`apply_NEE_scalar_face_AB/AA`) 对物种用 `total_target = S·rho` — 2D 的
S=phi/rho 精确, 3D 的 S=phi/Yall → 边界 Σg 被 pin 到 phi·rho/Yall, 失控段
Yall 增长 → 壁面每步按 rho/Yall≪1 抽走气体相质量。

**修复**: 物种零梯度 BC 的振幅 pin 改为复制邻格 `raw_S` (与 S 的零梯度一致);
定值场景保持 S·rho (2D 约定) 回退。AB+AA 两处。
**验证 (CPU 重跑 45000 步)**: 终态物种总质量 = 初始的 **120.7%** (亏损消除;
syngas 4.46e-5 kg 正确持有挥发物, 修复前仅 3.8e-6)。char_mf 0.145 vs ax
0.136 (+6%) — char 与 ax 互验保持。

**残余 +21% 质量虚增**: 修复后闭炉失控段仍有 +21% 过量 (终态 total/m0=1.207,
syngas 4.46e-5 > 初始 wood 4.2e-5) — 来源为边界零梯度 pin 在梯度存在时的
"吸附" (边界=邻格值, 对-和改变); 属 LBM 零梯度 BC 的固有非守恒, 量级远小于
原 -77% 亏损。2D 的气体相核算 (ρ·S) 亦不守恒 (终态 7× 虚增); ax 守恒
(99.2%) — 跨格式物种场守恒差异已大幅收窄, 残余边界效应留作后续。

## 5. 结论

1. **正确性修复 (15 项, 见 §3/§4.5)**: 发现并修复了三个格式的 15 个数值/物理/
   集成缺陷 — 包括 2D/3D 温度扩散系数被静默忽略 (热扩散 3~90 倍偏差)、ax 物种
   输运指数爆炸、ax TS 固相热泄漏、ax 质量分数无界、ax tLattice 冻结、3D 消耗
   无上限、3D 闭炉质量源射流失稳 (VELOCITY_LIMIT)、3D 闭盒质量膨胀 + T 无上限
   (drho 上限 + T 钳制)、3D 非 FIX 核算单位 + 反应物浓度约定 (use_raw_S)、
   **3D 壁面标量 BC 质量汇 (77% 亏损根因, §4.5)**、**ax 辐射支持
   (proxy radiation_surface/emissivity + TS_isRadiation, §6)**、
   **runner 3D SLBM init 守卫** 等。全部有回归测试/重跑锁定。
2. **2D/2D_ax/3D 差异**: 加热段 (0-15 s) 三格式一致 (边界拓扑导致的 3D 略快属物理);
   反应段差异来自几何 (圆柱 vs 球 S/V) 与流动响应 (2D 挥发物外流 vs ax/3D 滞留);
   **修复后 3D 与 ax 同为闭炉球体, 反应段/终态互验一致** (见 §4.2)。
3. **验证意义**: ax 修复后与 2D 传导一致、与 3D 反应段互验一致; **3D 气体相
   77% 亏损根因 (壁面 BC 质量汇) 已修复** (残余 +21% 边界吸附效应, §4.5);
   **ax 辐射补齐后 Park 开炉基准三格式全开辐射** (§6); AA+化学受 Taichi 1.7.4
   限制 (SLBM 路径为替代验证, §7)。

## 6. Park 2010 开炉+辐射基准 ( 补充)

由闭炉对比派生 `configs/park_open_{2d,ax,3d}.yaml`: 16 mm 域, R=3 mm 颗粒,
**开炉** (入口 0.01 LU + 出口 outlet_pressure, 壁面 879 K), **辐射** mean_temp
Tambient=879 K (2D/3D; ax 的 TS 代理无 radiation_surface, 暂以 879K 热气流传导
加热), DT=1e-3, 45000 步 = 45 s。参考数据: `data/reference/park2010_yields.csv`
(Fig10/12 数字化, 879 K: char 0.17 / tar 0.35 / gas 0.48)。驱动/分析:
`scripts/compare_pyrolysis_2d_ax_3d.py --config ...` + `scripts/analyze_park_open.py`。

| 格式 | conv | char_mf | tar_mf | gas_mf | TS_c | Δchar | Δtar | Δgas |
|---|---|---|---|---|---|---|---|---|
| 2d | 0.668 | 0.009 | 0.011 | 0.008 | 684 K | −0.161 | −0.339 | −0.472 |
| ax (辐射) | 1.000 | 0.126 | 0.000 | 0.277 | 802 K | −0.044 | −0.350 | −0.203 |
| 3d | 1.000 | 0.131 | 0.000 | 0.001 | 878 K | −0.039 | −0.350 | −0.479 |
| Park 879K | — | 0.170 | 0.350 | 0.480 | — | — | — | — |

**结论**:
1. **开炉消除失控**: 三格式 conv 0.67-1.0, TS_c ≤ 929 K (< 1300 上限), 无闭炉
   式 runaway — 开炉/辐射工况 (Park 式) 行为物理合理。
2. **球格式与 Park char 同量级**: ax (辐射) 0.126 / 3D 0.131 vs Park 0.170 —
   **两球格式互验一致 (差 <4%)**, 均达满转化并冷却回炉温 (ax 802 K / 3D 878 K ≈ 879 K)。
   ax 辐射修复 (proxy radiation_surface/emissivity + TS_isRadiation) 后
   TS_c 802 K (无辐射 703 K), 加热/转化明显加速。
3. **tar/gas 出口通量核算 ( 补)**: 挥发物经出口 (outlet_pressure) 逸散,
   盒内 Σraw 只计剩余气体。已在三个开炉配置加 `outlet_flux` 采样
   (3D 用 `tar.raw_S`/`syngas.raw_S` — 免 rho 加权, raw_S 即 kg/m³; 2D/ax 用
   `tar.S` — rho 加权, S·rho=phi), `compare` 脚本接线 `execute_sampling`
   (每步调用, interval 内部判定 — 不能只在 diag 点调, tLattice 从 1 计数
   会错位), 结束读采样 CSV 累计值入 `final.json["escaped_masses_kg"]`;
   `analyze_park_open.py` 将逃逸并入 tar/gas 产率 (tar_mf = (盒内+逃逸)/m0)。
   ax 专用路径: 出口在 z 面 (j=nz-1)、轴向速度 v[...,1]、2πr 环权重
   (Σ ρ·S·v_z·2πr·dx²/dt) — 通用 `face_flux` 内核的 3D 索引对 ax 会越界,
   强制走 `_face_flux_manual` ax 分支。
4. 局限: 颗粒 R=3mm/45s vs Park 26mm/数千秒 — 绝对产率不可直接比。

### 6.1 R6 校准跨格式一致性与 3D 失稳修复 ( 追加)

上表 数据用 paper R6 (4.28e6)。 的 R6 校准 (×0.05 → 2.14e5,
`park_open_calibration.md`) 只在 **ax** 上扫描, 却写入了三个
`park_open_{2d,ax,3d}.yaml` — 校准后的 3D 从未验证, 且 **在 t≈30s 全转化时刻
失稳** (rho_mean→−0.575, v_max 撞限幅, char→1.48 kg)。根因: 共享
`common/_reaction_base.py` 的 drho 只对正侧封顶, 负侧 (R5 tar→char 气相消耗)
不受限 → 慢 R6 下挥发物积累 → 负 drho 抽取气相密度 → 崩塌。**修复**: 对称
±drho_cap (3D ±1e-4, 2D ±1e30 no-op)。修复后校准 3D 45s 流场稳定
(conv 1.0, TS_c 887K, u_max 0.0153, 无 NaN/限幅); paper R6 3D 复跑无回归
(char 0.136, TS 878K)。

**物种场膨胀 → 已修复 **: 修复后校准 3D 物种场总质量曾膨胀 ~5×
(syngas 主导)。根因是零梯度物种 BC 的振幅 snapping (`_bchandler_scalar.py`
`total_target = raw_S[邻格]` 把壁面格补足到内格值, §4.5 残留 +21% 被慢 R6
放大)。修复: 振幅保持边界格**自身** raw_S (无通量; 只镜像分数 S_bdy=S_nbr)。
AB+AA 两处。验证: **校准 3D 45s total/m0 = 1.000** (char 0.327 / tar 0.095 /
syngas 0.577 / conv 1.0 / TS_c 881K); paper 3D total/m0 = 1.000 (char 0.1384
/ TS 878K, 无产率回归); ax/2D 守恒。三格式最终 (`output_crossfmt_v7`):

| 格式 | conv | char_mf | tar_mf | gas_mf | TS_c | 物种质量/m0 |
|------|------|---------|--------|--------|------|------------|
| 2d | 0.667 | 0.010 | 0.460 | 0.090 | 684K | 守恒 |
| ax | 1.000 | 0.262 | 0.281 | 0.444 | 811K | 守恒 |
| 3d | 1.000 | 0.327 | 0.095 | 0.577 | 881K | 守恒 |
| Park 879K | — | 0.170 | 0.350 | 0.480 | — | — |

残余: ax vs 3D char (0.262 vs 0.327) 与 TS (811 vs 881K) 差异为 ax 绝热包裹
温度场 (§3.1), 非质量守恒问题。详见 `park_open_calibration.md`
§3.1-3.3。

## 7. AA/SLBM 化学路径状态 (: AA 与 SLBM 均已解决)

- **3D AA+chemistry — 已解决 **: 根因有二, 均已修复:
  1. **巨型融合内核 LLVM codegen 挂起** (`step_aa_kernel` 把 D3Q19 流动 + D3Q7
     标量 + 全化学 update_dS 内联为一个 ~500 行内核, Taichi 1.7.4 LLVM 编译挂起,
     CPU/GPU 皆然; 此前误记为 "IR-verifier 限制")。修复: **内核拆分** —
     `step_aa_flow_kernel` / `step_aa_scalar_kernel` / `boundary_condition_aa`
     (各操作不相交数组, 单缓冲 even-odd 语义完全等价)。拆分后 AA 内核逐个编译,
     全程可跑 (CPU 45k 步)。
  2. **AA `macro_at` FIX 物种上界钳制错误** — `min(S+dS, max(rho,1.0))` 用
     **流体密度** rho (~1) 当固相密度上限, 把 wood 400 kg/m³ 一步钳到 1 →
     首步转化率 99.75%。修复: FIX 只钳下限 0 + 消耗上限按存量 (镜像 AB-BGK);
     MRT 路径同病同治。修复后 wood 保持 400, 转化正常 (0.1s 时 conv=0 正确)。
- **3D SLBM+chemistry — 已解决（续）**: runner 的 `init_slbm()` 守卫
  (`hasattr`) 先行修复; 化学缺口共三处, 均已修复:
  1. **非 FIX dS 从未施加** (根因): `_slbm_macro_chemistry` 只给 FIX 物种加
     dS, 非 FIX (tar/gas) 以 use_dS=False 碰撞 → 化学总量不守恒、wood 恒定
     不转化。修复: 该处新增 dS 注入 —
     `G_comp[q][i] += equilibrium_cs4(q, dS_local, u, w7, e7)` (g_comp 同步),
     与 FIX 消耗上限一致钳制。
  2. **标量双碰撞**: `_step_bgk_kernel`/`_step_mrt_kernel` 内仍调用
     `_aa_tf_point/_aa_ts_point/_aa_chemistry_point`, 与 `step()` 后的
     `slbm_macro_recovery` (→ `_slbm_scalar_collide_stream` + `_slbm_source_step`)
     对同一标量场双重碰撞/流送 → TS 冻结、梯度倒置。修复: 流内核移除全部
     `_aa_*_point` 调用 (标量统一由 macro 路径处理; 流动限幅保留)。
  3. **TS 固相约束**: `_slbm_scalar_collide_stream` 对固相格无条件写入流体格
     → 表面 TS 漏入流体 (TS_c 505 > TS_s 374)。修复: `vel_zero` 分支加固相
     反弹 — `if solid[ip]>0: G_comp[q][ip]=g_collided[q]` (留原位) `else:
     G_comp[LR[q]][i]=g_collided[q]` (反弹回 LR 槽)。
  - **tLattice 双计数 (3D SLBM 特有)**: `SlbmSolver3D.step()` 与
    `LBM3D.step()` 共同路径各 `tLattice += 1` → 45k 步显示 90000 LU
    (t=90 s, 物理 45 s)。修复: 移除 `_slbm.py` 内的自增 (LBM2D/LBM_ax SLBM
    只在各自 SLBM 内核内自增, 无双计数; 3D 为唯一违例)。修复后 tLattice
    与步数 1:1, t 即物理时间。tLattice 仅用于导出/断点/稳态步数, 不影响物理。
- **结论**: 3D AA+化学与 SLBM+化学现均可运行 (CPU 路径稳定; GPU JIT 仍有
  偶发 LLVM 崩溃, 属环境性问题)。**AA 全案例验证 (CPU 45k 步)**: conv 1.0,
  char_mf 0.112, TS_c 925 K — 与 AB (char 0.145, TS_c 875 K) 定性一致 (同为
  闭炉失控至 100% 转化) 但定量偏热 ~50 K (失控段二次反应更强 → char 少 23%,
  syngas 多 14%) — 属 AA 单缓冲标量流送的已知偏差在失控段的放大 (CONTRIBUTING.md
  "AA NEE Timing Limitation"), 非拆分引入 (AB 路径未改)。
  **SLBM 全案例验证 (CPU 45k 步, 修复后)**: conv 0.9414 (尚未 100% 转化),
  char_mf 0.044, TS_c 728.7 K / TS_s 737.8 K (梯度正常, 表面 > 中心), 与
  AB 定性一致 (闭炉加热 + 挥发物积累) — SLBM 加热/转化稍慢于 AB (SLBM 简化
  重构的扩散/流送偏差), 转化未满为同一机制: 蒸汽积累段二次反应尚未跑完。
  修复前 wood 恒定 0 转化、TS 梯度倒置; 修复后三处探针 (TS x-line 梯度、
  TF 传导、质量序列) 均正常。

## 复现

```bash
# 闭炉对比 (单格式 / 全跑, 每个格式独立进程)
python scripts/compare_pyrolysis_2d_ax_3d.py --format 2d --steps 45000
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --steps 45000
python scripts/compare_pyrolysis_2d_ax_3d.py --format 3d --steps 45000
python scripts/compare_pyrolysis_2d_ax_3d.py --all --steps 45000
python scripts/analyze_pyrolysis_compare.py output_cfg_compare

# Park 2010 开炉+辐射基准 (§6) — 先生成配置 (已提交, 可跳过)
python scripts/gen_park_open_configs.py
python scripts/compare_pyrolysis_2d_ax_3d.py --format 2d --config configs/park_open_2d.yaml --steps 45000 --out output_park
python scripts/compare_pyrolysis_2d_ax_3d.py --format ax --config configs/park_open_ax.yaml --steps 45000 --out output_park
python scripts/compare_pyrolysis_2d_ax_3d.py --format 3d --config configs/park_open_3d.yaml --steps 45000 --out output_park
python scripts/analyze_park_open.py output_park
```
输出: `output_cfg_compare/{2d,ax,3d}_timeseries.csv` 与 `*_final.json`;
`output_park/{2d,ax,3d}_timeseries.csv`、`*_final.json`、`park_compare.csv`。
