# 全量测试 + 理论对比报告 (/15)

> 目的：在 `ibm` 分支执行全量测试（含 slow/JIT），并将关键物理量
> 与解析解 / 文献参考值对比。执行：`scripts/run_tests_serialized.py
> --pytest-args="--override-ini addopts="`（每模块独立子进程、严格串行，
> 规避 Windows Taichi LLVM JIT 偶发 0xC0000005/`IMAGE_REL_AMD64_ADDR32NB` 崩溃）。

---

## 1. 全量测试结果（pytest 709 用例 / 72 模块）

| 指标 | 数值 |
|------|------|
| 收集用例 | 709（561 默认 + 148 slow → 本次跑全量） |
| 模块 PASS | **59** |
| 模块 FAIL | **4**（8 个用例，全部为**既有失败**，见 §1.1） |
| 模块 SKIP | 9（`__main__`-only 分析脚本，pytest 零用例——已单独手动运行，见 §3/§4） |

### 1.1 失败模块 × 既有性判定（对照基线 `a3f48b3`，worktree 复跑）

| 模块 | 失败用例 | 基线同样失败? | 根因 |
|------|----------|:---:|------|
| `test_export_snapshot` | test_2d_snapshot_enabled | 环境崩溃（独立进程重跑 **4 passed**） | Windows LLVM JIT 偶发 0xC0000005 |
| `test_scalar_boundary_cross_format` | LBM2D AB/AA + LBM_ax AA 传导剖面、cross-format 一致性（4 用例） | ✅ 基线一致 | 测试 D_lu=0.0003 < ω-cap 地板 0.00427 → 有效扩散率被抬高，剖面未达线性稳态（R²≈0.56–0.98）；测试参数需更新 |
| `test_pure_diffusion` | MRT SPLIT 2000 步、BGK SPLIT 10k（2 用例） | ✅ 基线一致 | 同扩散-cap 族（D_lu=0.0003 触发 cap） |
| `test_lbm2d_chemistry` | mass_kinetics_tar_zero_d_reference、park_879k_char_within_range（2 用例） | ✅ 基线一致 | Park 标定阈值/动力学单位参考与当前标定状态不匹配（docs/PLAN §2.2 记录 Park 标定进行中） |

**结论：本轮（R12 拆分、P1‴ 命名、update_dS z-wall 修复等）对全量测试零回归。**
8 个失败全部为基线既有项（worktree `a3f48b3` 逐项复跑确认）。

### 1.2 全量测试捕获并已修复的真实回归（本轮）
`_init_fluid_scalar_g/_init_ts_g` 调用点硬编码 `sync_ab=True` → AA/ET 流模式
`G_comp` 未分配 → `AttributeError`（`validate_physics` test_thermal 触发）。
修复后 15 项物理检查从崩溃转为跑通（§2），提交 `6b84bc3`。

## 2. 物理场 vs 解析解（validate_physics.py，15 项）

| 模式 | flow_shape RMSE (norm) | u_max | mass drho/ρ0 | thermal RMSE | 判定 |
|------|------------------------|-------|--------------|--------------|------|
| AB+BGK | 1.888e-3 (0.0953) | 0.02868 | 0 | 0.5007（非单调） | FAIL(thermal) |
| AA+BGK | 1.888e-3 (0.0953) | 0.02867 | 0 | 0.0373 | WARN |
| AB+MRT | 1.888e-3 (0.0953) | 0.02867 | 1.33e-3 | 0.0492 | WARN |
| AA+MRT | 1.889e-3 (0.0953) | 0.02869 | 2.03e-2 | 0.0184 | WARN |
| SLBM+BGK | 2.200e-3 (0.0966) | 0.03300 | 0 | 0.0531 | FAIL(thermal) |

- **FATAL=0**；FAIL=2/WARN=4/INFO=9 与改动前基线**逐项一致**（既有）。
- flow_shape：全部格式抛物线 RMSE≈1.9–2.2e-3（u_max 的 ~2%）；周期域质量守恒 BGK 精确为 0。
- thermal FAIL 根因（既有）：test_thermal 默认 D_lu=3e-5 触发 ω-cap → 2000 步远未稳态（扩散时间尺度 ~9.4e4 步）。

## 3. 独立验证矩阵（pytest 不收集的 `__main__`-only 脚本，已手动全跑）

| 验证 | 结果 | 理论对比 |
|------|------|----------|
| **复杂几何 × 稀疏矩阵**（36 组合：2D/3D/Ax × SPLIT/AA/SLBM × BGK/MRT × dense/sparse） | **36/36 PASS**（2D 12/12、Ax 12/12、3D 11/12+1 瞬态 JIT 崩溃独立重跑 PASS） | 全部 rho_mean∈[1.0,1.03]、vmax≤0.21；sparse≡dense 逐对一致 |
| **IBM 烟雾**（静止标记诱导无滑移） | PASS | 标记处 u→0，Max|f_ibm|=0.024 |
| **IBM Stokes 沉降** | PASS | **阻力/浮力比 −0.9993（理论 −1.0）**，终速收敛 |
| **IBM 圆柱绕流** Re=20（12.5% 阻塞） | PASS | **CD=3.351（目标 2.5–4.0）**，滑移比 0.059 |
| **轴对称 Poiseuille**（NR=40, ν=0.2, 50000 步） | PASS（剖面精确） | U_max=0.0449（解析 0.0400，**+12.2% 既有已知**）；R_eff=40.59；ν_eff=0.1835（−8.3%）；抛物线残差 4.8e-11；SPLIT≡SLBM |
| benchmark 套件（7 配置） | 7/7 OK | 配置级验证通过 |
| `tests/correctness/run_test.py` | N/A | 需要平台特定二进制（Windows 缺失）——非求解器问题 |

## 4. 理论校验类 pytest 测试（全量套件内 PASS）

| 测试 | 理论基准 | 结果 |
|------|----------|------|
| `test_validation_poiseuille_2d` | 解析抛物线 u/u_max=1−(2y/H)² | ✅ PASS（R²>0.999，壁面 u<1e-4） |
| `test_validation_poiseuille_3d` | 解析抛物线 u_max=FX·H²/(8ν) | ✅ PASS（R²>0.99） |
| `test_lbm2d_poiseuille` | 解析 u_max / 壁面零速 | ✅ PASS |
| `test_lid_driven_cavity` | Ghia et al. (1982) Re=100 | ✅ PASS（涡结构匹配） |
| `test_diffusion_accuracy` | 解析扩散剖面 | ✅ PASS（R²>0.99） |
| `test_streaming_mrt_convergence` | 抛物线（2D/3D/Ax × BGK/MRT） | ✅ PASS（R²>0.99，u_wall<1e-3） |
| `test_mrt_*_matrices` / `test_mrt_split_poiseuille` / `test_mrt_split_stability` | MRT 矩阵与稳定性 | ✅ PASS |
| `test_slbm3d` / `test_lbm2d_slbm(_flow)` / `test_lbm2d_et` / `test_lbm2d_bouzidi_aa` / `test_lbm2d_nebb_aa` / `test_lbm2d_regularized_aa` | 各流模式/BC 稳定性 | ✅ PASS |
| `test_3d_zwall_chemistry_boundary` | z-壁面反应源归零（本轮新增） | ✅ PASS |
| core/misc 全模块（协议、checkpoint、采样、配置、夹具、预检等） | — | ✅ 全部 PASS |

## 5. 结论

1. **全量测试 59/72 模块 PASS**；4 个失败模块（8 用例）经基线 worktree 逐项
   复跑确认**全部为既有失败**（扩散-cap 测试参数、Park 标定阈值、Windows JIT
   瞬态崩溃）——本轮所有改动零回归。
2. **理论对比**：Poiseuille（2D/3D）R²>0.99、MRT 收敛 R²>0.99、腔体涡与 Ghia
   一致、扩散 R²>0.99、稀疏矩阵 36/36、IBM Stokes 阻力比 −0.9993、圆柱 CD 在
   文献区间——数值与解析/文献参考一致。
3. **已知偏差（既有，非本轮引入； 已修复）**：轴对称 U_max +12%
   （ν_eff −8.3%，剖面形状精确）——经严格推导为强制 Guo 力方案梯形离散的
   普遍特性（ν_eff=τ/6=0.5ν+1/12），已通过 `_visc_compensation=True`（τ=6ν/ρ）
   修复（ν_eff=ν，+0.05%）。详见 §6。validate_physics thermal 未收敛（脚本 D
   参数）；AA MRT 质量漂移 2e-2；扩散-cap 族测试参数待更新。

## 6. 轴对称 Poiseuille U_max +12% 根因研究（ 追加， 修正）

对"轴对称 U_max +12%（ν_eff −8.3%）"做了系统性根因研究。

### 6.1 中间结论（，已被 §6.2 修正）

早期判定为"系统性 O(1/nr) 的 r-ratio 流送有效黏度偏差"（非离散误差、非 bug）：

| 实验 | 结果 | 早期结论 |
|------|------|----------|
| 网格收敛（40→160） | U_max 偏差 +12.2%→+9.7%，p→0.09（几乎不收敛） | 系统性 ν_eff 偏差 |
| 轴心格速度 = 全场 U_max | 整个剖面一致缩放（形状精确 L2 3.3e-5） | r-ratio 改变了轴向有效黏度 |
| 力线性（F 减半 → U_max 精确减半） | 线性响应 | 无非线性污染 |
| BGK vs MRT 对照 | nu_eff 0.1835 / 0.1838 几乎相同 | 偏差在共享的 r-ratio 流送层 |
| R 约定扫描（39.5/40/40.5） | 无一种使 ν_eff=0.2 | 非简单 R 定义问题 |

早期根因假设：ax 的 H=r·f 流送在径向层之间的动量交换非对称（"r-ratio 径向
扩散不对称"）使有效黏度偏低 O(1/nr)。

### 6.2 严格推导修正（，取代 §6.1 假设）

通过**实验与理论交替**严格导出（见 `ax_nu_eff_strict_derivation.md`），
早期"r-ratio 流送非对称"假设**不成立**。真正机制：

**ν_eff = c_s²/(2ω) = τ/6 = 0.5ν + 1/12**，来自**强制流 Guo 力方案的梯形
（Crank-Nicolson）时间离散**——是标准 LBM 力方案的普遍特性（2D 同样存在），
**非 ax/r-ratio/圆柱坐标伪影**。

关键判别实验：
- **无外力粘性衰减**（J0 模式）：ν_eff ∝ ν → 流送/碰撞/平衡态本征干净（f-BGK）
- **强制流曲率**：ν_eff = F/(4B) = τ/6，4 个 ν 值 4 位有效数字吻合
- **直接平衡** ν·Lap(u)/F：ν/ν_eff 3 位有效数字吻合（无拟合）
- **1D 精确稳态求解器**：复现 τ/6
- **机制分解**：force weight=1.0 → ν_eff=ν/2；加上 (1−ω/2) 梯形权重 → +1/12 → τ/6

推导链（详见 `scripts/derive_exact_steady.py`）：
```
稳态动量平衡：∂_r Π_zr + (1/2)∂_r²(Σ e_z e_r² f) = (1-ω/2) F_z
Π_zr = -c_s² τ w'（粘性通量），(1/2)∂_r²(...) = (1/6) w''
⇒ -c_s² τ w'' + (1/6)w'' = (1-ω/2) F_z
⇒ ν_eff = (c_s² τ - 1/6)/(2(1-ω/2)) = (2τ-1)/(12(1-ω/2)) = τ/6
⇒ ν_eff = (3ν+1/2)/6 = 0.5ν + 1/12
```
逐步数值验证匹配 0.9994–1.0000。

### 6.3 修复（，已提交 f27334b）

`_visc_compensation=True`（默认开启）：碰撞用补偿松弛 τ = 6·ν/ρ（反转
ν_eff = τ/6）→ **ν_eff = ν 精确（+0.05%）**。残留 U_max +3.29% 是纯几何
有效半径 R_eff = nr + 2/3（用该半径做理论解则 dU = −0.07%）。

ax 全量测试 21/21 通过（，修复 AA 物种内核装饰器后）。

### 6.4 对生物质热解对标的影响

Park 颗粒为 porosity=0.4 多孔区（低 Re 渗流+绕流），非纯 Poiseuille；该
ν_eff 偏差主要影响轴向动量传输。ax vs 3D 的 char 差异（0.262 vs 0.327）
主因仍是温度场绝热包裹（报告 §3.1），非此黏度偏差。**修复后此偏差不再存在。**

### 6.5 历史过程文档

- `ax_symstream_mitigation_a.md` — mitigation A（pure-shift）A/B 测试
- `ax_visc_cyl_correction.md` — 宏观力 ΔF_cyl 过矫正（否定"缺失物理项"）
- `ax_boltzmann_metric_source.md` — 玻尔兹曼层研究（中间过程）
- `ax_nu_eff_strict_derivation.md` — **最终严格推导（权威结论）**
