# LBM2D NEE 壁面根因与修复：质量泄漏 / NX 依赖 / x-调制（）

**状态**：**已结题**。`2d_force_momentum_gold.md` §3 的开放项
（Poiseuille 幅值对 NX 单调 + 过峰后 ≈1.1e-7/步 慢下漂）**两个根因全部定位并修复**。
前序：`2d_theory_benchmark.md`、`2d_force_momentum_gold.md`、
`2d_force_weight_derivation.md`。

**判别/探针脚本**（本轮新增/修复）：
- `scripts/experiments/2d_force_nx_drift_probe.py`（NX 扫描 + 长程轨迹 + x-均匀性/ρ 诊断）
- `scripts/experiments/2d_force_leak_discriminate.py`（无壁面 / 壁面模型对照 / x-剖面）
- `scripts/experiments/2d_force_mass_audit.py`（子步级质量审计：stream→macro→NEE→sync）
- `scripts/experiments/2d_force_nee_identity.py`（NEE 写入质量恒等式格点审计）
- `scripts/experiments/2d_vdw_hydrostatic_trace.py`（vdW 静水柱收敛轨迹）
- 迁移到 `set_guo_velocity_shift` 语义：`2d_force_momentum_gold.py`、
  `2d_force_residual_attribution.py`、`force_momentum_gold_crossfmt.py`
  （旧 `set_force_full_weight` 改名后这三个脚本曾 AttributeError，已修复）

---

## 1. 复查：开放项与力方案无关

`guo_shift=True`（教科书完整 Guo， 起默认）下重跑 NX 扫描：
幅值比 0.9658/0.9741/0.9790/0.9842/0.9874/0.9931（NX=4/6/8/12/16/32，16k 步）
——与旧默认（全权重）逐点一致。金判据下教科书式注入精确（斜率/g = 0.99999），
⇒ NX 依赖 + 慢下漂**不是力注入问题**，与力方案正交。

## 2. 根因一（慢下漂）：NEE 壁面的 zeroGradient ρ 宏量踩踏 → 确定性质量泄漏

**判别链**：
- 完全周期 + 力（无壁面）：⟨ρ⟩ 漂移 +6.7e-9/步（本底噪声级，无系统泄漏）；
- 通道 NEE 壁面：−1.2e-7/步（f32 与 f64 相同，线性、确定性）；
- **u_max 慢下漂率 = ⟨ρ̄⟩ 漂移率**（Guo 源项 ∝ ρ_local，稳态幅值 ∝ ρ̄）——
  「慢模」假设被否定，下漂就是质量流失；
- 换壁面模型：NEBB +6.9e-9、REGULARIZED +8.3e-9（本底）——**NEE 壁面专属**。

**机理**：`_FLOW_BC_PRESETS[wall] = (fixedValue v, zeroGradient ρ, …)`。
NEE 壁面路径把 zeroGradient ρ 当宏量分派在**重构之前**执行——
`rho[wall] = rho[nbr]` 先踩掉壁面格自身密度，随后 `_apply_nee_inner` 读
`rho[i,j,k]` 计算 feq_b 时用的是**邻居的密度**。每步壁面行质量被改写为
`ρ_nbr + fneq_mass_n`，壁面行失去自身密度记忆，质量以固定速率系统性流失
（f32/f64 同、方向恒负 ⇒ 线性下漂，非舍入伪影、非固定点弛豫）。

子步级审计（`2d_force_mass_audit.py`）修复前后对照：

| 量 | 修复前 | 修复后 |
|---|---|---|
| Δ质量(stream→macro)/500 步 | +1.7e-3 | ~0（噪声） |
| Δ质量(NEE 后)/500 步 | **−1.75e-3** | **精确 0** |
| ⟨ρ⟩ 长程漂移 | −1.2e-7/步 线性 | +8.7e-9/步（本底） |
| u_max 漂移（140k 步） | −1.14e-7/步 | −5e-11/步 |

## 3. 根因二（NX 依赖 + x-调制）：角落均衡 pass 的 OR 条件

移除 ρ 踩踏后质量守恒，但 NX 依赖与 x-调制仍在。x-剖面显示**时间定常的
驻波**（波长=NX，近壁幅度 ~5e-4，ρ 场 x-均匀）。唯一随 NX 变化的 x-不对称：
角落均衡 pass 的条件 `bc[x] != periodic OR bc[y] != periodic`——对 x-周期
通道，(0,·) 与 (nx−1,·) 缝合列不是几何角落，却被每步 feq 全量重置（丢弃
非平衡剪切），角点扰动密度 ∝ 1/NX，与单调趋势一致。同文件 ET 变体早已用
AND（三处不一致本身即是信号）。

**修复**：AA/AB 两处角落 pass 条件 OR→AND（仅当相邻两面都非周期才是真角落）。

修复后 NX 扫描（16k 步）：

| NX | 4 | 6 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|
| 修复前幅值比 | 0.9658 | 0.9741 | 0.9790 | 0.9842 | 0.9874 | 0.9931 |
| 修复后幅值比 | **0.99524（全部相同）** | | | | | |
| 修复后 x-非均匀度 | 0 | 0 | 8.7e-8 | 8.7e-8 | 8.7e-8 | 4.3e-7 |

## 4. 修复清单（`src/LBM/LBM2D/`）

1. **`_bchandler.py` × 3**（`apply_NEE_flow_face` AA / `apply_NEE_flow_face_AB` /
   `apply_NEE_flow_face_ET`）：密度宏分派加 `and not bc_is_wall` 门控——壁面格
   密度是动力学未知量（反弹质量），不是边界给定值，不得在重构前被踩。
2. **`apply_NEE_flow_face_AB` 壁面分支追加零梯度 ρ 弛豫**（重构之后、动量中性）：
   `diff = ρ_nbr − Σf`，按 `w9` 权重摊回 9 个方向（Σ w e = 0 ⇒ 不改变动量）。
   原因：密度完全自由后，vdW 静水柱 settles 到 u_max ≈ 1.15e-2 的稳态微环流
   （vdW 有效压力单侧差分在壁面行的残差）；零梯度弛豫恢复修复前的收敛行为
   （u_max(20k) = 3.0e-3 < 5e-3，60k 后 ~7.5e-4，ratio ≈ 1.10——与既有文档值
   7.39e-4/1.099 一致）。通道场景 ∂ρ/∂y ≈ 0，该项是 no-op（幅值比 0.99511 →
   0.99524 不变）。稳态 diff → 0 ⇒ 不引入新漂移。ET 壁面分支只重写 3 个方向，
   语义不同，不加。
3. **`_boundary.py` × 2**（`boundary_condition_nee` AB / AA 变体）：角落 pass
   条件 OR→AND。

## 5. 残差定性与二阶外推优化（`set_nee_wall_second_order`，默认关）

- **一阶残差 −0.48% 是 H=24 工作点读数，随加密快速消失**（H=24→48：
  −4.76e-3 → −2.9e-5，NEBB 对照 −0.007% → −0.069%；H=48 三者一致到 ±0.09%，
  该处 ⟨ρ⟩ 压缩性亏差 ~9e-4 开始主导两种壁面模型的共同噪声）。"等效壁面
  位置偏移 δ" 的解释被 H 收敛否证（那应按 1/H 一阶收敛）。
- **机理**：一阶 NEE 壁面把 fneq 从邻居一格复制，壁面剪切带 O(Δx) 偏差；
  Poiseuille 的 fneq 沿壁法向近似线性 ⇒ **Guo 式二阶外推
  `fneq_wall = 2·fneq₁ − fneq₂` 对它近乎精确**（第二格越界/为固体时回退一阶）。
- **实测**（`scripts/experiments/2d_nee_wall_h_convergence.py`，H=24/ν=0.05/
  16k 步）：幅值比 0.99524（一阶）→ **1.00017（二阶）**，NEBB = 1.00007——
  NEE 壁面达到 NEBB 级精度。
- **验收**：vdW 静水柱开关双腿一致（u_max@20k = 2.98e-3 vs 2.99e-3）；
  顶盖腔 12k 步冒烟双腿逐位一致（有限、lid 速度 0.1001 精确）；
  `test_lid_driven_cavity` + `test_eos_vdw` 8/8（默认关路径不变）。
- **默认保持 OFF**：二阶多读一排内部格，翻默认需对生产族（cavity/Zuk/
  pine bed/thin layer/pyrolysis）重跑验收后另行评估；需要 H 较小的体力驱动
  通道幅值精度时显式开启。
- AA 的 0.3-0.7% 壁面偏差家族（CONTRIBUTING.md AA 节）不受本轮影响，仍为架构性已知
  （二阶外推未接 AA/ET 壁面）。
- 顶盖驱动腔（Ghia 1982，NEE 壁面，`2d_cases_benchmark.md` §3 的
  u_min 偏差 5.4%）与圆柱绕流 St 同样在本轮修复前标定——质量泄漏与缝合列
  重置同样作用于它们，**值得用修复后代码重跑复对标**（未做）。
- **vdW 静水柱长程慢弛豫**（层化持续变厚、u_max 60k 后 ~7.5e-4 平台）为既有
  行为，本轮修复恢复到文档基线，未改变。
- AA 的 0.3-0.7% 壁面偏差家族（CONTRIBUTING.md AA 节）不受本轮影响，仍为架构性已知。

## 6. 3D 同构缺陷（本轮只记录，未修——属 LBM3D 审计范围）

`src/LBM/LBM3D/_bchandler.py` 的 `apply_NEE_flow_face_AB` **没有 `bc_is_wall`
参数**：所有面一律先执行密度宏分派（含 zeroGradient ρ 踩踏）再全 19 向重构，
feq_b 同样读到邻居密度——与 2D 根因一同构，3D NEE 壁面预期同样质量泄漏。
`_boundary.py::boundary_condition_nee` 的 8 角落 pass **无周期门控**（无条件
feq 重置，比 2D 的 OR 更重）。修复需 3D 专属验收（金判据 + 通道 + 静水），
单独开任务。

## 7. 复现

```bash
# NX 扫描 + 长程轨迹（修复后：全 NX 同值 0.99524、无漂移、x 精确均匀）
.venv/Scripts/python.exe scripts/experiments/2d_force_nx_drift_probe.py sweep
.venv/Scripts/python.exe scripts/experiments/2d_force_nx_drift_probe.py trace

# 壁面模型对照（NEE/NEBB/REG）+ 无壁面判别 + x-剖面
.venv/Scripts/python.exe scripts/experiments/2d_force_leak_discriminate.py

# H 收敛 + 二阶外推对照（NEE 一阶 / NEE 二阶 / NEBB × H=24/48）
.venv/Scripts/python.exe scripts/experiments/2d_nee_wall_h_convergence.py

# 子步质量审计（f32/f64 各一遍；Δ(NEE) 应精确为 0）
.venv/Scripts/python.exe scripts/experiments/2d_force_mass_audit.py 32
.venv/Scripts/python.exe scripts/experiments/2d_force_mass_audit.py 64

# vdW 静水柱收敛（恢复文档基线：20k u_max 3.0e-3、ratio≈1.10@60k+）
.venv/Scripts/python.exe scripts/experiments/2d_vdw_hydrostatic_trace.py
```
