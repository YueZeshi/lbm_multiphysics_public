# ax 轴对称求解器：+12% ν_eff 偏差修复 —— 修改与理论推导总览 

> 分支: `feat/ax-strict-axisym` | 本页是 ax 近期修改 + 理论推导的一站式索引。
> 权威推导: [`ax_nu_eff_strict_derivation.md`](ax_nu_eff_strict_derivation.md)

---

## 1. 问题

ax 轴向 Poiseuille 流 U_max 系统性 **+12%**（ν_eff = 0.1835 vs 输入 0.2，剖面
形状精确 L2≈3e-5）。早期文档（`full_suite_theory_comparison.md` §6）
曾误判为"r-ratio 流送径向非对称"， 严格推导修正。

## 2. 修改时间线

| 提交 | 日期 | 内容 | 结论 |
|------|------|------|------|
| `3182bdb` | 08-26 | mitigation A：`set_symmetric_flow_stream`（pure-shift）+ 跨格式基准 + 理论 pytest | pure-shift **不是修复**（−36% over-damp） |
| `b071705` | 08-26 | Reis-Phillips 宏观力 ΔF_cyl（`set_visc_cyl_correction`） | 完整源 **过矫正 −27%** |
| `c0b344f` | 08-26 | 拒绝 magic number（0.22 校准）；+12% 是离散化伪影 | 无干净宏观力方案 |
| `47cea08` | 08-26 | 玻尔兹曼层研究：无外力衰减 ν_eff ∝ ν → **偏差在强制力路径** | 定位问题在强制 Guo 力 |
| `f27334b` | 08-26 | **实现 `_visc_compensation=True`（τ=6ν/ρ 补偿，默认开启）** | ν_eff = ν 精确（+0.05%） |
| `e69b6cf` | 08-27 | 强制曲率 + 直接平衡实验：ν_eff = τ/6 三重验证 | 公式锁定 ν_eff = c_s²/(2ω) |
| `ea4ee9a` | 08-27 | **严格推导 ν_eff = τ/6 = 0.5ν+1/12（逐步数值验证 0.9994-1.0000）** | 机制：强制 Guo 力梯形离散 |
| `3376ae6` | 08-27 | 更新 `_tau`/`set_visc_compensation` docstring 到严格推导 | 文档一致 |
| `7a60c14` | 08-27 | 修复 AA 物种内核装饰器（`_aa_scalar_species_d2q5` 缺 `@ti.func`、`_aa_species_read` 双重 `@ti.func`） | ax 全量测试 21/21 全绿 |

## 3. 理论推导（权威结论）

$$\nu_{eff} = \frac{c_s^2}{2\omega} = \frac{\tau}{6} = \frac{3\nu + 1/2}{6} = \frac{\nu}{2} + \frac{1}{12}$$

**机制**：强制 Guo 力方案（显式碰撞 + (1−ω/2) 梯形力权重 + 未偏移平衡态速度）
的**梯形（Crank-Nicolson）时间离散**。推导链（详见 `scripts/derive_exact_steady.py`）：

```
稳态动量平衡：∂_r Π_zr + (1/2)∂_r²(Σ e_z e_r² f) = (1-ω/2) F_z
Π_zr = -c_s² τ w'，  (1/2)∂_r²(...) = (1/6) w''
⇒ -c_s² τ w'' + (1/6)w'' = (1-ω/2) F_z
⇒ ν_eff = (c_s² τ - 1/6)/(2(1-ω/2)) = (2τ-1)/(12(1-ω/2)) = τ/6
⇒ ν_eff = 0.5ν + 1/12   ✓
```

**关键性质**：
- 是**标准 LBM 力方案的普遍特性**（2D 同样存在，`test_validation_poiseuille_2d` 只验归一化形状、从未验绝对幅度）
- **非** r-ratio 流送 / 圆柱坐标伪影（无外力衰减证明流送/碰撞干净）
- 1/12 = τ/6 − ν/2 = 1/12：纯格点常数（c_s²=1/3 × 梯形因子）

## 4. 修复与当前状态

- **默认修复**：`_visc_compensation=True`（`_tau` 用 τ=6·ν/ρ）→ ν_eff = ν（+0.05%）
- **残留 +3.29% U_max** 是几何有效半径 R_eff = nr + 2/3（用该半径做理论解则 dU = −0.07%，非粘度错误）
- **研究钩子（默认 OFF，被实验否定为修复）**：`set_symmetric_flow_stream`（−36%）、`set_visc_cyl_correction`（−27%）、`_cyl_boltzmann_source`（−60%）
- **验证**：ax 全量测试 21/21 通过（含理论 5 + 物种 8 + 配置 6 + smoke 2）

## 5. 实验脚本清单

| 脚本 | 用途 |
|------|------|
| `derive_ax_viscous_decay.py` / `decay_ratio_discriminator.py` | 无外力衰减：ν_eff ∝ ν（bulk 干净） |
| `forced_curvature_scan.py` | 强制流曲率：ν_eff = τ/6 |
| `direct_balance_check.py` | 无拟合直接平衡 ν·Lap(u)/F |
| `derive_exact_steady.py` | **完整解析推导** |
| `verify_derivation_steps.py` | 每步数值验证（0.9994-1.0000） |
| `mechanism_force_weight_test.py` | (1−ω/2) 机制分解 |
| `ce_rigorous_numeric.py` 等 | 独立 1D 精确稳态求解器 |

## 6. 文档索引

| 文档 | 角色 |
|------|------|
| **`ax_nu_eff_strict_derivation.md`** | **权威严格推导** |
| `full_suite_theory_comparison.md` | 全量测试 + 理论对比（§6 已更新为修正后根因） |
| `ax_boltzmann_metric_source.md` | 中间过程（分布级源项） |
| `ax_symstream_mitigation_a.md` | mitigation A A/B（历史） |
| `ax_visc_cyl_correction.md` | 宏观力研究（历史） |
| `CONTRIBUTING.md` §"LBM_ax 粘度补偿" | 活文档速查 |
