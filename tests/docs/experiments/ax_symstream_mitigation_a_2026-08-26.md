# ax 流动流送 mitigation A 研究 + 跨格式 Poiseuille 基准 

> 分支: feat/ax-strict-axisym | 目标: 修复已知 ax 轴向 Poiseuille +12% ν_eff 偏差,
> 并与 2D/3D 数值解 + 理论解对标。

> ## ⚠️ 最终权威结论 ( 取代本文中间结论)
>
> 本文记录 mitigation A (pure-shift 对称流送) 的 A/B 测试——**纯位移流送
> 不是修复** (U_max −36% over-damp, 破坏不可压密度), 已确认无效。
> **最终严格推导**见 [`ax_nu_eff_strict_derivation.md`](ax_nu_eff_strict_derivation.md):
> ν_eff = τ/6 = 0.5ν + 1/12 来自强制 Guo 力方案梯形离散 (非 r-ratio 流送),
> 已通过 `_visc_compensation=True` (τ=6ν/ρ) 修复 (ν_eff=ν, +0.05%)。
> `set_symmetric_flow_stream` 保留为研究钩子 (默认 OFF, 无回归)。

## 1. 背景

ax (轴对称) 求解器在轴向 Poiseuille 流有已知的 +12% U_max 偏差 (ν_eff −8.3%,
剖面形状精确 L2≈3e-5)。此前根因研究 (full_suite_theory_comparison.md §6)
判定为: 共享 r-ratio 流送层 (`G_dst = G_src·r_dst/r_src`) 的径向动量交换非对称,
是 O(1/nr) 的轴对称离散化固有特性, 非碰撞/力/平衡态 bug。
**（该早期根因已由 严格推导修正, 见上方权威结论框。）**

## 2. mitigation A 实现 (opt-in, 不破坏默认行为)

新增 `set_symmetric_flow_stream(enabled)` 方法 (LBM_ax/_io.py), 通过 `ti.static`
编译时分派两种流送模式:

- **OFF (默认, r-ratio)**: `G_dst = G_src·r_dst/r_src` — 数学等价于标准笛卡尔
  f-流送 (`f_dst = G_dst/r_dst = G_src/r_src = f_src`), 保持不可压密度。
- **ON (pure shift, mitigation A)**: `G_dst = G_src` — 体积分布的纯笛卡尔位移。

实现通过单一 `_gstream(g_src, r_src, r_dst_idx)` helper 统一 18 个流送点
(7 AB-BGK + 7 AB-MRT + 4 AA even/odd)。默认 OFF, 不影响任何现有行为/回归。

## 3. A/B 测试结果 (NR=40, ν=0.2, F=2e-5, 50000 步)

| 模式 | U_max | U_exp | dU% | ν_eff | dν% | L2 |
|------|-------|-------|-----|-------|-----|-----|
| OFF (r-ratio) | 0.04490 | 0.0400 | **+12.25%** | 0.1835 | −8.26% | 3.0e-5 |
| ON (pure shift) | 0.02551 | 0.0400 | **−36.23%** | 0.3050 | +52.50% | 3.9e-2 |

**关键发现 — pure shift 不是修复, 而是过度阻尼**:
- OFF 复现文献记录的 +12.25% 偏差 (剖面形状精确 L2=3e-5)。
- ON 使 U_max 偏差从 +12% 恶化到 **−36%**, 剖面形状也被破坏 (L2 从 3e-5 到 3.9e-2)。
- 根因: pure shift 捕捉了圆柱 (1/r)·∂/∂r 拉普拉斯项, 但破坏了不可压密度
  (ρ=ΣG/r 径向变化) → 非物理的过阻尼。

**结论**: r-ratio 是不可压流动的正确流送 (等价于标准 f-流送)。+12% 残差需要
Reis-Phillips 粘性圆柱修正力 ΔF_cyl_z = +μ·(1/r)·∂u_z/∂r (研究级源项, 需校准
系数因为轴/壁几何已提供 ~88% 的圆柱效应), 不能通过流送模式切换修复。

## 4. 跨格式 Poiseuille 基准 (scripts/crossfmt_poiseuille_benchmark.py)

| 格式 | shape R² | U_max | dU% | ν_eff | dν% |
|------|---------|-------|-----|-------|-----|
| 2D plane (channel) | **1.00000** | — | — | — | — |
| 3D plane (channel) | **0.99999** | — | — | — | — |
| ax pipe (r-ratio) | 0.99811 | 0.04490 | +12.25% | 0.1835 | −8.26% |
| ax pipe (pure-shift) | 0.97167 | 0.02551 | −36.23% | 0.3050 | +52.50% |

- **2D/3D plane 是精确参考** (R²=1.0, 抛物线形状), 已被
  test_validation_poiseuille_2d/3d.py 验证幅度 (R²>0.999)。
- **ax pipe r-ratio** 剖面形状精确 (R²=0.998), 幅度有已知 +12% 偏差。
- **ax pipe pure-shift** 形状和幅度都恶化, 印证 r-ratio 是正确的不可压流送。
- 2D/3D 与 ax 的力约定不同 (物理 vs 格子), 故跨格式只比形状 R² (幅度已由
  各自 pytest 验证)。

## 5. pytest 理论基准 (tests/axisym/test_ax_poiseuille_theory.py, slow)

新增 3 个 `slow` 标记的 pytest 用例, 对标 Hagen-Poiseuille 理论解:

1. `test_r_ratio_profile_shape_exact`: r-ratio 剖面形状 R²>0.99 (L2<1e-3) —
   确认 r-ratio 恢复正确抛物线形状 (偏差仅幅度)。
2. `test_r_ratio_documented_bias_band`: r-ratio U_max 偏差在文档化的 +8…+16% 带 —
   回归守卫, 偏差漂出此带表示流送/碰撞/BC 层的真实回归。
3. `test_pure_shift_over_damps`: pure-shift U_max 偏差 < −20% — 守卫
   mitigation A 的文档化过度阻尼行为 (确保 flag 可编译且行为稳定)。

## 6. 回归验证

- `tests/axisym/test_ax_interface.py` + `test_smoke_ax_drho.py`: **2 passed**
  (flag 默认 OFF, 无回归)。
- `tests/axisym/test_ax_config_path.py`: 5/6 passed, 1 既有失败
  (`test_tlattice_advances_ab_and_aa` — Taichi 1.7.4 AST-transformer 兼容性问题
  at `_flow.py:2177` `_aa_scalar_species_d2q5`, 在干净 b88362c 基线同样失败,
  非本次引入)。

## 7. 结论

1. **mitigation A (pure shift) 不是修复** — A/B 测试明确否定了该方向。r-ratio 是
   不可压流动的正确流送; +12% 残差是轴对称离散化固有特性, 需粘性圆柱修正力。
2. **跨格式对标达成**: 2D/3D plane R²=1.0 (精确参考), ax pipe R²=0.998 (形状精确),
   差异为已知的 +12% 幅度偏差 (非形状/物理错误)。
3. **理论对标达成**: 新增 3 个 pytest 理论基准, 锁定 ax vs Hagen-Poiseuille 的
   形状精确性 + 已知偏差带 + mitigation A 行为。
4. **后续**: 严格消除 +12% 偏差需 Reis-Phillips 粘性圆柱修正源项 (研究级独立任务,
   超出本次范围)。mitigation A 的 opt-in flag 保留为实验钩子, 默认 OFF 不影响生产。
