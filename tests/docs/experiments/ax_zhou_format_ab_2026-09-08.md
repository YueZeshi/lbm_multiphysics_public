# Zhou 2008 格式钩子（_zhou_guo_macro / _zhou_geometric）接入 legacy 路径的 A/B 测量

日期： ｜ 状态：**完成 —— 两个钩子在 legacy 体积式路径上均为负收益，保持默认 OFF**
复现：`PYTHONPATH=src python scripts/experiments/ax_zhou_format_ab.py --steps 20000`
实现：`src/LBM/LBM_ax/_core.py`（两 flag 定义+实测注释）、`_flow.py`（`_zhou_cyl_force`/
`_zhou_dur_dz`/`_geq9_vec` + 8 个内核接线点）；sanity 测试 `tests/axisym/test_ax_zhou_format.py`。

> **目的**：按 批准的计划，将 numpy 原型验证过的 Zhou 2008（PRE 78, 036701）
> 格式（几何力矩重构 + Guo 宏观速度修正）接入 `LBM_ax` legacy 路径，用 A/B 实测定去留。
> 背景与原型依据：`tests/docs/experiments/axisym_numpy_poiseuille.md`。

## 1. 实现内容（全部 `ti.static` 门控，默认 OFF，flags off 与改前逐位一致）

| 钩子 | 内容 | 接线点 |
|---|---|---|
| `_zhou_guo_macro` | Guo 2002 宏观耦合 ρu=Σef+FΔt/2，进 feq+Guo 耦合+报告（取代仅报告版的 `_guo_half_step_momentum`） | AB/AA/AAax × BGK/MRT 碰撞 + `macro_from_G` + `macro_aaax` |
| `_zhou_geometric` | Zhou Eq.47 几何力，径向导数按 Eqs.51/52 从**非平衡矩**重构（无径向 FD），τ 用标准 3ν+½ | 8 个 `F_cyl` 注入点追加 |

注意：与 被否决的 `_visc_cyl_correction`（v 的径向中心差分）不同，本实现导数来自
矩重构（解析恒等式，无 FD 噪声）——是对旧结论的独立检验，而非重跑。

## 2. A/B 结果（Hagen–Poiseuille，nr=40/nz=20/ν=0.2/F=2e-5/20k 步，每 run 独立进程）

| 路径 | 基线（双 flag off） | `_zhou_guo_macro` | `+_zhou_geometric` |
|---|---|---|---|
| AB_BGK | −1.72e-2（R_eff=39.64） | **+68.6%** ✗ | **−12.9%** ✗ |
| AB_MRT | +1.98e-3 | +2.76e-3（≈中性） | **−35.1%** ✗ |
| AA_BGK | **−4.89e-4** | **+71.4%** ✗ | −11.4% ✗ |
| AA_MRT | +1.15e-3 | +1.91e-3（≈中性） | **−35.1%** ✗ |

（误差=抛物线顶点 vs 解析 F·R²/(4ν)，R=40；全部 run 质量守恒、无 NaN；JSON：
`output_axisym_numpy/ax_zhou_format_ab.json`。numpy oracle（plain-f zhou，同参数）为 +2.7e-4。）

## 3. 解读

1. **legacy 基线已经近乎精确**（−4.9e-4 ~ +2.0e-3；AB_BGK 的 −1.7e-2 来自 R_eff=39.64 的
   AB 壁面效应，ν_eff 仍 0.1999）。 的 `_visc_compensation`（τ=6ν/ρ）落地后，
   "Zhou 修正所要治的病"在体积式路径上不存在。
2. **`_zhou_guo_macro` 过冲 +69~71%（BGK）**：plain-f 方案的稳态驱动力带 (1−1/(2τ)) 缺额
   （原型证明），但**体积式 G + r-ratio 的离散平衡不携带该缺额**——修正变成纯多加的
   g/2 量级驱动 → 破坏本已正确的平衡。MRT 路径因 ω=1/τ 的不同耦合近似中性。
3. **`_zhou_geometric` 过修正 −11~−35%**：独立复现 的 α≈0.78 双重计数结论
   （当时是 FD 导数变体 −27%/−60%；本次矩重构变体同号）——r-ratio 流送已携带大部分
   柱坐标黏性几何，显式全力叠加必然过修正。
4. **Zhou 格式的正确归宿是 strict 路线**：`_guo2009_flow` 家族（已在树内）就是
   "plain-f 风格 + 完整 Guo 耦合（含 +FΔt/2 宏观修正，见 `_guo2009_macro_local`）"的
   已验证实现；本 A/B 从反面对此交叉印证。

## 4. 结论与遗留

- 两个钩子**保留在树内但默认 OFF**（仓库负结果钩子惯例），flag 定义处的注释带本次实测数值；
  任何配置**不应**在生产中打开它们。
- flags off 与改前逐位一致：`tests/axisym/test_ax_config_path.py + test_smoke_ax_drho.py`
  对照实验（stash 前后各跑一次）同为 `1 failed, 11 passed`，且失败项
  `test_axisymmetric_h_constant_preserves_weighted_mass` 为**改前即存在的既有失败**。
- 新增 `tests/axisym/test_ax_zhou_format.py`（默认值 + 开启后有限性/质量 sanity，4 passed）。
- 修正 集成计划中的两处判断（见该文档"勘误"节）：
  ①几何对流项/θ 源被体积式 G 形式精确吸收，无需实现；
  ②Guo 宏观修正对体积式路径是负收益，只对 plain-f 模式（guo2009 家族）必要——其已实现。
