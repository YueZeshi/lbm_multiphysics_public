# LBM_ax 双格式验收：独立 plain-f Zhou2008 AB-BGK 研究开关 + Guo2009 默认回归

日期： ｜ 分支：`feat/ax-strict-axisym` ｜ 状态：**完成 —— 双格式验收通过，默认维持 Guo2009**

> **决策落地**（用户 指示）：
> ① 正式默认 = Guo2009；② `set_zhou2008_flow()` = Zhou2008 研究开关；③ 实现**独立
> plain-f Zhou2008 AB-BGK**（非"Guo2009+Zhou 修正"，使双格式对比真正有意义）；
> ④ **废弃** legacy G=r·f + `_zhou_guo_macro` / `_zhou_geometric`（develop @af65a569，
> A/B 负收益）；⑤ 双格式验收全过且结果稳定后，再评估是否改默认。

## 1. 实现

| 项 | 内容 |
|---|---|
| 开关 | `set_zhou2008_flow(enabled)`（`_io.py`）：仅 AB+BGK、单相、与 guo2009 互斥（双向检查） |
| 内核 | `_flow.py` zhou2008 家族：`zhou2008_feq` / `zhou2008_force`（Z08 Eqs.47/51/52/27）/ `zhou2008_guo_df`（梯形注入，margin=1−1/2τ）/ `zhou2008_macro_precompute` / `init_flow_zhou2008` / `step_ab_fluid_zhou2008` / `macro_from_G_zhou2008` |
| 调度 | `_evolution._step_ab`：init/step/macro 三处 zhou 分支；BC 由内核自管（跳过 `apply_flow_BC`，与 guo2009 同） |
| 存储 | **G_comp 存纯 f（无 r 因子）**——宏观 ρ=ΣG、u=ΣeG/ρ，无 /r |
| 物理 | τ=3ν+½（Z08 Eq.40）；几何力 Eq.47 + 矩重构梯度 Eqs.51/52（唯一 FD 项 ∂u_r/∂z）+ 连续性源 Φ=−u_r/r（Eq.27×9）；宏观速度修正 **ρu=Σef+FΔt/2 进平衡态与耦合项**（补偿通道；报告约定 u_report=矩+0.5·ext_f，与 numpy oracle 一致） |
| 边界 | 轴线 mid-link 镜面折叠（k=3→1,6→5,7→8）、halfway BB 壁面（R=nr·dx，与 r_field/物理域一致）、轴向周期——Zhou 论文原生布置 |
| oracle | `tests/axisym/strict/native_zhou2008_axisym.py`（develop 原型 `axisym_poiseuille_numpy.py` 的 (r,z) 序转写） |
| 测试 | `tests/axisym/strict/test_zhou2008_ab_bgk.py`：契约（默认 OFF/互斥/范围）+ 一步 oracle（ν=0.2/0.05，atol 1e-6）+ 静态不变性 + 双格式验收（slow） |

## 2. 双格式验收（repo 案例 nr=40/nz=20/ν=0.2/F=2e-5/50k 步，R=nr·dx）

判据（集成计划 §3 期3）：R²≥0.9999、|umax 误差|≤1%、|ν_eff/ν−1|≤0.5%。

| 格式 | umax 误差 | ν_eff | R² | 质量漂移(f32) | 判定 |
|---|---|---|---|---|---|
| **Zhou2008 AB-BGK**（本次） | **−1.597e-4** | 0.200089（+4.47e-4） | 0.9999999991 | 3.97e-6 | **PASS** |
| **Guo2009 AB-BGK**（默认） | **+9.322e-5** | 0.200092（+4.60e-4） | 0.9999999978 | 3.04e-5 | **PASS** |
| numpy oracle zhou（f64 参考） | +2.687e-4 | 0.200000（六位） | 1.000 | 1.5e-12 | 参考 |
| numpy oracle reis（f64 参考） | +1.887e-3 | 0.199485 | 0.99999 | — | 参考 |

两格式在同一网格、同一物理域（R=nr·dx）、同一驱动力下均达论文级精度且相互一致
（Taichi umax 误差差 2.5e-4，与 f64 oracle 的 zhou 值同量级）——**双格式对比基线建立**。
f32 质量漂移均为舍入积累水平（guo2009 的体积式 /r 记账约为 zhou 的 8 倍；zhou 携带
Zhou 连续性源 Φ=−u_r/r，f64 oracle 为 1.5e-12）。

## 3. 副产品：strict Eq.39 源项变体 = 负收益（已门控，默认 OFF）

工作树中未提交的 Guo2009 严格化改动（源项从存储 g_hat 按 Eq.(43) 反演当前物理 g，
init 用 from_g）被本次验收**实测否定**：

| 状态 | 收敛套件（tau=0.75/1.25） | repo 案例 umax 误差 |
|---|---|---|
| HEAD（Eq.(9) K·geq_force） | 2/2 PASS | **+9.3e-5** |
| 未提交 strict 变体 | **2/2 FAIL**（二阶收敛破坏） | **+41~48% 过冲**（ν_eff≈0.123@repo） |

一步 oracle 测试无法区分两种形式（差异 O(u/r²)，静止初条件下趋零）——**只有长程
验收能判别**。处理：`set_guo2009_strict_source()` 研究开关（默认 OFF=HEAD 已验证
行为），7 个注入点 `ti.static` 门控；变体保留供后续研究。**默认只接受通过全部
验收的形式**（ 决策框架的直接应用）。

顺带修复：`ti.static(if)` 两分支给新标量赋值必须先预声明（`source = 0.0`），
否则 Taichi 编译报 `Name "source" is not defined`（CONTRIBUTING.md 坑表已有，再次踩实验证）。

## 4. 废弃与遗留

- **既有失败（非本次引入，stash 对照证实）**：
  `test_smoke_ax_drho.py::test_all_combos_finite_and_mass_conserving` 在本分支 HEAD
  （528ec9b6）即失败——**BGK/AA 组合 20 步内 v 出现 NaN**（AA 单缓冲已知脆弱性范畴）。
  本次改动对该测试为惰性（flag-off 分支不可达），HEAD/工作树同样失败。
- **废弃（决策记录）**：legacy G=r·f + `_zhou_guo_macro` / `_zhou_geometric`
  （develop @af65a569）。本分支不含这些钩子；develop 侧的物理删除留作后续独立提交
  （其 A/B 报告 `ax_zhou_format_ab.md` 已记录负收益证据）。
- **改默认评估**（后续触发条件）：双格式验收全过（✓ 本次）+ 结果稳定（多案例/多
  τ/细化收敛复验）+ 有明确的物理或工程动机。当前不改动。
- 周向 BC：zhou 内核与 guo2009 同样只实现轴向周期（研究范围声明，setter 拒绝
  AA/MRT/多孔）。

## 5. 复现

```powershell
# 全部 zhou 测试（契约+oracle+静态，~16s）
.venv/Scripts/python.exe -m pytest tests/axisym/strict/test_zhou2008_ab_bgk.py -q
# 双格式验收（slow，~3.5min）
.venv/Scripts/python.exe -m pytest tests/axisym/strict/test_zhou2008_ab_bgk.py -q -m "slow"
# Guo2009 默认回归（门控后恢复全绿）
.venv/Scripts/python.exe -m pytest tests/axisym/strict/test_guo2009_taichi_production.py -q
.venv/Scripts/python.exe -m pytest tests/axisym/strict/test_guo2009_taichi_convergence.py -q -m "slow"
```
