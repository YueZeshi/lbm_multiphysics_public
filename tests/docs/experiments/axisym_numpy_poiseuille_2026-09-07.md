# 轴对称 LBM numpy 原型：Hagen–Poiseuille 论文级复现（Reis & Phillips 2007/08 vs Zhou 2008）

日期： ｜ 状态：**完成，双方案达到论文级精度**
配套文档：集成计划见 `tests/docs/experiments/axisym_ax_integration_plan.md`

> **目的**：在触碰 `src/LBM/LBM_ax` 之前，先在纯 numpy（f64、零 Taichi 依赖）中按
> `docs/ref/` 论文原样复现两种轴对称 LBM，验证能达到论文效果，并为 ax 集成提供
> 永续参考实现（oracle）。
>
> **复现命令**：
> ```powershell
> # 单案例（repo 对齐参数）
> .venv/Scripts/python.exe scripts/experiments/axisym_poiseuille_numpy.py --scheme both --case repo
> # 全矩阵（两案例 × 双方案 × 细化 20/40/80 × direct 对照 + 图）
> .venv/Scripts/python.exe scripts/experiments/axisym_poiseuille_battery.py
> .venv/Scripts/python.exe scripts/experiments/axisym_poiseuille_figs.py
> ```
> 输出：`output_axisym_numpy/`（profile_*/convergence_*.csv、case_*.json、
> profiles.png、refinement.png、convergence.png）。

---

## 1. 实现要点（公式逐条对勘自 PDF 高清渲染）

两方案共用 D2Q9、ω=1/(3ν+½)、体力驱动 + 轴向周期、轴线镜面、壁面 halfway bounce-back。
各方案保持论文自身的轴线布置与源项格式：

| 项 | reis（Reis & Phillips PRE 75, 056703 (2007)；数值验证 PRE 77, 026703 (2008)） | zhou（Zhou PRE 78, 036701 (2008)） |
|---|---|---|
| 演化 | `N(x+c,t+1)=N−ω(N−Nᵉ)+S(x,t)`（RP08 Eq.15），S 直接加 | `f(x+e,t+1)=f−(1/τ)(f−fᵉ)+源`（Z08 Eq.5/14） |
| 几何源 | S⁽¹⁾=−wρu_y/y（Eq.17）+ S⁽²⁾ 含非平衡矩 Q_xx/xy/yy、唯一 FD 项 ∂ₓu_y、显式 ω/ν 系数（Eq.18） | θ=−u_r/(9r)（Eq.27）+ F_i/ρ=−u_iu_r/r+(ν/r)∂u_i/∂r−νu_iδ_ir/r²（Eq.47），导数由矩重构（Eqs.51–52），∂u_r/∂x 用中心差分 |
| 力注入 | 直接（S 内嵌 Q 即为梯形补偿，RP07 Eqs.24–27） | Guo 梯形格式（margin=1−1/(2τ)）+ **Guo 宏观速度修正 ρu=Σef+FΔt/2**（进入 feq 与耦合项）；体力并入 F_x（Z08 Eq.56 路线） |
| 轴线 | **节点上**（y=0，洛必达→S=0，RP08 Sec.III）——mid-link 会自激（见 §5） | **mid-link**（Z08 Sec.IV 原文布置，与 ax 的 r_field 一致） |
| 壁面 R | (nr−½)dx | nr·dx |

三方互证：Zhou08 与 Li 2010 (PRE 81) 的 ν(τ) 关系一致（ν=(1/3)(τ−½)）；R&P 的 ν(ω) 同式。
R&P Erratum（PRE 76, 059902E）不在库中——RP08 (2008) 重印的 Eq.(17)(18) 即修正后形式，
本次按 RP08 版本实现，天然规避。

## 2. 基准结果（验收判据：R²≥0.9999、umax 误差≤1%、ν_eff 恢复、双方案一致）

### 2.1 repo 对齐案例（nr=40, nz=20, ν=0.2, g=2e-5, 50k 步；与 `tests/axisym/test_axisym_poiseuille.py` 同参）

| 方案 | umax（拟合顶点） | umax 解析 | 相对误差 | R_eff | ν_eff | R² | 质量相对漂移 |
|---|---|---|---|---|---|---|---|
| reis | 0.0390798554 | 0.0390062500 | **+1.887e-3** | 39.4864 | 0.199485 | 0.9999937773 | 1.5e-12 |
| zhou | 0.0400107500 | 0.0400000000 | **+2.687e-4** | 40.0054 | 0.200000 | 1.0000000000 | 1.5e-12 |

### 2.2 paper 尺度案例（nr=64, nz=64, ν=0.1, umax 目标 0.05，同 RP08 Table I 量级）

| 方案 | umax | 相对误差 | R_eff | ν_eff | R² |
|---|---|---|---|---|---|
| reis | 0.0492134365 | **−1.700e-4** | 63.4922 | 0.099992 | 0.9999992112 |
| zhou | 0.0499538275 | **−9.234e-4** | 64.0025 | 0.100100 | 0.9999999896 |

RP08 报告 256×64 网格中心线误差 ~1e-4（其 Table I，入口 BC+插值壁面）；本原型体力量
format 下同量级（1.7e-4 / 9.2e-4）——**论文效果达成**。

## 3. 网格细化（ν=0.2, g=2e-5）：干净二阶

| nr | reis umax 误差 | zhou umax 误差 |
|---|---|---|
| 20 | +8.010e-3 | +1.075e-3 |
| 40 | +1.887e-3（×4.24） | +2.687e-4（×4.00） |
| 80 | +3.415e-4（×5.52） | −5.971e-5（×4.50） |

zhou 与 O(nr⁻²) 参考线几乎重合（`refinement.png`）；80 格时 zhou R²=0.9999999998。

## 4. 力格式对照与 Guo 修正机制（对 ax 最有价值的发现）

对照实验（纯平面半通道，Guo margin=0.5455，τ=1.1）：

| 注入方式 | 稳态 umax | 解析 |
|---|---|---|
| Guo margin，宏观速度=纯矩 Σef/ρ | 0.043630 = **margin×0.08** | 0.08 |
| 同上 + **ρu=Σef+FΔt/2 全量修正**（进 feq+耦合项） | 0.0799886 | 0.08 ✅ |
| margin=1（直接力） | 0.0799886 | 0.08 ✅ |
| zhou 字面格式（θΔt+e·F/(Ke²) 直接加，稳态） | 精确（−6.3e-6） | 0.04 ✅ |

结论：Guo margin 的补偿必须配合宏观速度 +FΔt/2 才闭环，否则稳态体力被系统性削弱
(1−1/(2τ))（τ=1.1 时 45%）。直接力格式在"稳态+常体力"下恰好精确，但 Zhang 2017
（PRE 95, 043311）证明其在梯度相关源项上导出错误宏观方程——非定常/径向流动场景仍必须
梯形格式。**ax 的全部 8 条注入路径当前都处于"有 margin、无 FΔt/2 修正"状态**
（`__init_.py:69` 文档已承诺该修正但内核未实现）——这是集成计划期 1 的核心条目。

## 5. 调试过程中踩过的坑（对后续实现者的警示）

1. **镜像数组不可跨方案照抄**：ax 的 `spec_r` 是它自家 e9 排序的镜像表；本原型排序下照抄
   会把 k=4 镜到自身，轴线格出现精确 −2/9 的虚假径向速度（u_y = Σe_yf/ρ 直接可读出）。
2. **源项式（R&P 族）在 mid-link 轴线上自激**：1/y·Q 结构 + (1−12ν) 大系数 ×
   镜面填充非平衡矩 → 轴线行 200 步内 1e83 发散。按论文回到 axis-at-node（洛必达 S=0）即稳。
   ——体积式/力源式（Guo09、Zhou08、ax）不受此限，mid-link 是其论文原生布置。
3. **"½(碰撞前+碰撞后)"不是 Zhou 的中点格式**：它把稳态几何力打折 (1−ω/2)。真正的中点格式
   要用流送后目的地状态（隐式）；工程上等价做法是 Guo 梯形格式 + 宏观速度修正（已采用）。
4. 主机 commit 尖峰（并行作业）会以 225KiB 级 `MemoryError` 形式打断长跑——battery 已加重试。

## 6. 结论

- **双方案均达论文级**：全部验收判据通过（最差 umax 误差 0.27%（zhou）/0.19%（reis）
  @repo；paper 案例 9.2e-4/1.7e-4，与 RP08 报告的 1e-4 同量级）；ν_eff 六位恢复（zhou）；
  质量相对漂移 1.5e-12；细化收敛阶为二阶。
- 双方案相互一致（归一化指标差 <2.6e-3），交叉验证了轴对称恢复方程实现的正确性。
- 原型即 oracle：`scripts/experiments/axisym_poiseuille_numpy.py` 的 `run_case` 可供
  ax 集成后的逐行 profile 对比与 pytest 参考值使用（集成计划 §3 期1/期3）。
