# `thermalPropertiesFluid.thermalDiff: Prandtl` —— 100× 单步成本的实测与机制

**Role**：记录一个"物理正确但性能不可用"的枚举臂，供后续决定是否改造子步簿。
**范围**：ax / AB / BGK。读数绑 工作树（HEAD `e386fba8`）。

## 1 现象

`ax_baseline_u01` 族第一次生成时把 `thermalPropertiesFluid.thermalDiff` 从继承的
`derived` 换成了 `Prandtl`（`Pr = 0.694`，另见 `books.md` §5 的 α 对照）。六条腿
12:45:40 并行起跑，20 分钟后：

- `runs/sampling_ax_T*_baseline_u01/*.csv` 只有 t=0 附近 3 行；
- `runs/ckpt_ax_T879_baseline_u01/` 只有 `step_0000000.npz`（mtime 12:46:16）；
- 6 个 python 各烧 CPU ≈131 s、GPU 94 %。

即：在算，但慢到 20 分钟走不出 5 s 物理时间。

## 2 二分

`_tmp_leg_speed.py`（`run_case(cfg, mode="verify", steps=N)` 计时，探针本身有 ~16×
常数开销，只用于比相对值）：

| 变体 | 温度 | 改动 | 100 步墙钟 |
|---|---|---|---|
| `v_derived` | 879 K | `thermalDiff: derived` + `D = 1.0689e-4` | **16.5 s** |
| `v_d1e5` | 879 K | `thermalDiff: Prandtl` + `D = 1e-5` | **104.6 s** |

结论：慢的是 `Prandtl` 臂（~6.3×，配合真实步数放大到 ~100×/腿），与物种扩散系数无关。

## 3 机制

`src/LBM/LBM_ax/_step_sources.py:717-725` 的 PRANDTL 分支给出

```
D = visco / (rho * TF_Pr)      # 每格、每步随局部温度变
```

而 `src/LBM/LBM_ax/_core.py:1420-1434` 的标量径向子步覆盖是 **memoised** 的：它假定
扩散系数是"加载期常量"，只在初始化时算一次 `d_lu` 来定子步数。温度相关的 α 让这个
前提失效 ⇒ 无法界定 `d_lu` ⇒ 退回每步 host 侧重算/重建，单步成本抬到 ~100 倍。

这是 那次性能 pass 引入 memo 时就注定的：memo 只对常数扩散率成立。

## 4 裁决

**baseline 族保留继承的 `derived`**，不换 Prandtl。理由：物理上没有损失。

| T | α_ours（derived） | α_OF（Eucken, α=κ/Cp） | 相对差 |
|---|---|---|---|
| 736 K | 1.1521e-4 m²/s | 1.1440e-4 m²/s | +0.7 % |
| 879 K | 1.4976e-4 m²/s | 1.5360e-4 m²/s | −2.5 % |

`derived` 已经在 OF 的 α 的 2.5 % 内，而 Prandtl 臂只把"物理口径"说得更直白，不改变
量级。因此 Prandtl 的成本记为**性能缺陷**，不是建模选择（R55：文档不得把缺陷说成选择）。

## 5 退役条件

若将来要让 Prandtl 可用，需要下列之一：

1. 子步覆盖改为"按当前温度场重算 `d_lu`"并 batch（把 host 往返摊到多步），实测目标
   `≤ 2× derived`；
2. 或把 α 的**温度依赖**换成"每温度档一次的常数 α"（即 `derived` 的等价形式，已在用）；
3. 或给标量方程加一步预估-校正，使 α 在子步内可视作常数。

在此之前，任何算例写 `thermalDiff: Prandtl` 都会得到正确但极慢的解——`--check-config`
不拦（它是合法枚举），本文件是唯一警示点。
