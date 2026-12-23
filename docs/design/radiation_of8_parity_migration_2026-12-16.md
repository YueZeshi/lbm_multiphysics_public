# 面向 OF8 的辐射对齐改造方案（热厚颗粒热解，2026-12-16）

> 状态：**提案，未实现**。本文只给出改造顺序、方程、落点与门；不改动内核行为。
> 前置结论：`docs/audit/radiation_emission_parity_of8_2026-12-16.md`（OF8 border 层收发同系数，`E=0` 不是固相发射开关）。
> 目标算例：Park 热厚颗粒 macro-TGA（736 / 783 / 879 K），先做 ax，再按 R13 扩到 2D/3D。

## 1 现状差距（按对温度的影响排序）

| 项 | 我方现状 | OF8 参考 | 差距性质 |
|---|---|---|---|
| 辐射场 | 无 \(G\)，环境固定黑体 \(T_{\mathrm{amb}}\) | P1 解 \(G\)，Marshak 边界 \(G_w=4\sigma T_w^4\) | 模型形式 |
| 发射系数 | `bandReemission` 布尔：`on` 用 ε，`off` 删 \(T^4\) | `as` / `borderAs` 同时作吸收与发射系数；`es`/`borderEs` 基类默认零 | 系数结构 |
| \(E\) 语义 | 被误读为发射开关 | 气相额外体积源 \(R_u=aG-E\)，W/m³ | 口径 |
| 归一 | \(\sigma(T_{\mathrm{amb}}^4-T^4)\) | \(G=4\sigma T_{\mathrm{amb}}^4\)，两侧乘 4 | 系数基准 |
| 沉积深度 | 1.5 mm 均匀带 / SDF 剖面 | `borderL` 派生的 `surfF`，仅界面邻格（参考 52 格） | 几何 |
| 相分配 | `gasAbsorbedFraction` 写到颗粒外气膜，现有交换不回传固相 | border 吸收在气相边界层但就地与固相换热 | 耦合路径 |
| 总吸收率 | `gain=1-exp(-passes·a_s·λ)` 由 te50 标定 | 由 P1 解出，归档无 \(G\) 可反解 | 标定 |

结论：单纯把 `bandReemission: off` 当作 OF parity 是错的；off 删掉的正是 OF 保留的 \(-4\sigma T_s^4\)。

## 2 改造原则（硬约束）

- R16：新键必须显式校验；未知组合响亮失败，不猜默认。`RADIATION_MODEL.P1_APPROACH=3` 目前是占位，
  实现前选中仍应拒绝；实现后改为真正的 `P1`，不要静默复用旧枚举。
- R10/R11：不得把碰撞/流送物理步拆成多个 kernel；\(G\) 的椭圆求解属于新增场方程，
  需在独立模块中实现并在设计文档中登记与 step kernel 的耦合点，**不改碰撞/流送内核**（参照 R94 的隔离思路）。
- R13：2D/3D/ax 同一角色同一道算术；第一阶段的发射系数必须三格式同步，避免 ax 再出现自己的闭包。
- R18：单文件 ≤ 500 行；R19：σ 等物理常量只从 `src/LBM/util/constant.py` 或配置取。
- 缺省逐位不变：`bandReemission: on` 的算例在 Phase 2 后必须 SHA 一致；用 A/B 门证明，不靠肉眼。

## 3 分阶段路线

### Phase 0 — 语义纠偏（本次提交已完成）

- 新增 audit 文档，写明 Stefan-Boltzmann、P1/border 方程与 OF8 证据链。
- 修正 `src/LBM/app.py`、`src/LBM/common/_shared_io.py`、`src/LBM/config/config.yaml` 中
  「off = OF `E=0` closure」的错误注释/错误文案；**行为不变**。
- `docs/config/thermal.md` 补 `bandReemission` 行和「不要当 OF 对标」警告。
- 判据：只是文档与字符串改动；`git diff` 无内核算术变化。

### Phase 1 — 独立发射系数（最小可跑的 OF-like 闭合）

目标：把布尔开关升级成可标定的发射系数，保留旧数值作为缺省，使「只吸不发」成为一个显式参数而不是隐式语义。

新键（均只在 `deposition: band` 下合法，进 `_config_validator.py` 的 band_keys）：

```yaml
radiationProperties:
  bandEmissionCoeff: 180.0   # [1/m]，缺省 = bandAbsorption（Kirchhoff，等价旧的 on）
                             # 0 -> 旧的 off（敏感性臂，不是 OF parity）
  gasEmission: 0.0           # [W/m^3]，对应 OF 的 E；缺省 0
```

内核算术：

\[
q_{\mathrm{surf}}=\varepsilon\sigma(S/V)T_{\mathrm{amb}}^4
                 -\varepsilon_e\sigma(S/V)T^4,\qquad
\varepsilon_e=\varepsilon\,\frac{a_{\mathrm{emit}}}{a_{\mathrm{abs}}}
\]

\[
q_{\mathrm{vol}}=4a_{\mathrm{abs}}\sigma T_{\mathrm{amb}}^4
                 -4a_{\mathrm{emit}}\sigma T^4
\]

落点：

- `src/LBM/common/_thermal_base.py`：`band_quartic(T, T_amb, reemit)` → `band_driver(T, T_amb, a_abs, a_emit)`，
  保留 `quartic_exchange` 的 f32 溢出保证（不能恢复 `ti.pow(T,4)`）。
- `src/LBM/LBM_ax/_step_sources.py::AxialScalarSolver._band_quartic` 同步改名并读同一字段。
- `src/LBM/common/_shared_io.py`：`set_radiation_reemission` 收敛到 `set_band_emission(a_emit, E_gas)`；
  ax 不再有「自己的闭包」。
- `src/LBM/app.py::_resolve_radiation_deposition` / `_load_radiation_props`：展开缺省、点名报错、写字段。
- `tests/core/test_band_reemission.py`：增 `a_emit=a_abs` 逐位等于旧 `on`、`a_emit=0` 逐位等于旧 `off`、
  `T=Tamb` 判别腿、非法组合点名报错。
- 兼容：保留 `bandReemission` 作为「旧拼写」，但只在未给 `bandEmissionCoeff` 时生效；同时出现时点名报错（R16）。

判据：缺省 A/B 位级一致；`a_emit` 扫描给出单调冷却；不新建物理模型，只解构现有开关。

### Phase 2 — P1 的 \(G\) 场（真正对齐）

按 OF8 方程实现（\(\chi\) 固相指示，\(F_b\) 为 border 几何因子，\(a_{\mathrm{eff}}=a+a_s\chi+a_bF_b\)）：

\[
\nabla\!\cdot\!(\gamma\nabla G)-a_{\mathrm{eff}}G
=-4\bigl[a\sigma T_g^4+(a_s\chi+a_bF_b)\sigma T_s^4\bigr],
\qquad
\gamma=\frac{1}{3a_{\mathrm{eff}}+\sigma_s+a_0}
\]

\[
Sh_s=(a_s+a_bF_b)(G-4\sigma T_s^4)\chi,\qquad
Sh_g=aG-4e\sigma T_g^4+E
\]

实现要点：

- 先只接 ax 的稳态/拟稳态求解；\(G\) 用独立 Taichi 场，Jacobi/CG 或 host 稀疏解均可，
  但必须在设计文档中登记它与 `TS_dS`/`TF_dS` 的唯一耦合点。
- 边界：`MarshakRadiation`，\(G_w=4\sigma T_w^4\varepsilon_w\)；不得沿用现在的固定 \(T_{\mathrm{amb}}\) 表面源。
- `scatterModel` 先允许 `sigma=0`；非零散射作为后续臂，不在第一版混入。
- 与 Phase 1 的 band 源互斥：同一算例同时声明 `deposition: band` 和 `RADIATION_MODEL.P1` 时响亮失败。
- 门：光学厚/薄极限解析解、Marshak 边界通量、均匀场 \(T_s=T_{\mathrm{amb}}\) 时 \(Sh_s=0\)、
  与 OF 归档 `radiationSh@592K=51.35 W` 的同口径复核。

### Phase 3 — 沉积深度与相分配

- 用 `borderL` 派生的 `surfF` 替代均匀 1.5 mm 带；目标不是「调深度凑温度」，而是让非零格集合与 OF 的界面邻格同构。
- 修 `gasAbsorbedFraction`：气相份额必须在固相邻格就地换热，不能写到颗粒外气膜后丢失。
- 这两项会改变空间分布，必须在 Phase 2 的 \(G\) 场门全部通过后才能动。

### Phase 4 — 标定与验收

- 只在总吸收率这一个自由度上标定；`a_s=180`、`λ=1.5mm` 保持 OF 参数值，不单独改去凑点。
- 同时用表面与球心探针判，禁止单点命中即宣布对齐（远端 12-16 报告的单点反解已被证明不可识别）。
- 慢道用 `run_tests_serialized.py --lane all`（= `not sweep`）；只有改到算子才跑 `--lane sweep`。
- 每条 parity 腿在腿名/配置注释中写明 closure（`P1-border` / `bandEmissionCoeff=0`），避免再次混引。

## 4 本阶段不做的事

- 不改碰撞、流送、边界条件内核；不触碰 R10/R13 的红线。
- 不把 v2606 修改版源码当依据；参考是 OF8 字典、yzs-8 编译库符号与归档场读数。
- 不在本次把 `bandReemission: off` 设成缺省（M3a 864.6 K > 783 K 炉温的反例已定案）。
- 不宣称已经与 OF 对齐；本文只是改造方案，内核实现与验收另起提交。

## 5 证据路径

- `docs/audit/radiation_emission_parity_of8_2026-12-16.md`
- `data/reference/of_case_macroTGA_879K/constant__radiationProperties`
- `src/LBM/common/_thermal_base.py`、`src/LBM/LBM_ax/_step_sources.py`、`src/LBM/app.py`
- `src/LBM/common/_shared_io.py`、`src/LBM/util/flag.py`、`src/LBM/config/_config_validator.py`
- `docs/devlog/2026-11/2026-11-26.md` §e-2026-11-26-23/-24
- 远端分支 `fix/ax-band-reemission`：`ax_of_parity_resolution_study_2026-12-16.md`（未合入 develop）
