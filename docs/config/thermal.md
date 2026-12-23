# 4. thermalPropertiesFluid — 配置参考

> 本文档自动提取自 [`CONFIG.md`](../CONFIG.md)。

## 4. thermalPropertiesFluid —— 流体热物性

```yaml
thermalPropertiesFluid:
  delay: 10                  # 温度场延迟启动步数
  normalize:
    Trange: [500, 1000]      # 温度归一化范围 [T_min, T_max]
  thermalDiff:
    type: derived            # 热扩散模型
  conductivity:
    type: mixture            # 热导率模型
  capacity:
    type: mixture            # 热容模型
```

### 4.1 delay

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `delay` | int | 0 | 温度场延迟启动步数。在流场建立稳定之前延迟温度场更新，避免数值不稳定 |

### 4.2 normalize

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `Trange` | list[2] | 否 | [T_min, T_max]，物理温度映射到 [0,1] 范围。用于无量纲化 |

### 4.3 thermalDiff

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 热扩散模型：`constant` / `Prandtl` / `derived` |

**当 type = constant：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `value` | float | 热扩散系数 (m²/s) |

**当 type = Prandtl：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `Pr` | float | 普朗特数（默认 0.71）：α = ν / Pr |

**当 type = derived：**

由热导率和热容推导：α = k / (ρ·cp)。无需额外参数。

### 4.4 conductivity（热导率）

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 热导率模型：`constant` / `polynomial` / `mixture` |

**当 type = constant：** `value` (float) — 热导率 (W/(m·K))

**当 type = polynomial：** `data` (list[5]) — 5 阶多项式系数 [c0,c1,c2,c3,c4]

**当 type = mixture：** 根据各物种热导率按质量分数混合。无需额外参数。

### 4.5 capacity（热容）

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | 热容模型：`constant` / `polynomial` / `NASA7` / `mixture` |

**当 type = constant：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `value` | float | 常值热容 |
| `unit` | str | `mole-based`（J/(mol·K)）或 `mass-based`（J/(kg·K)） |

**当 type = polynomial：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `data` | list[5] | 5 阶多项式系数 [c0,c1,c2,c3,c4]：cp = c0 + c1·T + c2·T² + c3·T³ + c4·T⁴ |

**当 type = NASA7：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `Trange` | list[3] | [Tmin, Tmid, Tmax] — 温度分段区间 |
| `data` | list[2,7] | NASA7 多项式系数（两个温度区间的 7 系数数组） |

**当 type = mixture：**

根据各物种热容按质量分数混合。无需额外参数。

---

## 5. thermalPropertiesSolid —— 固体热物性

结构与 `thermalPropertiesFluid` 相同：

```yaml
thermalPropertiesSolid:
  delay: 10
  normalize:
    Trange: [500, 1000]
  thermalDiff:
    type: derived            # 支持 constant / derived
  conductivity:
    type: mixture            # 支持 constant / polynomial / mixture
  capacity:
    type: mixture            # 支持 constant / polynomial / NASA7 / mixture
```

> 注意：固体热扩散模型仅支持 `constant` 和 `derived`（不支持 Prandtl）。

> **derived 口径（定案，2D/3D 与 LBM_ax 一致）**：
> α = k / (ρ_app,ref·cp)。**配置的 conductivity 是体相有效导热**（论文/OF
> 配对语义：Zuk Table 6 的 k=0.25 与 rho_app=630 配对，OF 的 K 已含
> (1−ε)），分母取 **t=0 表观密度 rhos_ref**（IC 加载时冻结，不随热解下降）。
> 两个已退役口径：① 瞬时分母 rhos——热解让 rhos 随 FIX 存量下降，分母变小
> ⇒ α 被抬高、颗粒提前变"热薄"；② 矩阵密度 rhos/solid——要求 k 是本征骨架
> 导热，对体相有效 k 双重计数 (1−ε)，梯度场被读陡。两种自洽口径数学等价
> （k_int/(ρ_m·cp) ≡ k_int·(1−ε)/(ρ_app·cp)），定案取体相有效 k + 冻结表观
> 分母，与全部在役配置的 k 语义一致。非多孔固体（solid=1）各口径等价。
> 退役口径的量化读数见 `docs/devlog/2026-10/2026-10-23.md`。

### 5.1 `interfaceConductance` —— 固壁⇄气格面导热的串联热阻（OI-15）

```yaml
thermalPropertiesSolid:
  interfaceConductance: gas     # 缺省：纯气侧半格，h = 2*k_g/dx（逐位不变）
  # interfaceConductance: series   # 串联热阻：h = 2*k_g*k_s/(dx*(k_g+k_s))
```

- 作用对象是**分辨出来的固壁面**（`solid>=1` 且未被 `fixedWall` 钉住的格 ⇄ 邻接气格；
  2D/3D/ax 三格式同一道算术，见 `docs/design/interface_heat_series_resistance.md`）。
  `0<solid<1` 的多孔格仍走体积交换 `h=exchangeCoef` × `exchangeSurface`，与本键无关。
- `gas`（缺省）：只含气侧半格热阻，`hA = 2*k_g/dx * A`（2D 单位深度；3D `A=dx²`；
  ax 环面 `A=r*dx`）。
- `series`：加上固相半格热阻，`R = dx/(2*k_g) + dx/(2*k_s)`，
  `h = 2*k_g*k_s/(dx*(k_g+k_s)) = h_gas/(1 + k_g/k_s)`。`k_s` 取该固相格自己的
  `thermalPropertiesSolid.conductivity`（含 `solidK`/Rosseland，随 char 化下降）。
- ax 的 `flowProperties.solidInterfaceH > 0` 是**显式数值覆盖**，优先于 `series`
  （用户给了数值就不再猜；同配时加载器打印信息行）。
- 未知取值、非 LBM2D/3D/ax 的求解器写 `series` 都点名 raise（R16）。切换 `series`
  会改变界面热流与固相升温：对比既有验收读数前必须重新预注册判据（§5.65.3）。

### 5.2 `solidConduction` / `solidConductionFloorFactor`（守恒固相导热）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `solidConduction` | str | `faceFlux`（兼容值） | AB 热工况的 3D/ax 固相温度**无条件**走守恒面通量（`src/LBM/LBM3D/_solid_fv.py` / `src/LBM/LBM_ax/_solid_fv_ax.py`，AGENTS L23）。合法值只有 `faceFlux`：兼容 no-op，仅用于携带可选的 `solidConductionFloorFactor`；`temperature` 已移除，任何取值都点名 raise「was removed」（R57/R86）。2D 无守恒通道，写 `faceFlux` 点名 raise |
| `solidConductionFloorFactor` | float | `3e-3` | 容量地板系数（占最大固相容量 `C_max` 的比例），**仍然生效**：只决定显式面通量子步的稳定性下限，不改变「无条件面通量」这一事实。合法区间 `[0, 1)`；非数值或越界点名 raise |

---

## 6. radiationProperties —— 辐射属性

```yaml
radiationProperties:
  type: mean_temp            # mean_temp / ramp / rosseland
  Tambient: 683              # mean_temp: 环境温度 (K)
  # surfaceSV: 13            # 可选：辐射专用 S/V (m⁻¹)，覆盖固体区 exchangeSurface（仅辐射项；
  #                          #   体积辐射标定值——配 surfaceAreaMode: volumetricSV 使用）
  # surfaceAreaMode: analyticSphere   # 缺省 auto：PLIC strict > analyticSphere > volumetric 回退（见下表）
  # absorptionCoeff: 180              # 可选：Beer-Lambert 体积吸收 (1/m)
  # absorptionLayerThickness: 0.0015  # 可选：把 absorptionCoeff 限制在距表面 ≤λ 的壳层（Zuk Eq.22）
```

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `type` | str | 是 | `mean_temp`（表面均匀环境温度辐射）/ `ramp`（Tambient 线性升温）/ `rosseland`（辐射导热） |
| `Tambient` | float | 否 | `mean_temp` 环境温度 (K)，默认 300 |
| `start`/`rate`/`unit`/`end` | float | `ramp` | 环境温度斜坡：起始 K、速率（`K/s` 或 `K/min`）、终止 K |
| `dp` | float | `rosseland` | 颗粒直径 (m)，默认 0.001；≤0 报 `ValueError`（不静默降级） |
| `surfaceSV` | float | 否 | 辐射专用比表面积 (m⁻¹)。**只覆盖辐射项**，不影响气固换热（换热仍用固体区 `exchangeSurface`）——Zuk (OF) 的"强换热 + 弱表面辐射"组合靠它表达。缺省继承 `exchangeSurface`；若继承到 **0**（换热被关闭顺带把辐射也归零）会打 WARNING 提示显式设键 |
| `surfaceAreaMode` | str | 否 | **缺省 auto**：优先表面辐射——辐射 zone 带 PLIC 界面面积（`volumeFraction: true`）→ `strictGeometry`（逐格 cut-cell 面积，`Σ(S/V)·V = A` 机器精确）；单一 sphere zone → `analyticSphere`（精确 4πR² 分布到 border 格）；否则回退 `volumetricSV` + 可操作警告。显式给定 `volumetricSV`（全多孔格体积辐射，历史标定语义）/`analyticSphere`/`strictGeometry` 恒优先 |
| `absorptionCoeff` | float | 否 | Beer-Lambert 体积吸收系数 (1/m)：以 `dx·κ·exp(−κ·d·dx)` 权重把吸收累积进 `radiation_surface`（d 为几何 zone 提供的逐格表面距离）。与 `analyticSphere`/`strictGeometry` 互斥（同用报错） |
| `absorptionLayerThickness` | float | 否 | λ (m)，默认 0 = 不启用。>0 时改为 **Zuk (2022) Eq.21-22 的边界层口径**：`S/V = absorptionCoeff·λ/dx` **只**作用在距表面 ≤λ 的壳层格、体内 0（取代指数穿透）。每格光学厚度 `absorptionCoeff·λ` 与网格无关（论文所称 grid independence 仅到此），壳层**总**吸收 `= absorptionCoeff·λ·(λ/dx)` 随细化增长 ⇒ 比较算例须报 `dx`。需配 `absorptionCoeff > 0` 与 `surfaceAreaMode: volumetricSV`；负值、选不到壳层格均 `ValueError`。ax 的 `dist` 来自二值体素距离变换，最外的 PLIC 皮格（`dist=0`）不进壳层 |
| `surfaceAreaFraction` | float | 否 | 面积重归一比例 [0,1]，默认 1.0（analyticSphere/strictGeometry 路径） |
| `fluidExchangeSurface` | float | 否 | 气相（TF）辐射 S/V (m⁻¹)，默认 0（关）。**目前仅 LBM2D 内核消费**（`_split_macro_temperature` 的 TF 辐射块）；3D/ax 设置后静默不生效 |
| `coolEnhance` | float | 否 | TS>Tamb 时冷却增强倍数，默认 1.0 |
| `cylCorrection` | float | 否 | Chapman-Enskog 圆柱修正系数（ax 研究开关），默认 0 |

### 6.1 物理公式

表面均匀辐射模型基于 Stefan-Boltzmann 定律：

$$q_{rad} = \varepsilon \cdot \sigma \cdot (S/V) \cdot (T_{amb}^4 - T_s^4) \quad [\text{W/m}^3]$$

其中：
- $\varepsilon$: 表面发射率（每个固相格点在 `emissivity` 字段设置）
- $\sigma = 5.67 \times 10^{-8}$: Stefan-Boltzmann 常数
- $S/V$: 比表面积 (m⁻¹)，来源优先级：`surfaceAreaMode`（analyticSphere/strictGeometry）> `surfaceSV` > 固体区 `exchangeSurface`
- $T_{amb}$: 环境温度 (K)

Rosseland 辐射导热（`type: rosseland`）不产生源项，而是把辐射等效导热率
并入固体导热（光学厚极限，dp↑ → 穿透深，T³ → 高温主导）：

$$\lambda_{rad} = \frac{32\,\sigma\, d_p\, T^3}{9\,(1-\varepsilon_{bed})}$$

其中 $\varepsilon_{bed}$ 为**床体孔隙率**（代码即 `1 − LBM.solid`，固体体积
分数之补）——**不是**表面发射率（`emissivity` 字段只服务 SURFACE_UNIFORM
表面源； 审计 P1 修正：分母曾误读 `emissivity`，判据是发射率→1
时 k_rad→∞，而 Rosseland 对发射率→1 的极限是有界的 n² 吸收增强）。推导：
$k_{rad} = 16n^2\sigma T^3/(3\beta_R)$，颗粒床 $\beta_R = 1.5(1-\varepsilon_{bed})/d_p$，
折射率 n≈1。空床（solid→0）时光学厚假设失效、公式发散，代码以
`ti.max(solid, 1e-12)` 地板防护（审计 F10）。

### 6.2 归一化约定

`radiation_surface` 字段存储无量纲值 `(S/V) · dx`：

```python
# app.py 中的初始化代码:
rad_surf[:] = exchange_sv * s * dx   # exchange_sv = S/V
```

代码中计算时自动除以 `dx` 恢复物理量：

```python
q = ε · σ · radiation_surface / dx · (Tamb⁴ − T⁴)
  = ε · σ · S/V · (Tamb⁴ − T⁴)
```

### 6.3 各格式辐射支持

| 格式 | 支持 | 说明 |
|------|------|------|
| LBM2D | ✅ AB/AA/SLBM | 三种流模式均支持；**唯一消费 `fluidExchangeSurface`（TF 气相辐射）的格式** |
| LBM3D | ✅ AB/AA/SLBM | 三种流模式均支持；气相辐射未接线（H8 遗留） |
| LBM_ax | ✅ AB | 轴向格式使用内联计算 |

### 6.4 band 沉积（`deposition: band`，ax）

与 `type: rosseland` 互斥；选 band 时 `surfaceAreaMode` 会被覆写为 `volumetricSV`（打 warning）。

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `deposition` | str | 否 | `surface`（缺省）/ `band`。band = Zuk (2022) Eq.22 的边界层吸收：只作用在距表面 ≤λ 的壳层，吸收份额 `G = 1 − exp(−a_s·λ)`；同时把 `absorptionCoeff=a_s`、`absorptionLayerThickness=λ` 填进低层键 |
| `bandThickness` | float | band | λ (m)，默认 `1.5e-3`；≤0 报 `ValueError` |
| `bandAbsorption` | float | band | a_s (1/m)，默认 `180.0`（OpenFOAM `borderAs`）；≤0 报 `ValueError` |
| `bandEnergyBook` | str | 否 | `physical`（缺省，壳层按真实界面面积吃 `G·A·σ(Tamb⁴−T⁴)`，与 dx 无关）/ `zukEq22`（旧口径 `S/V=a_s·λ/dx`，总功率随 1/dx 增长，只用于复现存档结果）/ `continuous`（SDF Beer–Lambert：`a_s·exp(−a_s·d)` 在带内逐格分配，总量同 `G·A`） |
| `bandForm` | str | 否 | `surfaceFlux` / `volumetric`（P1 driver 形态 `4a_sσ(G−4σT⁴)`，需 band；**无带内掩码**，t=0 总功率会比 surfaceFlux 大一个量级，切换前必须重标定） |
| `bandVolumeWeighting` | str | 否 | `cell`（缺省，历史口径：`G·A` 按**格体积**分摊，薄切格 `dT/dt ∝ 1/f`）/ `solid`（按**吸收固相体积** `V·f` 分摊，总量不变、带内 `dT/dt` 均匀化）。两种分摊只改带内分布、不改带内总量，任一极端都不等于 OF；量化读数见 `docs/devlog/2026-10/2026-10-29.md` e-2026-10-29-01 |
| `bandSupport` | str | 否 | `shell`（缺省：只有 `d ≤ bandThickness` 的格子吃功率，历史截断）/ `particle`（整颗固相都按同一 `a_s·exp(−a_s·d)` 剖面吃功率）。归一化的瞬时总量不变（`gain=1−exp(−a_s·λ)`），改的只是功率在穿透深度内的分布，不能单独归因于穿透深度。量化读数见 `docs/devlog/2026-10/2026-10-29.md` e-2026-10-29-03 |
| `bandReemission` | str/bool | 否 | `on`（缺省，逐位历史）/ `off`（删掉 \(-T^4\)，只剩 `εσ(S/V)·Tamb⁴` 纯吸收）。**`off` 不是 OF8 parity**：OF8 `heterogeneousP1` 的 border 源是 `borderAs·surfF·(G−4σTs⁴)`，吸收与发射同系数；字典 `E 0.0` 只是气相额外发射源 `Ru=aG−E`，不是固相发射开关。`off` 只能标为人为关发射的敏感性臂，详见 `docs/audit/radiation_emission_parity_of8_2026-12-16.md`。develop 上 ax 遇该键响亮拒绝；远端分支 `fix/ax-band-reemission` 才接通 |

### 6.5 注意事项

1. **辐射仅作用 TS（固相温度）**（2D 的 TF 辐射块除外，见 `fluidExchangeSurface`）
2. **f32 精度**：dS 源项约 $10^{-8}$ 量级（归一化），f32 舍入误差可导致 80-90% 冷却效果损失，建议使用 f64
3. **发射率**：通过初始条件文件（IC）的 `emissivity` 字段逐格点设置，值域 [0, 1]
4. **比表面积与换热解耦**：`surfaceSV` 只改辐射；`exchangeSurface` 只改气固换热。宏观-TGA 对标（Zuk）取"强气固换热 + 弱表面辐射"这一组合时，两个键要分别显式给，不要靠继承
5. AA 模式因 NEE 边界延迟，辐射冷却精度略低于 AB 模式
6. **Rosseland 与 SURFACE_UNIFORM 互斥**：共用一个 `radiation_model` 标志，`type: rosseland` 会关闭 SB 表面源；Rosseland 分母 $(1-\varepsilon_{bed})$ 已做空床防护（`ti.max(solid, 1e-12)`，见 CONTRIBUTING.md Taichi Pitfalls——`+1e-12` 写法会被 f32 重结合吞掉）
7. **发射开关不要当成 OF 对标**：OF8 参考算例 `E=0` 只关气相常量发射源，border 层仍按 `borderAs·surfF·(G−4σTs⁴)` 收发；`bandReemission: off` 删掉的是 OF 保留的 \(T^4\) 项，会造成超热。口径与方程见 `docs/audit/radiation_emission_parity_of8_2026-12-16.md`

---
