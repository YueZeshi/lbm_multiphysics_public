# 压力—密度解耦臂能否消掉 Darcy 压降密度台阶（2026-11-07 续）

> 承接 `density_drag_channel_2026-11-07.md` §6B / §8 留下的两个未复验方向：
> ① 复验 `flowProperties.eqSplit: pressure` 与 `basic.pressureEvolution`；
> ② 定量验证「降 Ma 能消台阶」的标度律与代价。
> 树：`develop` 工作区（**未提交**），2026-11-07，本机 `.venv` / CPU / Taichi 单线程。
> 探针：`scripts/experiments/density_drag_pressure_arm_probe.py`；
> 数据：`tests/docs/experiments/data/density_drag_{pressure_arms,ma_fixed_tau,ma_fixed_nu_si}_2026-11-07.jsonl`。

## 0. 结论速览

**两条「压力格式」都不能消掉压降密度台阶；真正有效的是降 Ma。**

| 手段 | 台阶变化（dc=1e9，6000 步，相对 span） | 判定 |
|---|---|---|
| 基线 `eqSplit: density` | 0.5409 | — |
| `basic.pressureEvolution`（台账） | 0.5409（**逐位相同**） | ❌ 完全不改求解器，只是把同一 `rho` 翻译成 `p_abs`/`rho_g` |
| `flowProperties.eqSplit: pressure` | 0.3395（只降 37 %） | ❌ 只是把 carrier 常数化/重参数化；台阶仍在，且超准确性窗口**无运行期门** |
| 降 Ma 8×（保 τ，DT 2e-5 → 2.5e-6） | 0.5409 → **0.0385**（降 14×） | ✅ 唯一真正压得下去的手段，代价是步数 ×8 |

**顺带把「密度涨对不上」定量钉死了**：台账臂在同一条腿上发布
`p_abs` 只涨 **8.235 Pa**、`rho_g` 相对只变 **8.13e-5**（0.008 %），
而格子密度 `rho` 的 span 是 **0.541**（+54 %）——**差约 4 个数量级**。
用户观察到的「密度凭空涨、通量对不上」不是物理密度在涨，是
`p = c_s²ρ` 里那个**压强载体**在涨；`rho_g` 才是质量密度。

**另一条重要发现**：固定真实流体粘度、只缩 DT 来降 Ma 是**不可行**的——
τ 从 0.59 掉到 0.545/0.5225/0.51125 时，200 步内全部发散
（`rho` 被钳到 1e-12、`v` 带 NaN）。解析上 `Δρ ∝ Ma²` 很漂亮，
但 BGK 在这条通道上先撞到 τ→0.5 的数值稳定边界。
必须**同步放大 ν_SI 保持 τ 恒定**，此时 `Δρ ∝ Ma`（线性，实测 slope 1.014）。

---

## 1. 实验设计

同一条开口通道（速度入口 + 5 mm 多孔层 + `outlet_pressure`），
与上一份报告完全同构，走生产 `SimulationRunner` 配置路径：
DX=0.1 mm、DT=2e-5 s、U=0.1 m/s、R=2 mm、L=10 mm、ε=0.8、
ν_SI=1.5e-5 ⇒ ν_lu=0.03（τ=0.59）、u_ref=5 m/s、β=0.24 @ Dc=1e9。

| 臂 | 配置 | 语义 |
|---|---|---|
| `density` | 默认 | `rho` 同时是质量密度与压强载体，`p = c_s²ρ` |
| `thermal_ctl` | 温度模块 + `gasState`，台账 OFF | `ledger` 臂的对照组（证明唯一差异只有开关） |
| `ledger` | 上面 + `basic.pressureEvolution: true` | 发布 `p_abs = P0 + k(T)(ρ−1)` 与 `rho_g = p_abs/(R T)`，**无新 PDE** |
| `pressure` | `flowProperties.eqSplit: pressure` + `eqRefDensity = n` | Lei & Luo m/n 分离：零阶矩是 Θ = p/c_s²，动量 carrier 是**常数** n |

两组矩阵：

- `--matrix arms`：4 臂 × Dc ∈ {0, 1e8, 1e9, 3e9, 1e10}，6000 步，20 腿。
- `--matrix ma`：{density, pressure} × DT ∈ {2e-5, 1e-5, 5e-6, 2.5e-6}，Dc=1e9，6000 步；
  另跑 `--ma-mode fixed-nu-si --steps 1000` 8 腿记录失稳边界。合计 36 腿，零 error。

**压力臂自洽装配（本轮最大的坑）**：`eqSplit: pressure` 下 Θ 与动量 carrier
必须同尺度，即 `initialCondition.flow.rho = n` **且** `outlet_pressure.rho_Bc = n`
（Θ_out = n 才是参考压）。只给 `eqRefDensity=10332` 而 IC 仍是 1.0 时，
1500 步后场直接崩成 `[0, 4454]`、`M=2203`。自洽后 `n=1` 与 `n=10332`
的相对读数**逐位相同** ⇒ 压力臂的行为只取决于 Θ/n，与 n 的绝对值无关，
本报告统一用 n=1。

---

## 2. 三臂对照（6000 步，DT=2e-5，`outlet_pressure`）

`span` = 环加权轴向密度剖面的相对跨度；`M` = 环加权域质量；`u` = 体平均流向速度（LU）。

| Dc | β | 解析 Δρ | density span / M | ledger span / M | pressure span / M |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.0041 / 1.0015 | 0.0041 / 1.0015 | 0.0053 / 1.0022 |
| 1e8 | 0.024 | 0.072 | 0.0733 / 1.0378 | 0.0733 / 1.0378 | 0.0712 / 1.0380 |
| 1e9 | 0.240 | 0.720 | **0.5409** / 1.2947 | **0.5409** / 1.2947 | **0.3395** / 1.1836 |
| 3e9 | 0.720 | 2.160 | **1.1041** / 1.5985 | 1.1041 / 1.5983 | 0.4996 / 1.2702 |
| 1e10 | 2.400 | 7.200 | **NaN** | **NaN** | **1.2504** / 1.7322（有限） |

### 2.1 `density` / `thermal_ctl` / `ledger` 的逐位一致性

| Dc | 三者最大绝对差（span / M / u / flux） |
|---|---|
| 0 | 3.2e-7 / 3.2e-8 / 3.6e-8 / 3.5e-8 |
| 1e8 | 5.7e-8 / 1.1e-8 / 1.3e-8 / 1.3e-8 |
| 1e9 | 2.7e-7 / 6.7e-8 / 4.5e-9 / 9.8e-9 |
| 3e9 | 3.8e-5 / 2.0e-4 / 9.8e-4 / 9.8e-4（强阻力放大 f32 舍入，非物理差异） |

⇒ 低/中阻力下是 f32 舍入级的逐位一致；`pressureEvolution` 开关对流动场、
密度场、通量**零影响**。这与 `ax_pressure_evolution_2026-10-21.md` §4.1 的
「1200 步逐位相同」一致，本轮把该结论推到 6000 步与 5 档 Dc。

### 2.2 台账给出的正确物理账（这才是「密度涨对不上」的答案）

| Dc | 格子 `rho` span | `p_abs` 跨度 | `rho_g` 相对变化 | 比值 |
|---|---|---|---|---|
| 0 | 0.0041 | 0.104 Pa | 1.03e-6 | 2.5e-4 |
| 1e8 | 0.0733 | 1.107 Pa | 1.09e-5 | 1.5e-4 |
| 1e9 | 0.5409 | **8.235 Pa** | **8.13e-5** | 1.5e-4 |
| 3e9 | 1.1041 | 18.033 Pa | 1.78e-4 | 1.6e-4 |

解析交叉核对：Dc=1e9 的 `Δρ=0.72` 对应
`dp = Δρ·ρ_g,ref·u_ref²/3 = 0.72×1.177×25/3 ≈ 7.1 Pa`，实测 8.235 Pa
（+17 %，来自速度剖面与非完全稳态），量级自洽。

⇒ **物理压强只涨约 8 Pa、物理密度只涨 0.008 %，格子密度却涨 54 %。**
根因是格子声速 `u_ref/√3 = 2.9 m/s` 而非真实 ~340 m/s：
同一份压降在格子单位里被放大了 `(340/2.9)² ≈ 1.4e4` 倍。

---

## 3. 判决一：`pressureEvolution` 是诊断台账，不是解耦格式

`set_pressure_evolution` 只发布 `p_abs`/`rho_g` 并给质量源补动量半边，
**不改零阶矩的 carrier**（`p_abs = P0 + k(ρ−1)` 是 `ρ` 的仿射像）。
因此它**不能**消台阶，也不该被当成「压强—密度解耦」交付。

但它有不可替代的价值：**它是唯一能把格子读数换算成物理读数的地方**。
用户说「密度涨对不上」——用 `rho_g` 读就对上了；用 `rho` 读永远对不上。
工程上应当把 `rho_g`（而不是 `rho`）作为密度/通量的报告口径，
而**健康度仍必须读 `rho_L`**（`internal_reports/lead_pyro_var_density.md` 的既有定案）。

> 约束：需要温度模块（`TF_S`）+ `flowProperties.gasState`；
> 与 `basic.pyroVolumeProjection` 互斥；与 `eqSplit: pressure`
> 也被 loader 硬 raise（`_refuse_pressure_arm_mass_consumers`）。

---

## 4. 判决二：`eqSplit: pressure` 只是重参数化，但高阻力更稳

- **台阶没消**：Dc=1e9 相对 span 0.3395（基线 0.5409，只降 37 %）；
  Dc=3e9 仍 0.4996；Dc=1e10 反而 1.2504。
  常数动量 carrier `n` 切断了「ρ 涨 → 阻力按 ρ 放大」的非线性，
  所以台阶变小且不再自加速，但**压降本身仍要落在 Θ 这个零阶矩上**。
- **carrier 尺度无关**：自洽装配下 n=1 与 n=10332 的相对读数逐位相同
  ⇒ 换 carrier 只是整体缩放，不改变弱可压标度。
- **唯一实际优势 = 高阻力稳定性**：Dc=1e10（β=2.4）时
  `density`/`thermal_ctl`/`ledger` 三臂全 NaN，压力臂仍有限
  （span 1.25, M 1.73, u 0.00262）。这与常数 carrier 切断正反馈一致。
- **⚠ 门盲区**：`_evolution.py::_check_pressure_arm_gauge` 的
  `_PRESSURE_SPAN_MAX = 0.5` **只在 `init_simulation()` 检查一次**，
  而 IC 是均匀场 ⇒ span=0，门必然通过；运行后 Θ span 达到 1.25
  （已超出注释记载的准确性窗口：span 1.9 时速度为密度臂的 5.5×）
  **却没有任何运行期告警**。⇒ 压力臂超窗时速度/通量读数不可信，且不会响亮失败。
  这是本轮新发现的开放性风险，建议补一个按步采样的 span 告警。

---

## 5. 判决三：降 Ma 是唯一有效手段，但必须保 τ

`--ma-mode fixed-tau`：随 DT 同步放大 ν_SI，使 ν_lu=0.03、τ=0.59 恒定。
此时 β 恒定、`u_lu ∝ DT`、`L_lu` 固定 ⇒ `Δρ ∝ DT ∝ Ma`（线性）。

| DT | Ma(u_lu) | 解析 Δρ | density span | pressure span | density u |
|---|---|---|---|---|---|
| 2e-5 | 0.020 | 0.720 | 0.5409 | 0.3395 | 0.01087 |
| 1e-5 | 0.010 | 0.360 | 0.1886 | 0.1663 | 0.00446 |
| 5e-6 | 0.005 | 0.180 | 0.0810 | 0.0825 | 0.00206 |
| 2.5e-6 | 0.0025 | 0.090 | **0.0385** | **0.0412** | 0.00100 |

log-log 拟合 `span ~ DT^p`：`pressure` **p = 1.014**（严格线性，与解析一致）；
`density` **p = 1.266**（大 DT 端弱可压非线性把台阶额外放大；
只看后三点比值 2.33 / 2.10，渐近回到线性）。

Ma 降 8× ⇒ density 台阶降 **14×**（0.541 → 0.0385），pressure 降 8.2×。
**代价**：同样物理时间需要 8× 步数；且 ν_SI 被人为放大 8×，
这已经不是原来那条物理工况，属于「为了数值可信度改格子尺度」的取舍。

`--ma-mode fixed-nu-si`（固定真实 ν_SI，解析 `Δρ ∝ DT²`）：

| DT | τ | 解析 Δρ | 结局 |
|---|---|---|---|
| 2e-5 | 0.590 | 0.720 | 有限，span 0.2888 @1000 步 |
| 1e-5 | 0.545 | 0.180 | **200 步发散**（density）；pressure 撑到 1000 步 |
| 5e-6 | 0.5225 | 0.045 | **200 步发散** |
| 2.5e-6 | 0.51125 | 0.0113 | **200 步发散** |

发散形态：`rho` 被钳到 1e-12、`vmax` 归零、`finite=False`。
逐步诊断（dt=1e-5）显示 100 步时 `rho_max` 已从 1.03 冲到 1.159、
`vmax` 从 0.136 冲到 0.198，200 步崩。
⇒ **「只缩 DT 保物理粘度」这条路在本通道不可行**，二次标度尚未生效先撞稳定边界。

---

## 6. 装配契约与坑表（复现必读）

| 坑 | 正解 |
|---|---|
| `eqSplit: pressure` + `pressureEvolution` | loader 硬 `ValueError`（`_refuse_pressure_arm_mass_consumers`），两者互斥 |
| `pressureEvolution` 缺温度模块 | `set_pressure_evolution` raise；需 `module.temperature: true` + `thermalPropertiesFluid/Solid` + `initialCondition.thermal` |
| `pressureEvolution` 缺 `gasState` | raise；需 `referencePressure` + `specificGasConstant` |
| `eqSplit: pressure` 只给 `eqRefDensity=n` 而 IC ρ=1.0 | 场崩成 `[0, 4454]`；必须同时把 `initialCondition.flow.rho` 与出口 `rho_Bc` 设为 n |
| `eqSplit: pressure` + `gasState` 派生 n（10332） | 本通道在首次 `step()` 报 `TaichiCompilationError`（`pyro_inject_and_reset_scalar_G`）；显式 `eqRefDensity` 可绕开，本轮未深挖该组合 |
| `eqSplit: pressure` 要求 | `collision: bgk` + `streaming: ab`；与 `pyroVolumeProjection` 互斥 |
| gauge 窗口 `_PRESSURE_SPAN_MAX=0.5` | 只在 `init_simulation()` 查 IC（均匀 ⇒ 恒过）；运行期无门，见 §4 |

---

## 7. 工程建议（修订上一份报告 §6B）

1. **不要用 `pressureEvolution` 或 `eqSplit: pressure` 来「消台阶」**——
   前者是 no-op，后者只降 37 % 且超窗不报错。
2. **报告口径改用 `rho_g` / `p_abs`**：物理密度与压强的读数本来就是对的，
   `rho_L` 只作为数值健康度看。这是零成本消除「密度涨对不上」的办法。
3. **真要压台阶就降 Ma，且必须保 τ**：同步放大 ν_SI 使 ν_lu 不变，
   `Δρ ∝ Ma`；Ma 降 8× 台阶降 14×。别只缩 DT。
4. **跑长腿前的容量预检**（建议做成门）：
   ```
   Δρ_est = 3·(ε·ν_SI·Dc·DT)·(U·DT/DX)·(L/DX)
   ```
   `Δρ_est > 0.05` ⇒ 格子密度/通量读数不可信；
   `τ = 0.5 + 3·ν_SI·DT/DX² < 0.55` ⇒ 先怀疑发散，别把 NaN 当物理。
5. **高阻力（β ≳ 2）才考虑 `eqSplit: pressure`**：它是本轮唯一在
   Dc=1e10 存活的臂，但要自己监控 Θ 的 span（≤0.5 才在准确性窗口内）。
6. 上一份报告已交付的 `basic.outletConvectiveMassConserving` 仍是
   **消除「凭空很多倍」堆积**的正解，与本轮的压降台阶是两件事，不冲突。

---

## 8. 复现与验证

```bash
D=tests/docs/experiments/data
P=.venv/Scripts/python.exe

# 三臂 × 5 档 Dc，6000 步
$P scripts/experiments/density_drag_pressure_arm_probe.py --matrix arms \
   --ma-mode fixed-tau --steps 6000 --out "$D/density_drag_pressure_arms_2026-11-07.jsonl"
# Ma 阶梯（保 tau）
$P scripts/experiments/density_drag_pressure_arm_probe.py --matrix ma \
   --ma-mode fixed-tau --steps 6000 --out "$D/density_drag_ma_fixed_tau_2026-11-07.jsonl"
# Ma 阶梯（固定 nu_SI，只记录失稳边界）
$P scripts/experiments/density_drag_pressure_arm_probe.py --matrix ma \
   --ma-mode fixed-nu-si --steps 1000 --out "$D/density_drag_ma_fixed_nu_si_2026-11-07.jsonl"
```

静态检查：`scripts/check_syntax.py` → `Syntax OK — 0 error(s)`；
`ruff check scripts/experiments/density_drag_pressure_arm_probe.py` → `All checks passed!`。
本轮**未改动任何求解器源码**，只新增一个实验探针与三份数据，
因此不需要重跑 §7 的 AX 回归链。

## 9. 限制与开放项

- 全部结论限于本条等温、无化学的 2D-AX 开口通道；热解腿上的
  `pressureEvolution` 行为见 `ax_pressure_evolution_2026-10-21.md` 与
  `ax_darcy_high_6e10_pressure_ledger_2026-10-22.md`，不在此重复。
- `eqSplit: pressure` + 派生 carrier 的 `TaichiCompilationError` 未定位；
  疑似 gasState 与无化学/无温度的注入路径组合，需单独开一条排查。
- 压力臂的 **span 运行期门缺失** 是实测发现的风险，本轮只报告未修。
- 未验 `eqSplit: pressure` 在 `darcy-high` 组合道 / `outlet_convective` 下的行为。
- 降 Ma 的代价只算了步数，没算墙钟；保 τ 时 ν_SI 被改，物理工况已不是原工况。

## 10. 流场可视化（2026-11-07 补）

本报告的 `span 0.5409 / 0.3395 / 0.0385` 现在可以直接看场：
`density_drag_flowfield_arms_2026-11-07.png`（统一色标密度场 + 沿程剖面）
与 `density_drag_flowfield_view_2026-11-07.html`（可切换 2D / Ma/8 /
eqSplit pressure 腿）。数据与复现脚本见
`density_drag_channel_2026-11-07.md` §9。

⚠ 统一色标下 Ma/8 腿整体偏暗，是因为裸 lane 的**径向假密度**仍在
（保 τ 时 β 不变），消掉的只是**轴向**压降台阶（0.0385）；两者不要混淆。
