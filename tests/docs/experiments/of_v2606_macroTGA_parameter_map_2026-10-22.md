# OpenFOAM v2606 `macroTGA_879K` 算例参数对照（ax Park 木球热解基准）

**日期**： · **上游**：[`pjzuk/porousGasificationFoam`](https://github.com/pjzuk/porousGasificationFoam) @ `a9da3e5ea848cdd614f17dab50f8702b46754dea`
· **OF 版本**：OpenFOAM-v2606 · **数据侧**：`data/reference/park_macro_tga_of_v2606/`（六温度结果）

本文是"我们到底有没有照抄 OF"的取证页：把上游 tutorial 的字典逐项抄下来，与
`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`（生产基腿）对齐，
并给出**换算口径**（同一物理量在两套离散里的不同写法）。

## 0 取证方式（可复现）

本机没有 OF checkout，浅克隆到仓外（不入库）：

```bash
mkdir -p /d/yzs/of_ref && cd /d/yzs/of_ref
git init porousGasificationFoam && cd porousGasificationFoam
git remote add origin https://github.com/pjzuk/porousGasificationFoam
git fetch --depth 1 origin a9da3e5ea848cdd614f17dab50f8702b46754dea
git checkout FETCH_HEAD          # tutorials/macroTGA_879K 共 40 个文件
```

关键字典已按 `__` 代替 `/` 落库到 `data/reference/of_case_macroTGA_879K/`（11 个文件、各 1–3 KB），
下文所有引用都能在这些文件里逐字核对：`constant__chemistryProperties`、
`constant__solidThermophysicalProperties`、`constant__heatTransferProperties`、
`constant__radiationProperties`、`constant__thermophysicalProperties`、`constant__reactions`、
`system__controlDict`、`system__setFieldsDict`、`system__blockMeshDict`、`save879__T`、`save879__Ts`。

## 1 动力学：逐字一致（这是 Park 三反应，不是四通道标定变体）

`constant/chemistryProperties` 原文：

```
solidReactionEnergyFromEnthalpy false;      // ⇒ 用下面反应条目里自带的 ΔH，而不是 species Hf
solidReactions
(
    wood  = targas                (2.0e10  1.78e4  300   1.10e5   1)
    wood  = char1                 (2.51e7  1.4e4   300   0e5      1)
    char1 = 0.65 char + 0.35 gas  (1.38e10 1.9e4   300  -2.1e5    1));
```

字段顺序 = `A, Ta[K], Tmin[K], ΔH[J/kg], 指数`。

| 反应 | OF A | OF Ta [K] | OF Ea = Ta·R [J/mol] | 本仓 A | 本仓 Ea | 计量 | ΔH |
|---|---|---|---|---|---|---|---|
| M1 `wood → tar` | 2.0e10 | 1.78e4 | 147 989 | 2.0e10 | 148 000 | 1 | +110 000 |
| M2 `wood → intermediate`（OF: char1） | 2.51e7 | 1.4e4 | 116 396 | 2.51e7 | 117 000 | 1 | 0 |
| M3 `intermediate → 0.65 char + 0.35 syngas` | 1.38e10 | 1.9e4 | 157 966 | 1.38e10 | 161 000 | 0.65 / 0.35 | −210 000 |

- **A、计量、ΔH 完全相同**；Ea 只差 0 / 0.5 % / 1.9 %（我们把 OF 的 2–3 位有效数字补成了 Park 论文的 3 位）。
- `solidReactionEnergyFromEnthalpy false` 很重要：`ODESolidHeterogeneousChemistryModel.C:1266-1300`
  在有该开关时有两条分支——`true` 用 `-Σ hf_i·RR_i`（species Hf），`false` 用 `shReactionHeat_`（条目里的 ΔH）。
  tutorial 取的是后者，所以 `solidThermophysicalProperties` 里的 `Hf`（wood −1.04e6、char1/char −2.12e4）
  **在本算例里是惰性数字**，不能拿它反推反应热。
- 早前那次"活化能差 7.9 kJ/mol"的推断（由三档 te50 的 1/T 斜率反解）**是等效拟合，不是参数差**；
  真差异在固相物性与辐射（§2、§3）。

## 2 固相物性：目前**不一致**，且换算式有三个坑

`constant/solidThermophysicalProperties`（`solidMixtureThermo<constHeterogeneous>`，组分 `wood char1 char`）：

| 组分 | K [W/m/K] | Cp [J/kg/K] | ρ [kg/m³] |
|---|---|---|---|
| wood | 0.341（注释 `(0.1046+0.255+0.255)/3./.6`，Park2010/Asako2002） | 1800 | 1050（注释 `630/0.6`） |
| char1 | 0.156（注释 `(0.071+0.105+0.105)/3./.6`） | 1054 | 1050 |
| char | 0.156 | 1054 | 1050 |

本仓基腿（`chemicalProperties.species.*.thermal`）：wood `2400 / 0.25`，intermediate 与 char `1500 / 0.2`；
`solid.rho 630` + `porosity 0.4`（⇒ 骨架 1050）。

### 2.1 换算：OF 里 (1−ε) 两端抵消

`porousGasificationMedia/pyrolysisModels/pyrolysisModel/volPyrolysis/volPyrolysis.C:159,166-171,217`：

```
composedK = K_ * (1 - porosity_)             // 扩散项
rhoCp     = rho_ * Cp() * (1 - porosity_)    // 容量项
fvm::ddt(rhoCp, T_) - fvm::laplacian(composedK, T_) == chemistrySh - heatTransfer - heatUpGas + radiationSh
```

⇒ (1−ε) 在两端同时出现、互相抵消，OF 的**有效**扩散率是

$$\alpha_{\text{OF}} = \frac{K}{\rho\,C_p}=\begin{cases}0.341/(1050\times1800)=1.804\times10^{-7}&\text{wood}\\0.156/(1050\times1054)=1.409\times10^{-7}&\text{char}\end{cases}\ \mathrm{m^2/s}$$

本仓 kernel 的 DERIVED 分支是 `α = k/(cp·rhos_ref)`，分母 `rhos_ref` = **表观**密度 630（`src/LBM/LBM_ax/_step_sources.py:733`，
`rhos_ref` 在 `src/LBM/LBM_ax/_io.py:171-176` 由 `set_porous_solid` 拷入，`src/LBM/LBM_ax/_core.py:1137-1145` 声明）。
要在 630 的分母下落回同一个 α，必须喂 **`k_bulk = K_OF·(1−ε)`**：

| 组分 | 应填 conductivity | 应填 capacity | 得 α | 与 OF 差 |
|---|---|---|---|---|
| wood | **0.2046** = 0.341×0.6 | **1800** | 1.804e-7 | 0 |
| char / intermediate | **0.0936** = 0.156×0.6 | **1054** | 1.409e-7 | 0 |
| （本仓现值）wood | 0.25 | 2400 | 1.653e-7 | −8.4 % |
| （本仓现值）char | 0.2 | 1500 | 2.116e-7 | **+50 %** |

### 2.2 三个坑

1. **不能把 OF 的 K 直接塞进 630 分母**：`K/(cp·630)` 给 3.0e-7，比 OF 高 67 %。
   早前那族"OF 物性"腿 `configs/ax_ofcp_T{633,688,736,783,831,879}_suth.yaml` 正是这么写的，
   **它的读数不能当"OF 固相物性"引用**（若要复用，先把 conductivity 乘 (1−ε)）。
2. **不要再用 `rhos`（瞬时表观密度）做分母**：热解消耗质量后它从 630 掉到 95（−85 %），
   α 会放大 8.5 倍，实测 879 K 的 te50 因此从 136.7 s 掉到 105.2 s（`ax_T879_alpha_ab_const_vs_derived` 那一对）。 已改成冻结参考密度 `rhos_ref`（`tests/axisym/test_ax_solid_k_species.py` 的极性同时翻成
   "烧掉 80 % 骨架 α 不变"）。
3. **ρ·cp 的量级差**：本仓 630×2400 = 1.512e6 J/(m³·K)，OF 的等效值 1050×0.6×1800 = 1.134e6
   ⇒ 我们**高 33 %**。这是"升温快慢"的直接杠杆，和 §3 的辐射一起解释全温区偏差。

## 3 换热与辐射：一个一致、一个不同

| 项 | OF | 本仓 | 判定 |
|---|---|---|---|
| 气固对流 | `heatTransferModel constCONV`，`h 2.0`、`SAV 1e5`（注释 `order of magnitude from Wu2020`） | `exchangeCoef 2.0`、`exchangeSurface 1e5` | ✅ 一致 |
| 辐射 | `heterogeneousP1`：`a = 0`，`as = 0`，`borderAs = 180 1/m`，`borderL = 1.5e-3`，`E = 0` | 表面壳层 `ε·σ(T⁴−T_amb⁴)`，`emissivityUdf = 0.7 + 0.22·min(max((T−450)/100,0),1)` | ❌ **不同模型** |
| 气相热力学 | `janaf` + `sutherland` + `perfectGas` | NASA-7 + Sutherland | ≈ 等价（cp 差 <2 %） |

`borderL*borderAs` 的组合是 OF 用来"匹配实验升温速率"的等效发射/吸收强度：`1.5e-3 × 180 = 0.27`。
本仓的 ε ramp 在 879 K 取 0.92，两者不是同一个物理量，**只能通过 A/B 对比升温曲线**来对齐（未做）。

## 4 气相、几何、时间

| 项 | OF | 本仓 final_u01 族 |
|---|---|---|
| 单元数 | 轴对称 3° 楔形，4180 格；球 332 格 | 53×300 = 15900 格；球 281 格（`solid>0`） |
| 球半径 | R = 0.0127 m | 同 |
| 域 | blockMesh 顶点 ±26 → ±37 mm，z ±150 mm | r 53 mm，z 300 mm，球心 z = 0.150 |
| 初值 | 球内 T = 305 K、Ts = 305 K，球外 879 K；`ε₀ = 0.4` | 同（`T0 = 305`，`porosity 0.4`） |
| 入口 | `save879/T` 给 879 K，速度由浮力/产气驱动（无强制入口） | `velocity [0, 0.010]`（Zuk Table 10 实测，P7 忠实化） |
| 时间 | `endTime 400` s，`deltaT 1e-3`（adaptive），写 5 s | `endTime` 500–1500 s（按档），DT 5e-3 |

## 5 本仓落点与待办

- ✅ 动力学（A/Ea/计量/ΔH）、气固换热（h/SAV）、几何与初值：**已对齐**。
- ✅ **固相 k/cp： 已按 §2.1 提升进生产基准**（用户裁定：「虽然它不是杠杆，但这是矫正过的参数，
  因此需要写在基准里面，后续变参数都在这个版本上变」）。落地到
  `configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml`：
  `wood {capacity: 1800, conductivity: 0.2046}`、`intermediate`/`char {1054, 0.0936}`，
  且 `thermalPropertiesSolid.thermalDiff` 的常数参考值改为 `1.8042328042328043e-07 = 0.2046/(1800*630)`。
  两条扫描族（`final_u01_*`、`constalpha_u01_*`）已从新基准重新生成（`--check` 6/6 OK），旧读数只作历史。
- 📌 验证腿 `benchmarks/park3_ax/ofprops_879/ax_T879_ofprops.yaml` 从此**等于基准**（保留作证据：
  te50 105.9 → 107.2 s，中心温度 100 s +48 K，见 `data/ax_T879_ofprops_vs_baseline.txt`）。
- ❌ 辐射：模型不同（P1 + `borderAs` vs ε 壳层），需要单独的等效/实现工作，是当前**最大未对齐项**。
- 📌 已知未修：`configs/ax_ofcp_T*_suth.yaml` 那族固相 K 口径错（§2.2 坑 1），若要复活必须先修；
  且那族在 的新基准之后**整体过时**（基准现在已是 OF 口径）。

## 6 复现命令

```bash
# 重建 OF 固相物性腿（幂等）
.venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_leg_maker.py
.venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_leg_maker.py --check

# 跑该腿（等前序扫描结束后自动开始）
.venv/Scripts/python.exe scripts/experiments/ax_ofprops_879_runner.py \
    --after-log runs/gridconv_fine_scan.log

# 与本仓基腿的差异（应只有 name、四个输出路径、一行 ofprops 注释、三个 thermal 行）
git diff --no-index --unified=0 \
  benchmarks/park3_ax/final_u01/ax_T879_final_u01.yaml \
  benchmarks/park3_ax/ofprops_879/ax_T879_ofprops.yaml
```
