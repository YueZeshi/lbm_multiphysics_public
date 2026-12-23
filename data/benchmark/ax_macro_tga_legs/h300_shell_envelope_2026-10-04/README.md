# 壳面热输入链：那条「壳面亏空 65 K」是探针口径，不是模型缺陷（）

判决台（全部入库，判决可复现）：

- 腿驱动 `scripts/experiments/ax_shell_envelope_leg.py`（`SimulationRunner` 全路径，
  checkpoint 每 50 物理秒）
- 读数器 `scripts/experiments/ax_shell_envelope_vs_reference.py`（纯 numpy、零 JIT、
  五道自检）
- 单步/多步能量审计 `scripts/experiments/ax_surface_budget_step.py`（读求解器自己写下的场）
- 门 `tests/misc/test_ax_shell_envelope_attribution.py`（只读本目录的 JSON）

| 项 | 值 |
|---|---|
| 码树 | `a8bfe3ff` + 本分支（`feat/ax-shell-heat-input-chain`）|
| 配置 | `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml` |
| 覆写 | `porousModel=darcy-high` + `darcy=6.0e10`（忠实达西；其余吃当前缺省：gasState + derived κ + Eq.15 发射率）|
| 窗口 | 500 s = 100 000 步 @ DT = 5e-3，11 个 checkpoint |
| 读数 | `shell_envelope.json`、`budget_radonly_t{10,50,200}s.json` |

---

## 1. 判决一：亏空是探针口径差（C 类），不是 A 类缺陷

h300 家族一直拿**一个**固相格 `TS_surface` = (0,162)（球顶 +z 极）与 Park 的**一支**
表面热电偶对比，把差读成「壳面亏空 65 K / 82 K」。本轮量了三件事：

**(a) 那个探针恰好落在颗粒表面的最冷点上。** 自检 `probe_is_coldest` 在 11/11 个时刻
成立：`TS_surface` 与「最外圈最冷格」的差 ≤ 8 K，而与「最外圈平均」的差是

| t (s) | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|
| 探针 − 外圈平均 (K) | **−74.4** | **−62.5** | **−41.6** | −25.5 | −17.0 | −13.8 |

**「65 K 亏空」在模型内部被完整复现为探针几何偏移**（−74 / −62 K @ t = 50 / 100 s）。

**(b) 颗粒表面的极向展布远大于那个偏移。** 外圈按极角分 30° 桶后的均温差
（θ=0 为下游顶极，θ=180 为迎风底极）：

| t (s) | 50 | 100 | 150 | 200 | 250 | 300 | 350 |
|---|---|---|---|---|---|---|---|
| 最冷桶 (0–30°) | 425.3 | 515.6 | 581.2 | 616.5 | 632.8 | 644.5 | 668.4 |
| 最热桶 (120–150°) | 652.6 | 671.4 | 677.4 | 680.3 | 682.3 | 684.7 | 687.2 |
| 展布 (K) | **227.3** | **155.8** | 96.2 | 63.8 | 49.4 | 40.2 | 18.8 |

θ=0–30° 恒为最冷、120–180° 恒为最热 ⇒ **迎风/背风不对称**，不是数值噪声
（A6 台账「迎风−尾流 +142 K」在当前树的同一现象，更大）。

**(c) 同口径重比后，壳面并不亏。** 外圈平均 vs Park 表面值：

| t (s) | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| LBM 外圈平均 | 484.7 | 562.0 | 609.9 | 635.2 | 648.4 | 659.4 | 676.9 | 686.7 | 690.8 |
| Park 表面 | 530.0 | 589.0 | 614.0 | 639.0 | 647.0 | 656.0 | 662.0 | 665.0 | 671.0 |
| 差 | −45.3 | −27.0 | −4.1 | −3.8 | +1.4 | +3.4 | +14.9 | **+21.7** | **+19.8** |

⇒ **t = 150–300 s 落在 ±5 K 内**（这才是可以对标的窗口）；t < 100 s 仍低 27–45 K；
**t ≥ 400 s 反号高 20 K**（新问题，见 §4）。

## 2. 判决二：辐射通道对闭式解；固相多出的 60–85 % = 台账 **A2**（ 结案）

> ⚠ **本节在 晚被改判过一次**：初版把这个比值读成「新发现的、机理未明的
> 固相能量注入」，并登记为开放项。结案是：**它就是台账 A2**，不是新缺陷。
> 证伪与证据见 §2.3 / §2.4。

### 2.1 通道级：辐射站点是准的

`P_rad` 用核内同一约定（`radiation_surface` 存 `S/V·dx`，用时除回 `dx`）复原：

```
t = 0 s:  LBM P_rad/A = 8549 W/m2
         解析 eps(305 K)=0.70 · sigma·(688^4 - 305^4) = 8541 W/m2     差 0.1 %
面积恒等式 |Σ(S/V)·V − 4πR²| / 4πR² = 4.6e-08
```

单步审计进一步证明**辐射站点本身没有多也没有少**：把相间交换关掉
（`exchangeCoef=0`）、让辐射成为唯一源，200 步内 `Σ TS_dS·ΔE` 与闭式功率一致到 0.3 %
（t=50 s：12.58 W vs 12.62 W）。

### 2.2 但固相实得的能量多出 60–85 %

同一批审计读的是**求解器自己写下的场**（不是我的重建）：

| t (s) | 闭式 P_rad | `Σ TS_dS` 能量 | 固相储能率 `dE/dt` | **比值** |
|---|---|---|---|---|
| 10 | 15.36 W | — | 28.28 W | **1.848** |
| 50 | 12.62 W | 12.58 W | 21.72 W | **1.727** |
| 200 | 6.23 W | — | 9.40 W | **1.612** |

逐步 `dE` 的峰峰只有 1.2e-3 J（±0.4 %）⇒ 这是**系统比例**，不是噪声；
比值随场变平而下降 ⇒ 与**梯度**相关，不是常数偏置，也不是容量口径
（容量口径会给常数比）。

### 2.3 排除项

- **D2Q5 输运在均匀场下守恒**：把两个源都关掉（`exchangeCoef=0` +
  `emissivity: 0` + **删掉 `emissivityUdf`**）跑 100 s，储能漂移
  **+0.0177 %**（f32 量级）⇒ 输运本身不是账外的来源。
  ⚠️ **这条排除本身有边界**：均匀场下守恒是恒等式（仓规「均匀场守恒门可以是
  恒等式」），**没有**在梯度场上测过输运守恒。
- **辐射面积/发射率/单位链**：见 §2.1，0.1 % 与 4.6e-08。
- **相间交换不是账外项**：`exchangeCoef=0` 时比值反而更大（1.73 vs 1.54 全源）。

### 2.4 判决：这 60–85 % 是台账 **A2**（不是新缺陷）

**A2 = 输运不变量与焓不是同一个量。** mode-20 的逐链接交换守恒的是 `Σ r·φ`
（`H = r·g`），而固相焓是 `Σ ρ·cp·T·dV`。PLIC 割格让 `rhos` 在表面跨 **6…630**
（105.8×），于是**在 rhos 不同的格之间搬运温度会改变焓和、却不改变输运不变量**。
这正是 `test_ax_radiation_closure.py::test_radiation_energy_budget_closes_in_physical_enthalpy`
那条**早已 xfail 登记**的腿（其 reason 记着小夹具读数 1.13…1.32；生产读数
1.61…1.85，是同一机制在真实配置上的幅度）。

三枚新门把「不是别的机制」钉死（`tests/axisym/test_ax_ts_gradient_energy_conservation.py`，
slow 道 9 项）：

| 腿 | 读数 | 说明 |
|---|---|---|
| 梯度场、零源、零边界源 | `rel_drift` = 2.19e-5 / 1.38e-5 / 1.08e-5（300 步，d_lu 8.27e-4 / 5e-2 / 2e-1） | **输运在梯度场上守恒**（~1e-8/步），补上了 §2.3 初版指出的那条边界 |
| 均匀场 + 均匀源 | 应用比 **1.000046** | dS→宏观温度 1:1 |
| 均匀场 + 局部源 | 逐格比 **0.999892 … 1.000116** | 局部化不是放大器 |
| 梯度场 + 局部源（生产构型） | `rel_excess` = **2.14e-5** | 两者同时在场也不漏 |

⇒ 唯一能同时满足「输运守恒」与「焓多出 60–85 %」的解释就是**守恒量的权重与焓的
权重不同**，即 A2。**因此本节不再是开放项**；A2 本身的修法（以能量作输运量 /
容量加权传导率 + 割格源按接收容量重标定）仍是研究级未做项。

## 3. 真正的残差在核部，不在表面

同一条腿的球心 (0,150)：

| t (s) | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 500 |
|---|---|---|---|---|---|---|---|---|
| LBM 球心 | 396.2 | 484.3 | 557.1 | 621.1 | 675.0 | 673.9 | 685.1 | 696.6 |
| Park 球心 | 382.0 | 421.0 | 480.0 | 516.0 | 565.0 | 601.0 | 624.0 | 626.0 |
| 差 | +14.2 | **+63.3** | **+77.1** | **+105.1** | **+110.0** | +72.9 | +61.1 | +70.6 |

表面同口径已达标，**球心在 t = 150–400 s 高 60–110 K**，且 t = 300 s 起球心
（675 K）已高于外圈平均（659 K）——放热点火比实验早约 300 s（实验 600 s 前后才冲到
721 K）。这与质量账 `char/实验 = 0.848`（剩得太少 = 转化太快）方向一致。
**A2 是这条的最强候选解释**：薄割格按邻居满容量吸收再回吐，表层先多拿热、
再向内传，球心因此系统性偏热。**注意 A2 本身已被量化到 1.6–1.85 倍，但它
是否就是球部偏差的完整解释仍未验**（见 §4 第 1 条）。

## 4. 未结（登记）

1. **A2 是否是球部 60–110 K 偏热的完整解释**（§3）。机制已具名、幅度已量化
   （1.6–1.85 倍），但「表层多拿的那部分热有多少真的传到球心」未做端到端对账：
   判决路径 = 在同一腿上把 A2 关掉（需要一条能逐格按接收容量重标定割格源的 opt-in
   旋钮）再重跑球心曲线，或反过来做「A2 幅度 → 球心温差」的解析传递估算。
2. **A2 本身的修法**（以能量作输运量 / 容量加权传导率 + 割格源按接收容量重标定）
   = 研究级未做项，登记在 `test_ax_radiation_closure.py` 那条 xfail 的 reason 里。
3. **迎风/背风 227 K 表面展布**是否物理：多孔球内部产气 ⇒ 迎风进气、顶极出气，
   顶极见到的是被冷却过的流出气。需要一条独立判据（可与 A6 合并）。
4. **t ≥ 400 s 表面高 20 K**（新号，方向与旧结论相反）。
5. **`thermalDiff: derived` 让宿主算不出 TS 的 d_lu** ⇒ 径向-FV 子循环对固相不再
   自动武装（腿启动时响亮告警）。本族 d_lu ≈ 8.3e-4 ⇒ m 本来就是 1，**当前无数值
   后果**，但保护没了：DT 抬高一档就无人拦。

## 5. 复现

```
# 表面包络阶梯（500 s）
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_shell_envelope_leg.py \
    --tag shellprobe --seconds 500 \
    --set initialCondition.solid.particle.porousModel=darcy-high \
    --set initialCondition.solid.particle.darcy=6.0e10
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_shell_envelope_vs_reference.py \
    --ckpt-dir _tmp/ckpt_shell_shellprobe \
    --json data/benchmark/ax_macro_tga_legs/h300_shell_envelope/shell_envelope.json

# 固相能量审计（辐射单源，200 步累积）
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_surface_budget_step.py \
    --seconds 50 --audit-steps 200 \
    --set initialCondition.solid.particle.exchangeCoef=0 \
    --set initialCondition.solid.particle.porousModel=darcy-high \
    --set initialCondition.solid.particle.darcy=6.0e10 \
    --json data/benchmark/ax_macro_tga_legs/h300_shell_envelope/budget_radonly_t50s.json

# 闭源输运守恒（均匀场，边界见 §2.3）
PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/ax_surface_budget_step.py \
    --closed --seconds 100 --drop initialCondition.solid.particle.emissivityUdf \
    --set initialCondition.solid.particle.emissivity=0 \
    --set initialCondition.solid.particle.exchangeCoef=0 \
    --set initialCondition.solid.particle.porousModel=darcy-high \
    --set initialCondition.solid.particle.darcy=6.0e10

.venv/Scripts/python.exe -m pytest tests/misc/test_ax_shell_envelope_attribution.py
```

⚠ 本机两条环境限制（与判决无关）：① 进程在 `_tmp` 下新建文件/目录被拒，
本目录的 JSON 由 `scripts/experiments/*` 在提权下写出；
② `%TEMP%` / `tmp_path` 家族 PermissionError，故门模块不写任何临时文件。