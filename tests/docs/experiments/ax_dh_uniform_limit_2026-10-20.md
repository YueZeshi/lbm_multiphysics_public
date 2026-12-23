# ax 均匀入流 darcy-high：阻力上限与 1 mm 堆积床可行性（）

> **勘误（同日补测，R72 正文不回写）**：§4 对 Q2 的归因（「阻力天花板 + DT 是唯一杠杆」）已被 **§7** 修正。
> 新证据：崩与**产气无关**（A=0 与有化学的密度序列逐位相同）、与 **darcy-high 车道无关**（该模型自己装车道，
> `basic.*` 两个开关是空转）；首发现象是**入口面与外壁的角点质量堆积**。Q2 的可用结论见 §7.4。

> 分支 develop | 求解器 LBM_ax（轴对称，AB 流送，BGK，cpu）| 本机 Windows 原生
> 基座配置 `benchmarks/park3_ax/ax_T736_park3_test1.yaml`（Park-3 25.4 mm 干木球 macro-TGA）
> 生成/汇总脚本：`scripts/experiments/create_ax_dh_uniform_probe.py`、
> `scripts/experiments/summarize_ax_dh_probe.py`（读数落库 `benchmarks/park3_ax/dh_uniform_probe/probe_metrics.json`）

## 1 问题

用户问两件事：

1. `porousModel: darcy-high` 的格式**最高支持多大的阻力**（`darcy` 系数）？
2. 用 **1 mm 生物质颗粒堆积**的床，能不能算？

## 2 阻力的无量纲量：β 及其与 dx 无关

darcy-high 车道的阻力强度只在核内的无量纲

```
beta = eps * mu_lu(T) * coefDarcy
mu_lu   = nu_SI(T) * DT / dx^2        (src/LBM/LBM_ax/_flow.py:327 _mu_lu, SUTHERLAND 分支)
coefDarcy = Dc_SI * dx^2             (src/LBM/LBM_ax/_io.py:2979 set_poro_Darcy)
=> beta = eps * nu_SI(T) * DT * Dc_SI      <-- dx 完全约掉
```

**这条恒等式是本次最重要的结构性事实**：加密网格对降 β 无用，唯一杠杆是 **DT**（β ∝ DT 线性）。
在 T = 736 K：ν_SI = 1.67212e-06·736^1.5/(736+170.672) = **3.682e-5 m²/s**，ε = 0.4，
故 β = 1.4729e-5 · DT · Dc。

**口径陷阱（日志里打出来的 β 偏高约 10 %）**：`app.py:1113 _log_drag_lane` 的 β 用 `lb.visco` 标量算，
而 sutherland 路径下这个标量**一直停在构造缺省 1/6 LU**（loader 的 sutherland 分支从不调
`set_viscosity`），核内读的是 `_mu_lu(T)`。本报告的 β 一律按 736 K 重算，日志/警告里的 β 不要直接引用。

darcy-high 的积分是精确指数 `w = (1 - exp(-beta)) / beta`（`_flow.py:733-738`），β → ∞ 有界，
所以**车道本身没有代数上限**——下面的上限全部来自「放气 vs 压力排出」的耦合。

## 3 实测（54×300，DX = 1e-3 m，Park-3 基座，endTime 250 s 除注明）

| 腿 | Dc (m⁻²) | DT (s) | β@736K | 结局 |
|---|---|---|---|---|
| `dh_2e7_dt5m3` | 2e7 | 5e-3 | 1.47 | 跑完 250 s：转化率 100 %，tmax 743.7 K，char 9.512e-4 kg，逸出挥发分 4.432e-3 kg |
| `dh_5e7_dt5m3` | 5e7 | 5e-3 | 3.68 | **首个 NaN t = 155 s**（`V: NaN/Inf at (0,148)`），转化率 94.66 % |
| `bed1mm_dt5m3` | 1.0125e9 | 5e-3 | 74.6 | **首个 NaN t = 53 s**（`RHO: range [1.000, 102.437]`），转化率 8.7 % |
| `bed1mm_dt1m4` | 1.0125e9 | 1e-4 | 1.49 | **NaN t = 0.01 s（step 100, (0,0)）** |
| `dh_2e7_dt1m3` | 2e7 | 1e-3 | 0.29 | **NaN t = 1 s（step 700, (0,215)）** |
| `lane_only_dc1e12` | 1e12 | 5e-3 | 7.4e4 | 跑完 20 s，vmax 0.0567、tmax 1643 K（见 §5 注意事项） |

失稳形态与 的扫描一致：T 越过 783 K 后放气突增，密度被压力载体抬起来，V 先 NaN。

## 4 结论

**Q1（darcy-high 最高阻力）**
- 格式/车道：**无上限**（精确指数积分，β = 7.4e4 的腿也跑得动，vmax 仍 0.0567）。
- 带热解的算例（Park-3 基座，DT = 5e-3）：**Dc = 2e7 m⁻²（β ≈ 1.5）通过 250 s；
  Dc = 5e7（β ≈ 3.7）在 155 s 崩**。⇒ 实测天花板 **2e7 m⁻²**，建议工程上限取 **1e7 m⁻²（β ≈ 0.74）**，
  与 `ax_T736_darcy_high_sweep.md` §8 的「β ≲ 1.1」一致。

**Q2（1 mm 生物质堆积床）**
- Kozeny-Carman：k = d²ε³/(180(1-ε)²)，d = 1e-3、ε = 0.4 → k = 9.877e-10 m²，
  **Dc = 1.01e9 m⁻²**（Ergun 常数 150 给 1.185e-9 → 8.4e8，故带宽 0.84–1.01e9）。
- 这是天花板的 **~50 倍**。直接算的实测结果：DT = 5e-3 时 t = 53 s 崩（转化率仅 8.7 %）。
- 唯一能降 β 的杠杆是 DT，但 **DT 在本配置族里目前不可用**（§5）。⇒ **现在算不了 1 mm 床**。

## 5 关键否证：小 DT 启动失稳（与阻力无关）

- `ax_ctrl_dt1m3.yaml`（test1 原样，darcy 仍 6e10，仅 DT → 1e-3）：NaN at step 700 (0,215)。
- `ax_ctrl_dt1m4_lowdrag.yaml`（bed 几何 + **darcy 降到 1e3** + 化学保持开启，DT = 1e-4，0.5 s）：
  **仍 NaN at step 100 (0,0)**，149 条 NANCHECK。
  ⇒ 小 DT 失稳**不是阻力造成的**，是基座在小 DT 下的启动缺陷（0.01 s 就崩，物理上还什么都没发生）。
- `ax_ctrl_dt1m4_nodrag.yaml`（再关 `module.chemistry`）：同样 NaN，但这条**对照无效**——关化学会让
  mixture 热物性读不到物种场（日志 `Sampling 'wood.S': Unknown field`），不能作为「无化学」证据。
- 另注：`lane_only_dc1e12` 设了 `module.chemistry: false` 却仍有 tmax 1643 K ⇒ **该键并没有真正关掉化学**，
  引用「无化学」结论时必须先看 tmax。

**所以 1 mm 床的三条出路都还没通**：(a) 修小 DT 启动缺陷；(b) 换一个能真正排出热解体积的压力载体
（`pyroVolumeProjection` 在 54×300 上 Jacobi 不收敛，见 `configs/ax688_proj_on_probe.yaml` 注释，不可靠）；
(c) 若只需要时间历程，用 **lumped Dc ≈ 1e7** 当作「等效床」，但必须声明这不是 1 mm 分辨率，
床内压降与颗粒尺度梯度都没有被解析。

## 6 复现

```
.venv/Scripts/python.exe scripts/experiments/create_ax_dh_uniform_probe.py          # 生成全部腿
.venv/Scripts/python.exe -m cli --config benchmarks/park3_ax/dh_uniform_probe/ax_<tag>.yaml --skip-preflight
.venv/Scripts/python.exe scripts/experiments/summarize_ax_dh_probe.py --json benchmarks/park3_ax/dh_uniform_probe/probe_metrics.json
```

日志与场次在 `runs/benchmarks/park3_ax/dh_uniform_probe/<tag>.log`（未入库）。
## 7 勘误与补测（同日，A=0 / 装车道 / 低入口 / 角点定位）

### 7.1 darcy-high 车道本来就已经装上了（纠正 §5 的配置解读）

- `initialCondition.solid.porousModel: darcy-high` 会**自己装车道**。`runs/benchmarks/park3_ax/dh_uniform_probe/bed1mm_dt5m3.log:72`：
  `drag lane (effective after arming): porousModel=darcy-high poro_model=3 seedCompensation=True exactExponential=True darcy=1012500000.0`
  —— 尽管同一份日志第 4 行回显的是 `dragSeedCompensation : False`（那是 `basic.*` 的**输入**值，
  `app.py` 的 "drag seed compensation: False" 也是输入回显；第 72 行才是**生效**车道）。
- 把 `basic.dragSeedCompensation` / `basic.darcyExactIntegrator` 也设 true（`create_ax_armed_probe.py`），
  轨迹与不设**逐位相同**：化学腿都是 993 条 NANCHECK、末行都是 `vmax=-1e10 / tmax=735.9999947249889`；
  A=0 腿都是 15 条 NANCHECK、`vmax 0.06663490831851959 / tmax 1973.228806257248`。
  ⇒ `basic.*` 两个开关对 darcy-high **空转**；`arm_darcy_high_lane` 是给不写 `porousModel` 的算例用的入口。

### 7.2 不产气照样崩（三段逐位相同的证据）

| 腿 | 化学 | 端口条件 | 60 s 窗口结局 | 关键读数 |
|---|---|---|---|---|
| `bed1mm_dt5m3`（250 s） | 开 | u = 0.01 | NaN @ step 20300（t=101.5，(0,240)） | 993 条 NANCHECK，转化率 8.7 % |
| `nogas_dc1e9_dt5m3` | **A=0** | u = 0.01 | 跑完 60 s，但 rho 已失控 | step 10600 RHO 102.437 → 106.817 → 111.384；tmax 1973 K |
| `armed_nochem_dc1e9` | A=0 + 两个 basic 开关 true | u = 0.01 | 同上，**逐位相同** | 同 15 条 NANCHECK、同 tmax/vmax |
| `nogas_dc1e9_u0` | A=0 | **u = 0** | 干净 | 0 条 NANCHECK，vmax 1.85e-06 |
| `nogas_dc1e9_u1m3` | A=0 | **u = 0.001** | **跑完 60 s 且干净** | 0 条 NANCHECK，vmax 0.00563，tmax 802.6 K，角点 rho 1.383 |

- 不产气的做法：`create_ax_nogas_probe.py` 把 `M1_wood_to_tar` / `M2_wood_to_intermediate` / `M3_intermediate_to_char_gas`
  三条 `rate-constant: {A: ...}` 全改 0.0（文本手术，R50）。这**不是** `module.chemistry: false`
  （§5 已证它既没关化学、又破坏 mixture 物性读取），是有效的无化学对照。
- **逐位相同**的硬证据：三腿 step 10600 的 `RHO: range [1.000, 102.437]` 连后两档 106.817 / 111.384 都一致；
  `wood_S_global_integral.csv` 在 A=0 腿恒为 `5.5595827103e-01`（60 s 不动），化学腿到 55 s 才变 `5.5595821142e-01`。
  ⇒ 崩之前化学的相对进展只有 ~1e-7 量级，**rho 的指数增长（e-fold ≈ 12 s）不是放气推的**。

### 7.3 首发点在入口面与外壁的角点（本报告最重要的新事实）

- 场定位（`_tmp/inspect_vts.py`，读 `*.vts` 的点数据 + rho argmax 坐标）：
  - 床腿 t = 60 s：`solid` max 0.6、`rho` min 0.9996 / **max 184.069**，argmax 坐标 **[0.0535, 0, 0]** = 外壁 r = R 与入口 z = 0 的交点；
  - 干净球腿 `dh_2e7_dt5m3` t = 250 s：`rho` max **1.1507**，**同一个角点**。
  ⇒ 角点是两套配置共同的弱区；床堵住管子后放大 100 倍以上。
- 角点 rho 184 的绝热压缩温度量级 305·184^0.4 ≈ 2500 K，与 A=0 腿实测 `tmax 1973 K` 同量级
  ⇒ **高温是压缩来的，不是放热反应**（A=0 腿一焦耳反应热都没有，tmax 仍 1973 K）。
- 入口降到 1 mm/s（1/10）后角点 rho 只到 **1.383**、`tmax 802.6 K`、干净跑完 60 s；
  （ρ−1）从 183 掉到 0.38（约 480 倍）而 u 只降 10 倍 ⇒ 角点堆积随入口通量超线性增长。
- 入口置 0（`u0` 腿）完全干净 ⇒ 驱动量确实是**入口通量**，不是化学、不是阻力系数。
- 机制（待专门门验证）：入口面（固定速度）与无滑移外壁在角点单元格上争夺同一批分布函数，质量在那里只进不出；
  速度钳位（`src/LBM/LBM_ax/_flow.py:2309 limit_velocity_axial`，`VELOCITY_LIMIT = 0.3`）又限制了泄压速度。

### 7.4 Q2 的修正答案

> **勘误（同日 18:30，以 §8 为准）**：本节「入口降到 0.001 m/s 就干净」**撤回**——那条腿不是干净，是慢发散
> （p50 1.013→1.138、max 1.19→1.59，t=20→60 s）。§7.2 表格里「跑完 60 s 且干净」同样作废。

- 1 mm 床（Dc = 1.01e9）在**基座入口 0.01 m/s** 下：不产气也崩（53 s 起 rho 指数增长，101 s NaN）。
  **不是**阻力天花板，也**不是**产气。
- 同一张床把入口降到 **0.001 m/s**：60 s 干净（角点 rho 1.38）。所以「1 mm 床能不能算」的正确答案是
  **入口通量足够小时能算**，而不是「Dc 必须 ≤ 2e7」。
- 还没测：`u = 1e-3 + 化学 + 800 s` 的长腿（本次只跑了 60 s 的无化学腿），以及角点处理改动后是否恢复 0.01 m/s 的可算性。
- 仍然成立：β = ε·ν_SI·DT·Dc 与 dx 无关（§2），所以「加密网格算 1 mm 床」依然无效。

### 7.5 与 §4 冲突的旧结论（以本节为准）

- §4「带热解天花板 2e7 m⁻²」只在 **化学开 + u = 0.01** 这条切片上成立；A=0 时 1.0125e9 也能跑完 60 s（但场不物理）。
- §4「DT 是唯一杠杆」对 β 仍成立；§5 的小 DT 启动失稳与阻力无关，现在有独立佐证（u=0 腿干净）。
- §5「`module.chemistry: false` 能当无化学对照」**作废**：改用 A=0 文本手术（本节 7.2）。

## 8 勘误（同日 18:30）：`nogas_dc1e9_u1m3` 不是干净，是慢发散

- 60 s 窗口里确实 **0 条 NANCHECK**，但密度仍在单调上升，只是时间尺度被拉长。rho 分位
  （`_tmp/rho_pct.py` 读 `.vts` 点数据）：

  | t (s) | p50 | max |
  |---|---|---|
  | 20 | 1.0133 | 1.1938 |
  | 40 | 1.0641 | 1.3828 |
  | 60 | 1.1380 | 1.5867 |

  max 40 s 内 1.19 → 1.59（≈ +0.01 /s）且 p50 同步在涨（1.013 → 1.138）⇒ **整个床区在憋压**，
  角点只是先饱和的地方。照此外推，这条腿只是还没到 NaN，不是稳态。**「1 mm 床在小入口通量下能算」撤回。**
- 唯一真正干净的对照是 `nogas_dc1e9_u0`（u = 0）：0 条 NANCHECK、vmax 1.85e-6。
- 稳态 Darcy 平衡要多少格子密度降（1D、忽略惯性与黏性，`c_s² dρ/dz = -β u_lu`）：

  `Δρ ≈ 3·β·u_lu·N_bed`，β = 74.5、N_bed = 100 格（0.10 m / 1 mm）

  - u = 0.01 m/s：Δρ ≈ **1.1e3**
  - u = 0.001 m/s：Δρ ≈ **1.1e2**

  弱可压载体能容的 Δρ/ρ 是 ~1e-2 量级 ⇒ 床要的压强是载体的 **10⁴–10⁵ 倍**。这个数跟
  `docs/design/ax_nonisothermal_variable_density.md` §2.2 记的容量比 1.53e7 是同一件事。
- 物理侧并不大：`Δp = μuL/k = 56 Pa`（u=0.01）/ 5.6 Pa（u=0.001），即 5.5e-4 / 5.5e-5 atm。
  ⇒ 卡点**不是**物理压强大，也不是阻力天花板或者产气，而是求解器里并存两个压强标度
  （热物理侧 `p_phys = ρ_lat·P0`，动力学侧 `p_lat = c_s²ρ_lat`）；可压缩分布函数用的是同一套
  `c_s` 与同一个 `p ∼ ρc_s²` 归一，**改不了这个比值**。评估见
  `docs/design/compressible_lbm_feasibility.md`。


