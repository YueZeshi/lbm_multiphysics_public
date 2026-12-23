# Handoff 三阶段阶梯复现（第三部分）：leg-3 热解点火跑通

- 日期：
- 树：`develop` @ `bc9c2687`（工作树含 `fix/ax-fused-scalar-body-scatter-race` 的本地修复）
- 前两份报告：[`handoff_850mm_bed_ladder_repro.md`](handoff_850mm_bed_ladder_repro.md)、
  [`handoff_850mm_bed_ladder_repro_part2.md`](handoff_850mm_bed_ladder_repro_part2.md)
- 图：[`handoff_850mm_bed_ladder_leg3_timeseries.png`](handoff_850mm_bed_ladder_leg3_timeseries.png)

结论先说：**阶梯三阶段（纯流场 → 传热 → 热解）全部跑通；leg-3 首次在完整 850 mm
石英棉/生物质/石英棉夹层上看到 wood 完全转化、char 生成**，且无 NaN、无负密度。

---

## 0. 交接文档点名的三个配置，实际能不能跑

交接文档 `_tmp/legacy_import/untracked_progress/docs/handoff_biomass_pyrolysis_simulation.md`
（Phase 1/2/3，行 116–172）点名 `configs/studies/packed_bed_biomass_{flow_only,heat_ramp,full_pyrolysis}.yaml`。
这三份在仓里存在（从旧 lbm 树 `1948f7067` 取回），逐份实测：

| 配置 | 加载 | 致命问题 |
|---|---|---|
| `packed_bed_biomass_flow_only.yaml` | 通过 | `DX=2e-4`、`endTime=10 s`；`nu_LU=1.875` 远超 BGK 稳定界 |
| `packed_bed_biomass_heat_ramp.yaml` | 通过 | 同上 `DX=2e-4`/`DT=5e-3`；3000 s 需 6e5 步 × 32 万格 ≈ 数周 |
| `packed_bed_biomass_full_pyrolysis.yaml` | **失败** | **顶层 `basic:` 键重复**（YAML 第 5 行与第 11 行）⇒ `ConfigCodecError: found duplicate key "basic"`，从未被加载过 |

另外文档给的是 `uv run lbm -c ...`：本仓 `uv run` 会触发 re-sync（AGENTS R02 明令禁止），
CLI 入口是 `python -m cli`。`DX=2e-4` 一层（nr≈66 × nz≈3735）单步就要秒级，600 s 物理时间
不可在会话内完成 —— 这正是 leg-1 只好跑 **1 个停留时间（42.5 s）** 的原因。

→ 因此复现走「同几何、可跑分辨率、当前键名」的自建算例（见 §1），并在 §6 登记与原配置的偏差。

## 1. 本次三个子算例的实际参数

| | leg-1 纯流场 | leg-2 传热 | leg-3 热解（本次） |
|---|---|---|---|
| 配置 | `configs/ax_bed_850mm_leg2_heat.yaml` 的流场版 | `configs/ax_bed850_leg2_corrected.yaml` | `configs/ax_bed850_leg3_coarse_demo.yaml` |
| 网格 | 66 × 3735 | 31 × 1700 | 16 × 850 |
| DX / DT | 2.276e-4 / 2.6281e-3 | 5e-4 / 1.2683e-3 | **1e-3 / 5.0733e-3** |
| 入流 u_in | 0.02 m/s | 0.02 m/s | **0.005 m/s**（保 `Ma=0.0254`） |
| nu_LU | 0.0761 | 0.0761 | 0.0761（同值，`dt ∝ dx^2`） |
| 升温 | — | 15 K/min → 800 K | **300 K/min → 800 K 后恒温** |
| 物理时长 / 步数 | 42.5 s / 161700 | 600 s / 473000 | 900 s / 177399 |
| 墙钟 | 1747 s | 后台 | ≈ 25 min |

降 `u_in` 而不是降 `DT` 的理由：`Ma = u·dt/dx`，`dt` 必须按 `dx^2` 涨才能守住 `nu_LU`，
于是 `Ma ∝ u·dx` —— 粗一倍网格 Ma 就翻一倍。DX=1e-3 + u=0.02 时 Ma=0.1015，
实测约 15k 步即发散到 `rho~1e-12`；`u=0.005` 把 Ma 压回 0.0254 后 177399 步全程稳定。

## 2. Leg-1 纯流场（沿用 读数，PASS）

`runs/ax_bed850_leg1/summary.json`（66×3735，161700 步 = 1 个停留时间）：

| 判据（交接文档行 132–135） | 实测 | 判 |
|---|---|---|
| 压力（密度）沿程下降 | 三层 `d(rho)=2.5745e-2` vs 预测 3.3e-2（−22%）；全域 6.626e-2 vs 6.9e-2（−4%） | PASS |
| 轴心速度最大、符合泊肃叶 | `u_cl/u_mean = 1.99927`（理论 2.0） | PASS |
| 质量守恒 | `M_out/M_in = 1.00125` | PASS |
| 无 NaN / 负密度 | `rho ∈ [1.00000, 1.09539]`，`finite=true` | PASS |

## 3. Leg-2 传热（PASS：床靠气固交换单调升温）

原配置 `configs/ax_bed_850mm_leg3_pyrolysis.yaml` 里 `h_sav = exchangeCoef·exchangeSurface = 1`，
而壁面升温施加在 **thermalFluid** 上 —— 气固交换是固体唯一的进热通道，`h_sav=1` 等于把通道关死
（part2 §2a）。改用仓内标定值（qz 100/100、bio 468/8，即 `h_sav_bio=3744`）后重跑 600 s / 15 K/min
（`runs/ax_bed850_leg2_corrected/log.txt`，日志里是归一化温度，物理值 = 300 + 1000×值）：

| t / s | 壁面气 TF_wall | 床心固相 TS_axis | 滞后 |
|---|---|---|---|
| 456.6 | 414.1 K | 351.5 K | 63 K |
| 532.7 | 433.2 K | 366.7 K | 66 K |
| 600.0 | 450.0 K | 381.4 K | 69 K |

- 判据「床温单调上升、无 NaN、无负密度」：PASS（`rho ∈ [1.00000, 1.49828]`，全程有限）。
- 滞后 ≈ `τ·dT/dt = 237 s × 0.25 K/s ≈ 59 K`，与实测 63–69 K 同量级 ⇒ 交换时间常数 **τ ≈ 237 s**。
- 由该线外推：15 K/min 下床温在 **t ≈ 1820 s** 越过 688 K 点火阈值（壁面 2000 s 到 800 K）。

## 4. Leg-3 热解点火（本次核心，PASS）

命令（可复现）：

```powershell
Set-Location D:/YZS/lbm_multiphysics
& ./.venv/Scripts/python.exe -u scripts/experiments/run_ax_bed850_ignite.py leg3 177399 configs/ax_bed850_leg3_coarse_demo.yaml runs/ax_bed850_leg3_coarse_demo 20000
```

首次在**完整夹层**上看到转化（`runs/ax_bed850_leg3_coarse_demo/records.jsonl`）：

| t / s | TF_wall | TS_axis(z=425) | wood | intermediate | char | tar | syngas |
|---|---|---|---|---|---|---|---|
| 101.5 | 800.0 | 504.0 | 35998.1 | 2.0 | 1.4e-6 | 0.66 | 7.3e-7 |
| 202.9 | 800.0 | 705.8 | 1703.5 | 7517.5 | 1967.3 | 3005.2 | 527.4 |
| 304.4 | 800.0 | 746.7 | **0.0** | 190.8 | 7006.4 | 0.3 | 416.9 |
| 405.9 | 800.0 | 763.0 | 0.0 | 0.2 | 7130.1 | 0.0 | 9.2 |
| 608.8 | 800.0 | 780.4 | 0.0 | 0.0 | 7130.2 | 0.0 | 1e-8 |
| 900.0 | 800.0 | 790.5 | 0.0 | 0.0 | 7130.2 | 0.0 | 0.0 |

（`rho ∈ [1.00000, 1.39444]`；峰值 2.189 出现在 t≈203 s 产气最猛时，随后回落；全程无 NaN）

### 4.1 预登记判据逐条核对（config 头部 §ANALYTIC CHECK 的 (a)–(d)，对应交接文档行 132–135 的 Phase-1 指标口径）

| 判据 | 实测 | 判 |
|---|---|---|
| (a) 300 K 附近不反应 | t=101.5 s（床 504 K，`k_M1(504 K)=exp(-35.3)≈5e-16`）wood 仍 35998.1/36000 | PASS |
| (b) 越过点火阈值后 wood 单调下降 | 36000 → 1703 → 0，无回升 | PASS |
| (c) char 出现在 wood 开始下降之后 | char 在 t=202.9 s（wood 已降 95%）才到 1967，t=304 到 7006 | PASS |
| (d) 固相总质量不超过初值 | `solid_mass` 36000.125 → 7130.16，单调不增 | PASS |

### 4.2 质量去向（为什么 char 只有 19.8%）

36000 单位 wood → char 7130 + tar/syngas；tar 在 t≈203 s 达到峰值 3005 后随气流从出口排出
（出口 `openZScalarBC: true`，否则出口柱会冻结冷/滞留带）。域内总量从 49600 降到 15208，
差额全部由出口带走 —— 与 `u_in=0.005 m/s` 下 600 s 的内积流量同量级，账对得上。
char 产率 7130/36000 = **19.8%**，与 Park M1（wood→tar，快）压过 M2/M3 的快解热解 char 产率区间一致。

## 5. 两个必须记住的口径/配置坑

1. **`lb.TS_S` / `lb.TF_S` 存的是归一化温度**（`Trange=[300,1300]` ⇒ 0 表示 300 K，1 表示 1300 K）。
   直接 `.to_numpy()` 打印会把 617 K 印成 0.317。诊断必须走 `lb.TS.get_physical_value(arr)`。
   本次把 driver `scripts/experiments/run_ax_bed850_ignite.py` 改成物理 K，并同时落
   `records.jsonl`（UTF-8），避免 PowerShell `>` 的 UTF-16 乱码。
2. **出口 `openZScalarBC: true` 要显式写**。缺省关闭时 ax 会打印「outlet column has NO writer」
   并形成永久冷汇；本算例床在 z=0.425（距出口 0.425 m），扩散带够不到床，但出口通量与物种
   记账会偏。

## 6. 遗留与偏差（写清楚，别当已经标定）

- **粗网格把交换时间常数压小了**：由本算例反演 `τ_coarse ≈ 96 s`（t=202.9 s：`(800−705.8)/(800−463)=exp(−102.9/τ)`），
  而 DX=5e-4 的 leg-2 反演 `τ ≈ 237 s`。同一物理 `exchangeCoef` 在 LU 里按 `dx` 折算 ⇒ 粗一倍网格
  交换快约 2.5 倍。**结论（会不会转化、产物次序）对分辨率稳健；点火时刻不稳健**，定量对标必须回到 DX=5e-4。
- **真实 15 K/min 全程序未跑完**：需 2080 s ≈ 1.64e6 步，DX=5e-4 下 ~10 h、粗网格下 ~2 h。
  本次用 300 K/min「快速升到 800 再恒温」在 ~25 min 内复现了同一物理事件（床越过 688 K → wood 转化），
  但它是加速算例，不是交接文档的原始升温曲线。
- `configs/studies/packed_bed_biomass_full_pyrolysis.yaml` 的重复 `basic:` 键应修（它现在根本加载不了）。
- 原配置 `h_sav=1` 的缺陷应补 `exchangeSurface`/`exchangeCoef`（part2 §2a）。


## 7. 交接文档 Phase-3 配置的修复（`configs/studies/packed_bed_biomass_full_pyrolysis.yaml`）

交接文档把 Phase 3 标成「✅ 已创建」，但那份配置**从未被 YAML 解析成功过**。逐条修 / 登记：

| # | 缺陷 | 证据 | 处置 |
|---|---|---|---|
| 1 | 顶层 `basic:` 重复 | 配置第 5 行（`units/name/.../collision`）与第 216 行（`pyroMassSource` / `pyroVolumeProjectionMobility`）是同名映射键 ⇒ `ConfigCodecError: found duplicate key "basic"` | **已修**：把 4 行 pyro 键并入首个 `basic:`。根因是交接文档行 106–109 的 YAML 片段自己就写了一个 `basic:`，抄进配置就成了两个 |
| 2 | `initialCondition.solid.particle.zone: ALL` | 配置第 53 行；而文档正文行 59 写的是 `zone: cylinder_zone` | **未改**（改了就不是文档那个算例）：`ALL` 把整根 850 mm 管填成 ρ=630 / ε=0.40 的生物质床，与「石英棉包围单层生物质」根本不是同一个物体。分层算例见 `configs/ax_bed850_leg3_coarse_demo.yaml` |
| 3 | 缺 `exchangeSurface` / `exchangeCoef` | `src/LBM/app.py:1118-1119` 缺省 `1` / `1` ⇒ `h_sav = 1` | **未改**：该算例唯一热源是右壁 `thermalFluid: fixedValue 800`，固相只能经气固交换拿热 ⇒ `h_sav=1` 等于把通道关死，床永远停在 305 K，Phase 3 不可能出反应。同款缺陷见 part2 §2a |
| 4 | 文档行 81–110 的 species 表里没有 `N2`，却写了 `inertSpecie: N2` | 交接文档行 86–87 | 配置里补了 `N2`（已随 #1 一起可加载）；文档片段照抄会因缺惰性物种失败 |
| 5 | 文档 `spaceControl.geometry: [-0.015, -0.850]` 是负值 | 交接文档行 43 | 配置里是 `[0.015, 0.850]`（正确值），文档片段是笔误 |

修完 #1 之后该配置**能加载**了（`load_config` 通过：6 物种、2 反应、`DX=2e-4`、`endTime=4000`、`pyroMassSource` 与
`pyroVolumeProjectionMobility` 都落在唯一的 `basic:` 里），但它仍然**跑不出反应**：`DX=2e-4` 下
`nu_LU = 1.5e-5 × 5e-3 / (2e-4)² = 1.875` 超 BGK 稳定界，加上 #3 的换热通道是关的。

这解释了为什么交接文档 Phase 3 一节只有「命令 + 持续时间」而没有一条读数。

→ 所以 Phase-3 的动力学**按文档原样**另建等价算例来跑（§8）。

## 8. Phase-3 动力学按文档原样跑（6 物种，含 H2O 与 tar 二次裂解）

§7 说明文档那份配置修完语法也跑不动。为把「文档那套化学」本身验证一遍，另建
`configs/ax_bed850_leg3_handoff_chem.yaml`：夹层几何、升温曲线、交换系数**与 §4 的
`configs/ax_bed850_leg3_coarse_demo.yaml` 逐字节相同**，只把 `chemicalProperties` 换成文档
Phase-3 表（species 与反应见下表）。两配置 `geometry:`→`boundaryCondition:` 段落实测唯一差异
就是该化学块。

| 项 | 值 |
|---|---|
| 物种 | N2 28 / wood 162 / tar 50 / syngas 28 / char 12 / H2O 18（D 全 `1e-5`，H2O `1.15e-4`） |
| 固相物种数 | **2**（wood、char；无 intermediate） |
| M1 | `wood => 0.35 tar + 0.30 syngas + 0.20 char + 0.15 H2O`，A=2.0e10，Ea=150 kJ/mol，ΔH=110 kJ/mol |
| M2 | `tar => 0.5 syngas + 0.5 char`，A=5.0e9，Ea=120 kJ/mol，ΔH=0 |

### 8.1 结果：两档网格都 NaN

| 网格 | 步数 / 时长 | 首条读数 | 结局 |
|---|---|---|---|
| DX=1e-3（177399 步） | 900 s | t=101.5 s：`TF_z*` 轴心与 `TS_z425_axis/mid` 全 NaN；壁面 TF 800.0、壁面 TS 300；物种有限（wood 36000、tar 2.2e-8、char 1.26e-8） | 杀（机器被占，~5 步/s） |
| DX=4e-3（11083 步） | 900 s | t=162.4 s：TS/TF 即 NaN，wood 冻在 4200.0、char 冻在 137.79、tar/syngas/H2O 全 0 | 跑完，全程 NaN |

两档网格（4 mm、1 mm）都坏 ⇒ **与分辨率无关**。记账也不对：1 mm 网格首条记录
`solid_mass = 36000.0000000126`，**略高于**初值 ⇒ char 出现而 wood 未等量消耗（质量凭空多出）。

### 8.2 二分：排除了两个明显嫌疑

| 探针 | 改动 | 结果 | 结论 |
|---|---|---|---|
| `configs/_probe_chem_noenthalpy.yaml` | `pyroMassSourceEnthalpy: false` | 1200 步 records 与基线**逐位相同**（t=6.088 s：TFaxis 302.83、wood 36000、tar 1.11e-11） | **排除**「出生焓通道」 |
| `configs/_probe_tiny_park3_h2o.yaml` | Park-3 三固相物种 + 惰性 H2O（D=`1.15e-4`，恒 0） | 900 s 全程有限，轨迹与纯 Park-3 几乎全同（wood 1212.9→1200.0、char 283.9→657.1 vs 657.1） | **排除**「第 4 个流体物种 / H2O 的大扩散率」 |
| `configs/_probe_tiny_park3.yaml` | Park-3 原样（3 固相物种） | 900 s 全程有限，TS425 724.9→797.97，rho_max 10.34 | 对照组：同一夹层几何、同一升温、同一交换系数**是能跑的** |

⇒ 触发条件落在「**2 个固相物种（wood/char）+ 4 产物**」这套化学格式上，不是几何、不是网格、
不是第 4 个流体物种、不是出生焓。

### 8.3 已排除的代码层猜测

- `src/LBM/common/_reaction_base.py:136 parse_formula` 按 `+` 拆项、`term.split()` 长度 2 取系数
  ⇒ `0.35 tar` 这种带系数的产物项**能**正确解析（不是解析越界）。
- `src/LBM/LBM_ax/_core.py:1435-1437`：`D_lu = D_field*dt/dx**2` 后 `tau=max(3D+0.5,TAU_MIN)`、
  `omega=min(1/tau,OMEGA_SCALAR_MAX)` ⇒ `D_lu` **没有上界**，H2O 在 4 mm 网格上的 `D_lu=0.583` 合法。
- `LBM_ax/_chemical.py:442` 的 `fixDH` 缺省 True ⇒ 本算例不走 per-species 焓的 non-fixDH 分支。
- 全仓 `git grep 'sp_FIX_S\[(0|1|2)\]'` **0 命中** ⇒ 没有「前三号固相物种」这种位置式假设。

未定因，留 repro 配方（4 mm 网格，90 s 内复现）：

```
.venv/Scripts/python.exe -m scripts.experiments.run_ax_bed850_ignite leg3 11083 configs/_probe_tiny_handoff_chem.yaml runs/probe_tiny_handoff_chem 2000
```

### 8.4 对交接文档的判定

文档 Phase-3 的动力学参数（A/Ea/ΔH 与计量系数）**没能被证实**：它不是「跑得慢」，而是在
4 mm 与 1 mm 两档网格上都把温度场打成 NaN，同时固相记账不闭合。在把 §8.3 的线索查清之前，
交接文档 Phase 3 不能标 ✅——它和 §7 的配置缺陷是两件事：§7 是抄写错误（已修），§8 是求解器
对「2 固相物种」这套化学格式的处理缺陷（未修）。

