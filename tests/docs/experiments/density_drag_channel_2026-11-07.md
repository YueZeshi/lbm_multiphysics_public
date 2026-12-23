# 强 Darcy 阻力下的密度堆积：2D / AX 判决与修复（2026-11-07）

## 0. 结论速览（先回答用户那个二选一）

**「2D 有没有同类现象」——有，但要分成两件事看：**

1. **压降 → 密度台阶：2D 和 AX 都有，是弱可压 LBM 的固有性质，不是 AX 格式 bug。**
   格点密度就是压强载体（`p = c_s²ρ`，`c_s²=1/3`），稳态 Darcy 动量平衡给出
   `cs²·dρ/dz = −β·u_lu` ⇒ `Δρ = 3·β·u_lu·L_lu = 3·Δp/(ρ_ref·u_ref²)`，
   `u_ref = DX/DT`。2D 实测 `Δρ = 0.816`，用实测速度修正的解析值 `0.767`（+6 %）；
   AX 实测 `Δρ ≈ 0.52`（同量级，叠加了下面的格式缺陷）。**这个台阶消不掉**，
   除非换压力—密度解耦/不可压格式，或把 Ma 压下去（见 §6）。

2. **「凭空拉大很多很多倍」：只在 AX 的 `outlet_convective` 上出现，是 AX 出口实现缺陷。**
   同一条腿 10000 步：AX 域质量 `1 → 16.14` 且 `|u|` 冻结在 0.0022；
   2D 收敛到 `1.465`；AX 换 `outlet_pressure` 收敛到 `1.300`。

3. **AX 还叠加一个独立的径向假密度分层**（裸阻力 lane，无 `dragSeedCompensation`）：
   周期盒里质量逐位守恒 `M ≡ 1.00000`，但 β=1.5 时 ρ 被拉成 `0.1323 … 1.3333`；
   `darcy-high` 组合道把它完全抹平到 `1.0000`。2D 全 β 阶梯 ρ 恒 `1.000000`。

**修复**：新增 `basic.outletConvectiveMassConserving`（默认 OFF 以保住 jet 算例，
ON 让对流出口走 Zou-He 压力闭包）+ 加载期响亮告警。ON 时 AX 收敛到 `M=1.3001`，
与 `outlet_pressure` 腿**逐位相同**；OFF 逐位回到旧的 `16.1404`。

---

## 1. 实验设计

两套仪器，都是当前 `develop` 树实测（2026-11-07）：

| 仪器 | 目的 | 配置 |
|---|---|---|
| `scripts/experiments/density_drag_periodic_probe.py` | 隔离**格式**：全周期盒、均匀体力、**无压降** | nr=12, nz=8, ν_lu=0.2, ε=0.8, g=2e-5, β∈{0,0.02,0.05,0.2,0.5,1.0,1.5}; AX 4 条 lane × 7 β + 2D 7 β = 35 腿，2000 步，零 error |
| `scripts/experiments/density_drag_channel_probe.py` | 隔离**边界条件与压降**：速度入口 + 5 mm 多孔层 + 开口出口，走生产同款 `SimulationRunner` 配置路径 | DX=0.1 mm, DT=20 μs, u_lu=0.02, ν_lu=0.03 (τ=0.59), R=2 mm, L=10 mm, ε=0.8, Dc=1e9 m⁻² ⇒ β=0.24 ⇒ 解析 Δρ=0.72, dp=6 Pa; 10000 步 |

**仪器自身的坑（已修，记录以免复现错误结论）**：LBM2D 的 `darcy_force` 按
`poro_model` 分派，构造默认是 `SPHERICAL`（Ergun），只写 `coefDarcy` 不会切到
`DARCY`。首轮因此跑出「2D 完全没有密度台阶」的假象；显式设
`lb.poro_model = PORO_MODEL.DARCY` 后 2D 台阶反而比 AX 更大。

数据：`tests/docs/experiments/data/density_drag_periodic_2026-11-07.jsonl`（35 腿）、
`density_drag_channel_long_2026-11-07.jsonl`（4 条 10000 步长腿）。

---

## 2. 开口通道：10000 步读数（Dc=1e9, β=0.24, 解析 Δρ=0.72）

`M` = 环/面积加权域质量；`u` = 体平均流向速度（LU，入口设定 0.02）。

| 格式 | 出口 BC | M(0→10000) | ρ_up | ρ_down | u | 判定 |
|---|---|---|---|---|---|---|
| ax | `outlet_pressure` | 1.0000 → **1.3001** | 1.5590 | 1.0342 | 0.0110 | 收敛（4000→10000 步 M 仅 +0.021） |
| ax | `outlet_convective`（默认/OFF） | 1.0000 → **16.1404** | 17.1749 | 15.7563 | **0.0022 冻结** | 指数堆积，`ρ` 全域同步涨 |
| ax | `outlet_convective` + `conserve` | 1.0000 → **1.3001** | 1.5590 | 1.0342 | 0.0110 | 与 pressure 腿逐位相同 |
| ax | 同上 + `darcy-high` lane | 1.0000 → **1.2978** | 1.5572 | 1.0343 | 0.0110 | ρ_min=**0.9902**（径向伪影消失） |
| 2d | `outlet_pressure` | 1.0000 → **1.4077** | 1.8158 | 1.0000 | 0.0213 | 收敛；Δρ=0.816 vs 解析 0.767 |
| 2d | `outlet_convective` | 1.0000 → **1.4652** | 1.8725 | 1.0584 | 0.0213 | 收敛，**无**无界漂移 |

密度增长轨迹（AX convective OFF）：`1.0377@200 → 1.2959@1000 → 1.7150@2000 →
3.0038@4000 → 5.2612@6000 → 16.1404@10000`，且 `ρ_up ≈ ρ_down` 同步上升、
`u` 冻结 ⇒ 不是压降台阶，是**封闭腔充气**（入口持续灌、出口排不掉）。

另：`inlet.rho` 显式钉 1.0 与否，AX 与 2D 两条腿都**逐位相同**（入口用 Zou-He
外推密度，`bc_rho` 不参与），所以「入口钉密度」不是可用的缓解手段。

---

## 3. 周期盒：格式缺陷，与压降无关

35 腿质量账 `M` 全部 `1.00000`（无压降 ⇒ 无造质量/销毁质量的通道），但密度场：

| β | AX bare ρ_min/ρ_max | AX `darcy-high` | 2D ρ | 2D u/u_Darcy |
|---|---|---|---|---|
| 0.02 | 0.9747 / 1.0046 | 1.0000 / 1.0000 | 1.000000 | 0.9985 |
| 0.20 | 0.7730 / 1.0456 | 1.0000 / 1.0000 | 1.000000 | 0.9991 |
| 0.50 | 0.5225 / 1.1134 | 1.0000 / 1.0000 | 1.000000 | 0.9998 |
| 1.00 | 0.2671 / 1.2245 | 1.0000 / 1.0000 | 1.000000 | 1.0002 |
| 1.50 | **0.1323 / 1.3333** | 1.0000 / 1.0000 | 1.000000 | 0.9974 |

- `porousEquilibriumSuperficial`（`_geq` 的 `1/ε` 二阶项放大）单独开关与 bare
  **逐位相同** ⇒ 径向伪影不是 `1/ε` 平衡放大造成的。
- 只有 `dragSeedCompensation ⊕ darcyExactIntegrator`（生产 `darcy-high` 组合道）
  能消除；速度幅值两 lane 基本一致（β=1.5: 0.995 vs 0.980），密度是纯格式伪影。

---

## 4. 根因分层

1. **固有（2D+AX）**：`Δρ = 3·β·u_lu·L_lu = 3·Δp/(ρ_ref·u_ref²)`。
   `β = ε·ν_lu·Dc_lu = ε·ν_SI·Dc·DT`（DX 约掉），`u_ref = DX/DT`。
   物理压降固定时 `Δρ ∝ 1/u_ref² ∝ (DT/DX)²`；DT 越大 / Ma 越大，密度被拉得越夸张。
   弱可压载体只容得下 `O(Ma²)` 的相对涨落，强阻力所需压降轻易超出几个量级。
2. **AX 格式缺陷 A（裸 drag lane）**：阻力作用在含几何种子的原始矩速度上，
   产生随 β 放大的径向假密度分层。生产 `darcy-high` 组合道已解决。
3. **AX 格式缺陷 B（`outlet_convective`）**：`_z_flow_bc_point` 只把内侧格的
   宏观 `ρ/u` 盖章到出口格，**不重建缺失分布、没有密度锚**；强阻力把内侧速度
   压低后出口速度被锁死，形成「入口灌 → 出口不排 → 域密度升 → 阻力更大」正反馈。
   2D 的 convective 是 CFL 松弛 + NEE 闭包，不锁死速度，故收敛。
   （尝试过「跟随式锚」= 内侧密度，仍堆到 27.84×；只有**绝对锚**能收敛。）

---

## 5. 本次改动

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM_ax/_flow.py` | `_z_flow_bc_point` 的闭包调用门加编译期条件：`outlet_convective` 且 `_outlet_convective_mass_conserving` 才走 `open_z_missing_pop_bc`。OFF 分支逐位不变 |
| `src/LBM/LBM_ax/_core.py` | 新字段 `_outlet_convective_mass_conserving = False` |
| `src/LBM/LBM_ax/_io.py` | `set_outlet_convective_mass_conserving()`（含 trade-off 说明） |
| `src/LBM/config/_config_loader.py` | `basic` 白名单加 `outletConvectiveMassConserving`；`load_axis_closures` 读键/调 setter；ax + 多孔 + convective + 未开启时发**响亮告警**（点名 16.14× 实测与两种解法） |
| `tests/axisym/test_ax_outlet_convective_mass.py` | 3 个回归：键注册、OFF/ON 质量门 + 平台判据、ON 与 pressure 出口逐位一致 |
| 两个探针脚本 | 复现/扫描仪器（见 §1） |

**默认 OFF 是刻意的**：`configs/ax_jet_*` 系列明确依赖 anchor-free 出口来避免
压力锚「吸收射流」。ON 会让 convective 与 pressure outlet 算术等价，jet 腿会退化。
因此不静默改语义，改为「告警 + 显式开关」。

---

## 6. 工程上怎么办

**A. 立刻可用（消除「很多倍」堆积）**——多孔 + 开口出口的算例：

```yaml
basic:
  dragSeedCompensation: true      # 消掉径向假密度分层
  darcyExactIntegrator: true
  wallMassProjection: true
  outletConvectiveMassConserving: true   # 若出口是 outlet_convective
# 或者更省事：直接把出口换成 outlet_pressure / rho: 1.0
```

实测组合效果：`M → 1.2978`、`ρ_min → 0.9902`、`ρ_up−ρ_down ≈ 0.523`（解析同量级）。
剩下的 0.52 是**真实压降台阶**，不是 bug。

**B. 想连压降台阶也消掉（用户说「这个不是我们需要的」）**：在 density arm 里
做不到——`p = c_s²ρ` 是硬约束。可选路线：
- 降低 Ma：同时缩 `DX` 与 `DT` 并保持 `ν_lu` 不变，则 `Δρ ∝ Ma²` 下降
  （`jet_bed_darcy_ladder.py` 实测 Ma 0.05→0.02 时 dρ 0.12→0.019）；代价是网格/步数暴涨。
- 换压力—密度解耦格式：`flowProperties.eqSplit: pressure`（gauge Θ 臂）或
  `basic.pressureEvolution`。两者都有已知窗口/读数限制（见
  `tests/docs/experiments/ax_pressure_*` 与 `ax_darcy_high_pressure_evolution`），
  本次未复验，不作为已验证方案交付。

**C. 跑长腿前的容量预检**（建议后续做成门）：
`Δρ_est = 3·(ε·ν_SI·Dc·DT)·(U·DT/DX)·(L/DX)`。
若 `Δρ_est ≫ 0.05`，密度/通量读数不可信，先调 `DT/DX` 或换格式，别白跑。

---

## 7. 验证与复现

```bash
# 周期盒 35 腿 / 通道长腿
.venv/Scripts/python.exe scripts/experiments/density_drag_periodic_probe.py --all --steps 2000 \
    --out tests/docs/experiments/data/density_drag_periodic_2026-11-07.jsonl
.venv/Scripts/python.exe scripts/experiments/density_drag_channel_probe.py \
    --fmt ax --dc 1e9 --bc outlet_convective --steps 10000 --inlet-rho 0
# 同上加 --conserve（守恒版），加 --lane darcy-high（消径向伪影）

# 回归
.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_outlet_convective_mass.py \
    -q -m "slow or not slow" --basetemp=tmp/pt_ocm
```

已跑（全部通过）：

| 组 | 结果 |
|---|---|
| 新增 `test_ax_outlet_convective_mass.py` | **3 passed** |
| `test_basic_key_registration.py` | 8 passed |
| `test_guo2009_directed_z_bc.py` | 6 passed |
| `test_ax_zface_mirror.py` | 2 passed |
| `test_ax_axial_bc_skips_wall_row.py` | 3 passed |
| `test_ax_scalar_mode_config_key.py` | 16 passed, 162 warnings |
| `test_ax_darcy_high.py`（长回归 3:09） | **11 passed**, 1 warning |
| `test_ax_pressure_format.py`（长回归 10:46） | **43 passed**, 1 xfailed, 5 warnings |
| `scripts/check_syntax.py` | Syntax OK, 0 error |
| `ruff check`（7 个改动/新增文件） | All checks passed |

长回归三个文件串行合计 **14m09s**，重点是 `test_ax_darcy_high`（确认
`darcy-high` 组合道本身未被本次闭包改动破坏）与 `test_ax_pressure_format`
（确认压力/Zou-He 闭包路径逐位未变）。至此改动涉及的 AX 流动、压力格式、
配置键三条主回归链全部覆盖，无回归。

## 8. 未解决 / 限制

- 默认 OFF；`outlet_convective` + 多孔的旧算例仍会堆积，只是现在加载时会被点名告警。
- ON 会吸收高速自由射流，jet 与多孔混合算例需要拆腿或另做「特征无反射 + 质量守恒」
  出口（2D 的 CFL 松弛版可参照 `_bchandler.py`），本次未实现。
- 2D 未改动（其 convective 本就守恒）。
- `eqSplit: pressure` / `pressureEvolution` 臂未在本矩阵复验（已在
  `density_drag_pressure_arms_2026-11-07.md` 单独复验，结论是都消不掉台阶）。

## 9. 流场可视化（2026-11-07 补）

把本报告的标量结论还原成**全场图**，7 条腿 / 5 个时刻的 `rho`、`u_z`、`u_r`、
`solid` 快照存在 `data/density_drag_flowfields_2026-11-07.{npz,json}`，
由 `scripts/experiments/viz_density_drag_capture.py` 实跑采集（10000 步，
终态读数与 §5 逐位一致）。

- `density_drag_flowfield_view_2026-11-07.html`：自包含交互视图，可切工况 /
  变量 / 时刻 / 色标，支持播放、圆管镜像、速度矢量与悬停读数。
- `density_drag_flowfield_bc_2026-11-07.png`：四种出口边界的密度场 + 速度场。
  裸 lane 的轴心暗梭形是径向假密度，`darcy-high + ON` 腿里消失。
- `density_drag_flowfield_arms_2026-11-07.png`、
  `density_drag_flowfield_profiles_2026-11-07.png`：2D / 降 Ma / 压力臂对比。
- `density_drag_pileup_growth_2026-11-07.gif`：OFF 腿堆积过程（逐帧自适应色标，
  色标上限从 1.70 涨到 18；首帧跳过均匀 IC）。

复现：先跑 `viz_density_drag_capture.py`，再跑 `viz_density_drag_render.py`
与 `viz_density_drag_view.py`。三个脚本 `check_syntax` 0 error、`ruff` 全绿；
HTML 内嵌 JS 过 `node --check`，并用无头 Chrome 实拍验证了默认页与
「OFF + 速度模 + 矢量」组合页。

## 11. 后续：干净 Poiseuille 复验（2026-11-07 追加）

`tests/docs/experiments/poiseuille_health_2026-11-07.md` 用无多孔的干净圆管
重跑了本文的 `outlet_convective` 对照：**这个缺陷与 Darcy 无关**——
`Dc=0` 时 30000 步仍 `M: 1 → 3.0442`，速度锁死在解析值的 59.1%；
打开 `basic.outletConvectiveMassConserving: true` 后与 `outlet_pressure`
逐位相同。同轮还证明 2D/AX 基核 Poiseuille 达 1e-4 级精度，
「流场不对」不在碰撞/流式，而在边界装配与入口剖面（见该报告 §4）。
