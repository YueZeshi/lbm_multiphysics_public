# darcy-high 6e10 在新 p/ρ 格式下能不能用？（thick-particle 腿，）

> 本文是 `tests/docs/experiments/ax_T736_darcy_high_rhop.md`（736 K 经典腿、
> 七臂、DX=1e-3/DT=5e-3）的**第二条腿佐证**：细网格 thick-particle 腿
> （DX=DT=5e-4、873/673 K 壁）。同一问题的完整判据与门在那边，本文只补三条
> 新读数：6e10 在本腿的 ρ_L 饱和值、生焓窗口的提前量、673 K 壁的稳定对照。

**一句话**：台账格式**支持** `porousModel: darcy-high` + `darcy: 6.0e10`
（能装、阻力真的生效、20 s 内场有限、质量账可读），但**6e10 并不因此变成
"可用"**：β≈450 的冻孔把产气堵在格点密度里（ρ_L 由 1 涨到 1.16 后饱和，
p_abs 只涨 0.09 Pa）。873 K 腿真正先坏的不是阻力，而是
`pyroMassSourceEnthalpy` 的放热回路（T 冲到 1224 K 后 t≈15 s NaN）；
同一条腿关掉出生焓即可跑满 20 s，673 K 壁带出生焓也稳。


## 1. 问题

用户在 thick-particle 热解腿上用的是 `porousModel: darcy` + `darcy: 2.5e6`
（β≈0.019）。OpenFOAM 对照的 Zuk Table D_c 是 6e10（β≈450），历史上被登记为
"不可用"（`configs/ax688_proj_on_probe.yaml` 回退）。本次要回答：
**pressureEvolution + 化学真实 ρ 的新格式，能不能扛住 6e10？**

## 2. 设置

- 腿：`configs/thick_particle_ax_dt5e4_pyro_on.yaml`（3 mm 干木球、wood 400
  kg/m³、porosity 0.4、6 反应 Park、DX=DT=5e-4、16×300 mm 域、入口 0.01 m/s）。
- 变体（文本外科生成，唯一差异 = 阻力道 + gasState；见 `_tmp/make_dh_config.py`）：
  - `configs/thick_particle_ax_d25e6_probe.yaml`：`darcy` / `2.5e6`（对照）
  - `configs/thick_particle_ax_dh6e10_probe.yaml`：`darcy-high` / `6.0e10`
  - `configs/thick_particle_ax_dh6e10_673.yaml`：同上，壁面/入口 873→673 K
- 三条都加了 `flowProperties.gasState: {referencePressure: 101325,
  referenceTemperature: 673}`（affine 映射 + λ 化学需要；原 thick-particle 配置没有）。
- 驱动：`scripts/experiments/ax_projection_off_gas_mass_balance.py`
  （`--pressure-evolution on` = 台账开 + 投影关；`--hot-ic 600` 把源打开；
  `--no-birth-enthalpy` 关出生焓）。40 000 步 = 20 s。
- 阻力率换算（`app.py::_log_drag_lane`）：`β = ν_lu·Dc_lu = ν·Dc·dx²`，
  ν_lu=0.03 ⇒ 2.5e6 → β≈0.019；6e10 → **β≈450**。

## 3. 读数（20 s = 40 000 步，台账 ON、投影 OFF）

| 臂 | 阻力 | β | 出生焓 | 结局 | ρ_L max | p_abs−P0 max | 产气(lat) | 出流(lat) | T max |
|---|---|---|---|---|---|---|---|---|---|
| A | `darcy` 2.5e6 | 0.019 | on | 20 s 有限 | 1.0128（峰值后回落 1.0007） | 8.3e-3 Pa | 3.93e-5 | 3.01e-5 | 911 K |
| B | `darcy-high` 6e10 | 450 | on | **NaN ≈15 s** | **2.973 @14 s** | 0.654 Pa | 2.50e-5 @14 s | — | **1224 K @14 s** |
| C | `darcy-high` 6e10 | 450 | **off** | 20 s 有限 | **1.1575（饱和）** | 0.087 Pa | 1.71e-5 | 1.40e-5 | 873 K |
| D | 6e10 @673 K 壁 | 450 | on | 20 s 有限 | 1.0806 | 0.033 Pa | 4.86e-6 | 6.36e-6 | 673 K |

质量账（lattice 簿，`balance = stored−stored0−(prod+in−out)`）：
A −23.2 %、C −17.7 %、D +31.3 %（相对产气）。这一残差是**通量仪器误差**
（出口用格心 u 而非面值， 已登记），所以质量账只能当一致性检查，
不能当闭合证明。

## 4. 机制

1. **β=450 把孔内流动冻结**：Darcy 阻力以 `exp(−β)` 量级吃掉速度，孔内
   u ≈ 0.001–0.009 lu；产气无处可去，只能堆在唯一的压力载体 `ρ_L` 上。
   C 臂给出的饱和值 Δρ_L≈0.16（16 % 过密），对应 p_abs 只涨 0.087 Pa
   （affine 斜率 k≈0.15–0.3 Pa/单位 ρ_L，局部 T 越小 k 越大）。
2. **ρ_L 累积是非线性的**：B 臂 2/4/6/8/10/12/14 s 的 ρ_L max =
   1.037/1.067/1.111/1.178/1.294/1.531/**2.973**——一旦越过 ~1.5 就自加速。
3. **先坏的是出生焓**：B 臂 14 s 时 T_max=1224 K（壁面 873 K），wood 已烧完；
   同一条腿关掉出生焓（C）就稳到 20 s，且 ρ_L 饱和。673 K 壁（D）反应慢、
   放热少，带出生焓也稳。这与 `app.py::_log_drag_lane` 的 记录一致：
   736 K Park 腿上 6e10（β~4500）与 2.5e6 都在几百秒内 NaN，**两条腿都关掉
   出生焓就能跑满 600 s**，即高阻力不是第一破坏项。
4. **新格式没有替代体积投影的机制**：`set_pressure_evolution` 与
   `basic.pyroVolumeProjection` 互斥（loader 直接 raise），而投影正是当年让
   6e10 腿熬过 783 K 的那个体积释压通道。台账格式把 p 推进 ρ_L 的仿射像，
   但 ρ_L 的增量无法转成体积排出（p_abs 只动 0.09 Pa，远小于热力学量级
   R·T·Δρ≈1.5e3 Pa），所以 6e10 下"气体生成"只能表现为孔内密度的持续累积。

## 5. 判据（与 736 K Park 腿对照后的修正版）

同一问题在 736 K 经典腿（`configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal.yaml`，
DX=1e-3、DT=5e-3、β≈4500）上已由并行会话测过（`ax_projection_off_gas.md`
§5、devlog ` e--1`）。两条腿合起来的判据是：

1. **格式层面支持 6e10**：能装、`arm_darcy_high_lane` 生效（5 步 \|u_z\|max
   经典道 3.53e-2 vs 高阻道 6.56e-5，差 540 倍）、投影/台账两个开关互不干扰；
   736 K 腿上关掉出生焓后 6e10 与 2.5e6 都跑满 600 s，**产物差 0.04 %**、
   char 差 0.16 %，只是 u_max 小 24 %（0.044 vs 0.059）、T 上限低 8 K。
   ⇒ 之前「6e10 不可用」的判定属于**旧格式**（`p=P0·rho` 口径、无解耦台账）。
2. **但 p/ρ 通道仍是本地场质量问题**：6e10 的孔内 `ρ_L` 会累积（本腿 1.16 饱和，
   736 K 腿同理），`p_abs` 只涨 0.09 Pa（热力学量级 R·T·Δρ≈1.5e3 Pa）。
   所以 ρ_L / p_abs / rho_g 的**逐点值不可引用**，只有积分量（产物、质量账、
   char、出口通量）可信——与 2.5e6 上早已登记的 ρ 堆积是同一族问题。
3. **真正的稳定边界是出生焓，不是阻力**：本腿 6e10 + 生焓在 873 K 壁下
   T_max 冲到 1224 K、t≈15 s NaN；关掉生焓 20 s 稳、ρ_L 饱和。736 K 腿同向
   （关生焓 600 s 全稳，drho 峰值 0.017 vs 全焓 0.127）。阻力越大，孔内越
   憋气 ⇒ 局部越容易积热，所以 6e10 把「生焓超格子承受」的窗口提前了
   （6e10 180 s vs 2.5e6 250 s），但两者是同一个病因。
4. **所以「能不能用 6e10」取决于你怎么处理生焓**：
   - 用（推荐）：先在 736 K 腿上按 §5.5 复现 E/H 两臂，确认产物不敏感，再把
     6e10 当"更慢的孔内流动"用；同时对生焓做时间分摊/限幅或缩小 dt，
     否则 873 K 级工况仍会在十几秒到几百秒内 NaN。
   - 不用：保持 2.5e6，接受与 OF 的口径差（历史上正是这个选择）。

> 本文件只补 thick-particle 细网格（DX=DT=5e-4）的第二条腿；600 s 长跑、
> 三臂稳定性表与生焓归因见 `ax_projection_off_gas.md` §5，
> 不在此重复。


## 6. 复现

```powershell
$env:PYTHONPATH='.'
# 对照（2.5e6，20 s）
.venv\Scripts\python.exe scripts\experiments\ax_projection_off_gas_mass_balance.py `
  run configs\thick_particle_ax_d25e6_probe.yaml 40000 --pressure-evolution on `
  --hot-ic 600 --every 4000 --out runs\dh_ctl25e6_pe_on40k.json
# 高阻力（6e10，20 s；预期 ~15 s NaN）
.venv\Scripts\python.exe scripts\experiments\ax_projection_off_gas_mass_balance.py `
  run configs\thick_particle_ax_dh6e10_probe.yaml 40000 --pressure-evolution on `
  --hot-ic 600 --every 4000 --out runs\dh_6e10_pe_on40k.json
# 隔离出生焓（20 s，预期稳）
.venv\Scripts\python.exe scripts\experiments\ax_projection_off_gas_mass_balance.py `
  run configs\thick_particle_ax_dh6e10_probe.yaml 40000 --pressure-evolution on `
  --hot-ic 600 --no-birth-enthalpy --every 4000 --out runs\dh_6e10_pe_on40k_noenth.json
```

未做：6e10 + `pyroVolumeProjection on` 的对照臂（300×Jacobi，40 000 步约需
2 h，已中止）；如需该读数，建议只跑到 20 000 步并单独计时。
