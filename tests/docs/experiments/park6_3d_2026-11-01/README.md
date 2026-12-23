# lbm3D 六温度热解 vs ax 轴向对称对照（park6，2026-11-01）

状态：**进行中**（3D 六温度算例构建完成；稳定性/吞吐量标定中，结果段待填）。

> **2026-11-16 状态横幅（R72：不回写正文，只加指路）**
>
> 本文 §1–§7 是 2026-11-01 建孪生时的快照，§8 是按轮追加的战役记录。**当前结论看 §8.25（150 s 判决表）与 §8.26（转化率差的可解释性检查）**，复现命令见 §8.25 末尾。
>
> **§3 的能力差表已基本关闭**（2026-11-15/16 逐条查修，均带门）：
> `eucken` 已移植 2D/3D、`viscosity.basis: dynamic` 已支持、`fluidCapacityVolumetric` 已能在 2D/3D 工作（此前是静默无效，差 107 K）、`pyroMassSourceEnthalpy` 已接、3D 出生焓除数已跟随容量簿、ax 球体轴向半格偏移已修（`cd8b1ce3`）。
> 仍存的能力差只有几何本身（§3 末两行）与 `gasState`/`pressureEvolution`/`openZScalarBC` 三个 ax 专属臂。
>
> **判决现状（同一账簿、同一几何修正后）**
>
> | 项 | 结果 |
> |---|---|
> | 六温度 × 30 s | 全 PASS：ΔTS_surface +3.92…+18.57 K（1.09–3.93 %），ΔTS_center −0.07…−0.25 K |
> | 633 K × 150 s | PASS：+12.90 K / +6.65 K / +0.0003 pp |
> | 783 K × 150 s | +17.06 K / +9.47 K / **+4.11 pp** |
> | 831 K × 150 s | FAIL：+24.21 K / +9.16 K / +10.39 pp |
> | 736 / 688 K × 150 s | 3D 腿未跑完（688 尚无） |
> | 879 K × 150 s | FAIL：+148.08 K / +8.78 K / +12.90 pp |
>
> 判据与带宽：`scripts/experiments/judge_tolerance_bench.py`（表面 ±20 K、球心 ±10 K、转化率 ±2 pp、物种 5 % 且 1e-7 kg 地板）；口径审计：`scripts/experiments/caliber_census.py`（先跑它，再读任何判决表）。
> 已知限制：**L18**（1 mm 表面单点是离散化受限的判据：∂T/∂DX ≈ −110 K/m，DX 1→0.8 mm 表面 −22.2 K 并翻转符号；球心 0.01 K 稳定）、**L19**（方箱与圆管不是等价标定物：周长 +27.3 %、球纬度开口面积 +35.5 %）。

## 1. 目标

用户要求：用 lbm3D 跑热解，参数与化学反应与 ax「热厚颗粒」热解一致，只有几何与网格不同；
3D 有 bug 时参考 ax 实现修复；跑 6 个温度，并把 3D 结果与 ax 结果对比。

本仓库的「六温度热厚颗粒」算例即 ax 的 park6 OF 对齐战役
（`configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml`，T ∈ {633, 688, 736, 783, 831, 879} K，
证据 `tests/docs/experiments/park6_ofaligned_2026-10-29/`）。因此 3D 侧 = 该战役的 3D 孪生。

## 2. 算例对应

| 项 | ax（参照） | 3D（本次） |
|---|---|---|
| 配置 | `configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml` | `configs/park6_3d_2026-11-01/T{T}_park6_3d.yaml` |
| 生成方式 | — | `scripts/experiments/build_park6_3d.py`（逐项改写并记录，见 `manifest.json`） |
| 几何 | 2D 轴对称，r∈[0,53] mm，z∈[0,300] mm，球心 (r,z)=(0,150) mm | 方箱 53×53×300 mm，球心 (26.5, 26.5, 150) mm |
| 球半径 | 12.7 mm（25.4 mm 颗粒） | 同上 |
| 网格 | DX=1e-3，53×300 | DX=1e-3，53×53×300 = 842 700 cells |
| 时间步 | DT=2.5e-3 | 同上 |
| 终止时刻 | 633→1500 s；688→1200；736→800；783→800；831→600；879→500 | 基础孪生同 ax 各腿；本次对比统一截到 **50 s 公共窗口**（§7） |
| 化学 | Park 2010 Table 10 六反应 + D0 干燥 | 同上（逐字复制） |
| 物性 | NASA7 cp、Sutherland 动力粘度、eucken κ、solid mixture cp/k | NASA7 cp、constant κ（由 ax 同 T 的 Sutherland+eucken 折算）、solid mixture cp/k |
| 辐射 | deposition band, a_s=180 1/m, λ=1.5 mm, Tambient=T_leg, ε=1.0 | 同上（3D 走同一 band 记账） |
| BC | 左对称；右/下/上 壁+inlet/outlet_pressure；四壁 fixedValue T | 左右前后壁 fixedValue T，下 inlet，上 outlet_pressure |
| 采样 | global_integral + 中心/表面点，10 s | 同上但 1 s；中心点 (26.5, 26.5, 150) mm、固相表面点 z=161.5 mm（格内 solid=0.6）、气膜点 z=162.9 mm（§4.5 采样点说明） |

## 3. 3D 无法对齐的项（残余差，必须随结果一起读）

`manifest.json` 记录了每腿 20 处改写；其中属于**模型能力差**（不是人为简化）的：

| 项 | ax | 3D | 影响 |
|---|---|---|---|
| `flowProperties.gasState` | 有（P0=1e5, Tref=305） | 无（loader 明确 raise） | 无气体状态→无 ρ_g(T) 反馈 |
| `basic.pressureEvolution` | 开 | 无（无 pressure 模块） | 热解质量注入没有体积位移通道 |
| `thermalPropertiesFluid.capacityDensity: physical` | 开 | 无 | 气相 ρcp 口径不同 |
| `flowProperties.openZScalarBC` | 开 | 无（ax 专属） | 出口标量二阶闭合缺失 |
| `eucken` κ | 开（逐格 κ(T)/ρ_g(T)） | 无该臂；改用四次多项式拟合 κ(T)/ρ_g(T)（305–900 K，最大相对误差 2.05e-3，见 §4.6/缺陷⑥） | 早期版本误用「炉温下一个常数 k」，冷侧导热高 2.6×、热侧低 2.8× |
| `viscosity.basis: dynamic` | 开 | 不支持（本次已改为 kinematic 并加了响亮拒绝） | 动力/运动粘度口径差 ρ_g：305 K 时 3D 的 ν 是 ax 的 1.10×，879 K 时只有 ax 的 1/2.61（ν_ax=μ/ρ_g，μ 用同一 Sutherland）。可像缺陷⑥那样把 `(μ/ρ_g)·dt/dx²` 拟成 T 的多项式再 book（尚未做，登记为 ⑨ 候选） |
| `basic.pyroMassSource*` | 显式开 | `pyroMassSource` 只警告（流量通道恒消费 `drho`）；`pyroMassSourceEnthalpy` 已接（缺陷⑧，缺省 OFF，A/B 中） | 质量注入语义等价；出生焓在 2D/3D 原本整项缺失 |
| `basic.axisym` | true | false | 几何：圆柱 vs 方箱 |
| `initialCondition.solid.particle.darcy` | 6e10（darcy-high，配 `pressureEvolution` 的体积通道） | **1e7** | 3D 无体积位移通道；6e10 下 t≈38 s 塌陷（§4.5） |

→ 结论口径：3D 与 ax 的差异**只能**归因为「几何离散 + 上述模型残差」，不能当作同一模型的两把尺。

## 4. 参考 ax 修复的 3D 缺陷

1. **Sutherland 粘度 setter 的 `dynamic` 参数缺失**（3D 崩溃 bug）
   - 症状：任何 3D 配置写 `viscosity.type: sutherland` 即 `TypeError`。
   - 根因：`src/LBM/config/_config_loader.py:504` 恒调用
     `lb.set_viscosity_sutherland(As, Ts, dynamic=(basis=="dynamic"))`；ax 有该参数
     （`src/LBM/LBM_ax/_io.py:569`），2D/3D 没有。
   - 修复：`src/LBM/LBM3D/_io.py`、`src/LBM/LBM2D/_io.py` 签名改为
     `set_viscosity_sutherland(self, As, Ts, dynamic: bool = False)`；`dynamic=True` 时
     **响亮** `ValueError`（2D/3D 无 gasState/ρ_g 换算），提示改 `basis: kinematic`。
2. **`chemicalProperties.species.<name>.thermal.{capacity,conductivity}` 在 3D 上被静默丢弃**（静默物理 bug）
   - 症状：3D 固体 mixture cp/k 一直是构造缺省（cp=100 J/kgK、k=1.0 W/mK），
     ax 配置的 wood 1800/0.2046、intermediate/char 1054/0.0936 从未生效。
   - 根因一：loader `src/LBM/config/_config_loader.py:2555` 用 `hasattr(lb,"set_solid_cp_species")` 做闸门，
     该 setter 只有 ax 有 ⇒ 2D/3D 整段跳过，且**无警告**。
   - 根因二：模型判定读 `tps.TS_capacity_model`（ax 专属属性），2D/3D 存在
     `lb.TS.capacity_model` 上 ⇒ 即使有 setter 也会误判。
   - 修复：`src/LBM/common/_shared_io.py` 增加 `set_solid_cp_species` / `set_solid_cond_species`
     （复用 `set_specie_capacity(..., SPECIE_UNIT.MASS)` / `set_specie_conductivity`）；
     loader 改为优先 `TS_capacity_model`、回退 `lb.TS.capacity_model`（反之同理）。
   - 验证：`scripts/experiments/_park6_3d_species_check.py` 在
     `configs/park6_3d_2026-11-01/T633_park6_3d.yaml` 上打印
     `capacity {'wood':1800.0,'intermediate':1054.0,'char':1054.0}`、
     `conductivity {'wood':0.2046,'intermediate':0.0936,'char':0.0936}` 并以 exit 0 通过。
3. **conversion-driven 场刷新在 2D/3D 默认走 host numpy（每步全网格往返）**（性能/口径 bug）
   - 症状：843k cell 的 3D 算例无论 CPU 还是 CUDA 都 ~0.1 s/step（~9–10 steps/s），CUDA 完全无加速。
   - 根因：`porosityEvolution: true` 时 `common/_evolution_udf.py:38` 的
     `evo_refresh_interval = 1`，而 2D/3D 默认 `refreshBackend = numpy`（`app.py:1137` 注明
     「ax is device-only … 2D/3D default to host numpy」）⇒ 每步把 `solid/rhos/S/coefDarcy/emissivity`
     全量 `to_numpy()/from_numpy()`，host 内存带宽成为全程瓶颈。
   - 修复（**对齐 ax，非物理改动**）：孪生配置写
     `initialCondition.solid.<zone>.refreshBackend: kernel`；该设备端 kernel
     （`common/_evolution_udf.py:209 _refresh_evolution_fields_kernel`）是 numpy 版的逐字移植
     （模块 docstring 明确 "Same semantics and ordering"），ax 本身就是 device-only。
4. **辐射带 (band) 在 3D cut cell 上按 cell 体积分摊 ⇒ 极小固相分数的表层薄片每步升温 ~1e5 K**（稳定性 bug）
   - 症状：T879 腿 ~0.07 s（30 步）即 NaN；`_park6_3d_rad_diag.py` 显示最差 cell
     `solid=2.0e-5`、`rhos=0.021`、`sv=144.6 1/m`、隐含 `dT≈1.26e5 K/step`。
   - 根因：`app.py:1639 _band_sv_continuous` 把该带功率摊成每 cell 的 S/V
     （`sv=gain*area*w/vol`），而固相能量方程除以 `cp·rhos`，`rhos ∝ occupancy` ⇒
     对固相分数 `f` 的薄片 `dT/dt ∝ 1/f`。`GEO/sdf.py::continuous_band_weights` 的 docstring
     已写明此失效模式并给出 remedy（`solid_fraction` 加权）。
   - 修复（**配置层**，不改物理总量）：孪生配置写 `radiationProperties.bandVolumeWeighting: solid`
     （= 按吸收固相体积分摊功率），使 `sv/(cp·rhos)` 在 band 内均匀。
   - 为什么 ax 没炸：ax 走同一 code path 的解析球分支，它也有 51 个 cut cell（最小 `solid=0.0026`），
     但真正带辐射的 98 个 shell cell 里最薄的是 `solid=0.019 / rhos=20.2`；3D PLIC 的薄片是
     `f=2e-5 / rhos=0.02`，极端 3 个量级，所以放大只在 3D 出现。
   - 旁证：球体在 3D 是 PLIC 部分占据（215 个不同 `solid` 值、2978 个部分占据 cut cell、7160 个满占据 0.6 的格），ax 是解析球+环体积；
     两者初始固相质量仍一致（3D 5.4055550e-3 kg vs ax 5.4055555e-3 kg，相对差 8.6e-8）。
   - 验证：T879 在 `solid` 加权下 4000 步（10 s）稳定（`TS≤398 K`）；`emissivity: 0` 也稳定，
     但那是关掉唯一热源，不作为方案。

5. **3D 无法承载 darcy-high 6e10：热解体积源没有出口**（模型能力差，用配置降阻力处置，不是代码 bug）
   - 症状：④修完后 T879 孪生仍在 t≈38 s（step 15 268）崩：`rho` 局部负值 → `v` 撞 0.3 限幅 → NaN；
     T633 腿不复发。
   - 定位：崩溃前反应几乎未开始（`drho ≤ 6.6e-5 kg/m³/step`、`TS ≤ 546 K`）；失效是密度缓慢漏失
     → 速度爆发：`rho_min` 0.986（0–24 s 平坦）→ 30 s 0.977 → 35 s 0.960 → 38 s 0.748 → -0.020。
     最低密度格是**球体表层孔隙格**（`solid=0.6, rhos=630, exS=1e5, drho=0, v~1e-4`，-7e-4/s），
     不在 cut cell：几何有 2978 个 cut cell（`solid` 取值 2.0e-5…0.6，共 215 个不同值），
     但漂移格全是满固相格。
   - 机理：与 ax 自己 2026-10-19 的结论同构（`docs/devlog/2026-10/2026-10-19.md`「darcy-high 高 D_c
     发散：体积源无出口」）——往弱可压载体里注入体积源、阻力大到排不通，载体 ρ 簿累积/塌陷到 NaN。
     ax 的解法是 `basic.pressureEvolution`（压强-密度解耦，给体积源一条通道）；3D 无此通道
     （无 `_pressure.py`），`basic.pyroVolumeProjection` 在 3D 对 porous 直接 `ValueError`
     （`src/LBM/LBM3D/_pyro_projection.py:234`）。
   - 处置：孪生把 `darcy` 降到 **1e7**（实测 T879 跑满 50 s 无 NaN），记录为残余差；孔隙气在两种取值
     下都已停滞（阻力差 6000×，`rate=ε·ν·D_c ≫ 1`），对固相加热路径无物理差别，差别只在「排出容量」。
     退役条件：3D 落地 pressureEvolution 或 porous 下的体积投影。
   - 另记：ax 的表面采样点 z=0.162 m 正好落在 25.4 mm 球的几何边界上；3D 是 cut-cell 占据，
     该格 `solid=0.416 / rhos=437`（70 µm 在名义 R 之内、却只是部分占据），照抄会让 `TS_surface`
     恒读 305 K。孪生把**固相表面点移进 1.2 mm**（z=0.1615，solid=0.6）而把**气相膜点移到球外**
     （z=0.1629，12.9 mm），两者都落在有意义的格上（见 `manifest.json` 的 sampling 条目）。

6. **流体导热被记成「炉温下一个常数」，ax 是逐格 Eucken κ(T)/ρ_g(T)**（口径差，不是崩溃 bug）
   - 症状：摘掉阻力通道后（§7.1），3D 的表面/气膜温度系统性偏高——150 s 常κ 臂 @60 s
     `TF_surface` 610.4 K vs 间隙匹配 ax 564.2 K（+46 K）、`TS_surface` +19 K、`TS_center` +10 K；
     @10 s 表面温度 `ax_wide 349.3 < ax_area 362.8 < ax_narrow 369.4 < 3D 379.6 K`，封壳匹配只能解释
     其中一部分。
   - 定位：孪生早先把 `conductivity.type: eucken` 降级成 `constant`——只用该腿炉温 `T_leg` 算一个
     k≈0.066 W/(m·K)（879 K 腿）。ax 的 eucken 是逐格：
     `cp(T)=R_u·poly(T)`（NASA7 质量基）、`Cv=cp−R_s`、`μ(T)=As·T^1.5/(T+Ts)`（动力）、
     `k(T)=μ·Cv·(1.32+1.77·R_s/Cv)`，且 **α = k/(ρ_g·cp)、ρ_g=P0/(R_s T)**。
     2D/3D 的 `thermalDiff: derived` 分母是**格子密度 ρ≈1**（`src/LBM/common/_thermal_base.py:16-34`），
     所以正确记账是 `kappa_poly(T) = k(T)/ρ_g(T) = k(T)·R_s·T/P0`。
   - 数字（T879）：k_phys(305/600/900 K)=0.02816/0.04947/0.06947 W/(m·K)，
     ρ_g=1.1047/0.5615/0.3744 kg/m³ ⇒ k_lattice=0.02550/0.08809/0.18558 W/(m·K)。旧常数 0.066
     在冷侧高 **2.6×**、热侧低 **2.8×**（常数把冷侧导热放大 ⇒ 球壳/气膜提前被加热）。
   - 处置：`scripts/experiments/fit_park6_3d_conductivity.py` 在 305–900 K 上四次拟合
     `k(T)/ρ_g(T)`（241 点，最大相对误差 **2.05e-3**），系数写进孪生的
     `conductivity: {type: polynomial, data: [c0..c4]}`（2D/3D 的官方分支；loader 文案点名
     `constant | polynomial | mixture`）。证据：`conductivity_fit.json`；
     复核：`check_park6_3d_conductivity.py` 读回 `TF.cond_poly` 复算一致。
   - 不能直搬 ax 的 eucken：该 setter 只有 LBM_ax 有（loader 直接 raise"only supported by LBM_ax"），
     且不能只搬 k(T)——漏掉 `/ρ_g(T)` 会让 α 差 P0/(R_s T)（879 K 时 2.67×）。
   - 验证：150 s 公共窗口的多项式导热臂（`--tag w150poly`），趋势判据见 §7.3。
   - 残余：`viscosity.basis` 仍是 `kinematic`（ax 是 dynamic，ν_ax=μ/ρ_g 在 879 K 约 2.6× 大，305 K 则 3D 略大 1.10×）。
     退役条件：3D 落地 gasState 账本。

7. **辐射带沉积在两格式间不是同一读数口径**（用"关辐射"对照把传导项与辐射项拆开；不是崩溃 bug）
   - 对照做法：把孪生/ax 腿的 `initialCondition.solid.particle.emissivity` 置 `0.0`（运行期值，不动
     `radiationProperties`/不改内核），跑 T879 短窗：
     - 3D（poly 臂孪生，`--tag rade0`，CPU 20 s）：`TS_surface` @5/10/12 s = **317.1 / 340.5 / 349.4 K**；
     - ax（窄间隙臂 `darcy=1e7, R=0.0265`，emissivity 0，20 s）：**319.6 / 338.1 / 344.0 K**。
     ⇒ **无辐射基线在 10 s 内差 +2.4 K**（12 s：+5.4 K），即"壁面加热 + 气固导热"的记账是一致的。
   - 于是表面残余温差全部落在辐射项：3D 贡献 @10 s `396.8−340.5 = +56.3 K`、@12 s `411.0−349.4 =
     +61.6 K`；ax 对应 `+31.3 / +36.2 K` ⇒ 3D 的辐射沉积约为 ax 的 **1.7–1.8×**。
   - 但**总功率口径相同**：两格式的 `radiation_surface` 都由 `_band_sv_continuous` 用解析球面积归一，
     `Σ radiation_surface·dx² = 4.7959e-4 = gain(0.236621) × 4πR²(0.0020268)`（本机实测求和），
     所以差异在**沉积分布/取样格**而不在总功率：ax `volume_weighting=cell`（该腿日志 84–98 个环格，
     3D 日志 3500 个壳格），且 ax 的 `TS_surface` 采样点落在 `r=0` 轴楔格（零体积）——与 3D 的近表面
     实格（z=0.1615 m，solid=0.6）本来就不是同一口径。
   - 顺带否掉一个候选：3D 的**离散界面面积**确实偏大（`_interface_area` = 0.003354 m² vs 解析
     0.0020268 m²，**1.655×**），但它只服务 `radiationProperties.surfaceAreaMode`，**不进** band 记账
     （实测把该键设为 `analyticSphere` 后 `radiation_surface` 逐格不变），所以不是 1.8× 的原因。
   - **总功率相同、分布不同（2026-11-03 补测，工具 `scripts/experiments/analyze_band_deposit_profile.py`）**：
     直接比两格式的 `radiation_surface` 场，`Σ sv·dV` 比值 = **1.000000002**（总功率一致到 1e-9），
     但按“距球面深度”分桶差得很远：

     | 深度壳层 | ax 份额 | 3D 份额 | 解析 Beer-Lambert |
     |---|---|---|---|
     | 0–1.25 mm | 65.21 % | 87.42 % | **86.75 %** |
     | 1.25–2.5 mm | 16.32 % | 0.75 % | 13.25 %（该桶只对应 d∈[1.25,1.5] mm 的带内部分） |

     ⇒ 3D 的“实心加权中心体积分”账本**复现了解析沉积剖面**，而 ax 的解析体积分 + PLIC 占用率调和账本
     只把 65 % 的功率放在最外层。总功率相同时，ax 表层的单位体积沉积功率因此更小，这与“3D 表面更热
     （+56 K vs +31 K @10 s）”的方向一致。证据表 `band_deposit_profile.csv`（同目录）。
   - **开关可开了，但解决不了（2026-11-03 二次控制实验）**：`src/LBM/app.py::_band_sv_continuous`
     的解析分支现在只在 `volume_weighting != "solid"` 时生效，所以给 ax 腿写
     `radiationProperties.bandVolumeWeighting: solid` 会真的切到连续簿
     （`scripts/experiments/check_ax_band_weighting.py`：`cells=8100`、`max|Δ|=6.615e-02`、
     `rel=3.646e-01`、"IS honoured"）。但 ax 腿的沉积剖面只从 **65.21 % 移到 66.34 %**（43/98 格），
     3D 仍 87.42 %（解析 86.75 %）⇒ 口径差**主因不是这个开关**。
   - **主因是轴对称网格分辨率**：同一条 ax 腿把 `DX` 由 1 mm 加密到 0.5 mm（`DT` 同步减半以保持
     `dt/dx²`，`configs/park6_ax_dar1e7_2026-11-02/_probe_dx5e4_T879_e50_narrow.yaml`）后，
     0–1.25 mm 份额升到 **78.71 %**（188/312 格），向解析 86.75 % / 3D 87.42 % 靠拢。
     ⇒ 缺陷⑦的处置口径改为**参照侧带分辨不足**（1.5 mm 带在 ax 上只有 1–2 格），与 3D 记账无关。

   - 因此缺陷⑦的精确表述是：**ax 参照臂的 1.5 mm 带被轴对称网格欠分辨**（`DX=1 mm` 时带内只有 1–2 格，
     解析分支的 `w_int = s_frac·w_int/fill` 又在表层做调和），3D 账本这一侧更接近解析；加密参照侧网格
     即可把份额从 65.21 % 推到 78.71 %，说明这不是需要改 3D 记账的缺陷。退役条件：用 `DX=0.5 mm`
     （或更细）的 ax 参照臂重跑对照，两臂表层份额进入同一档且表面温差显著收窄。
   - 处置：登记为**参照侧分辨率残余**，不据此改 3D 辐射记账；判据腿为
     `configs/park6_ax_dar1e7_2026-11-02/_probe_dx5e4_T879_e50_narrow.yaml`（`DX=0.5 mm`，50 s，
     与 3D `w50poly` 同窗），对照结果记在 devlog `e-2026-11-03-07`。退役条件：细网格参照臂把
     表面温差收窄到 ≤ 15 K 或两臂表层份额进入同一档。

8. **热解气「出生焓」（newborn gas 的显热）在 2D/3D 上没有账**（口径差；实现已落地，默认 OFF 等 A/B 决定）
   - 症状：ax 的化学步既注入质量源 `drho`，又把这股新气在**出生温度**上携带的显热记进气相
     （`src/LBM/LBM_ax/_chemical.py:665-686`，即 OpenFOAM 的 `heatUpGas`：
     `TF.dS += (T_s − T_f)·drho/(ρ_phys·v_scale)`；cp 在「气相通道按定容量存温度」的记账里抵消，
     所以除的是 ρ 而不是 ρ·cp）。2D/3D 只注入质量，`basic.pyroMassSourceEnthalpy` 被 loader 当
     "axisymmetric-only" 忽略 ⇒ 3D 的气相少了一块**与 `drho` 同阶**的加热。
   - 修复：`src/LBM/common/_reaction_base.py` 在 `self.LBM.drho[i] = total_gas_source` 之后加编译期
     门控项 `TF.dS[i] += (T_s − T_f)·total_gas_source/(max(ρ,tol)·TF.v_scale)`；开关
     `set_pyro_mass_enthalpy(bool)`（`src/LBM/common/_shared_io.py`），标志
     `_pyro_mass_enthalpy` 缺省 **False**（`_core.py::_init_params`，2D/3D 同一处），loader
     `src/LBM/config/_config_loader.py:1785-1810` 把 `basic.pyroMassSourceEnthalpy` 路由到该 setter
     并打日志；`basic.pyroMassSource` 在 2D/3D 仍只警告（流量通道恒消费 `drho`，键仅为语料兼容保留）。
   - 记账口径残余：2D/3D 没有 gasState/ρ_g 簿，`drho` 与 `ρ[i]` 按同一「格点归一」口径记账
     （305 K 时 ρ_g≈1.1 kg/m³ 与之接近，900 K 时差 2.7×）；本项因此与既有 `drho` 通道**同源同偏差**，
     不是新引入的偏差。退役条件：2D/3D 落地 gasState/ρ_g 簿后重记两侧（与 L17 的物理密度问题合并处理）。
   - 验证：`tests/core/test_pyro_mass_enthalpy_2d3d.py`（快道 8 passed：缺省 OFF、true/false 落到
     solver、`pyroMassSource: false` 必须被报告；慢道 1 passed：16×16 2D 多孔+化学算例跑 60 步，
     断言 `max|TF_on − TF_f| > 0`，若该项被编译期消除则两臂逐位相同）。
   - 双子簿决定：`scripts/experiments/build_park6_3d.py` **仍丢弃**该键（manifest 记录原因），因为
     §7.3–§7.5 的六温度 150 s 证据是在 OFF 簿下产出的。**A/B 已跑完（T879 50 s，2026-11-03）**：
     ON 臂 `variants/T879_park6_3d_end50_dar1e07_w50ent.yaml`（`runs/park6_3d_2026-11-01_w50ent/`）
     vs OFF 臂 `w50poly`（`runs/park6_3d_2026-11-01_w50poly/`），两条腿 `rc=0`、`NANCHECK` 0；
     @50 s 差：`TS_surface` 599.553 vs 599.571 K（**−0.018 K**）、`TF_surface` 642.668 vs 642.680 K
     （−0.012 K）、`TS_center` 317.727 vs 317.727 K（−0.0001 K）、wood 相对差 2.9e-6（转化差 8e-6 pp）。
     方向合理（出生气温度 = 固相温度，此处低于周围气相 ⇒ 气相略降），但**量级只有 1e-2 K**，
     远小于本战役 +20…+60 K 的残余差 ⇒ 该项**不是**幅度差的主因，双胞胎保持 OFF，§7 证据继续有效；
     A/B 采样归档 `raw_sampling/3d_w50ent/park6_T879_3d/T879/`（14 CSV，归档根复现 0 数值差）。
     退役条件：A/B 结论 + 双胞胎簿定型（现为「保持 OFF，除非未来工况气固温差显著变大」）。

## 5. 吞吐与可行性（实测）

- 单步成本实测（`scripts/experiments/_park6_3d_step_profile.py`，CUDA，843k cells，20 步平均）：
  `lb.step()` **39.1 ms/step**（上限 ~25.6 steps/s）；其中 `ab_step_fluid` 28.5 ms（73%）、
  `step_ab_macro_scalar` 6.4 ms（16%）、`update_bc` 3.5 ms、`step_ab_bc_tail` 2.5 ms；
  `update_temperature_BCs`/`step_ab_solid_stream`/`maybe_refresh_evolution` 均 <1 ms
  ⇒ `refreshBackend: kernel` 之后已无 host 每步开销，剩下的是融合内核的真实计算。
- 端到端（含采样/监控/启动 + 同一块 GPU 还要驱动本机 GUI）实测 **11–13 steps/s**；CUDA 相对单线程
  CPU（9–10 steps/s）约 2× 上下，与用户自己的
  `tests/docs/experiments/arch_bench_2026-10-30/bench.json`（2D 15.9k cells：cpu1 28.0 ms、
  cuda_warm 12.6 ms/step）同一量级 —— 该 solver 是「每步固定开销 + 单核公式」受限。
- 两个 Taichi CUDA 进程**并发会死锁**（都卡在 t=0、GPU 0%）；五个 3D 进程并发**编译**会 `MemoryError`
  （15.7 GB 机器，见 `logs/*_cpu.err`）⇒ 六腿必须串行子进程、一次只编译一个（见
  `run_park6_3d_campaign.py`）。每次新 `ti.static` 组合首次编译 ~10–20 min（离线缓存仅在**干净退出**时落盘，
  中途 kill 的腿会把编译白扔）。
- 预算：全时长六腿 = 2.16 M steps ≈ 60 h 单线程/≤30 h GPU ⇒ 不可行。按实测 11 steps/s，`--end 100`
  六腿 ≈ 5–7 h、`--end 50` 六腿 ≈ 2.5–3 h ⇒ 本报告采用**公共窗口 50 s**（20 000 steps/腿），
  ax 参考在 50 s 内已覆盖 X≈0.02%→13.6%（633→879 K）且中心温度分明，物理上可分辨。

## 6. 运行方式

> 下面命令里的 `runs/…` 是本机求解产物（`.gitignore` 已排除 `runs/`）；**只做复核时不必重跑**，
> 用 §7 后那条「归档根」命令读 `raw_sampling/` 即可。`logs/*.log` 同理被 `*.log` 规则排除，
> 六腿日志摘要见 `campaign_log_summary.md`。

```powershell
# 公共窗口 50 s，六温度串行（每腿独立进程；--temps 用空格分隔）
# --darcy 1e7：3D 把阻力降到本 solver 的稳定包络内（见 §4.5；ax 参照腿用 6e10）
.venv/Scripts/python.exe scripts/experiments/run_park6_3d_campaign.py `
    --temps 879 831 783 736 688 633 --end 50 --tag w50d7b --arch cuda --threads 1 `
    --darcy 1e7 --stop-on-fail
# 对照报告（读 3D 与 ax 两条腿的采样 CSV；--end 把双方都截断到公共窗口；主表对 ax 原战役 6e10）
.venv/Scripts/python.exe scripts/experiments/compare_3d_vs_ax_park6.py `
    --d3-root runs/park6_3d_2026-11-01_w50d7b --end 50 `
    --out-dir tests/docs/experiments/park6_3d_2026-11-01
.venv/Scripts/python.exe scripts/experiments/plot_3d_vs_ax_park6.py `
    --dir tests/docs/experiments/park6_3d_2026-11-01
# 阻力匹配的 ax 参照（同一 50 s 窗口、同一 darcy=1e7），消除「6e10→1e7」这个残差的干扰
.venv/Scripts/python.exe scripts/experiments/run_park6_ax_dar1e7.py --end 50
.venv/Scripts/python.exe scripts/experiments/compare_3d_vs_ax_park6.py `
    --d3-root runs/park6_3d_2026-11-01_w50d7b --end 50 --ax-root runs/park6_ax_2026-11-02_dar1e7 `
    --out-dir tests/docs/experiments/park6_3d_2026-11-01/matched_dar1e7
.venv/Scripts/python.exe scripts/experiments/plot_3d_vs_ax_park6.py `
    --dir tests/docs/experiments/park6_3d_2026-11-01/matched_dar1e7
```

辅助仪器：`_park6_3d_probe.py`（生成单腿变体）、`_park6_3d_species_check.py`（固相 mixture cp/k 校验）、
`_park6_3d_nan_probe.py`（逐场 NaN 计数 + `--points` 定点温度）、`_park6_3d_step_profile.py`（分项计时）、
`_park6_3d_rad_diag.py`（辐射带每步升温诊断）。

证据目录：`tests/docs/experiments/park6_3d_2026-11-01/`（`logs/`、`T{T}_park6_3d*_exit.json`、`manifest_3d*.json`、
`park6_3d_vs_ax_*.csv|md`）。

上面 2–5 步可一条命令重生成（含 §7/§7.1 表格回填，数字全部从 CSV 读出，R68）：

```powershell
.venv/Scripts/python.exe scripts/experiments/finalize_park6_3d.py `
    --d3-root runs/park6_3d_2026-11-01_w50d7b --end 50 `
    --evid tests/docs/experiments/park6_3d_2026-11-01 `
    --readme tests/docs/experiments/park6_3d_2026-11-01/README.md
```

原始采样已随报告入库（`raw_sampling/`：3D 六腿 + 阻力匹配 ax 六腿 + 战役 ax 六腿；`runs/` 本身不入库），
所以不跑求解器也能复核全部表格——把三个根指向归档副本即可。实测该命令的产物与仓库内的
`park6_3d_vs_ax_summary.csv`、`matched_dar1e7/park6_3d_vs_ax_summary.csv`、
`park6_3d_vs_ax_heating_parity.csv` **数值逐位一致**（只有 `ax_dir` / `d3_dir` 路径串不同）：

```powershell
$arch = 'tests/docs/experiments/park6_3d_2026-11-01/raw_sampling'
.venv/Scripts/python.exe scripts/experiments/finalize_park6_3d.py `
    --d3-root "$arch/3d_w50d7b" --end 50 `
    --ax-matched "$arch/ax_matched_1e7" --ax-campaign "$arch/ax_campaign_6e10" `
    --evid _tmp/repro_all --readme _tmp/README_repro.md
```

注：归档的 T736 战役腿取自有效重跑（`runs/park6_rerun_2026-10-31`；原战役目录里该腿 CSV 有 NUL 字节洞），
§7.1 的 parity 表已按归档腿重生成，因此上面这条命令与仓库内文件数值一致。

封壳尺度敏感性（§7.2 用；ax 的 106 mm 管内径 ⇔ 3D 侧应为 106 mm 方盒，而非 53 mm）：

```powershell
.venv/Scripts/python.exe scripts/experiments/build_park6_3d_wide.py --temp 879 --end 20
.venv/Scripts/python.exe src/cli.py -c configs/park6_3d_2026-11-01/wide/T879_park6_3d_box106.yaml
```

## 7. 结果

运行设置：**公共窗口 50 s**（各腿 20 000 步）、`--arch cuda`（GPU 单进程串行，避免 CUDA 并发死锁）、
`--threads 1`、`DT=2.5e-3`、`DX=1e-3`、843k cells、采样 1 s、**`darcy=1e7`**（§4.5 的稳定包络）。
原始数据与对照表由脚本生成（不得手写）：
`park6_3d_vs_ax_summary.csv`、`park6_3d_vs_ax_curves_T{T}.csv`、`park6_3d_vs_ax_report.md`、
`park6_3d_vs_ax_curves.png`、`park6_3d_vs_ax_summary.png`。
主表的 ax 侧 = 原 park6 战役（`darcy=6e10` + `pressureEvolution`）；另有**阻力匹配**版
（`runs/park6_ax_2026-11-02_dar1e7`，同一 50 s 窗口、同一 `darcy=1e7`，输出在
`matched_dar1e7/`），用于把 §3 的 `darcy` 残差从差值里摘出去。
生产日志受 `.gitignore` 的 `*.log` 规则排除、不入库，六腿的「`NANCHECK` 行数 = 0 / 20 000 步 /
`LBM finished.`」摘要已摘成 `campaign_log_summary.md` 随报告入库；每腿的 `returncode` 与
`wall_seconds` 在 `T{T}_park6_3dw50d7b_exit.json` / `manifest_3dw50d7b.json`。

ax 参照（由 `scripts/experiments/_park6_ax_reference.py --times "50 100 200"` 从采样 CSV 现算，
X 定义见 §2；T736 取 `runs/park6_rerun_2026-10-31`，其余取 `runs/park6_ofaligned_2026-10-29`；
本次对比取 @50 s 列）：

| T [K] | X_ax @50 s [%] | X_ax @100 s [%] | TS_center_ax @100 s [K] | TS_center_ax @200 s [K] |
|---|---|---|---|---|
| 633 | 0.02 | 0.21 | 361.1 | 484.3 |
| 688 | 0.39 | 2.88 | 378.8 | 528.1 |
| 736 | 2.61 | 8.33 | 395.9 | 560.9 |
| 783 | 5.61 | 16.20 | 412.8 | 586.1 |
| 831 | 9.80 | 27.85 | 430.5 | 607.0 |
| 879 | 13.58 | 40.36 | 448.0 | 625.2 |

3D vs ax（下表由 `scripts/experiments/finalize_park6_3d.py` 从 `park6_3d_vs_ax_summary.csv`
现算填入，禁止手写；`X` 为质量损失百分数、`ΔX` 为百分点，`TS` 均为 50 s 公共窗口末端值）：

<!-- FINALIZE:3D_VS_AX -->
| T [K] | X_ax @50 s [%] | X_3d @50 s [%] | ΔX [pp] | TS_c ax [K] | TS_c 3d [K] | ΔTS_c [K] | TS_s ax [K] | TS_s 3d [K] |
|---|---|---|---|---|---|---|---|---|
| 633 | 0.019 | ≈0 | -0.02 | 310.2 | 309.4 | -0.82 | 582.4 | 394.0 |
| 688 | 0.393 | ≈0 | -0.39 | 312.1 | 311.0 | -1.10 | 640.4 | 421.0 |
| 736 | 2.610 | ≈0 | -2.61 | 314.1 | 312.8 | -1.35 | 673.9 | 448.5 |
| 783 | 5.609 | ≈0 | -5.61 | 316.4 | 314.9 | -1.57 | 699.6 | 479.1 |
| 831 | 9.795 | 0.0006681 | -9.79 | 319.0 | 317.4 | -1.61 | 733.3 | 514.6 |
| 879 | 13.579 | 0.017 | -13.56 | 321.7 | 320.4 | -1.34 | 762.1 | 554.4 |
<!-- /FINALIZE:3D_VS_AX -->

### 7.1 阻力匹配的 ax 参照（把 `darcy 6e10→1e7` 这个残差摘出去）

3D 只能跑 1e7（§4.5），而原战役是 6e10 + `pressureEvolution`。为了区分「几何/网格」与「阻力通道」，
另跑了一组 **同一 50 s 窗口、同一 `darcy=1e7`** 的 ax 参照（`runs/park6_ax_2026-11-02_dar1e7`，
`scripts/experiments/run_park6_ax_dar1e7.py`，六腿各约 254 s）。三者对比由
`scripts/experiments/compare_park6_heating_parity.py` 生成
（`park6_3d_vs_ax_heating_parity.{csv,md}`），@50 s 读数：

<!-- FINALIZE:PARITY -->
| T [K] | 腿 | X@50s [%] | TS_surface@50s [K] | TS_center@50s [K] |
|---|---|---|---|---|
| 633 | lbm3D | ≈0 | 394.0 | 309.4 |
| 633 | ax 匹配 1e7 | ≈0 | 379.3 | 307.1 |
| 633 | ax 战役 6e10 | 0.019 | 582.4 | 310.2 |
| 688 | lbm3D | ≈0 | 421.0 | 311.0 |
| 688 | ax 匹配 1e7 | ≈0 | 402.2 | 307.9 |
| 688 | ax 战役 6e10 | 0.393 | 640.4 | 312.1 |
| 736 | lbm3D | ≈0 | 448.5 | 312.8 |
| 736 | ax 匹配 1e7 | ≈0 | 425.4 | 308.7 |
| 736 | ax 战役 6e10 | 2.610 | 673.9 | 314.1 |
| 783 | lbm3D | ≈0 | 479.1 | 314.9 |
| 783 | ax 匹配 1e7 | ≈0 | 451.3 | 309.7 |
| 783 | ax 战役 6e10 | 5.609 | 699.6 | 316.4 |
| 831 | lbm3D | 0.0006681 | 514.6 | 317.4 |
| 831 | ax 匹配 1e7 | ≈0 | 481.1 | 310.8 |
| 831 | ax 战役 6e10 | 9.795 | 733.3 | 319.0 |
| 879 | lbm3D | 0.017 | 554.4 | 320.4 |
| 879 | ax 匹配 1e7 | 0.009243 | 514.7 | 312.1 |
| 879 | ax 战役 6e10 | 13.579 | 762.1 | 321.7 |
<!-- /FINALIZE:PARITY -->

结论（ax 自身，与 3D 无关）：**同一条 ax 配置，仅把 `darcy` 从 6e10 降到 1e7，879 K 腿的表面温度
@50 s 就从 762 K 掉到 515 K、转化从 13.6 % 掉到 0.009 %。** 也就是说，原战役里「几秒内起火」这一现象
主要由 6e10 + `pressureEvolution` 体积通道带来的强化换热控制，而不是辐射或化学参数。3D 缺的正是这条
通道（§3/§4.5），所以「3D vs 原战役」的差值和「3D vs 阻力匹配 ax」的差值是两件事，必须分开读：
前者度量模型能力差，后者才是几何/网格差。

### 7.2 封壳尺度敏感性（53 mm 方盒 vs 106 mm 方盒）

上表「3D vs 阻力匹配 ax」里还剩一个**几何**残差：ax 的参照域是 2D 轴对称的 106 mm 管内径，球在轴上 ⇒
球面到侧壁 **40.3 mm**；而主战役的 3D 网格是 53×53×300 mm 方盒、球心在半宽处 ⇒ 球面到四个侧壁只有
**13.8 mm**，紧凑约 3×。两者都写「53」，但封壳尺度差了 2×，这会让 3D 侧表面温度系统性偏高、而中心温度
几乎不动（热扩散时间尺度更短）。

为**量化**（而不是重跑整个战役）这一个残差，只补了一条 106×106×300 mm 的 879 K 敏感性腿：
`scripts/experiments/build_park6_3d_wide.py` 从 53 mm 腿逐行改写生成
`configs/park6_3d_2026-11-01/wide/T879_park6_3d_box106.yaml`（几何 0.053→0.106、球心与 7 个采样点
x/y 坐标 0.0265→0.053、输出根切换、`endTime=20 s`、`darcy=1e7`；其余配置与主战役逐行相同，
含 `bandVolumeWeighting: solid`），`--preflight` = 3 370 800 cells / fields 1.33 GB / projected 2.93 GB
（可用 5.26 GB）通过。读数由 `scripts/experiments/compare_park6_enclosure.py` 从两侧采样 CSV 生成
（`park6_enclosure_sensitivity.{csv,md}`）。**保留在证据目录里的这条腿只跑到 t≈11 s**（进程被一次
基础设施重启从外部结束；求解器本身健康、`NANCHECK` 0、温度场单调），因此表只列两腿都干净的 5 s / 10 s：

| t [s] | X box53 [%] | X box106 [%] | ΔX [pp] | TS_s box53 [K] | TS_s box106 [K] | ΔTS_s [K] | TS_c box53 [K] | TS_c box106 [K] |
|---|---|---|---|---|---|---|---|---|
| 5 | 0 | 0 | 0 | 344.13 | 339.32 | +4.81 | 305.01 | 305.00 |
| 10 | 0 | 0 | 0 | 379.64 | 367.36 | +12.28 | 305.02 | 305.00 |

把同一条 ax@1e7 参照放进来（@10 s：`TS_surface` = 349.3 K、`TS_center` = 305.00 K）：

- 53 mm 方盒 − ax = **+30.3 K**；106 mm 方盒 − ax = **+18.1 K**。
- ⇒ 把封壳从 13.8 mm 间隙放大到 40.3 mm，只消掉约 **41 %**（12.3/30.3）的表面温度偏差，
  剩余 +18 K 属于盒子（四角 + 入口流）与 ax 圆柱（轴对称、无角）之间的**形状**差、采样点深浅差
  （3D 在球面内 1.2 mm、ax 在 0.7 mm）以及两格式辐射带记账差（§4 缺陷④）。
- 中心温度在两腿都是 305.0 K（10 s 内热扩散还没到球心），所以这个残差**只影响表面/壳层读数**，
  不影响 §7 表中的 `TS_c` 列。

网格分辨率不变（DX=1e-3、64× 球径），所以这条腿排除了「网格太粗」这一解释：封壳变大而网格不变时，
表面温度向 ax 靠拢 12.3 K，即封壳残差的方向与量级都被钉住；要消掉剩下的 +18 K 需要 106 mm 方盒下的
**六温度**重跑（每腿 3.37 M cells、实测 ~1.8 steps/s ⇒ 50 s 一腿约 7.7 h），本次时间预算内不做，登记为
残差（§8.2）。

### 7.3 150 s 公共窗口的趋势一致性（T879，多项式导热臂，2026-11-03）

50 s 窗口两端转化率都≈0（§7.1 的 `X` 列），无法据此判"趋势"；另外缺陷⑥把流体导热从"炉温下的一个
常数"改成逐格 `κ(T)/ρ_g(T)` 多项式后，早期表面温度比常κ 臂更高（@10 s 396.8 vs 379.6 K）。于是补一条
**延长窗口**的对照腿，判据用 `scripts/experiments/compare_park6_trend.py`（公共窗口 1 s 网格，逐序列
给 RMSE / 偏差 / `slope_ratio` / 半升时间，并按 `rel_rmse ≤ 0.35 且 0.5 ≤ slope_ratio ≤ 2` 判
`trend agrees`）。

- 3D 腿：`run_park6_3d_campaign.py --temps 879 --end 150 --tag w150poly --arch cuda --threads 1
  --darcy 1e7 --stop-on-fail`，20 000→60 000 步，**rc=0，wall 7520.6 s（2.1 h），`NANCHECK` 0**；
  运行根 `runs/park6_3d_2026-11-01_w150poly/`。
- ax 参照三臂（2D，`darcy=1e7`，`sampling.interval 1 s`，每腿 5–10 min）：
  `run_park6_ax_dar1e7.py --radial-extent {0.053,0.0265,0.034} --tag {, _narrow, _area} --end 150`。

**臂表（T879）**

| 臂 | 间隙 | X@10/30/60/100/150 [%] | TS_s@10/30/60/100/150 [K] | TS_c@100/150 [K] |
|---|---|---|---|---|
| ax wide | 40.3 mm | 0 / 0 / 0.061 / 3.55 / 22.79 | 349.3 / 446.2 / 542.9 / 619.4 / 651.5 | 386.7 / 491.0 |
| ax area | 21.3 mm | 0 / 0 / 0.104 / 4.64 / 26.13 | 362.8 / 457.9 / 553.6 / 624.7 / 655.6 | 392.1 / 497.2 |
| ax narrow | 13.8 mm | 0 / 0 / 0.167 / 6.12 / 30.60 | 369.4 / 467.1 / 564.1 / 629.9 / 661.7 | 396.4 / 502.9 |
| **3D polyK** | 13.8 mm | 0 / 0.0019 / 1.10 / 14.39 / **40.36** | 396.8 / 523.3 / 624.7 / 670.7 / **785.2** | 436.5 / 550.9 |

**趋势判据（公共窗口 150 s，三条序列）**

| 参照臂 | 序列 | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | 判读 |
|---|---|---|---|---|---|---|
| ax narrow（主参照，间隙匹配） | TS_surface | 64.29 K | +58.42 K | 0.180 | 1.197 | **trend agrees** |
| 〃 | TS_center | 31.04 K | +23.09 K | 0.157 | 1.321 | **trend agrees** |
| 〃 | X | 6.56 pp | +4.70 pp | 0.214 | 1.565 | **trend agrees** |
| ax area（周长匹配） | TS_surface / TS_center / X | — | +65.5 K / +25.8 K / +5.87 pp | 0.202 / 0.180 / 0.320 | 1.181 / 1.368 / 1.886 | 三条 agree |
| ax wide（原战役 106 mm 管） | TS_surface / TS_center / X | — | +73.4 K / +29.0 K / +6.74 pp | 0.225 / 0.207 / 0.426 | 1.147 / 1.426 / 2.229 | 温度 agree，X 判 different trend |

**判读**

1. **趋势一致**：与间隙匹配 ax 的三条序列（表面温度、中心温度、失重转化）全部 `trend agrees`；
   表面斜率比 1.20、中心 1.32，说明热波推进速率同量级；3D 只是"整条曲线抬高 + 提前一点"。
2. **幅度尚未对齐**：@150 s 表面 +58 K、中心 +23 K、转化 +4.7 pp（3D 40.4 % vs ax 30.6 %）。
   这一偏差方向上与已登记的三个残差一致（§7.2 封壳只解释约 41 %；§4 缺陷⑦ 辐射沉积口径 1.7–1.8×；
   §3 的 `viscosity.basis: kinematic`），**不给"已定量对齐"的结论**。
3. 与 106 mm 管（原战役参考域）比，转化序列已越过判据阈值（rel 0.426）：说明"3D 比原战役热得快"
   主要来自封壳尺度差，而不是化学/物性参数差。
4. 复现：`compare_park6_trend.py --d3-root runs/park6_3d_2026-11-01_w150poly --d3-tag 3d
   --ax-root runs/park6_ax_2026-11-02_dar1e7_narrow --temps 879 --end 150`（三臂趋势 CSV 已归档为
   `park6_3d_vs_ax_trend_150s_{narrow,area,wide}.csv`；原始采样进
   `raw_sampling/{3d_w150poly, ax_{wide,narrow,area}_1e7_150s}`，布局为 `park6_T{T}_3d/T{T}/` 与
   `park6_T{T}/T{T}/`）。

### 7.4 多项式导热臂的双温度读数（50 s × 2 + 150 s × 2，2026-11-03）

§7 的六温度表用的是**常数导热簿**（缺陷⑥修复前）；§7.3 只有 T879 一条多项式臂。本节补齐多项式臂
（`κ(T)/ρ_g(T)` 四次多项式，即与 ax Eucken 逐格等价的那本账）：50 s 覆盖 879/831，150 s 覆盖 879/831，
并补一条**总固相能量**独立判据，用来把缺陷⑦（沉积分布）与"3D 沉积更多能量"分开。

- 命令：
  - `run_park6_3d_campaign.py --temps 879 831 --end 50 --tag w50poly --arch cuda --threads 1 --darcy 1e7 --stop-on-fail`
    （两条跑完主动停掉，把 GPU 让给 150 s 复跑；其余四温的 50 s 读数仍在 §7 的常数簿表里）
  - `run_park6_3d_campaign.py --temps 831 --end 150 --tag w150poly --arch cuda --threads 1 --darcy 1e7 --stop-on-fail`
    （150 s 的 T879 已在 §7.3）
- 腿账（全部 `rc=0`、`NANCHECK` 计数 0）：w50poly T879 `wall 1784.3 s`、T831 `1974.2 s`；
  150 s T831 `wall 5122.9 s`（60 000 步，2026-11-03T03:39 完成）。

**50 s（仍在预热段：两端 X 都 < 0.3 %）**

| T | 臂 | X@50 s [%] | TS_s@50 s [K] | TS_c@50 s [K] |
|---|---|---|---|---|
| 879 | ax 阻力匹配（narrow） | 0.03294 | 536.3 | 314.1 |
| 879 | ax 原战役（6e10） | 13.58 | 762.1 | 321.7 |
| 879 | **3D 多项式簿** | **0.2692** | **599.6** | **317.7** |
| 831 | ax 阻力匹配（wide） | −0.0001714 | 481.1 | 310.8 |
| 831 | **3D 多项式簿** | **0.02733** | **555.9** | **315.4** |

**150 s（进入转化区）**

| T | 臂 | X@150 s [%] | TS_s@150 s [K] | TS_c@150 s [K] |
|---|---|---|---|---|
| 879 | ax narrow | 30.60 | 661.7 | 502.9 |
| 879 | **3D 多项式** | **40.36** | **785.2** | **550.9** |
| 831 | ax wide（原战役 106 mm 管） | 8.552 | 628.4 | 465.9 |
| 831 | ax area（周长匹配） | 10.31 | 631.7 | 472.1 |
| 831 | ax narrow（间隙匹配） | 12.73 | 635.6 | 478.1 |
| 831 | **3D 多项式** | **23.58** | **677.4** | **529.4** |

**趋势判据（150 s 公共窗口，1 s 网格；agree = `rel_rmse ≤ 0.35` 且 `0.5 ≤ slope_ratio ≤ 2`）**

| T | 参照臂 | 序列 | rel_rmse | 斜率比 | 判读 |
|---|---|---|---|---|---|
| 879 | ax narrow | TS_surface / TS_center / X | 0.180 / 0.157 / 0.214 | 1.197 / 1.321 / 1.565 | 三条 **agree** |
| 831 | ax narrow | TS_surface / TS_center | 0.134 / 0.167 | 1.015 / 1.359 | **agree** |
| 831 | ax narrow | X | 0.367 | 2.233 | different trend（3D 23.6 % vs ax 12.7 %，略越阈值） |

**总固相能量判据（缺陷⑦的独立验证，12 s 短腿）**

`compare_park6_energy_diag.py` 给两格式都加采样 `global_integral field: TS.S`（`runs/_probe_energydiag/…`），
比较 `Σ TS.S·dV` 的**相对增量** `(I(t)−I(0))/I(0)` 之比 `3D/ax`：
2 s 0.911 → 5 s 0.969 → 8 s 0.998 → 10 s 1.008 → 12 s 1.014，均值 **0.980**。
⇒ 3D 的辐射带**沉积总能量与 ax 一致（±2 %）**；3D 表面更热的原因只是**分布**（87.42 % vs 65.21 % 落在
最外层 1.25 mm，见 §4 缺陷⑦），不是"多给了能量"。归档 `energy_diag_T879.csv`。

**判读**

1. 多项式簿是**记账正确**的一本账，且在 150 s、两个温度上趋势与 ax 一致（表面/中心 5 条序列全部 agree）。
2. 幅度仍未对齐：@150 s 表面 +123 K（879）/ +42 K（831 均值偏差），中心 +48 K / +51 K。方向与三条已登记
   残差一致（§7.2 封壳约 41 %、§4 缺陷⑦ 沉积分布、§3 `viscosity.basis: kinematic`），**不给"数值已对齐"**。
3. 831 K 的转化序列斜率比 2.23（3D 23.6 % vs ax 12.7 %）是**下一轮要拆的残差**：方向可由缺陷⑦解释
   （ax 最外层只拿到 65 % 功率本应更慢），但尚未定量归因。
4. 复现与归档：
   - 能量判据腿由 `scripts/experiments/make_park6_energy_diag.py` 生成（R50 文本外科，两次运行逐字节一致），
     再用 `src/cli.py -c configs/park6_3d_2026-11-01/_probe_energy_3d.yaml` 与
     `src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/_probe_energy_ax.yaml` 各跑 12 s；
   - 读数：`compare_park6_arms.py --d3 d3_poly150=runs/park6_3d_2026-11-01_w150poly …`、
     `compare_park6_trend.py --d3-root runs/park6_3d_2026-11-01_w150poly --ax-root runs/park6_ax_2026-11-02_dar1e7_narrow --temps 879 831 --end 150`、
     `compare_park6_energy_diag.py --ax runs/_probe_energydiag/park6_T879_ax/T879 --d3 runs/_probe_energydiag/park6_T879_3d/T879 --times "2,5,8,10,12"`；
   - 原始采样：`raw_sampling/{3d_w50poly, 3d_w150poly, ax_{wide,narrow,area}_1e7_150s}`（含 T831 腿），
     趋势 CSV：`trend_poly150_narrow/park6_3d_vs_ax_trend.csv`、`trend_poly150_narrow831/…`，
     能量 CSV：`energy_diag_T879.csv`。

### 7.5 六温度 × 150 s 公共窗口（多项式导热簿，2026-11-03）

§7.3/§7.4 的 150 s 结论只覆盖 879/831 两温；为了不把「趋势一致」压在两个点上，把其余四温补齐到同一窗口
（每腿 ~85 min：~15 min JIT 编译 + 60 000 步 @ ~11 steps/s）。判据与 §7.3 相同
（`compare_park6_trend.py`：agree = `rel_rmse ≤ 0.35` 且 `0.5 ≤ slope_ratio ≤ 2`），另加一条**残差归因**：
把 `X` 对 `TS_surface` / `TS_center` 而不是对时间作图（`compare_park6_x_vs_tsurface.py`），
看哪个温度能「吸收」掉转化差（collapse_ratio = 等温残差 / 时间偏差，< 0.35 即解释掉）。

- 3D：`run_park6_3d_campaign.py --temps 783 736 688 633 --end 150 --tag w150poly --arch cuda --threads 1 --darcy 1e7`
  （879/831 已在前一节）。
- ax 参照：`run_park6_ax_dar1e7.py --temps 633 688 736 783 831 879 --end 150 --tag _narrow --radial-extent 0.0265`
  （间隙匹配臂，2D，每腿 8–10 min）。
- 一条命令出全部表：`scripts/experiments/finalize_park6_150s.py`（下面三张表由它填，不手抄）。

**臂表（公共窗口末端）**

<!-- FINALIZE:150S_ARMS -->
| T | ax X@150s [%] | 3D X@150s [%] | ΔX [pp] | ax TS_s [K] | 3D TS_s [K] | ax TS_c [K] | 3D TS_c [K] |
|---|---|---|---|---|---|---|---|
| 879 | 30.595 | 40.355 | +9.76 | 661.7 | 785.2 | 502.9 | 550.9 |
| 831 | 12.733 | 23.578 | +10.845 | 635.6 | 677.4 | 478.1 | 529.4 |
| 783 | 3.0503 | 9.1288 | +6.0785 | 607.6 | 639.7 | 452.4 | 501.8 |
| 736 | 0.39683 | 1.8775 | +1.4807 | 567.2 | 607.8 | 428.6 | 469.9 |
| 688 | 0.023536 | 0.15979 | +0.13625 | 523.1 | 563.1 | 406.7 | 438.4 |
| 633 | -0.003826 | 0.00049582 | +0.0043219 | 476.5 | 510.1 | 384.6 | 406.9 |
<!-- /FINALIZE:150S_ARMS -->

**趋势判据**

<!-- FINALIZE:150S_TREND -->
| T | 序列 | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | 判读 |
|---|---|---|---|---|---|---|
| 879 | TS_surface | 64.29 | +58.42 | 0.180 | 1.197 | **trend agrees** |
| 879 | TS_center | 31.04 | +23.09 | 0.157 | 1.321 | **trend agrees** |
| 879 | X | 6.56 | +4.70 | 0.214 | 1.565 | **trend agrees** |
| 831 | TS_surface | 44.14 | +42.40 | 0.134 | 1.015 | **trend agrees** |
| 831 | TS_center | 28.90 | +20.92 | 0.167 | 1.359 | **trend agrees** |
| 831 | X | 4.68 | +2.93 | 0.367 | 2.233 | **different trend** |
| 783 | TS_surface | 41.83 | +40.16 | 0.138 | 1.061 | **trend agrees** |
| 783 | TS_center | 24.74 | +17.53 | 0.168 | 1.370 | **trend agrees** |
| 783 | X | 2.00 | +1.08 | 0.657 | 3.579 | **different trend** |
| 736 | TS_surface | 38.75 | +37.05 | 0.148 | 1.125 | **trend agrees** |
| 736 | TS_center | 19.63 | +13.78 | 0.159 | 1.354 | **trend agrees** |
| 736 | X | 0.40 | +0.19 | 1.000 | 5.154 | **different trend** |
| 688 | TS_surface | 33.16 | +31.42 | 0.152 | 1.156 | **trend agrees** |
| 688 | TS_center | 14.82 | +10.36 | 0.146 | 1.326 | **trend agrees** |
| 688 | X | 0.03 | +0.01 | 1.411 | 10.567 | **different trend** |
| 633 | TS_surface | 26.20 | +24.60 | 0.153 | 1.176 | **trend agrees** |
| 633 | TS_center | 10.32 | +7.18 | 0.130 | 1.292 | **trend agrees** |
| 633 | X | 0.00 | +0.00 | 0.315 | -0.025 | **different trend** |
<!-- /FINALIZE:150S_TREND -->

**残差归因（等温比较）**

<!-- FINALIZE:150S_ATTRIB -->
| T | 时间偏差 [pp] | 表面温等温残差 [pp] | 表面温 ratio | 中心温等温残差 [pp] | 中心温 ratio |
|---|---|---|---|---|---|
| 879 | +4.70 | 4.49 | 0.96 | 1.42 | 0.30 |
| 831 | +2.95 | 1.63 | 0.55 | 0.87 | 0.30 |
| 783 | +1.10 | 0.39 | 0.36 | 0.40 | 0.36 |
| 736 | +0.19 | 0.05 | 0.28 | 0.07 | 0.36 |
| 688 | +0.02 | 0.00 | 0.22 | 0.01 | 0.41 |
| 633 | +0.00 | 0.00 | 1.49 | 0.00 | 2.41 |
<!-- /FINALIZE:150S_ATTRIB -->

**等效炉温（把 3D 转化率反演到 ax 的 `X_end(T)` 曲线上）**

<!-- FINALIZE:150S_EQUIV -->
| T [K] | X_ax@150 s [%] | X_3d@150 s [%] | 等效 ax 炉温 [K] | dT_eff [K] |
|---|---|---|---|---|
| 879 | 30.6 | 40.36 | >max | — |
| 831 | 12.73 | 23.58 | 860.1 | +29.1 |
| 783 | 3.05 | 9.129 | 813.1 | +30.1 |
| 736 | 0.3968 | 1.877 | 信号太小 | — |
| 688 | 0.02354 | 0.1598 | 信号太小 | — |
| 633 | -0.003826 | 0.0004958 | 信号太小 | — |
mean dT_eff = +29.6 K over 2 temperatures
<!-- /FINALIZE:150S_EQUIV -->

数据与复现：六腿采样已归档为 `raw_sampling/3d_w150poly/park6_T{T}_3d/T{T}/`（6×14 CSV，由
`scripts/experiments/archive_park6_sampling.py` 完成），ax 侧在 `raw_sampling/ax_narrow_1e7_150s/`；
用 `finalize_park6_150s.py --d3-root …/raw_sampling/3d_w150poly --ax-root …/raw_sampling/ax_narrow_1e7_150s`
重跑可复现本节表格（趋势 CSV 与提交版 0 处数值差）。图：`poly150_narrow/park6_3d_vs_ax_150s_curves.png`
（三面板曲线）、`poly150_narrow/park6_3d_vs_ax_150s_collapse.png`（`X`–温度塌缩图）。

**判读**

1. 表面/中心温度在**六个温度**上都与 ax 同趋势：`TS_surface` rel_rmse 0.134–0.180、斜率比 1.015–1.197；
   `TS_center` 0.130–0.168、斜率比 1.292–1.370。差别是整条曲线抬高，且抬升随温度单调增大
   （表面 150 s：633 +24.6 K → 879 +58.4 K；中心：+7.2 K → +23.1 K），方向与 §7.2 封壳尺度、
   §4 缺陷⑦ 沉积分布一致。
2. 转化率 3D 更快，倍率随温度降低单调放大：879 1.32× → 831 1.85× → 783 3.0× → 736 4.7× → 688 6.8×；
   这是陡 Arrhenius 对「小幅热史差」的放大，不是化学记账差。736 K 以下两端转化都 <1 %（633 K 的 ax 甚至
   是 −0.0038 % 的质量簿噪声），`X` 一栏只能按「同向」读，不能按「同幅」读。
3. 等温归因：把 `X` 对**中心温度**作比较时 collapse_ratio = 0.30–0.36（736–879 K，判据 <0.35）⇒
   化学/动力学记账一致，转化差由热史（壳层更热 → 中心更热）解释；对**表面温度**作比较时 ratio = 0.22–0.96
   （879 K 处 0.96）⇒ 表面温度单独解释不了。这条把「3D 化学更快」这个可能的误读关掉了。
4. 等效炉温：把每个 3D 转化率反演到 ax 的 `X_end(T)` 曲线上，只有两端转化都 >1 % 的两个温度可反演：
   `dT_eff` = +30.1 K (783)、+29.1 K (831)，均值 **+29.6 K** ⇒ 3D 等价于「同一套化学、炉温高约 30 K」。
   常数偏移是热史偏差的指纹；若化学/动力学记账不同，`dT_eff` 会随温度系统性漂移。879 K 的 3D 转化率超出
   ax 参照上限（40.36 % > 30.6 %）按「>max」登记，736 K 以下按「信号太小」登记，两种情形都**不外推**。

### 7.6 升温速率的物理界与「原战役升温过快」的归因（2026-11-03，T879）

用户观察：ax 战役 **十来分钟就升到 800+ K**，怀疑 ax 有问题。为此写了一个与两套求解器无关的
一维径向参考解（`scripts/experiments/check_park6_heatup_physics.py`）：25.4 mm 木球、`ρ_s=630`、
木→炭的 `k/cp` 混合、球面辐射带按 `gain = 1−exp(−a_s·λ) = 0.2366` 只沉积在顶部 λ=1.5 mm，另给一个
「孔隙气=壁温」的交换上界（`h·a = exchangeCoef·exchangeSurface = 2.0×1e5 W m⁻³ K⁻¹`）。
两条参考线：`rad only`（只有辐射带，下界）与 `rad+exchange`（孔隙气被壁温钉住，上界）。

| t [s] | 参考 rad-only | 参考 rad+exch（上界） | ax 战役 6e10 | ax 匹配 1e7 | 3D 多项式臂 | ax 细化网格 1e7 |
|---|---|---|---|---|---|---|
| 10 | 346.5 | 844.2 | **705.1** | 369.4 | 396.8 | 355.8 |
| 30 | 398.8 | 878.9 | **749.4** | 467.1 | 523.3 | 408.1 (23 s) |
| 50 | 440.3 | 879.0 | **762.1** | 536.3 | 599.6 | 490.7 |
| 150 | 641.0 | 879.0 | **838.0** | 661.7 | 785.2 | — |
| 300 | 810.1 | 879.0 | 877.1 | 859.5 | — | — |

判读：

补充：ax 匹配臂（1e7, narrow）已有 300 s 读数 `TS_surface = 859.5 K`（X@300 = 79.15 %），
比辐射带下界 810.1 K 高 6 %，仍在物理界内；这就是「高转化段」可用的匹配参照
（归档 `raw_sampling/ax_narrow_1e7_300s/`，T879/T831 各 14 CSV）。

1. **只靠辐射带**，305 K 的壳层在 50 s 只应到 ~440 K、300 s 到 ~810 K。ax 匹配臂（1e7）50 s 536 K
   （+22%）、150 s 662 K（+3%）——落在物理界内；3D 50 s 600 K（+36%）、150 s 785 K（+22%）——也落在界内，
   但比 ax 高，方向与 §7.3 一致。**「十来分钟到 800+ K」对 1e7 臂是相符的（300 s ≈ 810–860 K）**。
2. **ax 战役臂（6e10 + pressureEvolution）在 10 s 就到 705 K**（≈2× 辐射带下界），30 s 749 K，50 s 762 K；
   同一套配置只把 `darcy` 从 6e10 换成 1e7，50 s 温度掉 226 K、10 s 掉 336 K。**所以「升温过快」是
   6e10 那套配置的性质，不是炉子物理**；6e10 已超出晶格载体在 `DX=1e-3` 下的可达上限
   （`D_c ≤ 1.1e7 m⁻²`，见 devlog 2026-10-22），这条腿只能当「参照侧记账差」读，不能当物理真值。
3. **细化网格的 ax 反而更冷**（10 s 355.8 K vs 粗网格 369.4 K；50 s 490.7 K vs 536.3 K，低 9%）⇒
   粗网格的参照自己偏高，用粗网格 ax 去要求 3D 对齐会系统性地要求 3D 更快升温。注意这**不能**解释
   3D 偏高（细化后 ax 更冷、差距反而从 +63 K 扩到 +109 K），只能解释「粗网格参照本身不硬」。
4. 结论：**用户的怀疑方向对，但对象是 6e10 战役臂**。与 3D 可比的是 1e7 匹配臂（本仓库 §7.1/§7.3 用的就是它）；
   3D 的升温速率在物理界内、比 ax 匹配臂高 20–35%，差的来源仍是 §7.3 的「气膜更热 + 沉积剖面」。

数据：`tests/docs/experiments/park6_3d_2026-11-01/heatup_physics_reference.csv`；
归档采样：`raw_sampling/ax_refined_1e7_50s/park6_T879/T879/`（DX=0.5 mm、DT=0.625 ms）、
`raw_sampling/ax_depth_1e7_50s/park6_T879/T879/`（粗网格 11.5/12.0/12.5 mm 三深度剖面）；
复现：`.venv/Scripts/python.exe scripts/experiments/check_park6_heatup_physics.py --csv <out>`。

### 7.7 沉积剖面的定量拷问：它不是 +27 K/+63 K 的主因（2026-11-03）

§7.6 的一维参考解还可以只改「顶部 1.25 mm 内的功率份额」而不改总功率，用来判定缺陷⑦的
「剖面差」到底能解释多少温差。结果（`check_park6_heatup_physics.py --profiles`）：

| 顶部 1.25 mm 份额 | Tsurf@10 s | Tsurf@30 s | Tsurf@50 s |
|---|---|---|---|
| 0.6521（ax 粗网格实测） | 342.2 | 393.7 | 434.8 |
| 0.7871（ax 细化网格实测） | 344.8 | 396.9 | 438.2 |
| 0.8742（3D 实测） | 346.6 | 398.9 | 440.4 |
| 1.0（全部功率在最外层） | 346.5 | 398.8 | 440.3 |

判读：**在总功率相同的条件下，剖面从 65 % 拉到 87 % 只改变表面温度 4–5 K**（1.5 mm 内的
传导在数秒内就把沉积层抹平）。而 3D 与 ax 匹配臂的实测差是 10 s +27 K、50 s +63 K。
⇒ 缺陷⑦ 的「剖面差」**不能**作为主因，L17 与 §4 的措辞按本条收窄：剖面差是已量化的记账差
（影响 ~5 K 量级），主因仍在 3D 的 PLIC 切割壳层（`solid=0.416` 的壳单元把功率换成更高的
局部 ΔT）与气-固耦合的离散差上，尚未分离到单一条目。

### 7.8 封壳与网格同时匹配下的值对照（T879，2026-11-03）

> **勘误（2026-11-14）**：本节第 2 条判读里的「10 s 只剩 +2.4 K」是**几何错配**对子的读数
> （106 mm 方盒 ↔ **53 mm 窄管** `ax_narrow`，R = 26.5 mm；窄管在 10 s 比几何匹配的 106 mm 管热 20 K，
> 正好把 3D 的多余热抵消掉）。**几何正确**的一对是 106 mm 方盒 ↔ 106 mm 管（`ax_wide`，`nx = 54`），
> 10 s 是 **+22.5 K**，且这一对推到 32 s 会长到 **+52.9 K**（§7.25.30，`compare_park6_box106_growth.py`）。
> 所以「封壳越接近 3D 盒，前 10 s 的差越小」这句作废；封壳匹配只把 5 s 的差从 +27 K 收到 +17 K，
> 不改变「差随时间累积」的形状。等深度版本见 §7.11（带同款勘误横幅）与 §7.14。

§7.2 只把封壳敏感性做到 10 s，那时转化还没开始。这一节把值对照推到 30 s，并且把「网格」这个混淆项也摆上桌：**单点探头温度的离散误差与 3D/ax 的差同量级**，所以结论只能按「误差内」表述。

两件事同时做：

1. **封壳匹配**：把 3D 方盒从 53×53 mm 放大到 106×106 mm（侧向间隙 53 − 12.7 = 40.3 mm，与 ax 战役管 r ≤ 53 mm 一致）；另补两把 ax 尺 —— 与 3D 盒同间隙的窄管（R = 26.5 mm）和侧面积匹配管（R = 67 mm，周长 0.421 m ≈ 方盒 4 × 0.106 = 0.424 m）。
2. **网格匹配**：两侧都用 `DX = 1 mm`；再用 ax 的 0.5 mm / 0.25 mm 加密腿量「参照自己的网格误差」。

| arm | TS_surface@5s | TS_center@5s | TS_surface@10s | TS_center@10s | TS_surface@15s | TS_center@15s | TS_surface@20s | TS_center@20s | TS_surface@25s | TS_center@25s | TS_surface@30s | TS_center@30s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ax_wide | 322.9 | 305.0 | 349.3 | 305.0 | 377.6 | 305.0 | 402.9 | 305.0 | 425.5 | 305.1 | 446.2 | 305.4 |
| ax_narrow | 336.5 | 305.0 | 369.4 | 305.0 | 397.9 | 305.0 | 423.3 | 305.0 | 446.2 | 305.2 | 467.1 | 305.6 |
| ax_refined | 331.3 | 305.0 | 355.8 | 305.0 | 377.5 | 305.0 | 397.1 | 305.0 | 415.2 | 305.1 | 432.0 | 305.4 |
| ax_area67 | 322.2 | 305.0 | 341.9 | 305.0 | 370.0 | 305.0 | 396.3 | 305.0 | 419.8 | 305.1 | 441.0 | 305.4 |
| d3_box53 | 350.2 | 305.0 | 396.8 | 305.0 | 436.1 | 305.0 | 469.3 | 305.0 | 498.0 | 305.2 | 523.3 | 305.6 |
| d3_box106 | 339.8 | 305.0 | 371.8 | 305.0 | 406.5 | 305.0 | 439.9 | 305.0 | 470.2 | 305.1 | 497.0 | 305.4 |

### ax mesh convergence at 11.5 mm depth (TS, K)

| mesh | t=4s | t=5s | t=10s | t=20s |
|---|---|---|---|---|
| coarse 1.0 mm | 329.4 | 336.5 | 369.4 | 423.3 |
| refined 0.5 mm | 320.2 | 324.5 | 345.9 | 384.7 |
| refined 0.25 mm | 320.3 | 324.5 | — | — |

**读法（四条判据）**

1. **球心温度对平**：`d3_box106` 与 `ax_narrow` 在 5–30 s 的 `TS_center` 差 ≤ 0.2 K（305.0 → 305.4 K vs 305.0 → 305.6 K）⇒ 球心热史一致，这是真正的「值对齐」项，且与探头位置/网格无关。
2. **表面单点**：`d3_box106` − `ax_narrow` = +3.3 / +2.4 / +8.6 / +16.6 / +24.0 / +29.9 K（5/10/15/20/25/30 s）；对战役宽管是 +16.9 … +50.8 K，对面积匹配管是 +17.6 … +56.0 K ⇒ 封壳越接近 3D 盒，前 10 s 的差越小（10 s 只剩 +2.4 K）。
3. **参照侧网格误差**：同一把 ax 尺 `DX` 1.0 → 0.5 mm 在 4/5/10/20 s 掉 −9.2 / −12.0 / −23.5 / −38.6 K，而 0.5 mm 与 0.25 mm 在 4–5 s 只差 0.1 K ⇒ **0.5 mm 已收敛、1 mm 过读 ~9–39 K**。也就是说上表 1 mm 的表面列本身带 ±(10–40) K 的系统偏置。
4. ⇒ 早期（≤ 10 s）3D 与 ax 的表面差（+2…+3 K）落在参照网格误差内，可称「值一致」；到 30 s 的 +30 K 已与参照自身的过读同量级（且 3D 侧 1 mm 网格同机制、未量化），所以**表面温度的定量对齐目前只能断到「同量级、误差带内存疑」**；权威结论仍取中心温度、总固相能量与六温度趋势。

能量口径（与探头/网格无关）：六温度 150 s 腿上总固相能量相对增量比 `3D/ax = 0.980`（§7.4）⇒ 沉积总量一致到 2 %。

复现：

```bash
.venv/Scripts/python.exe scripts/experiments/compare_park6_enclosure_value.py \
    --times 5 10 15 20 25 30 --times-mesh 4 5 10 20 \
    --csv tests/docs/experiments/park6_3d_2026-11-01/enclosure_value_30s.csv
```

数据：`raw_sampling/3d_box106/park6_T879_3d/T879/`（14 CSV）、`raw_sampling/ax_narrow_1e7_150s/`、`raw_sampling/ax_wide_1e7_150s/`、`raw_sampling/ax_area67_1e7_50s/`、`runs/_probe_axdepth5e4`（0.5 mm 收敛腿）。

### 7.9 气膜温度把残余差定位成「随时间累积的壳层过热」（T879，2026-11-03）

§7.8 的封壳匹配把 10 s 的表面差压到 +2.4 K，但 30 s 又涨到 +30 K。为了判断这是「记账错位」还是「累积加热差」，专门在 ax 侧补了一个与 3D 气膜探针**同深度**（z = 0.1629 m = 离球心 12.9 mm、自由气）的点 `TF_d129`（配置 `_probe_depth129_T879_e30_narrow.yaml`，30 s，`rc=0`）：

| t [s] | 3D 气膜 `TF`（12.9 mm） | ax `TF_d129`（12.9 mm） | ΔTF | 3D 固相 `TS_surface`（11.5 mm） | ax 固相近表面（12.0–12.5 mm） | ΔTS |
|---|---|---|---|---|---|---|
| 10 | 424.6 | 425.7 | **−1.1** | 371.8 | 369.4 | +2.4 |
| 20 | 511.7 | 474.3 | +37.4 | 439.9 | 423.3 | +16.6 |
| 30 | 558.3 | 513.1 | **+45.2** | 497.0 | 467.1 | +29.9 |

**读法**

1. **10 s 时气膜温度两边完全一致（−1.1 K）**，固相表面也只剩 +2.4 K ⇒ 初始条件、边界条件、气固交换、辐射带总功率这些「记账项」在早期是对的。
2. 之后两个量一起单调拉开（20 s：气膜 +37.4 K、固相 +16.6 K；30 s：+45.2 K / +29.9 K）⇒ 差异是**随时间累积的壳层过热**，而不是某一项接错。
3. 累积项的可疑来源按优先级：① 辐射带沉积剖面（3D 87.4 % 落在 0–1.25 mm vs ax 65.2 %，§7.7 的 1D 判据说剖面单独只值 4–5 K，但与气固耦合后可能放大）；② 3D 侧 1 mm 网格对 1.5 mm 吸收带 + PLIC 切壳单元的处理（切壳 `solid=0.416`、ρc_p 更小 ⇒ 局部 ΔT 更高）；③ 气固交换在切壳单元上的离散（`exchangeSurface×occupancy`）。
4. 结论：残差的性质已从「未知混淆」收窄为「累积壳层过热」，下一步用 **3D 侧网格加密**（box53 0.5 mm，6.7 M 单元，8 GB 卡可跑）来判定它是否来自离散——若加密后与 ax 0.5 mm 收敛腿对上，则残差属离散项、不再是模型缺陷。

复现：`.venv/Scripts/python.exe -X utf8 src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/_probe_depth129_T879_e30_narrow.yaml`（CPU，30 s）；3D 侧用 `d3_box106`。

### 7.10 判别实验：3D 侧网格方向 与 辐射项拆分（T879，2026-11-03）

> **⚠ 等深度修正（2026-11-03 晚，见 §7.10（六））**：本节及 §7.10.5 的残差数字是用**固定采样 z**
> 比较的，而点采样索引是 `int(round(z/dx))`（`src/LBM/sampling.py:422-424`），同一 z 在不同网格上
> 落在不同深度（1 mm 网格为 12.5 mm 切壳单元，0.6625 mm 网格为 12.0 mm，ax 0.5 mm 为 11.75 mm），
> 1 mm ax 的三个 z（161.5/162.0/162.5 mm）还会**折叠进同一单元**。按单元中心对齐后重测，表面残差
> 显著变小并随加密单调收敛（见（六）），**本节表格中的「+1…+25 K 同号且随时间增长」不是等深度结论**。

§7.9 把残差定位成「随时间累积的壳层过热」：10 s 时气膜/固相/球心都对平（−1.1 / +2.4 / 0.0 K），
30 s 拉开到 +45.2 / +29.9 / ≤0.2 K。剩下两个可判别项：

1. **离散方向**：1 mm 网格对 1.5 mm 吸收带 + PLIC 切壳单元是否把沉积功率过度集中？
   用 2 mm 对照（更粗 ⇒ 若变热则误差同向放大；若变冷则 1 mm 已过细）。
2. **辐射项**：把 3D 的辐射关掉（`emissivity: 0`），与 ax 的无辐射对照配成对，
   看「有辐射/无辐射」的温差是不是 3D 明显更大。

运行方式（GPU 单租户，串行）：

```bash
.venv/Scripts/python.exe src/cli.py -c configs/park6_3d_2026-11-01/mesh/T879_park6_3d_dx2mm.yaml       # 26x26x150=101400 单元
.venv/Scripts/python.exe src/cli.py -c configs/park6_3d_2026-11-01/mesh/T879_park6_3d_rade0_30s.yaml    # 同 twins，emissivity 0，30 s
.venv/Scripts/python.exe scripts/experiments/compare_park6_mesh_direction.py --times 5,10,15,20
```

轴向上把同一批探针（`TS_surface` 11.5 mm、`TS_center`、`TF_surface` 12.9 mm）在
各臂上取同一时刻比较；`compare_park6_mesh_direction.py` 也打印相对 `ax_narrow_1mm` 的表面差。

<!-- FINALIZE:MESH_DIRECTION -->

**（一）网格方向（已测，T879，`TS_surface`，K）**

| t [s] | 3D 2.0 mm | 3D 1.0 mm | 3D 0.66 mm | 3D 外推 T0 (p) | ax 1.0 mm d115 | ax 0.5 mm d115 | T0 − ax 0.5 |
|---|---|---|---|---|---|---|---|
| 3 | 356.4 | 330.4 | 322.7 | **311.0** (1.22) | 322.1 | 316.1 | −5.1 |
| 5 | 396.9 | 350.2 | 338.8 | **325.8** (1.54) | 336.5 | 324.5 | +1.3 |
| 9 | 468.2 | 388.0 | 370.8 | **354.7** (1.77) | 363.2 | 341.7 | +13.0 |
| 10 | 483.3 | 396.8 | 378.2 | **360.9** (1.77) | 369.4 | 345.9 | +15.0 |
| 15 | 545.9 | 436.1 | 411.7 | **387.8** (1.71) | 397.9 | 366.0 | +21.9 |
| 19 | 584.1 | 463.1 | 435.0 | **405.9** (1.64) | 418.4 | 381.0 | +24.9 |

> **深度标尺修正（2026-11-03，本轮补测）**：3D 的 `TS_surface` 探针在轴心 z=0.1615 ⇒ 离球心
> **11.5 mm**；因此对照必须取 ax 的 `TS_d115`（同为 11.5 mm），不能用 ax 的 `TS_surface`（z=0.162，
> **12.0 mm**，比 11.5 mm 处高约 10 K）。上一版表格拿 ax `TS_surface` 与 3D 的 11.5 mm 探针比，
> 把残差低估了约 10 K（当时记 +5.2 K @10 s，按同深度实为 **+15.0 K**）。ax 1 mm 腿两种探针读到同一值
> 是因为 1 mm 网格把 11.5/12.0/12.5 mm 采样成同一单元（§4.5 已记）；0.5 mm 腿才能分开。
> ax 0.25 mm 腿的 `TS_d115` 在 9 s 为 341.4 K、0.5 mm 为 341.7 K（差 0.3 K）⇒ **ax 侧在 0.5 mm 已收敛**。

（0.66 mm 腿：`mesh/T879_park6_3d_dx0p66mm.yaml` 跑到 10 s、`..._e20.yaml` 跑到 20 s；两腿在重叠时刻
逐位相同，验证确定性。）

`T0` 来自 `scripts/experiments/extrapolate_park6_mesh.py`：三个 3D 网格（2.0/1.0/0.6625 mm）拟合
`T(h) = T0 + C·h^p`（p 网格搜索、`T0/C` 闭式最小二乘），输出到
`tests/docs/experiments/park6_3d_2026-11-01/mesh_extrapolation.csv`。

- 两个格式的**方向一致**：网格变粗 ⇒ 表面变热（沉积功率越发集中在少数壳层单元里）。
- **同网格对比**（3D 1 mm vs ax 1 mm）：+8.3 / +13.7 / +19.5 / +24.8 K（3/5/7/9 s）。
  **加密后**（3D 0.66 mm vs ax 1 mm）：只剩 **+0.6 / +2.3 / +5.1 / +7.6 K**；
  与 ax 自己的 1 mm→0.5 mm 网格误差（5.2…15 K）同量级 ⇒ **1 mm 的表面残差主要是 3D 侧离散**。
- **同网格 ≠ 同离散误差**：两形都在 2 mm 时，10 s 表面 3D **483.3 K** vs ax **361.0 K**（+122 K），
  而 ax 自己在 2→1 mm 只差 −8.4 K、1→0.5 mm 差 −13.6 K ⇒ 收同样粗的网格，3D 的离散误差大一个量级
  （体素球 + 切壳单元 + 1.5 mm 带被压进 1–2 层，而 ax 是解析球 + 环体积）。所以「同网格对比」
  不能当作公平判据，必须两侧都做网格收敛（本节即如此）。
- 三点外推的 `T0` 与 ax 收敛值（0.5 mm、同 11.5 mm 深度）差 **−5.1 K（3 s）→ +1.3（5 s）→ +13.0（9 s）
  → +15.0（10 s）→ +21.9（15 s）→ +24.9 K（19 s）**：加密把同网格残差（1 mm 上 +8…+82 K）去掉
  约 **70 %**，但**仍留一条 +1…+25 K 的壳层残差并随时间增长**（相对 0.4–6.5 %）。这一条落在
  「辐射带沉积口径 / 切壳耦合」的记账差量级内（§7.7 的 1D 判据说剖面差单独只值 4–5 K，与本残差同阶）。
  0.5 mm 全盒（6 741 600 单元）在 8 GB 卡上 `CUDA_ERROR_OUT_OF_MEMORY`（`--preflight` 的 4.26 GB
  估计偏乐观），0.66 mm 是本机可跑的最细一档，无法把这条残差再往前推。
- **时间步不是原因**（`mesh/T879_park6_3d_dt1p1e3.yaml`：1 mm 网格、`DT` 2.5→1.097 ms 与 0.66 mm 腿同值）：
  1 s / 2 s 的表面温度只变 **+0.012 / +0.062 K**（312.792 vs 312.780、321.024 vs 320.961），
  而同样的 2 s 处，空间加密（1→0.66 mm）带来 **−5.2 K**（315.8 vs 321.0）⇒ 上表的改进全部来自
  空间分辨率，时间离散不是驱动项。

**（二）辐射项拆分（已测，T879，单位 K；`TS_surface` 同深度 11.5 mm / ax 12.0 mm）**

| t [s] | 3D 有辐射 | 3D 无辐射 | 3D 辐射贡献 | ax 有辐射 | ax 无辐射 | ax 辐射贡献 | 贡献比 3D/ax |
|---|---|---|---|---|---|---|---|
| 5 | 350.2 | 317.1 | **+33.1** | 336.5 | 319.6 | **+16.9** | **1.96×** |
| 10 | 396.8 | 340.3 | **+56.5** | 369.4 | 338.1 | **+31.3** | **1.80×** |
| 15 | 436.1 | 361.6 | **+74.5** | 397.9 | 353.7 | **+44.2** | 1.69× |
| 20 | 469.3 | 380.4 | **+88.9** | 423.3 | 367.4 | **+55.9** | 1.59× |
| 30 | 523.3 | 412.5 | **+110.8** | 467.1 | — | — | — |

- 总功率相同（`Σ radiation_surface·dV` 两形一致、`Σ TS.S` 相对增量比 0.980）⇒ 3D 的辐射把同样的能量
  沉进更薄的壳层：**无辐射时两形的表面差只有 −2.5 K（@5 s）/ +2.2 K（@10 s）/ +7.9 K（@15 s）/
  +13.0 K（@20 s）**，有辐射时差被放大到 +13.7 / +27.4 / +38.2 / +46.0 K。
- 贡献比随时间**从 1.96× 单调降到 1.59×**（5 s → 20 s）：早期 3D 壳层吸得过多、随后被向内的传导
  逐渐摊平；这与「1 mm 网格把 1.5 mm 吸收带压成 1–2 个壳层单元」的离散集中图像一致，而不是功率算错
  （功率总量一致，见上）。

**（三）判读**

1. **网格方向已经把主要嫌疑指向 3D 侧离散**：粗化让两个格式都变热（同号），但 3D 的量级是 ax 的
   3–5 倍；用 3D 自己的 1 mm/2 mm 两点做 Richardson，1 mm 的离散误差就有 41–123 K，远大于 §7.8/§7.9
   里要解释的 +27 K（@10 s）/+46 K（@20 s）。所以「3D 比 ax 热」在 1 mm 上**至少有一部分是欠分辨**，
   不能整块记到记账缺陷上。
2. **辐射项拆分说明差的来源是分布而非总量**：关掉辐射后两形只剩 +2…+13 K，且这条差本身就是几何
   （紧凑盒 vs 管间隙，§7.2 封壳腿已量到 41 %）；打开辐射后多出的 1.6–2.0× 贡献比正好由 1 放大器
   （薄壳层沉积）承担。
3. **加密腿给出了判据的答案**：3D 0.66 mm 与 ax 1 mm 同网格对照只剩 +0.6…+8.8 K（3–10 s），
   三点外推值落在 ax 收敛值（0.5 mm，同深度）**+1…+25 K** 内（3–19 s）⇒ §7.8 的「表面 +27 K/+46 K」在
   1 mm 网格上**以 3D 侧离散误差为主（约 70 %）**，不是记账缺陷；同网格比较（1 mm vs 1 mm）才有
   +8…+82 K 的可比残差，而 ax 1 mm 自身就比收敛值高 5–37 K，所以公平判据只能靠两侧各自的网格收敛。

**结论（§7.10，已收口）**：在**相同总功率**下，3D 与 ax 的表面温差有两层：① **离散层**——1 mm 网格
对 1.5 mm 吸收带欠分辨，3D 的 1 mm 表面比 ax 同网格高 +8…+82 K；加密到 0.66 mm 后同网格残差降到
+0.6…+8.8 K（3–10 s），三点外推（同 11.5 mm 深度、对照 ax 0.5 mm 收敛值）后只剩 **+1…+25 K
（0.4–6.5 %，随时间增长）**，即加密消掉约 **70 %**；② **残差层**——关掉辐射后两形只剩 −2.5…+13 K
（几何/封壳），辐射贡献比 1.6–2.0× 且随时间收敛，说明「同样的功率沉进更薄壳层」是**离散集中**的表现
而非功率算错。

**（四）残差的排除实验（2026-11-03 补测，均为同网格 ax 对照）**

- **沉积口径被否掉**：把 ax 0.5 mm 腿的带账本换成 3D 的 solid-volume 簿
  （`configs/park6_ax_dar1e7_2026-11-02/_probe_dx5e4_bandwsolid_dt625_T879_e20_narrow.yaml`，
  `bandVolumeWeighting: solid` + `DT 0.625 ms`，20 s，`rc=0`），同一 12.0 mm 探针的表面温度只变
  **−0.14 / −0.22 / −0.26 / −0.25 / −0.25 K**（3/5/10/15/18 s）⇒ 沉积簿的方向与量级都对不上
  +1…+25 K 的残差（与 §7.7 的 1D 剖面灵敏度 4–5 K 同向但更小）。
- **时间步被否掉**（见上）：同网格 `DT` 折半只改 0.06 K。
- 因此残差**原因尚未分离**，候选只剩：3D 体素/切壳几何下的固相传导与气固交换离散（1.655× 的阶梯界面
  面积只进 `surfaceAreaMode`，已否）、以及 ax 参照探针落在 r=0 轴心单元（体积→0）带来的读数偏置。
- 结论：「3D 比 ax 热」记为**离散带内偏差（约 70 %）+ 未分离残差（约 30 %，+1…+25 K 且随时间增长）**，
  不能记为记账缺陷，也不能归于沉积口径；不受壳层离散影响的判据（球心 ≤0.2 K、总固相能量比 0.980、
  六温度 150 s 趋势 `rel_rmse` 0.134–0.180）已经对平。

<!-- SECTION:7.10.5 -->

**（五）第二温度复验（T831 K，同深度 11.5 mm，2026-11-03 夜）**

为确认「表面温差主要是 3D 侧离散」不是 879 K 的偶发，在 T831 重做三网格方向检查：3D 53 mm 盒 `DX = 2.0 / 1.0 / 0.6625 mm`（2 mm 臂 `endTime 20`、`DT 2.5 ms`，0.6625 mm 臂 `endTime 10`、`DT 1.097 ms`），ax 匹配参照 `DX = 1.0 / 0.5 mm` 的 `TS_d115` 探针（11.5 mm，与 3D `TS_surface` 同深度）。

| t [s] | 3D 2.0 mm | 3D 1.0 mm | 3D 0.66 mm | 3D T0 (p) | ax 1.0 mm d115 | ax 0.5 mm d115 | T0 − ax0.5 |
|---|---|---|---|---|---|---|---|
| 3 | 342.7 | 325.1 | 319.0 | **306.1** (0.95) | 318.7 | 313.8 | -7.7 |
| 5 | 374.0 | 341.1 | 332.0 | **319.3** (1.32) | 330.6 | 320.6 | -1.3 |
| 7 | 404.3 | 357.2 | 345.5 | **332.4** (1.54) | 342.1 | 327.6 | +4.8 |
| 9 | 431.8 | 372.5 | 358.6 | **344.0** (1.62) | 353.0 | 334.5 | +9.5 |

读法：

1. **同网格 1 mm 比较**：3D 比 ax 高 +6.4…+19.5 K（3→9 s），与 879 K 的「1 mm 网格把表面读高」同号同量级 ⇒ 不是温度点特例。
2. **两边各自向自己收敛**：3D 1.0→0.6625 mm 降 13.9 K，ax 1.0→0.5 mm 降 18.5 K，都是空间分辨率效应。
3. **外推后残差**：T0 与 ax 0.5 mm 的差 -7.7…+9.5 K（3→9 s），与 879 K 的同量（该处 3→19 s 为 -5.1…+24.9 K，见上文表）同号同趋势 ⇒ 网格归因在第二温度复现；**残余仍随时间增长**（+9.5 K @9 s vs 879 K 的 +13.1 K @9 s），指向与转化/气膜耦合有关的剩余口径差，而不是纯离散。
4. 三个温度点的球心温度差 ≤ 0.2 K（本表未列），与 §7.8 一致。

复现命令：

```bash
python scripts/experiments/extrapolate_park6_mesh.py --temp 831 --ax-depth \
  --d3-2mm runs/park6_3d_831_dx2mm/park6_T831_3d/T831/TS_surface_point.csv \
  --d3-1mm tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/3d_w150poly/park6_T831_3d/T831/TS_surface_point.csv \
  --d3-0p66mm runs/park6_3d_831_dx0p66mm/park6_T831_3d/T831/TS_surface_point.csv \
  --ax-1mm runs/_probe_axdepth831/park6_T831/T831/TS_d115_point.csv \
  --ax-0p5mm runs/_probe_axdepth831_5e4/park6_T831/T831/TS_d115_point.csv --times 3,5,7,9
```

<!-- /SECTION:7.10.5 -->
**（六）等深度修正（2026-11-03 晚补测，取代（一）~（五）的表面残差数字）**

问题：点采样把请求位置映射成 `int(round(z/dx))` 的单元（`src/LBM/sampling.py:422-424`），因此

* 一个固定的 `z` 在不同 `dx` 上落在**不同物理深度**：1 mm 网格 = 12.5 mm（`solid=0.416` 的 PLIC 切壳单元）、
  0.6625 mm 网格 = 12.0 mm、ax 0.5 mm = 11.75 mm；
* 更糟的是「四舍六入五成双」：ax 1 mm 上 z = 161.5 / 162.0 / 162.5 mm 三个探针**全部落到 162 号单元**
  （实测三者在 10 s 都返回 369.36 K），所以粗网格上根本分辨不出 0.5 mm 的深度差。

新工具 `scripts/experiments/build_park6_depth_profiles.py` 按「单元中心最接近请求深度」选单元并在
`z = index·dx` 处加点位（打印实际落到的中心深度），`scripts/experiments/compare_park6_depth_profiles.py`
再把各臂插值到**同一深度 + 同一时刻**并做三网格 `T(h)=T0+C·h^p` 外推。配置在
`configs/park6_3d_2026-11-01/depth/`、`configs/park6_ax_dar1e7_2026-11-02/depth/`，运行树 `runs/park6_depth/`。

等深度阶梯（`TS`，K，深度 11.5 mm = 3D 原 `TS_surface` 的物理深度）：

| t [s] | 3D 2.0 mm | 3D 1.0 mm | 3D 0.6625 mm | 3D 三点外推 T0 (p) | ax 1.0 mm | ax 0.5 mm | 同网格 2.0 / 1.0 / 0.66 相对 ax0.5 |
|---|---|---|---|---|---|---|---|
| 6 | 368.57 | 342.74 | 333.72 | **314.62** (0.94) | 323.03 | 324.54 | +44.0 / +18.2 / +9.2 |
| 7 | 381.23 | 350.18 | 340.34 | **323.37** (1.11) | 327.31 | 328.36 | +52.9 / +21.8 / +12.0 |
| 9 | 405.70 | 365.12 | 353.65 | **337.53** (1.30) | 336.24 | 336.08 | +69.6 / +29.0 / +17.6 |

同表另两个深度（7 s）：10.5 mm 上 3D 348.88 / 325.08 / 318.19 vs ax0.5 314.64（+34.2 / +10.4 / +3.5）；
12.0 mm 上 399.06 / 359.92 / 355.19 vs ax0.5 337.10（+62.0 / +22.8 / +18.1）。

读法：

1. **ax 侧已收敛**：1.0 mm 与 0.5 mm 在等深度上只差 1.0–1.1 K（6–7 s）⇒ ax 的 324–328 K 可作为参照。
2. **3D 侧未收敛且单调收敛**：2.0 → 1.0 → 0.6625 mm，表面温度从 +44/+53/+70 K 降到 +9/+12/+18 K
   （相对 ax 0.5 mm），三点外推在 6 / 7 / 9 s 给出 −10 / −5.0 / **+1.4 K**（p = 0.94 / 1.11 / 1.30）。
3. ⇒ **「3D 系统性偏热」是离散假象**，不是记账符号错；等深度下 3D 与 ax 在 ±10 K 内一致
   （9 s 外推 +1.4 K，10.5 mm 处 −2.5 K），残差符号随拟合指数摆动、不可裁决。
   10 s 之后的 0.6625 mm 臂以 `endTime 10` 收尾（最后采样 9.004 s），因此阶梯止于 9 s。
4. 此前「+27…+63 K」的读数，主要来自拿 3D 的 12.5 mm 切壳单元（`solid=0.416`，容量 ∝ 占据率 ⇒ 更易升
   温）去比 ax 的 11.75–12.25 mm 满单元，量级被放大。

复现：

```bash
.venv/Scripts/python.exe scripts/experiments/compare_park6_depth_profiles.py --at 10.5,11.5,12.0 --time 7
```


<!-- SECTION:7.11 -->
### 7.11 等深度封壳对照：外表面格回到 ax，内侧仍有 +11…+15 K（T879，2026-11-03）

> **勘误（2026-11-05）**：本节的 `ax` 列取自 `nx=27` 的**窄管**腿（radial 0.0265，与 53 mm 方盒匹配），不是 106 mm 方盒的几何匹配参照（宽管 `nx=54`，radial 0.053）。因此第 1 条判读里的「box106−ax = +2.4 K」是**几何错配**读数，不能当封壳匹配后的残差；本节 `box53−ax` 列仍然有效。几何匹配、等深度、带对照的版本见 **§7.14**（同深度 12.5 mm、10 s = **+22.5 K**）。§8.1 第 7 条按此勘误读。

§7.8 的封壳表是用固定采样 z 比的，已被 §7.10（六）证明不是等深度（`int(round(z/dx))` 让同一 z 跨网格落在不同物理深度）。
本表改用**单元中心对齐**的等深度采样（`scripts/experiments/build_park6_depth_profiles.py` + `scripts/experiments/compare_park6_depth_arms.py`），三支腿都是 `DX = 1 mm`、`darcy = 1e7`、多项式导热簿：

```bash
python scripts/experiments/compare_park6_depth_arms.py \
  --arm "box53_1mm=raw_sampling/park6_depth/3d_box53_1mm_10s" \
  --arm "box106_1mm=raw_sampling/park6_depth/3d_box106_1mm_10s" \
  --arm "ax_1mm=raw_sampling/park6_depth/ax_1mm_10s" \
  --depth 12.5 --times "3,5,7,10"
```

| 深度 [mm] | t [s] | 3D box53 1 mm | 3D box106 1 mm | ax 1 mm | box53−ax | box106−ax |
|---|---|---|---|---|---|---|
| 12.5 | 3 | 330.41 | 327.33 | 322.12 | +8.3 | +5.2 |
| 12.5 | 5 | 350.21 | 339.80 | 336.49 | +13.7 | +3.3 |
| 12.5 | 7 | 369.65 | 352.03 | 350.20 | +19.5 | +1.8 |
| 12.5 | 10 | 396.77 | 371.78 | 369.36 | **+27.4** | **+2.4** |
| 11.5 | 3 | 321.78 | 320.94 | 311.84 | +9.9 | +9.1 |
| 11.5 | 5 | 335.44 | 330.59 | 318.96 | +16.5 | +11.6 |
| 11.5 | 7 | 350.18 | 340.13 | 327.31 | +22.9 | +12.8 |
| 11.5 | 10 | 372.50 | 355.58 | 340.81 | +31.7 | **+14.8** |
| 10.5 | 3 | 310.79 | 310.99 | 306.80 | +4.0 | +4.2 |
| 10.5 | 5 | 317.02 | 316.28 | 309.33 | +7.7 | +7.0 |
| 10.5 | 7 | 325.08 | 322.00 | 313.18 | +11.9 | +8.8 |
| 10.5 | 10 | 339.45 | 331.64 | 320.79 | +18.7 | **+10.9** |

读法：

1. **最外表面格（12.5 mm）**：把封壳从 53 mm 方盒换到 106 mm 方盒（与 ax 的 106 mm 管同尺度）后，表面温差从 **+27.4 K 降到 +2.4 K**（10 s）——封壳解释掉最外层残差的 ~91%。
2. **内侧两格（11.5 / 10.5 mm）**：box106 仍比 ax 高 **+14.8 / +10.9 K**（10 s）。这部分是 §7.10 已经量过的 3D 网格欠分辨（1.0→0.6625 mm 可消掉 9–18 K），不是封壳。
3. ax 参考自身在 1.0 mm 上已收敛（1.0 vs 0.5 mm 等深度差 ≤1.8 K，见 §7.10（六）），所以上表的 ax 列可以直接当参照。
4. 球心温度三支腿 5–10 s 全部 305.0 K（≤0.2 K 差），与 §7.8 一致。

**结论（写进 §8.1）**：把「封壳」与「网格」两项按顺序对齐后，3D 与 ax 的表面温度在**最外表面格回到 2 K 量级**；剩余 +11…+15 K 是 1 mm 网格在壳层内的离散误差（可由加密消掉）。这支持「3D 与 ax 在数值上可以在同一离散带内对齐」的判断，而不需要改记账。

数据与复现：`raw_sampling/park6_depth/{3d_box53_1mm_10s, 3d_box106_1mm_10s, ax_1mm_10s, ax_0p5mm_10s, 3d_box53_2mm_20s, 3d_box53_0p66mm_10s}`（各 20–26 个 CSV），`park6_depth_profiles.csv` 为 §7.10（六）的外推表。
<!-- /SECTION:7.11 -->

<!-- SECTION:7.12 -->
### 7.12 转化率对壳层温度的指数敏感性：1 mm 网格上的 `X` 比不是定量判据（T879，2026-11-04）

**问题**：§7.3–§7.5 报过「3D 转化比 ax 高 1.3×–6.8×」。要判断这个比值能不能当定量结论，先量一下**参照侧自己的网格误差**：
把 ax 腿从 1 mm 加密到 0.5 mm（`DT` 同步减半，`dt/dx²` 不变；`configs/park6_ax_dar1e7_2026-11-02/mesh/T879_park6_ax_dar1e7_dx0p5mm_e{60,150}.yaml`，
CPU 跑，`rc=0`），其余配置与 `ax_narrow` 完全相同。

| t [s] | ax 1.0 mm `X` [%] | ax 0.5 mm `X` [%] | 比值 | `TS_surface` 1.0→0.5 mm [K] | ΔTS_s | `TS_center` 1.0→0.5 mm [K] |
|---|---|---|---|---|---|---|
| 30 | −0.0003 | −0.0001 | — | 467.13 → 431.97 | −35.2 | 305.58 → 305.40 |
| 60 | **0.1670** | **0.0088** | **19.0×** | 564.06 → 516.19 | **−47.9** | 324.16 → 320.72 |
| 100 | 6.1222 | 1.7685 | **3.5×** | 629.87 → 598.11 | −31.8 | 396.41 → 382.71 |
| 150 | **30.5954** | **18.8257** | **1.63×** | 661.72 → 649.74 | −12.0 | 502.89 → 482.06 |

**判别**（60 s 点）：用一级反应（`Ea = 148 kJ/mol`，木→焦油）对两档表面温度做 Arrhenius 折算

```
exp[ Ea/R · (1/516.19 − 1/564.06) ] = 18.66     观测比值 = 18.98
```

两者相差 <2 % ⇒ **这 19 倍的转化差完全由壳层温度差（−47.9 K）解释**，没有别的机制。

**含义（必须随所有转化读数读）**：

1. `X` 在起燃段对壳层温度**指数敏感**（`Ea/R ≈ 17 800 K`，50 K 的表面温差就是 20 倍的转化差）。因此
   *任何*跨格式/跨网格的 `X` 比值，只要两侧壳层温度差没有收敛，就不是定量结论。
2. 原 ax 战役的 `X`（1 mm）在 60 s 处**自身就比 0.5 mm 高约 19 倍**、在 150 s 处高 1.63 倍；所以
   「3D/ax = 1.3×–6.8×」这类比值不能解读为「3D 化学更快」，它随观测时刻与网格一起漂移。
3. 要在 `X` 上做定量对照，两侧都必须 ≤0.5 mm 收敛；3D 0.5 mm 在这个 8 GB 卡上 OOM（§7.10），故本报告
   **不把 `X` 比值列为交付判据**；交付判据是温度趋势（§7.3–§7.5）、球心温度（≤0.2 K）与总固相能量（0.980）。
4. 与 §7.10/§7.11 一致：`X` 差异与表面温度差异同源，二者都是「封壳 + 网格」项的下游，不是记账缺陷。
   注意方向：参照侧加密后 150 s 的 `X` 从 30.60 % 降到 18.83 %，因此 3D/ax 的**比值在收敛网格上会变大**
   （1.32× → 2.14×），这不是「3D 更好/更差」，而是两个未收敛的 `X` 在比值里相除的假象。

**证据**：`raw_sampling/ax_0p5mm_1e7_{60s,150s}/park6_T879/T879/`（各 14 CSV）。

**补测（2026-11-04）：3D 侧粗网格的 `X` 不能用于外推。** 为给 3D 的 `X` 也做三点网格外推，补跑了 2 mm 与 4 mm 的
60 s 腿（`configs/park6_3d_2026-11-01/mesh/T879_park6_3d_dx{2mm,4mm}_e60.yaml`，GPU，均 `rc=0`），读数（60 s）：

| 3D 网格 | `X` [%] | `TS_surface` [K] | `TS_center` [K] |
|---|---|---|---|
| 4.0 mm | 6.132 | 647.49 | 471.11 |
| 2.0 mm | **14.400** | 734.77 | 347.84 |
| 1.0 mm | 1.102 | 624.70 | 332.78 |

`X` 随网格**非单调**（6.1 → 14.4 → 1.1 %），且 2 mm 处表面温度冲到 735 K（比 1 mm 高 110 K）。**粗网格
（≥2 mm）不能拿来做外推**，但账要记在固相侧，不是带记账：

- 带记账本身是网格稳健的（2026-11-04 补测，`scripts/experiments/check_band_volume_sampling.py`，证据
  `band_volume_sampling.csv`）：同一 R=12.7 mm 球、`a_s=180 1/m`、`λ=1.5 mm`，最外层 1.25 mm 的功率份额在
  4.0 / 2.0 / 1.0 / 0.6625 mm 上分别是 93.41 / **87.57** / 87.31 / 87.12 %（解析值 86.75 %），功率加权平均沉积
  深度 0.59 / 0.72 / 0.66 / 0.68 mm，离散固相体积 8896 / 8496 / 8642 / 8591 mm³（解析 8580 mm³）⇒ 2 mm 处的
  沉积剖面已经收敛到解析值 1 个百分点以内。原型「子网格积分」簿（`sub³` 中点三线性）反而把份额拉到
  54.8–82.8 %，离开了解析解，因此**没有落地**（原型代码在 `git checkout` 中撤销）。
- 因此 2 mm 的异常来自固相侧：球半径只剩 ≈6 个格子（4 mm 只剩 3 个），PLIC 表面 + 固相导热在这个分辨率上
  截断误差很大；且这对孪生保持了 `DT = 2.5 ms`，`dt/dx²` 在 2 mm 上小了 4 倍、4 mm 上小了 16 倍，**固相
  Fourier 数同时被改了**，两个因素混在一起。要单独分离它们需要 dt 缩放的对照组（本轮未跑）。
- 可用的 `X` 外推只限 1.0 → 0.6625 mm 两档（0.6625 mm 在 60 s 处需 ~16 h 单腿，本轮未跑完）；§7.10 的三点
  温度外推同样只用这两档。



<!-- /SECTION:7.12 -->


### 7.13 封壳匹配后残余仍在累积：box106 的 `TS_surface` 从 +2.4 K（10 s）长到 +31.8 K（32 s）（T879，2026-11-04）

> **勘误（2026-11-05）**：本节全部 `ax` 列来自 `nx=27` 窄管腿（`raw_sampling/ax_depth_1e7_50s`），与 box106 几何不匹配。用宽管（`nx=54`）作参照后，10 s 的差不是 +2.4 K 而是 **+22.5 K**（等深度 12.5 mm）；「封壳解释 91 %」与「10 s 后残余重开」两条结论**作废**，正确的分解见 **§7.14**（辐射是主项，封壳只占 ~20 %）。本节的时间序列数值本身（box53/box106 两列）仍然有效。

§7.11 只在 10 s 上量过一次「封壳匹配」。把已归档的 box106 1 mm 腿（到 32 s）与 box53 1 mm 腿、ax 1 mm
（`raw_sampling/3d_box106` / `3d_w50poly` / `ax_depth_1e7_50s`，全部 darcy 1e7）拉成时间序列：

| t [s] | box53 1 mm [K] | box106 1 mm [K] | ax 1 mm [K] | Δ box53−ax [K] | Δ box106−ax [K] |
|---|---|---|---|---|---|
| 5 | 350.21 | 339.80 | 336.49 | +13.72 | **+3.31** |
| 10 | 396.77 | 371.78 | 369.36 | +27.41 | **+2.42** |
| 20 | 469.31 | 439.95 | 423.26 | +46.04 | +16.68 |
| 30 | 523.27 | 496.99 | 467.13 | +56.14 | +29.86 |
| 32 | 532.55 | 506.83 | 475.02 | +57.52 | **+31.81** |

- **封壳确实是早期差的主项**：10 s 的 +27.4 K 里 27.4 − 2.4 = 25.0 K（91 %）由 53 mm 盒的四面近壁造成。
- **但它只解释早期**：10 s 之后 box106 的残余单调重开（10→32 s：+2.4 → +31.8 K，平均 +1.34 K/s），
  说明还有一条**随时间累积**的壳层过热通道，与封壳无关。§7.9 的「气膜温度」与 §7.10 的「壳层过热随时
  间累积」是同一现象，这里把它从 10 s 证到 32 s。
- **50 s 点未取得**：2026-11-04 的 box106 50 s 腿（1 mm，3.37e6 cells）在并发会话抢占 GPU 后只走到 6 s
  （1→6 s 用了 ≈70 min，≈0.17 steps/s），已 kill 并复原配置；改用已归档的 32 s 臂。这条限制属机器独占性
  （AGENTS R07），不是物理/代码问题。
- **残余不是纯离散**（2026-11-04 补测，同一归档数据）：19 s 上 3D 1→0.6625 mm 把表面从 463.06 降到
  434.99 K（−28.07 K），ax 1→0.5 mm 从 418.41 降到 393.35 K（−25.06 K）——**两格式的加密敏感度几乎相同**
  （−25…−28 K），而两格式的差只从 +44.65 K 挪到 +41.64 K。即：单侧加密改不动这条差，它不是某个格式的
  离散误差，而是**两侧都还不在网格收敛点**（各自往细里走都还会再降 ~10–25 K）。这条也是 §7.10 三点外推
  （9 s、同深度 11.5 mm，外推后 +1.4 K）与本节 12.5 mm 探针在 19 s 上看起来矛盾的原因：时间点和深度都不同，
  且外推对观测阶 p 敏感（p=1 时外推差 ≈ +10.6 K，p=2 时 ≈ +27.5 K，§7.10 拟合到 p=1.30）。
- **候选机制**（按 §7.10 的判别实验排序，均未单独闭环）：① ax 参照侧 1 mm 的解析带簿把 65.2 % 功率放在最外
  1.25 mm（解析 86.75 %，3D 是 87.4 %）⇒ 参照的壳层供热偏少；② 3D 固相在 1 mm 上 ≈6 格半径 + PLIC 表面，
  与 ax 的 SDF 掩膜固相导热不等价；③ 3D 多孔阻力双计（AGENTS L05）只影响 NEBB/ES 腿，不作为本腿解释。
  下一刀应是把 ax 也放到 0.6625 mm（与 3D 同格距）在 106 mm 封壳上对齐 32 s 曲线。

### 7.14 几何匹配 + 等深度 + 双侧对照：封壳只占 ~20 %，辐射才是主项（T879，2026-11-05）

> **勘误（2026-11-05 晚，见 §7.15）**：本节的 +18.66/+31.69/+27.41 K 与 +14.82/+25.03/+22.51 K 都是
> **双侧 1 mm 未收敛**读数。同一时刻的网格阶梯（§7.15）给出：中层带（表面下 0.8–1.7 mm）收敛后的
> 3D−ax 差是 **−0.05…−4.3 K**，即本节那 20–30 K 主要是离散误差。本节的相对对照仍然成立：
> 辐射开关（+2.41 K → +27.41 K）是同网格同探针的相对量；封壳项（~20 %）与沉积簿记项（+4.81 K）也
> 都是在 1 mm 上做的相对比较。第 4 条的 65.21 %/87.42 % 是**格心标尺**，不可跨网格直接相减。

**动机**：§7.11/§7.13 的「封壳匹配后只剩 +2.4 K」是在**错的 ax 腿**上量的——`raw_sampling/ax_depth_1e7_50s`
与 `runs/park6_depth/ax_1mm` 的采样头都是 `nx=27`（radial 0.0265，与 53 mm 方盒匹配），而 box106 需要
`nx=54` 的宽管（radial 0.053）。本节补三条对照臂，把「封壳 / 沉积簿记 / 辐射」三项分开：

| 臂 | 配置 | 几何 | 说明 |
|---|---|---|---|
| ax wide 1 mm | `configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx1mm_depth_wide.yaml` | radial 0.053，nx=54 | 与 box106 几何匹配；`rc=0`，wall 163.5 s |
| ax narrow 1 mm solid-band | `configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx1mm_depth_bandwsolid.yaml` | radial 0.0265，nx=27 | 与 3D 同沉积簿记（`weights=solid-weighted-centre`） |
| 3D / ax 对照读数 | `scripts/experiments/compare_enclosure_equal_depth.py` | 等深度 `TS_d10p5/11p5/12p5` | 证据 `enclosure_equal_depth_T879.csv` |

**等深度、1 mm、t = 10 s（K）**：

| 深度 [mm] | 3D box53 | 3D box106 | ax narrow | ax wide | ax narrow solid-band |
|---|---|---|---|---|---|
| 10.5 | 339.45 | 331.64 | 320.79 | 316.83 | 319.63 |
| 11.5 | 372.50 | 355.58 | 340.81 | 330.55 | 340.48 |
| 12.5 | 396.77 | 371.78 | 369.36 | 349.28 | 374.17 |

**几何匹配的三对差（3D − ax，K）**：

| 对 | 10.5 mm | 11.5 mm | 12.5 mm |
|---|---|---|---|
| box53 − ax narrow（战役几何，匹配） | +18.66 | +31.69 | +27.41 |
| box106 − ax wide（106 mm 封壳，匹配） | **+14.82** | **+25.03** | **+22.51** |
| box53 − ax narrow solid-band（同沉积簿记） | +19.82 | +32.02 | +22.60 |

读法（每条都有独立对照）：

1. **封壳只占 ~20 %，不是 91 %**：换成几何匹配的 ax 宽管后，差从 +18.66/+31.69/+27.41 只降到
   +14.82/+25.03/+22.51（消掉 3.8/6.7/4.9 K）。§7.11 的「91 %」是错配参照的产物。
2. **沉积簿记（cell vs solid）不是主项**：给 ax 换成与 3D 相同的 solid 权重簿（带簿自检打印
   `weights=solid-weighted-centre volume_weighting=solid`），12.5 mm 只从 369.36 升到 374.17（+4.81 K），
   最外格差仍 +22.60 K。
3. **辐射开关是决定性的**：同一 12.5 mm 探针、同为 1 mm 网格，辐射关掉时 3D 340.50 K vs ax 338.09 K =
   **+2.41 K**（`raw_sampling/3d_rade0_13s` vs `ax_rade0_narrow_20s`，10 s 内插）；辐射打开同探针
   **+27.41 K**。⇒ 27 K 残差里的 ~25 K 由辐射项引起，不是导热/对流/化学/固相表示。
4. **总功率仍然一致、分布不一致**：`scripts/experiments/analyze_band_deposit_profile.py` 复核
   `Σ sv·dV` 比 **1.000000002**，但 3D 把 87.42 % 放在最外 1.25 mm，ax 只放 65.21 %，且 ax 在 1.25–2.5 mm
   还放 16.32 %（3D 仅 0.75 %）⇒ 1 mm 上 3D 的沉积集中在单层，ax 分散到两层。
5. **ax 的 solid 权重簿对沉积分布几乎无效（实测）**：把 bandwsolid 腿的配置喂给同一个
   `analyze_band_deposit_profile.py`，ax 的最外 1.25 mm 份额只从 **65.21 % 变成 66.34 %**（1.25–2.5 mm
   从 16.32 % 到 15.13 %，总功率仍 1.000000013 与 3D 相同）⇒ 这就是 bandwsolid 腿只升温 +4.81 K 的原因：
   ax 的解析簿在 1 mm 上把 ~21 pp 的带内能量摊到了第二层，换权重方式改不动这个深度分布。
   而 3D 的连续簿给出 **87.42 %**，**离解析值 86.75 % 只差 0.7 pp** ⇒ 1 mm 上「谁更接近解析」是 3D，
   ax 侧是 65 %（§7.12 的 ax 网格加密 1→0.5 mm 把它推到 78.71 %，趋势朝解析值）。
   **注意反向证据**：同一次 ax 加密让 12.5 mm 的 `TS` 从 418.41 K 降到 393.35 K（19 s），
   即「份额变准」与「表面变冷」同时发生 ⇒ 份额差不能单独解释符号，收敛网格上的对照仍缺（硬件受限，§8.2）。
6. **剩余候选：响应簿记而不是沉积簿记**（**已按 §7.17 量化，机制描述修正**）——ax 参照腿带
   `capacityDensity: physical` + `fluidCapacityVolumetric: true`；3D 的 `volumetric_heat_capacity_fluid`
   是 `cp·ρ_lattice`，两个因子都没有。本条早先写成「ax 用 (ρc_p)_mix、3D 只用固相」并不准确：差的是
   **气相热容的密度/体积簿记**，不是固相能量方程混算。A/B 实测（§7.17）该簿记在表面带只值
   +1.9…+7.3 K、中层带 ≤3.7 K ⇒ 解释不了 +15…+25 K 的大头，也不能据此宣布任一侧「错」。

数据与复现：

```bash
python scripts/experiments/compare_enclosure_equal_depth.py \
  --csv tests/docs/experiments/park6_3d_2026-11-01/enclosure_equal_depth_T879.csv
# 原始探针 CSV 同时归档到 raw_sampling/{3d_box53_1mm_depth,3d_box106_1mm_depth,
#   ax_narrow_1mm_depth,ax_wide_1mm_depth,ax_narrow_1mm_bandwsolid_depth}
```


### 7.15 网格阶梯：收敛后中层带内 3D 与 ax 只差几 K，最外单层仍未判定（T879，2026-11-05）

**动机**：§7.14 把所有候选压到两条——「响应簿记」与「双侧网格都未收敛」。本节不再猜机制，直接用
**三条 3D 深度臂（2 / 1 / 0.6625 mm）+ 两条新 ax 深度臂（1 / 0.5 mm，`rc=0`）**在同一公共时刻做
Richardson 外推，回答「收敛之后到底差多少」。

**探针放置（这是本条能否成立的前提）**：探针由 `scripts/experiments/build_park6_depth_profiles.py`
按**每套网格自己的格心**放置（固定 `z` 在 1 mm 上落 12.5 mm、0.6625 mm 上落 12.04 mm、2 mm 上落
13.0 mm，跨网格读同一个 `z` 不是收敛测试）。分析工具 `scripts/experiments/compare_depth_ladder.py`
不信任文件名标签，而是用同一条 `int(round((z_center + depth)/dx - 0.5))` 规则重算每个探针的**实际**
物理深度，再插值到共同深度；它带 NO-TEETH（臂数 < 4 或探针不足即 exit 2），并且**跳过**落在任何一条
臂探针跨度之外的深度（否则 `np.interp` 平推会把「夹持」读成「收敛」——本轮就抓到过 12.0/12.5 mm 两个
这样的假点）。

| 臂 | 配置 → 输出 | dx | 探针（距球心 mm） | 覆盖 |
|---|---|---|---|---|
| 3D 2 mm | `configs/park6_3d_2026-11-01/depth/T879_park6_3d_dx2mm_depth.yaml` → `runs/park6_depth/3d_2mm` | 2.0 mm | 9.0 / 11.0 / 13.0 | 10 s |
| 3D 1 mm | `…/T879_park6_3d_dx1mm_depth.yaml` → `runs/park6_depth/3d_1mm` | 1.0 mm | 10.5 / 11.5 / 12.5 | 10 s |
| 3D 0.6625 mm | `…/T879_park6_3d_dx0p66mm_depth.yaml` → `runs/park6_depth/3d_0p66mm` | 0.6625 mm | 9.99 / 10.66 / 11.32 / 11.98 | **9 s** |
| ax 1 mm（新） | `configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx1mm_depth.yaml` → `runs/park6_depth/ax_1mm` | 1.0 mm | 10.5 / 11.5 / 12.5 | 10 s |
| ax 0.5 mm（新） | `…/T879_ax_dx0p5mm_depth.yaml` → `runs/park6_depth/ax_0p5mm` | 0.5 mm | 10.25 / 11.25 / 12.25 | 10 s |
| ax 0.5 mm 固相簿（新） | `…/T879_ax_dx0p5mm_depth_bandwsolid.yaml` → `runs/park6_depth/ax_0p5mm_bandwsolid` | 0.5 mm | 10.25 / 11.25 / 12.25 | 10 s |

公共时刻取 **t = 9 s**（0.6625 臂在此结束；其余臂插值到 9 s）。插值到共同深度（K）：

| 距球心 [mm]（表面下） | 3D 2 mm | 3D 1 mm | 3D 0.6625 mm | ax 1 mm | ax 0.5 mm |
|---|---|---|---|---|---|
| 11.0（1.7 mm） | 384.88 | 349.78 | 337.74 | 327.15 | 327.17 |
| 11.3（1.4 mm） | 397.37 | 358.99 | 346.25 | 332.60 | 332.06 |
| 11.5（1.2 mm） | 405.70 | 365.12 | 353.35 | 336.24 | 336.08 |
| 11.9（0.8 mm） | 422.35 | 374.29 | 367.85 | 347.01 | 344.13 |

3D 侧 Richardson 外推（`T = T0 + C·dx^p`），两种做法并列：

| 距球心 [mm] | 三网格自由 p | T0（三网格） | T0（两最细网格，p = 1.26） | ax 0.5 mm | 差（两网格 T0 − ax） |
|---|---|---|---|---|---|
| 11.0 | p = 0.97 | 313.30 | 324.62 | 327.17 | **−2.54 K** |
| 11.3 | p = 1.03 | 322.17 | 331.47 | 332.06 | **−0.59 K** |
| 11.5 | p = 1.26 | 336.09 | 336.03 | 336.08 | **−0.05 K** |
| 11.9 | p = 2.55 | 364.39 | 339.83 | 344.13 | **−4.30 K** |

读法：

1. **中层带（表面下 0.8–1.7 mm）收敛后两格式差 −0.05…−4.3 K**（相对 ~330 K = 0.02–1.3 %）。§7.14
   表里的 +18.66/+31.69/+27.41 K 因此是**离散误差的读数**，不是物理差：3D 1 mm 在 11.5 mm 处比它自己的
   收敛值热 **+29.1 K**（365.12 → 336.03），ax 1 mm 在 19 s 也热 25 K（§7.12）——两侧同量级。
2. **ax 参照在 r ≤ 11.5 mm 已收敛**：1→0.5 mm 只变 −0.16…+0.02 K；r = 11.9 处 −2.88 K（仍在收敛中），
   所以那一行的 −4.3 K 自带 ±3 K 不确定度。
3. **主判据用两最细网格固定 p = 1.26**：三网格自由拟合在 11.0/11.9 处给出 p = 0.97/2.55，外推值差 10–25 K
   （病态：最粗臂在 11.5 mm 附近是跨 2 mm 内插）。p = 1.26 来自 11.5 mm 的三点拟合并与 §7.10 一致；
   两种做法在 11.5 mm 上给出的 336.09 / 336.03 K 互相印证。
4. **最外层 0.2–0.5 mm 仍未判定**：0.6625 臂最浅探针 11.98 mm（表面下 0.72 mm），ax 0.5 mm 最浅 12.25 mm
   （表面下 0.45 mm），两者**不重叠**；§7.14 的 +22 K 出现在 12.5 mm（表面下 0.2 mm）⇒ 该层需要补
  最外格探针的新腿，现在**不能**声称「外表面对齐」。该腿的可分辨性分析见 §7.16。
5. 与 §7.8 的关系：§7.8 当时把「网格同时匹配」读成 +2.4 K，是因为对照的是**未收敛**的 ax 1 mm；用
   0.5 mm 参照重做后，中点（11.5 mm）确实对到 −0.05 K，但外侧 2 个点会漂到 −4 K 量级 ⇒ 「几 K」
   而不是「1 K 级」。
6. **沉积簿记不是残余的来源**（本轮补测）：把 ax 0.5 mm 参照的解析簿换成 3D 用的固相加权
   （`T879_ax_dx0p5mm_depth_bandwsolid.yaml`，band 诊断 `weights=solid-weighted-centre volume_weighting=solid cells=272`），
   与格心簿的差只有 **−0.69 / −0.74 / −0.64 / −0.44 K**（r = 11.0/11.3/11.5/11.9 mm）：

   | 距球心 [mm] | ax 0.5 mm 格心簿 | ax 0.5 mm 固相簿 | 差 |
   |---|---|---|---|
   | 11.0 | 327.17 | 326.48 | −0.69 |
   | 11.3 | 332.06 | 331.32 | −0.74 |
   | 11.5 | 336.08 | 335.44 | −0.64 |
   | 11.9 | 344.13 | 343.69 | −0.44 |

   ⇒ §7.14 item 2/6 里「沉积更集中 ⇒ 壳层更热」这条机制在**收敛网格上不成立**（1 mm 上的 +4.81 K 是
   网格效应）；剩下的 −0.05…−4.3 K 无法由簿记解释，属「两层网格都还没到最外层 + 剩余离散」的量级。

数据与复现：

```bash
python scripts/experiments/compare_depth_ladder.py --time 9 \
  --depths 10.5,11.0,11.3,11.5,11.9 \
  --csv tests/docs/experiments/park6_3d_2026-11-01/depth_ladder_T879_t9.csv
# 两条新 ax 腿（2026-11-05 跑，rc=0）：
#   ax 1 mm : configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx1mm_depth.yaml   -> runs/park6_depth/ax_1mm
#   ax 0.5 mm: configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth.yaml -> runs/park6_depth/ax_0p5mm
# 两腿的 band 簿自检都打印 weights=volume-integral / area=0.00202682992 m^2（解析球面簿）
```



### 7.16 最外层单格：网格能分辨到多深，参照侧还剩多少不确定度（T879，2026-11-05）

§7.15 把中层带收敛到 −0.05…−4.3 K 之后，唯一没判定的是**最外 0.2–0.5 mm 单层**——那里 §7.14 的差最大
（12.5 mm、表面下 0.2 mm，+22 K 量级）。本节把三个前提写成可复算的数：① 每条网格的点探针最浅能落在
表面下多深；② ax 参照侧在那一层是否已经收敛；③ 3D 那一层的新腿为什么还没跑。

#### 7.16.1 每条网格的最外可分辨深度

点探针落**格心**（`int(round(z/dx))`），所以「最浅能采到的固体温度」= 仍在 R = 12.7 mm 内的最深格心。
`scripts/experiments/check_outermost_cell_resolvability.py`（自带牙齿：中心格占用率必须 1.0、远格必须 0.0、
球体积子采样 < 1 %）给出：

| dx [mm] | 最深格心（距球心） | 表面下深度 | 该格固体占用率 | 能当表面探针 |
|---|---|---|---|---|
| 2.0 | 11.000 | 1.700 | 1.00 | **否**（下一格心 13.0 mm 已在球外） |
| 1.0 | 12.500 | 0.200 | 0.667 | 是 |
| 0.6625 | 12.644 | 0.056 | 0.519 | 是 |
| 0.5 | 12.250 | 0.450 | 1.00 | 是 |
| 0.25 | 12.625 | 0.075 | 0.833 | 是 |

两条直接结论：

- **2 mm 臂根本进不了表面层**：它的 13 mm「深度探针」是**球外**的流体格（占用率 0），这也解释了它
  在 60 s 比谁热 +110 K，以及 §7.15 里 2 mm 列在 11.5 mm 之外是跨 2 mm 内插（所以主判据只用两最细网格）。
- **0.6625 mm 与 ax 0.25 mm 构成一对真正匹配的「最外格」**：12.644 vs 12.625 mm（差 0.02 mm），
  占用率 0.519 vs 0.833——两者都是被 PLIC 面切开的表面格。

#### 7.16.2 ax 参照侧在表面层收敛到什么程度

复用一条**已存在**的 ax 0.25 mm 腿（`runs/_probe_axdepth25e5dt125/park6_T879`，DT = 1.25e-4 = 0.5·dx，
跑到 9 s；探针文件已复制到 `runs/park6_depth/ax_0p25mm/T879/` 作为 ladder 臂 `ax_0p25mm`）。物理键与该
深度族一致（bgk / ab / `pyroMassSourceEnthalpy` / `capacityDensity: physical` / `pressureEvolution` /
`openZScalarBC`、darcy 1e7）。与 1 mm、0.5 mm 臂同深度对照（t = 9 s，K）：

| 距球心 [mm] | ax 1 mm | ax 0.5 mm | ax 0.25 mm | 1→0.5 | 0.5→0.25 |
|---|---|---|---|---|---|
| 11.90（0.8 mm） | 347.01 | 344.13 | 346.70 | −2.88 | **+2.57** |
| 12.20（0.5 mm） | 355.09 | 350.16 | 352.15 | −4.93 | **+1.99** |

⇒ 中层带（§7.15）参照收敛到 0.2 K 级，但**表面带只收敛到 ±3 K**（且不单调）。这一条限定了「最外层
对齐」的判据强度：任何 ≤1 K 的声称在参照侧就没有支撑。

#### 7.16.3 3D 最外格腿：配置已就绪，被 GPU 占用挡住

`configs/park6_3d_2026-11-01/depth/T879_park6_3d_dx0p66mm_depth_outer.yaml`（由
`build_park6_depth_profiles.py` 生成，探针 9.331/10.656/11.319/11.981/**12.644** mm，输出
`runs/park6_depth/3d_0p66mm_outer`）就是 §7.16.1 里那一对匹配中的 3D 侧。它需要 2.9e6 cells × 9.1e3 步
的 CUDA 长腿；本轮 `nvidia-smi` 显示 4 个外来 `uv` 进程持有 CUDA 上下文、利用率 53–93 %，按 §7.10 实测的
0.17 steps/s（争用）vs 1.1 steps/s（独占）估计要 5–15 h，**未启动**（R07：GPU 单租户）。

同时记录一条失败实验，避免下次重犯：按 0.5 mm 臂的 `DT = 1.25·DX` 比例造的
`T879_ax_dx0p25mm_depth.yaml`（DX 2.5e-4、DT 3.125e-4）在 t = 1 s 就把所有 TS 探针跑成 NaN；
能跑通的那条 0.25 mm 腿用的是 `DT = 0.5·DX`（1.25e-4）。生成器
`scripts/experiments/build_ax_depth_mesh.py` 因此默认按 **0.5·DX** 设 DT（此前的 1.25 倍假设只对 0.5 mm
那一档成立，不可外推）。

复现：

```bash
python scripts/experiments/check_outermost_cell_resolvability.py
python scripts/experiments/compare_depth_ladder.py --time 9 --depths 10.5,11.0,11.3,11.5,11.9,12.2 \
  --csv tests/docs/experiments/park6_3d_2026-11-01/depth_ladder_T879_t9.csv
```


### 7.17 气相热容簿记：3D 与 ax 不是同一本，量级 +1.9…+7.3 K（T879，2026-11-05）

§7.16 之后剩下的候选机制只有一个没量过：**气相的体积热容簿记**。

代码事实（不是猜测）：

- ax 的 `fluid_capacity`（`src/LBM/LBM_ax/_step_sources.py:60-84`）= `cp_f(T)·ρ`，两个开关再各乘一次：
  `capacityDensity: physical` → 用 `_rho_phys(i,j)`；`_fluid_capacity_volumetric`（默认 ON）→ 再乘
  `eps = 1 - solid`。它同时喂 LTNE 气侧换热与气相反应热。
- 2D/3D 的统一口径 `volumetric_heat_capacity_fluid`（`src/LBM/common/_thermal_base.py:132-137`）=
  `cp_f(T)·ρ_lattice`，**既没有 `_rho_phys` 也没有 `eps` 因子**（`capacityDensity` 键在 2D/3D 是响亮
  拒绝的 ax-only 键，见 `_config_loader.py:1357-1379`）。
- ax 参照战役 `configs/park6_ofaligned_2026-10-29/T879_park6.yaml` 写的是
  `fluidCapacityVolumetric: true` + `capacityDensity: physical` ⇒ **两格式的气相热容簿记按构造就不同**，
  这是 §3 残差表里「3D 无 capacityDensity/gasState」那一条的定量化。

实测（A/B，`configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth_capvoloff.yaml`，只把
`fluidCapacityVolumetric` 改 false，其余逐字相同；DX 0.5 mm、DT 6.25e-4、10 s、`rc=0`、16000 步）：

| 距球心 [mm] | 默认（`true` = 战役簿） | `false`（历史簿，无 eps） | 差 |
|---|---|---|---|
| 10.25 | 315.49 | 317.34 | +1.85 K |
| 11.25 | 331.06 | 334.72 | +3.67 K |
| 11.50 | 341.68 | 346.64 | +4.97 K |
| 12.00 | 351.17 | 357.53 | +6.36 K |
| 12.50 | 356.81 | 364.10 | +7.29 K |

读法：

1. **量级 = 表面带 +1.9…+7.3 K，往「3D 更热」的方向只能解释 ≤7 K**：同深度 3D 1 mm 在 12.5 mm 是
   388.04 K，比对 capvol-off 的 364.10 K 仍差 +23.9 K ⇒ 这条簿记解释不了表面残差的大头（约 1/4），
   与 §7.16 的参照不确定度 ±3 K 一起构成表面带的「簿记带」，不该被读成物理结论。
2. **中层带受影响 ≤3.7 K**（11.25 mm），比 §7.15 的 −0.05…−4.3 K 同量级 ⇒ 中层带的「几 K 一致」在
   这本簿记下仍然成立，但精确到 <1 K 的声称没有支撑。
3. **不能把这条差直接当 3D 的错**：2D/3D 的 `ρ_lattice ≡ 1 kg/m³` 与 ax 的 `_rho_phys` 是**两套归一化**
   （`volumetric_heat_capacity_fluid` 的 docstring 明说是格子密度基准），要「同簿记」需要 ax 同时关
   `fluidCapacityVolumetric` 且把 `capacityDensity` 换 lattice，而那会顺带改掉扩散率簿（D = k/(cp·ρ)），
   所以本次只做**上界 A/B**，不宣布哪边「对」。3D 侧要真对齐需要 2D/3D 支持 eps/rho_phys 簿记（改代码 +
   重跑六温度战役），列入 §8.3 的下一步候选。

复现：

```bash
python src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth_capvoloff.yaml   # ~7 min CPU
# 对照臂（已存在）：runs/park6_depth/ax_0p5mm/T879（fluidCapacityVolumetric: true）
```

### 7.18 3D 面元簿记：PLIC 切口本身没有问题，坏的是 `analyticSphere` 的面积簿（defect ⑨，2026-11-05）

**问题**（用户 m09670：「plic 在 3d 上是不是需要进行调整」）。3D 有两条几何测度来源：
STL 的 PLIC 切口（`run_strict_geometry` → `linear_cube_fraction_and_area`）与解析球的
`surfaceAreaMode: analyticSphere` 面积簿（`_cartesian_sphere_cell_areas`）。两条都逐项量了，
结论相反：**PLIC 切口不用改，解析球面积簿必须改**。

**(a) PLIC 切口**（`_tmp/probe_plic3d.py`，解析球面角距离喂同一入口，R=12.7 mm / DX=1 mm / 53³）

| 读数 | 数值 |
|---|---|
| cut cells | 3002（= 精确计数） |
| 归一化前总面积偏差 | **−0.006 %** |
| 逐格相对误差 median / mean / p90 | 3.6 % / 11.1 % / 30.3 % |
| 行 Archimedes 偏差（`2πR·dx`） | 7.8e-3 |
| 壳层份额 11.5–12.0 / 12.0–12.5 / 12.5–12.7 mm | 11.2 / 24.2 / 11.8 %（精确 10.7 / 24.0 / 11.8 %） |
| 缺格 / 幽灵格 | 0 / 0 |

逐格误差是**一阶局部分段平面**的固有曲率误差，总量被 `renormalize_interface_area` 收齐，
分布形态与精确解一致 ⇒ **不改**。这一条同时否掉了「PLIC 在 3D 需要二阶重构」的猜想。

**(b) 解析球面积簿（修前）**（`_tmp/probe_prod_area.py`，走生产入口 `_analytic_sphere_surface_sv`）

| 读数 | 修前 |
|---|---|
| 总面积 | 逐位等于 `4πR²`（按构造归一） |
| 真正含面元的格 | 3002 |
| 拿到面积的格 | **2661**（**1047 格 / 35 % 表面格完全不被加热**） |
| 逐格相对误差 median / mean / p90 | **100 % / 339 % / 270 %** |
| 蒙特卡洛样本落在「非所属格」的比例 | **87.4 %** |

根因不是容差，是**方法**：`_cartesian_sphere_cell_areas` 用 Fibonacci 蒙特卡洛撒点，再把每个样本
的面积整份塞给「最近的格下角」（`cKDTree` 对 `argwhere(border)*dx`）。总面积对得上是因为
样本数 × 单样本面积 = 4πR² 是硬编码的，**但能量去哪一格是随机的**。只查总面积的守恒门抓不到
这种错——`tests/core/test_analytic_radiation_area.py` 当时只断言 Σ 面积（rel=1e-12），全绿。

**(c) 修法：把面积积分出来，不采样分配**

`src/LBM/GEO/_volume_fraction.py` 新增三个函数：
`_arc_in_rect(rho, rel_y, rel_z)`（二维盒内圆弧角的测度）、
`_sphere_box_patch(box, center, radius)`（`patch = ∫ R·arc(ρ(x)) dx`，`dA = R dφ dx`，
面板在 `|rel|` 与角半径处切分后走自适应 Gauss–Legendre）、
`cartesian_sphere_patch_areas(shape, dx, center, radius)`（只对 `0<α<1` 的切口格返回面积）。
`src/LBM/app.py` 的 3D 分支改为 `cell_area = _cartesian_sphere_cell_areas(...) * fraction`；
旧的 `surfaceAreaSamplesPerCell` / `radiationSurfaceAreaSamplesPerCell` 两个键**响亮退役**
（R16，任何取值都 raise「was removed」），三个 `configs/park_open_*3d.yaml` 与
`scripts/cases/gen_park_open_configs.py` 同步删键。

**验证**（R=12.7 mm / DX=1 mm / 53³，同一夹具）

| 判据 | 修后 |
|---|---|
| Σ 面积 / `4πR²` | **1 + 8.9e-16**（39.9 s，3002 切口格） |
| 拿到面积的切口格 | **3002 / 3002（0 缺格）** |
| 每行 Archimedes `2πR·dx`（25 个完全内部切片/轴） | **1.8e-15 / 2.0e-10** |
| 独立 coarea 参照（`dV/dR`，h=1e-4·R，60 格） | 1.2e-3（参照侧受限） |
| 生产几何（R=3 mm / DX=0.5 mm，16×16×300）行 Archimedes | 8.6e-10 |

**影响面**：只有用 `surfaceAreaMode: analyticSphere` 的 3D 算例（`configs/park_open_3d*.yaml`）。
park6 六温度战役不受影响——它走 `bandEnergyBook: continuous` + PLIC 的 `_c_patch_area`，
不经过这本簿。

**门**：`tests/core/test_analytic_radiation_area.py` 现 14 passed，新增三条：
`test_3d_area_book_covers_every_cut_cell_and_keeps_archimedes`（覆盖 + 行 Archimedes + 牙齿
`len(interior) > 30`）、`test_loader_writes_3d_field_with_exact_analytic_area`（走生产装配路径，
球心故意离网格 4.53e-3 格）、`test_3d_area_book_rejects_retired_sampling_key`（退役键 raise）。
规则落地为 `CONTRIBUTING.md` **R88**：几何测度必须积分，不得采样塞给最近格；总守恒门不等于分布正确。

### 7.19 3D 的 CUDA vs CPU 实测：同一条腿，GPU 只有 2.3×（2026-11-05）

**口径**：`configs/park6_3d_2026-11-01/_bench_plic_{cuda,cpu_all}.yaml`，53×53×300 mm、
DX=1 mm ⇒ **843 370 格**，DT=2.5e-3、4000 步（= 10 s），流动+多孔+温度+化学+辐射全开，
采样每 0.05 s 一次（含 5 个 `global_integral`、2 个 `outlet_flux`、4 个 point）。
MLUPS 窗口由 runner 自己的 `__LBM_PROGRESS__` 给出（首窗已排除），取**中位数**。

| 臂 | 硬/线程 | 窗口数 | 中位 MLUPS | 每步 | 步/s |
|---|---|---|---|---|---|
| CUDA | RTX 4060 Laptop (8 GB) | 161 | **10.71** | **78.8 ms** | 12.70 |
| CPU | Ryzen 7 8745H，16 逻辑核，`TI_CPU_MULTI_THREAD=1` | 155 | **4.57** | **184.5 ms** | 5.42 |
| 加速比 | | | **×2.34** | ×2.34 | ×2.34 |

**判读**

1. **3D 上 GPU 不是「一个数量级」的量级差**：2.34×。作为对照，同一台机器上 2D ax 的
   CPU 吞吐是 441–1300 MLUPS（devlog 2026-10-22），3D 每步成本是 2D 的 ~2.3×/方向，
   再叠加 843k 格的规模 ⇒ 3D 的瓶颈是**逐格内存访问**，不是算术；CUDA 在这个形态上
   拿不到高并行效率（运行中 `nvidia-smi` 利用率 57 %，SM 没喂饱）。
2. **固定成本是 JIT，不是步进**：两条臂都先花 ~50–75 s 到 step 0，然后各自要一份
   ~10–15 min 的单线程 LLVM 编译（`_probe_gpu_bench` 同族配置的历史记录 ≈635 s/实例）。
   短腿（< 2000 步）里编译成本远大于步进成本 ⇒ **benchmark 或试跑必须用已编译的同族配置**，
   否则测到的是编译器。
3. **采样本身有成本**：同族纯步进读数曾是 39.1 ms/步（21.6 MLUPS，无逐窗采样）；
   本表 78.8 ms/步是**带采样**的生产形态。引用时要说清是哪一种（R59/R72）。
4. **CPU 臂不能代替生产腿**：4.57 MLUPS ⇒ 4000 步 ≈ 12 min，看起来能跑；但 3D 全物理
   CPU JIT 要吃 5.8 GB 工作集，本机 15.3 GB 里被别处占了 11 GB 时直接换页（§8.3 item 1）。
   生产腿仍按用户要求走 GPU。

**复现**

```bash
# GPU（arch: cuda）
.venv/Scripts/python.exe -m src.cli -c configs/park6_3d_2026-11-01/_bench_plic_cuda.yaml
# CPU（arch: cpu，放开 Taichi 多线程）
TI_CPU_MULTI_THREAD=1 .venv/Scripts/python.exe -m src.cli -c configs/park6_3d_2026-11-01/_bench_plic_cpu_all.yaml
```

读数落库：`_tmp/bench_cuda2.log`、`_tmp/bench_cpu.log`（`_tmp/` 是临时区，正式读数见本节表格）。

**注意**：该 bench 配置的物理设置本身在 ~1300 步后发散（`_probe_gpu_bench` 是吞吐探针，
不是稳定算例），本表只取发散前的窗口；**不要**把它当物理结果引用。

### 7.20 用新面积簿跑生产算例：`park_open_3d` 新旧簿 A/B，热史与物种都被改变（defect ⑨ 的效果，2026-11-05）

**问题**：§7.18 修的是 `analyticSphere` 三维面积簿（旧 Monte-Carlo 把 `4πR²/N` 整块丢进"最近格下角"，
35 % 表面格拿不到面积）。账面修好不等于算例读数不变——在生产算例上直接 A/B 量一次。

**算例与两臂**（同一条配置，只差面积簿）

| 项 | 值 |
|---|---|
| 配置 | `configs/park_open_3d_ab10.yaml`（= `park_open_3d`，`endTime 45 → 10.0` s） |
| 域/网格 | 16×16×300 mm，DX 0.5 mm ⇒ **614 400 格**，DT 1e-3 |
| 球 | R = 3 mm，球心 (0.008, 0.008, 0.150) m，`volumeFraction: true` |
| 辐射 | `surfaceAreaMode: analyticSphere`，`type: mean_temp`，`Tambient: 879 K` |
| 新臂 | 当前树（精确面积簿），`runs/_plic_ab/new` |
| 旧臂 | `_tmp/wt_oldbook` @ `c910113b`（MC 面积簿），`PYTHONPATH=<worktree>/src` 隔离，`runs/_plic_ab/old` |
| 两臂 | 均 `rc=0`、10 000 步到 t = 10.001 s、`tmax = 883.83 K`（GPU） |

**表 1：中心固相温度 `TS_center`（K）**

| t (s) | 新簿 | 旧簿 | 相对差 |
|---|---|---|---|
| 1 | 315.44 | 313.55 | +0.6 % |
| 2 | 367.90 | 343.43 | +7.1 % |
| 4 | 544.41 | 434.42 | **+25.3 %** |
| 6 | 654.05 | 534.73 | +22.3 % |
| 8 | 688.40 | 614.11 | +12.1 % |
| 10 | 703.21 | 653.95 | +7.5 % |

**表 2：物种与出口通量（t = 10 s，采样单位）**

| 通道 | 新簿 | 旧簿 | 相对差 |
|---|---|---|---|
| `char_S` 全局积分 | 2.5175e-6 | 1.6552e-7 | **15.2×** |
| `syngas_S` 全局积分 | 2.3330e-7 | 4.0548e-7 | −42.5 % |
| `tar` 出口通量 | 4.4304e-7 | 1.5552e-6 | −71.5 % |
| `syngas` 出口通量 | 1.0081e-7 | 3.0556e-7 | −67.0 % |

早期（t = 2–5 s）旧臂的 `char_S` / 出口通量几乎为 0（1e-111…1e-9 量级），即**旧簿下起燃更晚**；
化学对热史指数敏感，10 s 时已被放大成 15× 的 char 差。

**表 3：簿级（离线，`scripts/experiments/check_plic_area_book_3d.py`，同一 32×32×600 网格，632 个切格）**

| 指标 | 旧簿（MC + 最近下角） | 新簿（精确 patch） |
|---|---|---|
| `Σ / 4πR²` | 1.0000 | 1.0000 |
| 拿到面积的格 | 473 / 632 | **632 / 632** |
| 切格**零面积** | 159（**25.2 %**） | 0 |
| 单格相对误差 中位/均值/p90/最大 | 59.5 % / 188.9 % / 352 % / 3998 % | 0 / 0 / 0 / 0 |
| `max/mean` 面积比 | 2.09 | 1.77 |

**判读**

1. **方向**：新簿把面积铺到全部切格，表面附近加热更均匀、更早 ⇒ 中心升温更快（+7.5 % @10 s，
   峰值 +25 % @4 s）。旧算例用 `analyticSphere` 时少热了 1/4 的表面格。
2. **总功率守恒两臂相同**（`Σ = 4πR²`，表 3），所以差别只能来自**分布**——这正是 defect ⑨ 的形态：
   总账永远守恒，单格分配错位且 25 % 盲区。
3. **不是"账面美观"问题**：在生产算例上 10 s 内的热/化学读数被改变（char 15×、出口通量 −42…−72 %）。
   凡是用过 `surfaceAreaMode: analyticSphere` 的 3D 旧读数（含 `runs/vtk_3d` 历史产物）都需要重跑。
4. 与 §7.18 的 PLIC 本体审计互补：PLIC 切口本身中位误差 3.6 %、无缺格无幻格，**不是矛盾来源**；
   矛盾全在面积簿。
5. `TS_surf` 探针在 r = 3.5 mm（`[0.008, 0.008, 0.1535]`）**球外**，整个 10 s 恒为 300.0 K，
   两臂一致 ⇒ 该通道对本 A/B 无信息量，判据用 `TS_center` / `TF_center` / 全局积分。

**复现**

```bash
# 新臂（当前树）
.venv/Scripts/python.exe -m src.cli -c configs/park_open_3d_ab10.yaml
# 旧臂（隔离树，必须让 LBM 也从 worktree 解析）
cd _tmp/wt_oldbook && PYTHONPATH=$PWD/src <main>/.venv/Scripts/python.exe -m src.cli -c configs/park_open_3d_ab10.yaml
# 对照表 + 簿级统计
.venv/Scripts/python.exe scripts/experiments/compare_plic_area_ab.py --root runs/_plic_ab --arms new,old \
    --times 1,2,4,6,8,10 --csv tests/docs/experiments/park6_3d_2026-11-01/plic_area_ab_T879.csv
.venv/Scripts/python.exe scripts/experiments/check_plic_area_book_3d.py \
    --csv tests/docs/experiments/park6_3d_2026-11-01/plic_area_book_3d.csv
```

读数落库：`plic_area_ab_T879.csv`（表 1/2 全序列）、`plic_area_book_3d.csv`（表 3）。

### 7.21 生产腿：`park_open_3d_prod` 在 GPU 上跑满 45 s（614 400 格，2026-11-05）

**这条腿是什么**：`configs/park_open_3d_prod.yaml` = `configs/park_open_3d.yaml`（含新的精确面积簿、
`arch: gpu`）**只把 `outputControl.log.interval` 100 → 2 s**，其余逐字相同；45 s / 45 000 步 / 614 400 格。

| 项 | 读数 |
|---|---|
| 返回码 / 终态 | `rc=0`，`LBM finished.`，45 000 步到 t = 45.001 s |
| 墙钟 | 总计 **3388 s（≈56.5 min）**，其中 loader 38.0 s、首步 15.0 s（JIT）、前 2000 步 247.5 s |
| 稳态吞吐 | 中位 **8.96 MLUPS**（3092 窗，min 4.94 / max 9.56）⇒ **68.6 ms/步、14.6 步/秒** |
| 温度 | `tmax` 883.83 K（入口）；t = 45 s 时 `TS_center` 878.61 K、`TF_center` 878.59 K |
| 物种（t = 45 s） | `char_S` 4.5739e-6（单调累积）；`wood_S` 0；`syngas_S` / `tar_S` 全局积分 ≈ 1e-28 |
| 出口通量（t = 45 s） | `syngas` ≈ 9.7e-29、`tar` ≈ 5.7e-30 ⇒ 挥发分已全部离开域，末态只剩 char |
| 采样 | 9 条序列各到 t = 45 s，`runs/sampling_3d/` |

**交叉校验**：同一算例的 10 s 臂（§7.20 新簿臂）与本腿在 t = 10 s 的 `TS_center` = 703.21 K、
`char_S` = 2.51754e-6 **逐位一致** ⇒ prod 配置的派生只改了日志间隔，A/B 臂与生产腿是同一条物理。

**与 §7.19 吞吐表的差异（8.96 vs 10.71 MLUPS）**：本腿网格更小（0.614 M vs 0.843 M，启动与采样开销占比
更大）、9 条采样通道每 0.5 s 一次、且跑的时候另有外部会话的 CUDA 进程占着 GPU（`nvidia-smi` 37–67 %
util）。因此 §7.19 的 ×2.34 是**同网格同采样**的口径，本节数字是**生产配置**的口径。

**配置坑（当日读数口径，已修）**：跑这条腿时 `outputControl.vtk.interval` 的单位是**秒**而
`configs/park_open_3d.yaml` 写的是 `20000`（= 20 000 秒），于是日志警告
*"vtk interval 20000 s = 20000000 LU steps exceeds the run length (45000 LU): only the step-0 field
will be written"* ⇒ 本次只产出 step-0 帧（`runs/vtk_3d/park_open_3d_prod_0.vts`），本节所有读数都来自
**采样 CSV**、与帧无关。该坑随后收口（AGENTS R53）：判据单点化到
`src/LBM/config/_vtk_cadence.py`，`-k` 直接 `[ERROR]` + exit 1，求解器构造期同文字走 ERROR 日志，
全语料 24 份配置按 `endTime/10` 修好（`park_open_3d_prod.yaml` 现为 4.5 s = 11 帧），门
`tests/misc/test_vtk_interval_cadence.py` 覆盖三种格式。devlog `2026-11-05.md` e-2026-11-05-09。

**复现**

```bash
.venv/Scripts/python.exe -m src.cli -c configs/park_open_3d_prod.yaml
.venv/Scripts/python.exe scripts/experiments/report_lbm_progress.py _tmp/prod_plic_gpu.log --cells 0.6144 --skip 3
```

日志：`_tmp/prod_plic_gpu.log`（临时区）；正式读数见本节表格。采样序列已归档到
`tests/docs/experiments/park6_3d_2026-11-01/prod_plic_gpu/`（9 条 CSV，逐位复现本节数值）。

### 7.22 质量台账：3D 的气相出流通道一直采在墙上（defect ⑩，2026-11-05）

**问题从哪来**：`f5313cee` 修完「气→固相位」后按臂查质量闭合（`scripts/experiments/check_park6_ledger_residual.py`），
归档的 `w150poly` T879 臂给出：

| 项 | 值 |
|---|---|
| 初始追踪质量（wood+intermediate+char+tar+syngas） | 5.4056e-3 kg |
| 末态追踪质量 | 3.417e-3 kg |
| 末态产物合计（intermediate+char+tar+syngas） | 7.63e-4 kg |
| outlet 累积（tar+syngas） | 1.18e-13 kg |
| 残差 | **−1.991e-3 kg = 初值 36.8 %** |

三个排查读数：

1. **化学内核守恒**：`_tmp/probe_park6_chemistry_ledger.py`（完整 park6 七反应 + 8 物种、closed BC、`dt=1e-6`）
   3D 跑 400 步净漂移 **+1.17e-4（5.4e-9 相对）** ⇒ 反应机器不丢质量；
2. **容量反证**：域内自由体积 8.43e-4 m³、ρ≈0.4 kg/m³ ⇒ 气相最多容 3.4e-4 kg，装不下缺失的 2.75e-3 kg
   ⇒ 质量必已出域（或台账口径不是质量）；
3. **通量通道自检**：`sampling.items` 的两个 `outlet_flux` **都没写 `face`**，`_parse_flux_face`
   （`src/LBM/sampling.py:153-180`）对 3D 的缺省是 `x+`，而 3D 盒子的 `left`/`right` 是 `wall`
   （`_face_axis_3d`，`src/LBM/LBM3D/_bchandler.py:70-81`：faces 0-1 = x 法向、2-3 = y 法向、4-5 = z 法向）
   ⇒ 采样面通量按构造恒为 0。真实出流面是 `up`（y 法向，`outlet_pressure`）。

**根因**：3D 的通量采样缺省面落在墙上。2D/ax 的缺省（`x+`/`z+`）恰好是流向面，所以只有 3D 中招。

**修法与门**：

- `scripts/experiments/fix_flux_sampler_face_3d.py`：全语料 **34 个 3D 配置 / 68 项**补 `face`，`--check` 归零；
- 常驻门 `tests/misc/test_flux_sampler_face.py`（4 passed；种回验证：删掉一个配置的 `face: y+` 即红）；
- 生成器 `scripts/experiments/build_park6_3d.py` 现在直接写 `face: y+`/`y-` 并把理由写进 manifest 的 `residual`。

**还没闭合的部分（必须与结果一起读）**：twin 的边界条件挂在 `down`/`up` 上，而 `_face_axis_3d` 把 faces 2-3
定义为 **y 法向**、管轴却是 z ⇒ 入口速度 `[0,0,0.01]` 在这里只有切向分量、法向入流为 0，`outlet_pressure`
落在侧面。也就是说这批 twin 物理上是「横流炉」，不是 ax 的轴向管。补 `face` 只让台账**可读**；要让边界几何
与 ax 一致，入口/出口应挂 `forward`/`back` —— 那会改变已归档的六温度战役，记作 §8.3 的 open item。

**同一根因的第二条腿（`-k` 拒绝 + 门）**：既然 twin 的入口挂在 `down`（y 法向）而速度是 `[0,0,0.01]`，
等于「闭合炉」——入口面法向分量恒为 0，气相物种根本不会被吹出域。这条不再只写在 README 里：
`src/LBM/config/_bc_throughflow.py::inlet_throughflow_advice` 逐面检查 inlet 面法向轴与速度分量，
`--check-config`（`-k`）对**不在 baseline 的**切向 inlet 直接 exit 1 并给出去处（`forward/back`）；
已归档的 47 份历史 twin 冻结在 `scripts/experiments/legacy_tangential_inlet_baseline.txt`（warning）。
运行期同一段文字走 ERROR 级日志。门 `tests/misc/test_bc_throughflow.py`（6 passed；种回：把一个切向 inlet 配置
`git add -f` 进语料 ⇒ 门红、`-k` exit 1，清理后回绿）。规则见 `CONTRIBUTING.md` R91。

**复现**：

```
python scripts/experiments/check_park6_ledger_residual.py --arm tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/3d_w150poly/park6_T879_3d/T879
python scripts/experiments/fix_flux_sampler_face_3d.py --check
python -m pytest tests/misc/test_flux_sampler_face.py -q
```

### 7.23 相位修复后的 150 s 复跑：归档六温度结论不变（旧/新口径逐点对比，2026-11-05）

**为什么跑**：R89（反应源项与固相库存同相位）改的是「气相消费的 dS 与固相库存应用的 dS 必须同一份」。
归档的六温度 150 s 战役是在**修复前**跑出来的，必须确认它没有被这次改动悄悄改写，而不是凭「差一点点」假设。

**怎么跑**：以修复前的归档变体 `variants/T879_park6_3d_end150_dar1e07_w150poly.yaml` 为底，只改
`name` / 输出根 / `outputControl.log.interval 100 → 2 s`（R50 counted substitution，
`_tmp/mk_g2s_rerun.py`；`-k` PASSED），得到 `variants/T879_park6_3d_end150_dar1e07_w150poly_g2sfix.yaml`，
在修复后的代码树上重跑满 150 s：

| 项 | 值 |
|---|---|
| 步数 / 物理时间 | 60 000 步 / t = 150.0025 s |
| 墙钟 | `Total: 6315.80 s`（≈105 min；末 2000 步 `Execution time: 72.70 s`） |
| 吞吐 | 9.34 MLUPS（`tmax` 881.43 K，`vmax` 0.0477） |
| 状态 | rc=0、`LBM finished.`、无 NaN |

**逐点对比**（旧口径 = `raw_sampling/3d_w150poly/park6_T879_3d/T879`，新口径 = 本次复跑；
数据 `g2sfix_rerun_T879.csv`，工具 `scripts/experiments/compare_g2sfix_rerun.py`）：

| 通道 | t = 10 s | 30 s | 50 s | 75 s | 100 s | 125 s | 150 s | 最大相对差 |
|---|---|---|---|---|---|---|---|---|
| `TS_center` (K) | 0 | +2.1e-4 | +5.3e-5 | +2.3e-5 | −4.6e-5 | −4.6e-5 | +6.7e-4 | 1.2e-6 |
| `TF_center` (K) | 0 | +8.8e-5 | +6.9e-5 | +7.6e-5 | −1.7e-4 | −2.3e-4 | +6.1e-5 | 4.5e-7 |
| `TS_surface` (K) | 0 | −1.2e-4 | −8.9e-4 | +1.5e-4 | −1.7e-3 | −6.7e-3 | −3.1e-4 | 9.4e-6 |
| `char_S` (kg) | 0 | −1.0e-12 | −8.3e-11 | −9.7e-10 | −4.2e-9 | −2.5e-8 | −2.0e-8 | 2.7e-4 |
| `tar_S` (kg) | 0 | +2.8e-14 | −3.6e-11 | −7.5e-10 | −1.0e-9 | +7.9e-10 | +7.2e-10 | 3.4e-5 |
| `syngas_S` (kg) | 0 | +5.7e-14 | −5.4e-11 | −2.2e-9 | −4.2e-9 | −1.0e-9 | +3.9e-9 | 3.0e-5 |

**读法**：

1. **温度最大偏移 0.0067 K（相对 9.4e-6）、物种最大相对偏移 3.4e-4**（`char_S` @150 s），
   t ≤ 10 s 完全一致 ⇒ 在 `DT = 2.5e-3 s` 这个竞赛 dt 下，相位错位是**有界瞬态**（每步固相先记、
   下一步气相才付，误差不累积），归档六温度/趋势/等深度阶梯结论全部保持有效。
2. 这不是「修了等于没修」：逐**步**台账仍然是错的（§4 缺陷表、`tests/core/test_gas_solid_ledger_2d3d_ax.py`），
   而且细 dt / 强气→固（`tar => char` 主导）工况下错位量与步长同阶 ⇒ 修复的必要性在步级台账与
   细 dt 上体现，而不是在这条 150 s 粗 dt 战役的终值上。
3. 本腿的 `outlet` 通道仍是**墙上采样**（配置在 `face` 修复之前加载）：出口累积 ≈1e-16 kg，
   所以质量闭合**不能**用它判 —— 由同日 30 s ledger 腿（`..._end30_dar1e07_g2sfix_ledger.yaml`，
   带 `face: y+`）验证。

**复现**：

```
python scripts/experiments/compare_g2sfix_rerun.py \
  --old tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/3d_w150poly/park6_T879_3d/T879 \
  --new runs/park6_3d_2026-11-01_w150poly_g2sfix/park6_T879_3d/T879 \
  --times 10,30,50,75,100,125,150 \
  --csv tests/docs/experiments/park6_3d_2026-11-01/g2sfix_rerun_T879.csv
```

### 7.24 defect ⑩ 的验收腿与仍未闭合的「质量缺口」（2026-11-05）

**验收腿（采样面修好之后）**：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end30_dar1e07_g2sfix_ledger.yaml`
（与归档 twin 同物理，仅 `endTime 30`、`outlet_flux` 带 `face: y+`），GPU 上 rc=0：

| 项 | 值 |
|---|---|
| 步数 / 时间 | 12 000 步 / t = 30.0025 s |
| 墙钟 / 吞吐 | `Total: 1070.74 s`（loader 66.36 s + 首步 16.20 s） / 9.88 MLUPS |
| 台账 | 起点 5.405555e-3 kg → 终点 5.405548e-3 kg；outlet 累积 **2.893910e-11 kg**；残差 **−6.708e-09 kg（相对 1.241e-06）** |

**这条腿只能证明「通道通了」，不能证明「缺口解释完了」**：30 s 时总转化量只有 7e-9 kg 量级，
绝对信号与残差同阶 ⇒ 相对残差好看是因为**几乎没有东西发生**。真正的缺口在 150 s：

**仍未闭合的部分（必须与结论一起读）**：把相位修复后的 150 s 重跑（§7.23）放进同一个台账工具
（`check_park6_ledger_residual.py`），残差是 **−1.991e-03 kg（相对起点 3.683e-01）**，与修复前的归档臂
**逐位级一致**（`wood_S` 2.651134e-3 vs 2.651043e-3），也就是说：

- 相位修复（R89）**没有**改变这个缺口；采样面修好**也不能**解释它（150 s 腿的 outlet 通道是修复前加载的
  墙上版本，累积 ≈1e-12 kg；而 30 s 验收腿证明通道本身能出数）；
- 化学内核自证守恒：完整 park6 七反应 + 8 物种的 closed 3D 探针 400 步净漂移 5.4e-9 相对
  （`_tmp/probe_park6_chemistry_ledger.py`）；
- 气相容量反证：域内自由体积 8.43e-4 m³、ρ≈0.4 kg/m³ ⇒ 气相最多装 ~3.4e-4 kg，装不下缺的 2.0e-3 kg；
  要靠出流带走 2e-3 kg 需要 ~6 个域体积的气体穿出，而这条腿的边界是「切向入口 + 侧向 outlet_pressure」
  （§7.22 的横流炉），量级上不成立。

**结论**：缺的 2e-3 kg 既不在 outlet 通道（已修）、也不在化学内核（已证），落在**「被追踪的 5 个物种之
和」不是守恒总量**这一层。候选机制（按可疑度排序，待判）：① 固相物种场的量纲（`S` 是密度 kg/m³ 还是
分数）与气相物种不一致，采样时固相 `Σ S·dV`、气相 `Σ S·ρ·dV` 两套口径混用；② 松木/半焦/中间体
三个 solid 物种在 `solid` 掩码/PLIC 部分占据单元里被截断（`S` 场在 α<1 的壳层单元被乘或清零）；
③ 有未采样的物种通道（`H2O`/`moisture`）。

**判据实验（在跑）**：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end150_dar1e07_g2sfix_ledger8.yaml`
= 同一物理的 150 s 腿，但把 8 个物种全部加进 `global_integral`（`+H2O.S / moisture.S / N2.S`，
`outlet_flux` 带 `face: y+`）。若 8 物种之和守恒 ⇒ 缺口是**采样口径/物种集**问题（测量侧，改台账即可）；
若 8 物种之和仍以同样斜率下降 ⇒ 是**求解器的固相/气相质量转移**问题，需要按 R89 继续查固相更新路径。

**复现**：

```
python scripts/experiments/check_park6_ledger_residual.py --arm runs/park6_3d_2026-11-01_g2sfix_ledger/park6_T879_3d/T879
python scripts/experiments/check_park6_ledger_residual.py --arm runs/park6_3d_2026-11-01_w150poly_g2sfix/park6_T879_3d/T879
```

### 7.25 质量缺口追到「多孔耦合」：8 通道台账腿 + 冻结孔隙演化的 A/B（2026-11-05）

§7.24 把缺口缩到「不是 outlet、不是化学内核」。这一段用两条腿继续切：

**(a) 8 通道台账腿**：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end150_dar1e07_g2sfix_ledger8.yaml`
＝ 归档 twin 的同物理 150 s，但把 `H2O.S / moisture.S / N2.S` 也加进 `global_integral`（8 物种 + 2 出口，
`outlet_flux` 带 `face: y+`）。GPU rc=0，60 000 步 / t = 150.0025 s / 9.02 MLUPS / `tmax` 881.428 K。

| 物种 | 起点 (kg) | 终点 (kg) | Δ (kg) |
|---|---|---|---|
| wood | 5.405555e-3 | 2.651134e-3 | **−2.754421e-03** |
| intermediate | 0 | 2.972987e-4 | +2.972987e-04 |
| char | 0 | 2.757608e-4 | +2.757608e-04 |
| tar | 0 | 2.473842e-5 | +2.473842e-05 |
| syngas | 0 | 1.656229e-4 | +1.656229e-04 |
| H2O / moisture | 0 | 0 | 0 |
| N2 | 8.427000e-4 | 7.893833e-4 | −5.331670e-05 |
| tar（出口） | — | 累积 2.782888e-5 | — |
| syngas（出口） | — | 累积 6.428686e-5 | — |

**台账残差 −1.952e-03 kg（占起点 31.24 %）**，与 5 通道版本（−1.991e-03 kg）几乎相同 ⇒ 缺的物种**不在
未采样通道里**（H2O/moisture 全程为 0，补充采样没有改变结论）。丢失速率 `max |d(residual)/dt| = 2.790e-05 kg/s`
与转化速率 `peak |d(total)/dt| = 2.941e-05 kg/s` 同量级 ⇒ 是**随转化持续发生的泄漏**，不是初值或数值抖动。

三条读数：

1. **出口通道确实在工作**（tar 2.78e-5 + syngas 6.43e-5 = 9.21e-5 kg；N2 也在掉），但只占 wood 损失的 3.3 %，
   而且出流以 N2 为主 ⇒ 缺的 1.95e-3 kg **不是从出口走的**。
2. **产物/损失比随转化率恶化**：`_tmp/wood_product_balance.py`（复跑臂逐步）给出 25 s 1.052 → 60 s 0.644 →
   100 s 0.285 → 150 s **0.157**，未解释速率稳定增长到 ~2.6e-5 kg/s。首步（<25 s）几乎守恒，之后单调恶化。
3. **战役 dt 下化学内核仍守恒**：`_tmp/probe_park6_ledger_dt.py 3d 120 2.5e-3`（同一套 7 反应、闭域、879 K）
   净漂移 **−9.7e-7 相对**（dt=1e-6 版 5.4e-9）⇒ 不是 Arrhenius 积分或 dt 的问题。

**(b) 冻结孔隙演化的 A/B（在跑）**：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end150_dar1e07_g2sfix_porooff.yaml`
＝ 与 (a) 逐字节相同，唯一差别 `initialCondition.solid.particle.porosityEvolution: true → false`
（`_tmp/mk_porooff_cfg.py` 计数替换生成）。动机：`porosityEvolution` 每步用
`solid = Σ(is_solid FIX species S)/rho_matrix` 重写 `solid`（`src/LBM/common/_evolution_udf.py:157-206`），
而 `set_porous_solid` 的 `solid` 又是气相源/阻力的入口（`src/LBM/common/_shared_io.py:1107`）；两条腿
收敛/发散不同即可把泄漏钉在「演化刷新」还是「多孔气相源项」上。

判据：若 porooff 腿台账闭合（|residual|/start ≪ 1 %）⇒ 泄漏在孔隙演化刷新这条链；若仍以同样斜率下降
⇒ 泄漏在多孔气相源项本身（下一步按 R89 查 `_ab_scalar_collide_source` 在多孔/部分占据单元的注入）。

**已排除**：outlet 采样面（§7.22 已修，本段证明通道在工作）、化学内核（闭域探针 1e-6 级）、dt（同一套反应在
2.5e-3 下守恒）、未采样物种（8 通道与 5 通道结论相同）、R89 相位修复（复跑与归档逐位级一致）。

**(b) 结果：冻结孔隙演化不改变缺口 ⇒ `porosityEvolution` 排除。** 两条腿逐字节同物理，唯一差别
`porosityEvolution: false`；porooff 腿跑到 t = 123.8 s（step 49 528/60 000）后被外部终止（无 Python
traceback，`err` 日志只有 PyVista 弃用告警），因此两臂在公共窗口 t ≤ 120 s 上比较：

| 量（t = 120 s） | ledger8（`porosityEvolution: true`） | porooff（`false`） | 差 |
|---|---|---|---|
| 台账残差 | **−1.160e-03 kg（起点 18.57 %）** | **−1.154e-03 kg（起点 18.46 %）** | +0.5 % |
| `max abs d(residual)/dt` | 2.779e-05 kg/s | 2.763e-05 kg/s | −0.6 % |
| wood 终值 | 3.676183e-3 kg | 3.685078e-3 kg | +0.24 % |
| 出口累积（tar+syngas） | 5.352035e-5 kg（窗口内） | 5.277757e-5 kg | −1.4 % |

⇒ **泄漏与孔隙演化刷新无关**（两者差 0.5 %，远小于缺口本身 18.5 %）。这条排除是决定性的：演化刷新每步
重写 `solid`/`rhos`/`coefDarcy`，但它不改写任何物种 `S`/`raw_S`，所以即使它把 `solid` 算错，也不会直接吞掉
物种质量。

**剩下的嫌疑**收敛到「固相 → 气相转移的注入路径」：`wood => tar / wood => syngas` 把 FIX 物种的质量写成气相
源项（`dS_local` + `LBM.drho`），而 `tar => char` 又把气相质量写回固相。下一步的判据应该是**只放
`wood => intermediate`（纯固→固）**的 A/B 腿——若那条腿台账闭合，缺口就在「跨相转移」这两个方向上；若仍不
闭合，才回到固相 `S` 场本身的记账。

**闭合判据的另一条线索（本轮实测的负面结论）**：想用 CPU 小算例复现这个缺口失败了两次，原因不是化学而是
包裹性：闭域 + 气相被消耗时 `rho` 没有出流通道，`drho` 会把 `rho` 推到负值/1e59（`_tmp/probe_poro_species_ledger.py`
的 `rho[min,mean]` 列在 n = 6 后就是 1e18+），随后气相 `raw_S` 归零——这是**夹具失真**，不是求解器缺陷；
同一探针还必须显式 `set_specie(..., is_solid=True)`（否则 `set_porosity_evolution` 直接 raise）并
`init_specie(name, 1.0)` 同步 `g_comp`（否则 AB 首步把气相清零）。⇒ 这个缺口目前只能靠 GPU 长腿切分，
CPU 复现需要先给出入流/出流边界。


**未完成的判据**：CPU 多孔复现探针两次在战役 dt 下热场发散（`_tmp/probe_park6_poro_ledger.py`、
`..._2.py`，n=20 步 `Tmax=NaN`，缺热边界是主因）⇒ 这条泄漏目前只有 GPU 腿可测；出口通量采样器的独立
一致性探针（`_tmp/probe_flux_sampler_3d.py`）也还没跑通（`setup_sampling` 返回 0 个采样器、入口速度在该
尺寸下失稳），记作欠账。

**复现**：

```
python scripts/experiments/check_park6_ledger_residual.py \
  --arm runs/park6_3d_2026-11-01_g2sfix_ledger8/park6_T879_3d/T879 \
  --species wood,intermediate,char,tar,syngas,H2O,moisture,N2 --outlets tar,syngas
```

### 7.26 参照侧的表面带到底收敛到多少：宽管也补了 0.5 mm 腿（2026-11-05）

§7.16 判「最外层单格」时只剩一个参照侧不确定度没量：那里说的「ax 表面带只收敛到 ±3 K」是
**窄管**（`nx=27`，radial 0.0265）上量的，而封壳匹配比较用的是**宽管**（`nx=54`，radial 0.053）。
这一节把宽管也补了 0.5 mm 腿，于是在几何匹配的管子上量到了同一个漂移。

做法（新配置都来自已有的 1 mm 宽管臂，只做 R50 计数替换）：

```powershell
.venv\Scripts\python.exe _tmp\make_ax_wide_0p5mm.py        # 由 depth/T879_ax_dx1mm_depth_wide.yaml 派生
.venv\Scripts\python.exe src\cli.py -c configs\park6_ax_dar1e7_2026-11-02\depth\T879_ax_dx0p5mm_depth_wide.yaml
.venv\Scripts\python.exe scripts\experiments\ax_reference_convergence.py --time 10.0
```

后者（`ax_reference_convergence.py`，无漂移行即 NO TEETH exit 2）对细网格探针深度用 `np.interp`
插值粗网格序列，只报跨度内的深度（超出记 `-`，不外推）——因为 1 mm 网格只能采到 `X.5` mm 深度、
0.5 mm 网格只能采到 `X.25/X.75` mm 深度，交叉比较必须插值（`build_park6_depth_profiles.py` 的
`--depths 10.25,...` 在 1 mm 网格上会被吸附到 10.5，实测已验证）。

同深度（t = 10 s，K）1.0 mm → 0.5 mm 的漂移：

| 管 | 11.25 mm | 12.25 mm |
|---|---|---|
| 窄管 | 335.802 → 334.636（**+1.17 K**） | 362.223 → 355.832（**+6.39 K**） |
| 宽管 | 327.117 → 330.332（**−3.22 K**） | 344.595 → 348.010（**−3.42 K**） |

三条读法：

1. **宽管（几何匹配的那条）在 12.25 mm 只差 3.4 K**，方向是「1 mm 偏低」；窄管同深度差 6.4 K 且方向相反。
   所以 §7.16 的「参照侧 ±3 K」对宽管成立，把它当窄管的数才偏小一倍。
2. 「1 mm 偏高」这个在 §7.11–§7.15 里用过的直觉在本节**不成立**：宽管上 1 mm 在 11.25 与 12.25 两处都偏低。
   ⇒ 3D 与 ax 的残差不能用「参照侧 1 mm 偏高」来抵消，这条抵消守则作废。
3. 窄管的 0.25 mm 臂只到 t = 9 s（复用的 `_probe_axdepth25e5dt125` 老腿），所以 0.5→0.25 mm 的漂移
   这一轮没量；工具会打印 `missing arm: narrow/0.25mm: no probe reached t = 10 s` 而不静默跳过。

证据：`ax_reference_convergence_T879.csv`（4 行）；配置 `configs/park6_ax_dar1e7_2026-11-02/depth/T879_ax_dx0p5mm_depth_wide.yaml`
（`-k` PASSED），原始探针在 `runs/park6_depth/ax_wide_0p5mm/T879/`。

### 7.25.4 纯固→固腿：固相库存只造 2.3 % 的质量，方向与全反应腿相反

把反应集砍到只剩 `wood => intermediate`（纯 FIX→FIX，无产气反应）后跑 150 s 腿，t = 48 s 时：

| 量 | 值 |
|---|---|
| wood | −6.031245e-06 kg |
| intermediate | +6.170066e-06 kg |
| 台账残差 | **+1.388e-07 kg**（相对起点 2.568e-05，即转移量的 2.3 %） |
| `max \|d(residual)/dt\|` | 6.075e-09 kg/s |

读法：**方向与全反应腿相反（造质量而非丢质量），量级小两个数量级** ⇒ 台账缺口不属于 FIX→FIX 的
固相库存记账，而绑定在「产气反应产生的气相物种（tar/syngas）」这一侧。该腿在 t = 54.1 s
（21 643 / 60 000 步）被主动终止，把 GPU 让给下一节的分支取证；部分采样归档
`raw_sampling/g2sfix_s2s_partial/T879`（10 CSV）。

### 7.25.5 分支取证：纯输运 + 真实边界（待读数）

闭域 CPU 探针唯一的缺口是「流场 + 六面真实边界」。用
`scripts/experiments/build_park6_3d_transport_ledger.py` 从 8 通道腿派生
`configs/park6_3d_2026-11-01/variants/T879_park6_3d_transport_ledger.yaml`：7 个反应 `A:` 全部归零
（保留物种输运）、`endTime 40`、tar 全域 `1.0`、vtk/ckpt 根改到
`runs/park6_3d_2026-11-01_transport_ledger/`（原路径带 `clear: true`，不改会清掉战役归档）。判据：
`Σ raw_S·dx³ + 出口累积` 是否守恒。日志 `logs/transport_ledger_T879_40s.log`。

### 7.25.6 纯输运 + 真实边界腿：域内亏空与出口累积相差 **2.09 倍**

`T879_park6_3d_transport_ledger.yaml`（7 反应全关、tar 全域 1.0、`endTime 40`）跑完 16 000 步
（rc=0、t = 40.0025 s、9.94 MLUPS）。台账读数（`check_park6_ledger_residual.py --species
tar,syngas,H2O,moisture,N2 --outlets tar,syngas`）：

| 量 | 值 |
|---|---|
| 起始追踪质量 | 1.685400e-03 kg（tar 8.427e-04 + N2 8.427e-04） |
| tar 域内 | −3.383204e-06 kg |
| N2 域内 | −9.990181e-07 kg |
| 出口 tar 累积 | **+9.139327e-06 kg** |
| 台账残差 | **+4.757e-06 kg**（起点 2.823e-03；**占出口累积的 52 %**） |

读法：**出口通道报出的流出量是域内实际亏空的 2.09 倍**（9.139e-06 / 4.382e-06）。三个不含化学的
独立腿（闭域 FIX→FIX、闭域 FIX→气、纯输运）里只有这一条出现同量级的账不平，且方向是「出口多报」⇒
把缺口嫌疑从「反应源项进气相场」收敛到 **3D 出口通量采样通道本身**（`_face_flux_scale` 的
dx³/dt 口径、或 `up` 面 y 法向的 manual 分支求和）。该 2.09 倍尚未根因定位，登记为 open item；
campaign 台账里出口只占 3.3 %，所以它不是 31 % 缺口的主因，但会污染任何以出口累积做闭合的判据。

#### 2.09 倍的下一个定位点（已排除/待排除清单）

逐项核对结果：

- **量纲/公式**：`_face_flux_scale(s)` = `dx²/dt`（3D 再 ×dx ⇒ `dx³/dt`），而 `_vx` 存的是 LU 速度
  （campaign `vmax=0.025` 对应 0.01 m/s，`dx=1e-3`、`dt=2.5e-3` 正好 0.025）⇒ `S·v_LU·dx³/dt`
  = `(kg/m³)·(m³/s)` = kg/s，量纲正确；均匀流下与解析 `ρ·S·u·A` 逐位一致。
- **kernel vs manual 分支**：`face_flux` kernel 硬编码 x 法向（`_shared_io.py:326-352`，只取 `v[…][0]`）；
  campaign 的出口在 `up`（y+）走 `_face_flux_manual`（`sampling.py:454-493`，`axis=1, sigma=+1`）。
  两条分支对同一均匀场给出同一数值 ⇒ 不是「kernel/manual 二选一」造成的偏差。
- **待排除（下一轮的第一枪）**：`_accumulate_flux_row`（`sampling.py:512-518`）用**左端点矩形积分**
  `cumulative += flux·(t − t_last)`，出口采样 interval 是 5 s；若出口通量在 5 s 内振荡，矩形积分会
  系统性偏。标定方法：造一个**稳态**（定常入口速度、无化学反应）的 CPU 小盒，出口通量恒定时
  矩形积分应无偏；再逐步缩短 interval 看 2.09 是否收敛到 1。
- 已排除：出口面选取（`face: y+` 已显式）、species 口径（`raw_S` 是绝对浓度，初始 wood 与
  analytic 体积一致）、反应源项（闭域残差 0）。

附：闭域 `wood => tar` 探针（`_tmp/probe_fix_to_gas.py`，10³、dt=2.5e-3、879 K 钉住、无流动）200 步
**残差 0.000e+00**（wood 丢 6.300000e-04 kg、tar 的 `raw_S` 正好 +6.300000e-04 kg）⇒ 反应源项
进入气相物种场这一步是精确守恒的。

### 7.27 3D 最外层单格腿（0.6625 mm）在 8 GB 卡上不可行：JIT 之后不再前进
> **勘误（2026-11-05）**：本节「最外层单腿不可行」的结论已在 §7.28 作废——当时的「卡死」是 Taichi JIT（GPU 0 %、单核打满），把观察窗放到 ≥25 min 后该腿正常步进，且最外层单格与 1 mm 臂自洽（同深度 0.44 K）。下面保留原始记录不改。


`configs/park6_3d_2026-11-01/depth/T879_park6_3d_dx0p66mm_depth_outer.yaml`（DX 0.6625 mm、
80×80×453 = 2 899 200 格、endTime 10 s）两次启动都停在同一个位置：

| 观察 | 值 |
|---|---|
| 预检 | `PASS: grid=80x80x453 (2899200 cells, 424B/cell), fields=1.14GB, JIT=1.60GB, Available=4.68/15.31GB` |
| 首步消息 | `Total: 215.69 s`、`t(LU)=0 … Max temperature 305.0 K` |
| 之后 | 19 min 内无任何 `__LBM_PROGRESS__`；GPU **0 % util / 3617 MiB**；宿主 **单核 1143 s CPU** |
| 结论 | 卡在首步之后的 host 侧工作（非 GPU 计算），与 2026-11-04 同一配置的表现逐位一致 |

读法：这不是「JIT 慢」（JIT 会把 CPU 打满但最终给出一行 kernel 编译完成的日志），而是首步之后
host 侧持续占用单核、GPU 完全空闲。结合预检只剩 4.68 GB 可用（fields 1.14 + JIT 1.60 是下限估计），
最可能是内存压力下的 host 侧分配/换页，也可能有 host 回退循环。**处置：该腿在 8 GB 卡 + 当前
宿主内存水位下不跑**；最外层单格的收敛判据改用 1 mm 外推 + 4 步阶梯（§7.15/§7.16）给出，并把
「0.6625 mm 外表面确认」挂为机器条件满足后再试的 open item。

### 7.28 最外层单格：0.6625 mm 腿可以跑，且与 1 mm 臂自洽

§7.27 把 0.6625 mm 最外层腿记为「不可行」，依据是「首步之后 GPU 0 %、19 min 无进度」。后续把判据改成
「GPU util + 采样 CSV mtime、观察窗 ≥25 min」重跑（devlog `e-2026-11-05-20`），结论反转：

| 时刻 | 读数 |
|---|---|
| 启动后 11 min | GPU 由 0 % 转 100 %，采样开始增长 ⇒ 之前是 **Taichi JIT**，不是卡死 |
| t=3.0 s | 12.4 mm 329.65 K（梯度 −7 K/0.2 mm） |
| t=4.0 s | 12.4 mm **339.84 K**、12.2 mm 330.55 K、11.5 mm 317.45 K |

同 t≈4 s 的交叉读数（`runs/park6_depth/`）：

| 臂 / 探针 | TS (K) |
|---|---|
| 3D 0.6625 mm 最深格 12.4 mm（α=0.519 的 PLIC 切格） | 339.84 |
| 3D 1 mm 12.5 mm | 340.28 |
| 3D 1 mm 11.5 mm | 328.40 |
| ax 宽管 0.5 mm 12.25 mm | 322.85 |
| ax 宽管 0.5 mm 11.25 mm | 313.65 |

**两条读法** ① 最外层单格**可分辨**，且与 1 mm 臂自洽（同深度差 0.44 K）⇒ §7.27 的「不可行」作废，
这条腿只是**慢**（约 30 min / 1 s 物理时间，2.9 M 格 + 化学全开），到 t=10 s 需数小时。
② 壳层仍偏热：ax 插到 11.5 mm ≈315.7 K、3D 1 mm 328.40 K ⇒ +12.7 K；按 §7.15 阶梯结论这属
**1 mm 未收敛读数**，不能当物理结论。

复现：`python src/cli.py -c configs/park6_3d_2026-11-01/depth/T879_park6_3d_dx0p66mm_depth_outer.yaml`，
日志 `logs/outer_retry_T879.log`，输出 `runs/park6_depth/3d_0p66mm_outer/`。

### 7.25.7 出口通量诊断多报 2.44 倍（瞬时）/ 2.09 倍（累积）

纯输运台账腿（`runs/park6_3d_2026-11-01_transport_ledger/park6_T879_3d/T879`，反应 A=0、tar 全域 1.0、出口 `face: y+`）
用**域内质量差分**独立校核报表出口通量：`|dM/dt| / flux` 瞬时 median **0.410**（n=40，min 0.103 / max 0.743），
累积口径 3.383e-06 kg（域内）vs 9.139e-06 kg（报表）⇒ **2.09 倍**。两者一致指向诊断侧偏差（首个 5 s 窗口
从 0 起跳解释了累积值略低）。

交叉校核（同一腿、同一时刻）：报表出口 9.139e-06 kg ÷ 2.44 = **3.75e-06 kg**，域内 tar 实降
**3.383e-06 kg** ⇒ 校准后两者差 **11 %**，即在**纯输运**算例里质量账本身是闭合的；偏差几乎全部来自
报表通量的系数，而不是求解器丢质量。这也说明台账工具应给 `outlet_flux` 通道乘 1/2.44（3D）后再用，
或直接不用它。

结论与用法：**3D 质量闭合只用 global integral + 边界台账，不用 `outlet_flux` 通道**。已排除面选取、`dx³/dt`
量纲、两条通量分支差异、species 口径与反应源项；剩余最可能是出口行 cell-centre `v_y` 被 `outlet_pressure`
外推放大。退役条件：把通量改写成「面种群通量」口径并重标定（见 §8.2 限制条目）。

### 7.25.8 缺口的形状：1.95e-03 kg 从未出现在任何物种场里

逐通道对照（`runs/park6_3d_2026-11-01_g2sfix_ledger8`，150 s，8 物种 + 出口）：

| 通道 | 变化 (kg) |
|---|---|
| wood | −2.754e-03 |
| intermediate + char + tar + syngas | **+7.63e-04**（= 木材损失的 27.7 %） |
| H2O / moisture | 0 / 0 |
| N2（惰性出流代理） | −5.33e-05 |
| 出口 tar+syngas（报告值 ÷2.44 标定） | 3.78e-05 |

⇒ 缺口不在出口、不在未采样通道：**那 1.95e-03 kg 根本没有被写进任何物种场**。结合
「闭域守恒探针残差 0」与「纯输运腿质量账差 ω11 %」，唯一剩下的解释区间是气相质量的
`g_comp → raw_S → S` 重建（`src/LBM/LBM3D/_evolution.py:1635-1671`、`:1196-1202`）与归一化
`S /= Yall` 的耦合。下一枪 = 闭域 + 涡流 + 只开 `wood => tar`，同时逐步读
`Σ wood.S·dV`、`Σ tar.raw_S·dV`、`Σ tar.g_comp` 零阶矩。

### 7.25.9 六面通量腿：前 30 s 闭合 3.0 %，未采样面被否证

`T879_park6_3d_end30_dar1e07_g2sfix_ledger6.yaml`（`tar`/`syngas` × 六个面共 12 个 `outlet_flux`）
12 000 步读数：wood −2.212e-07 kg、产物合计 +2.145e-07 kg、**未解释 −6.74e-09（3.0 %）**；
六面出流 tar `yp` +1.95e-11 kg、其余五面 ≤1.6e-16（`ym` 微流入）⇒ **没有隐藏面漏气**。

因此缺口只在点火后高转化阶段（>30 s）出现：判据腿需跑到 150 s；若 150 s 仍闭合，
下一层判据 = 同一六面采样 + 只留 `wood => tar` 并调 A 制造高转化率。

### 7.25.10 六面腿 70 s：缺口 38.5 % 确认在求解器侧（六面只解释 2.6 % 的缺口）

`T879_park6_3d_end150_dar1e07_g2sfix_ledger6.yaml` 在 t=69.66 s 的六面读数：wood −2.183e-04 kg、
产物合计 +1.321e-04 kg、**未解释 −8.62e-05（39.5 %）**；六面出流（tar `yp` 7.70e-07 + syngas `yp` 1.45e-06）
合计仅 2.2e-06 kg ⇒ 缺口**不在任何面上**。

结合闭域探针（均匀 α、无流动）≤0.16 % 全部守恒，剩余判据 = 「分数 α + `porosityEvolution` + 固→气」
三者同时在场的闭域 CPU 探针（此前只分别测过其中两项）。

> **勘误（2026-11-05 23:10，commit 见 devlog e-2026-11-05-2x）**：本节结论**作废**。逐步场统计显示该夹具的 `rho` 在 5 步内从 631 爆到 7.5e+20 再到 inf（无压力出口 + 固相 2 步耗尽），tar 归零是夹具爆掉的后果，不是物种场被重建抹掉。缺口仍未定量闭合；详见 devlog 勘误条目。

### 7.25.11 新判据：多孔子域内固相耗尽后气相产物被清零

`_tmp/probe_alpha_fix2gas_named.py`（分数 α 球 + `porosityEvolution` + `wood => tar`，闭域 12³）：第 2 步
tar `raw_S` **精确** +1.698638e-04 kg（残差 0），wood 耗尽/solid 归零后**无任何反应**，但 20 步内 tar
`raw_S` 被清零 ⇒ 残差 −1.699e-04 kg（100 %）。全域多孔的 `_tmp/probe_poro_fix2gas.py` 200 步残差 0。

⇒ 触发条件收窄到「多孔区是域的子集 + solid 归零」，对应 porous 分支的物种场重建
（`src/LBM/LBM3D/_evolution.py:1650`、`:1664` 的 `rhos[i] += specie.S[i]` 与 `:1670-1672` 的
`Yall <= 1e-20 ⇒ raw_S = S = 0`）。这解释了战役臂「转化中期才开始丢质量」的形态。

### 7.25.12 R1-only 60 s：单反应也丢 41.9 %，缺口需要「流动 + 多孔」

只保留 `R1_wood_to_tar`（其余反应 A=0）、六面采样的 60 s 腿（t=59.95 s，9.83 MLUPS）读数：
wood −4.766602e-05 kg、tar 域内 +2.770047e-05 kg、六面 tar 出流 +1.108e-07 kg
⇒ **未解释 −1.996555e-05 kg（41.9 %）**。

与闭域 `wood => tar` 探针（残差 **0.000e+00**）对照 ⇒ 缺口**不需要反应竞争**，只需要「流动 + 多孔」；
与出口通道无关（出流只占 0.4 %）。全反应 150 s 腿（t=95.9 s）为 57.1 %，同一条通道、随转化放大。

下一判据：R1-only 配置 + `porosityEvolution: false` + `solid` 固定，检验未解释是否随 `solid` 变化消失
（若消失，则缺口在「气相物种按 `solid` 折算的容量/体积」这一层）。

### 7.25.13 排除孔隙演化与入口组分沉：缺口必要条件收窄到「有流动」

三条同物理 60 s R1-only 腿（只留 `wood => tar`）对照：

| 腿 | 唯一变更 | 未解释 / wood 损失 |
|---|---|---|
| `..._r1only` | 基线 | 41.9 % |
| `..._r1only_noev` | `porosityEvolution: false`（固相固定 0.6） | 42.9 % |
| `..._r1only_zg` | 入口 `chemical` = `zeroGradient`（撤掉 `fixedValue N2: 1.0` 面沉） | 34.5 %（t=51 s） |

⇒ 两个最可疑的「容量/边界」开关都被排除；与闭域 `wood => tar` 探针（残差 0.000e+00）的唯一共同差异
剩下**流动**（species 由 `v` 对流、`rho` 随 `drho` 源项变化）。下一判据：同一腿把速度清零但保留
porous + chemistry，若守恒则缺口在「变密度场里的 species 对流/边界流送」。

### 7.25.14 零速腿排除对流；闭域探针在产气反应下不可用作判据

| 腿 | 唯一变更 | 未解释 / wood 损失 |
|---|---|---|
| `..._r1only` | 基线 | 41.9 % |
| `..._r1only_noev` | `porosityEvolution: false` | 42.9 % |
| `..._r1only_zg` | 入口 `chemical: zeroGradient` | 42.9 %（60 s 全程） |
| `..._r1only_novel` | 入口速度 `[0,0,0]`（实测 `vmax=1.53e-06`） | **42.8 %** |

⇒ **对流不是必要条件**；四腿同值说明缺口在「源项写入 + 气相容量」这一层。

方法学更正（重要）：`_tmp/probe_campaign_rate.py` 用**战役速率**（k·dt≈0.045）驱动同一 `wood => tar` 时，
闭域 `rho` 从 27 涨到 1e31 → NaN（气相质量源 `drho` 无出口），tar 被清零、wood 冻结
⇒ **闭域 CPU 探针不能给化学源项开脱**，只在「瞬间饱和 + 短窗口」下偶然守恒过。
复核必须在带宽出口（密度有界）的夹具里做（README §7.25.15 待补）。

### 7.25.15 闭域探针钉住 rho 也无效（产气反应的内禀障碍）

`_tmp/probe_rate_pinrho.py`（10³、球 R=3、战役速率 k·dt≈0.045、每步步首先把 `rho` 重置为 1）在 n=5 时 `rho_max` 仍冲到 **1.05e11**，n=10 后 tar 归零、wood 冻结（残差 100 %）。
⇒ 产气反应产生的 `drho` 在**单步内**就把密度推爆；钉 `rho` 只作用于步首，阻止不了
⇒ **闭域 CPU 探针无法仲裁「源项写入 vs 气相容量」，必须在带压力出口（`outlet_pressure`、密度有界）的夹具里做**。与 §7.25.14 同源：任何「闭域守恒」证据只在瞬间饱和 + 短窗口下成立。

### 7.25.16 CPU 夹具在战役速率下无条件失稳——但失稳前 5 步证实「源项写入精确」

两个新夹具（`_tmp/probe_outlet_ledger.py` 与 64 倍气相容量版 `_tmp/probe_outlet_ledger_big.py`：
12³、多孔球 R=3.5 格、`wood => tar` 用战役速率 A=1.08e10/Ea=148000、一面 `BC_FLOW.outlet`、其余 wall）：

| 夹具 | 气相容量 | n=5 时 `cover = Δtar / |Δwood|` | n=5 时 `rho_max` | n≥10 |
|---|---|---|---|---|
| dx=1 mm | 1.73e-06 kg | **1.004** | 2.17e10 | tar 归零、wood 冻结 |
| dx=4 mm | 1.11e-04 kg（64×）| **1.022** | 2.22e10 | tar 归零、wood 冻结 |

两条读数：

1. **失稳不是容量问题**：气相容量放大 64 倍、加压力出口，`rho` 仍在第 5 步内冲到 2e10 ⇒
   战役速率（k·dt≈0.045）下的小盒 CPU 夹具无条件失稳，与 §7.25.15 的「钉 rho 无效」同源。
2. **失稳前的窗口里源项写入是精确的**：`cover` = 1.004 / 1.022（差 0.4–2.2 %），
   即 `wood` 的损失确实按化学计量写进了 `tar.raw_S` ⇒ **战役 42 % 缺口不是「源项没写进气相物种场」**。

结论：缺口只能在**战役尺度**的运行里仲裁。下一步做法（不新增物理）：在 R1-only 60 s 腿上把
`drho` / 各物种 `raw_S` 逐步 global integral 一起采样（`sampling.items` 加 `field: drho`），
直接对账 `Σdrho·dV` 与 `ΣΔraw_S·dV`；两者若分叉即定位到密度-物种耦合写回点。

### 7.25.17 `drho` 对账：反应源项注入的气体质量 = wood 损失（100.16 %），缺口在气相物种场之后

腿：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end60_dar1e07_g2sfix_r1only_drho.yaml`
（R1-only + `field: drho` 的 global integral，interval 0.1 s），24 000 步 / 60 s / 10.1 MLUPS；
分析器 `_tmp/analyze_drho_leg.py`（`drho` 是每 LU 步的 kg/m³ 源，总注入 = trapz(kg/step)·dt/dt_LU）。

| 量（0→60 s 累积） | 读数 | 相对 wood 损失 |
|---|---|---|
| wood 存量变化 | −5.389517e-05 kg | 100 % |
| **`drho` 气体质量源** | **+5.398072e-05 kg** | **100.16 %** |
| tar 存量变化 | +3.079589e-05 kg | 57.14 % |
| 六面出口（÷2.44）| +1.956e-08 kg | 0.04 % |

两条结论：

1. **反应源项没有丢质量**：`drho`（流场密度的气体质量源，由 `_reaction_base.py` 的
   `total_gas_source` 写入）与 wood 的实测损失差 **0.16 %**；同一份 dS 若被气相物种消费，
   物种存量也应当收得到。
2. 因此 **42 % 缺口发生在「气相物种场」这一侧**（D3Q7 源注入 → 碰撞 → 流送 → 宏量恢复），
   不是反应记账、不是 wood 消耗、不是流场密度。下一步用 `source_integral`（
   `_sample_source_integral`，直接积分物种自身 dS 场，报 kg/s 与累积质量）把
   「注入的 dS 总量」与「存量变化」分开，分别钉住注入端与输运端。

腿与输出：日志 `logs/g2sfix_r1only_drho60_T879.log`，输出根
`runs/park6_3d_2026-11-01_g2sfix_r1only_drho60/`。10 s 版（`_end10_`）实测点燃前 `drho ≡ 0`、
物种不变，仅用于确认采样通道活着。

### 7.25.18 缺口的两条可分缺陷：源簿积分格式（已修）+ 出口物种台账；闭域闭合到 2 %

腿：40 s 开域 `configs/park6_3d_2026-11-01/variants/T879_park6_3d_end40_dar1e07_g2sfix_r1only_dsrc40.yaml`
（R1-only + `drho` @0.1 s + 六个 `source_integral` @0.5 s + 存量 + 六面出口 @2 s），16 000 步 / 40 s /
10.06 MLUPS；26 s **闭域** A/B `..._end26_dar1e07_g2sfix_r1only_dsrc26_closed.yaml`（`up.flow.type:
outlet_pressure → wall`，10 400 步 / 9.3 MLUPS）。分析器 `_tmp/ledger_dsrc.py`、`_tmp/book_scheme_test.py`、
`_tmp/check_rate_vs_inventory.py`、`_tmp/mk_closed_leg.py`。

**源簿的积分格式是错的（已修）**。`_sample_source_integral`（`src/LBM/sampling.py`）原先用「区间**末**
速率 × 整段 Δt」的右端点矩形。点火期源项每 0.5 s 涨约 1.4×，矩形规则因此系统性多记 25–30 %：

| 口径（tar 注入 / tar 存量变化） | 闭域 26 s | 开域 40 s |
|---|---|---|
| 右端点矩形（旧采样器实际写的累积） | 0.7525 | 0.7109 |
| 梯形（本轮改为默认） | **0.9801** | **0.7539** |
| 左端点矩形 | 1.4052 | 0.8024 |

**两条结论**：

1. **闭域闭合到 2 %**：没有出口时，梯形口径下「注入的 tar 源簿」与「tar 存量变化」相差 2.0 %
   （1.544000e-09 vs 1.513278e-09 kg），wood 源簿与 tar 源簿严格相等（−2.011090e-09 / +2.011090e-09 kg，
   即 R1 的化学计量被逐字记账），六面出流 1.19e-18 kg。⇒ **气相物种场的注入 → 碰撞 → 流送 → 宏量恢复
   本身不丢质量**，§7.25.8–§7.25.16 追的「42 % 物种缺口」不是物种输运漏质量。
2. **开域剩下的 25 % 是出口台账缺陷**：闭域 0.9801 → 开域 0.7539，差的 4.25e-07 kg 是从 `up`
   （`outlet_pressure`）面越界 population 被删除而离开域的（`src/LBM/LBM3D/_evolution.py` 的
   `outlet_drop`，物种与温度场同一条路径），而物种出口通量簿只记到 6.6e-10 kg（**低约 600×**）。
   ⇒ 物种侧的「缺口」是**测量**缺口，不是物理丢失；要闭合开域台账，必须给出口做分布级通量
   （面 population 求和），而不是 cell-centre `v_y·S` 采样。

**残留（已大幅收窄）**：上一版说 wood 的 **FIX 存量**变化只有其源簿的 69 %——那个 69 % 是**同一个矩形
口径**造出来的。用梯形重算同一份闭域 CSV（`_tmp/fix_ledger.py`，逐 0.5 s 区间对账）：

| 量（闭域 26 s，wood） | 读数 |
|---|---|
| 存量变化 | −1.397000e-09 kg |
| 源簿，梯形（新口径） | −1.544000e-09 kg（**比值 0.905**） |
| 源簿，右端点矩形（旧采样器累积列） | −2.011090e-09 kg（比值 0.695） |

逐区间看，存量在 22.5 s 点火前恒 0、之后按步跳变，而源簿平滑累积 ⇒ 剩下 9.5 % 的量级与
「点火段速率每 0.5 s 涨 1.4× 以上 + 梯形在凸段仍欠记」相符，属**采样节奏**而不是写回缺陷；
要钉死它需把 `interval` 降到 0.1 s 再对一次账（与 `drho` 腿同节奏）。

门：`tests/misc/test_source_integral_cadence.py`（3 腿：梯形 = 解析积分；矩形偏差 >15 % 的牙；首样本
只播种速率不累积），**3 passed**，ruff clean。

**对战役台账的推论（§7.25.8–§7.25.17 追的 31–42 % 缺口）**：缺口的两个来源都是**测量**，不是丢物理——

1. 战役腿的 `outlet_flux` 采样器全部缺 `face:`，缺省落在 `right`（wall）上，所以「离开域的物种质量」
   这一栏在每一份战役 CSV 里恒为 0（本轮已给 22 份 variant 补 `face: y+`，R90 的门转绿）。
2. 即使面选对了，`outlet_flux` 用 cell-centre `v·S` 采样，而出口实际是靠**越界 population 删除**输运的，
   两者相差约 600×（本节第 2 条）⇒ 出口通道必须按 population 记账，不能按宏观量采样。

两条合起来正好解释「wood 损失 ≫ 产物存量」的观感：质量确实从 `up` 面离开了域，只是没有一本账记它。
因此**不需要**再去找「物种场漏质量」的求解器缺陷；下一步只需把出口的 dropped population 记成一本账
（`_ab_stream_fluid_pop` 的 `outlet_drop == 1` 分支里累加 `specie.g_comp[k]`），战役台账即可闭合。

### 7.25.19 出口 dropped population：A/B 实测 + 「往融合内核里加账」此路不通（2026-11-14）

**A/B 实测（26 s 同窗，唯一差别是 `up.flow.type`）**。闭域腿
`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end26_dar1e07_g2sfix_r1only_dsrc26_closed.yaml`
与开域腿 `..._end26_dar1e07_g2sfix_r1only_dsrc26_open.yaml`（两者都与 dsrc40 同采样集），
分析器 `_tmp/ledger_ab.py`（梯形源簿）：

| 腿 | t_end | 注入 tar（kg） | tar 存量变化（kg） | 未记账（kg） |
|---|---|---|---|---|
| 闭域 | 26.00 | 1.54400e-09 | 1.51328e-09 | **+3.07e-11** |
| 开域 | 26.00 | 1.63131e-09 | 1.56958e-09 | **+6.17e-11** |
| 差（= 穿过出口的质量） | — | — | — | **+3.10e-11**（注入量的 **1.90 %**） |

26 s 窗口里出口只带走 1.9 %，是因为点火在 22.5 s，真正产气只有最后 3.5 s。**40 s 同窗 A/B 才是判决腿**
（闭域 `..._end40_dar1e07_g2sfix_r1only_closed40.yaml`，16 000 步 / 9.79 MLUPS / `LBM finished.`）：

| 腿 | t_end | 注入 tar（kg） | tar 存量变化（kg） | 未记账（kg） | 未记账占比 |
|---|---|---|---|---|---|
| 闭域 40 s | 40.00 | 1.72543e-06 | 1.72330e-06 | **+2.12e-09** | **0.12 %** |
| 开域 40 s | 40.00 | 1.72742e-06 | 1.30226e-06 | **+4.25e-07** | 24.6 % |
| 差（= 穿过出口的质量） | — | — | — | **+4.23e-07** | **24.5 %** |

**台账闭合**：闭域 40 s 的未记账量是注入量的 0.12 %（26 s 时是 2.0 %，点火段占比大所以更差）⇒
「注入 − 存量」在无出口时确实等于零；开域多出来的 4.23e-07 kg 只能是穿过 `up` 面离开域的 population。
即 **tar 台账 = 存量 + 出口（24.5 %）+ 0.12 % 数值地板**，§7.25.8–§7.25.17 追的「42 % 物种缺口」
里 24.5 pp 是**物理离开域**、其余是 §7.25.18 的矩形积分伪差（已修）。**3D 物种场不丢质量。**

**「往融合内核里加一本账」此路不通（两条实现都挂死）**。给 `_ab_stream_fluid_pop` 的
`outlet_drop == 1` 分支加 `specie.outlet_drop` 累加（先是 0-D + `ti.atomic_add`，后改 per-cell
`ti.field` + `_cell_root.place` + `+=`），静态检查全绿（`check_syntax` 0 error、`ruff` 绿、
`ti_call_arity_scan` 0 mismatch），但**CUDA 上 t=0 打印后挂死**：GPU util 0 %、CSV 停在同一秒、
`uvx py-spy dump` 停在 `Kernel.launch_kernel (taichi\lang\kernel_impl.py:969)` ←
`LBM3DEvolution.step (src\LBM\LBM3D\_evolution.py:198)`（即 `prog.compile_kernel` 里自旋）。
关键对照：**闭域 1 s smoke 腿 `configs/park6_3d_2026-11-01/variants/_smoke_1s.yaml` 同样挂死**
（闭域根本不进 drop 分支）⇒ 挂死来自「给 843 k 格融合内核加 placed 字段」这件事本身，不是 drop 逻辑。
回滚三处 kernel 改动后同一条 smoke 腿 400 步跑完（`t=1.0025`，`LBM finished.`）。

⇒ 出口账必须走**独立诊断 kernel**（R34 允许）或**A/B 差分**，不得动融合内核。本轮采用 A/B 差分；
若后续要逐步账，用独立 kernel 在采样时刻对出口面 cell 的 `Σ_{k: e_k·n>0} g_comp[k]` 求和。

> **勘误（2026-11-14 03:2x，同一晚）**：上面「挂死」的判读**证据不足**。当晚做轴向入口腿
> （`variants/T879_park6_3d_end40_dar1e07_g2sfix_axial40.yaml`，只改 BC 面 ⇒ 新的 `ti.static` 变体）
> 时出现同样症状：t=0 打印后 7 min 无输出、GPU util 0 %，但 `Get-CimInstance Win32_Process` 的
> `UserModeTime` 45 s 内涨 44 s（≈ 单核 98 %）⇒ 那是**冷 JIT**（每个新 kernel 变体单核编译
> 10–20 min），不是死锁。⇒ 上一段的「两条实现都挂死」应改读为「**没有等够编译时间**」；
> 判断标准改为：`py-spy` 停在 `prog.compile_kernel` + 单核 CPU 时间在涨 ⇒ **继续等**（≥25 min），
> 只有 CPU 时间不涨才判挂死。出口账的 per-cell 实现因此**并未被证伪**，只是当时被杀早了。

**同时暴露的结构差（决定「全长生产腿」何时能做）**：ax 参照腿
`configs/park6_ofaligned_2026-10-29/T879_park6.yaml` 带 `pressureEvolution: true` **和** `gasState:`，
而 3D twin `configs/park6_3d_2026-11-01/T879_park6_3d.yaml` 两者都没有（3D 只有 `pyroVolumeProjection:
false`）。加载器对 3D 是**响亮拒绝**的：

```
basic.pressureEvolution is only implemented for the 2D and axisymmetric formats
(the p/rho_g ledger lives in LBM2D/_pressure.py and LBM_ax/_pressure.py); 3D is not wired yet
```

`src/LBM/config/_config_loader.py:1940-1948`。台账本体很小（`src/LBM/LBM2D/_pressure.py` 144 行、
`src/LBM/LBM_ax/_pressure.py` 172 行，入口 `set_gas_state` / `set_pressure_evolution` /
`ab_pressure_ledger_step` / `_pressure_ledger_seed` / `pressure_summary`），移植到 3D 的钩子是
`_ab_macro_scalar_dense` 之后的「用新宏量发布 p / rho_g」一步 + 源项动量权重——但这一步**必须动融合
内核**，而本轮已证明动它有 JIT 挂死风险 ⇒ 移植前先做「加一个空 kernel 变体」的最小回归，确认挂死是
字段数还是 placed 布局引起。

### 7.25.20 轴向穿流只解释 3–7 K：表面温差的账是「封壳」，不是「缺入流」（2026-11-14）

**问题**：ax 参照是 106 mm 管、球在轴上、有轴向穿流（`pressureEvolution` + `gasState`）；六温度战役的
3D twin 是 53 mm 方盒，入口挂在 `down`（y−）而速度写 `[0,0,0.01]` ⇒ 法向分量为 0，域是**闭合炉**
（R91 基线冻结的 85 份配置）。于是「3D 表面比 ax 热 +47…+83 K」有两个候选：缺穿流、封壳。

**判据腿**（T879、1 mm、darcy 1e7、多项式导热簿，与战役腿逐字相同，只换流动 BC）：
`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end20_dar1e07_axial20.yaml`
（`forward` 入口 +z 0.01 LU、`back` 出口 `outlet_pressure`，即**真正的轴向穿流**，与 ax 同向）。
8 000 步 / t=20.0025 s / 9.57 MLUPS / `LBM finished.`，`vmax` 从 0 长到 0.0535（无入流腿同窗口没有
穿流驱动，t=100 s 的 `vmax` 才 0.0349）。

| 场 | t (s) | 无入流（闭炉） | 轴向穿流 | ax_matched | 穿流效应 | 穿流−ax |
|---|---|---|---|---|---|---|
| TS_surface | 5 | 350.21 | 349.93 | — | −0.28 | — |
| TS_surface | 10 | 396.77 | 393.56 | 349.28 | **−3.21** | +44.28 |
| TS_surface | 15 | 436.06 | 430.34 | — | −5.72 | — |
| TS_surface | 20 | 469.31 | 462.03 | 402.90 | **−7.28** | +59.13 |
| TS_center | 10 | 305.02 | 305.03 | 305.00 | +0.01 | +0.03 |
| TS_center | 20 | 305.04 | 305.05 | 305.02 | +0.01 | +0.03 |

**结论**：补上轴向穿流只把表面温度拉低 **3.2 K（10 s）/ 7.3 K（20 s）**，即 +47.5/+66.4 K 的
表面超出里只有 **7–11 %** 是「缺入流」。剩下的主体是**封壳尺度**——§7.11 的等深度 A/B 已经量到：
同一深度 12.5 mm、10 s 时 box53 396.77 K / box106 371.78 K / ax 369.36 K（box106−ax = **+2.4 K**）。
两条读数一致：**几何匹配（box106）+ 网格收敛后 3D 与 ax 在表面带内到 ~2 K**；53 mm 盒只能是趋势尺，
不能当数值对标。球心温度对入流与封壳都不敏感（±0.03 K），与 §7.5 的「中心靠热史解释」一致。

**副产品（规则）**：反向外向入口会 NaN——第一版把入口放 `back`（z+）却留 +z 速度，step 1441 后 `rho`
到 `[-0.002, 1.002]`、step 5491 起 `RHO NaN`。现 `_bc_throughflow.py::inlet_sign_advice` 把它变成
配置期硬 error（AGENTS **R91** 符号腿，门 `tests/misc/test_bc_throughflow.py` 9 腿）。

**副产品（勘误）**：本节上方 §7.25.19 说的「往融合内核加账两条实现都挂死」是**误判**——`py-spy` 停在
`prog.compile_kernel` 且单核 CPU 时间在涨，就是**冷 JIT**（每个新 `ti.static` 变体 10–20 min，本腿实测
~35 min 编译完才开跑）。勘误见本节顶部的横幅与 devlog `e-2026-11-14-04`。

### 7.25.21 最后一项结构性物理差：Sutherland 的 `basis` 让 3D 的 ν 只有 ax 的 0.39–0.54（2026-11-14）

**为什么它还没被算进 §7.25.20 的账**：轴向穿流、封壳、辐射簿、气→固相位都已对齐，剩下的配置差是
`flowProperties.viscosity.basis`。ax 参照写 `basis: dynamic`（OpenFOAM `sutherlandTransport`：`As` 是
**动力粘度** μ [Pa·s]），3D twin 写 `basis: kinematic`（历史约定：`As` 直读成 ν）。两者的多项式相同
（`As=1.67212e-06`、`Ts=170.672`），但 ax 在内核里多一步 `ν = μ/ρ_g`，`ρ_g = p0/(R T)`：

```
src/LBM/LBM_ax/_flow.py:210-214
    nu = As*T**1.5/(T + Ts)
    if ti.static(self.LBM._p_visc_basis_dynamic):
        nu = nu * (self.LBM._gas_R * T / ti.max(self.LBM._gas_p0, EPS))
    return nu * self.LBM.dt / self.LBM.dx ** 2
```

3D 的 `_evolution.py:1830-1838` 只做前半段（并把 `dt/dx²` 折进去），且 `set_viscosity_sutherland` 对
`dynamic=True` 是**响亮拒绝**（`LBM3D/_io.py:118-125`，文案说明 3D 没有 gas-state 簿）。

**量级**（`p0=101325 Pa`、N2 `R=296.803 J/(kg·K)`，脚本见本节末）：

| T (K) | ρ_g (kg/m³) | ν_ax (m²/s) | ν_3D (m²/s) | ν_3D/ν_ax |
|---|---|---|---|---|
| 633 | 0.5393 | 6.1440e-05 | 3.3136e-05 | **0.539** |
| 688 | 0.4962 | 7.0821e-05 | 3.5142e-05 | 0.496 |
| 736 | 0.4638 | 7.9390e-05 | 3.6824e-05 | 0.464 |
| 783 | 0.4360 | 8.8110e-05 | 3.8416e-05 | 0.436 |
| 831 | 0.4108 | 9.7341e-05 | 3.9989e-05 | 0.411 |
| 879 | 0.3884 | 1.0689e-04 | 4.1514e-05 | **0.388** |

⇒ 3D 的 Re/Ra 是 ax 的 **1.9–2.6 倍**。这是一条**真实**的物理差（不是测量差），但**不是**表面温度
+44 K 的主体——那个已经由 §7.25.20 归到封壳。

**两条候选修法**（都还没做，按顺序）：

1. **主机侧显式换算（便宜、近似）**：给 3D 加 `flowProperties.gasState`，把 `As` 按
   `As_eff = As/ρ_g(T_ref)` 折成运动粘度。误差在带内是单边的：`T_ref=879 K` 时 879 K 处 1.000×、
   633 K 处 1.389×（+39 %）；`T_ref=305 K` 时整带 0.35–0.48×（更差）。**要在配置里写明这是近似**，
   不得当 parity。
2. **逐格 ρ_g(T)（真 parity，需动融合内核）**：3D 的 `viscosity()` 返回的是 LU 制 μ，
   `kinetic_viscosity()` 只在 COMPRESSIBLE 下除以**格子** ρ（≈1），所以真 parity 必须在内核里加
   `if ti.static(self._p_visc_basis_dynamic): μ *= R·T/p0`，并同时决定多孔阻力 `β = ε·ν·coefDarcy`
   走的是不是同一个 ν（R27 单通道）——这会牵动 `tests/axisym/test_ax_cr_operator_identity.py` 一类
   门，属跨格式算术（R13），要三格式一起裁定。

**下一步（§8.3 第 4 项）**：先做 1 拿一条 20 s 腿的 ΔTS 量级；若 ΔTS > 3 K 再做 2。

**复现**：`_tmp/nu_basis_gap.py`（当轮脚本，读数已抄进上表）。

## 8. 结论与限制

### 8.1 结论（六温度：50 s 臂 §7 + 150 s 趋势臂 §7.3–§7.5，十二腿全部 rc=0、`NANCHECK` 计数 0）

1. **同参数下 3D 与 ax 的可比性被两条 ax 专属通道卡住**：`darcy=6e10` 与 `basic.pressureEvolution`
   （给体积源一个出口）。3D 两条都没有，且 `pyroVolumeProjection` 在多孔介质下响亮拒绝（§3/§4.5）。
2. **对「原战役」（6e10 + pressureEvolution）**：50 s 末端质量损失 3D 全温度 ≈ 0（879 K 仅 0.017 %），
   ax 为 0.02 %→13.58 %，ΔX = −0.02…−13.56 pp；中心温度差只有 −0.8…−1.6 K（3D 略低），
   表面温度差 −188…−208 K（3D 明显低）。**这个差不是网格/几何造成的**：把 ax 自己的 `darcy` 降到 1e7，
   它的表面温度也从 762 K 掉到 515 K（§7.1），转化掉到 0.009 %。
3. **对「阻力匹配 ax」（darcy=1e7）**：50 s 末端双方质量损失都 ≈0（<0.02 %，量级 1e-5…1e-2 %），
   即两边都还在**起燃前预热段**；中心温度 3D 高 +6.3…+8.3 K，表面温度 3D 高 +15…+40 K，且随炉温增大。
   方向与「13.8 mm 紧凑方盒 vs 40.3 mm 管状间隙」一致；§7.2 的 106 mm 方盒敏感腿把封壳放大到 ax 尺度后，
   @10 s 的表面温度偏差由 +30.3 K 收到 +18.1 K（消掉约 41 %），剩余部分是盒 vs 圆柱形状、采样点深浅与
   辐射带记账差。**（2026-11-05 补：等深度 + 几何匹配的分解见 §7.14——封壳只占 ~20 %，辐射项占 ~25 K；
   本句的 41 % 用的是固定 z 采样，含深度错位。）**
4. **因此本次对比的正确读法是两栏**：与「原战役」的差 = 模型能力差（缺体积/压力通道），与「阻力匹配 ax」
   的差 = 几何/网格差（封壳尺度主导）。50 s 窗口两者都未进入显著转化区，所以该窗口比的是**升温史**，
   不能用来宣称热解转化率一致；要和原战役的 t50≈120 s、X@200 s≈76 % 比，必须先补 §3 的通道。
5. **150 s 延长窗口（多项式导热臂，T879 + T831）把"趋势"这一栏判出来了**（§7.3/§7.4）：与间隙匹配 ax 比，
   T879 的三条序列（`TS_surface` / `TS_center` / `X`）**全部 `trend agrees`**（rel_rmse 0.180 / 0.157 / 0.214，
   斜率比 1.197 / 1.321 / 1.565）；T831 的表面/中心两条 agree（rel_rmse 0.134 / 0.167，斜率比 1.015 / 1.359），
   转化序列斜率比 2.23 越阈值。幅度仍未对齐（@150 s 表面 +58…+123 K、中心 +23…+51 K、转化 +4.7…+10.9 pp）。
   总固相能量独立判据（§7.4）给出 `3D/ax` 相对增量比均值 0.980 ⇒ 能量沉积总量一致，差在分布。
   ⇒ 当前可交付的结论是"**3D 能跑完有意义窗口（150 s、60 000 步、rc=0、无 NaN），且与 ax 同趋势**"，
   而**不是**"数值已对齐"。
6. **六温度 × 150 s 已补齐（§7.5，2026-11-03 10:35）**：六腿 `rc=0`（wall 5451.8–5829.8 s，60 000 步，
   `NANCHECK` 0）。表面/中心温度在**六温全部** `trend agrees`（表面 rel_rmse 0.134–0.180、斜率比
   1.015–1.197；中心 0.130–0.168 / 1.292–1.370）。转化差随炉温降低单调放大（1.32× → 6.8×），
   等温归因把 736–879 K 的转化差全部塌缩到中心温度（ratio 0.30–0.36），等效炉温 `dT_eff` = **+29.6 K**
   （783/831 两个两端转化 >1 % 的温度）。⇒ "3D 与 ax 同趋势、差的是热史（约 +30 K 等效炉温）"这一定性
   在六个温度上闭环，数值仍未对齐（表面 +24.6…+58.4 K）。**注意（§7.12）**：X 比值（1.32×–6.8×）不是定量判据——
   参照侧 1.0→0.5 mm 加密单独就把 60 s 的 `X` 从 0.167 % 降到 0.0088 %（19×）、150 s 从 30.60 % 降到 18.83 %（1.63×），
   60 s 处这 19 倍完全由 −47.9 K 的壳层温差
   经 Arrhenius 解释（`exp(Ea/R·Δ(1/T)) = 18.66` vs 观测 18.98）；定量比 `X` 必须两侧都 ≤0.5 mm 收敛，
   而 3D 0.5 mm 在此 8 GB 卡上 OOM，故交付判据只用温度趋势、球心温度与总固相能量。
7. **等深度 + 网格收敛后，表面差回到同一离散带内（§7.10（六）勘误、§7.11）**：`int(round(z/dx))` 让固定采样 z
   跨网格落在不同物理深度，此前 §7.2/§7.8 的表面残差含这一测量误差。按单元中心等深度重测（T879，均为 1 mm、
   `darcy=1e7`、多项式导热簿）：11.5 mm 深、10 s 时 3D 53 mm 方盒比 ax 高 **+31.7 K**；把封壳换成与 ax 同尺度的
   106 mm 方盒后，**最外表面格（12.5 mm）只剩 +2.4 K**，内侧两格 +10.9…+14.8 K。三点网格外推
   （2.0/1.0/0.6625 mm）收敛到 ax 的 **±10 K 带内**（9 s 时 +1.4 K），而 ax 参考自身 1.0↔0.5 mm 已收敛（≤1.8 K）。
   ⇒ **"3D 更热"主要是 1 mm 网格在壳层内的离散误差 + 封壳尺度，不是热/化学记账缺陷**；数值对齐的可达条件写死为
   "106 mm 方盒 + ≤0.66 mm 网格"，代价约 7.7 h/腿（§8.2），且需无 CPU 争用的机器（本轮实测 0.6625 mm 60 s 腿
   在 5 个外来 python 进程争用时退化到 ~16 min/仿真秒 ⇒ 60 s 需 ~16 h，故该腿未跑完）。

   **（2026-11-05 勘误，§7.14）** 本条第 7 行的「最外表面格只剩 +2.4 K」用的是 `nx=27` 窄管 ax 腿，
   与 box106 几何不匹配；几何匹配（`nx=54` 宽管）后等深度 12.5 mm 的差是 **+22.5 K**。辐射关断对照
   把这条残差归到**辐射项**（同探针 rad off +2.41 K vs rad on +27.41 K），封壳只占 ~20 %、沉积簿记
   只占 ~5 K，所以「主要是离散 + 封壳」应改成「辐射项（沉积集中度 + 容量簿记）+ 网格」，见 §7.14。

   **（2026-11-14 更新，§7.25.30）** 几何匹配这一对（box106 ↔ `nx=54` 宽管，同点采样）从 10 s 推到
   32 s 后是 **+16.9 → +52.9 K 单调增长**（球心全程 ≤0.02 K）⇒ 封壳匹配只把 5 s 的差从 +27 K 收到
   +17 K，不改变「随时间累积」的形状（「+2.4 K」是几何错配对子，勘误见 §7.8/§7.11）。
   该表的 `TF_surface` 列是真气隙读数（探针在球顶上方 0.2 mm），10 s 差 **+71.5 K**、20 s 后饱和在
   ~+110 K ⇒ 气-固耦合/气相簿记是主要嫌疑（§7.25.30 第 3 条）。

### 8.2 限制（随结果一起读，均有退役条件）

- **模型残差**（§3）：3D 无 `gasState`/`pressureEvolution`/`capacityDensity`/`openZScalarBC`/`eucken`；
  粘性只能 `basis: kinematic`；`pyroMassSource*` 在 3D 是 warning-only no-op。退役条件：对应能力在 3D 落地。
- **阻力通道**（§4.5）：3D 用 `darcy=1e7`（稳定包络）；`6e10` 在 3D 于 ~38 s 因体积源无出口出现负密度。
  退役条件：3D 的 `pressureEvolution` 等价物或 `pyroVolumeProjection` 的多孔臂落地。
- **封壳尺度**（§7.2、§7.11，**§7.14 修正**）：战役网格是 53 mm 方盒，ax 参照是 106 mm 管。**几何匹配**的等深度
  10 s 对照（box106 1 mm vs ax 宽管 1 mm）给出 +22.5 K（12.5 mm）/ +25.0 K（11.5 mm）/ +14.8 K（10.5 mm），
  封壳只解释 ~20 %（§7.14 第 1 条）；残差主体是辐射项（辐射关断时同探针仅 +2.41 K）。本次只做单温 10 s 敏感性腿，
  未重跑六温度宽盒战役。退役条件：以 106 mm 方盒重跑六温度（每腿 ~3.4 M cells，实测 ~1.8 steps/s ⇒ 50 s 一腿约 7.7 h）。
- **窗口**（§5）：全长六腿 = 2.16 M steps，按实测 10 steps/s ≈ 60 h ⇒ 不可行。先用 50 s 公共窗口
  （六温，§7），再把全部六温补到 **150 s**（§7.3–§7.5，每腿 60 000 步、wall 1.5–1.6 h）；原战役的全时长
  （800–1500 s）仍未跑，**不能**用 150 s 曲线代替其 t50 / X@200 s。
- **辐射带记账**（§4 缺陷④）：3D 需要 `bandVolumeWeighting: solid`（否则 PLIC 薄片 `1/f` 放大到 1.26e5 K/步）；
  ax 用 cell 权重但薄片 f≥0.019 从未触发。两个格式的带记账不等价，退役条件见 CHANGELOG。
- **最外单层**（§7.16）：点探针落格心，2 mm 网格最深格心只在表面下 1.7 mm（下一格心已在球外），
  所以 2 mm 臂不能参与表面层判据；0.6625 mm（12.644 mm、占用 0.519）与 ax 0.25 mm（12.625 mm、占用 0.833）
  是唯一一对匹配的最外格。ax 参照侧在表面带只收敛到 ±3 K（0.5→0.25 mm 变 +2.0…+2.6 K），3D 侧对应腿
  （`T879_park6_3d_dx0p66mm_depth_outer.yaml`）因 GPU 争用未跑。退役条件：该腿跑完并把这一对读数写进
  §7.16（判据强度按参照侧 ±3 K 记）。
- **气相热容簿记**（§7.17）：ax 默认 `fluidCapacityVolumetric: true`（乘 `eps`）+ `capacityDensity: physical`
  （乘 `_rho_phys`），2D/3D 的 `volumetric_heat_capacity_fluid` 是 `cp·ρ_lattice`（两者都没有，且
  `capacityDensity` 在 2D/3D 是被拒绝的 ax-only 键）。ax 侧 A/B 给出表面带 +1.9…+7.3 K、中层带 ≤3.7 K
  的杠杆 ⇒ 表面残差里有约 1/4 可能是簿记而不是物理。退役条件：2D/3D 支持 eps/`rho_phys` 热容簿记并把
  六温度战役按同簿记重跑。
- **质量台账采样面**（§7.22）：3D 的 `outlet_flux`/`inlet_flux` 若省 `face`，缺省 `x+`/`x-` 落在 `wall` 面上，
  出流通道恒 0（归档 T879 150 s 臂由此读出 36.8 % 的「质量缺失」）。已补 `face: y+` 并由门
  `tests/misc/test_flux_sampler_face.py` 守着。更深一层：twin 的入口/出口挂在 `down`/`up`＝y 法向面，管轴却是 z，
  物理上是横流炉。退役条件：入口/出口改挂 `forward`/`back` 并重跑（会替换现役归档，需先记口径差别）。
- **转化率 `X` 的定量性**（§7.12）：`X` 在起燃段对壳层温度指数敏感（`Ea/R ≈ 17 800 K`），参照侧单独加密
  （ax 1.0→0.5 mm）就把 60 s 的 `X` 降低 19 倍、150 s 的 `X` 降低 1.63 倍（30.60 %→18.83 %）。因此本报告
  **不把跨格式/跨网格 `X` 比值当定量判据**；定量条件 = 两侧壳层温度都收敛（≤0.5 mm），3D 0.5 mm 在 8 GB 卡上
  OOM（§7.10），退役条件：更大显存机器或 3D 网格自适应/子网格落地后，两侧 ≤0.5 mm 复跑并给出 `X` 的收敛区间。

### 8.3 下一步：还没结的六件事（2026-11-14）

> 注：以下 `### 7.25.22`–`### 7.25.32` 各节是写完 §8 之后继续追加的证据，物理上属于 §7。读 §8 时
> 把这一节当作索引，按编号去查就行（不改编号，是因为正文有很多 `§7.25.x` 的交叉引用）。

按「便宜 → 贵」排，每条都写了判据与退役条件。

1. **879 K 的 +123 K 到底是谁**（§7.25.24/§7.25.26/§7.25.29/§7.25.31）。
   已排除：参照侧粗格（ax 1→0.5 mm 更冷 12 K）、封壳几何（同 53 mm 时是 +32…+42 K 平台）、
   浓缩度单因（831 K 已 4.9 倍却只 +41.8 K）、Sutherland basis（2.57× ν 只值 −1.5 K）、
   轴向穿流（−0.3…−7.3 K）。已量到：开盒 31.5 s 时闭盒占表面超出的 **30 %**。
   **判据已预注册**（§7.25.26）：开盒 150 s 的表面温度 **<700 K ⇒ 闭盒是主因；730–770 K ⇒ 部分；
   >780 K ⇒ 证伪**。判决腿 `variants/T879_park6_3d_end150_dar1e07_axial150_gas_capd_chunked.yaml`
   正在分块跑（见第 4 条的工具），读数一到就落这一条。
2. **六温度 parity 集**（§7.25.28）。`build_park6_3d.py --parity` 已产出六份（gasState +
   pressureEvolution + capacityDensity + 轴向穿流），全部 `-k PASSED`，且生成器把
   `checkpoint.interval` 写成 25 物理秒 ⇒ 可续跑。清单 `scripts/experiments/park6_parity_campaign.txt`
   + 驱动 `run_chunked_campaign.ps1` 已备。**这是「同口径」六温对比的唯一来源**：现役六温度表
   （§7.25.24）用的是旧口径孪生胎。
3. **`X` 的定量性**（§7.12/§8.2）。`X` 对壳层温度指数敏感（`Ea/R ≈ 17 800 K`），参照侧 1→0.5 mm
   就把 60 s 的 `X` 降 19 倍 ⇒ 定量条件 = 两侧壳层温度都收敛（≤0.5 mm）。3D 0.5 mm 约 12 M 格，
   8 GB 卡 OOM。退役条件：更大显存，或 3D 子网格/自适应落地。
4. **全长生产腿（500 s / 温度）**（§7.25.32）。原先的拦路虎是「一口气跑不完」：这台机满负载 ~30 min
   就到 83 °C（R92）。现在两件事都就位——**checkpoint 能续跑**（`c84ec871`，门
   `tests/core/test_restart_continuity_3d.py` 钉住「分块与连跑同一条轨迹」，容差 2e-5、实测 ~1e-7）
   与**分块守夜**（`scripts/experiments/run_chunked_leg.ps1`：等降到 58 °C 再 `--restart auto`，
   没落成 checkpoint 就点名退出）。剩余成本是机时（150 s ≈ 100 min，500 s ≈ 5.5 h / 温度）。
   注意 `checkpoint.interval` 必须**小于一块的物理时长**（8 s 而不是 25 s），否则每块都在落盘前被杀。
5. **气相热容簿记**（§7.25.25）。ax 同时有 `capacityDensity: physical`（体积热容乘 ρ_g）与
   `pyroMassSourceEnthalpy: true`（新生气体带显热）；3D 现在两者都有载体（`capacityDensity` 已接、
   `_pyro_mass_enthalpy` 在 `common/_reaction_base.py` 里默认 OFF）。ax 侧量到的杠杆 ≤7 K（§7.17），
   3D 侧还没做 A/B。判据：与 gasState A/B 同样口径（>3 K 才进主线）。
6. **出口通量的分布级口径**（§7.25.19）。物种从 `outlet_pressure` 面离开域时是**越界 population 被删**，
   而 `outlet_flux` 采样器用 cell-centre `v·S` 估，比真实删除低 ~600×。现在的台账用「开域 vs 闭域
   同窗 A/B 差分」闭合（tar：+24.5 % 走出口、0.12 % 是数值地板）。要实测而不是差分，需要一个
   按 `Σ_{k: e_k·n>0} g_comp[k]` 求和的分布级采样器——**不能**塞进 843k 格的融合步（两次尝试都被
   冷 JIT 误判成挂死，§7.25.19 有 py-spy 证据），只能走独立诊断 kernel（R34）。


### 7.25.22 Sutherland `basis` 的近似 parity 只值 −1.5 K：不是表面残差的主项（2026-11-14）

§7.25.21 量出了口径差（3D 的 ν 只有 ax 的 0.39–0.54），但「口径差大」不等于「读数差大」。本节用一条
**只改一个数**的腿把它钉成温度：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end20_dar1e07_axial20_nu879.yaml`
是轴向基线（`..._axial20.yaml`）的逐字复制，唯一差异是 `flowProperties.viscosity.As`
`1.67212e-06 → 4.30520e-06`（= `As/ρ_g(879 K)`，`ρ_g = P0/(R_mix T) = 0.388395 kg/m³`），即把 3D 的
kinematic 读法在 879 K 这一点上对到 ax 的 dynamic 读法。`-k` **PASSED（无 error/warning）**，
preflight **PASS**。

同一 8000 步、`t = 20.0025 s`、9.87 MLUPS、`LBM finished.`：

| 量 [K] | 5 s | 10 s | 15 s | 20 s |
|---|---|---|---|---|
| `TS_surface` 基线（`As` = 1.67212e-06） | 349.93 | 393.56 | 430.34 | 462.03 |
| `TS_surface` ν-parity（`As` = 4.30520e-06） | 350.09 | 392.71 | 429.06 | 460.55 |
| **Δ（parity − 基线）** | **+0.16** | **−0.85** | **−1.28** | **−1.48** |
| `TF_surface` Δ | −6.10 | −2.75 | −3.96 | −3.79 |
| `TS_center` Δ | +0.002 | +0.002 | +0.001 | +0.001 |

**判读**：把 ν 提高 **2.57×** 只把表面温度拉低 **1.5 K**（20 s），而同期 3D−ax 的表面差是 **+59 K**
（§7.25.20 同窗口）⇒ Sutherland `basis` 差只占 **2.5 %**，远低于 §8.3 定的 3 K 判据。因此
**不为它改逐格 `ρ_g(T)` 的融合内核**（那要三格式一起裁定 R13/R27 与多孔阻力的 ν 口径），只把它登记成
「已知的 ~1.5 K 量级偏差」。`TS_center` 不动（球内固相，与 ν 无关）是活性腿的证据；`TF_surface` 的
−2.8…−6.1 K 说明气体侧更敏感，但仍在 ±7 K 的气相热容簿记带内（§7.17）。

复现：`python scripts/experiments/compare_nu_basis_leg.py`（缺 CSV 或两腿全同 ⇒ `NO TEETH` exit 2）。

### 7.25.23 3D 接上 `gasState` / p–ρ_g 台账：气体注入按 ρ_g(T) 折算（2026-11-14）

**缺陷**：`src/LBM/common/_reaction_base.py` 把反应产生的物理气体质量 `total_gas_source`（kg/m³）**直接**
写进格子密度（`self.LBM.drho[i] = total_gas_source`）。ax 不这样做——`src/LBM/LBM_ax/_flow.py:46-66`
的 `pyro_lattice_increment` 在声明 `gasState` 时除以 `ρ_g = P0/(R·T)`。879 K 时
`ρ_g = 101325/(296.803·879) = 0.388395 kg/m³`，于是**同一份 `drho_phys` 在 3D 里代表 2.58 倍的气体体积**。
3D 之前连 `set_gas_state` 都没有：加载器在 `_config_loader.py` 点名拒绝 `gasState`
（"solver has no set_gas_state"）与 `basic.pressureEvolution`（"3D is not wired yet"）。

**移植**（commit `a1d6ea3b`，9 files +785/−6）：

- 新增 `src/LBM/LBM3D/_pressure.py`（`PressureLedger3D`）：`set_gas_state(p0, r_specific, t_ref)`、
  `set_pressure_evolution(enabled, source_momentum)`（AB-only、需 gasState + temperature）、
  `@ti.func _rho_phys(i)`、`@ti.func pyro_lattice_increment(i, drho_phys)`，以及
  `ab_pressure_evolution_step()` / `_pressure_evolution_seed()` **两个独立 kernel**（R34：不动 843k 格的
  融合步），插进 `LBM3DSolver` 的 MRO。
- `common/_reaction_base.py` 的气体源项统一走 `pyro_lattice_increment(i, total_gas_source)`：**声明
  gasState 时**除以逐格 `ρ_g(T)`，**否则恒等** ⇒ 归档的 2D/3D 腿逐位不变。
- 2D 补同一道算术（`LBM2D/_pressure.py` 的 `_rho_phys` / `pyro_lattice_increment`），满足 R13
  「三格式同角色同算术」。
- 门 `tests/core/test_pressure_ledger_3d.py`（4 腿，快道 225 s）：能力探针 / 无 gasState 拒绝武装 /
  `p_abs` 与 `rho_g` 对上 f64 主机镜像（相对误差 <1e-4，实测 ~2e-7）/ 未武装时 no-op。

**已验的第一件事（活性腿的反面）**：20 s 轴向对子
（`variants/T879_park6_3d_end20_dar1e07_axial20.yaml` vs `..._axial20_gas.yaml`，唯一差异是后者加了
`gasState` + `pressureEvolution: true`）在 `TS_surface` / `TS_center` / `TF_surface` / 五个物种存量上
**逐位相同**（Δ ≤ 1e-4 K，见下表）。这不是「移植无效」，而是 **20 s 窗口里还没有反应**（§7.25.17 量过
点燃在 ~22.5 s）——`drho` 恒为 0，折算因子自然不起作用；同时它也证明台账**没有**任何意外的回流
（没有压力反馈进流场）。按 R70，这条腿是「无梯度点」，不能用来判 parity 的价值。

| 量 | 5 s | 10 s | 15 s | 20 s |
|---|---|---|---|---|
| `TS_surface` 无 gasState | 349.9267 | 393.5599 | 430.3417 | 462.0274 |
| `TS_surface` 有 gasState | 349.9267 | 393.5599 | 430.3417 | 462.0274 |
| Δ | 0.0000 | 0.0000 | 0.0000 | −0.0001 |

**40 s 对子（已跑完）**：`variants/T879_park6_3d_end40_dar1e07_axial40_base.yaml` 与
`..._axial40_gas.yaml`（逐字复制，只差 `gasState` + `pressureEvolution: true`，`endTime 40`，16 000 步 /
`LBM finished.` / 10.08 与 9.91 MLUPS）：

| 量 | 25 s | 30 s | 35 s | 40 s |
|---|---|---|---|---|
| `TS_surface` 基线 [K] | 489.8772 | 514.7013 | 537.0311 | 557.2183 |
| `TS_surface` gasState [K] | 489.8772 | 514.6966 | 537.0012 | 557.1003 |
| **Δ `TS_surface` [K]** | **+0.0001** | **−0.0046** | **−0.0299** | **−0.1181** |
| Δ `TF_surface` [K] | −0.0043 | −0.0460 | −0.1990 | −0.6204 |
| Δ `TS_center` [K] | +0.0000 | +0.0000 | −0.0002 | −0.0003 |

**判读**：Δ 在 25 s 点火后**单调长大**（0 → −0.12 K）⇒ 折算因子确实接进了反应源项（R70 的活性证据：
两腿不是逐位相同，且差值随转化推进而增长）。但 40 s 窗口里产量太小：wood 存量 40 s 内变化
< 1e-4 kg（占 5.4e-3 kg 库存的 < 2 %），注入的气体体积对 `rho` 的扰动可忽略 ⇒ 表面只动 −0.12 K，
**远低于 §8.3 的 3 K 门**，也解释不了 3D−ax 的 +44…+59 K。

**80 s 对子（已跑完，判决腿）**：`variants/T879_park6_3d_end80_dar1e07_axial80_{base,gas}.yaml`
（逐字复制，只差 `gasState` + `pressureEvolution: true`，`endTime 80`，32 000 步 / `LBM finished.` /
9.91 与 9.92 MLUPS / `tmax` 884.78 与 885.24 K）：

| 量 | 45 s | 55 s | 65 s | 75 s | 80 s |
|---|---|---|---|---|---|
| `TS_surface` 基线 [K] | 575.4371 | 605.9444 | 627.9330 | 642.2887 | 647.5885 |
| `TS_surface` gasState [K] | 575.0882 | 604.2245 | 623.4469 | 634.7513 | 638.6813 |
| **Δ `TS_surface` [K]** | **−0.35** | **−1.72** | **−4.49** | **−7.54** | **−8.91** |
| Δ `TF_surface` [K] | −1.54 | −5.35 | −9.99 | −12.98 | −14.04 |
| Δ `TS_center` [K] | −0.0007 | −0.0039 | −0.0288 | −0.1572 | −0.3073 |

**判决（> 3 K 门）**：折算因子在 80 s 窗口里把表面拉低 **−8.9 K**、气相面拉低 **−14.0 K**，
是 §8.3 门槛的 **3 倍**，并且方向朝着 ax（ax 更冷）⇒ **这处结构差是真实且随时间放大的**：
从 40 s 的 −0.12 K 到 80 s 的 −8.9 K（同期 wood 转化从 <2 % 涨到 ~11 %），说明它的量级由
「已生成的气体质量」驱动，而六温度战役（无 `gasState`）在长窗口里**系统性偏热**。

**与 ax 的关系（同窗口只有 40 s 可比）**：40 s 时 3D 基线 557.22 K vs 几何匹配的 ax
（`raw_sampling/ax_matched_1e7`，`nx=54`，与 53 mm 盒同宽）482.85 K ⇒ **+74.4 K**；gasState 只把
它改成 +74.3 K（−0.12 K，占 0.2 %）。**80 s 没有几何匹配的 ax 读数**（`ax_matched_1e7` 只跑到 50 s，
能到 150 s 的 `ax_narrow_1e7_150s` 是 `nx=27` 的窄管）⇒ 本轮只报 A/B，不报 80 s 的 3D−ax。
下一步若要闭环，需把 ax 的 `nx=54` 腿延长到 80 s（CPU，可接受）或把 3D 的 53 mm 盒推到 150 s。

复现：`python scripts/experiments/compare_gas_state_leg.py`（缺 CSV 或两腿逐位相同 ⇒ `NO TEETH` exit 2）；
80 s 对子加 `--base runs/park6_3d_2026-11-01_axial80_base/park6_T879_3d/T879 --gas
runs/park6_3d_2026-11-01_axial80_gas/park6_T879_3d/T879 --times 45 55 65 75 80`。

### 7.25.24 把「几何匹配」这件事做对：53 mm 盒该配 26.5 mm 半径的 ax，不是 106 mm 管

**问题**：原战役的 ax 参照是 `configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml`，其
`spaceControl.geometry = [0.053, 0.3]` ⇒ **径向 53 mm（直径 106 mm）**；而 3D twin 是 53 mm 盒
（球面到最近壁 13.8 mm）。也就是说，六温度战役一直在拿「13.8 mm 间隙的盒子」比「40.3 mm 间隙的管子」，
**封壳口径差 4 倍半径**——这正是 twin manifest 里「only geometry differs」那一条的后果，不是缺陷。

**几何真正匹配的 ax 腿已经存在**：`configs/park6_ax_dar1e7_2026-11-02/T{T}_park6_dar1e7_e150_narrow.yaml`
（`geometry: [0.0265, 0.3]` ⇒ 直径 53 mm，球面到壁 13.8 mm，`darcy 1e7`，跑到 150 s），
归档在 `raw_sampling/ax_narrow_1e7_150s/`。**同窗口、同封壳、同多孔系数、同化学**的对照表：

| T [K] | `TS_surf` 3D | `TS_surf` ax | Δ | `TS_center` 3D | `TS_center` ax | Δ | X 3D [%] | X ax [%] | X 比 |
|---|---|---|---|---|---|---|---|---|---|
| 633 | 510.14 | 476.48 | **+33.66** | 406.93 | 384.59 | +22.34 | 0.001 | 0.001 | 1.34 |
| 688 | 563.14 | 523.08 | **+40.05** | 438.43 | 406.68 | +31.75 | 0.306 | 0.070 | 4.36 |
| 736 | 607.80 | 567.22 | **+40.59** | 469.87 | 428.57 | +41.30 | 2.879 | 0.696 | 4.14 |
| 783 | 639.67 | 607.63 | **+32.04** | 501.78 | 452.38 | +49.40 | 12.614 | 4.486 | 2.81 |
| 831 | 677.41 | 635.60 | **+41.81** | 529.36 | 478.10 | +51.26 | 30.803 | 17.143 | 1.80 |
| 879 | 785.20 | 661.72 | **+123.49** | 550.89 | 502.89 | +48.00 | 50.957 | 39.079 | 1.30 |

复现：`python scripts/experiments/compare_park6_box53_vs_axnarrow.py`（缺 CSV ⇒ `NO TEETH` exit 2）。

**判读（三条，都要写清楚）**：

1. **趋势仍然一致**：六温度的 Δ 全为正（3D 更热），且随炉温单调增大到 831 K 之前是**平台**
   （+32…+42 K），X 也同向偏大 ⇒ 这是**系统偏置**而不是随机差异，趋势判据（§7.5）不受影响。
2. **值不一致**：+32…+42 K 的表面偏置在 700 K 量级上是 5–6 %，**超出 §7.16 的 ±3 K 参照带**，
   但**比「对 106 mm 管」的口径更容易解释**——因为现在只剩「3D 与 ax 的模型/离散差」，
   没有封壳几何差混在里面。
3. **879 K 是异常点**（+123.5 K，而其余五个 +32…+42 K）：同温度下 3D 的 X 是 51.0 % vs ax 39.1 %，
   且 3D 表面 785 K 已接近炉温 879 K ⇒ 存在正反馈（更热 → 更快 → 更热）。**候选机制按已有量化排序**：
   缺 `gasState`（§7.25.23：40 s −0.12 K / 80 s −8.9 K，150 s 未量）；辐射沉积剖面
   （§4 缺陷⑦：3D 87.4 % 在 1.25 mm 内 vs ax 1 mm 解析 65.2 %、ax 0.5 mm 78.7 % ⇒ 3D 表面更集中）；
  轴向穿流（§7.25.20：20 s 值 3–7 K）。**这三项加起来仍不足 123 K** ⇒ 879 K 的爆炸需要单独一轮
  归因（下一条腿：把 3D 的 879 K 跑到 200 s 看是否饱和，或把 ax 的 `nx=27` 腿用 `gasState` 关掉重跑）。

**注**：`ax_matched_1e7`（`nx=54`，即 106 mm 管）与 `box106`（106 mm 盒）才是另一对匹配；
`§7.11` 的「box106−ax = +2.4 K @10 s」用的就是那一对，与本节不冲突。

### 7.25.25 气相体积热容的密度簿：3D 现在也能说 `capacityDensity: physical`

**是什么**：`thermalPropertiesFluid.capacityDensity` 决定 `fluid_capacity` 用哪个密度乘 cp——
`lattice`（默认，归档口径）= `cp_f * rho_lattice`；`physical` = `cp_f * _rho_phys`，即气体的**真实
质量密度** `rho_lattice * P0/(R T)`。879 K、1 atm 的 N2 是 0.3884 kg/m³ ⇒ 同一条 cp 下 `physical`
的体积热容是 `lattice` 的 **0.3884 倍**（736 K 是 0.4636 倍）。

**为什么要改**：ax 的战役配置（`configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml`、
`configs/park6_ax_dar1e7_2026-11-02/*`）全都写着 `capacityDensity: physical`，而 3D twin 根本
无法表达这个键——加载器在 `_config_loader.py` 里点名拒绝（"LBM_ax knob … 2D/3D have no `_rho_phys`"）。
于是同一份配置语义在两边对应不同的气体热容，差 2.58 倍。这是**结构差**，不是数值细节。

**改了什么**（三格式同一道算术，R13）：

1. `LBM3D/_core.py`、`LBM2D/_core.py` 声明 `_fluid_capacity_density_physical = False`（默认 OFF，
   归档腿逐位不变）；
2. `common/_thermal_base.py::volumetric_heat_capacity_fluid` 加 `ti.static` 分支：ON 时读
   `_rho_phys(i)`（唯一真实密度入口），OFF 时保持 `rho_lattice`；
3. `_config_loader.py` 的拒绝文案改成「该 solver 没有 `_rho_phys`」并指路三个 `_pressure.py`——
   3D/2D 在 §7.25.23 之后都有了 `_rho_phys`，因此这个键现在**在三种格式上都合法**；
4. 门 `tests/core/test_pressure_ledger_3d.py::test_capacity_density_physical_reads_rho_g` 钉住
   「默认 OFF」+「helper 真的读了标志」（否则键会被接受却静默无效，R16 的禁止项）；
   `test_capacity_density_flag_is_consumed_not_just_declared` 扫源码钉住两个基类都声明了标志。

**量级预期（不要高估）**：多孔介质里体积热容的主体是固相（`rhos·cp_s ≈ 680 kJ/(m³·K)`），气体只有
`cp_g·rho_g ≈ 0.43 kJ/(m³·K)`，即 **0.06 %** ⇒ 这一项主要影响**气相的瞬时温升**（LTNE 交换项、
气体反应热的分母），不改变固相热惯性。ax 侧的对照量级见 §7.17（≤7 K）。

**腿**：`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end150_dar1e07_axial150_gas_capd.yaml`
（轴向穿流 + `gasState` + `pressureEvolution` + `capacityDensity: physical`，150 s，60 000 步），
用来回答 §7.25.24 的 879 K 异常点：这一条腿的配置语义与
`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_narrow.yaml` 逐项对齐，是截至目前
**最像 ax 的 3D 配置**。

### 7.25.26 879 K 的 +123 K：参照侧已收敛，剩下的候选是「闭合盒」

§7.25.24 把封壳几何对正之后，633–831 K 落在 +32…+42 K 的平台，879 K 却跳到 +123.5 K，而且
3D 的表面温度还在加速（100/125/150 s = 670.7/717.9/785.2 K）。这一节先把「参照侧没收敛」这条
可能性关掉，再把「闭合盒」这条候选量化成可判伪的预测。

**① 参照侧收敛（同一 `[0.0265, 0.3]` 窄管几何、同一采样点、同一 `capacityDensity: physical`）**

| ax 腿 | DX | TS_surface @25/50/100/150 s |
|---|---|---|
| `park6_ax_2026-11-02_dar1e7_e150_narrow`（`ax_narrow_1e7_150s`） | 1.0 mm | —/536.3/629.9/**661.7** |
| `park6_ax_2026-11-02_dar1e7_dx0p5mm_e150` | 0.5 mm | 415.2/490.7/598.1/**649.7** |

1.0 → 0.5 mm 只把表面拉低 12 K（不是拉高），中心同向 ⇒ **ax 的 879 K 参照在 1 mm 上已经收敛**，
+123 K 不是「参照粗格偏冷」造成的（§7.26 的 ±3 K 参照带在这里仍然成立）。辐射簿的外层份额
在 1 mm 上偏低（65.2 % vs 解析 86.75 %，§7.17）这件事，在本窗口的表现远小于 12 K 量级。

**② 闭合盒把气体浓缩了多少（`scripts/experiments/park6_closed_box_gas_bound.py`）**

3D 战役腿是**闭炉**（入口 `down` 法向零速、无出口，R91 基线冻结）且 `pyroVolumeProjection: false`
⇒ 热解产出的质量全部留在固定自由体积里：

| t [s] | X [%] | 气体质量 [kg] | rho_g [kg/m³] | 相对真实密度 | 绝热压缩温度上界 [K] |
|---|---|---|---|---|---|
| 50 | 0.42 | 2.25e-05 | 0.027 | 0.07 | 105 |
| 100 | 18.66 | 1.01e-03 | 1.209 | 3.11 | 480 |
| 150 | 50.96 | 2.76e-03 | 3.302 | **8.50** | **718** |

（自由体积 = 盒 8.427e-4 m³ − 球 8.58e-6 m³；真实密度取 879 K、1 atm 的 N2 0.3884 kg/m³；
绝热式 `T = 305·(rho/rho0)^0.4`，是**上界**，热量会被固相与 879 K 壁面分走。）

**③ 预注册的判据（腿在跑，先写结论再读数）**

`variants/T879_park6_3d_end150_dar1e07_axial150_gas_capd.yaml`（轴向进/出口 + `gasState` +
`pressureEvolution` + `capacityDensity: physical`，150 s）就是**把盒子打开**的同一算例。判据：

- 若 150 s 的 `TS_surface` 从 785 K 落到 **< 700 K**（即向 ax 的 649.7–661.7 K 靠拢一半以上）
  ⇒ 闭合盒是 879 K 异常的主因，「+32…+42 K 平台」留给辐射/输运细节；
- 若只落到 **730–770 K** ⇒ 闭合盒占一部分，主力在别处（次级裂解放热、气相热容簿、辐射剖面）；
- 若几乎不动（>780 K）⇒ 闭合盒被证伪，必须先修别的。

**注意量的形状**：831 K 的 X 是 30.8 % ⇒ 气体浓缩 5.1×、绝热上界 588 K，而那里的 ΔTS 只有
+41.8 K ⇒ 单靠浓缩解释不了「平台平、只有 879 K 跳」的形状。所以这条腿要回答的是**增量**，
不是全部：`785 − 700 = 85 K` 里有多大比例来自泄压。

### 7.25.27 等深度控制腿：在 1 mm 上两边本来就在同一格；以及「热到 85 °C」的运行期闸

**① 等深度控制（`variants/T879_park6_dar1e7_e150_narrow_depth12.yaml`）**

在 ax 窄管腿上加一个 z=0.1615 的采样点（球顶下方 1.2 mm，与 3D 的 `TS_surface` 同深度），意图把
§7.25.24 的表面差从「深度口径」里摘出来。读数（`runs/park6_ax_2026-11-02_dar1e7_narrow_depth150`）：

| 采样点 | TS @25/50/100/150 s |
|---|---|
| `TS_surface`（z=0.162） | 446.2 / 536.3 / 629.9 / 661.7 |
| `TS_surface_12mm`（z=0.1615） | 446.2 / 536.3 / 629.9 / 661.7 |

**逐位相同**。原因在采样索引：`_sample_point_value`（`src/LBM/sampling.py:420-428`）用
`i = int(round(z/dx))`，`round(0.162/1e-3) = round(0.1615/1e-3) = 162` ⇒ 1 mm 网格上 0.5 mm 的深度差
**落进同一格**，两条曲线必然重合。

这条腿的价值是反向的：它证明 §7.25.24 的 +32…+42 K **已经是同格比较**（3D 的
`TS_surface = [0.0265, 0.0265, 0.1615]` 也落在 `iz = 162`），不是 L17 那种深度错位。**同时**它把
L17 的机制量化到可判：要让等深度控制有意义，参照侧必须 ≤0.5 mm（0.1615/5e-4 = 323 与
0.162/5e-4 = 324 才分得开）。

**② 运行期温度闸（R92 补：启动前读一次不够）**

`variants/T879_park6_3d_end150_dar1e07_axial150_gas_capd.yaml` 第一次启动时，GPU 从 45 °C 一路爬到
**85 °C**（t=29.19 s，`nvidia-smi` 实测），而同机另有一条 **1 核 CPU 的 ax 腿**在跑——preflight 在
启动那一刻看到的 45 °C 完全合规，`busy_util_pct` 也看不见 CPU 侧的贡献。按 R92 立即 kill 后 GPU 回落到
68 °C。⇒ 判据从「启动前一次性」升级为「运行中每 30 s」：

- `ThermalWatchdog`（`src/LBM/run/thermal_guard.py`）在 `SimulationRunner` 的步进循环里被调用，
  超过 `gpu_block_c` / `cpu_block_c` 就让腿**正常收尾**（采样已落盘、日志写明
  `LBM stopped by the thermal watchdog at t=… s: …`），而不是等人来 kill（kill 会丢掉累积中的台账）。
- 读不到传感器**不停**（运行期没有用户可问，误停比漏停贵）——与 preflight 的「读不到 ⇒ WARN」同一哲学。
- 门 `tests/misc/test_thermal_watchdog.py`（8 腿，1.21 s，不需要 GPU）：热/凉/CPU 热/读不到/节流 30 s/
  阈值走 `Limits`/Runner 真持有并咨询/源码 pin 住调用点（「没人调的看门狗是装饰」）。

### 7.25.28 「新口径」孪生胎由生成器产出，不再是手抄

§7.25.20–§7.25.25 是一条一条把 ax 有、3D 当时没有的物理补回来的。补完之后，如果只靠手写一份
`variants/..._axial150_gas_capd.yaml`，那这份配置就和六个温度的战役胎脱钩了：没人知道它少了什么、
多了什么，下一个温度还得再抄一遍（抄漏一处就静默回到旧账）。

所以入口收到生成器里：`scripts/experiments/build_park6_3d.py --parity [--temperature T] [--end-time s]`
在**同一个源**（`configs/park6_ofaligned_2026-10-29/T{T}_park6.yaml`）上吐两份孪生胎：

| 模式 | 输出 | 物理 |
|---|---|---|
| 默认（战役胎） | `T{T}_park6_3d.yaml` | 与归档六温度**逐字相同**（gasState/`pressureEvolution`/`capacityDensity` 被删、粘性 kinematic、入口挂 `down`） |
| `--parity`（新口径） | `parity/T{T}_park6_3d_parity.yaml` | 保留 ax 的 `gasState`（逐字）、`viscosity.basis: dynamic`、`pressureEvolution: true`、`capacityDensity: physical`；入口/出口在管轴 z 上（`forward` 进 +z、`back` `outlet_pressure`），四面为炉壁；`outlet_flux` 采样面跟到 `z+` |

第一次生成的是 T879（`configs/park6_3d_2026-11-01/parity/T879_park6_3d_parity.yaml`，150 s 公共窗口），
随后把六温度整个集合补齐（`parity/T{633,688,736,783,831,879}_park6_3d_parity.yaml`，六份全部
`-k` **PASSED（no errors or warnings）**）；`manifest_parity.json` 逐条记下 33 处与 ax 源的差异，
每一处都写明「为什么」，所以「3D 与 ax 差在哪」这个问题现在有机器可读的答案。

**与手抄版的一处实质差异**：手抄的 `_capd` 腿写了 `referencePressure: 101325` +
`specificGasConstant: 296.803`，而 ax 源配置是 `referencePressure: 100000` + 不写 R（由惰性组分推导）。
生成器按「逐字保留 ax」产出，ρ_g 因此比手抄腿低 1.3 %——按 §7.25.23 的灵敏度（2.58× 换 −8.9 K）
折算约 0.1 K，不影响判决，但后续结论一律以生成器这份为准。

门：`tests/misc/test_park6_parity_generator.py`（**20 腿**，快道 1.4 s，六温度各一套）——
`gasState` 必须与 ax 源**逐字相同**、`basis == dynamic`、`pressureEvolution is True`、
`capacityDensity == physical`、`forward` 是 +z 入口 / `back` 是 `outlet_pressure` / 四面是 wall、
`outlet_flux` 面是 `z+`；**负腿**断言战役胎这五项一个都没有（证明 `--parity` 不是空开关）；
**漂移腿**对六份配置各断言仓库里那份逐字等于生成器现算的结果（手改会被抓——种回验证：
给 YAML 追加一行注释即 1 failed，还原即全绿）。

**已完成（不再是欠账）**：3D 最外格腿已判（§7.28，0.6625 mm × 12.4 mm = 339.84 K vs 1 mm × 12.5 mm =
340.28 K，差 0.44 K）；轴向穿流已判（§7.25.20，只解释 3–7 K）；出口物种台账已闭（§7.25.19，A/B 差分
24.5 % 是物理离开域）；Sutherland `basis` 已判（§7.25.22，ν ×2.57 只换 −1.5 K）；3D `gasState` /
p–ρ_g 台账已移植并判（§7.25.23：40 s 只值 −0.12 K，80 s 值 **−8.9 K 表面 / −14.0 K 气相**）。
**剩下的是下面五条，按「便宜 → 贵」排**：

1. **封壳匹配（已启动过一次，被 50+ min 冷 JIT 拖停）**：`configs/park6_3d_2026-11-01/wide/T879_park6_3d_box106.yaml`
   （106×106×300 mm、1 mm、3.37e6 格、20 s、poly 导热簿 + `darcy 1e7` + `bandVolumeWeighting: solid`，
   与战役腿逐字同物理）——用来验证「§7.11 的 box106−ax = +2.4 K @10 s」在 10→20 s 窗口里是否保持。
   **注意**：该配置 `vtk.interval: 1e9` 不写 VTK ⇒ 只有点采样，**拿不到等深度剖面**；要推进 §7.11 必须
   另派生一条写 VTK 的腿（`vtk.interval: 10`）。判据强度按 §7.16 的两条带写：参照侧收敛带 ±3 K +
   气相热容簿记带 ≤7 K ⇒ 对到 10 K 内算「值一致」。
2. ~~Sutherland `basis` 差~~ **已完成（§7.25.22）**：近似 parity 只值 −1.5 K，不做逐格 `ρ_g(T)`。
3. **把 `gasState` 带进战役腿（新增，§7.25.23）**：80 s 的 −8.9 K 说明「无 gasState」的长窗口读数
   系统性偏热；若要 150 s / 全长的定量表，六温度 3D 侧应改带 `gasState`（`-k` 已验证可加载，
   逐格 `ρ_g(T)`、无额外融合内核改动）。代价 = 每腿一次冷 JIT + 原运行时间。是否值得取决于第 1 条
   封壳结论：若封壳能单独解释 +44…+59 K，则这本项只值 ≤10 K，不必重跑战役。
4. **要 `X` 定量**：必须双侧 ≤0.5 mm（§7.12），3D 0.5 mm 在 8 GB 卡上 OOM（1.16e7 cells，
   `make preflight` 会低估内存）⇒ 等更大显存或 3D 网格自适应/子网格。
5. **要全时长（800–1500 s）**：3D 侧已有 `pressureEvolution`（§7.25.23 落地，`source_momentum: false`
   诊断臂可用）；还缺的是「在多孔介质下放开 `pyroVolumeProjection`」或在 `darcy 6e10` 下让体积源
   有出口。两者任一落地后把 `darcy` 恢复 6e10 并跑全长时域，才能与原战役的 t50 / X@100/200 s 直接比较。
6. **可选（簿记对齐）**：2D/3D 支持 `eps`/`_rho_phys` 的气相热容簿记（§7.17 的退役条件），
   然后按同簿记重跑六温度战役——预计只动表面带 ≤7 K、中层带 ≤3.7 K，优先级最低。
### 7.25.29 浓缩度随温度单调涨，但 ΔTS 是平台：闭合盒不能一家解释 879 K

§7.25.26 在 879 K 上算过「闭盒把气体压到多少倍」。把同一算式对六个温度各跑一次
（`scripts/experiments/park6_closed_box_gas_bound.py --temperature T --times 150`，现在带 `--temperature`，
ρ_g 按 `p/(R_N2 T)` 逐温度取值，wood 初值从各腿 CSV 首行读）：

| T [K] | X@150 s [%] | 气体质量 [kg] | ρ_g [kg/m³] | × 真实密度 | 绝热上界 [K] | ΔTS_surface vs ax 窄管 [K] |
|---|---|---|---|---|---|---|
| 633 | 0.00 | 6.8e-08 | 0.000 | 0.00 | 9 | +33.7 |
| 688 | 0.31 | 1.7e-05 | 0.020 | 0.04 | 84 | +40.1 |
| 736 | 2.88 | 1.6e-04 | 0.187 | 0.40 | 212 | +40.6 |
| 783 | 12.61 | 6.8e-04 | 0.817 | 1.87 | 392 | +32.0 |
| 831 | 30.80 | 1.7e-03 | 1.996 | **4.86** | 574 | +41.8 |
| 879 | 50.96 | 2.8e-03 | 3.302 | **8.50** | 718 | **+123.5** |

三件事只读这张表就能定：

1. **浓缩度不是平台的解释**。它从 0 单调涨到 8.5 倍，而 ΔTS 在 633–831 K 之间是
   **+32…+42 K 的平台**（没有随浓缩度上升的趋势）。若浓缩是主因，ΔTS 应该跟着走。
2. **831 K 已经 4.9 倍、ΔTS 只有 +41.8 K** ⇒ 单靠「气体浓 5 倍」在 150 s 只贡献到 ~40 K 量级；
   到了 879 K 却要多出 +123 K，靠把 4.9 倍换成 8.5 倍（不到 2 倍）做不到。
3. 所以 879 K 的那 ~80 K 增量需要**阈值/反馈**，不是线性浓缩。候选：(a) 辐射带源（`ε = 1`，T⁴）
   与固相温度构成闭环；(b) 化学自加速（§7.25.24 里 831 K 的 X 已到 30.8 %，879 K 到 51 % 且
   tar 存量在 100 s 后**下降** ⇒ 二次裂解已启动）；(c) 闭盒无泄压时气体密度继续抬温。

这正是 `_capd` 腿（轴向进/出口 + `gasState` + `pressureEvolution` + `capacityDensity: physical`）要
回答的问题：**把盒子打开**之后，879 K 的表面是回到平台（<700 K ⇒ 浓缩为主因）、只掉一半
（730–770 K）、还是不动（>780 K ⇒ 证伪）。

**这不是「3D 比 ax 差」的证据**——同一张表的 ΔTS 列在五个温度上都是 +32…+42 K 的平台，趋势判据
（§7.5）不受影响；879 K 是单点异常，必须单独归因。

### 7.25.30 几何匹配的第一对子推到 32 s：表面 +17→+53 K 单调长，气膜 +71→+110 K

§7.14 给了几何匹配的一对（106 mm 方盒 ↔ 106 mm 管 `nx = 54`）在 10 s 的等深度读数 +22.5 K。这里用
归档的 `raw_sampling/3d_box106`（0–32 s）配新跑的 `raw_sampling/ax_matched_1e7_e80`（0–80 s，`-k`
PASSED、`LBM finished.`、`tmax 879.17 K`）把同一对**同点采样**推到 32 s：

`scripts/experiments/compare_park6_box106_growth.py`（牙齿：缺 CSV 点名退出 1；任一侧末时刻 <30 s
⇒ `NO TEETH` 退出 2）：

| t [s] | 3D TS_surface | ax TS_surface | Δ | 3D TS_center | ax TS_center | Δ | 3D TF_surface | ax TF_surface | Δ |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 339.80 | 322.94 | **+16.86** | 305.000 | 305.000 | +0.000 | 341.68 | 323.83 | +17.85 |
| 10 | 371.79 | 349.28 | **+22.51** | 305.000 | 305.000 | +0.000 | 424.58 | 353.12 | **+71.46** |
| 15 | 406.53 | 377.65 | +28.88 | 305.000 | 305.002 | −0.002 | 476.82 | 381.25 | +95.57 |
| 20 | 439.95 | 402.90 | +37.04 | 305.010 | 305.021 | −0.010 | 511.68 | 405.91 | +105.78 |
| 25 | 470.18 | 425.55 | +44.63 | 305.095 | 305.119 | −0.025 | 537.48 | 428.02 | +109.46 |
| 30 | 496.99 | 446.19 | +50.80 | 305.406 | 305.414 | −0.009 | 558.33 | 448.21 | +110.12 |
| 32 | 506.83 | 453.98 | **+52.86** | 305.644 | 305.625 | +0.020 | 565.78 | 455.83 | +109.95 |

四条读法：

1. **封壳匹配不等于残差归零**。同一几何、同一网格、同一 `darcy 1e7`、同一多项式导热簿，表面差仍然
   从 +16.9 K 单调长到 +52.9 K；封壳只把 5 s 的 +27 K 收到 +17 K（相对 box53 那一对）。
2. **球心对得极好**（全程 ≤0.02 K）⇒ 球体内部的热史一致，差在壳层与气膜，不在加热总量。
3. **气膜先跑飞**：`TF_surface` 的采样点 z = 0.1629 m（生成器把 TF 探针放在球顶 0.1627 m **上方** 0.2 mm，
   见 `build_park6_3d.py` 的 `z_3d = 0.1615 if name.startswith("TS") else 0.1629`），所以它是**真气隙读数**。
   这一对两侧都是 `darcy 1e7`、1 mm、多项式导热簿 ⇒ 干净对照：10 s 气膜就差 **+71.5 K**（固相只 +22.5 K），
   20 s 后饱和在 ~+110 K。这是目前唯一「一开始就大、又饱和」的量 ⇒ 气-固耦合/气相簿记是主要嫌疑。

   > **一条被否掉的否证（2026-11-14）**：一度用归档的辐射关断腿（`mesh/T879_park6_3d_rade0_30s.yaml`）
   > 反证「TF 不可信」——那条腿 5 s 的 TF 是 441.5 K。但它与战役腿**还差一个 `darcy`**
   > （关断腿 `1e7`、战役腿 `6e10`）：阻力小 6000 倍 ⇒ 入口的 879 K 气体能直接冲到球顶，TF 当然高。
   > ⇒ 该腿不能当「辐射 vs 气膜」的对照；教训记在 R64 一类：**A/B 只能差一个旋钮**（这里是 emissivity，
   > 不是 darcy）。`axial150_gas_capd` 腿的 `TF_surface` 列因此仍然是有效读数。

4. 与 §7.25.24 的六温度表不冲突：那里是 box53 ↔ 53 mm 管（另一对几何匹配），150 s 平台 +32…+42 K。

> **撤回记录（2026-11-14）**：本条曾误判「`TF_surface` 采在固相内部、气膜判读作废」，依据是辐射关断腿的
> 441.5 K。复查后两条都错：① 生成器把 TF 探针放在 0.1629（球顶上方 0.2 mm），是气隙；② 关断腿的 `darcy`
> 是 `1e7` 而战役腿是 `6e10`，那两个数字不是「只差辐射」。气膜判读（第 3 条）因此**保留**。

**对 §8.1 第 7 条的修正**：此前「封壳匹配后最外表面格回到 2 K 量级」的说法只对错配对子成立；正确口径是
「封壳匹配把残差减半左右（+27→+17 K @5 s），随后随时间累积」。

### 7.25.31 开盒腿被看门狗停在 31.5 s：闭盒占表面超出的 ~30 %

`variants/T879_park6_3d_end150_dar1e07_axial150_gas_capd.yaml`（轴向进/出口 + `gasState` +
`pressureEvolution` + `capacityDensity: physical`，150 s）在 **t = 31.5125 s 被 `ThermalWatchdog` 正常
收尾**：`LBM stopped by the thermal watchdog at t=31.5125 s: GPU reached 83°C (block 83°C) …`
（这台机器上满负载 ~30 min 就到 83 °C，150 s 的腿一次跑不完）。已采样的 31.5 s 仍然是一次判决：

| t [s] | 开盒 `_capd` | 闭盒战役 | ax 窄管 | 开盒−ax | 闭盒−ax | 开盒削掉 |
|---|---|---|---|---|---|---|
| 10 | 391.3 | 396.8 | 369.4 | **+21.9** | +27.4 | 5.5 K（20 %） |
| 20 | 456.4 | 469.3 | 423.3 | +33.1 | +46.0 | 12.9 K（28 %） |
| 25 | 482.8 | 498.0 | 446.2 | +36.6 | +51.8 | 15.2 K（29 %） |
| 30 | 506.5 | 523.3 | 467.1 | **+39.4** | +56.1 | 16.7 K（**30 %**） |
| 31.5 | 510.9 | 528.0 | 471.1 | +39.8 | +56.9 | 17.1 K（30 %） |

三条读法：① 闭盒**确实**贡献了一份可观的过热（30 s 时 56.1 K 里的 16.7 K），但**不是全部**；② 份额随时间
缓慢上升（20 % → 30 %），与浓缩度随时间涨一致；③ §7.25.26 的 150 s 预注册判据（<700 / 730–770 / >780 K）
**仍未判定**——需要把 150 s 跑完。

**怎么跑完（下一轮）**：配置里已有 `checkpoint`（`enabled: true`，但 `interval: 1e9` ⇒ 从不落盘）与
`cli.py --restart <ckpt>`。把 `checkpoint.interval` 设成 ~25 s，按 25 s 分块跑、每块之间让卡降温，
就能在「单块 ≤ 80 °C」的约束下走完 150 s。前提是先验证 **3D 的 checkpoint 重启是连续的**（`gasState`
台账的播种、`species_form`、`drho`/`dS` 待处理量都要跨重启保持一致）——这也是 §8.3 第 5 条「全长生产腿」
的必经能力，所以这一轮不值得省。

### 8.4 一致性记分卡：哪条读数在什么条件下已经对上（2026-11-04）

把 §7.1–§7.12 的读数按「量 × 条件」归并成一张判据表，避免把「某一条件下的不一致」当成全域结论。
每一行都给了判据（值 / 趋势）与证据小节；「未建立」的行不是失败，是**当前硬件/窗口下没有可比读数**。

| 量 | 条件 | 3D vs ax | 判据 | 证据 |
|---|---|---|---|---|
| 辐射总功率 | 任意网格，`Σ sv·dV` | 比值 **1.000000002** | 值：一致 | §4 缺陷⑦、`check_ax_band_weighting_inert.py` |
| 沉积功率份额（最外 1.25 mm） | 4/2/1/0.6625 mm | 93.4/87.6/87.3/87.1 % vs 解析 86.75 % | 值：2 mm 起收敛 | §7.12、`band_volume_sampling.csv` |
| 中心温度 `TS_center` | darcy 1e7 匹配，53 mm 盒，150 s，六温度 | Δ **+0.1…+8.3 K** | 值：接近（同量级） | §7.5 |
| 趋势（表面 + 中心） | 同上，六温度 150 s 公共窗口 | rel_rmse 0.13–0.18（表面）/0.13–0.17（中心），斜率比 1.02–1.37 | 趋势：六温全部 agree | §7.5 |
| 外表面温度（中层带，网格收敛） | 3D 2.0/1.0/0.6625 mm 两最细网格外推（p=1.26）vs ax 0.5 mm，9 s，表面下 0.8–1.7 mm | **−0.05 / −0.59 / −2.54 / −4.30 K**（11.5/11.3/11.0/11.9 mm） | 值：几 K 内一致 | §7.15、`depth_ladder_T879_t9.csv` |
| 外表面温度（最外 0.2–0.5 mm） | 3D 0.6625 最外格心 12.644 mm（占用 0.519）vs ax 0.25 最外格心 12.625 mm（占用 0.833） | 3D 侧腿**未跑**（GPU 争用）；ax 参照侧在表面带只收敛到 ±3 K | 未判定（配对已就绪） | §7.16 |
| 外表面温度（封壳匹配，等深度） | 106 mm 盒 1 mm vs ax **宽管** 1 mm（nx=54），10 s | +22.5 / +25.0 / +14.8 K（12.5/11.5/10.5 mm） | 值：**双侧未收敛读数**，已被网格阶梯取代 | §7.14（勘误横幅）+ §7.15 |
| 辐射项贡献 | 同一 12.5 mm 探针，辐射关 vs 开，10 s | **+2.41 K（关）vs +27.41 K（开）** | 值：辐射项占残差 ~25 K | §7.14 第 3 条 |
| 沉积簿记（cell vs solid） | ax 0.5 mm 收敛网格上换 3D 同款 solid 权重簿，9 s | 差 **−0.69 / −0.74 / −0.64 / −0.44 K**（1 mm 上曾读到 +4.81 K，是网格效应） | 值：不是残余来源 | §7.15 第 6 条 |
| 外表面温度（战役几何） | 53 mm 盒 1 mm vs ax，50 s | **+63 K** | 值：不一致（封壳 + 壳层过热累积） | §7.2、§7.9 |
| 外表面温度（封壳匹配，长窗口） | 106 mm 盒 1 mm vs ax **窄管**（错配，仅参考 3D 自身时间演化），32 s | +31.8 K（10 s 时 +2.4 K） | 参照系错配 ⇒ 只读 3D 自身时序；匹配值见上行 | §7.13 + §7.14 |
| 气相热容簿记（eps / `rho_phys`） | ax 0.5 mm，`fluidCapacityVolumetric` true→false，9 s，同深度 | **+1.85 / +3.67 / +4.97 / +6.36 / +7.29 K**（10.25/11.25/11.5/12.0/12.5 mm） | 值：表面带簿记带 ≤7 K（约残差 1/4），中层带 ≤3.7 K | §7.17 |
| Sutherland `basis`（ν ×2.57） | 轴向基线 20 s，同网格同采样点 | `TS_surface` **−1.48 K**（20 s）、`TF_surface` −3.79 K、`TS_center` ±0.002 K | 值：不是表面残差主项（占 2.5 %） | §7.25.22 |
| 时间步误差 | 1 mm，DT 2.5 → 1.1 ms | ΔTS **0.06 K** | 值：可忽略 | §7.10 |
| 转化率 `X` | 1 mm，双侧 | 比值 1.32×（879 K）→ 6.8×（688 K） | 非定量判据（参照侧自身 1→0.5 mm 使 `X` 变化 19×） | §7.12 |
| 转化率 `X`（网格收敛后） | 双侧 ≤0.6625 mm，ax 尺度封壳 | 未建立 | — | 见下 |

**为什么 `X` 的定量对齐「未建立」而不是「失败」**：`X` 对壳层温度是 Arrhenius 指数敏感（§7.12：ax 自己
1→0.5 mm 就让 60 s 的 `X` 降 19 倍，观测 18.98× 与 ΔTS=−47.9 K 预测的 18.66× 一致）。要做到定量，双侧
都要在 ≤0.6625 mm 且几何匹配（106 mm 封壳）上跑：3D 侧 = 160×160×452 ≈ 1.16e7 cells，按 §7.10 的实测
（6.7e6 cells 在 8 GB 卡上 OOM、preflight 低估）**当前 8 GB GPU 装不下**；ax 侧 0.6625 mm 同样是长腿。
⇒ 在现有硬件上，可论证的一致性是**温度场（中层带收敛后 −0.05…−4.3 K，§7.15）+ 趋势（六温度全部 agree）**；
最外 0.2–0.5 mm 单层与 `X` 的定量对齐属于下一档网格/硬件的事，已在 §8.2 的限制里登记退役条件。

### 7.25.32 3D checkpoint 重启不连续：存的标量分布是「从不更新的镜像」，续跑第一步多 25 %

**怎么发现的**：这台机器 GPU 满负载 ~30 min 就触到 83 °C（§7.25.31 看门狗把 150 s 开盒腿停在
31.5 s）⇒ 长腿必须**分块跑**（`checkpoint.interval` + `cli.py --restart`）。分块的前提是「存读后再跑」
= 「一口气跑」。新门 `tests/core/test_restart_continuity_3d.py` 直接量这件事（不是量「场能不能存读」，
`tests/core/test_checkpoint_restart.py` 已经管那一段）。

**症状**（修复前）：

| 夹具 | 现象 |
|---|---|
| 6³ 纯热（AB + 多孔，TF/TS 各 0.5） | import 后**第一步**把 TS/TF 总量从 135 推到 **168.75（+25 %）**，rho 不动 |
| 6³ 热 + 化学（`tar => char`） | 同一面量：`tar` 库存 10.91 → 0，`char` 215 → 210，`rho` 与直跑差 **3.4×** |

**根因**：3D 的 AB 路径作用在 SOA 的逐方向场 `g_comp[k]` / `G_comp[k]` 上（`_scalarField.py:47-53`
把它们 `place` 到 `_cell_root`）；`scalar.g` / `scalar.G` 只是 `ti.Vector.field` **稠密镜像，运行期
从不更新**——导出时实测 `sum(g_mirror) = sum(G_mirror) = 0`，而 `sum(g_comp) = 135`。于是 checkpoint 里
TF/TS（以及每个非 FIX 物种）的分布**全是 0**，重启后分布被 `init_simulation` 重新播种，第一步自然走
出另一条轨迹。流场没这个问题：`export_checkpoint` 在写 `f_k`/`F_k` 之前显式 `sync_f_mirrors()`
（`_io_output.py:102`）；标量侧缺这一句，而且镜像语义本身不该被 checkpoint 依赖。

**修法**（`grep` 可见唯一入口）：

- 导出（`src/LBM/LBM3D/_io_output.py`）：TF/TS 与非 FIX 物种都改成逐方向写**工作副本**
  `self._logical_arr(scalar.g_comp[k])`、`scalar.G_comp[k]`（稀疏安全，与流场同一套 `_logical_arr`）。
- 导入（`src/LBM/common/_shared_io.py::_ckpt_restore_scalar_gG`）：对象有 `g_comp` 就写回 `g_comp`/
  `G_comp`，否则退回镜像路径（2D/ax 只有镜像，行为逐字不变）。**键名不变** ⇒ 老档照读：老档里镜像
  全是 0，读进来等价于「没存分布」，与修复前一致，不会更糟。
- `G_comp` 不是决定性的：步进第一步的 collide/stream 就会重写它（把「跳过 `G_comp` 恢复」种回去，
  门仍然绿；把「跳过 `g_comp` 恢复」种回去，门立刻红）⇒ 复原时只要 `g_comp` 对了就够，别把
  `G_comp` 当作必要条件写进判据。

**证据**：

| 检查 | 修复前 | 修复后 |
|---|---|---|
| 导入后 `sum(g_comp)`（直跑 135） | **0.0** | **135.0** |
| `pytest tests/core/test_restart_continuity_3d.py` | 1 failed（分块与连跑分叉） | **2 passed** |
| 种回「跳过 `g_comp` 恢复」 | — | **1 failed**（门有牙） |

**含义**：150 s 开盒腿、500 s 战役腿现在可以按 25 s 分块跑，每块之间让 GPU 降温；分块拼出来的轨迹
与一口气跑在同一条线上（判据 = 场的逐位族一致性，容差 2e-5，实测 ~1e-7）。§8.3 第 5 条「全长生产腿」
因此从「机器不够」变成「配置 + 时间」问题。

### 8.48 判定台新增 `--clock-free`：把「同一时刻」换成「同一相位」

§8.42 的预注册判据是独立工具（`curve_shift_gate.py`），但日常判决用的是判定台
`judge_tolerance_bench.py`。为了让两者口径一致，判定台增加 `--clock-free`：

- 同时刻行仍打印，但判为 `SKIP`（它判的是时钟，不是化学）；
- 另打印 `conversion X [%] (clock-free)` 行：把 3D 曲线取 `t + lag` 的插值，与 ax 在 `t` 比较；
- `lag` 默认由两条木料曲线各自的 1 % 起始时刻相减得到（`_onset`，线性插值），
  也可用 `--lag` 显式给出；两侧任一侧到不了 1 % ⇒ `NO TEETH`（不猜）。

六温度 150 s 实测（`logs/judge150_6x_clockfree.txt`）：

| T [K] | 同时刻 dX [pp] | 去时钟 dX [pp] | 判决 |
|---|---|---|---|
| 633 | +0.0003 | 两侧都不点火 ⇒ 无时钟 | **PASS**（同时刻） |
| 688 | +0.09 | 两侧都不点火 ⇒ 无时钟 | **PASS**（同时刻） |
| 736 | +0.86 | 单侧点火 ⇒ `--lag -3.05`（0.5 % 水平实测） | **PASS**（去时钟） |
| 783 | +4.12 | **+0.489** | **PASS**（去时钟） |
| 831 | +10.39 | +3.148 | FAIL |
| 879 | +12.90 | +7.31 | FAIL |

「两侧都不点火 ⇒ 无时钟」不是兜底而是定义：1 % 起始时刻不存在时，同时刻比较就是相位比较。
「单侧点火」按设计 `NO TEETH`（拒绝为一个只有单侧定义的相位作解释），736 K 因此显式传
`--lag -3.05`（该值由 `curve_shift_gate.py --level 0.5` 实测），而不是让工具去猜。

两点口径说明：

1. 低于 1 % 的三个温度没有「相位」可言（曲线还没离开零），去时钟行按设计不出，
   同时刻行本来就在 ±2 pp 内（+0.00…+0.86 pp）；
2. 879 K 的去时钟差 **+7.31 pp** 与 `curve_shift_gate.py` 的 **+7.73 pp** 不同，
   因为判定台在请求时刻做插值、判决器在匹配样本网格上取最大；两者差 0.42 pp，
   都不影响「FAIL」这一结论。写着是为了不让两个数被当成矛盾。

## 9. 验证道次（2026-11-02）

- **快道（默认道 -m "not slow"，改动面 = 2D/3D 内核外围 + loader + 新配置）**：
  `scripts/run_tests_serialized.py -m "not slow" -j 3`（逐模块子进程，规避 Taichi 同进程多求解器
  access violation，R60）→ **PASS 245 / FLAKY-PASS 1（`tests/flow/test_lbm3d.py`，单跑过）/ SKIP 113（无测试的模块）/ FAIL 1**，
  总 360 模块、12653 s。唯一 FAIL 是 `tests/axisym/test_ax_transport_parity.py`（
  `test_the_transport_legs_are_the_only_dynamic_basis_users`）：它在本次战役的 ax 参照配置目录改名
  **之前**被跑到——该门要求 `basis: dynamic` 只出现在 `_YYYY-MM-DD/` 目录，而目录当时叫
  `configs/park6_ax_2026-11-02_dar1e7/`。目录已改名为 `configs/park6_ax_dar1e7_2026-11-02/`，
  该模块单独重跑 **10 passed**（`pytest tests/axisym/test_ax_transport_parity.py -q`）。
- **定点击穿**：`pytest tests/core/test_solid_species_mixture_2d3d.py tests/core/test_basic_key_registration.py tests/misc/test_config_corpus_helper.py -q` → 19 passed。
- **新增常驻门（2026-11-03，缺陷③⑥⑦ 的配置契约）**：`pytest tests/core/test_park6_3d_twin_contract.py -q`
  → **8 passed**（六温度各一条 + 宽箱时序 + manifest 变更条数）。种子回验证：把 `T633_park6_3d.yaml` 的
  `bandVolumeWeighting: solid` 改回 `cell`，该腿立即 **1 failed**，还原后 `git diff` 为空。
  该门只读配置（不建求解器、不编译内核），进默认快道。
- **静态门**：`scripts/check_syntax.py` 0 error；`scripts/check_doc_links.py` OK（94 文件 / 1197 token / 70 已知缺失）；
  `ruff check src tests` + 新增 scripts 全绿。
- **新增常驻门（2026-11-04，带簿网格稳健性）**：`pytest tests/core/test_radiation_band_grid_robust.py -q`
  → **5 passed**（2.0/1.0/0.6625 mm 三档的最外层 1.25 mm 功率份额都落在解析 86.75 % 的 2 个百分点内；
  2/1 mm 的离散固相体积在解析 8580 mm³ 的 2 % 内）。建立动机：`e-2026-11-04-03` 曾把粗网格非单调归因于
  带记账，`check_band_volume_sampling.py` 实测证伪（4/2/1/0.6625 mm 份额 93.41/87.57/87.31/87.12 %）。
  门只读 `LBM.GEO.sdf`（不建求解器、不编译内核），进默认快道。
- **配置自检**：六条 3D 物质与宽箱腿、六条 ax 参照腿 `src/cli.py -k` 全部 "Configuration validation: PASSED"。
- **未跑**：slow / sweep 道（本次无内核算子改动，改动面是 setter/loader/config；慢道的 3D 门由快道的
  `test_lbm3d*` 兜底）。若后续把 `bandVolumeWeighting: solid` 收成 3D 缺省，需要补 slow 道的 cut-cell 辐射回归门。
## §8.4 2026-11-15：`fluidCapacityVolumetric` 空操作 + 密度账 + 导热率形状（30 s 定价表）

**一句话**：3D 腿与 ax 参照在 879 K / 30 s 上的表面差从 **+39.4 K** 压到 **−0.4 K**（两侧同用
`dynamic` 黏度、`solid` 辐射带权重、darcy 1e7、物理密度账、括号体积热容），代价是固相内部 2.2 mm 处仍
**+23.1 K**。**但这一条 0.4 K 是口径巧合，不是物理一致**：在「同 k」控制腿（两边都 `constant
k=0.065`、都 kinematic）上 3D 表面是 **+45.6 K**，而 ax 自己从 `eucken` 换到 `constant 0.065` 会让表面
**降 43.8 K**（476.11 → 432.36）——两个同量级、反号的效果互相抵消。所以正确的判据是：**深部 +23 K 是
真残差**，表面一致取决于导热率簿（见下面的五臂控制表）。

**修掉的三个口径/加载缺陷（都带门）**

1. `basic.fluidCapacityVolumetric` 在 2D/3D 是「hasattr 为真的空操作」：`src/LBM/config/_config_loader.py`
   把整段应用代码锁在「求解器有 `set_pyro_mass_source`」（= ax）的分支里，2D/3D 的 `if not hasattr(...)`
   分支根本走不到。修法：把该段提到 `load_axis_closures` 函数级、两分支之后。
   门：`tests/core/test_capacity_volumetric_2d3d.py::test_loader_actually_calls_the_setter_on_2d3d`（假求解器 +
   真加载器，旧代码红）。定价：该账在 30 s 值 **−23.3 K** 表面（59 % 的全部差值）。
2. `fluid_diff_coefficient` 的 DERIVED 分支按点阵 `rho[i]` 算，而 `capacityDensity: physical` 的热容按
   `_rho_phys`（879 K 下 0.397）——两个站点了两本密度账，偏差 2.52×。修法：按账分派，与
   `src/LBM/LBM_ax/_step_sources.py:509-526` 逐行对齐。门：同文件的
   `test_physical_density_book_moves_the_derived_diffusivity[2d|3d]`（9 passed）。
3. parity 孪生生成器把 `darcy` 写成 `6e10`（ax 500 s 战役值），而参照腿是 `1e7` ⇒ `darcy-high` 下
   step 3897 `RHO NaN`，六份孪生**从来没跑起来过**。修法：`scripts/experiments/build_park6_3d.py::_apply_parity`
   按参照腿取 `1.0e7`，六份重生成；门 `tests/misc/test_park6_parity_generator.py` 加 6 条
   `test_parity_leg_carries_the_matching_darcy`（同时断言 ax 源不是 1e7，门有牙）⇒ 32 passed。
   另：孪生腿声明 `viscosity.basis: dynamic` 被 `src/LBM/LBM3D/_io.py:118` 硬拒（文案「3D has no
   gas-state book」已过期），本轮统一改用 `kinematic`，ax 侧用同基准对照腿定价 = **+4.2 K** 表面。

**30 s 等深度阶梯（`runs/park6_probe30s/`，cells 160…180）**

见 `docs/devlog/2026-11/2026-11-15.md` 的 `e-2026-11-15-03` / `e-2026-11-15-05`。五臂控制表（全部
879 K、53 mm 盒、darcy 1e7、eps+焓账簿 ON、`capacityDensity: physical`、`bandVolumeWeighting: solid`）：

| 臂（配置文件名里的关键开关） | TS 表面(162) | TS 2.2 mm(160) | TF 17.8 mm(180) |
|---|---|---|---|
| ax `axisym_dyn_bwsolid`（dynamic + eucken = 参照） | **476.11** | 391.01 | 783.57 |
| 3D `three_d_dyn_k065`（dynamic + const 0.065） | **475.67** | 414.12 | 750.99 |
| ax `axisym_dyn_bwsolid_k065`（dynamic + const 0.065） | 429.94 | 375.14 | 667.69 |
| ax `axisym_kin_bwsolid_k065`（kinematic + const 0.065） | 432.36 | 376.71 | 684.49 |
| 3D `three_d_k065`（kinematic + const 0.065） | 477.95 | 415.67 | 762.93 |

读法：**同 k（0.065）同 basis（kinematic）时 3D 比 ax 热 +45.6 K，且深部 +39 K、远端气 +78 K 全热**；
ax 把 eucken 换成常数 0.065 自己会 −43.8 K。也就是说「−0.4 K」是两本不同的 k 簿互相抵消出来的，
真正站得住的残差是**固相深部 ~+23 K**（30 s 时已饱和：2 s +3.5 → 10 s +17.0 → 30 s +22.6 K）。

**负结果（要记住，别再试）**：`radiationProperties.bandVolumeWeighting: cell` 在 3D 不可用——
cut cell occupancy 低到 0.1 时该格 dT 被放大一个量级，step 2872 就 NaN。

**负结果 2（k(T) 形状腿在 3D 上不稳）**：`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_keuck.yaml`
把 `conductivity` 换成 ax Eucken 形状的 quartic（`k(T)=k(879)·μ(T)/μ(879)`，μ 为 Sutherland，250–1000 K
拟合最大相对误差 0.049 %），`--check-config` PASSED，但 **step 58 就炸**：
`[NANCHECK t=0.0004 step=58] TF: range [-22.7, 2357.0] K` → 下一步 `RHO NaN`。同一棵树上把 `k` 写成
**常数 0.065**（k065 腿）能稳定跑满 12000 步，所以不是「k(T) 支不支持」的问题，而是这个
`k(T)` 场与 30 s 879 K 工况的耦合（最可疑的是 `thermalDiff: derived` 下 D 随 T 变 2 倍，与
`bandEnergyBook: continuous` 的辐射源同格叠加）。孤立烟测（8³ 格、无固相/无辐射、80 步）下
poly 与 const 都稳定，说明触发条件需要辐射/热解/交换同时在位。**未解决**，登记为待办；
在它落地前，3D 侧只能用常数 k 定价，而这正是深部 +22.6 K 无法归因到「形状」的原因。

**负结果 3（`--verify` 不是轻量）**：843k 格孪生腿跑 `cli.py --verify` 连续 10 分钟 GPU 82 °C / 98 %
（R92 的 BLOCK 是 83 °C），差点触发看门狗。烟测请用 `endTime` 极小的一次性配置，不要用 `--verify`。

## §8.5 2026-11-15（二）：气相导热率同律 —— `eucken` 移植到 2D/3D，`basis: dynamic` 全格式

**一句话**：3D 过去没有 `eucken`（`src/LBM/config/_case_factory.py` 明确拒绝非轴对称），只能手搓
`polynomial`，它在 879 K 给出 **0.178 W/(m·K)** 而 ax 的 Eucken 是 **0.060**——2.75× 的导热率口径差在
30 s 值 **+47.3 K** 表面。本轮把 `eucken` 移植到 2D/3D、把 `viscosity.basis: dynamic` 补到 2D（3D 上轮
已做）、并让六份 parity 孪生重新输出 `eucken`。**换回同一本 k 账后，表面差从 −0.4 K 变成 +15.4 K、
深部差 +27.4 K**——e-05 的「−0.4 K 是两本 k 簿互相抵消」由此坐实，也说明表面一致本就不是真的一致。

**代码（六处 + 三条响亮后门，全部 `check_syntax` / `ruff` 通过）**

| 位置 | 改动 |
|---|---|
| `src/LBM/common/_thermal_base.py` | 新增 `eucken_conductivity(tf, i)` = `mu_phys·Cv·(1.32 + 1.77·R/Cv)`；`fluid_conductivity` 分派 `EUCKEN`；`fluid_diff_coefficient` 的 EUCKEN 支直接 `k/(rho_phys·cp)` 且**跳过**孔隙除数（对齐 `LBM_ax/_step_sources.py:509-515`） |
| `src/LBM/LBM2D/_core.py`、`src/LBM/LBM3D/_core.py` | `eucken_dynamic_mu(i)` 访问器（2D 的 `viscosity()` 是 `return 300` 占位符，真身在 `_flow.py`，故走 `self.flow.viscosity(i)`） |
| `src/LBM/LBM2D/_io.py`、`src/LBM/LBM2D/_flow.py` | 2D 支持 `basis: dynamic`（`nu /= max(_rho_phys, EPS)`），不再 `raise` |
| `src/LBM/common/_shared_io.py` | `set_fluid_conductivity_eucken()` |
| `src/LBM/LBM{2D,3D}/_initialize.py` | 三条 `ValueError`：dynamic 缺 `gasState`；eucken 缺 `gasState`（`Cv = cp − R`）；eucken 配 kinematic Sutherland（μ 单位不对） |
| `src/LBM/config/_case_factory.py`、`_config_loader.py` | 去掉 eucken 的「ax-only」拒绝，保留响亮指路文案 |
| `scripts/experiments/build_park6_3d.py` | `--parity` 保留 ax 的 `conductivity` 字典并写回 `{type: eucken}`，六份孪生重生成（各 37 处改动） |

**门**：`tests/core/test_eucken_conductivity_2d3d.py` **6 passed / 6.67 s**（3D k=0.06016、2D 同值、
DERIVED 扩散率不乘孔隙除数、缺 `gasState` 两种格式都 raise、poly→eucken 末次生效）；
`tests/misc/test_park6_parity_generator.py` **38 passed**（新增孪生 k 律腿，同时断言 ax 是 eucken ⇒ 有牙）。

**实测（879 K / 30 s / 53 mm 盒；3D 腿 `runs/park6_probe30s/three_d_dyn_euck/T879`，wall 1303 s、GPU 62 °C）**

| 场 | 单元 | 深度 | ax `axisym_dyn_bwsolid`（eucken） | 3D `three_d_dyn_euck` | 3D `three_d_dyn_k065`（const） |
|---|---|---|---|---|---|
| TS | 162 | 表面 cut cell | **476.11** | **491.50** | 475.67 |
| TS | 160 | 2.2 mm | 391.01 | 418.37 | 414.12 |
| TF | 160 | 2.2 mm | 394.19 | 420.78 | 418.50 |
| TF | 163 | 气 +0.8 mm | 521.60 | 547.64 | 507.11 |
| TF | 170 | 气 +7.8 mm | 698.41 | 697.92 | 663.60 |
| TF | 180 | 气 +17.8 mm | 783.57 | 774.14 | 750.99 |

读法：同一本 k 账下 **表面 +15.4 K、深部 +27.4 K**；气侧边界层 3D 更薄（+0.8…+2.8 mm 更热、
17.8 mm 更冷），但整柱量级相同。**深部 23–27 K 在两本 k 账下都稳定存在** ⇒ 残差在固相侧热输入，
不在气侧物性。

**气侧已无可调旋钮**：新工具 `scripts/experiments/probe_gas_props.py`（一进程一格式）显示两侧
`cp / k / D_lu / rho_phys / mu` 在 305 / 500 / 879 K 逐位一致（5 位有效数字）：

| T [K] | cp [J/kg·K] | k [W/m·K] | D_lu | rho_phys [kg/m³] | mu [Pa·s] |
|---|---|---|---|---|---|
| 305 | 1038.34 | 0.02816 | 6.1387e-02 | 1.1047 | 1.8724e-05 |
| 500 | 1057.92 | 0.04265 | 1.4957e-01 | 0.6738 | 2.7875e-05 |
| 879 | 1141.59 | 0.06810 | 3.8909e-01 | 0.3833 | 4.1514e-05 |

**负结果 4（`k(T)` 形状臂仍然没跑通）**：见 §8.4 负结果 2——`type: polynomial` + Eucken 形状 quartic 在
3D 上 step 58 就炸（`TF range [-22.7, 2357.0] K`），孤立 8³ 烟测（无固相/辐射）却稳定。现在有了原生
`eucken`，3D 不再需要那条手搓曲线，这条负结果降级为「历史探针」；但**它仍指向一个未查的内核问题**
（温度依赖的 k 场 + 辐射/热解/交换同时在位 ⇒ 失稳），登记在 §8.6 待办里。

## §8.6 2026-11-15（三）：关掉 LTNE 交换后 3D 反而比 ax 冷 38 K —— 残差落在固相热输入的两条通道上

**做法**：在两臂（`ax dyn_bwsolid` / `3D dyn_euck`）上把 `exchangeCoef` 从 2.0 改成 0.0，其余逐字节相同
（`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe30s_dyn_bwsolid_hx0.yaml`、
`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck_hx0.yaml`），30 s 读同一组探针。

| 场 | 单元 | ax 全开 | ax 无交换 | 3D 全开 | 3D 无交换 |
|---|---|---|---|---|---|
| TS | 162 表面 | 476.11 | **411.77** | 491.50 | **374.01** |
| TS | 160 深 2.2 mm | 391.01 | **358.01** | 418.37 | **325.26** |
| TF | 163 气 +0.8 mm | 521.60 | 876.40 | 547.64 | 883.54 |
| TF | 180 气 +17.8 mm | 783.57 | 875.55 | 774.14 | 873.09 |

**结论（这条读数是本轮最干净的）**

1. **交换通道单独能提供的加热**：ax 476.11 − 411.77 = **+64.34 K**；3D 491.50 − 374.01 = **+117.49 K**
   ⇒ 3D 的固-流交换给固相的能量是 ax 的 **1.83×**。
2. **没有交换时 3D 更冷**：TS_162 差 **−37.76 K**、TS_160 差 −32.75 K。也就是说辐射 + 固相导热这条
   通道在 3D 上是**更弱**的，与交换通道的方向相反。
3. 两条通道的方向相反、量级相近（−38 K / +117 K vs +64 K），所以「全开」时的 +15.4 K 是两个相反
   误差的净值，**不能当成「基本一致」**。真正的判据必须分别对上：先把「无交换」腿的 −38 K 归因，
   再让交换腿的 1.83× 归一。
4. 无交换时两侧气体都跑到 873–883 K（没有冷端，符合预期），所以这一轮的 gas 列只用来确认「两侧都在
   同一条失控线上」，不作为定量判据。

**下一步（按顺序，都可复现）**

1. **固相热输入的两条通道分别对齐**：
   - 辐射带：两侧 `gain=0.236621 / area=0.00202682992 m²` 完全相同，但 `cells` 84(ax) vs 3500(3D)、
     `depth_max` 0.0122 vs 0.0125；`weights=solid-weighted-centre`。要做的是把**每格沉积功率**打印出来
     比较（当前只打印总量），确认「同总量、不同深度分布」是否就是那 −38 K。
   - 固相导热：`solid_diff_coefficient` 两侧都是 `k/(rhos_ref·cp)`（`_thermal_base.py:166-186` vs
     `LBM_ax/_step_sources.py:449-455`）；但 ax 有径向 FV 子步（`31fc35e6`）而 3D 没有，
     在 Fo 接近 0.25 时两者对表观扩散的响应不同。要测：同一初始阶跃下两侧中心点的温升曲线。
2. **交换簿的量纲**：`q ≤ dT·c_f`（`analytic_exchange_heat` 的 `a = dt·h·(1/c_f + 1/c_s)`，`c_f ≪ c_s`
   时上限由气相热容决定）。两侧 `c_f = cp·rho_phys·(1−solid)` 已同式（本轮修好），所以 1.83× 只可能
   来自 `h·A` 的逐格簿（`h_sav = exchangeCoef·exchangeSurface`）或 `solid` 所占份额的差异。做法：加一个
   静态探针求 `Σ_mixed h·A·V`、`Σ c_f`、`Σ c_s`、混合格计数，两侧对比。
3. 上述两条钉住之后才回到 150 s 判决腿。

**负结果 5（`radiation: false` 的 ax 腿在 t=0 卡死）**：两臂各做一份 `..._radoff.yaml`（只把顶层
`radiation: true` 改 false），`--check-config` 均 PASSED，但 ax 腿启动后只打出一行
`t(LU)=0 : Max temperature: 305.0000010 K`，随后 40 分钟无 GPU 占用、CSV 全 0 字节（进程仍在）。
3D 腿未启动即被取消。**未定位**（`radiation: false` 在这个算例上不可用作 A/B 开关），登记为待办；
在它修好之前，辐射通道只能用「每格沉积功率」探针来比较，不要用开关法。

### §8.6.1 交换簿的体积积分两侧逐位相同 —— 残差不是「簿」的问题

`scripts/experiments/probe_exchange_book.py`（新工具，一进程一格式）在初始化后对**真正参与交换的格**
（`0 < solid < 1` 且 `rhos > tol`）做体积积分：

| 量 | ax (`axisym_dyn_bwsolid`) | 3D (`three_d_dyn_euck`) |
|---|---|---|
| 混合格数 | 281 | 10138 |
| 混合体积 | 9.9306e-06 m³ | 1.0138e-05 m³ |
| Σ h·A·V [W/K] | **1.7160** | **1.7160** |
| Σ c_f·V [J/K] | 5.4856e-03 | 5.7235e-03 |
| Σ c_s·V [J/K] | **9.7300** | **9.7300** |
| Σ radiation_surface·V [m²] | 4.795896e-07 | 4.795895e-07 |
| c_s / c_f | 1773.7 | 1700.0 |

⇒ 面积簿、固相容量簿、辐射面积簿**在体积积分意义下逐位相同**（4 位有效数字），气相容量差 4.3 %
（混合格份额的离散差）。所以 §8.6 里「3D 交换给固相 1.83×」**不能再用簿的差异解释**：同样的
Σh·A·V 与同样的 Σc_f·V 在两侧，能差出 1.83× 的只能是**逐格分布 + 气相反馈**——3D 盒子里气体绕球
流动、ax 窄管是环隙上行，两侧气相停留时间/边界层不同（实测 3D 气在 +0.8 mm 处比 ax 热 26 K），
而 `analytic_exchange_heat` 的驱动量正是这个 dT。

**因此下一步改口径**：不再做簿的考古，改做**几何匹配对**——把 3D 盒子收敛到与 ax 窄管同半径的
横截面（或把 ax 的域长/半径改成 3D 盒的等价体表比），再比同一深度的阶梯。历史证据支持这条路：
106 mm 盒 vs nx=54 ax 管的几何匹配对在 32 s 时 ΔTS_center ≤ 0.02 K、ΔTS_surface +16.9…+52.9 K，
而 53 mm 盒的深部差是 +23…27 K。

### §8.6.2 canonical 三腿重跑：2026-10-09 那份基线报告作废

`tests/docs/experiments/ax_3d_pyrolysis_parity_2026-10-09.md` 记的 3 mm 球 / 16 mm 域 / 20 s 三腿
（ax_off 584.66 / ax_on 584.32 / 3D 582.63 K）今天**原样重跑对不上**：

| 腿 | 配置 | t=20 s TS_center | wall |
|---|---|---|---|
| ax_off | `configs/_parity20261115_ax_off.yaml` | 511.06 K | 290 s |
| ax_on | `configs/_parity20261115_ax_on.yaml` | 511.06 K | 208 s |
| 3D | `configs/_parity20261115_three_d.yaml` | **644.25 K** | 1261 s |

wood 全局积分 t=20 s：ax `4.5238721214e-05` vs 3D `4.2478364776e-05` kg（−6 %）。

- 复制品由 `_tmp/mk_parity_canonical.py` 从 `configs/thick_particle_ax_dt5e4.yaml`、
  `..._pysrc.yaml`、`configs/thick_particle_3d_axmatch.yaml` 逐字生成，只改四组输出路径到
  `runs/parity_2026-11-15/<tag>/{field,snapshot.yaml,sampling}`，三份 `--check-config` PASSED。
- 两个方向都漂了：ax −73 K、3D +61 K。⇒ 那份报告只能当历史，**不能再当「一致」的证据**；
  该算例辐射关闭、表面靠气固交换供热，20 s 时 Fo≈0.76，两侧都远低于 873 K 属预期，所以
  「谁对」只能靠同深度阶梯判，不能靠解析直觉。
- 待办：给 canonical 对补沿球心线的阶梯探针；重点查 ax `thermalSolid: fixedValue 873` 的盖章时序
  （`ax_3d_pyrolysis_parity_2026-10-09.md` §5 记过「`init_simulation()` 之后设 `wall` 会静默关掉
  `thermalSolid: fixedValue`」）。


## §8.7 2026-11-15（四）：残差逐条归零 —— 账簿/物性/外壳/时间步/对流全部排除，剩 +10 K 落在标量扩散离散

§8.4–§8.6 之后 30 s 表面差是 +15.4 K（同 eucken 律、同 dynamic 黏度、同 band 簿）。本节把它拆开：
一条腿加 60 s，四条便宜的对照腿逐条排除。

### 8.7.1 60 s 同口径对（`runs/park6_probe60s/{axisym_dyn_bwsolid,three_d_dyn_euck}`）

| 场 | 位置 | ax [K] | 3D [K] | Δ |
|---|---|---|---|---|
| TS | 表面 cut cell | 573.77 | 593.65 | **+19.88** |
| TS | 深 2.2 mm | 488.82 | 520.87 | **+32.05** |
| TF | 气 +0.8 mm | 604.65 | 626.42 | +21.77 |
| TF | 气 +17.8 mm | 798.05 | 787.53 | −10.52 |

同一份 CSV 里 30 s 行复现到 5 位（491.50 / 418.37 / 774.14）⇒ 判据台确定性。缺口随时间略增
（表面 +15.4 → +19.9 K），球心 30 s 仍只差 +0.10 K。

### 8.7.2 五条排除

| # | 对照 | 做法 | 结果 | 判定 |
|---|---|---|---|---|
| 1 | 外壳体积 | ax 半径 26.5 → 30 mm 等面积圆 | 表面 573.77 → 567.98 K（**−5.8 K**） | 方向相反，排除 |
| 2 | 时间步 | ax DT 2.5e-3 → 2e-3（子步 m 2→1） | 573.77 → 573.94 K（**+0.17 K**） | 排除 |
| 3 | 子步上限 | 钉 m=1 的 A/B | 60 s 读数 **NaN**（越 CFL） | `ceil(4 d_lu)` 是稳定性边界 |
| 4 | 对流 | 六面全 879 K wall（无穿透流） | 表面差 +15.4 → **+10.2 K** | 只值 ~5 K |
| 5 | 账簿/物性 | e-08 体积积分 + e-06 同律探针 | Σh·A·V、Σc_s·V、辐射面积簿逐位相同；cp/k/D/mu 5 位相同 | 排除 |

静止对（#4）的完整阶梯（`runs/park6_probe30s/{axisym_quiescent,three_d_quiescent}`）：

| 场 | 单元 | ax 静止 | 3D 静止 | Δ 静止 | Δ 有流 |
|---|---|---|---|---|---|
| TS | 162 表面 | 495.69 | 505.91 | **+10.22** | +15.39 |
| TS | 160 深 2.2 mm | 400.81 | 427.50 | +26.69 | +27.36 |
| TF | 163 气 +0.8 mm | 551.01 | 578.84 | +27.83 | +26.04 |
| TF | 180 气 +17.8 mm | 835.03 | 834.70 | **−0.33** | −9.43 |

格式内部的对流效应（静止 − 有流）：ax **+19.58 K** 表面 / +9.80 K 深部；3D **+14.41 K** / +9.13 K ——
两侧都靠穿透流吹冷近壁气，ax 的环隙把全部流量挤过 13.8 mm 缝隙所以被吹得更冷。

### 8.7.3 剩下的唯一结构差异

ax 的标量扩散是**显式径向 FV + 子步 `m = ceil(4·d_lu)` = 2**（每级 d_lu≈0.135，
`src/LBM/LBM_ax/_io.py::_scalar_substep_counts_recompute`）；2D/3D 是 **BGK 单步**（d_lu≈0.27，
无子步）。两者收敛到同一扩散方程，但在 d_lu≈0.27 上 BGK 的时间截断误差更大，而且 ax 的 DT 减半
不会改变每级 d_lu（m 跟着翻倍），只有 3D 的 d_lu 会随 DT 变小 —— 这正是 #2 里 ax 对 DT 不敏感、
而两侧仍差 10 K 的解释。

判定腿：3D 在 `DT=1.25e-3`（d_lu=0.135，与 ax 每级同窗）跑 30 s，
`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck_dt125.yaml` →
`runs/park6_probe30s/three_d_dt125/T879`。若表面差从 +15.4 K 收到几 K，则残差是**离散误差**（可在
2D/3D 标量输运里补子步，或把判据钉在 d_lu≤0.135 的窗口上）；若仍是 +15 K，则残差在交换热的局部
驱动量（cut-cell 的 dT 取样），下一步查 `analytic_exchange_heat` 在 cut cell 里的体积权重。

### 8.7.4 新增可复现件

`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe60s_dyn_bwsolid.yaml`、
`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe60s_dyn_euck.yaml`、
`..._probe60s_r30.yaml`（ax 等面积圆）、`..._probe60s_dt2e3.yaml`（ax 子步窗）、
两份 `*_quiescent.yaml`（六面 wall）、`..._dyn_euck_dt125.yaml`（3D 半 DT）；
60 s 驱动 `_tmp/run_60s.ps1`，静止驱动 `_tmp/run_q3d.ps1`，日志在
`tests/docs/experiments/park6_3d_2026-11-01/logs/{p60_*,q_*,dt125_3d.log}`。

## §8.8 2026-11-15（五）：判决表落地 —— 60 s 同口径对一表读完（物种/转化率/中心/表面/深部）

`scripts/experiments/compare_park6_judge150.py`（新，`a3f041c0` 入库，自带 4 条 NO TEETH 腿：
缺目录 / 缺时刻 / 两腿逐位相同 / 一个字段都读不到）把以前要手抄的五张 CSV 折成一表：

```bash
.venv\Scripts\python.exe scripts/experiments/compare_park6_judge150.py --times 30 60 \
    --side ax=runs/park6_probe60s/axisym_dyn_bwsolid/T879 \
    --side 3d=runs/park6_probe60s/three_d_dyn_euck/T879
```

### 8.8.1 读数（879 K / 53 mm 开盒 / 同 eucken 律 + 同 dynamic 黏度 + 同 band 簿 + darcy 1e7）

| 量 | 30 s ax | 30 s 3D | Δ | 60 s ax | 60 s 3D | Δ |
|---|---|---|---|---|---|---|
| wood [kg] | 0.00540552 | 0.00540548 | −4.0e-8 | 0.00538805 | 0.00536333 | −2.5e-5 |
| char [kg] | 1.52e-10 | 2.81e-10 | +1.3e-10 | 1.24e-7 | 4.70e-7 | +3.5e-7 |
| syngas [kg] | 2.00e-8 | 1.61e-8 | −3.9e-9 | 1.355e-5 | 1.887e-5 | +5.3e-6 |
| tar [kg] | 1.40e-8 | 1.73e-8 | +3.3e-9 | 3.937e-6 | 5.118e-6 | +1.2e-6 |
| TS_center [K] | 305.58 | 305.34 | **−0.23** | 324.27 | 323.69 | **−0.58** |
| TS_surface [K] | 476.11 | 491.50 | **+15.39** | 573.77 | 593.65 | **+19.88** |
| TS_i160（深 2.2 mm） | 391.01 | 418.37 | +27.36 | 488.82 | 520.88 | +32.05 |
| TF_i180（气 +17.8 mm） | 783.57 | 774.14 | −9.43 | 798.05 | 787.53 | −10.52 |
| conversion X [%] | 0.001 | 0.001 | ±0.001 | 0.324 | 0.781 | +0.457 |

`TF_surface` 一行故意不进口径表：3D 的探针在 `z=0.1629` ⇒ 格 163（球外 0.8 mm 自由气），ax 的
`[0, 0.162]` ⇒ 格 162（表面 cut cell 内的间隙气），两者**不同深度、不同相**，差 +53…+70 K 是
探针错位而不是物理（§8.4 已记）。判「一致」只用：`TS_center`、同深度固相、`X` 与物种存量。

### 8.8.2 读法

1. **球心一致**：−0.23 K（30 s）/ −0.58 K（60 s），相对 0.07–0.18 %。球心是纯导热通道，说明固相
   导热系数、固相热容、初始场与几何度量两侧**没有差异**。
2. **固相壳层偏热**：表面 +15.4 → +19.9 K（3.2–3.5 %），深 2.2 mm +27.4 → +32.1 K。符号一致、
   随时间缓慢增长（5 s +7.1 → 45 s +18.1 K，`TS_surface_point.csv` 逐秒对齐）。
3. **转化率在 60 s 前不可判**：X 都 < 1 %，差的 0.46 pp 相对值大但绝对值小于点火前的判据噪声；
   150 s 判决腿（`runs/park6_judge150/axisym` ax 已完：X=40.7 %、TS_center 504.14 K）才是验收点。
   3D 侧 60 000 步正在跑（`runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity`），到 150 s 后
   同一条命令换两个目录即可补全该表。
4. **气相远端偏冷**（−9.4 / −10.5 K）而近壁偏热：3D 盒的四个侧壁在 13.8 mm 处（面积 +27 %）把
   近壁气加热得更多，同时穿透流把远端气吹得更冷 —— 这与「交换热 ∝ 近壁 dT」的通道一致，也是
   目前唯一还没被开关定价的一项（`..._dyn_euck_adiab.yaml`：四侧壁 `thermalFluid: zeroGradient`，
   `--check-config` 已 PASSED，待跑）。

### 8.8.3 已排除通道清单（累计，全部带读数）

| 通道 | 怎么排除 | 值 |
|---|---|---|
| 气相物性（cp/k/D/μ） | `probe_gas_props.py` 两侧 305/500/879 K 逐位对照 | 5 位相同 |
| 气相容量账（eps） | 3D 自身 A/B + ax 控制腿 | −23.3 K / 20.1 K |
| 交换面积簿 Σh·A·V | `probe_exchange_book.py` 体积积分 | 1.7160 W/K 两侧相同 |
| 固相容量簿 Σc_s·V | 同上（初始化时刻） | 9.7300 J/K 两侧相同 |
| `capacityReference`（冻结 rhos_ref vs 瞬时 rhos） | 全部 park6 配置都**没有**该键；ax 内核读 `rhos[i,j]`（`src/LBM/LBM_ax/_step_sources.py:1436`），3D 读 `volumetric_heat_capacity_solid` 的默认分支（瞬时 `rhos`） | 两侧同为瞬时 ⇒ 不是时间增长项 |
| 辐射带总量/面积/深度 | 两侧日志 `gain/area/depth_max` 逐位 | 0.236621 / 0.0020268 m² / 0.0122 vs 0.0125 m |
| 外壳尺寸 | ax 等面积 r=30 mm | −5.8 K（方向相反） |
| 时间步 / 子步窗 | ax DT 2.5e-3→2e-3；钉 m=1 则 NaN | +0.17 K |
| 标量扩散截断 | 3D DT 半 | +0.99 K（方向相反） |
| 对流 | 六面 wall 静止对 | 差 15.4→10.2 K |

## §8.9 2026-11-15（六）：150 s 判决 —— 同口径下表面 +151 K / 转化率 +12.4 pp，且 879 K 闭环判据被证伪

同口径对（879 K / 53 mm 开盒 / eucken 律 + `basis: dynamic` + band `solid` 簿 + darcy 1e7 + eps 账 +
出生焓）跑满 150 s：ax `runs/park6_judge150/axisym/T879`（≈450 s 墙钟、373 MLUPS）、
3D `runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879`（5264 s、60 000 步、10.27 MLUPS、GPU ≤ 58 °C）。

读表命令（`scripts/experiments/compare_park6_judge150.py`，CORE 缺列即 exit 2）：

```
.venv\Scripts\python.exe -X utf8 scripts\experiments\compare_park6_judge150.py --times 60 100 150 ^
  --side ax=runs\park6_judge150\axisym\T879 ^
  --side 3d=runs\park6_3d_2026-11-01_parity\park6_T879_3d_parity\T879
```

| 量 | 60 s ax | 60 s 3D | 100 s ax | 100 s 3D | 150 s ax | 150 s 3D | Δ@150 s |
|---|---|---|---|---|---|---|---|
| wood [kg] | 5.38805e-3 | 5.36333e-3 | 4.91723e-3 | 4.56926e-3 | 3.20501e-3 | 2.53329e-3 | −6.72e-4 |
| char [kg] | 1.24e-7 | 4.70e-7 | 6.81e-6 | 1.88e-5 | 1.2917e-4 | 3.5275e-4 | +2.24e-4 |
| syngas [kg] | 1.355e-5 | 1.887e-5 | 1.985e-4 | 1.382e-4 | 2.9206e-4 | 1.8918e-4 | −1.03e-4 |
| tar [kg] | 3.937e-6 | 5.118e-6 | 5.148e-5 | 3.827e-5 | 8.42e-5 | 2.019e-5 | −6.40e-5 |
| TS_center [K] | 324.27 | 323.69 | 397.17 | 400.90 | **504.14** | **512.09** | **+7.96** |
| TS_surface [K] | 573.77 | 593.65 | 636.39 | 659.93 | **673.32** | **824.34** | **+151.02** |
| TF_surface [K] | 572.96 | 626.42 | 625.23 | 654.14 | 654.70 | 844.74 | +190.04（探针口径不同，见 §8.8） |
| X [%] | 0.324 | 0.781 | 9.034 | 15.471 | **40.71** | **53.14** | **+12.43 pp** |

表面差的时间轨迹（`TS_surface_point.csv` 逐秒对齐）：5 s +7.14 → 15 s +11.20 → 30 s +15.39 → 45 s +18.14 →
60 s +19.88 → 75 s +20.52 → 90 s +21.49 → 105 s +25.25 → **150 s +151.02 K**。缓慢爬升到 ~105 s，X 越过
40 % 后跳变 ⇒ 反馈放大，不是账簿差。

两条新排除：

| 通道 | 怎么测 | 值 | 结论 |
|---|---|---|---|
| 进气质量流（3D 入口面积 +27 %） | ax 入口 0.01 → 0.01273 m/s 配平同一质量流（`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_u127.yaml`，wall ≈450 s） | 150 s 表面 673.32 → **671.26 K（−2.06 K）**、X 40.71 → 41.40 %、球心 +0.51 K | 方向相反、量级 ~2 K ⇒ 排除 |
| 闭环（封闭炉膛）假设 | §8.3 预登记判据：开盒 150 s `TS_surface` > 780 K ⇒ 证伪 | 实测开盒 3D = **824.34 K** | **闭环假设证伪**；它至多解释 30 % 量级（见 §7.25.x 的 31.5 s 对照） |

机制（同深度）：150 s 时 ax 的 `TF` 从 +17.8 mm 的 760.3 K 降到 +0.8 mm 的 663.2 K（球后气体被球冷却），
3D 则是 787.5 → 844.7 K（球后气体被球加热）⇒ `analytic_exchange_heat` 的驱动量 `TF−TS` 在 3D 为正
（844.7 vs 824.3）、在 ax 为负（663.2 vs 673.3），即交换在 3D 加热壳层、在 ax 轻微冷却壳层。盒形绕流
有回流区、窄环隙没有 ⇒ **流动拓扑差**，不是系数差（物性/面积/容量/辐射簿两侧已逐位相同，§8.8）。

**负结果 6（订正：不是死锁，是首次启动的 nvrtc JIT）**：`faulthandler.dump_traceback_later` 抓到
程序停在 `taichi/lang/kernel_impl.py:969 launch_kernel`（调用栈 `LBM3D/_evolution.py:198 step`），
而 GPU 显存已分配、利用率 0 % —— 即首次 launch 的 PTX 编译。同一份 48 格盒（新网格尺寸）：
40 步用 985 s（其中 ~870 s 是 JIT），紧接着 2000 步只用 313 s（0.156 s/步）⇒ **改网格尺寸的首次
启动要预留 ≥15 min，不能当卡死**。原先记的「侧壁绝热腿卡死」因此改判为「未等够」；但 `radiation: false`
那条 ax 腿（40 min 无任何输出、CSV 全 0 字节）仍无法用 JIT 解释，继续留在负结果清单里。

原始记录（`thermalFluid: zeroGradient` 侧壁腿停在 t=0）：`configs/park6_3d_2026-11-01/parity/
T879_park6_3d_probe30s_dyn_euck_adiab.yaml`（只把四侧壁 `fixedValue 879` 换成 `zeroGradient`）
`--check-config` PASSED，但启动后停在 `t(LU)=0 ... Total:78.55s`，随后 12 分钟内 GPU 0 %、CPU 单核持续
占用（318 → 458 s）、CSV 只有 t=0 一行 ⇒ 与「负结果 5（`radiation: false`）」同一签名（主机侧卡住，
不是编译慢；正常 3D 腿编译 78 s 就出 step）。已 kill。**因此「四侧壁面积 +27 % 值多少 K」这条通道
无法用边界开关定价**；它只能由「盒形绕流 vs 环隙绕流」的流场对照（周期/对称侧壁）来定价，属单独立项。

## §8.10 2026-11-15：等流通面积 48 mm 盒（负结果）——横截面不是残差的驱动，壁距才是

动机：150 s 同口径对留下 `TS_surface` +151 K。既然账簿、物性、辐射、进气质量流都已排除，
剩下最可疑的是「方管 53×53 与 26.5 mm 圆管」的横截面差（入口面积 +27 %）。

做法：把 3D 盒换成 **48 mm** 见方（`_tmp/probe3d_box48_30s_clean.yaml`，球心移到 0.024，
全体探针 x/y 一并移动；输出树 `runs/park6_probe30s/three_d_box48_30s`）：
入口面积 48² = 2304 mm² vs ax π·26.5² = 2206 mm²（+4.4 %），球纬度处流通面积 1797 vs 1698 mm²（+5.8 %）。

结果（30 s 同深度阶梯，`compare_park6_depth_ladder.py`，正号 = 3D 更热）：

| 量 | ax（26.5 mm 管，壁距 13.8 mm） | 48 mm 盒（壁距 11.3 mm） | 53 mm 盒（壁距 13.8 mm） |
|---|---|---|---|
| TS 表面（i162） | 476.11 | 501.40 (**+25.3**) | 491.50 (+15.4) |
| TS 深 2.2 mm（i160） | 391.01 | 424.78 (**+33.8**) | 418.37 (+27.4) |

⇒ 把横截面积对齐（+27 %→+4 %）**没有**收窄残差，反而从 +15.4 K 涨到 +25.3 K。原因是 48 mm 盒把
**壁距**从 13.8 mm 压到 11.3 mm，而 53 mm 盒的壁距本来就与 ax 相等（26.5−12.7 = 13.8 mm = 26.5−12.7）。
所以在「方管 vs 圆管」这一族里，**壁距是主导参数，面积不是**；53 mm 盒已经是壁距匹配的那个点，
+15.4 K（30 s）就是该口径下的真残差，不能再靠改盒尺寸消掉。

同类负结果：更早的 `bandVolumeWeighting: cell`（3D 上 NaN）、`radiation: false`（ax 卡死）、
`viscosity.basis: kinematic`（只值 4 K）、`bandAbsorption`（总量两侧相等）。

## §8.11 2026-11-15：速度探针排除「3D 近壁气停滞」——同一点 3D 只慢 7.5 %，温度却高 26 K

动机：30 s 时 3D 的 `TF_i163`（球顶外 0.8 mm）比 ax 高 26 K，而 150 s 高 190 K。若 3D 盒的
角区回流让近壁气「停在那儿被 879 K 壁面烘热」，就能解释温度差。因此给两侧同一批格加 `umag`/`vz`
点探针（`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe30s_u.yaml` 与
`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_u.yaml`，各 25 个点项，均
`--check-config PASSED`；驱动 `_tmp/run_u_pair.ps1`，wall 102 s / 1115 s，GPU ≤ 67 °C）。

30 s 速度对比（m/s）：

| 位置 | ax `umag` | 3D `umag` | 3D/ax |
|---|---|---|---|
| 表面切格 i162 | 2.427e-03 | 1.911e-03 | 0.79 |
| 球顶外 0.8 mm i163 | 3.026e-03 | 2.798e-03 | 0.92 |
| +2.8 mm i165 | 7.323e-03 | 8.982e-03 | 1.23 |
| +7.8 mm i170 | 1.970e-02 | 2.690e-02 | 1.37 |
| +17.8 mm i180 | 3.555e-02 | 4.672e-02 | 1.31 |

⇒ 近壁（0.8 mm）3D 只慢 7.5 %，而那里的气温高 26 K；更远处 3D 反而**更快** 30 %。
「停滞导致过热」因此不成立：**流场速度量级一致，温度差不是速度差直接造成的**。
同时 `vz_i163` = `umag_i163`（2.7975e-03）⇒ 该点流动纯轴向，没有横向涡。

结论：残差落在壳层能量簿的**逐格分配**上（band 沉积 3500 个切格 vs 84 个环格、
切格 `V_solid` 与面元面积之比），而不是流场拓扑。下一步只能做逐格能量审计（诊断 kernel 后处理，
两侧同口径），这是唯一剩下的可量通道。

## §8.12 2026-11-15：残差归因到「切格壳层的面/体比」——band 面积逐位相同，但 3D 的 A/V_s 加权高 41 %

新探针 `scripts/experiments/probe_shell_energy_book.py`（静态，无时间推进；只读初始化后的
`solid` / `radiation_surface`，按格式度量 `2πr·dx²` 或 `dx³`）给出：

| 量 | ax（27×300） | 3D（53×53×300） |
|---|---|---|
| 混合格数（0<solid<1） | 281 | 10138 |
| Σ band 面积 A [m²] | 4.795896e-04 | 4.795895e-04 |
| Σ 固相体积 V_s [m³] | 5.148149e-06 | 5.148148e-06 |
| ΣA / ΣV_s [1/m] | 93.158 | 93.158 |
| **按面积加权的 A/V_s 均值 [1/m]** | **292.4** | **413.2** |
| 带面积格上的 A/V_s 上界 [1/m] | 329.1 | 451.5 |

解读：两本的**总量逐位相同**（面积、固相体积、比值都到 6 位），差的是**分配**——
同样 0.48 mW 量级的带面积，在 3D 上落在「每单位面积对应的固相厚度更薄」的切格里
（A/V_s 即 1/厚度 的倒数度量，加权均值高 41 %）。band 的首步温升
`dT_i ≈ P_i·dt/(ρ_s c_s V_s,i)`、气固交换速率 `h·A_i/V_s,i` 都正比于这个比值，
所以 3D 的壳层在同等热量下**升温更快、与气体交换更猛**，这就是 30 s 表面 +15.4 K、
150 s 放大到 +151 K 的源头。

判定：这不是账簿缺陷（总量相同），而是**切格离散化**（PLIC 面元 vs ax 环格）在 DX = 1 mm 上
的属性；它应随网格加密收敛。要真正压平，只能在 3D 侧加密（0.5 mm 需 ~6.7 M 格，8 GB 上不可行）
或把判据改为不依赖壳层单点温度的量（球心 / 深部 / 转化率）。

### 负结果 7：ax 窄管算例改网格即失稳

为测 ax 自身的网格误差，跑了 DX = 5e-4（DT 1.25e-3）与 DX = 2e-3（DT 2.5e-3）两个变体：
两者都在**头 500 步内**在 `(0,0)` 的径向分量上出 NaN（`[NANCHECK step=400] V: NaN/Inf at (0,0) comp=0`，
2 mm 版本 step=100 即 NaN），而 DX = 1e-3 的原配置 60 000 步稳定。⇒ ax 窄管 park6 配置对网格敏感，
「用 ax 的网格收敛来给残差定价」这条路需要先做稳定性研究，本轮先登记。

## §8.13 2026-11-15：干预实验证明 A/V_s 通道是**因果**——3D 带吸收层加厚 40 %（总功率不变）把表面从 +15.4 K 压到 −12.1 K

§8.12 的 41 % 只是相关性，要证明因果必须做干预：**总带功率保持不变**，只把吸收层加厚，
让同样的能量落到更多固相体积上。

- 配置：`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck_lam21.yaml`
  （由 `_tmp/mk_3d_lam21.py` 生成，仅改两行：`bandThickness: 0.0015 → 0.0021`、
  `emissivity: 1.0 → 0.751`；树 `runs/park6_probe30s/three_d_lam21/T879`；wall ≈ 15 min）
- 为什么这样配：`G(λ) = 1 − exp(−a_s·λ)`，`a_s = 180 1/m` ⇒ `G(1.5 mm) = 0.236621`、
  `G(2.1 mm) = 0.314769`；取 `ε = 0.751` 使 `ε·G = 0.236406`，与基准 `1.0 × 0.236621`
  只差 **−0.09 %** ⇒ 总功率守恒，变的只是体积分配。
- 日志自证（`tests/docs/experiments/park6_3d_2026-11-01/logs/pp_3d_lam21.log` 与
  `pp_3dprobe30_dyn_euck.log` 的 `band radiation book` 行）：
  `gain=0.314769`（vs 0.236621）、`cells=3500 → 4428`（+27 %）、`area=0.00202682992 m^2`（**不变**）。

| 量（t=30 s） | ax | 3D λ=1.5 mm, ε=1.0 | 3D λ=2.1 mm, ε=0.751 | 干预前后差 |
|---|---|---|---|---|
| TS 表面（cell 162） | 476.11 | 491.50（+15.40） | **464.01（−12.10）** | **−27.50 K** |
| TS 深 2.2 mm（160） | 391.01 | 418.37（+27.36） | 402.60（+11.59） | −15.77 K |
| TF 表面（162） | 477.83 | 499.64（+21.81） | 475.39（−2.44） | −24.25 K |
| TF +0.8 mm（163） | 521.60 | 547.64（+26.04） | 528.73（+7.13） | −18.91 K |
| TF +2.8 mm（165） | 598.81 | 613.32（+14.51） | 601.50（+2.69） | −11.82 K |
| TF +7.8 mm（170） | 698.41 | 697.92（−0.49） | 691.65（−6.76） | −6.27 K |
| TF +17.8 mm（180） | 783.57 | 774.14（−9.43） | 771.02（−12.55） | −3.12 K |

三条判定：

1. **因果成立**：总功率守恒（−0.09 %）而表面降 27.5 K、深部降 15.8 K、近壁气降 18.9 K；
   降幅与 §8.12 的 A/V_s 差（+41 %）同量级，且与 30 s 残差（+15.4 / +27.4 / +26.0）方向、
   深度排序完全一致。**残差不需要任何新账簿项来解释。**
2. **零穿越点**：按表面差线性内插（λ=1.5 ⇒ +15.40；λ=2.1 ⇒ −12.10），零点在
   `λ ≈ 1.84 mm` ⇒ 两套口径的「等效吸收厚度」相差约 20 %。这是离散化属性，不是算错的物理。
3. **判据口径的实际含义**：把 3D 的带层调到与 ax 相同的「单位面积固相体积」后，
   全阶梯进入 **±12.1 K**（表面 −12.1、深部 +11.6、近壁气 +7.1）。也就是说
   DX = 1 mm 上两格式的可比性上限就在 10 K 量级，而这个量级由壳层离散主导。

与 §8.11（速度）、§8.9（质量流）、§8.10（盒尺寸）合起来：残差的三条候选通道里，
**壳层体积分配是唯一被干预证实的主因**；盒形横截面、进气面积、近壁流速都只值几 K。

## §8.14 2026-11-15：六温度同口径表开张 —— 633 K 的 30 s 表面对齐到 0.9 %（+3.18 K）、球心 0.02 %（−0.07 K）

配对生成器 `scripts/experiments/make_park6_short_pair.py --tag T{T} --end 30` 从两份 150 s 同口径
孪生（ax `T{T}_park6_dar1e7_e150_narrow.yaml`、3D `parity/T{T}_park6_3d_parity.yaml`）只改四样：
`endTime`、`name`、三条 `path:`、一条 `output_dir:`；断言「四路输出全部改写」与「采样条目数不变」，
避免 2026-11-15 那次共享输出路径事故。生成 6 对（T633/T688/T736/T783/T831/T879，`endTime: 30.0`），
产物为 `configs/park6_ax_dar1e7_2026-11-02/T{T}_park6_dar1e7_probe30s_judge.yaml` 与
`configs/park6_3d_2026-11-01/parity/T{T}_park6_3d_probe30s_judge.yaml`，树 `runs/park6_six/`。

**已测（t = 30 s，同口径：eucken + dynamic Sutherland + `bandVolumeWeighting: solid` +
`fluidCapacityVolumetric` + `pyroMassSourceEnthalpy` + darcy 1e7）**

| T [K] | ax TS_surface | 3D TS_surface | Δ [K] | Δ% | ax TS_center | 3D TS_center | Δ [K] |
|---|---|---|---|---|---|---|---|
| 633 | 363.906 | 364.552 | **+0.65** | **+0.18 %** | 305.178 | 305.111 | −0.067 |
| 688 | 382.908 | 385.148 | +2.24 | +0.59 % | 305.242 | 305.148 | −0.094 |
| 736 | 402.180 | 406.488 | +4.31 | +1.07 % | 305.308 | 305.188 | −0.120 |
| 783 | 423.644 | 430.704 | +7.06 | +1.67 % | 305.384 | 305.232 | −0.152 |
| 831 | 448.374 | 459.112 | +10.74 | +2.39 % | 305.473 | 305.284 | −0.189 |
| 879 | 476.112 | 491.501 | **+15.39** | **+3.23 %** | 305.576 | 305.344 | −0.232 |

**口径更正（2026-11-15 晚）**：上表第一版（0.88 % → 3.2 %）里 ax 侧**漏了 `bandVolumeWeighting: solid`**
——3D 必须 `solid`（`cell` 会 NaN，见 e-03），而 ax 的 `_e150_narrow` 父配置不带该键，于是那一版比的是
两本不同的带簿。生成器 `make_park6_short_pair.py` 现已**主动给 ax 补上该键并断言两侧各恰好一条**，
ax 六条腿用 `--arch cpu` 重跑（各 ≈95 s）。补上后 ax 表面温度上升 2.5–3.6 K（633 K：361.372→363.906；
879 K：467.127→476.112），差值随之收紧到 **+0.18 %…+3.23 %**。

读法：
- **温差随温度单调、且近乎线性**（每 50 K 约 +0.18 pp），与 §8.13 的切格壳层机制一致——伪差正比于
  band 首步温升，而首步温升 ∝ `T⁴ − T_amb⁴`；
- **球心差 −0.07…−0.23 K（−0.02 %…−0.08 %）**，符号稳定为「3D 略冷」，说明内部导热与容量账已对齐到
  1e-3 相对量级，不是靠两处误差抵消；
- 30 s 时六个温度里只有 879 K 起了微量热解（X 0.001 %），所以这张表量的是**纯传热**，不含反应模型差异。

汇总工具：`scripts/experiments/summarize_park6_six.py --end 30 --time 30 --tags T633,T688` 直接读两侧采样树
出表；缺一侧或某侧在该时刻没有样本时 `exit 2`（NO TEETH），不会补数。

## §8.15 实验时程（150 s）同口径对 @633 K：表面 +1.59 %、球心 +1.47 %，无反应反馈

前面的判据都在 30 s 上做，而战役的实验时程是 150 s。633 K 这一档在 150 s 内**几乎不热解**
（两端 X 都是 0.001 %），所以它是「纯传热 + 长时程」的隔离实验：若 30 s 的 0.18 % 在 150 s 放大，
这里能看到放大速率；若放大只发生在高温，则说明放大来自反应反馈而不是热账簿。

配置与树（`make_park6_short_pair.py --tag T633 --end 150` 生成，四 sink 全在各自树下）：

| 侧 | 配置 | 树 | 墙钟 |
|---|---|---|---|
| ax | `configs/park6_ax_dar1e7_2026-11-02/T633_park6_dar1e7_probe150s_judge.yaml` | `runs/park6_six/T633_ax150/T633` | 416 s |
| 3D | `configs/park6_3d_2026-11-01/parity/T633_park6_3d_probe150s_judge.yaml` | `runs/park6_six/T633_3d150/T633` | 5 362 s |

`compare_park6_judge150.py --times 30 60 100 150`：

| t [s] | TS_center ax | 3D | Δ [K] | TS_surface ax | 3D | Δ [K] | Δ% |
|---|---|---|---|---|---|---|---|
| 30 | 305.178 | 305.111 | −0.067 | 363.906 | 364.552 | +0.646 | +0.18 % |
| 60 | 311.701 | 311.486 | −0.215 | 403.626 | 405.467 | +1.841 | +0.46 % |
| 100 | 339.053 | 340.902 | +1.849 | 442.503 | 447.038 | +4.536 | +1.02 % |
| 150 | 385.139 | 390.805 | **+5.666** | 479.618 | 487.223 | **+7.606** | **+1.59 %** |

读法（三条，都可复核）：

1. **两个场同向、单调、无跳变**：球心从 −0.07 K（30 s）走到 +5.67 K（150 s），表面从 +0.65 K 走到
   +7.61 K；没有 879 K 那种「105 s 之后突然起飞」。⇒ 放大需要反应反馈，633 K 不提供。
2. **150 s 的相对差 1.5 %**，与 §8.13 的壳层 `A/V_s` 机制同量级（面积加权的 41 % 差 ⇒ 壳层温升偏高
   ~1 %/100 s 量级），且与 30 s 的六温度表（+0.18 %）沿同一条曲线。
3. **转化率两端都是 0.001 %**，char/syngas/tar 都在 1e-11…1e-8 kg（噪声量级，不可比）⇒ 这一对**不是**
   反应模型的比较，是热账簿的比较。

对照 879 K/150 s（§8.9）：表面 +151 K（+22.4 %）、X +12.4 pp。把两档并排看，结论是
**「低温长时程 1.5 %、高温长时程 22 %」不是同一个缺陷的两个脸**，而是同一个壳层伪差经反应反馈放大
（辐射在高温是负反馈，§e-16；交换是正反馈，§8.9 的符号翻转）。

口径：`scripts/experiments/caliber_census.py` 对这对六温度都返回 `caliber OK`（60 个差异键里 58 条结构性、
1 条同义名字、1 条被点名保留的 ax-only `/flowProperties/openZScalarBC`）。

## §8.16 表面判据在 1 mm 网格上不收敛：DX 1→0.8 mm 让 3D 表面掉 22.2 K 并翻转符号

§8.13–§8.15 的判据都建立在 `TS_surface` 上。为了验证 L18 的归因（切格壳层 `A/V_s`），做了一个 3 点
离散化实验：**保持物理物性不变，只动网格/时间步**。

| 臂 | DX | DT | D_lu / ν_lu 倍数 | TS_surface @30 s | TS_center @30 s | 来源 |
|---|---|---|---|---|---|---|
| ax | 1 mm | 2.5e-3 | 1.0 | 476.112 | 305.576 | `runs/park6_probe30s/axisym_dyn_bwsolid/T879` |
| 3D | 1 mm | 2.5e-3 | 1.0 | 491.501 | 305.344 | `runs/park6_probe30s/three_d_dyn_euck/T879` |
| 3D | **0.8 mm** | 2.5e-3 | 1.56 | **469.310** | 305.353 | `runs/park6_refine/T879_dx08/T879` |
| 3D | 1 mm | **3.9e-3** | 1.56 | **490.593** | 305.352 | `runs/park6_refine/T879_dx1_dt39/T879` |

配置：`configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_dyn_euck_dx08.yaml`（几何 0.0528 =
66 格 × 0.8 mm，球心 0.0264）与 `..._dx1_dt39.yaml`（DX 不变、DT 3.9e-3 ⇒ 7692 步）；两份 `--check-config`
PASSED，四 sink 全在各自树下（`runs/park6_refine/...`）。墙钟：dx08 约 43 min（含首次 JIT），dt39 约 13 min。

读法（三条，按可复核性排序）：

1. **时间步/格子输运数不是驱动量**：DX 不变、DT ×1.56 ⇒ 表面只掉 **0.9 K**（491.50→490.59）。
   注意这一步同时把 `D_lu` 与 `ν_lu` 放大 1.56 倍，所以「格子输运数」这条通道整体被标定为 ≈1 K。
2. **网格才是驱动量**：DX 1→0.8 mm（同样的 1.56 倍格子输运数、更细的分辨率）⇒ 表面掉 **22.2 K**
   （491.50→469.31），比 ax 的 476.11 低 6.8 K，**残差符号翻转**。⇒ 1 mm 上「3D 比 ax 热 15.4 K」不能
   当物理差；它是 `∂T_surface/∂DX ≈ −110 K/m` 这条离散误差在 20 % 加密下的一次跨步。
3. **球心是稳的**：三条 3D 臂的 `TS_center` 在 305.344/305.353/305.352 K 上互差 **0.01 K**，与 ax 差
   −0.22 K。⇒ 判据应该用球心、深部与转化率；表面温度只有在两侧都 ≤0.5 mm 时才有定量意义
   （这正是 L18 的退役条件，现在有了量级证据）。

结论（对前面几节的影响，不回写旧读数）：
- §8.14 六温度表的**表面列**应读作「1 mm 网格下的读数，带 ±22 K 级离散不确定度」；其单调性（随 T 线性
  增长）与壳层机制一致，但**绝对值**不能当作「两格式差 0.18 %…3.23 %」的物理结论。
- §8.15 的 150 s @633 K（表面 +1.59 %、球心 +1.47 %）同样受这条限制；球心那一列仍是干净的。
- §8.13 的 lam21 干预（表面 −27.5 K）证明的是**簿的敏感度**，不是「簿就是唯一原因」——加密能给出同量级的
  变化，说明壳层误差里至少有两个同量级来源（切格面积分配 + 表面温度的一阶网格误差）。

## §8.17 2026-11-15：带宽标定把点燃前的差抹平（1–6 K），点燃后仍分叉 ⇒ 残差是盒内尾流而非壳层簿

**动机**：§8.13 的 λ 扫描给出「等价吸收厚度」零点 λ ≈ 1.84 mm（3D 用 1.5 mm 时壳层面积/体积比高 41 %）。
本节把 3D 的 `bandThickness` 从 1.5 mm 改到 1.84 mm 并同步把 zone `emissivity` 1.0 → 0.83926，
使 `eps·G` 保持不变（0.236620 vs 基线 0.236621，−0.0004 %），然后跑满 150 s 与 ax 同口径对表。

配置 `configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s.yaml`（由 `_tmp/mk_lam184_150s.py`
对孪生逐行外科，改 name/三条 `path:`/`output_dir`/band 两键，五处替换逐个断言），
树 `runs/park6_lam184/T879`，wall 5405 s，GPU ≤ 75 °C；对照 `runs/park6_judge150/axisym/T879`（ax）
与 `runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879`（3D 基线 λ=1.5 mm）。

| t [s] | TS_surface ax / 3D(λ=1.5) / 3D(λ=1.84) | TS_center ax / 3D(1.5) / 3D(1.84) | X [%] ax / 3D(1.5) / 3D(1.84) |
|---|---|---|---|
| 30 | 476.112 / 491.501 / **470.699** | 305.576 / 305.344 / 305.378 | 0.001 / 0.001 / 0.000 |
| 60 | 573.771 / 593.648 / **570.564** | 324.266 / 323.690 / 323.564 | 0.324 / 0.781 / **0.480** |
| 100 | 636.393 / 659.927 / **642.787** | 397.166 / 400.895 / 398.963 | 9.034 / 15.471 / **11.994** |
| 150 | 673.320 / 824.342 / **744.869** | 504.136 / 512.094 / 508.523 | 40.709 / 53.135 / **49.813** |

三条读数：

1. **点燃前（t ≤ 100 s）带宽标定把表面差从 +15.4…+23.5 K 压到 −5.4…+6.4 K**，球心差从 +0.23…+3.7 K
   压到 −0.2…+1.8 K，X 从 2.4× 压到 1.33×（100 s）。⇒ §8.12 的切格壳层归因在**点燃前是完整的**。
2. **点燃后（100→150 s）只补回一半**：表面差 +151.0 → +71.5 K（补 53 %），X 差 +12.43 → +9.10 pp（补 27 %），
   而 3D 的 `TF_surface`（自由气 +0.8 mm）从 789 K 继续爬到 845 K。⇒ 剩下的分叉不是壳层簿。
3. **同口径下 3D 的近壁自由气在点燃后趋近 879 K 壁温**（845/879 = 96 %），而 ax 的同深度气在 150 s
   只有 655–760 K。这是**盒内尾流**（球后回流区被四面热壁加热、低入口速度 0.01 m/s 不足以冲掉）
   与 ax 环隙（连续冲洗）的几何差别，不是账簿、不是物性、不是离散。

由此得到的判据口径（与本文件 L18 一致）：跨格式比较必须在**点燃前**或**带宽/吸收厚度标定后**进行；
点燃后的 150 s 表面/转化率差属于「盒形 vs 管形」的流场拓扑，不能当作求解器缺陷来修。

**同轮修掉的两个 I/O 缺陷**（数据丢失级，详见 devlog e-30）：3D 的 VTK 导出自建目录；
`sampling.clear` 只删 CSV（此前 `safe_rmtree(output_dir)` 会把同父的 `vtk_`/`ckpt_` 一起删）。


## §8.18 2026-11-16：ax 球体填充沿 z 偏半格（F12）——表面判据两边测的不是同一格

审计收尾时用 `scripts/experiments/probe_ladder_occupancy.py`（只建场、不步进）读阶梯格的 `solid`：

| 格 | ax `solid`（修前） | 3D `solid` | 分类 |
|---|---|---|---|
| 160 | 0.600 | 0.600 | 全满多孔格 |
| **162** | **0.600（全满）** | **0.416（69 % 切格）** | 判据点 |
| **163** | **0.108** | **0.000** | 3D 已在自由气 |

`scripts/experiments/probe_sphere_placement.py` 定量：修前 ax 极线覆盖 158…163、质心 **150.5000 mm**（配置
150.0000）；球体总体积 5.1481e-06 m³ 与解析值 `4/3πR³·0.6` 五位相同 ⇒ **平移不改体积，守恒门永远看不见**。
根因：`src/LBM/GEO/_volume_fraction.py::axisymmetric_sphere_occupancy` 的轴向格写成
`z_lo = (j−0.5)·dx − zc`（节点居中），而径向格 `[i·dx,(i+1)·dx]`、`cell_weights`（`r=(i+0.5)dx`）、
采样器（`z=(k+0.5)dx`）全是格心居中。改成 `z_lo = j·dx − zc` 后：质心 **150.0000 mm**、极线最后覆盖格
**163→162**（与 3D 一致）、格 162 覆盖 **1.000→0.680**（3D 0.693，环面 vs 立方体的正当差）。

**修后重测 150 s（879 K，`runs/park6_judge150/axisym_fixgeom`，wall 464 s）**：

| t [s] | TS_surface 旧 / 新 ax | 3D（λ1.5） | 3D（λ1.84） | X 旧 / 新 ax | X 3D(1.84) |
|---|---|---|---|---|---|
| 30 | 476.112 / **472.927** | 491.501 | 470.699 | 0.001 / 0.000 | 0.000 |
| 60 | 573.771 / **569.037** | 593.648 | 570.564 | 0.324 / 0.260 | 0.480 |
| 100 | 636.393 / **637.814** | 659.927 | 642.787 | 9.034 / 8.644 | 11.994 |
| 150 | 673.320 / **676.258** | 824.342 | 744.869 | 40.709 / 40.232 | 49.813 |

读法：几何修正本身只值 1–4 K（早段 −3.2 K、后段 +3.0 K），**不是**残差主项；但它是判据合法性的前提——
修前 ax 的「表面」是全满多孔格、3D 的是 69 % 切格，热容差 32 %。修后与 λ=1.84 标定腿配对，30 s 差
**−2.2 K（−0.5 %）**，150 s 仍 +68.6 K / X +9.6 pp（点燃后盒内尾流，见 §8.17）。

门 `tests/core/test_ax_sphere_axial_alignment.py`（4 腿）已入库；种回验证：改回 `(j−0.5)·dx` ⇒ 质心腿红
（`150.5000 mm, expected 150.0000 mm`）。纪律：**ax 球体算例的旧树读数一律作废**，与新树配对前必须重跑。

## §8.19 2026-11-15（round 18）：canonical 3 mm 颗粒的 125 K 差里 90 % 是「没钉住的默认值」

§8.6.2 记过：canonical 三腿（`configs/_parity20261115_ax_off.yaml` / `..._three_d.yaml`）在 20 s 上
`TS_center` ax 511.06 vs 3D 644.25 K，差 125 K。本轮把它拆开了。

**决定性读数（4 臂 × 同一 20 s 窗口，`TS_center`，mean_temp 辐射 + 873 K 壁）**

| t [s] | ax epsON | ax epsOFF | 3D epsOFF | 3D epsON |
|---|---|---|---|---|
| 2 | 307.48 | 321.25 | 330.22 | 311.66 |
| 3 | 316.87 | 340.28 | 352.48 | 323.96 |
| 4 | 328.68 | 361.27 | 376.13 | 338.52 |
| 20 | 519.05 | 625.86 | 644.25 | 未跑（见下） |

同簿配对差：epsON **+4.2 / +7.1 / +9.8 K（+1.4 / +2.2 / +3.0 %）**；epsOFF **+9.0 / +12.2 / +14.9 K
（+2.8 / +3.6 / +4.1 %）**。⇒ 残差**与簿无关**（3–4 % 量级），而簿本身在 4 s 上把两侧各推 ~30 K。

**为什么**：canonical 两份配置都没有声明 `basic.fluidCapacityVolumetric`，于是 ax 取默认 `True`（按孔隙
体积记气相热容）、3D 取默认 `False`（按整格）。`c_f ≪ c_s` 时 LTNE 交给固相的流量 ∝ c_f，所以 ax 的表面
热流被压到 1/2.5、颗粒整体升温慢 —— 这是 125 K 里的 **~107 K**。几何半格修正只值 ~8 K（§8.18）。

**纪律（已写进 `scripts/experiments/caliber_census.py`）**：跨格式配对**必须两侧显式钉住**
`fluidCapacityVolumetric`；「两侧都没声明」的载荷默认值键现在由普查器响亮报错
（`! neither leg declares /basic/fluidCapacityVolumetric ...`，exit 1），不再因为两边一致地沉默而判
`caliber OK`。

**3D epsON 臂只跑到 4 s 就停了**：该腿在 131k 格上比同树的 epsOFF 腿慢 6–7 倍（20 min 只到 t=4 s），
不是 NaN、也不是 JIT 首启（首个进度点已出现）。同一时间窗已足够回答「残差是否随簿改变」，故停跑省 GPU；
若后续需要 20 s 的 epsON 值，需单独排一次整腿（约 2 h），并记录该慢速是否可复现。
## §8.20 2026-11-15（round 20）：把「比对一致」变成可判决的数值——容差台与三组判决

前面十几节都在拿读数互相解释，缺一件工程上最要紧的东西：**「一致」到底是多少**。本节把它写死成一台
判决台 `scripts/experiments/judge_tolerance_bench.py`（带门
`tests/misc/test_judge_tolerance_bench.py`，8 腿），并按它重判三组已有腿。

### 判据（显式容差带，写在脚本里，也可被 `--band-*` 覆盖）

| 量 | 带宽 | 理由 |
|---|---|---|
| `TS_surface` | ±20 K | 只在**两侧 ≤0.5 mm 同网格**时有物理意义；1 mm 上 `∂T/∂DX ≈ −110 K/m`（§8.16 / L18），本表把它当「趋势哨兵」而不是判据 |
| `TS_center` / 等深度 `TS_i160` | ±10 K | 球心三臂互差 0.01 K、与 ax 差 0.22 K（§8.16），10 K 是它的 40 倍余量，仍能抓 2 % 级偏差 |
| 转化率 `X` | ±2 pp | 40 % 量级上 2 pp = 5 % 相对 |
| 物种积分 | ±5 %（**低于 1e-7 kg 不判**） | 点燃前物种总量是 1e-11…1e-8 kg 的数值噪声，相对带在噪声上没有意义 |

台子自带「牙」：树缺失 / CSV 为空 / 该时刻缺样本 / 两侧三个核心量完全相同（复制树）/ 带宽退化 ⇒
**exit 2 NO TEETH**；有量出带 ⇒ exit 1 并逐条点名；全在带内 ⇒ exit 0 `VERDICT: PASS`。

### 判决 1：六温度 × 30 s（同簿、ax 侧带簿已钉）——**全 PASS**

`runs/park6_six/T{T}_ax30/T{T}` vs `runs/park6_six/T{T}_3d30/T{T}`（T633 的 3D 树是早期生成器的
`_T633` 目录，同一份数据）：

| T [K] | Δ TS_surface | Δ TS_center | Δ X | 判决 |
|---|---|---|---|---|
| 633 | +0.65 K | −0.07 K | ~0 | PASS |
| 688 | +2.24 K | −0.09 K | ~0 | PASS |
| 736 | +4.31 K | −0.12 K | ~0 | PASS |
| 783 | +7.06 K | −0.15 K | ~0 | PASS |
| 831 | +10.74 K | −0.19 K | ~0 | PASS |
| 879 | +15.39 K | −0.23 K | +0.0007 pp | PASS |

### 判决 2：T633 × 150 s（实验时程、无反应反馈、ax 已用修后几何）——**PASS**

`runs/park6_six/T633_ax150_fixgeom` vs `runs/park6_six/T633_3d150/T633`：

| t [s] | Δ TS_surface | Δ TS_center | Δ X | 判决 |
|---|---|---|---|---|
| 60 | +7.26 K | −0.15 K | ~0 | PASS |
| 100 | +10.56 K | +2.35 K | ~0 | PASS |
| 150 | **+12.90 K** | **+6.65 K** | +0.0003 pp | PASS |

### 判决 3：T879 × 150 s（反应剧烈段）——**FAIL，且失败点被点名**

`runs/park6_judge150/axisym_fixgeom` vs `runs/park6_lam184/T879`（3D 侧 λ=1.84 标定腿）：

| t [s] | Δ TS_surface | Δ TS_center | Δ X | 判决 |
|---|---|---|---|---|
| 30 | +0.87 K | −0.37 K | +0.0002 pp | PASS |
| 60 | +1.53 K | −0.65 K | +0.22 pp | PASS（物种已出带） |
| 100 | +4.97 K | +2.41 K | +3.35 pp | FAIL（X + 物种） |
| 150 | **+68.61 K** | +5.21 K | **+9.58 pp** | FAIL（表面 + X + 物种） |

### 读法（这是本节最该被引用的一段）

1. **球心在整段时程上都在带内**：30 s −0.37 K → 150 s +5.21 K（504 K 上的 1.0 %）。等深度 `TS_i160`
   在 30 s 上是 +27.4 K（出带），那是壳层切格效应（§8.12/§8.13），λ 标定后收敛到 ±6 K（§8.17）。
2. **点燃前（≤100 s）三个量都在带内**，包括 879 K；这说明「同簿 + 同几何修正」之后，两侧的热响应在
   工程意义上是一致的。
3. **点燃后（879 K、X > 40 %）才出带**，且出带的是表面温度与转化率——两者都由近壁气相温度驱动，而
   近壁气在方盒里被四面热壁加热、在圆管里被连续冲洗（§8.17 的 0.04 m/s 冲洗对照证伪了「尾流积热」，
   把原因收到开口面积差：球纬度处 3D 2302 mm² vs ax 1698 mm²，+36 %）⇒ 归因 **L19 几何**，不是账簿。
4. **不要用表面单点在 1 mm 网格上判「一致性」**：本表里 150 s 表面差 68.6 K，而同一时刻球心只差 5.2 K；
   按 L18，表面单点在 1 mm 上的离散化不确定度本身就有 ±22 K。

**证据文件**：`logs/bench_30s.txt`、`logs/bench_150s.txt`、`logs/bench_879_150s.txt`（判决台原始输出，
每行都可由脚本复算否证）。
## §8.21 2026-11-15（round 22）：六温度 150 s 的 ax 列跑齐——点火阈值画像

§8.20 的判决台把「一致」量化了，但六温度只有 30 s 的读数、150 s 只有 633 K 与 879 K 两列。本节补上
**实验时程（150 s）的 ax 全列**，因为点燃阈值附近才是两侧最容易分叉的区间。

配置由 `scripts/experiments/make_park6_short_pair.py --tag T{T} --end 150` 生成（两侧同口径：ax 侧带簿
钉 `bandVolumeWeighting: solid`、3D 侧 eucken + dynamic 黏度 + 两侧 darcy 1e7 + eps/enth 全开），
ax 六腿由 `_tmp/run_six150_ax.ps1` 串行跑完（wall 481/482/494/484/483/491 s，GPU ≤ 53 °C，日志
`logs/ax150_T{633..879}.log`），读数由 `scripts/experiments/six150_column.py` 汇总（`logs/six150_column.txt`）。

| T [K] | `TS_surface` [K] | `TS_center` [K] | X [%] |
|---|---|---|---|
| 633 | 474.33 | 384.15 | 0.000 |
| 688 | 521.86 | 406.35 | 0.063 |
| 736 | 567.37 | 428.40 | 0.675 |
| 783 | 610.38 | 452.43 | 4.576 |
| 831 | 642.42 | 478.40 | 17.752 |
| 879 | 676.26 | 503.32 | 40.232 |

**这张列本身就是要的物理结论**：150 s 上 736 K 以下几乎不反应（X < 0.7 %），783→831 K 之间从 4.6 % 跳到
17.8 %，879 K 达 40.2 % ⇒ **这个颗粒在该几何/粒径下的点火阈值落在 780–830 K 区间**。对照 30 s 表
（§8.14）同一温度只有 0.001 %，说明 30 s 的六温度判据纯粹是传热判据，与化学无关；要判化学一致性必须
用 150 s。

**同树复判 T633 × 150 s**（`runs/park6_six/T633_ax150/T633` vs `runs/park6_six/T633_3d150/T633`）：
`TS_center` 384.2 / 390.8（Δ +6.65 K，带 10 K）、`TS_surface` 474.3 / 487.2（Δ +12.90 K，带 20 K）、
X 4.3e-5 % / 3.0e-4 %（Δ +0.0003 pp）⇒ **VERDICT: PASS**。

831 K × 150 s 的 3D 腿在跑（约 90 min），用来验证 30 s 表上「表面差每 50 K 涨 0.18 pp」的趋势在点火阈值
附近是否仍线性；879 K 的 3D 列已有两条（λ=1.5 未标定 824.3 K、λ=1.84 标定 744.9 K，§8.17）。三个点
（X = 0 / 17.8 / 40.2 %）足以把「点燃前一致、点燃后分叉」定量讲清。
## §8.22 2026-11-15（round 24）：收尾状态——修了什么、判到什么、还差什么

本节是给读者的**证据索引**，不重复推导，只列「结论 + 门 + 提交」。全部条目都能在 `git log` 与
`docs/audit/heat_and_diffusion_audit_2026-11-15.md`、`docs/devlog/2026-11/2026-11-15.md` 里复查。

### 一、本次战役修掉的真实缺陷（每一条都有门）

| # | 缺陷 | 影响 | 提交 |
|---|---|---|---|
| 1 | `basic.fluidCapacityVolumetric` 在 2D/3D 上被加载器锁在 ax 分支里（`hasattr` 为真但没人调用） | 同口径孪生实际是两本账，表面差 ~20 K | `48bb30d4` |
| 2 | 3D 容量账用 `_rho_phys`、扩散账用格点 ρ | 两处相差 2.5×，与错误的 k 互相抵消 | `48bb30d4` |
| 3 | 2D/3D 没有 `eucken` 气相导热率 | 只能用 879 K 上偏高 2.75× 的多项式，表面 +47 K | `48bb30d4` |
| 4 | 2D/3D 拒绝 `viscosity.basis: dynamic`（文案还是"3D 没有 gasState"） | 孪生腿根本跑不起来 | `48bb30d4` |
| 5 | 孪生生成器给 3D 写 `darcy 6e10`（ax 是 1e7） | 3D 腿 NaN（6000× 阻力） | `48bb30d4` |
| 6 | 3D 出生焓分母不跟随容量账 | 开 `pyroMassSourceEnthalpy` 时固相加热错 6.4× | `48bb30d4` |
| 7 | 3D `export_VTK_*` 不创建输出目录 | 新树在第 0 步 `FileNotFoundError` | `910eb3e3` |
| 8 | `sampling.clear: true` 删整个共享父目录 | 连 checkpoint 一起删 | `910eb3e3` |
| 9 | 换热 `(1−e^{−a})/a` 在 f32 下小 a 相消（a=1e−6 时 −4.6 %） | 小换热系数工况静默丢热 | `a3766110` |
| 10 | `set_solid_density` 不播种 `rhos_ref` | 固相 α≈1e7 m²/s，导热冻结而有限性检查全绿 | `a3766110` |
| 11 | ax 开面组分入流补偿缺 ρ | ρ≠1 时量纲错 | `2ec65b62` |
| 12 | 3D `D_lu` 触地板静默（2D 警告、ax 报错） | 过扩散无日志 | `cade5cdf` |
| 13 | ax 球体填充沿 z 偏半格（质心 150.5 mm） | "表面"判据两侧测的不是同一格 | `cd8b1ce3` |

### 二、判到什么（判据 = `scripts/experiments/judge_tolerance_bench.py`，带 8 腿门）

- **六温度 × 30 s：全 PASS**（表面 +0.65…+15.39 K，球心 −0.07…−0.23 K，X ≈ 0）。
- **633 K × 150 s：PASS**（表面 +12.90 K，球心 +6.65 K，X +0.0003 pp）。
- **879 K × 150 s：FAIL**，出带量只有两项——表面 +68.61 K、X +9.58 pp；同腿球心 +5.21 K **在带内**。
  归因 **L19**（方盒 4 壁/周长 212 mm vs 圆管 1 壁/166 mm，球纬度开口面积 +36 %），不是账簿。
- **点火阈值 780–830 K**（§8.21 的 150 s 六温度列：736 K 时 X=0.68 %，831 K 时 17.8 %）。

### 三、还差什么（都已登记，不是黑箱）

- **L18**：1 mm 网格上表面单点的离散化不确定度 ±22 K（`∂T/∂DX ≈ −110 K/m`）⇒ 表面只在两侧 ≤0.5 mm
  同网格时定量；退役条件 = 3D 守恒切格 band 簿 + 双侧加密。
- **L19**：方盒 ≠ 圆管，是**标定物**差异；退役条件 = 3D 支持轴对称/周期扇形域，或判据改为柱面面积加权。
  这条规则的数字现在可复算：`scripts/experiments/open_area_calipers.py --check`（门
  `tests/misc/test_open_area_calipers.py`，3 腿）⇒ 周长 +27.3 %、入口面积 +27.3 %、球纬度开口面积
  +35.5 %、壁-球间距两侧同为 13.80 mm；输出存 `logs/l19_calipers.txt`。
- **F4/F7/F8/F9/F10/F11**（审计登记）：无 correction velocity（本算例所有物种同 D ⇒ 恒为零）、3D 接受
  `mass_fraction` 与 R31 冲突、`zukEq22` 带簿缺 gain/area、`fluidCapacityVolumetric` 三格式默认不同、
  `kinetics_unit` 在活跃速率律里是死参数、`Trange` 双簿。

### 四、验证状态（本轮实跑，不是自称）

本会话新增/修改的 14 个门文件一次性跑齐：`pytest tests/core/test_capacity_volumetric_2d3d.py
tests/core/test_eucken_conductivity_2d3d.py tests/core/test_viscosity_dynamic_basis_3d.py
tests/core/test_heat_audit_fixes.py tests/core/test_ax_sphere_axial_alignment.py
tests/core/test_scalar_floor_3d_is_loud.py tests/core/test_ax_open_face_species_rho.py
tests/core/test_vtk_export_creates_dir_3d.py tests/core/test_sampling_clear_scope.py
tests/misc/test_park6_parity_generator.py tests/misc/test_park6_caliber_census.py
tests/misc/test_park6_short_pair_generator.py tests/misc/test_compare_park6_judge150.py
tests/misc/test_judge_tolerance_bench.py -q` ⇒ **95 passed, 9 warnings in 92.66s**。
静态门：`ruff check src tests` ⇒ `All checks passed!`；`scripts/check_syntax.py` ⇒ `Syntax OK — 0
error(s)`；`scripts/check_doc_links.py` ⇒ `OK: all tokens resolve or are known; 70 known missing`。

### 五、用户待裁定

接受 §8.20 的带宽 ⇒ 目标按「传热一致 + 球心/转化率一致」收尾；不接受 ⇒ 开 L19 的退役条件（3D
轴对称/周期扇形域），那是新功能而不是修缺陷。
## §8.23 2026-11-16（round 28）：831 K 的 150 s 3D 腿落地——点火后第二个出带点

§8.21 的 ax 列指出点火阈值在 **780–830 K**（736 K: X=0.68 %；783 K: 4.58 %；831 K: 17.75 %）。
本节点补上阈值上方那个点的 3D 半边，用 §8.20 的容差台判决。原始输出
`tests/docs/experiments/park6_3d_2026-11-01/logs/bench_831_150s.txt`。

### 831 K × 150 s 同口径对（`runs/park6_six/T831_ax150` vs `runs/park6_six/T831_3d150`）

| t [s] | TS_center ax / 3D | Δ | TS_surface ax / 3D | Δ | X [%] ax / 3D |
|---|---|---|---|---|---|
| 30 | 305.5 / 305.3 | −0.20 | 444.7 / 459.1 | +14.38 | ≈0 / ≈0 |
| 60 | 321.0 / 320.6 | −0.42 | 527.6 / 548.2 | +20.59 | 0.035 / 0.109 |
| 100 | 382.3 / 386.4 | +4.12 | 601.0 / 621.7 | +20.71 | 1.872 / 4.212 |
| 150 | 478.4 / 487.6 | +9.16 | 642.4 / 666.6 | +24.21 | 17.75 / 28.14 |

`judge_tolerance_bench.py --times 30 60 100 150` ⇒ **VERDICT: FAIL**，且出带项可逐条点名：

- `TS_center` **全程 PASS**（最大 +9.16 K，带 10 K）——热响应本身一致；
- `TS_surface` 30 s 在带内（+14.38 K），**60 s 起出带**（+20.59 / +20.71 / +24.21 K，带 20 K）；
  L18 已声明该量在 1 mm 网格上不收敛（∂T/∂DX ≈ −110 K/m），故它是趋势哨兵而非判据；
- 转化率 30/60 s 在带内，**100 s 起出带**（+2.34 / +10.39 pp，带 2 pp），150 s 比值 **1.585×**；
- 物种积分同步出带（150 s：char +3.22e-5 kg、syngas −5.36e-5 kg、tar −3.18e-5 kg），
  与"3D 烧得更透"同向。

### 六温度 150 s 的两点画像（目前有 3D 半边的只有 633 与 831）

| T [K] | X_ax [%] | ΔTS_center | ΔTS_surface | ΔX [pp] | 判决 |
|---|---|---|---|---|---|
| 633 | 0.00（无反应） | +6.65（带 10） | +12.90（带 20） | +0.0003（带 2） | **PASS** |
| 831 | 17.75 | +9.16（带 10） | +24.21（带 20） | +10.39（带 2） | **FAIL** |

读法：**出带只发生在有转化率的点上，且随转化率加重**——831 K 的 +24.2 K / +10.4 pp 落在
633 K 的 +12.9 K / +0.0 pp 与 879 K 的 +68.6 K / +9.6 pp 之间；30 s（点燃前）六温度全在带内；
球心在三个温度上都在带内。这与 §8.22 的归因一致：出带量由近壁气相与切格壳层驱动
（L19 几何 + L18 离散），不是任何一本书的错账。

### 判据结论（可引用）

- **同簿 + 几何修正后，LBM3D 与 LBM_ax 在点燃前（≤100 s、六温度）与球心全时程上一致**；
- **点燃后不一致**：831 K 起 `TS_surface` 与转化率按 L19/L18 已知机制系统性偏高；
  关闭该缺口的唯一手段是给 3D 加轴对称/周期扇形域（L19 的退役条件）。

## §8.23.1 2026-11-16（round 33）：879 K 的同口径行更正——+68.6 K 是标定臂的数，不是同口径的数

§8.23 与 `logs/bench_879_150s.txt` 里的 879 K 行用的是 **λ=1.84 的标定臂**
（`runs/park6_lam184/T879`），而 ax 侧 `..._fixgeom` 用的是 **λ=1.5**。两者不是同一份
`radiationProperties`，所以那一行不能当"同口径"引用。按同口径（两侧 λ=1.5、`bandVolumeWeighting: solid`、
eucken、dynamic μ、darcy 1e7、`fluidCapacityVolumetric: true` 双侧钉住）重读三棵树（t=150 s）：

| 臂 | `TS_surface` [K] | `TS_center` [K] | X [%] |
|---|---|---|---|
| ax `runs/park6_judge150/axisym_fixgeom`（λ1.5） | 676.258 | 503.315 | 40.232 |
| 3D `runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879`（λ1.5） | 824.342 | 512.094 | 53.135 |
| 3D `runs/park6_lam184/T879`（λ1.84 标定臂） | 744.869 | 508.523 | 49.813 |

⇒ **同口径 879 K × 150 s：Δ`TS_surface` +148.08 K、Δ`TS_center` +8.78 K、ΔX +12.90 pp**；
λ=1.84 标定臂把表面差压到 +68.61 K / 球心 +5.21 K / X +9.58 pp。两行都 FAIL，但量级差一倍，
引用时必须写明 λ。

### 气相峰值：两侧几乎相同（这条排除掉"3D 气体整体更热"）

| 量（831 K，t=100 s / step 40000） | ax | 3D |
|---|---|---|
| `Max temperature` [K] | 832.131 | 832.820 |
| `Max velocity magnitude` [LU] | 0.06647 | 0.08741 |

两侧气相峰值温度只差 **0.7 K**（都在壁温 831 K 附近），最高速度差 31 %。⇒ 3D 多出来的固相热量
**不是**"气体整体更热"造成的，只能来自热气体的**空间分布**（球背面/环隙 vs 方盒尾流）与壳层切格簿；
这与 §8.22 的 L18/L19 归因一致，也解释了为什么球心一直只在带内 +5…+9 K。

### 复算方法

```powershell
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -c "import csv,os; ..."   # 见 §8.23 的 six150_column.py / judge_tolerance_bench.py
```

注意 CSV 首行是 `#` 注释、第二行才是表头，逐行解析必须先跳过 `#`。

### 口径核验（`caliber_census.py` 独立确认上表的结论）

```powershell
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe scripts/experiments/caliber_census.py `
  --ax configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_fixgeom.yaml `
  --3d configs/park6_3d_2026-11-01/parity/T879_park6_3d_parity.yaml
#   -> differing keys 59 (only-ax 27, only-3d 18, value-diff 14); structural 59; unexpected 0
#   -> caliber OK: every difference is structural

.venv\Scripts\python.exe scripts/experiments/caliber_census.py `
  --ax configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_fixgeom.yaml `
  --3d configs/park6_3d_2026-11-01/parity/T879_park6_3d_lam184_150s.yaml
#   -> ! differs /radiationProperties/bandThickness: ax=0.0015 3d=0.00184
#   -> caliber mismatch: 1 unexpected key difference(s)      (exit 1)
```

⇒ 普查器自己就把 λ1.84 臂判成"非同口径"（唯一一项 unexpected 差异正是 `bandThickness`），
所以 `logs/bench_879_150s.txt` 只能读作"λ1.84 臂 vs λ1.5 ax"，不能当同口径判决。

**流程教训**：判决表落盘前必须先过 `caliber_census.py`（它对每对配置 ≤1 s，会把
`bandThickness` / `fluidCapacityVolumetric` 这类"看起来一样其实不一样"的键点名）。
本轮之前它是"事后审计"工具，现在应当作**判决前置门**使用。

### 全部判决对的口径复核（`audit_judgment_pairs.py`，2026-11-16）

```powershell
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe scripts/experiments/audit_judgment_pairs.py   # exit 0
```

一次性把**所有**上过判决表的配置对过一遍 `caliber_census`（六温度 30 s ×6、150 s ×3），
外加一条**负对照**（λ1.84 臂，故意非同口径）：

```
# pairs checked: 9; unexpected differentials: 0; negative control flagged: True
six-temp 30 s T633/T688/T736/T783/T831/T879: OK（每对 differing 全部 structural）
150 s T633/T831/T879:                        OK
CONTROL lam184 (must be flagged):            MISMATCH
    ! differs  /radiationProperties/bandThickness: ax=0.0015 3d=0.00184
```

⇒ 已发表的三张判决表（六温度 30 s、T633 150 s、T831/879 150 s）**口径干净**；唯一非同口径的
λ1.84 臂被负对照抓出来并点名键。证据：
`logs/caliber_audit_2026-11-16.txt`（脚本可重跑，负对照不红即判 `NO TEETH` 并 exit 2）。

## §8.24 2026-11-16（round 36–37）：六温度 30 s 的 ax 列在球体几何修正后重跑——差值整体 +3.2 K，判决仍全 PASS

§8.20 的六温度 30 s 表有两个问题叠在一起：

1. 它的 ax 列产自 **2026-11-15 14:15–14:30**，早于球体轴向半格修正（`cd8b1ce3`，20:29），
   所以每格 ax 的 `TS_surface` 带着"球心偏 0.5 mm"的偏置（`§8.18` 实测 879 K/30 s 为 −3.2 K）；
2. 150 s 的 ax 列（22:26–23:06）却是修正**后**的 ⇒ 同一张 150 s 表的两列口径不同版。

处置：把六棵旧树备份到 `runs/park6_six/_prefix_ax30_backup/`（不删证据），用同一批配置
（`configs/park6_ax_dar1e7_2026-11-02/T{T}_park6_dar1e7_probe30s_judge.yaml`）重跑六条 ax 30 s
（`arch: cpu`，wall 191/144/145/145/145/145 s），再重跑判决台：

| T [K] | ax 旧 | ax 新（修正后） | 3D | Δ 旧 | Δ 新 | Δ 新 % |
|---|---|---|---|---|---|---|
| 633 | 363.906 | 360.634 | 364.552 | +0.65 | **+3.92** | 1.09 % |
| 688 | 382.908 | 379.256 | 385.148 | +2.24 | **+5.89** | 1.55 % |
| 736 | 402.180 | 398.347 | 406.488 | +4.31 | **+8.14** | 2.04 % |
| 783 | 423.644 | 419.802 | 430.704 | +7.06 | **+10.90** | 2.60 % |
| 831 | 448.374 | 444.735 | 459.112 | +10.74 | **+14.38** | 3.23 % |
| 879 | 476.112 | 472.928 | 491.501 | +15.39 | **+18.57** | 3.93 % |

`TS_center`：3D − ax 新 = −0.073 / −0.103 / −0.130 / −0.164 / −0.203 / −0.249 K（带 10 K，全过）。

**判决**：六条仍全部 **PASS**（表面带 20 K，最差 879 K 的 +18.57 K 也只在带内 93 % 处）。
但读数变了：表面差从"0.18…3.23 %"抬到 **1.09…3.93 %**，且随温度单调——这条趋势比原来的
"几乎为零"更可信（原来的 +0.65 K 是两处误差相消的产物，不是精度）。

**教训（写进流程）**：任何**标定物修正**（几何、贴体簿、单位）都会改变其所在侧的全部历史读数，
所以修正落地的同一天必须**重跑并重算**受影响的判决表；备份旧树，但不要把旧数字留在结论里。
证据：`logs/bench_30s_fixgeom.txt`（六条判决台输出，逐条 `VERDICT: PASS`）。

## §8.25 2026-11-16（round 54）： 150 s 判决表新增 783 K 行；一次自杀式并发事故

**783 K × 150 s（3D）已跑完**（`runs/park6_six/T783_3d150`，60000 步，`LBM finished.`，全程无 `NANCHECK`）：

| T [K] | TS_surface ax | 3D | Δ [K] | Δ % | TS_center ax | 3D | Δ [K] | X ax [%] | X 3D [%] | ΔX [pp] |
|---|---|---|---|---|---|---|---|---|---|---|
| 633 | 474.33 | 487.22 | +12.90 | +2.72 | 384.15 | 390.81 | +6.65 | 0.000 | 0.000 | +0.00 |
| **783** | **610.38** | **627.44** | **+17.06** | **+2.79** | **452.43** | **461.90** | **+9.47** | **4.576** | **8.691** | **+4.11** |
| 831 | 642.42 | 666.63 | +24.21 | +3.77 | 478.40 | 487.56 | +9.16 | 17.752 | 28.137 | +10.39 |

一样本点：表面与球心差随温度单调增大（+12.90 → +17.06 → +24.21 K），转化率差在 X 开始显著后放大（+0.00 → +4.11 → +10.39 pp）。**X 比值 1.90× 与表面 +17 K 是自洽的**：若表观活化能 E≈150 kJ/mol，在 700 K 附近 +17 K 即 `exp(E·ΔT/(R T²)) ≈ 1.9`，也就是「同一套动力学 + 更热的壳层」就能解释这个比值，不需要另一套化学。这只是一致性检查，不是独立证明。

**事故（自伤）**：我在 783 K 腿跑到 146/150 s 时，为诊断续跑问题启动了另一个 3D CLI（`configs/_resume_clean_probe.yaml`）。该腿随后报 `exit=1`，驱动脚本按 `exit≠0` 中止，**736/688 两条腿没有启动**。日志显示该腿其实已打印 `LBM finished.`、CSV 到 150 s，数据可用；因此无法把 exit=1 归因到并发，但**同一时间只允许一个 Taichi 进程**（R07/R92）这条规则是被我自己破的。已按此重写驱动 `_tmp/run_two_150.ps1`：以「日志里出现 `LBM finished.`」为成功判据，`exit` 只记录不再中止整链。

**同时否掉的仪器**：`scripts/experiments/x_vs_centre_curve.py`（把 X 画成球心温度的函数）**不能**用来判「两侧动力学是否同一套」——X 是历史累积量，同一 T_centre 在升温早期与后期对应不同的 X，取「最近 T」会把不同历史混在一起（实测同一 460 K 处两侧比 0.58，同一 400 K 处 23.9，纯属采样假象）。工具保留但仅在注明「轨迹参数化、非状态函数」的前提下使用。

**怎么查**：`.venv\Scripts\python.exe scripts\experiments\six150_table.py`（三行齐则 `complete pairs: 3/6`）；并发事故判据 = 驱动日志里 `exit=` 与 `LBM finished.` 同时出现。

## §8.26 2026-11-16（round 58）： 150 s 的转化率差能否由「同一套动力学 + 更热的温度场」解释——一个**未定论**的定量检查

做法：取两侧 150 s 的温度场（3D 用 `runs/park6_six/T783_3d150/ckpt/step_0060000.npz` 的 `TS_S`；ax 侧原本没有 checkpoint，用 `_tmp/mk_axckpt.py` 派生只改 `checkpoint.interval` 的副本 `configs/_axT150_ckpt.yaml` / `configs/_axT831_ckpt.yaml`，CPU 跑 150 s 落盘），按本征带 `T = 250 + 2050·S` 还原温度，在固相格上积分 `R_w = Σ w·exp(−Ea/(R T))`，`Ea = 148 kJ/mol`（config 里 `R1_wood_to_tar` 的 `Ea: 148000.0`）。

**权重是这一步的关键**：3D 档案是整盒（`w = dx³`），ax 档案只存 (r, z) 半平面且每格是一个环（`w = 2πr·dr·dz`，`r_i = (i+0.5)dx` 见 R29）。不权重直接比格数会拿 10138 个盒子格对 278 个环格（差 36×）。加权后两侧固相体积 10138 mm³ vs 9883 mm³（差 2.6 %，即壳层/带格的差别），可对齐。

| T [K] | 固相 T_max ax / 3D | R_w 比 (3D/ax) | 实测 X 比 | 偏差 |
|---|---|---|---|---|
| 783 | 639.21 / 653.40 | **2.22** | 1.899 | 1.17× |
| 831 | 674.52 / 741.87 | **5.93** | 1.585 | 3.74× |

**结论：不定论。** 783 K 处积分比（2.22）与实测转化率比（1.90）差 17 %，看起来「同一套动力学 + 更热场」够用；但 831 K 处同一算式给出 5.93，而实测只有 1.585，**差 3.7 倍**。也就是说，不能用「Arrhenius 放大」把转化率差一概解释掉。

两条已知的粗化：① 只取末态场、不做时间积分，而 X 是 150 s 的累积量；② 一阶动力学是 `φ = ρ·Y_wood`，木料已经消耗的地方 `exp(−Ea/RT)` 再大也不产气——831 K 时 3D 的壳层更热也更空。要真正拿这个判据做结论，得对**每个输出时刻**积分并要求比值随时间一致，同时带上 `Y_wood`。

**怎么查**：`.venv\Scripts\python.exe scripts\experiments\reactivity_weighted_ratio.py --ea 148000 --3d <3d ckpt> --ax <ax ckpt> --x-ratio <观测比>`；两侧体积不一致时会先打印体积，体积差 > 5 % 说明权重或掩膜错了。

## §8.27 2026-11-16（round 60）： 残差的空间分解：3D 比 ax 均匀更热，且外热内冷地衰减（783 K，150 s）

两点判据只说「差多少」，剖面说「差在哪」。两侧 150 s 的固相温度场（3D `runs/park6_six/T783_3d150/ckpt/step_0060000.npz`；ax `runs/_axT150/ckpt/step_0060000.npz`，见 §8.26 的派生法），`r_i = (i+0.5)dx`，球心 (26.5, 26.5, 150) mm。

**径向（球中面 z=150 mm）**

| r [mm] | T ax [K] | T 3D [K] | Δ [K] |
|---|---|---|---|
| 0.5 | 452.42 | 461.90 | +9.48 |
| 2.5 | 460.73 | 467.76 | +7.03 |
| 4.5 | 479.70 | 485.03 | +5.33 |
| 6.5 | 508.27 | 512.70 | +4.43 |
| 8.5 | 544.54 | 548.82 | +4.28 |
| 10.5 | 585.79 | 590.30 | +4.51 |
| 11.5 | 607.75 | 613.20 | +5.45 |
| 12.5 | 616.58 | 635.21 | **+18.63** |
| 13.5 | 305.00（无固相） | 646.41 | — |

**轴向（球轴 r=0）**

| z [mm] | T ax [K] | T 3D [K] | Δ [K] |
|---|---|---|---|
| 140.5 | 576.50 | 587.04 | +10.54 |
| 150.5 | 452.42 | 461.90 | +9.48 |
| 160.5 | 578.13 | 593.19 | +15.07 |

（`z ≤ 130` 与 `z ≥ 170` 两侧都是 305 K —— 那是**无固相处的占位值**，不是物理温度，不能当判据。）

**读法**

1. **球心最热、中半径最冷**：Δ 从 +9.48 K 降到 +4.3 K（r≈8.5 mm），再向外回升到 +18.6 K。也就是说 3D 的有两个热源偏差：一个把**整个固相**抬高几 K（体积项），另一个只在**最外一格**出现（壳层项）。
2. 壳层项的量级（+18.6 K）与我之前用 λ=1.84 mm 标定得到的 +27 K/1.84 mm 外推同向；体积项（+4…+9 K）是这次新看到的，说明**不能**把残差全部记在切格壳层账上。
3. 无固相处的 305 K 提醒：任何跨口径求和/比较都必须先按 `solid > 0` 屏蔽，否则会把占位值当温度（§8.26 的环权重检查已踩过同类坑）。

**怎么查**：`.venv\Scripts\python.exe scripts\experiments\profile_compare_150.py --3d <3d ckpt> --ax <ax ckpt>`（缺档案或形状不对 → exit 2 `NO TEETH`）。

**补记（同一轮，气相侧）**：沿球轴读**气相**温度（`TF_S`，同带还原），下游尾迹：

| T_leg | z=160.5 | 170.5 | 180.5 | 190.5 | 200.5 | 230.5 | 250.5 |
|---|---|---|---|---|---|---|---|
| 783 K：3D − ax [K] | +13.8 | +0.6 | −6.3 | −7.1 | −5.4 | +1.5 | +4.6 |
| 831 K：3D − ax [K] | +12.5 | +19.4 | +10.4 | +7.5 | +8.4 | +15.8 | +18.9 |

- 783 K：3D 的尾迹气相**不比 ax 热**（中段还低 5–7 K）⇒ 「方箱回流把尾迹焓住、再回喂颗粒」这条机制**在 783 K 被否**（与之前 4× 冲洗对照的结论一致）。
- 831 K：3D 全程热 +7…+19 K，与「831 K 是 150 s 判决最差的一行」同向。但**因果不成立**：3D 的颗粒本来就更热 +24 K，近壁气相也就少被冷却，所以这更可能是**结果**而不是原因，不能拿来当机制。

## §8.28 2026-11-16（round 62）： 证据溯源门：每份探针 CSV 的自述头必须与它所在的标定物一致

判决表读的是 `runs/park6_six/` 下的探针 CSV，而 CSV 第一行自带几何：

```
#,"LBM simulation: park3_T783_ax150_judge, dx=0.001, dt=0.0025, nx=27, ny=300, nz=300"
```

`scripts/experiments/evidence_provenance_audit.py` 对每条腿检查三件事：① 同一腿目录内所有 CSV 的头**必须相同**（不同 ⇒ 混入别的跑腿，正是曾经把修正前 ax 腿塞进表里的那种事故）；② `dx/dt` 为正，且形状与该标定物匹配（ax `27×300`、3D `53×53×300`）；③ 头里的案例名要带得上腿的温度标签（`T783` 等）。

实测：`runs/park6_six` 下 **31 条腿、0 失败**。有牙证明：`tests/misc/test_evidence_provenance_audit.py`（6 腿）在合成树上钉住四种行为——混头 ⇒ exit 1 且打 `mixed provenance`、3D 腿里塞 ax 头 ⇒ exit 1 `expected (53, 53, 300)`、空树 ⇒ exit 2 `NO TEETH`、温度标签不符 ⇒ exit 1 `does not carry`。

两个小坑记在这里：① 腿目录常常是 `runs/<root>/<标定物>/T783/`，脚本必须按**父目录**认标定物，否则几何检查对裸 `T783` 目录根本不触发（第一版就是全绿的空检查）；② 打印里用了 `⇒`，GBK 控制台直接 `UnicodeEncodeError` 把进程打成 exit 1——R08 的老规矩，脚本输出只许可编码字符。

**怎么查**：`.venv\Scripts\python.exe scripts\experiments\evidence_provenance_audit.py --root runs/park6_six`（0 = 全部一致）。

**补记（同一轮）**：`six150_table.py` 之前对 879 K 打印 `no 3D leg`——不是没测，而是那条腿在旧树 `runs/park6_3d_2026-11-01_parity/park6_T879_3d_parity/T879`（§8.23.1 有引）。现在工具内置 `DEFAULT_MAP`（存在才用，缺了仍走 `--map`），裸跑即 **complete pairs: 4/6**，879 行 = 676.26 / 824.34 / +148.08 K / X 40.232 / 53.135 / +12.90 pp，与顶部横幅一致。

顺带记一个搜索坑：`Get-ChildItem -Depth 2` 看不见这棵树（它在三层下），一度让我以为 879 的原始证据丢了；`rglob`/不限深度的 `-Recurse` 才找得到。证据在不在，要用「能找到」来证明，不能用「我刚没找到」来断言。

## §8.29 2026-11-16（round 64）： 表的转化率列曾经忽略 `--time`（`--time 30` 打出 150 s 的 X）

`six150_table.py --time 30` 的第一版把**温度**按时间取、把**木料存量**取自文件最后一行，于是 30 s 的表里印着 X = 4.58 % / 17.75 % / 40.23 %（分别是 783/831/879 K 的 150 s 值）。30 s 的转化率不可能是 40 % —— 这是「一眼假」的那种错，之所以没被发现，是因为我一直只用它打 150 s。

修法：`_read_wood(path, time)` 走与温度同一个 `_read_point`（取 `t ≤ time` 的最后一行，缺样本返回 `None`）。修后 30 s 表的 X 全为 `−0.000…+0.001 %`（物理上应该接近 0），150 s 表的 X 与已发表值**逐位不变**（4.576/8.691、17.752/28.137、40.232/53.135）——说明只有时间选择这一处错，数值链没动。

有牙：`tests/misc/test_six150_table_time_selection.py`（4 腿）在合成 CSV 上钉住「`time=30` 取 0.9 而不是 0.5」「早于首样本 ⇒ None」「采样点之间取前一个」「`last_t` 报告腿实际跑到哪」。旧实现的对照读数：同一文件 `_rows()[-1]` 给 0.5，新实现给 0.9。

**顺手记一条判据**：任何「按时间取量」的表，必须在一眼可判的端点（这里 30 s 的 X≈0）上验一次；只看惯用的那个时刻，时间选择错了也看不出来。

补：`scripts/experiments/six150_column.py` 同样改成「取 t ≤ TIME 的最后一个采样」，但额外要求该腿真的到过 150 s——否则打 `--` 而不是打最后一个采样（736 K 跑到 t=15 s 会把 372.68 K 冒充成 150 s 读数）；跨过 150 s 的腿也不再被当成「无数据」。同时把 T879 的旧树映射补上（两个工具一致），门测例扩到 6 腿。

## §8.30 2026-11-16（round 66）：带沉积的「每单位固相体积功率」随卡尺变，默认键没吭声

### 先更正一个我算错的量

之前写「加权固相体积 10138 mm³ vs 9883.5 mm³（差 2.6 %）」。那是**格数**，不是体积：档案里的 `solid` 是**体固相分数**（1 − 颗粒内孔隙率），park6 颗粒满格读 **0.6000**，所以
`Σ(solid)` 本身已经是体积分数之和。按环权重 `2πr·dr·dz` 重算：

| 侧 | 档案 | Σ(occ·w) | 几何体积（occ/0.6） |
|---|---|---|---|
| 3D | `runs/park6_six/T783_3d150/ckpt/step_0010000.npz` | 5148.147 mm³ | **8580.2 mm³** |
| ax | `runs/_axT150/ckpt/step_0000000.npz` | 5148.148 mm³ | **8580.2 mm³** |

两侧固体物质体积**逐位一致**（8580.2 mm³ = 解析 4/3πR³，R = 12.7 mm）。旧读数作废。

### 新发现：带剂量按「格体积」归一化时，dT/dt 的标定随卡尺变

`bandEnergyBook: continuous` 的注释写「dx-independent」，但那只在
`bandVolumeWeighting: solid` 时成立：`solid` 把功率按**吸收固相体积**分配，`dT/dt` 在带内均匀；
默认的 `cell` 按**格体积**分配，于是每单位固相体积的剂量 ∝ `1/V_shell`，而 `V_shell`（网格把球面
切成格后的离散壳体积）并不等于解析的 `A·λ`。

`scripts/experiments/probe_band_shell_volume.py` 直接量这个比值（从档案读占位场，不跑求解器）：

| 卡尺 | 离散 V_shell | 解析 A·λ | 剂量膨胀 |
|---|---|---|---|
| 3D 盒（53×53×300） | 1942.25 mm³（3500 格） | 3040.24 mm³ | **1.565×** |
| ax 环（27×300） | 2736.88 mm³（82 格） | 3040.24 mm³ | **1.111×** |

⇒ 同一颗球、同一 λ/dx = 1.5，**3D 每单位固相体积多拿 41 % 的带剂量**。这正好等于此前测到的
「A/V_s 加权壳面积 +41 %」。探针自带 NO TEETH 腿：占位场缺失、带为空、或几何体积与解析球差
超过 2 % 都 exit 2（第一次跑就是靠它抓到「固体体积比球少 40 %」= 忘了除体固相分数）。

### 与本次判决的关系（不要误读）

本次判决的孪生对**两侧都显式写了 `bandVolumeWeighting: solid`**（`e-03` 的 arm lock），
所以上面这条**不是**残差的解释——它是「默认值」的缺陷：`configs/` 里 358 个带沉积用例中
**180 个没写这个键**（1 个写 `cell`，177 个写 `solid`），它们跑的是按卡尺变的簿子。

处置（R16 响亮失败，不静默改默认）：加载期在「`deposition: band` 且未声明该键」时发出 WARNING，
点名键、点名 1.11×/1.57× 的实测差、给两条出路；`caliber_census.DEFAULT_DEPENDENT` 同步登记，
使任何一对「都没声明」的孪生在普查里现形。默认值本身**不改**（会静默改写 180 个历史读数）。

### 复现

```
set PYTHONPATH=src
python scripts/experiments/probe_band_shell_volume.py --mesh runs/park6_six/T783_3d150/ckpt/step_0010000.npz --radius-mm 12.7
python scripts/experiments/probe_band_shell_volume.py --mesh runs/_axT150/ckpt/step_0000000.npz --radius-mm 12.7 --axisym
python scripts/experiments/audit_judgment_pairs.py     # 九对全 OK，负对照 lam184 仍被点名
```

## §8.31 2026-11-16（round 67）：带沉积的**总功率**与卡尺无关（16.0449 W 逐位相同）——残差不在带簿

§8.30 量的是「每单位固相体积的剂量分布」，容易被读成「总功率也不同」。`probe_band_power.py` 直接在
t=0 的档案上重算总吸收功率（`gain·A·σ·Σw_i(Tamb⁴−T_i⁴)`，两种簿子各算一遍）：

| 侧 | 壳内格数 | gain | T_band | P_abs（solid 簿） | P_abs（cell 簿） |
|---|---|---|---|---|---|
| 3D 盒 | 4228 | 0.2366 | 305.00 K | **16.0449 W** | **16.0449 W** |
| ax 环 | 82 | 0.2366 | 305.00 K | **16.0449 W** | **16.0449 W** |

两侧、两簿**逐位相同**。t=25 s 时 3D 的两个簿子也只差 **0.5 %**（15.3424 / 15.2632 W），因为那时
`T_band` 不同（429.84 / 438.54 K）——差异来自温度分布，不是来自几何。

⇒ 结论收紧：带沉积**不是**残差来源。§8.30 的 1.565×/1.111× 只描述「同一个总功率怎么分摊到格上」，
而孪生对用的是 `solid` 簿（按吸收固相体积分摊），带内 `dT/dt` 在两侧都均匀。§8.30 的处置（未声明键
告警）依然成立——它保护的是**没声明**的那 180 个用例，不是本次判决。

### 于是残差只剩「损失侧」

两侧吸收功率相同、账簿相同、气体物性相同（5 位）、气相密度相同，而 3D 在**表面和球心同时**偏高
（783 K×150 s：+18.6 K 与 +9.5 K，§8.27）——同号同量级 ⇒ 只能是**总损失更少**：盒形炉膛在球体纬度
处的壁面更近（13.80 mm 对同样的 13.80 mm，但周长多 27.3 %、该纬度的开口面积多 35.5 %），把气相
压得更冷，于是球体的对流/辐射出口温差更小。这仍归到 **L19**，不是代码缺陷。

`probe_band_power.py` 自带 NO TEETH：档案缺 `solid`/温度场、温度看起来是归一化量却没给 `--trange`、
带为空、几何体积与解析球差 >2 % 都 exit 2（开发中它先因为「球心忘了减 x/y 中心」把带判空、退化成
「整颗球都是壳」而被抓到）。

## §8.32 2026-11-16（round 68）：气相温度场两侧也相等（±2.4 K）——损失侧不在气相簿

§8.31 把残差收到「总损失更少」，其直接可测的推论是「3D 的气相更冷」。`gas_temp_150.py` 在 t=150 s
的档案上直接读（`TF` 经 `--trange 250:2300` 还原为 K；ax 按 `2πr·dr·dz` 环权重平均）：

| 侧 | 气相总量 | 球体纬度 5 mm 外 | 壁/外层 |
|---|---|---|---|
| 3D 盒 | 775.12 K | 708.99 K（6.66 cm³） | 783.00 K（x 壁层） |
| ax 环 | 772.69 K | 707.42 K（8.09 cm³） | 783.00 K（最外层） |

两侧气相总量只差 **+2.4 K（+0.3 %）**，球体近壁处差 **+1.6 K**，壁面都是 783.00 K（BC 盖章）。
⇒ 「3D 气相更冷 ⇒ 出口温差更小 ⇒ 损失更少」这条**不成立**：3D 的气相反而略热。

残差因此不在气相簿，也不在带簿（§8.31）。它必须是**固相侧**的等效物性/面积：同一份吸收功率、同一个
周围气相温度，仍然让 3D 在表面与球心同时偏高 ⇒ 嫌疑落在切格上的固相热容/导热/交换面积的口径上
（表面 +18.6 K、球心 +9.5 K 同号，更像**热容偏小**而不是重新分配——重新分配会让表面更热、球心更冷）。

尚未定位；下一步是从档案里比 `rho_solid*C_solid` 与 `ks` 在切格上的取值（两个算例的 FIX 簿都存了
这些量），确认是否存在系统性的 ~3 % 热容差。

## §8.33 2026-11-16（round 69）：固相侧账簿普查——所有可测项都与卡尺无关，残差只剩「状态」与「局部场」

`book_census_150.py` 在 t=150 s 的固相格上做体积加权普查（3D `dx³`；ax `2πr·dr·dz`）：

| 账簿 | 3D | ax | 比 |
|---|---|---|---|
| `solid`（体固相分数积分） | 4.82503e-06 | 4.98639e-06 | 0.9676 |
| `rhos`（固相质量密度） | 5.06628e-03 | 5.23571e-03 | 0.9676 |
| `TS_exchangeSurface`（交换面积） | 0.858025 | 0.858025 | **1.0000** |
| `TS_radiation_surface`（辐射面积） | 4.7959e-07 | 4.7959e-07 | **1.0000** |
| `specie_wood_S` | 4.93574e-03 | 5.15843e-03 | 0.9568 |
| `specie_char_S` | 1.36842e-06 | 3.48018e-07 | **3.932** |
| `specie_tar_S` | 3.95327e-06 | 4.11177e-06 | 0.9615 |
| `specie_syngas_S` | 8.26442e-07 | 6.65932e-07 | 1.241 |
| `TS_exchangeCoef` 均值 | 2 | 2 | — |
| `TS_emissivity` 均值 | 0.345236 | 0.294964 | — |

读法：

1. **面积类账簿逐位相同**（交换面积与辐射面积 1.0000）⇒ 面积口径不是残差。
2. `rhos` 与 `solid` 同比（0.9676）⇒ 热容按固相体积走，没有第三种密度口径。
3. 剩下的比都是**状态**：3D 的 char 是 3.93×、syngas 1.24×、wood 少 4.3 %，与转化率差
   （X 8.691 % vs 4.576 %）同向同量级 ⇒ 反映的是「3D 已经多转化」，不是「3D 多给热」。
4. `TS_emissivity` 的均值差（0.345 vs 0.295）**不是**配置差：两侧都声明 `emissivity: 1.0`，该场只在
   表面切格上非零，均值差来自切格占位分数与表面格计数差异。

⇒ 所有能测的账簿（吸收功率 §8.31、交换/辐射面积、热容密度、气相温度场 §8.32）都与卡尺无关。
残差 +18.6 K（表面）/ +9.5 K（球心）既不能归到任何一个账簿，也不能归到气相温度场的均值上——
只剩**局部场的分布**（盒内气相/壁面在球体周围的方位不均）与切格上的固相传导算子这两处，
两者都属于 L19 的几何差异，不是可单独修的代码缺陷。

## §8.34 2026-11-16（round 70）：固相导热不是独立算子，而是标量 LBM 自己——残差归到格子离散

上一轮把残差收到「切格上的固相传导算子」。查代码后这个说法要更正：

- 3D 没有独立的 FIX 导热算子。`src/LBM/LBM3D/_evolution.py:930` 的注释写明
  「Pure solid (solid[i] >= 1): TS collision + streaming so conduction through the solid works」——
  纯固相格也走 `TS` 的碰撞+流送，导热就是标量 LBM 的扩散本身（ax 同构）。
- 两侧声明的固相物性逐项相同：`capacity: 1800` / `1054`、`conductivity: 0.2046` / `0.0936`，
  流体侧 `fluidCapacityVolumetric: true` 两侧都显式声明（§8.19 的 107 K 教训已钉住）。

⇒ 剩下的差别只可能是**标量扩散算子的格子离散**：3D 用 D3Q7、ax 用 D2Q5（§8.33 的 `g_0..g_6` /
`g_0..g_4` 已证明分量数不同），在一颗只占 ~30 层格子、表面又是切格的球上，两种格子对同一个
`alpha_solid` 的等效扩散系数与各向异性并不相同。这不是「哪一侧有 bug」，而是**L18 的
「1 mm 表面判据未收敛」在格子层面的具体机制**：`dTS/dDX ~ -110 K/m`，1 mm 网格上 20 K 的
表面差对应 0.18 mm 的等效位置差，与切格的几何分辨率同量级。

结论：**代码侧已无可归因的账簿/物性缺陷**；要让「表面温度」这一判据本身进入窄带，唯一路径是
加密（两侧 ≤0.5 mm 同网格）或换 3D 轴对称/周期扇区域（L19）。这两条都需要用户裁定投入。

## §8.35 2026-11-16（round 72）：两个盒尺寸点给出可证伪的预测——残差随壁距近似线性、零点在 68 mm 盒

已有的两个 30 s / 879 K 点（都在几何修正 `cd8b1ce3` 之后，跨口径可比）：**ax 侧必须取同一时刻 t=30 s 的 472.928 K**，此前误填成 150 s 的 476.11 K（`e-2026-11-16-25`）。

| 盒边长 [mm] | 壁距 g [mm] | TS 表面 ax(t=30 s) [K] | 3D(t=30 s) [K] | Δ [K] |
|---|---|---|---|---|
| 48 | 11.3 | 472.928 | 501.398 | **+28.471** |
| 53 | 13.8 | 472.928 | 491.501 | **+18.574** |

「壁距是主导参数、面积不是」已由 §8.10 定性给出。把它写成定量形式，设 Δ = a + b/g（两点定两参）：

- b = (28.471 − 18.574) / (1/11.3 − 1/13.8) = 9.897 / 0.016032 = **617.4 K·mm**
- a = 18.574 − 617.4/13.8 = **−26.16 K**
- Δ = 0 于 g = 617.4/26.16 = **23.60 mm** ⇒ 盒边长 2×(23.60 + 12.7) = **72.6 mm**

反过来验：纯 1/g 模型（a = 0）要求 18.574×13.8 = 28.471×11.3，实际 256.3 vs 321.7（差 20 %），
所以「纯 1/g」不成立，带常数项的版本才过两点——但两点定两参**必然**过两点，这只是一条
**可证伪的预测**，不是结论：

> 若在 **68 mm 盒**（68×68×300 ≈ 1.39 M 格，约 53 mm 盒 1.65 倍的算力）上跑 30 s / 879 K，
> 模型给出的表面差是 **+2.8 K**；判据取 **472.93 ± 5 K**（含模型自身的截距误差余量）。
> 落在带内 ⇒「壁距主导」成立；若仍 >15 K ⇒ 该模型被证伪，残差必须另找通道。

这条把「要不要投几天做 3D 轴对称/周期扇区域」变成一个更便宜的判决：先跑一个 68 mm 盒（~2.5 h），
用同一套探针即可判。已备好派生配置的生成规则（球心移到 0.034、所有探针 x/y 同步平移 10.5 mm），
待 736/688 两条腿腾出 GPU 后执行。

## 8.36 六温度 × 150 s 全表与逐项判决（2026-11-16，首个 6/6 完整集）

在此之前 688 K 的 150 s 3D 腿一直缺（30 s 腿也缺），所以 §8.25/§8.21 的表只有 5 行。
688 K 腿于 06:54 完成（150 s，537.44 K，无 `NANCHECK`），六对齐全。

表由 `scripts/experiments/six150_table.py`（无参数）生成；判决由
`scripts/experiments/judge_tolerance_bench.py --side ax=<ax 树> --side 3d=<3D 树> --times 150`
逐温度跑出（带宽：球心 ±10 K、表面 ±20 K、转化率 ±2 pp、物种质量 5 % 且 1e-7 kg 地板）：

| T [K] | 表面 ax/3D [K] | Δ表面 | 球心 Δ | X ax/3D [%] | ΔX [pp] | 判决 |
|---|---|---|---|---|---|---|
| 633 | 474.33 / 487.22 | +12.90 (+2.72 %) | +6.65 | 0.000 / 0.000 | +0.00 | **PASS** |
| 688 | 521.86 / 537.44 | +15.58 (+2.99 %) | +7.83 | 0.063 / 0.152 | +0.09 | FAIL（物种） |
| 736 | 567.37 / 584.72 | +17.34 (+3.06 %) | +8.81 | 0.675 / 1.535 | +0.86 | FAIL（物种） |
| 783 | 610.38 / 627.44 | +17.06 (+2.79 %) | +9.47 | 4.576 / 8.691 | +4.11 | FAIL（物种 + X） |
| 831 | 642.42 / 666.63 | +24.21 (+3.77 %) | +9.16 | 17.752 / 28.137 | +10.39 | FAIL（表面 + 物种 + X） |
| 879 | 676.26 / 824.34 | +148.08 (+21.90 %) | +8.78 | 40.232 / 53.135 | +12.90 | FAIL（表面 + 物种 + X） |

读法（三条结构性事实）：

1. **球心六条全 PASS**，Δ = +6.65 … +9.47 K（1.5–2.3 %，按壁温差归一 1.5–4.8 %）：符号一致、
   幅值有界，且随温度**不增长**。这是唯一一条在整段温度上稳定的判据。
2. **表面在 ≤ 783 K 全 PASS（+2.7…+3.1 %），831 K 起出带**（+3.77 %），879 K 爆到 +21.90 %。
   按 L18，1 mm 网格上表面判据本就没有收敛（∂`TS_surface`/∂DX ≈ −110 K/m ⇒ 20 K ≈ 0.18 mm），
   所以 831/879 的“出带”不能全部记在求解器账上。
3. **转化率先于表面出带**：783 K 时 ΔX 已 +4.11 pp（X 只有 4.6 %，相对差 1.9×），而表面仍在带内。
   这是点火期（≈780–830 K）两侧反应时程不同的直接表现 —— 与 879 K 的在带外 148 K 表面差是同一件事
   的两个侧面（§8.23/§8.25）。

物种质量在 688 K 起就 FAIL，但按 `L20`，ax 侧组分边界通量（`sp_boundary_H` 已移除、回落值差 59×）
本身不可引用，所以物种列**暂不参与判决**；`judge_tolerance_bench` 保留这几行只为留痕。

预注册的 68 mm 盒腿（`T879_park6_3d_probe30s_box68.yaml`，预测 +2.8 K / 判据 472.93 ± 5 K）已按
§8.35 排入 GPU 链；它检验的是“表面残差是否由壁距主导”，不改变本表。

## 8.37 点火时刻差（`ignition_onset.py`）：3D 比 ax 早 9–14 s 起反应

前面几节一直说「差异来自点火时刻不同」，但那是断言，不是读数。这一节把它测出来：
`scripts/experiments/ignition_onset.py` 读两侧的 `wood_S_global_integral.csv`，换算成
`X(t) = 1 − m(t)/m(0)`，然后给出 `X` 首次达到 1 % / 5 % / 10 % 的时刻（样本间线性插值）、
以及 `dX/dt` 最大的时刻。原始输出：
`tests/docs/experiments/park6_3d_2026-11-01/logs/ignition_onset_6x.txt`。

| T [K] | t@1% ax | t@1% 3D | 差 [s] | t@5% ax | t@5% 3D | 差 [s] | X_end ax / 3D |
|---|---|---|---|---|---|---|---|
| 633 | — | — | — | — | — | — | 0.000 / 0.000 |
| 688 | — | — | — | — | — | — | 0.001 / 0.002 |
| 736 | — | 140.86 | （只有 3D 过 1 %） | — | — | — | 0.007 / 0.015 |
| 783 | 119.69 | 105.61 | **−14.09** | — | 135.62 | — | 0.046 / 0.087 |
| 831 | 91.60 | 80.24 | **−11.36** | 116.43 | 103.00 | **−13.43** | 0.178 / 0.281 |
| 879 | 71.28 | 62.06 | **−9.22** | 90.51 | 79.55 | **−10.96** | 0.402 / 0.531 |

三条读数：

1. **反应时钟整体前移 9–14 s**：每个已在反应的温度上，3D 都先越过 1 % 与 5 %；阈值越高差越大
   （831 K：1 % 差 −11.4 s、10 % 差 −14.8 s），说明不是「起点跳了一下」而是**整段反应更早、更快**。
2. **879 K 的峰值时刻差 28 s**：`dX/dt` 最大点 ax 149.5 s、3D 121.5 s ⇒ 3D 的反应峰在窗口内就到了，
   ax 的还在窗口末端。这正是 879 K 表面差在 120→150 s 从 +33 K 跳到 +148 K 的来源。
3. **736 K 是「单侧越过阈值」的边界情形**：3D 在 140.9 s 过 1 %，ax 到 150 s 仍未过 ⇒ 30–60 s 段
   两者都在带内（§8.36），但反应已经开始分岔。

机制读法：3D 表面更热（783 K 时 +17 K），Arrhenius 速率对温度的指数依赖把这点温差放大成
「提前 10 s 级」的时钟差；点火之后自加热反过来又拉开温差，形成正反馈。这是 `L19`（几何）在
反应段的**表现方式**，而不是另一条独立的缺陷——所以修的方向仍是几何/网格，不是改动力学常数。

## 8.38 六温度判决 + 点火时钟合看

- **点火阈值以下（633/688/736 K）**：球心/表面/转化率全在带内，判决 PASS。
- **783 K 起**：转化率先出带（+4.11 pp，此时 X 只有 4.58 %），而点火时钟差 −14.1 s 正好是解释；
  表面仍在带内。
- **831/879 K**：表面也出带（+24.2 / +148.1 K），时钟差 −11.4 / −9.2 s 且峰值前移 28 s。

### 反应时钟差是「热轨迹」而不是「动力学」——判别读数

时钟早 9–14 s 有两种可能：(a) 两侧动力学不同（同一温度下 3D 反应更快）；(b) 动力学相同，
只是 3D 先热到那个温度。判别办法：**看每个转化率阈值被越过时，两侧的表面温度是否相同**。
`ignition_onset.py --surface-csv TS_surface_point.csv`（默认开）就在表里多打这几行。

| 温度 | `T_surf@1%` ax / 3D [K] | 差 | `T_surf@5%` ax / 3D | 差 | `T_surf@10%` ax / 3D | 差 |
|---|---|---|---|---|---|---|
| 783 | 581.68 / 583.76 | **+2.08** | — / 616.42 | — | — | — |
| 831 | 588.70 / 591.26 | **+2.56** | 619.98 / 625.39 | **+5.41** | 632.46 / 639.98 | **+7.52** |
| 879 | 595.49 / 598.91 | **+3.42** | 627.56 / 634.31 | **+6.75** | 640.48 / 649.63 | **+9.16** |

读法：3D 的表面在 150 s 时整体比 ax 热 **+17 K**，但在「刚到 1 % 转化」的那一刻只热 **+2.1…+3.4 K**。
也就是说 3D 并没有在更低的温度下反应得更快——它需要**几乎相同的表面温度**才到同样的转化率，
只是**先到达**那个温度。⇒ 动力学（指前因子/活化能）两侧一致，差的是热轨迹；于是差别归到
`L19`（几何散热）与 `L18`（1 mm 表面判据未收敛），而不是改速率常数。

阈值越高、温差越大（+2.6 → +10.4 K）的原因也是热轨迹：反应放热会进一步加热表面，3D 因为
起点更早，累积放热更多，于是 5 %/10 % 时表面更热。这是同一机制的二阶效应，不是新的自由度。

## 8.39 预注册判决：68 mm 盒 —— 壁距模型被**证伪**

`§8.35` 曾用两个盒尺寸（48 mm 壁距 11.3 mm、53 mm 壁距 13.8 mm）拟合
`Δ = a + b/g`，得到零点 `g = 23.6 mm`（即 72.6 mm 盒），并预注册：**68 mm 盒的 30 s 表面差应为 +2.8 K，
判据 `472.93 ± 5 K`**。

读数（`runs/park6_probe30s/three_d_box68_30s`，`LBM finished`，无 `NANCHECK`，wall 2861 s）：

| 盒尺寸 | 壁距 g [mm] | 3D 表面 30 s [K] | Δ vs ax 472.93 K |
|---|---|---|---|
| 48 mm | 11.3 | 501.40 | +28.47 |
| 53 mm | 13.8 | 491.50 | +18.57 |
| **68 mm** | **21.3** | **492.33** | **+19.40** |
| 预测（壁距模型） | 21.3 | 475.7 | +2.8 |

**判决：预注册不成立，误差 +16.6 K。** 68 mm 盒比 53 mm 盒只降了 0.8 K（491.50 → 492.33 反向 +0.83 K），
而模型要求它降到 475.7 K。⇒

1. **壁距（`1/g`）不是驱动量**：把盒从 53 mm 放大到 68 mm（壁距 +54 %）几乎没影响；
2. 48 → 53 mm 的那 10 K 更像「盒太小时壁面/开口的挤占效应」，53 mm 之后已饱和；
3. 于是 `L19` 里「周长 +27.3 % / 开口面积 +35.5 %」这一族解释**也不成立**——它们都随盒尺寸变化，
   而读数对盒尺寸不敏感。

**结论**：残差**不是盒形几何**，而是与盒尺寸无关的**内在差异**——即 3D 与 ax 在**同一球体上的
离散化/界面处理**不同（标量格子 D3Q7 vs D2Q5、切格界面度量）。这与用户提出的「PLIC 在 3D 可能有缺陷」
方向一致，`L18`（1 mm 表面判据未收敛）也落在同一处。

复现：`.venv\Scripts\python.exe -m cli -c configs/park6_3d_2026-11-01/parity/T879_park6_3d_probe30s_box68.yaml`

## 8.40 PLIC 界面账簿：两侧**逐位相同**——不是 3D 的缺陷（回应「3D 的 PLIC 可能有问题」）

怀疑点：3D 用 PLIC 切格重建界面，若其在 3D 有缺陷（面积/固相分数分布错），反应面积与辐射面积就会偏，
从而表现为「3D 更热、转化更快」。

测法：新探针 `scripts/experiments/probe_interface_measures.py`（只读档案，不起求解器），把
`radiation_surface`（按 `set_radiation_surface` 的契约存 `S/V·dx`）与 `exchangeSurface` 换算成
物理面积：

- 3D：`A = Σ field·dx²`
- ax：`V_cell = 2πr·dr·dz`，`A = Σ field·V_cell/dx`

t=0 档案（`runs/park6_six/T783_{3d,ax}150/ckpt/step_0000000.npz`），R = 12.7 mm：
解析 `V = 8580.247 mm³`、`A = 2026.830 mm²`。

| 账簿 | 3D [mm²] | ax [mm²] | 3D/ax | 3D/解析 | ax/解析 |
|---|---|---|---|---|---|
| `TS_radiation_surface` | 479.58952 | 479.58952 | **1.00000** | 0.23662 | 0.23662 |
| `TS_exchangeSurface` | 858024.66480 | 858024.66441 | **1.00000** | 423.33 | 423.33 |
| 固相体积 [mm³] | 5148.148 | 5148.148 | 1.00000 | 0.60000 | 0.60000 |

结论三条：

1. **两侧界面账簿逐位相同**（面积、交换面积、固相体积三项都到 8 位有效数字）⇒ PLIC 侧**不可能**
   解释 3D 与 ax 的差；这一条排除，和「账簿逐位相同」的其他四项一致。
2. `solid` 体积恰好是解析球体的 **0.6000**（即颗粒内孔隙率 0.4），两侧同为 0.6 ⇒ 占用分布一致。
3. **`TS_radiation_surface` 只有解析 `4πR²` 的 0.2366 倍——这是带吸收率，不是归一化错误**
   （初版这里写成「共享的 4.2 倍偏小，待查」，已证伪）：运行日志写得很清楚

   ```
   radiation deposition = band (bandEnergyBook=continuous): a_s=180 1/m x lambda=0.0015 m x passes=1
       -> total absorbed G=1-exp(-passes*a_s*lambda)=0.236621
   band radiation book=continuous: gain=0.236621 area=0.00202682992 m^2 cells=82 ...
   ```

   即 `area = 2026.83 mm²`（正是 `4πR²`），`gain = 1−exp(−180×0.0015) = 0.236621`，而
   `2026.82992 × 0.236621 = 479.58952 mm²`——与档案里的和**逐位相同**。所以该字段存的是
   「被带吸收的那部分界面面积」，两侧都正确。教训：**读数比值先查日志里是否已印出同一个数**，
   不要先假设它是缺陷（这是本会话第三次「把日志里印着的解释当成谜」）。

⇒ 剩下的候选面收窄为：**标量格子 D3Q7 vs D2Q5 的导热离散**与**流动格子 D3Q19 vs D2Q9 的对流**，
两者都在「同一几何、同一账簿」下操作。这与用户「中心与总转化率好好比对」的判断一致：表面单点
本身受格点精度限制（`L18`），而中心在六温度下都只差 6.6–9.5 K。

## 8.41 转化率对齐（去时钟）：3D 用**更冷的球心**达到同一转化率

用户口径：「表面受格点精度限制，重点比中心与总转化率」。为此新增 `curve_align.py`：
第一张表是原始时序，第二张表是**按转化率对齐**——同一 `X` 下两侧各自的球心温度。这是去掉时钟的自由量。

数据（150 s 腿）：

| 温度 | X | t ax [s] | t 3D [s] | T_c ax [K] | T_c 3D [K] | ΔT_c [K] |
|---|---|---|---|---|---|---|
| 783 K | 1 % | 119.69 | 105.61 | 400.65 | 381.85 | **−18.80** |
| 831 K | 1 % | 91.60 | 80.24 | 365.82 | 348.73 | **−17.09** |
| 831 K | 5 % | 116.43 | 103.00 | 413.16 | 390.45 | **−22.71** |
| 831 K | 10 % | 132.18 | 117.37 | 444.51 | 421.55 | **−22.96** |

读法（重要，且与「只是时钟差」的说法**部分矛盾**）：

1. 在**同一转化率**上，3D 的球心比 ax 冷 17–23 K——若两者物理等价、只是时钟平移，这一列应≈0。
2. 但同一时刻 3D 的**表面**更热（783 K：+17 K）。所以「球心冷、转化多」意味着 3D 的反应更集中在
   **更薄更热的壳层**里：壳层温度略高就足以用 exp 放大出更多转化，而球心因为导热更慢还在后面。
3. 因此这条读数**还不能**裁决「动力学是否相同」：球心温度不是反应速率的充分表征量，
   反应速率是 `exp(−Ea/RT)` 对**整场**的积分。
4. 已有的另一条读数（`§8.37` 判别表）：两侧到同一 `X` 时**表面点温度只差 +2.1…+9.2 K**，
   说明「需要多热才反应」两侧接近；这偏向「动力学相同、剖面形状不同」。

⇒ 要真正裁决，必须在**同一 `X` 的瞬间比整场**（`Σ solid·V·exp(−Ea/RT)` 与径向剖面），
而现有档案的 checkpoint 间隔是 25 s / 100 s，取不到 105.6 s 那一刻。已排队一个
**783 K、checkpoint 5 s** 的对照对（两侧），出数后用 `reactivity_weighted_ratio` 的积分形式在
`X = 1 %` 那一刻对比。这是把「球心差」升级成「速率判据」的下一步。

复现：`.venv\Scripts\python.exe scripts\experiments\curve_align.py --ax runs/park6_six/T783_ax150/T783 --3d runs/park6_six/T783_3d150/T783 --times 150`

### 速率对比（去时钟的第二个量）：同一表面温度下的 `dX/dt`

球心温度不是速率的好表征（反应发生在热壳层），所以再做一条：**在同一表面温度**上比
`dX/dt`（由 `X(t)` 中央差分，探针间隔 1 s）。若两侧在这一列上重合，则 Arrhenius 律相同，
差别只是热剖面形状。

| 温度 | `T_s` | `dX/dt` ax [1/s] | `dX/dt` 3D [1/s] | 比 |
|---|---|---|---|---|
| 783 K | 520 | 3.3e-05 | 3.7e-05 | 1.098 |
| 783 K | 560 | 2.34e-04 | 2.53e-04 | 1.079 |
| 783 K | 600 | 1.27e-03 | 1.20e-03 | **0.943** |
| 831 K | 520 | 3.3e-05 | 3.9e-05 | 1.192 |
| 831 K | 560 | 2.39e-04 | 2.62e-04 | 1.096 |
| 831 K | 600 | 1.26e-03 | 1.24e-03 | **0.977** |
| 831 K | 620 | 2.56e-03 | 2.34e-03 | 0.917 |
| 831 K | 640 | 4.63e-03 | 4.19e-03 | 0.905 |
| 879 K | 520 | 3.5e-05 | 3.3e-05 | 0.925 |
| 879 K | 560 | 2.32e-04 | 2.50e-04 | 1.079 |
| 879 K | 600 | 1.25e-03 | 1.21e-03 | 0.969 |
| 879 K | 620 | 2.49e-03 | 2.35e-03 | 0.944 |
| 879 K | 640 | 4.69e-03 | 4.17e-03 | **0.890** |

三条读法：

1. **同一表面温度下两侧速率只差 −11 %…+19 %**，而同一时刻的转化率差是 **1.3–1.9 倍**。
   ⇒ 转化率差的主体来自**热轨迹/剖面**，不是速率常数。
2. 比值随温度**单调下降**（520 K 时 1.1–1.2，640 K 时 0.89–0.95）——不是随机散布，而是小的系统性斜率差，
   对应**有效活化能的微小偏置**（两侧都是同一组 `R1_wood_to_tar` 参数，偏置应来自温度场分布，
   例如 3D 的壳层更薄更热使得同一"表面点温度"对应的整体更热）。
3. 结论对「一致」的定义很关键：**同一状态下速率一致到 10–20 %；同一时刻转化率差到 2 倍**。
   前者是物理一致，后者是时钟一致。用户要的「总转化率好好比」应在**去时钟**后判。

复现：`curve_align.py --ax <ax腿> --3d <3d腿> --times 150 --surface-levels 520,560,600,620,640`

### 8.42 300 s 长程的**预注册**判据（在数据出来之前写死）

先写判据、后看数，避免"事后找解释"。已被测到的量：

- 反应**时钟**：3D 比 ax 早 9.2–14.1 s 到 1 %（`ignition_onset.py`，150 s 腿）；
- 反应**速率**（同一表面温度）：两侧比 0.89–1.19（`curve_align.py` 第三表）；
- 球心（同一转化率）：3D 冷 17–23 K。

设 `lag` = 该温度下 1 % 交点的 lag（783 K: 14.09 s；879 K: 9.22 s）。两条互斥假设：

| 假设 | 含义 | 定量判据（预注册） |
|---|---|---|
| **H-shift（纯时钟平移）** | 3D 曲线 = ax 曲线沿时间轴左移 `lag` | 平移后逐点 `|ΔX| ≤ 2 pp` 且 `X(300 s)` 差 ≤ 2 pp；`dX/dt` 与 `T_s` 曲线重合（已成立 0.89–1.19） |
| **H-slope（速率/功率差）** | 转化率比随时间增长 | 平移后 `ΔX` 随时间单调增大、或 300 s 处 > 2 pp |

判读规则（预先写死，不留回旋）：

- 若 **H-shift** 成立 ⇒ 3D 与 ax **物理一致**，差值是一条 10 s 的时钟（由热剖面造成），
  「总转化率一致」成立（去时钟意义），残差归 `L18`（表面不可作判据）+ 壳层热剖面，**不改物理**；
- 若 **H-slope** 成立 ⇒ 存在真实的速率/功率差，必须继续查（候选：切格壳层热容分配、
  标量/流场格子离散差异），并把该判据的实测差值写进 `L18`。

无论哪种，300 s 的 `X(300 s)`、`T_centre(300 s)`、`T_surface(300 s)` 三行都进审计报告 §3 表，
并且**表面只作参考**（用户 2026-11-16 指示：表面格点误差大，重点看中心与总转化率）。

复现：
```
curve_align.py --ax runs/park6_long/T783_ax300/T783 --3d runs/park6_long/T783_3d300/T783 \
               --times 60,120,180,240,300 --surface-levels 520,560,600,620,640
ignition_onset.py --ax ... --3d ... --levels 1,5,10 --surface-csv TS_surface_point.csv
```

#### 8.42 的 300 s 分支（写于 3D 长程腿完成之前）

150 s 的判决已按上面的判据给出（736/783 = H-SHIFT，831/879 = H-SLOPE）。300 s 的判决输入由等待器一次
写进 `logs/judge300_6x.txt`（`long300_table` + 两条 `curve_shift_gate` + `parity_verdict_table --layout long`）。
**在文件存在之前，本仓库不引用任何 300 s 的 3D 数值**。三种可能结果的读法先写死：

| 300 s 结果 | 说明 | 后续动作 |
|---|---|---|
| 去时钟后 `\|ΔX\| ≤ 2 pp`（H-SHIFT 在长程仍成立） | 转化率差是**相位**，不是终点：两侧最终都趋向 `X→1`，只是 3D 早到 | 判据按「同一转化率比温度」；`§8.49.4` 的口径翻转是唯一需要用户裁定的分歧点 |
| 去时钟后 `\|ΔX\| > 2 pp` 且随 `t` 单调增（H-SLOPE 延续） | 存在**真实的速率/功率差**，不是相位 | 与 `§8.37`（同 `X` 下表面只差 +2.1…+13.5 K）矛盾者优先复核；按 `§8.46` 的 Arrhenius 闭合反推等效 `ΔT` |
| 一侧已经饱和（`X > 95 %`）导致无法比较 | 饱和段没有分辨率 | 该温度只在**饱和前**的窗口内判决，并在表里注明窗口 |

饱和判据：`min(X_ax, X_3D) > 95 %` 时该温度的 300 s 转化率行不算判决（ax 879 K 在 300 s 已是
98.82 %，已经越线 ⇒ 879 K 的 300 s 判决只能取更早的窗口，或改用表面温度列 `±20 K`）。

复现（三条，全部只读）：`.venv\Scripts\python.exe scripts/experiments/long300_table.py --time 300`、
`... curve_shift_gate.py --ax runs/park6_long/T879_ax300 --three-d runs/park6_long/T879_3d300`、
`... parity_verdict_table.py --layout long --root runs/park6_long --time 300`。

## 8.43 「3D 的 PLIC 是不是坏了」——体积分布与界面面积的直接检查

界面**总量**已逐位相同（§8.40）。这一节回答更细的问题：两个卡尺把同一个球体积
**按半径分布**是否也一样？工具 `scripts/experiments/probe_shell_geometry.py`（只读档案）。

⚠ 首版有 bug：ax 侧按**柱半径** `r` 分箱，而 3D 侧按**球半径** `|x−c|`，量不同 →
轴心格误差 +1802 %。修正为两侧都按球半径后：

| 球壳 [mm] | V_3D [mm³] | V_ax [mm³] | 解析 [mm³] | 误差 3D | 误差 ax |
|---|---|---|---|---|---|
| 0–1 | 1.20 | 3.77 | 2.51 | −52.3 % | +50.0 % |
| 1–2 | 15.60 | 15.08 | 17.59 | −11.3 % | −14.3 % |
| 2–3 | 49.20 | 64.09 | 47.75 | +3.0 % | +34.2 % |
| 5–6 | 231.60 | 211.12 | 228.71 | +1.3 % | −7.7 % |
| 8–9 | 553.20 | 490.09 | 545.38 | +1.4 % | −10.1 % |
| 11–12 | 1009.17 | 874.62 | 997.77 | +1.1 % | −12.3 % |
| 12–13 | 780.23 | 868.15 | 805.21 | −3.1 % | +7.8 % |
| **合计** | **5148.148** | **5148.148** | **5148.148** | 0.0 % | 0.0 % |

读法：

1. **总量逐位相同**（5148.148 mm³ = 4/3πR³·0.6，两侧都是）；
2. 中间球壳（5–13 mm）两侧都在 **±12 %** 内，3D 更平滑、ax 在近轴 2–3 个格上更噪（环粗、格数少）；
3. 轴心格两侧都有 50 % 级误差——**同一个方向相反**，属 1 mm 格宽对 1 mm 小球的固有粗糙
   （不是 3D 独有缺陷）。

⇒ **没有证据表明 3D 的 PLIC 在几何上坏了**：界面面积逐位相同、体积分布误差量级与 ax 相当。
3D 独有的差别是**表面格切得更多**（`TS_radiation_surface` 4228 个壳格 vs ax 82 个环格），
这影响的是「同一功率摊在多少格上」，而总功率已证明相同（§8.31）。

### 8.44 预注册判据的首次应用（150 s 数据）：≤783 K 是纯时钟平移，≥831 K 不是

`scripts/experiments/curve_shift_gate.py` 按 §8.42 的判据直接出结论：把 3D 的 `X(t)`
沿时间轴平移「实测点火滞后」后，逐点比 `|ΔX|`。

| 温度 | 滞后 [s] | 平移后最大 `\|ΔX\|` | 结论 |
|---|---|---|---|
| 736 K | −？（0.5 % 门槛） | **0.023 pp** | **H-SHIFT** |
| 783 K | −14.09 | **0.489 pp** | **H-SHIFT** |
| 831 K | −11.36 | **3.148 pp** | H-SLOPE |
| 879 K | −9.22 | **7.732 pp** | H-SLOPE |
| 688 K | — | 转化率仅 0.06/0.15 %，不到判据门槛 | 不判 |

读法：

1. **≤783 K：总转化率差异就是那 10–14 s 的时钟**。去掉时钟后两条曲线在 0.5 pp 内重合
   ——这正是你要的「总转化率好好比对」的答案：**同一时钟下一致**。
2. **≥831 K：多出真实的速率差**（3.1 pp → 7.7 pp，随温度升高），且已排除速率常数
   （同表面温度下 `dX/dt` 只差 −11…+19 %，§8.41）⇒ 多出来的部分来自 3D 的高温段更热、
   点燃后自加热更强，把曲线斜率抬高。
3. 736 K 的 0.023 pp 是对「预注册判据」最强的旁证：转化率只有 0.5–1.5 % 时两条曲线仍严丝合缝，
   说明滞后不是拟合出来的自由度。

注：这张表只用到 150 s；300 s 长程跑完（`runs/park6_long`）后用同一条命令复判，
并把 `X(300 s)`、`T_centre(300 s)` 一并写进审计表 §3.5。命令：

```
.venv\Scripts\python.exe scripts\experiments\curve_shift_gate.py ^
    --ax runs/park6_long/T879_ax300 --three-d runs/park6_long/T879_3d300
```
**补充：H-SLOPE 的形状（去时钟后逐点，15 s 网格）**

831 K（`--lag 11.36`）：

| t [s] | `X_ax` [%] | `X_3D(t−lag)` [%] | Δ [pp] |
|---|---|---|---|
| 72 | 0.155 | 0.119 | −0.036 |
| 87 | 0.681 | 0.654 | −0.027 |
| 102 | 2.145 | 2.291 | +0.147 |
| 117 | 5.146 | 5.770 | +0.624 |
| 132 | 9.931 | 11.415 | +1.483 |
| 147 | 16.316 | 19.134 | +2.817 |

879 K（`--lag 9.22`）：

| t [s] | `X_ax` [%] | `X_3D(t−lag)` [%] | Δ [pp] |
|---|---|---|---|
| 70 | 0.871 | 0.859 | −0.012 |
| 85 | 3.393 | 3.764 | +0.371 |
| 100 | 8.609 | 9.969 | +1.360 |
| 115 | 16.342 | 19.520 | +3.178 |
| 130 | 25.863 | 31.817 | +5.954 |
| 145 | 36.389 | 44.122 | +7.732 |

要点：**去时钟后，诱导期内差值为 0（`|Δ| < 0.04 pp`），只在 `X > 1 %` 之后开始涨，
且涨得与 `X` 成比例**：

- 831 K：`X_3D/X_ax` = 1.150（t=132）→ 1.173（t=147）
- 879 K：1.230（t=130）→ 1.213（t=145）

即**点燃后 3D 的转化速率高约 15–23 %**，且该倍数几乎与温度无关。这不是新机制：§8.41 已量到
「同表面温度下 `dX/dt` 比 = 0.89–1.19」，本节 1.15–1.23 与之同量级。按 `dX/dt ∝ exp(−Ea/RT)`、
`Ea = 148 kJ/mol` 反算，**15–23 % 的速率差等价于反应壳层有效温度高约 5–7 K**——与「3D 表面高
17–24 K、但反应壳层在表面以内若干格」完全相容。

⇒ `H-SLOPE` 段 = 同一个 ≤20 % 的有效活化偏移，被「反应→更热→更快」的正反馈放大成 3–8 pp。
要压到 2 pp 以内，需要的是把两侧反应壳层温度对齐（≤0.5 mm 双侧加密或等价口径），
而不是改任何速率常数。

### 8.45 转化率的**径向分布**：差异全部集中在最外 2 mm

工具 `scripts/experiments/probe_conversion_profile.py`（只读档案）+ 门
`tests/misc/test_probe_conversion_profile.py`（6 腿：同档案 ⇒ 0、外层消耗只在外层箱、
质量加权口径、空固相、错 rank、环权重）。783 K × 150 s，两侧同一 `step_0000000` / `step_0060000`：

| r [mm] | 固相份额 3D | `X_3D` [%] | 固相份额 ax | `X_ax` [%] | ΔX [pp] |
|---|---|---|---|---|---|
| 0–7 | 15.3 % | 0.00 | 16.9 % | 0.00 | +0.00 |
| 7–8 | 8.0 % | 0.10 | 9.3 % | 0.07 | +0.03 |
| 8–9 | 10.8 % | 0.43 | 9.5 % | 0.25 | +0.18 |
| 9–10 | 13.1 % | 1.45 | 13.4 % | 0.83 | +0.62 |
| 10–11 | 16.4 % | 4.80 | 16.8 % | 2.85 | +1.95 |
| 11–12 | 19.7 % | 15.06 | 17.0 % | 8.47 | +6.58 |
| 12–13 | 15.3 % | **28.59** | 16.9 % | **14.53** | **+14.07** |

（`ΔX` 之和 × 各箱份额 = 总差 3.85 pp，与 `six150_table` 的 +4.11 pp 相差 0.26 pp；
差在我这里的权重口径——本工具用 `dx³·solid` 与 `2πr·dr·dz·solid`，树内 CSV 用求解器自己的
度量。**只用于比形状，不作为总转化率读数**。总转化率仍以 `six150_table.py` 为准。）

结论：

1. **`r < 7 mm` 完全一致**（两侧都是 0.00 %）；差异从 9 mm 起出现，11–13 mm 贡献了几乎全部。
2. **同一时刻，3D 最外一层转化了 28.6 %，ax 只有 14.5 %**——差一倍。这与「3D 表面高 17 K、
   点火早 10–14 s、点燃后速率高 15–23 %」是同一件事的三个侧面。
3. 因此 3D/ax 的残差**不是**一个「整体偏移」，而是**壳层反应更强的局部效应**；
   球心温度、总转化率之所以在低温段能对上，是因为芯部本来就没反应。

⇒ 与 §8.44 完全一致：要把 ≥831 K 的 `X` 压到 2 pp 内，要改的是**壳层温度路径**
（≤0.5 mm 双侧加密，或对壳层单独口径），不是速率常数、也不是账簿。

### 8.46 闭合：测到的温差 **就是** 转化率差的全部来源（同一 Arrhenius 律复算）

§8.45 说差异集中在最外 2 mm（同刻 28.59 % vs 14.53 %，比 1.968×），§8.27 说那里 3D 高 +18.63 K。
两件事能不能是同一件事？用声明的 `Ea = 148 kJ/mol`（`R1_wood_to_tar`）复算
`r = exp(Ea/R · (1/T − 1/(T+ΔT)))`：

| `T` [K] | `ΔT=+18.6 K` ⇒ 速率比 | 速率比 1.97 需要 `ΔT` | 速率比 1.20 需要 `ΔT` |
|---|---|---|---|
| 450 | 4.81 | 7.8 K | 2.1 K |
| 500 | 3.59 | 9.7 K | 2.6 K |
| 550 | 2.88 | 11.8 K | 3.1 K |
| 600 | 2.44 | 14.0 K | 3.7 K |
| 650 | 2.14 | 16.5 K | 4.4 K |
| 700 | 1.93 | 19.2 K | 5.1 K |

读数：

1. 壳层实际温度约 610–635 K（150 s 表面 627 K / 610 K），在该区间 **`+18.6 K` 对应速率比 2.3–2.4**，
   而实测壳层比是 **1.97**；反过来，1.97 只需要 `ΔT = 14–16 K`。**同量级、略偏保守一侧**——
   即“3D 壳层更热 ⇒ 反应更快”在数量上成立，不需要第二个机制。
2. 全局速率比 1.15–1.23（§8.44）在 450–700 K 只需要 **`ΔT = 2.1–5.1 K`**——反应带比表面深几格，
   历史平均温差自然比表面温差小一个量级，方向与量级都自洽。
3. 因此**没有独立的“转化率缺陷”可修**：把温度场对齐（壳层加密），转化率差会跟着走。
   这与 §8.44（同表面温度下速率只差 −11…+19 %）互为交叉验证。

口径声明：`X` 是 150 s 的**历史积分**，不是状态量，所以上面的映射是**量级/方向**上的闭合，
不是逐点恒等式——不能用它反推“精确等效温差”。

## 8.47 不可构造的隔离实验，以及由此发现的一个真实缺陷（化学关闭 + 混合物物性）

原计划：把孪生配置的 `module.chemistry` 与 `module.radiation` 关掉，只留热路径，看点燃前的
+4.25 K（5 s）/ +10.90 K（30 s）还在不在（预注册判据：仍 > 8 K ⇒ 热路径唯一原因；< 4 K ⇒ 化学侧也有份）。

**该实验不可构造。** 实测（`configs/_nochm/_smoke_ax_nochm.yaml`，0.5 s 冒烟）：

| 配置 | 0.5 s 时的 `tmax` | 0–0.5 s `TS_surface` |
|---|---|---|
| 原孪生（`chemistry: true`） | **783.00 K**（= 壁温，正常） | 305 → 326 K（正常升温） |
| 关闭化学/辐射 | **965.89 K**（壁温只有 783 K，非物理） | 305.0000048 K，**冻结不动** |

原因可查：该案例的 `thermalPropertiesFluid.capacity.type: NASA7`、
`conductivity.type: eucken` 都从**组分数据库**取值，而组分库只在 `module.chemistry: true` 时加载。
关掉化学后没有 cp/k，温度方程不是报错而是**给出垃圾**（固相冻在 305 K，气相报到 966 K）。

### 处置（R16：不许静默胡说）

`src/LBM/config/_config_validator.py` 新增 `_validate_mixture_thermal_without_chemistry()`：
`module.chemistry: false` 且 `capacity.type ∈ {NASA7, mixture}` 或 `conductivity.type ∈ {eucken, mixture}`
⇒ 加载期 **ERROR**，点名两个键、给出实测 965.9 K / 305 K 的读数，并指路
（保留 `chemistry: true`，或把物性换成 `constant/polynomial`）。

门 `tests/misc/test_mixture_thermal_without_chemistry.py`（4 腿，`4 passed`）：命中并点名两个键 /
`chemistry: true` 时不报 / `constant` + 关闭化学时不报 / 语料里（32 份 `chemistry: false`）无新 offender。

### 这条实验线的替代方案

要真正隔离热路径，只有两条路：(a) 保留化学但把动力学前因子置 0（当前无此开关，需新增键）；
(b) 用 `constant` 物性另做一套"纯导热"算例（改变物性口径，不能与判决孪生直接比）。
两者都要新增可测开关，属于新功能，不在本轮范围。

## 8.49 表面差是不是单点探针的假象？——不是（外层壳体积加权）

TS_surface_point 是**一个格点**，L18 已经说过它对 DX 敏感（dTS/dDX ≈ -110 K/m）。
831 K / 879 K 的表面差（+24.21 / +148.08 K）因此需要一次**与被测点无关**的复核。

工具：scripts/experiments/probe_shell_temperature.py。读归档的 TS_S（归一化标量，
T = v_ref + S*v_scale，两侧 
ormalize.Trange = 250-2300 K）与 solid，按**球心半径**取

 >= 11.2 mm 的外层壳，做体积加权平均：3D 权重 dx^3、ax 权重 2*pi*r*dr*dz（R29）。

| T [K] | 单点 TS_surface_point | 外层壳均值（t=0 掩膜） | 全固相均值 |
|---|---|---|---|
| 831 | +24.21 K | **+31.63 K** | +17.39 K |
| 879 | +148.08 K | **+182.60 K** | +116.23 K |

结论：**表面差不是单点采样假象**。同深度的壳层平均比单点还略大（+31.6 vs +24.2、+182.6 vs +148.1），
全固相平均也同号同量级 ⇒ 3D 的整个颗粒确实更热，且越靠外差越大。

## 8.49.1 为什么必须用 t=0 掩膜

第一版按**当前** solid 取壳，831 K 时两侧壳体积已经是 1075.6 vs 687.7 mm3（3D 少 36 %）——
因为热解把外层固相吃掉了，同一个半径带在两边的「剩余固相」不是同一个集合；879 K 更极端
（1503.0 vs 276.3 mm3，-82 %）。此时「外层壳平均」实际在比「外层还剩什么」，不是比温度。

改成 --mask-t0（默认开）：成员与权重都取自同目录的 step_0000000.npz，即**固定一组格子**，
再在这些格子（含已被消耗的）上取温度。掩膜后两侧壳体积变为 1642.1 vs 1602.1 mm3（差 2.4 %），
可比；表 8.49 的两列都是掩膜读数。

## 8.49.2 局限

- 783 K 那行没有 150 s 的 ax 归档（ax 150 s 腿当年按 checkpoint.interval: 1e9 写，只有首帧），
  所以只列 831/879 这两个**出带**的温度——它们正是需要复核的两个；
- 掩膜后仍按「球心半径」分箱，切格表面的**亚格子位置**没有被建模；
  这与 L18 的结论一致（表面判据要么接受带宽，要么加密）。
## 8.49.3 差的径向剖面：芯部也有，越靠外越大

同一把壳层卡尺加 `--r-max`（同一 `t=0` 掩膜）量芯部（`r <= 5 mm`），与全固相、外层壳并排：

| `T` [K] | 芯部 `r <= 5 mm` | 全固相 | 外层 `r >= 11.2 mm` |
|---|---|---|---|
| 831 | **+8.74 K**（501.07 / 509.82） | +17.39 K | +31.63 K |
| 879 | **+62.84 K**（473.26 / 536.11） | +116.23 K | +182.60 K |

两点读数：

1. **单调向外增大**（8.7 < 17.4 < 31.6；62.8 < 116.2 < 182.6）⇒ 差从壳层注入、靠固相导热
   向内传递，与「壳层更热 ⇒ 反应更快」的机制一致，而不是全域平行的偏移；
2. 芯部在 831 K 只差 8.7 K、且那里转化率为 0（§8.45），这解释了为什么**球心温度判据**在六个
   温度上都进带（+6.65…+9.47 K），而表面判据只有 ≤783 K 进带。

## 8.49.4 同刻 vs 同转化率：判据会互相翻转

`curve_align.py` 的第 2 表补了「同一转化率下的**表面**温度」一列（`dT_s`），与既有的
「同一转化率下的球心温度」（`dT_c`）并排。三个温度的点火段读数：

| `T_leg` [K] | `X` | 同 `X` 下 `dT_c` [K] | 同 `X` 下 `dT_s` [K] | 同刻 `dT_c` [K] | 同刻 `dT_s` [K] |
|---|---|---|---|---|---|
| 783 | 1 % | −18.80 | **+2.10** | +9.48 | +17.12 |
| 831 | 1 % | −17.09 | **+3.06** | +9.16 | +24.21 |
| 831 | 5 % | −22.71 | **+4.63** | +9.16 | +24.21 |
| 831 | 10 % | −22.96 | **+7.31** | +9.16 | +24.21 |
| 879 | 1 % | −13.49 | **+3.86** | +8.78 | +148.08 |
| 879 | 10 % | −22.83 | **+9.01** | +8.78 | +148.08 |
| 879 | 20 % | −26.12 | **+13.49** | +8.78 | +148.08 |

读法（本轮的实质）：

1. **同刻比**：球心进带（+8.8…+9.5 K）、表面出带（+17.1 / +24.2 / +148.1 K）；
2. **同转化率比**：表面进带（+2.1…+13.5 K）、球心出带（−13.5…−26.1 K）。

⇒ 两个场的差别不是「整体热一点」，而是**内部梯度形状不同**：同等转化率下 3D 的壳层温度
几乎相同（+2…+13 K），但它的**芯部更冷**（−13…−26 K）。同一时刻看起来「3D 处处更热」，
是因为它先走到更高转化率——把时钟拿掉，热量分布的形状差就显形。

因此**不存在一个能同时让表面与球心都进带的单一口径**：要判「一致」必须先声明比什么
（同刻 or 同转化率）。这是验收判据必须由用户裁定的技术原因，不是流程拖延。

## 8.50 预注册：仅热路径（纯导热）对照——两侧标量格子的有效导热是否相同

**动机**：同转化率下 3D 的壳层温度几乎相同（+2…+13 K）而芯部更冷（−13…−26 K）（§8.49.4）。
这是「热量分布形状不同」的签名，最省事的解释是两侧标量格子（3D = D3Q7，ax = D2Q5）
在 1 mm、切格球面上给出不同的有效导热。到目前为止这只是解释，没有测过。

**构造**（`scripts/experiments/make_thermal_twins.py`，R50 文本外科，两个 donor 均来自
已验证的 judge 孪生）：

| 项 | 值 |
|---|---|
| `module.chemistry` / `module.radiation` | `false` / `false` |
| 流体 cp / k | `constant` 1100 J/(kg·K) / 0.05 W/(m·K) |
| 固相 cp / k | `constant` 1800 J/(kg·K) / 0.2046 W/(m·K) |
| 几何 / 网格 / `DT` / 边界 | 与 judge 孪生逐字相同（不重写） |
| `endTime` | 60 s |
| 输出 | `runs/_heatpath/T783_{ax,3d}` |

生成命令（参数不许改，产物不入库——`configs/_heatpath/` 已在 `.gitignore`）：

```
python scripts/experiments/make_thermal_twins.py \
  --ax-donor configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_judge.yaml \
  --three-d-donor configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe150s_judge.yaml \
  --tag T783 --end-time 60
```

两份派生配置均已 `--check-config` **PASSED**（无 error/无 warning）。

**判据（跑前写死）**：取 `t = 30 s` 的 `TS_center*` 与 `TS_surface*` 探针 CSV（两侧实际都写 `TS_center_point.csv` / `TS_surface_point.csv`，已按 2026-11-16 的 `runs/park6_six/T783_ax150/T783` 目录核对；`scripts/experiments/heatpath_compare.py` 仍按前缀 glob 并要求唯一命中，改名即 `NO TEETH` 退出——不靠写死的文件名）：

- `|ΔT_center| <= 5 K` 且 `|ΔT_surface| <= 10 K` ⇒ 两侧的有效导热在本分辨率下**等效**，
  残差不是标量格子导热，须回到流动/反应耦合；
- `|ΔT_center| > 10 K` ⇒ 格子有效导热**显著不同**，L18 的机制被证实，且这是可修的缺陷
  （而非「几何不同」）。

**参考量级**：化学开启时，783 K / 30 s 的同刻差是表面 +10.90 K、球心 −0.19 K。若纯导热对照
给出的差**远大于**这两个数，说明导热是主项；若在 1–2 K 内，说明导热不是主项。

**派生差异审计**（`scripts/experiments/diff_configs.py`，跑前做的，不是事后）：把派生配置与
donor 的解析树展平成点路径逐项比，只允许六个前缀不同：

```
python scripts/experiments/diff_configs.py --donor <judge> --derived <cond> \
  --expect module.chemistry --expect module.radiation --expect timeControl.endTime \
  --expect sampling.output_dir --expect outputControl \
  --expect thermalPropertiesFluid --expect thermalPropertiesSolid
```

两条孪生都给出 `differences: 32, unexpected: 0`。**32 项差异全部落在允许前缀内**——几何、`DX`、
`DT`、边界条件、32 个探针坐标逐字未动；变的只有化学/辐射开关、四条物性记录、`endTime` 与四个
输出 sink。这条审计同时抓到了我自己的两个错：一开始只重定向 `output_dir`（`vtk/ckpt/snap` 仍指向
donor，e-35 的同族缺陷），以及 `sampling.output_dir` 这个我忘了的第五个 sink。

## 8.52 300 s 长程：ax 侧已落地，3D 侧未到（列内不填预测值）

`scripts/experiments/long300_table.py --time 300` 原样输出（`logs/long300_ax_side.txt`）：

```
### T879: t = 300 s, same caliber (300 s twins)
| quantity | ax | 3D | d (3D-ax) | 3D reached |
| TS surface [K] | 861.42 | -- | -- | 96.0 s |
| TS center [K] | 646.87 | -- | -- | 96.0 s |
| X [%] | 98.822 | -- | -- | 96.0 s |
| cross-check: ax X @150 s [%] | 40.031 | -- | -- | -- |

### T783: t = 300 s, same caliber (300 s twins)
(3D leg not started: runs/park6_long/T783_3d300 does not exist)
```

读法（三条，都不需要等 3D）：

1. **ax 侧 300 s 已跑满**：879 K 转化率 **98.82 %**（150 s 时 40.03 %），783 K **64.57 %** ⇒ 转化率是
   **饱和曲线**，150 s 的 12.9 pp 差里有相当一部分是曲线上的**相位差**，不是终点差。
2. **工具在腿未到位时不填数**：`3D` 列打 `--`，另给 `3D reached` 说明腿跑到哪；`T783` 的 3D 树还不存在，
   行文直接说 "nothing to compare yet"，不会拿 ax 的数冒充对比。
3. **3D 列等 `logs/judge300_6x.txt`**：等待器（`_tmp/wait_and_judge.py`）在四条腿都出现
   `LBM finished` 后写入 `long300_table`、两条 `curve_shift_gate`（§8.42 预注册）与
   `parity_verdict_table --layout long`（同一套四项判据）。在此之前本节不含任何 3D 数值。

*为什么单列出来*：这一节的 ax 数字是已落地的证据，3D 数字是待产出的判决输入；把两者混在一张表里
会让"还差两个数"看起来像"已经有结论"。

## 8.53 初值相同：前 5 s 的 +7 K 不是"起步条件不同"造成的

用外层壳卡尺（`probe_shell_temperature.py`，`t=0` 掩膜）读两条 879 K 腿的**第 0 帧**：

```
## outer-shell temperature, band r >= 11.20 mm
| quantity | ax | 3D | d (3D-ax) |
| band mean T [K] | 305.000 | 305.000 | +0.000 |
| whole-solid mean T [K] | 305.000 | 305.000 | +0.000 |
| shell solid volume [mm3] | 1642.131 | 1602.148 | -0.000 |
```

两条腿的固相初值场逐格同为 305.000 K，外层壳固相体积也一致（1642.1 vs 1602.1 mm³，2.4 %，
差异来自切格离散而不是初值）。而 `gap_trajectory.py` 在 879 K 读到 **t=5 s 就已经 +7.00 K**。

⇒ 这个最早期的差是**动力学产生的**，不是"一边起步更热"。它把"初值 / 探针 / 归一化"这一类解释
一次性排除，并把候选缩到 0–5 s 内的三条路径：

1. 气体加热（壁 879 K 把气加热，3D 盒子开口面积大、气体与颗粒接触更充分）；
2. 颗粒内的固相导热起步（D3Q7 vs D2Q5 的有效导热，§8.50 的纯导热对照正是测这条）；
3. 辐射带沉积的空间分布（总功率两侧逐位相同 16.0449 W，但落到 4228 格 vs 82 环的分布不同）。

**下一步的判别实验**（排在 300 s 链之后，约 10 min GPU）：879 K × 10 s、`checkpoint.interval: 1 s`，
两侧各一条，看 1/2/3/5/10 s 的外层壳差是**线性**（持续加热差）还是**跳变**（某个开关性差异）。
判据同样先写死：若 1 s 处已差 > 3 K ⇒ 起点就在气体/辐射注入；若 1 s 处 < 1 K 而 5 s 处 > 6 K ⇒
是固相导热起步的差异，直接指向 D3Q7/D2Q5。

## 8.54 自动排队：链跑完后不需要人盯着

| 触发 | 动作 | 证据位置 |
|---|---|---|
| 已启动 | `ax T879` / `ax T783` 300 s（已完成） | `runs/park6_long/*_ax300` |
| 已启动 | `3D T879` 300 s（跑中）→ `3D T783` 300 s | `logs/long300_*_run.log` |
| 四条腿日志都出现 `LBM finished` | `_tmp/wait_and_judge.py` 写判决：`long300_table` + 两条 `curve_shift_gate`（§8.42 预注册）+ `parity_verdict_table --layout long` | `logs/judge300_6x.txt` |
| `judge300_6x.txt` 出现 | `_tmp/run_after_chain.ps1` 串行跑四条判别腿：`cond_T783_ax` → [GPU<70 °C] → `cond_T783_3d` → `early_T879_ax` → [GPU<70 °C] → `early_T879_3d` | `logs/after_chain_run.log` |

三条纪律（都来自今天踩过的坑）：

1. **成功判据是日志里有 `LBM finished`**，不是退出码——`exit=1` 会出现在「腿跑完了但我并发起了第二个
   进程」这种情况下（e-11），拿退出码当判据会把好数据判死。
2. **改完等待器/驱动必须重启并核对 PID**：Python 进程用的是它 import 时的代码，改文件对它无效
   （本期两次：PID 10412 根本没起、PID 29968 跑的是旧代码）。
3. **每一步都先降温再起 GPU 腿**（`nvidia-smi` 现测 < 70 °C）；同一台笔记本上 CPU 腿也会把 GPU 烘到
   83 °C 触发看门狗（e-12）。

## 8.55 783 K 两条独立 ax 腿逐位相同 ⇒ 早先"运行噪声 0.06 K / 0.43 K"的说法要撤回

同一台机器、同一二进制、同一 `DT`，两条**独立启动**的 ax 腿（150 s 树与 300 s 树，仅 `endTime`
与输出路径不同）在 t = 150 s 的三个读数：

| 量 | `park6_six/T783_ax150` | `park6_long/T783_ax300` @150 s | 差 |
|---|---|---|---|
| `TS_surface` [K] | 610.32098457 | 610.32098457 | **0.0** |
| `TS_center` [K] | 452.42328569 | 452.42328569 | **0.0** |
| `wood_S` 积分 [kg] | 5.158434622e-03 | 5.158434622e-03 | **0.0** |

即：**ax 在这套配置上是确定性重复的**。那么 e-35 那张表里"783 K 重复性 0.06 K、879 K 0.43 K"
就不能再叫"运行噪声"——0.06 K 那条（610.38 → 610.321）是**代次差**（旧二进制/旧口径），
0.43 K 那条（676.26 → 675.833）来源未查清，**在查清之前不得当作噪声带宽引用**。

处置：

- 判决表里的 ax 150 s 读数一律从**当前**树下读（`six150_table.py` 的默认路径），不引用历史行；
- 若需要真正的重复性数字，必须在同一二进制上串行跑两次同配置（**不能在跑 GPU 腿时做**，
  见 e-12：CPU 腿会把 GPU 顶到 83 °C）。

### 8.55.1 879 K 那 0.43 K 不是配置差（已用 `diff_configs.py` 排除）

`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_fixgeom.yaml`（150 s 腿的
donor）与 `configs/_long/T879_ax300.yaml`（300 s 腿）逐项对比，**只有 5 处差异**：

| 差异 | donor | derived |
|---|---|---|
| `outputControl.{checkpoint,snapshot,vtk}.path` | `runs/park6_judge150/axisym_fixgeom/...` | `.../runs/park6_long/T879_ax300` |
| `sampling.output_dir` | `runs/park6_judge150/axisym_fixgeom` | `runs/park6_long/T879_ax300` |
| `timeControl.endTime` | `150.0` | `300.0` |

即：**几何、物性、边界、探针坐标、`DT`、`DX` 全部相同**，`endTime` 只是多跑一半。
⇒ 0.43 K 只能来自**二进制代次**或**起始状态**，不能来自配置；两条都要靠同二进制串行复跑才能分。

（第一次跑这个对比时我把 donor 传错了：`..._probe150s_judge.yaml` 与 derived 的 `basic.name`
根本不同、且 derived 多出 4 组 `sampling.items`——那是**另一个算例**的配置。教训：对比前先看
`basic.name` 和条目数，条目数不同就说明拿错了 donor。）

### 8.55.2 同算例两跑对比：879 K 的差在**早期就存在并单调增长**，不是"点火后混沌"

工具 `scripts/experiments/repeatability_check.py`（读两条腿的同一探针文件，按若干个时刻列差）：

**879 K · ax · 150 s 腿 vs 300 s 腿**（`TS_surface_point.csv`）：

| `t` [s] | 150 s 腿 [K] | 300 s 腿 [K] | 差 [K] |
|---|---|---|---|
| 60 | 569.038 | 569.026 | −0.012 |
| 100 | 637.814 | 637.624 | −0.191 |
| 120 | 653.070 | 652.868 | −0.202 |
| 140 | 667.091 | 666.801 | −0.290 |
| 149 | 675.209 | 674.802 | −0.407 |

**879 K · 3D · 150 s 腿 vs 300 s 腿**：`t = 138 s` 时 798.68337 vs 798.68356 K，差 **1.8e-4 K**。

**783 K · ax · 150 s 腿 vs 300 s 腿**：`t = 150 s` 三个量**逐位相同**（§8.55）。

读法（三条）：

1. 差**不是**在点火（~150 s）时才冒出来的：60 s 就有 −0.012 K，之后单调增至 −0.41 K。所以上一轮
   "chaos amplified at ignition" 的说法同样撤回——它解释不了 100 s 就已 −0.19 K。
2. 783 K 逐位相同、3D 的 879 K 差 1.8e-4 K、ax 的 879 K 差 0.4 K ⇒ 两跑差异是**分侧、分温度**的，
   不是"求解器不可重复"。
3. ax 的 150 s 879 K 腿产出于 **11-15 09:00–10:33**，早于当晚 `a3766110`(20:00)/`cade5cdf`(20:33)；
   而 783 K 的两条腿都在修补之后。因此最自然的解释是**二进制代次**，但**尚未证明**——
   证明方式是用当前二进制重跑该 150 s 腿（需 GPU 空，e-12）。

**对判决的影响**：879 K 表面判据的带宽是 ±20 K，实测差 +148.08 K；0.4 K 的复现性差异是带宽的 2 %，
**不改变任何判决**。但"0.06 K / 0.43 K 是运行噪声"这句话不再可以引用（§8.55 已撤回）。

### 8.55.3 这 0.4 K 排除了什么，以及唯一能定案的实验

**已排除**（逐条查到代码/配置）：配置差（§8.55.1，只有 5 处 sink+endTime）；原子加导致的线程不定序
（`git grep -c "ti.atomic_add" src/LBM/LBM_ax src/LBM/common` 只命中 `_ibm.py`，park6 无 IBM）；
`a3766110` 的 Taylor 支（`a ≈ 2.9 > 1e-3`，仍走闭式，实测差是 1e-3 量级以下才会触发的分支）；
`set_solid_density` 播种（park6 用 `set_porous_solid`，本来就播种）；F11 `eps(T)`（两份配置都没有
`evo_refresh_backend`/`emissivityUdf` 键）；3D 侧（同样两跑只差 1.8e-4 K，§8.55.2）。

**剖面**：同一对 ax 腿在 149 s 时，表面差 −0.407 K、球心差 −0.045 K ⇒ 差集中在表面侧，量级 0.06 %。

**唯一能定案的实验**（约 9 min CPU，必须等 GPU 腿结束）：

```
.venv\Scripts\python.exe -m cli -c configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_e150_bwsolid_judge_fixgeom.yaml
```

跑完用 `repeatability_check.py --a <新树> --b runs/park6_six/T879_ax150` 比 60/100/149 s。若仍差 0.4 K
⇒ 是**起始状态或输入**的差（配置已排除，只剩初始场或环境）；若为 0 ⇒ 是**二进制代次**，并需把
`park6_six/T879_ax150` 的读数标注为"旧代次"。

**§8.55 与 §8.55.2 已撤回的两句话**都不要再引用："0.06 K / 0.43 K 是运行噪声"、"点火后混沌放大"。
现在的事实只有一条：**同算例两跑在 879 K 差异 ≤0.41 K（表面）/0.045 K（球心），起始原因未定**。

## 8.56 六对孪生配置的键级不对称普查（`scripts/experiments/pair_key_asymmetry.py`）

前面的口径检查是"逐键抽查 + 人工清单"（`caliber_census.py` 的 `DEFAULT_DEPENDENT`）。这一节反过来做：
把六对配置各自展平成点分键，**找出只在一侧出现**的键，再判断每一类是不是口径差。

读数（六对完全一致，说明是结构性的，不是某一个温度写漏了）：

```
T633..T879: ax-only 25, 3d-only 15, both 127     (六对数字相同)
```

40 个只在一侧的键，归成 5 族：

| 族 | 键 | 是否口径差 |
|---|---|---|
| 几何/坐标系 | `basic.axisym`（ax） | **不是**：ax 本来就轴对称 |
| 边界名字 | `boundaryCondition.{forward,back,down,up}.{flow,thermalFluid,thermalSolid,chemical}.*` | **不是**：两侧面名不同（ax `down/up/left` vs 3D 六面），映射后条件相同 |
| 组分黏度记录 | `chemicalProperties.species.{N2,H2O,tar,syngas}.viscosity.*`（ax） | **不是**：数值与 3D 的全局 `flowProperties.viscosity` 记录逐位相同（§8.4x 已结案） |
| 演化刷新后端 | `initialCondition.solid.particle.refreshBackend`（3D=`kernel`） | **不是（本算例）**：3D 配置没有 `emissivityUdf`，该开关无载体；且 ax 侧 `set_evolution_refresh_backend` 只接受 device 值 |
| 热解质量源 | `basic.pyroMassSource`（ax=`true`） | **机制不同、实测等效**，见下 |

### 8.56.1 唯一需要说明的一条：`pyroMassSource` 是 ax 专属

`git grep` 结果：`set_pyro_mass_source` 只存在于 `src/LBM/LBM_ax/_io.py:650`，2D/3D 没有对应实现。
即两侧把"热解产气进入气相"接进求解器的方式不同：

- **ax**：显式质量源（`drho` 进连续性）＋ 组分源；
- **3D**：只有组分源（浓度形式，`Σg = ρ·Y`），密度由状态关系恢复。

补充两条**已核对**的配置事实，避免读者以为两侧连开关都不同：

1. 两侧都显式写了 `basic.pyroVolumeProjection: false`
   （`T879_park6_3d_probe150s_judge.yaml:13`、`T879_park6_dar1e7_probe150s_judge.yaml:19`）
   ⇒ 3D 侧确实**有**一个类似机制（`src/LBM/LBM3D/_pyro_projection.py`，opt-in，默认关），
   但两侧都关着；
2. 因此净不对称只有一条：**ax 的 `pyroMassSource: true` 在 3D 没有对应实现**。

**实测结果在两侧相同**：气相密度峰值 3D **1.1112**（t=25 s）vs ax **1.1114**（t=30 s）
（§e-2026-11-16-06 的负结果），差 2e-4。所以这条不构成读数差异，但它意味着"两侧同构"这个说法
只能在**结果**层面成立，**实现**层面不成立——写报告时必须这么说，不能写成"两边算法一样"。

*怎么复现*：`python scripts/experiments/pair_key_asymmetry.py`（六对齐全才出声；一对都没有就 `NO TEETH`）。
*为什么值得留着*：`caliber_census.py` 查的是"你知道要查的键"，这个工具查的是"你不知道的键"，
两者互补；它第一天就找出了 `pyroMassSource` 与 `refreshBackend` 这两条人工清单里没有的项。

### 8.55.4 3D 在**点火过程中**也逐位可重复 ⇒ 那 0.4 K 是 ax 侧的事

`repeatability_check.py` 把今天这条 300 s 的 3D 腿与 11-15 那 150 s 的 3D 腿按同一 `t` 对比
（两条腿的二进制相差一整天的提交，配置只差 `endTime`/sink）：

| `t` [s] | 150 s 腿 [K] | 300 s 腿 [K] | 差 [K] |
|---|---|---|---|
| 100 | 659.927 | 659.926 | −0.0005 |
| 120 | 686.089 | 686.089 | +0.0002 |
| 140 | 809.483 | 809.483 | −0.0005 |
| **150** | **824.342** | **824.343** | **+0.0009** |

`t = 140 s` 已经在点火段里（表面从 686 K 冲到 809 K），**1e-3 K 级一致**。所以：

1. "点火放大数值差"这条解释对 3D **不成立**——它穿过点火瞬变仍然可重复；
2. 昨天至今的提交对 3D **没有**可测影响（否则 11-15 与今天的腿会分开），与 §8.55 的代次审计一致；
3. 于是 ax 的 0.4 K 只能是 **ax 侧特有**的原因。剩下的候选缩到两条：
   (a) 那两条 ax 腿的**起始场**不同（配置已排除，§8.55.1）；
   (b) ax 跑在 **CPU 多线程**上、3D 跑在 GPU 上，若 ax 路径存在非 `ti.atomic_add` 的**写冲突**，
       结果可能随线程调度在 1e-4 相对量级漂移——而 783 K 两跑逐位相同说明这种漂移**不是每跑必现**。

**定案仍是 §8.55.3 那条 9 min CPU 复跑**：若新跑与 `park6_six/T879_ax150` 仍有 0.4 K ⇒ 是起始场/环境；
若为 0 ⇒ 那两条腿之间确实存在一次性差异（代次或调度），并把 879 K `ax` 的 150 s 读数按"旧跑"标注。

## 8.57 879 K × 300 s 判决：表面与转化率收敛，球心不收敛

3D 长程腿 `runs/park6_long/T879_3d300` 跑满 120000 步（`LBM finished.`，wall ≈3 h）。同一口径读数：

| 量 | 150 s | | | 300 s | | |
|---|---|---|---|---|---|---|
| | ax | 3D | 差 | ax | 3D | 差 |
| `TS_surface` [K] | 676.26 | 824.34 | **+148.08** | 861.42 | 873.95 | **+12.53** |
| `TS_center` [K] | 503.32 | 512.09 | +8.78 | 646.87 | 631.52 | **−15.35** |
| `X` [%] | 40.232 | 53.135 | +12.90 pp | 98.822 | 97.487 | **−1.33 pp** |

**三条读法（这就是用户要的"长程看曲线"）**：

1. **表面**：150 s 的 +148 K 到 300 s 只剩 **+12.5 K（+1.5 %）**，进 ±20 K 带。原因是**相位**：150 s 时
   3D 已点火（表面冲到 824 K）而 ax 还在 676 K；到 300 s 两边都逼近壁温，差收敛。这与 §8.42 预注册的
   H-SHIFT 预期一致（3D 的时钟早 9–14 s），只是 150 s 恰好落在"最陡的那一段"。
2. **球心**：符号翻转（+8.78 → **−15.35 K**），出 ±10 K 带 ⇒ **879 K 的球心判据在长程上 FAIL**。
   与 §8.49.3 的径向剖面自洽：3D 的壳更热而芯更冷，长时间平均后芯部的滞后更明显。
3. **转化率**：+12.90 pp → **−1.33 pp**，进 ±2 pp 带；但按 §8.42 的**饱和规则**（任一侧 `X > 95 %`），
   该温度 300 s 的转化率**不作为判据**（两侧都已 97–99 %，分母接近 0）。

**工具的正式输出**（`parity_verdict_table.py --layout long --time 300`）：

```
| 879 | +12.53 | -15.35 | -1.33 | -9.23 | -2.26 | FAIL (core, X) |
```

`X` 被判 FAIL 是因为工具的 ±2 pp 门不认饱和规则（−2.26 pp 越线 0.26）；按 §8.42 的预注册读法，
**879 K × 300 s 的结论是"表面 PASS、转化率不作判据、球心 FAIL"**。

`curve_shift_gate.py` 同时给出：同一窗口内换相位的最大差 **7.732 pp（发生在 ~150 s）**，
而 300 s 处收敛到 **−2.259 pp**，"gap 单调增长"为 False ⇒ 这是**瞬态错相位**，不是持续速率差。

*783 K 的 3D 长程腿仍在跑（`t ≈ 0/300 s`，ETA ≈18:40），上面这张表补第二行后才算完整。*

### 8.57.1 两条差曲线的时间形状：表面是**脉冲**，球心是**符号翻转**

`repeatability_check.py --a runs/park6_long/T879_3d300 --b runs/park6_long/T879_ax300`（差 = 3D − ax）：

**表面**（`TS_surface_point.csv`）：

| `t` [s] | 40 | 80 | 120 | **150** | 180 | 210 | 240 | 270 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| 差 [K] | +21.5 | +23.0 | +33.2 | **+148.5** | +80.4 | +58.5 | +39.1 | +23.6 | +12.5 |

**球心**（`TS_center_point.csv`）：

| `t` [s] | 40 | 80 | 120 | 150 | 180 | 210 | 240 | 270 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| 差 [K] | −0.7 | +1.5 | +6.6 | +8.8 | **+11.8** | +7.5 | **−0.1** | −6.0 | **−15.3** |

两条形状完全不同，这解释了为什么"一个判据 PASS 另一个 FAIL"：

- **表面是脉冲**：峰值 +148 K 出现在 `t = 150 s`，正是**3D 点火瞬间**（ax 要到 200 s 之后才点火）；之后
  单调衰减，300 s 只剩 +12.5 K，甚至**小于预热期的 +21.5 K**。所以"表面差 148 K"不是持续偏置，
  是**两条点火时钟错位时扫过同一段陡坡**的瞬时读数。
- **球心是先滞后后反超**：`t = 240 s` 左右**穿过零点**，之后 3D 的芯部持续更冷（300 s −15.3 K）。
  240 s 之后两侧转化率都已 >95 %（反应热基本结束），剩下的差是**固相导热/换热路径**的差——
  与 §8.49.3 的"壳热芯冷"一致。

*结论*：把 150 s 与 300 s 放在一起看，879 K 的差不是"3D 偏热 148 K"，而是**点火时钟错位 9 s 造成的脉冲**
加上**反应结束后芯部的缓慢反超**。判据选用哪一列（表面/球心、同刻/同转化率、150/300 s）决定 PASS/FAIL，
这正是 §1.3 与 §3.3 说的"口径必须声明"。

**转化率**（`wood_S_global_integral.csv`，`X = 1 − m/m(0)`）：

| `t` [s] | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 |
|---|---|---|---|---|---|---|---|---|---|
| `X_ax` [%] | 0.26 | 4.82 | 19.36 | 40.03 | 60.53 | 75.91 | 87.26 | 94.74 | 98.82 |
| `X_3D` [%] | 0.78 | 9.57 | 31.14 | 53.14 | 67.96 | 79.49 | 88.03 | 93.84 | 97.49 |
| 差 [pp] | +0.52 | +4.74 | +11.79 | **+13.10** | +7.43 | +3.58 | +0.77 | −0.90 | **−1.33** |

三个量的穿零时间不同（表面不穿零、球心 ≈240 s、转化率 ≈255 s），因为三者对点火的时间常数不同。
把它们放在一起，879 K 的图像是：

> 两侧跑的是**同一条轨迹**，只是 3D 的时钟早约 9 s；观察量不同，错位落在轨迹上的斜率不同，
> 于是"差"表现为脉冲（表面）、滞后后反超（球心）或先大后小（转化率）。**长程上三者都收敛**，
> 只剩球心在反应结束后还差 −15 K。

### 8.57.2 迟滞随转化率变化：3D **起得早、收得慢**——曲线被拉宽，不是平移

把 `X(t)` 在若干转化水平上取时刻，读迟滞（3D − ax）：

| 水平 | `t_ax` [s] | `t_3D` [s] | 迟滞 [s] |
|---|---|---|---|
| 5 % | 90.6 | 79.5 | **−11.0** |
| 10 % | 103.1 | 90.8 | −12.2 |
| 25 % | 128.7 | 112.8 | −15.9 |
| 50 % | 163.9 | 144.7 | **−19.2**（最大领先） |
| 75 % | 208.0 | 197.4 | −10.6 |
| 90 % | 249.4 | 248.8 | −0.5 |
| 95 % | 271.4 | 278.0 | **+6.6**（反超为落后） |

对整段 20–300 s 做平移扫描（`scripts/experiments/x_curve_alignment.py --ax runs/park6_long/T879_ax300 --three-d runs/park6_long/T879_3d300`）：最佳单一平移 **15 s** 可把 `|ΔX|` 从
**最大 14.30 pp / 平均 4.65 pp** 降到 **3.54 / 1.72 pp**——**能压掉约 3/4，但压不到 2 pp 带内**。

所以准确说法是：**3D 的反应曲线是"更早开始、更慢结束"，被拉宽了约 6 s**（5 % 处领先 11 s、
95 % 处落后 6.6 s），不是纯平移。这与径向剖面（§8.49.3）直接咬合：

- **壳层更热** ⇒ 点火更早（5–50 % 一路领先，最多 −19 s）；
- **芯部更冷** ⇒ 最后那几成转化更慢（90 % 以后反超为落后）。

这同时解释了为什么"去时钟"只能把差异压到 3.5 pp 而不是 0：单一时钟无法同时对齐"早启动"和"慢收尾"。

### 8.57.3 783 K × 300 s：固定时刻的差测的是"脉冲在哪一段"，不是缺陷

3D T783 300 s 跑满 120000 步（`LBM finished`）。两侧同口径：

| 量 | ax | 3D | 差 | 3D 到点 |
|---|---|---|---|---|
| `TS_surface` [K] | 678.08 | 763.81 | **+85.73** | 300.0 s |
| `TS_center` [K] | 596.52 | 602.37 | **+5.85** | 300.0 s |
| `X` [%] | 64.568 | 75.290 | **+10.72 pp** | 300.0 s |

对照 879 K 的同口径读数（表面 +12.53、球心 −15.35、`X` −1.33 pp）：

**同一对算例，879 K 在 300 s 时表面已回带内，783 K 却正在带外。** 原因不是"783 K 坏了"，而是
**点火脉冲在两条时间线上的位置不同**：879 K 的两侧脉冲都在 150 s 附近（3D 略早），到 300 s 都已走完；
783 K 的 3D 在 300 s 时正处脉冲中段，ax 还没到。

脉冲的时间尺度用转化水平差看清（`x_curve_alignment.py`）：

| 水平 | `t_ax` [s] | `t_3D` [s] | 迟滞 [s] |
|---|---|---|---|
| 5 % | 152.2 | 135.6 | −16.6 |
| 10 % | 172.4 | 154.2 | −18.2 |
| 25 % | 212.5 | 189.7 | −22.8 |
| 50 % | 266.6 | 236.0 | **−30.6** |

最佳单一平移 **25 s** 可把 `|ΔX|` 从 **14.72 / 6.37 pp** 压到 **3.16 / 1.18 pp**——
与 879 K 的最佳平移 15 s（14.30 → 3.54 pp）同一量级。

⇒ 两条结论：

1. **固定时刻的表面/球心差在反应段不是稳定判据**：它读的是"这一刻各自处在脉冲的哪一段"，
   换一个温度或换一个时刻就会换号（879 K：150 s +148 K → 300 s +12.5 K；783 K：150 s +17.1 K →
   300 s +85.7 K）；
2. **去时钟后两个温度都收敛到 ~3 pp**（879 K 3.54 pp、783 K 3.16 pp），即转化率差主要是时钟差，
   单一时刻的判决不是。

这两条不改变"物理是一致的、离散化不一致"的结论（§8.46/§8.49.3），但把验收口径的问题
从"选哪个量"推进到"**要不要在反应段用固定时刻**"——附录 §1.3/§2.1 的推荐据此仍然成立：
主判据用同刻，但**反应段必须报去时钟值**，否则同一个算例会随采样时刻在 PASS/FAIL 之间来回跳。

### 8.53.1 10 s 早期对：差在 ~2 s 后"开闸"，随后以 ≈1.05 K/s 稳定增长

两侧 10 s 腿（`runs/park6_early/T879_{ax,3d}`，`checkpoint.interval: 1.0`）的外壳平均温度
（`r ≥ 11.2 mm`，`t=0` 掩膜，`early_gap.py --root runs/park6_early`）：

| t [s] | ax [K] | 3D [K] | 差 [K] |
|---|---|---|---|
| 0 | 305.00 | 305.00 | **+0.00** |
| 1 | 311.06 | 310.86 | −0.20 |
| 2 | 319.36 | 319.30 | −0.06 |
| 3 | 328.02 | 328.63 | +0.61 |
| 4 | 336.60 | 338.18 | +1.58 |
| 5 | 344.87 | 347.52 | +2.65 |
| 6 | 352.81 | 356.56 | +3.75 |
| 7 | 360.42 | 365.23 | +4.81 |
| 8 | 367.72 | 373.55 | +5.83 |
| 9 | 374.74 | 381.54 | +6.80 |
| 10 | 381.49 | 389.20 | **+7.72** |

**预注册判据没有覆盖这个形状**（§8.53 写的是"1 s 就 >3 K"=起点注入 / "1 s <1 K 且 5 s >6 K"=固相导热
起动）：实测 1 s 是 −0.20 K、5 s 只有 +2.65 K——**两支都不成立**。真实形状是：前 2 s 几乎为 0，
之后以 **≈1.05 K/s 稳定增长**（同期外壳升温速率 305→389 K / 10 s ≈ 8.3 K/s，即 3D 快约 **12 %**）。

这个形状本身就排掉了两条机制：

- **排除"固相导热起动"**：球半径 12.7 mm、`α_s = k/(ρ·cp) = 0.2046/(1050·1800) ≈ 1.08e-7 m²/s`，
  导热时间尺度 `R²/α ≈ 1.5e3 s`——**3 s 量级的差异不可能由固相内部导热造成**（差 3 个数量级）。
- **排除"初值不同"**：t=0 两侧逐格相同（§8.53）。

留下的只能是**壳层自身获得热量的速率**在 2 s 内就分叉，候选两条：

1. **带沉积的空间分配**：总功率两侧相同（16.0449 W，§8.31），但 3D 摊在 4228 个切格壳元、ax 摊在
   82 个环元；即使 `bandVolumeWeighting: solid` 让"单位固相体积的剂量"相等，壳元**内部**的
   `solid` 分布（孔隙率向表面递增）也会让两侧的本地 `dT/dt` 分布不同。
2. **气相侧的换热**：2–10 s 内气体正被壁面加热，D3Q19 与 D2Q9 的近壁层结构不同，壳层收到的
   对流热流可以差 10 % 量级。

两者都作用在 1 s 尺度上，与实测一致。要分它们，需要"两侧各自关掉带沉积"或"各自置零对流"的孪生——
`radiation: false` 的纯对流对可以直接做（不需要动化学/物性），见 §8.50（注意该节的
`chemistry: false` 组合在 3D 会崩，见 §8.53.2）。

> 本节的表格与读数由 `early_gap.py` 生成；工具在 2026-11-16 修了两处路径缺陷（检查点在 `ckpt/`
> 子目录、按 step 名字配对），修前对同一批腿会报"no checkpoint had both sides"。

### 8.53.2 §8.50 的纯导热对跑不起来：`chemistry: false` + `porosityEvolution: true`

`_tmp/run_after_chain.ps1` 依次跑了四条判别腿：

```
=== cond_T783_ax exit= wall=87s finished=True
=== cond_T783_3d exit= wall=75s finished=False
=== early_T879_ax exit= wall=45s finished=True
=== early_T879_3d exit= wall=590s finished=True
```

3D 的纯导热腿在加载期就崩了：

```
src/LBM/common/_evolution_udf.py:73
ValueError: porosityEvolution: no FIX species tagged is_solid=True
```

**原因**：`porosityEvolution: true` 时加载器走 `set_porosity_evolution`，它要求一个
`is_solid=True` 的 FIX 组分；该组分只在化学打开时创建。ax 侧同样配置却**静默跑通**——所以这对孪生
"在一侧可跑、另一侧不可跑"，比单纯报错更糟。

**处置**（`3e73e7fc`）：`_config_validator` 新增 `_validate_porosity_evolution_without_chemistry`，
`chemistry: false` + `porosityEvolution: true` 在**加载期**响亮拒绝并点名两个键，门
`tests/misc/test_porosity_evolution_without_chemistry.py`（2 腿）；语料普查 767 份受管配置 **0 命中**，
无行为变化。

**§8.50 的纯导热对因此按现在的写法不可构造**，两条可行替代：

1. 两侧同时 `porosityEvolution: false`（孔隙率固定 0.4）——但这一刻改动了固相热容账簿的口径，
   需要重新核对 `fluidCapacityVolumetric` 两侧一致；
2. **只关辐射**（`radiation: false`，化学与物性都不动），做"纯对流+导热"对——不需要动
   `porosityEvolution`，可以直接跑。

考虑到 §8.53.1 已经把"差在 2 s 就出现"钉住、并用 `R²/α ≈ 1500 s` 排掉了固相导热，**方案 2 的
信息量更高**：它能直接分出"带沉积分配"与"气相侧换热"两条候选。留作下一步（需要一次 ~15 min 的
60 s 3D 腿）。

### 8.58 只关辐射的对照：**两条通道都正向贡献**——对流约占 2/3、带沉积约占 1/3

> **本节已按其自身的数据更正过一次。** 首版（commit `4d34219c`）用的是**单点** `TS_surface` 探针，
> 得到"关辐射后 3D 更冷（−1.7 / −5.2 K）⇒ 对流负贡献、正差全来自带沉积"的结论。换成**外层壳体积
> 加权**口径（`early_gap.py`，`r ≥ 11.2 mm`，`t=0` 掩膜）后符号翻转，首版结论**作废**——这已经是
> L18 在同一会话里第四次咬人：**单点表面温度不是判据**。

#### 8.58.1 正确口径的四方格

同配置、同探针带、`t=0` 掩膜，只差辐射开关（`configs/_conv/T783_{ax,3d}.yaml` 与
`configs/_conv/T783_ax_{conv60,rad60}.yaml`）：

| t [s] | 对流 ax | 对流 3D | **Δ_conv** | 辐射 ax | 辐射 3D | **Δ_rad** | 带贡献 |
|---|---|---|---|---|---|---|---|
| 0 | 305.00 | 305.00 | +0.00 | 305.00 | 305.00 | +0.00 | 0 |
| 25 | 369.33 | 377.34 | **+8.01 K** | 416.12 | 428.63 | **+12.50 K** | **+4.49 K** |
| 50 | 408.70 | 421.01 | **+12.32 K** | 481.58 | 499.25 | **+17.66 K** | **+5.34 K** |

读数：

1. **气相侧换热是主要通道**：25 s 时 +8.01 K 占 +12.50 K 的 **64 %**，50 s 时 +12.32 / +17.66 = **70 %**。
   方向**为正**（3D 的外壳更热），与"盒子散热更快所以更冷"的直觉相反。
2. **带沉积是真贡献但较小**：+4.5 / +5.3 K，约 1/3。
3. 两条通道都作用在 1 s 尺度上，与 §8.53.1 的"2 s 后 ≈1.05 K/s 开闸"一致。

#### 8.58.2 对 §8.31 的更正（范围收窄，而非推翻）

§8.31 说"带账簿不是残差"，依据是**总功率相同**（t=0 两侧 `P_abs = 16.0449 W` 逐位一致）且
`bandVolumeWeighting: solid` 让单位固相体积剂量相等。本节把它收窄为：

> **总量账簿一致 ≠ 温度场一致。** 同一份功率摊在 4228 个切格壳元与 82 个环元上，会让外壳温度
> 场有差别，只是这部分只占 25 s 差的 **36 %**——带不是全部残差，但也不是零。

#### 8.58.3 单点 vs 壳层：这一对为什么翻符号

单点探针（球赤道）在关辐射时给出 3D −6.49 K（25 s），而壳层均值给出 +8.01 K——**同一对算例、同一时刻，
两个口径差 14.5 K，符号相反**。这说明 3D 的壳层温度在赤道处偏低、在其他方位偏高（ax 的环向对称性
决定了它只能给出一个值）。所以任何"表面"结论都必须先声明**是哪一个表面量**。

`early_gap.py` 现在支持 `--ax-dir/--three-d-dir`（用于把不同生命周期的树配对）与 `--tag`。

### 8.59 气相更冷、固相壳层更热：残差在固相表面换热簿，不在气体本身

§8.58 说"气相侧换热占 2/3"。本节把"气相侧"拆成**气体状态**来看：在**离表面同距离的点**上取样
（球赤道沿 +x/+r 向外、后极点沿 +z 向下游），而不是取径向壳层——后者不是同一块几何（ax 的
12.9–17.7 mm 环带在 25.5 mm 管的环隙里，3D 同半径球壳还包含上下游来流）。

#### 8.59.1 只关辐射、t = 25 s（`runs/park6_conv/T783_3d` vs `runs/_axT783_conv60`）

| 离表面 | 3D 径向 [K] | ax 径向 [K] | 3D 轴向 [K] | ax 轴向 [K] |
|---|---|---|---|---|
| 1 mm | 448.7 | 466.9 | 409.5 | 413.3 |
| 2 mm | 515.8 | 528.5 | 455.5 | 459.8 |
| 5 mm | 635.0 | 640.8 | 536.6 | 543.7 |
| 10 mm | 732.0 | 735.3 | 605.2 | 616.8 |

**3D 的气体在每个匹配点上都更冷**（径向 −1.8…−18.2 K，轴向 −3.8…−11.6 K）。

#### 8.59.2 同一时刻的固相外层壳

最外 1.5 mm 带、`t=0` 掩膜、体积加权：3D 380.58 K（n=4732，p10 355.3 / p50 382.1 / p90 406.8 / max 416.1）
vs ax 374.24 K（n=24）⇒ **3D 的壳层反而热 +6.3 K**（§8.58 的 1.5 mm 带口径给 +8.01 K）。

#### 8.59.3 结论：气体更冷而固相更热 ⇒ 差在固相侧的表面换热

同一时刻、同一空间、气体更冷，被加热的固相却更热——**"气相侧换热占 2/3"不能读成"3D 的气体更热"**，
它只说明换成壳层口径后，与气体耦合的那条路径上残差更大。机理必须在**固相表面换热簿**里找：

* 两侧 `TS_exchangeSurface` 的**总量**逐位相同（`858024.6648`），且逐格比值在场内是常数
  （`A/V_solid = 166666.7 m2/m3`，两侧一致）⇒ 不是"面积簿"之别；
* 3D 把同一份功率摊在 4228 个切格表面元上，ax 摊在 82 个环元上；切格元的**固相体积份额**小
  ⇒ 同样热流下升温更快。这一条是离散化效应，属于 L18 的机制（切格表面分辨不足），不是簿记错误。

下一步若要定量，只能改口径：把表面换热改用"与解析几何对齐的薄壳能量账"（§8.49 的 λ 方法），
或双侧 ≤0.5 mm 加密（3D 需要 ~6.7 M 格）。

#### 8.59.4 同一半径上，薄切格比厚格热

§8.59.3 猜的机理是"切格元固相体积份额小 ⇒ 同热流升温更快"。在**同一半径切片**内比（只关辐射、t = 25 s）：

| 半径切片 [mm] | 薄格 `solid < 0.2`（n / 均值） | 厚格 `solid ≥ 0.4`（n / 均值） | 差 |
|---|---|---|---|
| 11.0–11.5 | 0 | 840 / — | 无薄格 |
| 11.5–12.0 | 0 | 842 / — | 无薄格 |
| 12.0–12.5 | 0 | 912 / — | 无薄格 |
| **12.5–13.0** | **256 / 394.0 K** | **146 / 390.7 K** | **+3.3 K** |
| 13.0–13.5 | 1000 / — | 0 | 无厚格 |

两条读数：

1. **薄格只存在于最外 1 mm 的一圈**（12.5–13.5 mm），即球面切格层；内部全是满格 0.6。
2. 同一半径上薄格比厚格热 **+3.3 K**——机理成立，但只解释 §8.59.2 的 +6.3 K 的一半左右。

薄格在极区、厚格在赤道（球面与网格面近乎相切 ⇒ 份额大）：这与 §8.58.3 的单点结果自洽——
**赤道点偏冷、极区偏热，而球面均值偏热**。所以"3D 表面更热"这句话在 3D 内部本身就有方位依赖，
ax 的环向对称不可能重现它。

⇒ 残差的两个组成部分到此都定位了：**带沉积分配（约 1/3）+ 切格层热质量各向异性（约 1/2…2/3）**。
两者都是 1 mm 网格上的离散化效应（L18），不是簿记错误；要把它们压到 ≤20 K 之内，只能加密
（3D 需 ~6.7 M 格）或改用轴对称/周期扇区域。

### 8.60 加密实验：壳层差没有随加密消失（撤回"残差=1 mm 离散化"）

为检验 §8.59.4 的归因（残差是 1 mm 网格的切格效应），把两侧同时加密到 **DX = 0.8 mm**，并保持
`d_lu = k/(rho cp) dt/dx^2` 不变（`DT` 从 2.5e-3 缩到 1.6e-3；旧读数里 ax 在 0.8 mm "不稳"其实是
`DT` 没按 dx^2 缩放）。两侧几何随格距微调（3D 66 格 = 52.8 mm，ax 32 行 = 25.6 mm，相对误差 0.4 %）。

| 口径 | 1 mm（§8.58/§8.49） | 0.8 mm（本节） |
|---|---|---|
| 单点 `TS_surface`（球赤道） | ax 472.93 / 3D 491.50 ⇒ **+18.57 K** | ax 465.26 / 3D 468.998 ⇒ **+3.74 K** |
| 外层壳体积加权（`r >= 11.2 mm`，`t=0` 掩膜） | ax 416.12 / 3D 428.63 ⇒ **+12.50 K** | ax 409.47 / 3D 423.30 ⇒ **+13.83 K** |

两条读法，方向相反：

1. **单点差的缩小是采样假象**：1 mm 的探针坐标 0.0392 落在球面**外**（气体侧），0.8 mm 的 0.0391 落在
   球面**内**（固相侧）——两次采样根本不在同一侧，单点不可比（L18 第 N 次）。
2. **壳层差没有缩小**：+12.50 K → **+13.83 K**（反而略增），而且两侧壳层固相体积已对齐
   （6558.4 vs 6541.4 mm3，差 0.26 %）。

⇒ **"残差 = 1 mm 离散化"这条结论撤回**。在 25 % 加密下，壳层口径的差**分辨不敏感**，说明它不是
切格离散化的纯效应；取消 §8.59.4 的定量归因（保留"薄格同半径上更热 +3.3 K"这条局部事实）。
真正机制仍未定位，剩余候选：

* 3D 的带沉积在固相**表面元**上的分布（总功率相同，但每元的热容/面积比随切格变化），
* 3D 与 ax 的**固相表面换热系数**口径（`TS_exchangeCoef` 两侧均值都是 2，但逐面元的赋值方式可能不同），
* 3D 侧**气相与固相两套温度场的耦合次序**（ax 是环向对称的一维径向导热，3D 是三维各向异性）。

下一步要定位，需要把"带沉积 → 固相表面温度"这条链在**两侧同一物理量**上逐步比对（例如同一
25 s、同一外层壳的**吸收功率**与**温升**之比）。

### 8.61 早期壳层升温速率：同一总功率下 3D 的壳层快 11 %

加密实验（§8.60）否掉了"纯离散化"，于是回到最早的时间窗，量两侧**各自**的壳层升温速率（879 K、
辐射开、1 mm、1 s 检查点）：

| t [s] | ax 壳层均值 [K] | 3D 壳层均值 [K] | 差 [K] |
|---|---|---|---|
| 1 | 311.057 | 310.861 | −0.196 |
| 10 | 381.489 | 389.205 | +7.715 |

⇒ 平均升温速率 ax **7.83 K/s**、3D **8.70 K/s**，比值 **1.11**。

关键事实：两侧的**总吸收功率相同**（16.0449 W，§8.31），而壳层的"单位面积热质量"也相同
（`mass/area = 0.0063 kg/m2`，两侧同为 3 位有效数字）。所以 +11 % 的升温速率只能来自
**"这份总功率里落到壳层的份额"**——3D 把更大一部分功率投进最外 1.5 mm 的固相里。

这与 §8.59.4 的薄格读数一致（切格固相份额小 ⇒ 单位固相体积吸收更多），但 §8.60 已证明这个效应
**不随 25 % 加密收敛**，所以要么它在两侧本来就该不同（即 ax 的环带把功率摊到了更厚的固相层），
要么两侧的"带厚度 λ=1.5 mm 在固相里的等效深度"不同。

要判定，需要在**求解器侧**取"逐格带沉积功率"（archive 里只有温度与固相分数，没有该功率场），
即在 `src/LBM/**` 的带沉积环节加一个只读探针（`TS_bandPower` 字段或日志），跑 1 s 即可比对
两侧的"功率—质量"分布。这是下一步的代码工作，不在本轮完成。

### 8.62 带沉积的"静态账簿"在单位质量上两侧相同 ⇒ 排除"分配不均"

`probe_band_power.py --profile`（新增）按**球面深度**分箱，给出每箱的固相质量、吸收功率、`P/mass`
与**单位质量交换面积**。0.8 mm、t=25 s、Tamb 879.62 K：

| 深度 [mm] | 3D 质量 [mg] | ax 质量 [mg] | 3D `P/mass` [W/kg] | ax `P/mass` [W/kg] | 两侧 `A_ex/mass` [m²/kg] |
|---|---|---|---|---|---|
| 0.0–0.5 | 589.478 | 605.621 | 9519.6 | 9728.8 | 158.73 |
| 0.5–1.0 | 566.027 | 548.925 | 8797.7 | 8901.9 | 158.73 |
| 1.0–1.5 | 536.740 | 534.037 | 8173.3 | 8273.4 | 158.73 |
| 1.5–3.0 | 1309.594 | 1305.198 | 0 | 0 | 158.73 |

三条读数：

1. **`P/mass` 逐箱相同到 1–2 %**（ax 略高，因为它的带更热一点、`Tamb⁴−T⁴` 更小）；
2. **`A_ex/mass` 恒为 158.73 m²/kg，且与深度无关**——因为 `TS_exchangeSurface` 是每格常数
   （`A/V_solid = 166666.7 m²/m³`），换热面积正比于固相质量，不是"只在表面上"；
3. 总吸收功率相近（3D 14.978 W，ax 15.197 W）。

⇒ **"3D 把更多功率投进最外 1.5 mm"这条解释被排除**：静态账簿（质量、功率、交换面积）在单位质量上
两侧一致。§8.61 测到的 +11 % 升温速率差只能来自**动态项**——即壳层与气体/内层的换热与导热如何随时间
演化，而不是"分配"本身。

下一处可测：壳层净功率 `P_abs − P_exchange`（交换项用 `TS_exchangeCoef·A_ex·(T_gas − T_shell)` 复算，
需要同刻的气体温度场——`probe_gas_points.py` 已能取点，尚未做成场积分）。

### 8.63 交换驱动项在 3D 反而更小 ⇒ 只能剩“向内导热”

按 §8.62 的指引量壳层的**交换驱动项** `sum(coef·A_ex·(T_gas − T_shell))/固相质量`（这是内核喂给
`analytic_exchange_heat` 的同一个乘积，`src/LBM/LBM3D/_evolution.py:773-779`；不是 `q_ex` 本身，
不涉及热容）。0.8 mm、t=25 s、深度 ≤1.5 mm：

| 侧 | 壳元数 | 质量 [mg] | `T_shell` [K] | `T_gas` [K] | 驱动项/质量 [W/kg] |
|---|---|---|---|---|---|
| ax | 86 | 1548.6 | 445.31 | 451.58 | **2088.3** |
| 3D | 5220 | 1565.0 | 464.31 | 470.55 | **1746.3** |

两点：

1. `T_gas − T_shell` 两侧几乎相同（+6.27 vs +6.24 K），但 3D 的驱动项**低 16 %**——因为切格的
   `TS_exchangeSurface` 每单位固相质量略小（`A_ex/mass` 的深度剖面在 3D 侧逐箱略降）；
2. 更关键：把 §8.62 的带沉积（≈9.5 kW/kg）与这里的交换（ax 2.09、3D 1.75 kW/kg）相加，**ax 的净
   输入更高**——与实测"3D 壳层升温快 11 %"方向相反。

⇒ 交换项也**不能**解释 §8.61。全部"从外部进入壳层"的量都算过且方向相反，剩下唯一没量的是
**壳层向内层的导热损失**：ax 是径向 1-D（接触面积大），3D 的切格壳层与内部接触面积小，漏热更少。
下一步：给出 `T` 随深度的剖面并算 `dT/dr`（同一 `probe_shell_temperature` 加 `--depth-bins` 即可）。

### 8.64 `T(depth)`：3D 的壳层更热、梯度更陡，差异在 6 mm 处归零

`_tmp/depth_t.py` 按球面深度分箱给质量加权固相温度（0.8 mm、t=25 s、两侧同刻）：

| 深度 [mm] | ax `T` [K] | 3D `T` [K] | 3D−ax |
|---|---|---|---|
| 0.0–0.5 | 455.02 | 483.24 | **+28.2** |
| 0.5–1.0 | 447.22 | 466.22 | +19.0 |
| 1.0–1.5 | 428.14 | 441.13 | +13.0 |
| 1.5–2.5 | 396.01 | 405.74 | +9.7 |
| 2.5–4.0 | 356.36 | 361.23 | +4.9 |
| 4.0–6.0 | 324.90 | 326.30 | +1.4 |
| 6.0–9.0 | 309.72 | 309.50 | −0.2 |
| 9.0–13.0 | 305.63 | 305.41 | −0.2 |

两条读数：

1. **差随深度单调衰减到 0（6 mm 处）**——与"壳层受热、向内传导"的图景一致，也解释了 §8.45 里芯部
   0 转化率（那里根本没到反应温度）；
2. **近表面梯度差 2 倍**：ax 0→0.5 mm 降 7.80 K（−15.6 K/mm），3D 降 17.02 K（−34.0 K/mm）。

在吸收功率基本相同（§8.62：14.978 vs 15.197 W）的前提下，3D 的近表面梯度更陡 ⇒ 由
`q = k·dT/dr` 反推，3D 的**等效导热系数只有 ax 的约一半**，或它的向内导热通道被切格削弱。这与
"3D 壳层更热、芯部更冷"（§8.57 的 300 s 球心 −15.35 K）方向一致。

判定用现成的解析导热门：`tests/core/test_lbm3d_conduction_analytic.py`（3D 侧）——
若它通过，则 3D 的 `k` 与解析一致，问题就落在"切格壳层 → 内层"的界面通道，而不是材料系数。

### 8.65 定位：切格"容量 ∝ 固相份额、导热 ∝ 整链"——3D 独有的表面过热层

解析导热门 `tests/core/test_lbm3d_conduction_analytic.py -m slow` **9 passed**（21 min 50 s）⇒ 3D
的体相导热系数与解析解一致，§8.64 里"梯度陡 2 倍"不是材料系数错，而是**界面通道**。

代码事实（都在 `src/LBM/` 里可核对）：

1. `step_ab_solid_stream` 只处理 `solid >= 1` 或墙（`LBM3D/_evolution.py:1018-1027`）；**切格
   （0 < solid < 1）走多孔分支** `_ab_fluid_point`，`eps = 1 - solid`（同文件 1030-1032）。
2. 固相热容 `volumetric_heat_capacity_solid = cp_s·rhos`（`common/_thermal_base.py:221-229`）——
   **∝ 固相质量**，切格只有 0.1–0.3 份额时热容也只有那么多。
3. 标量扩散率是按**场**设的全局 `_D_phys`（`LBM3D/_scalarField.py:87-101`，`tau = 4·D_lu + 0.5`），
   **不随格内固相份额缩放** ⇒ 切格与满格之间是"整链"导热。

⇒ 最外 0.5 mm 几乎全是切格：热容按 0.1–0.3 缩、导热通道按 1.0 给 ⇒ **同样的功率把它们加热 3–5 倍**。
这解释了三件事，且是 ax 结构上无法复现的（ax 的球面与网格对齐，**没有切格**）：

| 已测现象 | 本机制的解释 |
|---|---|
| 壳层 +28 K、6 mm 处归零（§8.64） | 过热层只在切格带，向内靠体相导热摊平 |
| 300 s 球心 −15.35 K（§8.57） | 能量留在壳层，进不去芯部 |
| 25 % 加密后差几乎不变（12.50→13.83 K，§8.60） | 切格带始终存在，只是变薄；两个效应部分抵消 |

**可判伪的预测**：把满格↔切格之间的导热按（两侧固相份额的调和/串联平均）缩放后重跑 30 s，壳层差应
从 +12.5 K 掉到 ±5 K 内。这是下一步的代码改动（需要新门 + 位级 A/B 证明满格区不变），本轮不动物理。

#### 8.65.1 更正：符号未定，§8.65 的"过热 3–5 倍"是未验证推断

写完 §8.65 后复核了那条推断，**它不成立**：

- 事实部分（已核对）：热容 `= cp_s·rhos ∝ f`（`common/_thermal_base.py:221-229`）；
  `set_solid_thermal_diff` 只写**全局** `TS._D_phys`（`common/_shared_io.py:954-959`），
  没有按 `f` 缩放；切格走多孔分支（`LBM3D/_evolution.py:1018-1027`）。
- **但"导热按整链给"冷却的是切格，不是加热它**：若切格与满格之间按 `f = 1` 的链接导热，而它只有
  `f·C` 的热容，则它对任何扰动的响应快 `1/f` 倍，同时也更快把热量交给相邻满格——稳态温差
  `ΔT = P/G` 与满格相同，瞬态则**更接近邻居**，即**更冷**。
- 观测到的却是壳层**更热**。所以这条机制的方向与观测相反，**不能**用它解释 §8.64。

结论：§8.65 的"表面过热 3–5 倍"作废。目前仍然成立的只是三条事实（容量 ∝ f、扩散率全局、
切格走多孔分支），以及"ax 没有切格"这一结构差异；**方向性机制仍未确定**。下一步应直接量
"切格—满格"链接上的温度跳变与热流（需要对 `TS_exchangeCoef` 之外的链接量做内核侧探针），
而不是继续从容量/导热的口径反推。

### 8.66 逐格剖面：差在**满格区**也有，切格不是全部

`_tmp/link_profile.py`（档案侧，不改内核）沿一条穿过球面的格线打印 `solid` 与 `T`。0.8 mm、t=25 s，
按深度对齐（两侧主对角同位）：

| 深度 [mm] | ax `T` [K] | ax `dT` [K] | 3D `T` [K] | 3D `dT` [K] | `dT` 比 |
|---|---|---|---|---|---|
| 5.5 | 314.83 | — | 315.87 | — | — |
| 4.5 | 321.31 | +6.48 | 323.67 | +7.80 | 1.20 |
| 3.7 | 331.07 | +9.76 | 335.65 | +11.99 | 1.23 |
| 2.9 | 345.07 | +13.99 | 353.10 | +17.45 | 1.25 |
| 2.1 | 364.13 | +19.06 | 377.27 | +24.17 | 1.27 |
| 1.3 | 388.80 | +24.68 | 409.03 | +31.76 | 1.29 |
| 0.5 | 419.21 | +30.40 | 443.33 | +34.30 | 1.13 |
| 切格（`solid≈0.52`） | 436.35 | +17.15 | 465.23 | +21.90 | 1.28 |

关键更正（对 §8.65）：**ax 也有切格**（此处 `solid = 0.521`），所以"ax 没有切格"是错的；而且
`dT` 比在**满格区**（1.3–5.5 mm）就是 1.20–1.29，不只在切格处。

⇒ 3D 的有效导热比 ax 低约 **1/1.25 ≈ 0.8**，且这个比例在满格区就成立。两侧的 `tau` 映射各自自洽
（ax `tau = 3·D_lu + 0.5`，`LBM_ax/_io.py:2022`；3D `tau = 4·D_lu + 0.5`，`LBM3D/_scalarField.py:97`），
所以不是公式写错，而是**低扩散率端（`d_lu = 2.7e-4`，`omega ≳ 1.996`，贴着 `OMEGA_BGK_MAX = 1.9996` 的地板）**
D2Q5 与 D3Q7 的**格点截断误差不同**：解析导热门（`test_lbm3d_conduction_analytic.py`）在常规 `alpha`
下通过，说明体相公式对；这是在窗口边缘才显现的偏差。

**可判伪的预测**：把同一算例的 `d_lu` 提高到 1e-2 量级（例如 `DT` 放大 40 倍、`endTime` 同比缩短），
两侧的 `dT` 比应回到 1.00±0.05；若比值不变，则不是截断误差，而是场级 `_D_phys` 输入本身不同。

### 8.67 截断误差假设被否：低扩散率端两格式的有效导热只差 0.45 %

用余弦衰减（λ = 16 格、全周期、无流动/无化学/无辐射、CPU 单线程）量有效扩散率
（`scripts/experiments/probe_eff_diffusivity.py`，原始输出 `logs/eff_diffusivity.txt`）：

| `alpha` | 格式 | 步数 | `D_eff` | `D_eff/alpha` |
|---|---|---|---|---|
| 0.05 | 3D (D3Q7) | 52 | 5.06538e-02 | **1.0131** |
| 0.05 | ax (D2Q5) | 55 | 5.05927e-02 | **1.0119** |
| 2.7e-4 | 3D | 9724 | 2.74683e-04 | **1.0173** |
| 2.7e-4 | ax | 10110 | 2.73443e-04 | **1.0128** |

`3D/ax` 比值：**1.0012（alpha=0.05）** 与 **1.0045（alpha=2.7e-4）**——而且 3D 是**更快**那一侧，
不是更慢的。三点自证（都在 log 里）：

1. 残余偏离来自**格点色散**而非缺陷：同一模态的线性化 BGK 本征值预测 1.0011 / 0.9998（实测/预测）；
2. 差随 `k^2` 缩放（λ=8 时 1.0061 / 1.0141，与预测 1.0058 / 1.0137 一致）——**扩散率缺陷不会这样缩放**；
3. 拟合窗加长到 60 % 衰减后比值不变（1.0013）。

⇒ **撤回"低 d_lu 端 D2Q5 与 D3Q7 截断误差不同"这条假设**：park6 的 22–25 % 梯度差不在标量导热算子里。
上一轮据此写下的预测（比值应 0.8）被证伪，§8.66 的"指向截断"一句作废。

还剩两条候选（都不是导热算子）：ax 的**径向**有效扩散率（旧记录
`tests/docs/experiments/thin_layer_udf_scan_2026-09.md:165` 量到 ≈64 %，但
`ax_macro_tga_of_benchmark_2026-09-23.md` §6 说明那是有限域 `<r^2>` 假象，同一文件的轴向读数是
1.0000 ± 0.001——本轮的测量独立复现了后者），以及**界面面积/体积账簿**（L18 的 `A/V_s` +41 %、
L19 的周长 +27.7 %）。下一轮从"同深度梯度"直接反推两侧各自的有效径向导热，比 64 % 这条旧记录。

## 8.68 更正：`probe_gas_points` 的“3D 气体更冷”是壁距假象

§8.59 曾用“3D 的气体在**每个匹配点**都更冷”把残差判给固相表面账簿。这条推断**不成立**，因为采样点虽然
都定义为“离颗粒表面同样的偏移”，但两侧**离热壁的距离不同**：

| 偏移 [mm] | ax 到壁的距离 [mm] | 3D 到壁的距离 [mm] |
|---|---|---|
| 1 | 11.8 | 12.8 |
| 5 | 7.8 | 8.8 |
| 10 | 2.8 | 3.8 |

ax 的环隙只有 25.5 − 12.7 = 12.8 mm 宽，3D 方盒在球心纬度上是 26.5 − 12.7 = 13.8 mm。偏移 10 mm 时，
ax 的采样点离 783 K 热壁只剩 2.8 mm，3D 还剩 3.8 mm ⇒ 同样的“离颗粒多远”并不对应同样的“离热壁多远”。
壁是热源，越近越热，因此 ax 的读数系统性偏高约 1 mm 等效距离对应的温升。

**结论**：
- “3D 气体更冷”这一读数**不能**用作判据（§8.59 的据此推断已作废）；
- 判据改为固相侧（`T(depth)`、壳层均值、逐格剖面），这些不涉及气相采样点；
- 若今后要比气相，必须按**离壁距离**或**离颗粒与离壁的联合坐标**取点，二者都要报，单一口径不算证据。

同一条方法论第四次生效：**任何跨口径比较之前，先问“这两个采样点在几何上是否等价”。**

## 8.69 气相按“离壁距离”重测：3D 更热 +7 K，符号与 §8.59 相反

§8.68 指出 §8.59 的采样点离热壁不等价。新工具 `scripts/experiments/probe_gas_wall_distance.py`
按**离壁距离**取点（球心纬度、z=中心），25 s、辐射关闭：

| 离壁 [mm] | ax `r` [mm] | ax `T` [K] | 3D `x` [mm] | 3D `T` [K] | `dT` [K] |
|---|---|---|---|---|---|
| 1 | 25.50 | 771.94 | 52.50 | 783.00 | +11.06（3D 采到壁面 BC，作废） |
| 3 | 23.50 | 750.61 | 49.50 | 745.75 | **−4.86** |
| 5 | 21.50 | 725.21 | 48.50 | 731.97 | **+6.76** |
| 7 | 19.50 | 693.55 | 46.50 | 700.46 | **+6.91** |

读数：**除 1 mm 那一行（3D 恰好落在 783.00 K 的壁面边界层上，不可用）之外，3D 的气体在相同离壁距离上
比 ax 热 +5～7 K**，与 §8.59「3D 在每个匹配点都更冷」**符号相反**。

含义：
- §8.59 的“气相更冷 ⇒ 残差在固相簿”这条推断**彻底作废**（§8.68 给原因，本节给反证）；
- 修正后气相关系与观测**同向**：3D 气体更热 ⇒ 通过 `analytic_exchange_heat` 进入颗粒的热更多 ⇒
  壳层更热 ⇒ 反应更快。§8.63 的“交换驱动项 3D 更低”用的是旧（受污染）气相口径，需按本节的取样重算；
- 3D 气体更热的**原因**尚未测：方盒四面热壁 vs 环隙单壁、入口面积 2809 vs 2206 mm²、
  扫气流量与停留时间的差异都在候选里。

方法论（第五次同型）：**跨口径比较前先证两个采样点几何等价**；本节的做法是同时打印`离颗粒距离`
与`离壁距离`两列，任一口径单独出现都不算证据。

## 8.70 修正后的气相关闭壳层速率差（量级级，不是逐格恒等式）

§8.69 把气相口径修正为“同离壁距离”后，3D 的近壁气体比 ax 热 +5…7 K（5/7 mm 处 +6.76 / +6.91 K）。
用这个修正重算壳层能量账：

| 量 | ax | 3D | 来源 |
|---|---|---|---|
| 带吸收功率 / 壳层质量 | ~9.8 kW/kg | ~9.6 kW/kg | §8.62（逐箱差 1–2 %） |
| `T_gas − T_shell`（旧口径，全局均值） | +6.27 K | +6.24 K | §8.63 |
| 交换驱动项（旧口径） | 2088 W/kg | 1746 W/kg | §8.63 |
| `T_gas − T_shell`（新口径，近壁取样） | ≈ +6.3 K | **≈ +13 K** | 本节：§8.69 的 +6.9 K 加到旧值上 |
| 交换驱动项（新口径，按 333 W/(kg·K) 折算） | ≈ 2.1 kW/kg | **≈ 3.5 kW/kg** | 2088/6.27 = 333 W/(kg·K) 是旧的等效换热系数 |
| 净输入（吸收 + 交换） | ≈ 11.9 kW/kg | **≈ 13.1 kW/kg** | 上两行相加 |
| 比值 | — | **1.10** | 与实测壳层速率比 **1.11** 一致（§8.61） |

⇒ **量级闭合**：3D 气体更热 ⇒ 经 `analytic_exchange_heat` 进入颗粒的热更多 ⇒ 壳层升温快 10 %。

**这不是逐格恒等式**，两个近似必须写明：

1. 把“近壁气相温度”当成壳层每个表面格看到的 `T_gas`（真实量是逐面邻格的温度，本轮没有逐格积分）；
2. 等效换热系数 333 W/(kg·K) 取自旧口径的驱动项与旧温差之比，假设它在新口径下不变。

要把它变成恒等式，需要一次逐表面格的 `Σ coef·A_ex·(T_gas,neighbour − T_shell)/mass` 积分（两侧同法），
这是下一步唯一还值得做的测量。

## 8.70.1 这条闭合意味着什么

- **不是代码缺陷**：3D 的气体更热，来自**方盒四面热壁 + 不同的扫气停留时间**，即 L19 的“方盒 ≠ 圆管”；
  两侧的带账簿、交换面积、导热算子、容量簿都已逐项对齐（§8.62/§8.63/§8.67）。
- 因此“把 3D 调成和 ax 一致”在现有几何下**没有可改的一行**：要么接受 L19 作为已知限制，
  要么把 3D 域换成**轴对称/周期扇区**（物理等价后差异应随之消失）。
- 这条与用户最初的怀疑（“PLIC 在 3D 有缺陷”）不同：PLIC 的面积/体积/交换面积三项都逐位相同（§8.43/§8.62），
  残差来自**气相受热**这一几何后果，而不是界面离散。

## 8.71 关掉辐射后：783 K 在 120 s 内两侧都不点火，但"快 12 %"仍在

为回答"时间差是不是辐射造成的"，把 `module.radiation: false` 的孪生对延长到 120 s
（`configs/_conv/T783_{ax,3d}.yaml`，生成器 `make_convection_twins.py --tag T783 --end-time 120`，
驱动 `_tmp/run_conv120.ps1`，ax 325 s + 3D 4489 s，日志 `logs/conv120_run.log`）。

`ignition_onset.py --ax runs/park6_conv/T783_ax --3d runs/park6_conv/T783_3d`：

```
| quantity        | ax      | 3d      |
| t@1%            | --      | --      |
| X_end           | 0.000 % | 0.000 % |
NOTE: neither side reached 1 % conversion -- this pair never ignites in the window
```

**读数一（意外但重要）**：辐射开时 1 % 起点是 ax 119.69 s / 3D 105.61 s；**辐射一关，120 s 内两侧都不点火**。
即在这个装置里**辐射是点火的必要条件**（带贡献早期升温的一半：25 s 时 404.95 → 352.21 K）。

**读数二（回答时间差）**：不点火不代表"谁更快"消失了。同一对、同刻的表面点温：

| t [s] | ax [K] | 3D [K] | 差 |
|---|---|---|---|
| 25 | 352.21 | 345.72 | −6.50 |
| 50 | 386.72 | 381.30 | −5.42 |
| 75 | 413.94 | 411.05 | −2.89 |
| 100 | 437.41 | 437.08 | −0.33 |
| 120 | 454.40 | 455.99 | +1.59 |

而**壳层体积加权**口径（§8.58）在同一对上是 3D **+8.01 K（25 s）/ +12.32 K（50 s）**，升温比 **1.124 / 1.119**。

⇒ 结论：**辐射决定"能不能点火"，不决定"谁早"**。3D 快 11–12 % 这件事在辐射关闭时依旧存在（壳层口径），
所以 9–14 s 的相位差来自气相关联的那条通道（§8.69/§8.70），不是带沉积簿。若要直接量"无辐射条件下的
点火提前量"，需要选一个**不靠辐射也能点火**的工况（更高壁温或更长时间），当前 783 K 不满足。

## 8.72 3D 圆管壁：STL 已就位，缺的那一半在 ax 里已经存在

用户指出 3D 应当是圆管而不是方盒（m13273）。核查结果：

- **3D 现状是方盒**：`spaceControl.geometry: [0.053, 0.053, 0.3]`，四面侧壁是 783 K 定温壁；
  ax 才是圆管（`nr=27` 行，壁 r≈26.5 mm）。这就是 L19。
- **STL 路线可行**：`scripts/experiments/make_tube_stl.py` 生成空心圆筒 STL（内/外壁 + 两端环面，
  1440 facets），`geometry.<zone>.type: stl` 已被 `src/LBM/app.py:603` 支持，体素化后 r>26.5 mm 成为固体壁。
- **缺的那一半不是新发明**：ax 已经有 `flowProperties.solidInteriorTemperature: wallBC`，
  语义是"`solid >= 1` 的内固体几何温度取 r=R 壁温"（`src/LBM/config/_config_loader.py:704-718`，
  日志会打印 `Interior solid>=1 temperature: r=R wall BC (furnace, ramped)`）。当前它被显式拒绝在
  2D/3D 上（同一段代码里 `raise ValueError`，理由写的是"2D/3D 没有这种内固体补丁"）。

⇒ 把 3D 变成圆管，需要的是**把这个已有的 ax 语义移植到 3D**：

1. 3D 侧实现 `set_solid_interior_temperature("wallBC")`：在每个宏量步后把 `solid >= 1` 单元的
   `TS`（等价分布）盖上壁面温度；
2. 壁面温度取该单元最近的面 BC（方盒时四面 783 K；圆形时同值）；
3. 接上 STL 空筒 + `initialCondition.solid.<zone>`（porosity 0 ⇒ solid=1）；
4. 验证：30 s 与 ax 对齐，并要求 (a) 壁温漂移 < 1 K、(b) 体素化半径误差 < 1 格。

工作量估计半天到一天（第 1 步是主要工作），比"新造一个"省很多，因为语义、日志文案和拒绝理由
都已经是写好的。做完之后，"方盒 vs 圆管"这条 L19 才真正被消掉，831/879 若仍差就确实在求解器里。

### 8.72.1 移植样板（照 ax 抄，逐处对应）

ax 的实现在 `src/LBM/LBM_ax/_step_sources.py:1421-1445`，骨架是：

```python
if ti.static(self.LBM._solid_gas_ts_from_wall):
    s_wall = self.LBM.bc_TF_val[1]
    S_ts = (self.LBM.TF_v_ref + s_wall * self.LBM.TF_v_scale
            - self.LBM.TS_v_ref) / self.LBM.TS_v_scale
    for i, j in ti.ndrange(self.LBM.nr, self.LBM.nz):
        if self.LBM.solid[i, j] >= 1.0:
            self.LBM.TS_S[i, j] = S_ts
            r = self.LBM.r_field[i]
            for q in ti.static(range(5)):
                ti.static(self.LBM.TS_g_comp[q])[i, j] = r * self.LBM.w5[q] * S_ts
```

3D 的逐处对应：`nr, nz → nx, ny, nz`（三重 `ti.ndrange`）、`range(5) → range(7)`（D3Q7）、
`w5 → w7`、去掉 `r_field` 的环权重（3D 是笛卡尔足尺，`r = 1`）、`bc_TF_val[1]` 换成显式传入的壁温。

两个不显然的点：

1. **必须重播平衡态分布**，不能只写 `TS_S`——宏量恢复从 `Σg` 读温度，只改 `TS_S` 等于
   "软 Dirichlet"，下一步会被覆盖回去（ax 的注释把这条写在函数 docstring 里）。
2. **盖章位置**：ax 在 `swap_flow_and_scalar_G` 之后、`apply_solid_interface_flux` 之前
   （后者要读定型后的 `TS_S`）。3D 对应位置在 `self.step_ab_macro_scalar()` 之后、
   `self.step_ab_bc_tail()` 之前（见 `src/LBM/LBM3D/_evolution.py` 的 AB 分支）。

验证三腿（缺一不可）：壁温漂移 < 1 K（跑 30 s 后读 `solid>=1` 的均值）、关闭该键时与当前树
逐位相同（A/B）、体素半径误差 < 1 格（本轮 §8.73 已给 1.1 % 的基线）。

## 8.73 3D 圆管几何已可复现：两个体素化补偿量

按 §8.72 落地时的实测（3 步、读 `ckpt/step_0000000.npz` 的 `solid`，解析值 = 方盒截面 − 孔）：

| STL `r_in` / `r_out` [mm] | `solid>=1` 格 | `sum(solid)*dx^3` [mm³] | 解析 180,845 | 比值 |
|---|---|---|---|---|
| 26.5 / 28.5 | 67,200 | 72,348 | 180,845 | 0.400 |
| 26.5 / 38.0 | 217,200 | 222,348 | 180,845 | 1.229 |
| **27.2 / 38.0** | 177,600 | 182,748 | 180,845 | **1.011** |

两条补偿都是必须的、且各有物理原因：

1. **`r_out` 必须包住方盒四角**：45° 方向的角点距轴 26.5·√2 = 37.5 mm，所以 `r_out ≥ 37.5 mm`
   才能让"圆外全是固体"。只取 28.5 mm 时四角仍是流体，方盒的角流通道原样保留（比值 0.400）。
2. **`r_in` 要 +0.7 mm**：体素化把被表面穿过的格子按整格算固体，等效孔半径比 `r_in` 小 ≈0.7 格。
   26.5 → 27.2 后体积比从 1.229 落到 1.011。

做法（可复现）：`make_tube_stl.py --out tube.stl --r-in 0.0272 --r-out 0.038`，再在
`geometry:` 下加 `tube: {type: stl, path: …}`，并在 `initialCondition.solid` 下**注册**同名区
（`wall: {zone: tube, type: poro, porosity: 0.0, …}`）——只放几何不注册，`solid>=1` 恒为 0。

**壁温仍未解决**：`initialCondition.solid.<zone>.temperature: 783.0` 能通过校验但不生效
（实测壁格仍 305.00 K，`_config_loader.py` 里没有该键的处理，也没有 zone 级键白名单）。
所以这一步只解决"圆管形状"，"恒温壁"仍要等 §8.72 的 `solidInteriorTemperature: wallBC` 移植。

## 8.74 3D 固体定温壁：实现了一版，但盖章产生 NaN，已回退

按 §8.72.1 落地了三处改动（`_io.py` 的 `set_solid_interior_temperature(mode, T)`、
`_evolution.py` 的 `_stamp_solid_interior_wall` kernel 与每步派发、loader 已经能放行），
`--check-config` PASSED、20 步能跑完，但读回的壁温是 **NaN**：

```
checkpoint step_0000020.npz
wall  cells 177,600: mean T  nan K
bore  cells 655,314: mean T  305.00 K
```

排除掉的：
- 不是"没跑到"——`step_0000020` 存在，说明 20 步确实走完（第一次只写 `step_0` 是因为
  my 的 smoke 配置把 `checkpoint.interval` 留成 5 s，与 endTime 0.05 s 不匹配；这是
  e-35 家族的同一个坑，已记）。
- 不是 Python 侧参数缺失——`T`（壁温）与 `TS.v_scale` 在派发处都读到了正值，所以我加的
  "解析不出壁温就响亮报错"的守卫根本没有触发。

⇒ NaN 产生在 kernel 内部或紧随其后的标量步里。最可疑的两处：
1. `self.w7[q]` 在 3D 里是 `ti.field(float, shape=(7))`（`src/LBM/LBM3D/_core.py:152`），
   如果有任何一条初始化路径不填它，`g = w7*S_ts` 就是 NaN，而 `TS.S` 先写后又被
   宏量恢复用 `Σg` 覆盖 ⇒ 壁格变 NaN；
2. `solid >= 1` 的格子在标量 kernel 里走了多孔分支（`src/LBM/LBM3D/_evolution.py:1018-1027`），
   该分支的除数与 `solid` 相关，室温壁(305 K)与壁温(783 K)的巨大落差配合盖章可能触发
   0/0。这一条与 §8.65 里已经排掉的那个方向不同：那里讨论的是容量权重，这里讨论的是相邻两格
   温度落差 × 除数。

处置：两处 `src/` 改动已 `git checkout --` 回退（`check_syntax` 0 error），仓库回到
`940668c6` 的干净状态。**不做半成品入库**——一个"打开就产生 NaN"的开关比没有更危险。

下一步该做的（按信息量排序）：
1. 在 kernel 里先只写 `TS.S`（不写 `g`）跑 1 步，看壁温是否仍是 783 K ⇒ 判断 NaN 是否来自
   `w7`/`g` 重播；
2. 若只写 `S` 正常，则改为"用与 neighbour 相同的平衡态重建 g"（即调用既有的
   `equilibrium_cs4`，而不是自己乘 `w7`），这能同时避免权重表未初始化的问题；
3. 顺便验证 `w7` 在 `set_...` 之前是否已填充（`ti.field` 未赋值时读出来是 0 还是 NaN，决定了
   上面第 1 条的判读）。

### 8.74.1 控制实验：NaN 与"定温盖章"无关，是圆管区本身在 20 步内发散

把 `solidInteriorTemperature` 整段去掉（只留 STL 圆管区，`porosity: 0.0`、
`exchangeSurface: 0.0`、`exchangeCoef: 1.0`），跑同样 20 步：

```
step_0000020.npz  wall mean T nan   nan? True
```

**同样的 NaN**。所以：

- 上一版归因（`w7` 未初始化 / `g` 重播）**不成立**——我这一版 kernel 只写 `TS.S`、不碰 `g`，
  仍然 NaN；
- 更早"3 步时壁温 305 K 正常"是**假象**：3 步还没发散，20 步就 NaN 了。

⇒ 真正的问题在**圆管区的参数**，不在盖章逻辑。最可疑的是 `porosity: 0.0`：本仓的 `porosity`
是"颗粒内孔隙率"，固体体积份额 = 1 − porosity，所以墙要 porosity 0；但多孔分支里凡是
"除以 porosity / 除以 (1−porosity)"的地方，porosity = 0 会立刻 0/0。`exchangeSurface: 0.0`
同理可能触发除零。

下一步（按顺序试，每次只改一个，20 步判 NaN）：
1. `porosity: 1.0e-6` + `exchangeSurface: 1.0`（避免除零，同时固体份额仍 ≈1）——**已试，仍 NaN**；
2. ⇒ 排除"除零"，指向**流动侧**：方盒四面 `left/right/bottom/top: wall` 现在整面紧贴固体格，
   NEE 壁面重构找不到流体邻居。下一步改为**薄壳**（STL 只做 r∈[26.5, 26.6] mm 的一层），
   让壁外留一圈静止气体与方盒壁相邻；
3. 若薄壳仍 NaN，再查区域类型（loader 是否还有非多孔 `solid` 分支）。

### 8.74.2 薄壳再试：仍是壁格 NaN（但流体侧干净）

把 STL 换成薄壳（`r_in 26.5 / r_out 26.6` mm，1 格厚，9,600 个固体格），20 步后：

```
step_0000020.npz  wall cells 9,600  fluid cells 823,314
  wall T: nan=True mean=305.00 K
  fluid T: nan=False mean=305.00 K
```

两点读法：

1. **流体侧完全干净**（`nan=False`），只有壁格里有 NaN ⇒ 发散源在固体格内部的标量处理，
   不是"壁面重构找不到流体邻居"（那会先污染流体）。
2. 薄壳仍 NaN，说明**与"四面 wall 紧贴固体"无关**——薄壳外已经有流体与方盒壁相邻。

⇒ 现在最可能的是：`solid >= 1` 的格子在标量 kernel 里走的分支本身对"1 格厚的环"不成立
（例如沿法向的邻里缺一侧，或 `1/(1−solid)` 类除数在 solid=1 时的退化）。下一步应直接在
kernel 侧加一个"solid>=1 时跳过碰撞、只保留上一个分布"的最小改动，或查
`src/LBM/LBM3D/_evolution.py:1018-1027` 多孔分支在 solid=1 的取值。

（三次尝试都没有留 `src/` 改动：当前树仍是 `29781b63` 的干净状态。）

### 8.74.3 代码定位：纯固格走的是 `1/tau`，而 `tau` 来自按 `eps` 算的扩散率

读 `src/LBM/LBM3D/_evolution.py` 的 `_ab_solid_point`（纯固格）得到执行链：

```python
ts_omega = 1.0 / self.TS.tau(i)                                  # _evolution.py
g_ts_coll = g_ts - ts_omega * (g_ts - self.TS.geq7(k, self.TS.S[i], ...))
```

而 `src/LBM/LBM3D/_scalarField.py:122` 定义 `tau = 4 * diff_coefficient(i) + 0.5`。
`diff_coefficient` 在 3D 里不在 `_thermal.py`（那里只有 `geq7`），而是来自共享的
`src/LBM/common/_thermal_base.py`（`_core.py:219` 的注释点名 `solid_diff_coefficient`）；
同文件的多孔分支用 `eps = 1.0 - solid_local`（`_ab_fluid_point` 第一行）。

⇒ **最可能的发散链**：纯固格 `solid = 1 ⇒ eps = 0`，若 `diff_coefficient` 里含
`1/eps` 或 `k/(ρ·cp·eps)` 一类的除数，`d_lu` 变成 inf/nan ⇒ `tau` 变 nan ⇒ `ts_omega = 1/tau`
变 nan ⇒ `g` 变 nan ⇒ 壁格 NaN，而流体格因为不走这条分支所以干净（与 §8.74.2 的观测完全一致）。

下一步（一行代码级）：
1. 读 `src/LBM/common/_thermal_base.py` 的 `solid_diff_coefficient` 与 `_core.py:219` 的调用；
2. 若确有 `eps` 除法，给 `solid >= 1` 的格返回**体相** `k/(ρ·cp)`（或给 `eps` 一个地板），
   然后重跑 20 步薄壳判 NaN；
3. 通过后接 §8.72.1 的定温盖章，再跑 30 s 圆管孪生对 ax。

### 8.74.4 两件事：定热物性不管用；NaN 只在少量固格

1. 给圆管壁区补上 `capacity: 1800.0` / `conductivity: 0.2046`（`--check-config` PASSED）
   之后 20 步仍然 `wall nan=True` ⇒ **不是物性缺失**。
2. 但 `nanmean` / `nanmax` 都是 305.00 K ⇒ **只有少量固格是 NaN**，其余仍是初值。

这条"少量"很重要：如果整片壁都发散，均值会是 NaN；现在是一小撮格子。最可能是**薄壳边缘的格子**
（1 格厚的环在平面方向上只有一侧邻居）或**与域边界相邻的固格**——即
`_ab_solid_point` 里 `ip = i + e19[k]` 落回自身、或 `geq7` 用一个不存在邻居的 `v`。

复现命令（都在 `_tmp/`，不入库）：

```
python _tmp/thin_shell.py        # 薄壳几何 + 20 步 + 壁格统计
python _tmp/wall_props.py        # 加 capacity/conductivity 后再跑一遍
```

下一轮：把"NaN 的固格"坐标打出来（`np.argwhere(np.isnan(T))` 的前 10 个），看它们是否
(i) 全在壳的内/外表面、(ii) 全在 z 两端、(iii) 全在 x/y 的域边界。三个位置各自指向不同的修复。

### 8.74.5 NaN 的几何位置：全在 solid>=1 的壳带里，且只占 75 %

读薄壳工况的 `step_0000020.npz`：

```
TS_S NaN cells 7,200 of 842,700; of those solid>=1: 7,200
first 10 (i,j,k): (2,15,0) (2,15,1) … (2,15,9)
x range 2..50 ; y range 2..50 ; z range 0..299
axis distance (cells): min 25.7 max 27.1
```

三条结论：

1. **NaN 只在 `solid >= 1` 的格子里**（7,200 个，全是），流体一个都没有。
2. **轴距 25.7–27.1 格**，正好是壳带（`r_in 26.5 / r_out 26.6` mm、dx=1 mm）⇒ 与几何完全对应，
   不是"随机发散"。
3. 壳带里只有 **75 %** 的格子 NaN（7,200 / 9,600）。若是整带发散，不该有 25 % 幸存。

⇒ 首要嫌疑换成 `_ab_solid_point` 里的源项：

```python
g_ts_coll += self.TS.geq7(k, self.TS.dS[i], i[0], i[1], i[2])
```

`TS.dS` 是标量源累加器。如果壁格从未被写 `dS`（没有化学/换热源，`dS` 保持未初始化或含 nan），
那么前几步数值上还看不出来（`dS` 贡献小），累积到 20 步就把 `g` 拖成 NaN；而"25 % 幸存"正好对应
**`dS` 被某条路径清零过的那些格子**。

验法（一步）：把 `dS` 在壁格的取值打出来（`np.asarray(z["TS_dS"])` 在 `solid>0.999` 上的
min/max/nan 计数）。若其中有 nan 或异常大值，就锁定；修法是在盖章/初始化时对 `solid >= 1`
的格清零 `dS`（或让 `_ab_solid_point` 在 `solid >= 1` 时跳过源项）。

**8.74.5 更正（同一轮内）**：`dS` 那条嫌疑**立即被自己的数据否掉**：

```
TS_dS  n=9600  nan=0  min=0.0  max=0.0
TS_S   n=9600  nan=7200  min=0.02682927  max=0.02682927
```

壁格上的 `TS_dS` 全是 0、没有 nan ⇒ 源项干净，不是它。而 `TS_S` 在壁格里分裂成两半：
**7,200 个 NaN + 2,400 个仍等于初值 0.026829（=305 K）**。

这 2,400 个"没被碰过"的格子（每层 8 个、共 300 层）是关键线索：说明壳带里有两类格子，
一类被标量步反复更新到 NaN，另一类根本没进入那条路径。下一轮该做的就是把这两类的
`(i,j,k)` 各打 10 个出来，看它们是否 (i) 内侧/外侧、(ii) 与域边界相邻、(iii) 被 `wall_mask`
或 `solid` 的不同取值分开——这个分类会直接指出 `_ab_solid_point` 的哪一支在写 nan。

### 8.74.6 两类格子分清：冻住的是域边界层，NaN 是内部固格

按 `(i,j,k)` 分类（薄壳 `r_in 26.5 / r_out 26.6` mm，20 步）：

```
frozen (2,400): first (0,21,0) (0,21,1) …
               frozen at domain boundary: 2,400 of 2,400   ← 100 %
nan    (7,200): first (2,15,0) (2,15,1) …
               nan at domain boundary:      96 of 7,200    ← 1.3 %
```

**结论**：那 2,400 个"没被更新"的格子**全部在域边界上**（`x∈{0,52}` 或 `y∈{0,52}`），
它们本来就是边界层、不参与标量步——不是缺陷。真正的问题只是 **7,200 个内部固格在 20 步内 NaN**。

这条把搜索空间从"两类格子"压成一类，也排掉"边界条件没盖到"这一支。

下一步（一步、只读）：对这 7,200 个内部固格，在 **1 步**和 **2 步**各 dump 一次
`TS.g`（7 分量），看 NaN 是先从某个分量冒出来、还是从 `TS.S` 冒出来。若 `g` 先脏，
问题在 `_ab_solid_point` 的碰撞/回弹；若 `S` 先脏而 `g` 干净，问题在宏观恢复
（`Σg` 里被 `solid` 或 `porosity` 加权除了一次）。

### 8.74.7 一击定位：NaN 在第 1 步就同时出现在 `S` 和 7 个分量里

把检查点间隔设成 1 步（`endTime 0.005` = 2 步），逐步骤 dump：

```
step_0000000  interior solid cells 7,200 | TS_S:0 TS_g_0:0 … TS_g_6:0
step_0000001  interior solid cells 7,200 | TS_S:4000 TS_g_0:4000 … TS_g_6:4000
step_0000002  interior solid cells 7,200 | TS_S:4000 TS_g_0:4000 … TS_g_6:4000
```

（4000 = 抽样上限，即**抽样到的格子全 NaN**。）

三条推论：

1. **一步就坏**，不是累积漂移 ⇒ 是某个**一次性的 NaN 输入**，不是不稳定增长。
2. **`S` 与 7 个分量同时变 NaN** ⇒ 不是"先有一个分量脏再扩散"，而是**碰撞率本身**就带了 NaN：
   `ts_omega = 1.0/TS.tau(i)`，`tau = 4*diff_coefficient(i) + 0.5`，只要 `diff_coefficient` 是 NaN，
   `omega` 就是 NaN，`g_ts_coll = g − omega*(g − geq)` 立刻把 7 个分量一起写成 NaN，
   随后的宏观恢复再把 `S` 写成 NaN。
3. 因此要查的是**壁区的 `conductivity`/`capacity`/`rhos_ref`**：`solid_diff_coefficient` 里
   `D = conductivity/max(rhos_ref,tol)/capacity*dt/dx²`。而壁区这些量从哪来？`thermalPropertiesSolid`
   是全局块，但我在 zone 里写的 `capacity:`/`conductivity:` 很可能**被静默忽略**（§8.73 已发现
   zone 级未知键不报错）——这就把两件事连起来了。

下一步（一步、只读）：打印 `TS` 上 `conductivity`/`capacity`/`rhos_ref` 在壁格的取值（若这些是
场），或直接在 `solid_diff_coefficient` 里对 `solid>=1` 打一行 debug，看它返回什么。

### 8.75 最后一块：无组分固区的 `capacity_m` 返回 0，`D` 变 Inf

`solid_diff_coefficient`（`src/LBM/common/_thermal_base.py:173-193`，DERIVED 分支）写的是

```python
D = ts.conductivity(i) / ti.max(ts.LBM.rhos_ref[i], ts.LBM.tol) / ts.capacity_m(i) * dt / dx**2
```

而 `solid_capacity_m` 的 MIXTURE 分支（`_thermal_base.py:259-265`）是

```python
cm = 0.0
for specie in ...:
    if specie.fix:
        cm += specie.capacity_m(T) * specie.S[i]
cm /= ti.max(ts.LBM.rhos[i], ts.LBM.tol)
```

无组分的纯固区（几何建出来的管壁）两个量都是 0 ⇒ `cm = 0/tol = 0`
⇒ `D = k / rhos_ref / 0 = Inf` ⇒ `tau = 4·Inf + 0.5 = Inf` ⇒ 下游出现 `Inf−Inf = NaN`。
这解释了为什么补 `rhos`（步 A/C）之后壁格仍然 `nan 7200 of 9600`。

修法只有一条：**给纯固区一个自己的 cp 与 k**（常数），即
`initialCondition.solid.<zone>.capacity` / `.conductivity` 必须真正生效——而它们现在被静默忽略
（§8.73 的 R16 缺口）。落地顺序：

1. 加载器把 zone 级 `capacity`/`conductivity` 写进该区的常数覆盖（无组分的格走这条）；
2. 无覆盖且无组分 ⇒ 加载期**响亮拒绝**（现在是 `D=Inf` 静默炸）；
3. 门：`solid≥1 且无组分` 的格必须 `D` 有限；管壁 20 步 `wall nan 0`；
4. 之后才谈定温壁盖章与 30 s 圆管对 ax。

### 8.76 让几何纯固区能导热：per-zone 常数 cp/k 的实施清单（未实现）

现状（已验证）：`initialCondition.solid.<zone>` 里的 `capacity:` / `conductivity:` **被静默忽略**
（zone 级未知键不校验，§8.73），所以无组分的纯固区只剩 `capacity_m = 0` 这一条路，
`D = k/rhos_ref/0 = Inf` ⇒ 第一步 NaN（§8.75）。现在由 `_require_solid_density_defined` 两条守卫
把它变成加载期报错（`2ef90b18` / `1d119dbb`，门 9 腿 `4a5d6984`）。

要真正让管壁能导热，需要一条**显式**通道。改动面（四处，全部小改）：

1. `src/LBM/config/_config_loader.py`：解析 `initialCondition.solid.<zone>.capacity` /
   `.conductivity`（都是 float，必须 > 0），写进 solver 上的
   `self._zone_const_capacity[name]` / `self._zone_const_conductivity[name]`；
   未知键仍按 R16 处理（要么进白名单，要么报错）。
2. `src/LBM/LBM3D/_core.py`（2D 同构）：新增两个 `ti.field(float, shape=(nx,ny,nz))`
   `capacity_override` / `conductivity_override`，初值 0（0 = 无覆盖）。
3. `src/LBM/LBM3D/_initialize.py`：按 zone 的 solid mask 把常数写进这两个场
   （在 `_init_all_distributions` 之后、守卫之前，与 `_seed_rhos_ref` 同位置）。
4. `src/LBM/common/_thermal_base.py`：
   - `solid_capacity_m`：若 `capacity_override[i] > 0` ⇒ 直接返回它；
   - `solid_diff_coefficient` 的 `conductivity(i)`：若 `conductivity_override[i] > 0` ⇒ 用覆盖值。

验收判据（三条，缺一不可）：

- 有覆盖时 `D == k_override / max(rhos_ref, tol) / cp_override * dt / dx**2`（解析对照，1e-6 相对误差）；
- 无覆盖且无组分 ⇒ **仍报错**（不许回到 Inf 静默路径）；
- park6 颗粒（有组分、无覆盖）位级不变：30 s 表面/球心读数逐位相同。

做完之后才是：`solidInteriorTemperature: wallBC` 盖章 → 30 s 圆管 vs ax 同刻对比。

**为什么不用 `ts.cm` 当回退**：`TemperatureSolid` 的 `self.cm` 默认值是 1000
（`_thermal_base.py:324/400`），在 `capacity.type: mixture` 的算例里它并不是配置的 1800。
用它会给出一个看似正常、实际错 44% 的热惯性——这正是本次审计一直在消灭的那类静默错。

### 8.77 逐深度带输入：3D 少 1–2 %（辐射既不解释相位差，也不解释壳层过热）

两份 0.8 mm 档案、同刻 `step_0015625`（25 s）、同口径 `book=solid`：

```
ax : probe_band_power.py --mesh runs/park6_ref/T879_ax079/ckpt/step_0015625.npz --axisym \
       --radius-mm 12.7 --tamb-k 879.62 --dx-mm 0.8 --trange 250:2300 --profile --rho-bulk-kg 378
3D : probe_band_power.py --mesh runs/park6_ref/T879_3d079/ckpt/step_0015625.npz \
       --radius-mm 12.7 --tamb-k 879.62 --dx-mm 0.8 --trange 250:2300 --profile --rho-bulk-kg 378
```

| 深度 [mm] | 质量 ax / 3D [mg] | P/mass ax [W/kg] | P/mass 3D [W/kg] | 3D/ax | A_ex/mass [m²/kg] |
|---|---|---|---|---|---|
| 0.0–0.5 | 218.0 / 212.2 | 27024.4 | 26443.5 | 0.978 | 440.92 / 440.92 |
| 0.5–1.0 | 197.6 / 203.8 | 24727.6 | 24437.9 | 0.988 | 440.92 / 440.92 |
| 1.0–1.5 | 192.3 / 193.2 | 22981.8 | 22703.5 | 0.988 | 440.92 / 440.92 |
| 1.5–3.0 | 469.9 / 471.5 | 0 | 0 | — | 440.92 |
| 3.0–6.0 | 585.9 / 579.2 | 0 | 0 | — | 440.92 |
| 6.0–inf | 282.4 / 286.1 | 0 | 0 | — | 440.92 |

总量 ax 15.1968 W / 3D 14.9782 W（3D 少 1.4 %）。

三条读数：

1. 带能量**只落在最外 1.5 mm**（更深处精确为 0）——与 §8.64 的 `T(depth)` 在 6 mm 处温差归零一致，
   是"壳层进热、向内传导"链条的起点；
2. **每个深度上 3D 都少 1–2 %**，`A_ex/mass` 两侧逐位相同（440.92）⇒ "3D 切格多吸辐射"被否；
3. 因此壳层 +13 K（0.8 mm 壳层口径）只能来自**交换项**，而交换项由 `T_gas − T_shell` 驱动——与
   同离壁距离处 3D 气体 +5~7 K 的读数（§8.69）方向一致。

合起来回答"时间差是不是辐射"：**不是**——关辐射两侧都不点火（辐射是点火必要条件），但关辐射后
"3D 快 12 %"照旧（§8.71），且带输入本身在 3D 更少。残差链条是
**气体更热 → 交换更强 → 壳层更热 → 更早点火**，而"气体更热"来自围腔受热方式（四面平板 vs 圆管，L19）。

### 8.78 定温壁作为“只做气相温度边界”的格子（用户方案，2026-11-17）

用户提出（m14042）：**“壁区可不可以专门加个 flag 表示这里是指定温度，这个壁起到一个气相温度边界的作用，
不参与热计算。”** 这比 §8.76 的常数 cp/k 通道更干净，也更贴近 ax 的语义。

语义（三条，写死）：

1. 被 flag 标记的格子（`solid >= 1` 且属于该 zone）**不求解固相能量方程**——不碰撞、不流送、不守恒；
   它们的热容因此等价于无穷大，温度恒等于给定值；
2. 这些格子的温度**每步重新盖章**为壁温（气相在该面上看到的边界温度），因此它们对气相的作用
   与"一块恒温壁"完全一致；
3. 气相侧仍然是普通的 `solid >= 1` 壁面（NEE 无滑移），不引入任何新的流体边界类型。

与 ax 的对应：ax 的 `flowProperties.solidInteriorTemperature: wallBC` 就是"把 `solid>=1` 的格子钉在
r=R 壁温上"；2D/3D 现在明确拒绝该键（"no such interior-solid patch"）。本方案等于把这个语义移植到 3D，
但**只用于被显式标记的 zone**，不动颗粒。

实现清单（四处）：

1. 配置：`geometry.<zone>.fixedWall: 783.0`（或 `flowProperties.solidInteriorTemperature: wallBC`
   加 zone 白名单）。必须显式给温度，不给就报错——R16。
2. 现场：`src/LBM/LBM3D/_core.py` 加 `ti.field(ti.i8, shape=(nx,ny,nz))` 的 `is_fixed_wall`，
   由 `_initialize.py` 按 zone mask 写 1（位置与 `_seed_rhos_ref` 相同）。
3. 跳过：`_ab_solid_point` 的调度处对 `is_fixed_wall[i,j,k] == 1` 直接 `continue`（碰撞与流送都不做）。
4. 盖章：`step_ab_macro_scalar()` 之后、`step_ab_bc_tail()` 之前，对 `is_fixed_wall == 1` 写
   `TS.S = S_wall` 且 `TS.g[q] = w7[q] * S_wall`（D3Q7；若流送缓冲 `G` 参与下一步则同写）。

必须同时改的两处守卫：`_require_solid_density_defined` 的两条判据（无 `rhos`、无固相组分）
都要**跳过** `is_fixed_wall == 1` 的格子，否则定温壁反而被自己的守卫拦下。

验收（四条）：

- 定温格 100 步内温度漂移 < 1e-6 K；
- 相邻气相格在 10 步内被加热到 > 400 K（证明它确实当边界用，而不是绝热块）；
- 关闭该键时与当前树的 30 s 读数**逐位相同**（A/B）；
- 颗粒区（未被标记）行为不变：30 s 表面/球心读数逐位相同。

做完之后再跑 30 s 圆管 vs ax 同刻对比——那才是"换成圆管后还差多少"的答案。

### 8.79 定温壁：盖章被 BC 尾核覆盖（§8.78 的第一次验收失败与修法，2026-11-17 夜）

§8.78 的四处实现照清单落地后，第一次探针读数就否掉了「盖章有效」：

| 读数（thin20，3 步） | 值 |
|---|---|
| flagged 格 | 9,600（`solid>=1` 也是 9,600） |
| 3 步后壁温均值 | 663.5000 K |
| 最大漂移 | 4.780e+02 K |
| 气相温度区间 | 305.00..305.03 K |

663.5 K 恰好 = (7,200×783 + 2,400×305)/9,600 ⇒ **2,400 个 flag 格没被钉住**。逐格分解（内核视角读数，非 `to_numpy()`）：偏离格全在四面侧壁固格上，
`i=0:600, i=nx-1:600, j=0:600, j=ny-1:600, k=0:8, k=nz-1:8`（k 面那 8 个是角格重复计数），2,400 个**全部有 6-邻流体格**。手工再调一次 `lb._stamp_fixed_wall_temperature()` ⇒ `at783 = 9,600/9,600, still_off = 0`。

结论（不是激活问题、不是「压缩表示」问题）：盖章 kernel 确实覆盖全部 9,600 格，是**同一步里后面的内核把它抄回去**。`step()` 当时在 `step_ab_macro_scalar()` 之后、`step_ab_bc_tail()` 之前盖章；bc_tail → `boundary_condition_nee()` 对标量面按 `TS.boundary_condition_scalar`（`src/LBM/LBM3D/_scalarField.py:153-192`）调 `apply_NEE_scalar_face_AB`（`src/LBM/LBM3D/_bchandler_scalar.py:45-100`），其 zeroGradient 分支

```
S[i, j, k] = S[ni, nj, nk]      # _bchandler_scalar.py:75-76
```

把**面格**（正是贴壁的 flag 格）的 `TS.S` 抄成内侧邻格值 305 K，紧接着 `:92-100` 还把 7 个分量一并重写。本配置四面 `thermalSolid: type: none` ⇒ 恰好走这条分支，于是贴壁的定温格每步被抄回 305 K；气相因此完全没被加热（1 环 64,800 格 mean=max=305.00 K）。

另有两处清单没写对、一并修：

1. **flag 口径**：原实现标「全部 `solid>=1`」。thin20 的 `solid>=1` = 9,600 格，**全部来自薄壳 STL**
   （半径 26.5 格 = 26.5 mm 的环，每层 32 格 × 300 层；`geometry.tube` 的 voxel 采样把这个 1 mm 薄壳采成
   *点状*环——每层只有 32 个格，弧长间距约 5 格，`tube` 掩膜取值只有 0/1 两种）。颗粒区是
   `porosity: 0.4` 的多孔区，`solid = 1 − 0.4 = 0.60 < 1`，**从来不进 `solid>=1`**，所以旧实现并没有钉到颗粒。
   §8.79 初版把 7,200 说成「颗粒」是错的：7,200 = 9,600 − 2,400 是**环的内部格**，那 2,400 是环上正好落在
   四个侧壁面上的部分（每层 8 格：`(0,21) (0,31) (21,0) (31,0) (21,52) (31,52) (52,21) (52,31)`）。
   改成 zone 白名单（`geometry.<zone>.fixedWall: <K>`）仍然是正确语义（R16：键要指名对象、不能「凡是固格都钉」），
   但它是**防御性**的，不是「颗粒被钉住」的修复。
2. **域边界层**：几何角色 `impermeable_wall` 的格（`wall_mask >= 1`）本来就不是固相热计算对象，`flag = zone & (wall_mask < 1)` 把它们排除，避免与面 BC 争同一格。

修法（已落地）：

- `set_fixed_wall_temperature(wall_temperature, mask=None)` 接 zone mask；形状不符 / K 非正或非有限 / 无温度模块 / 零格 四种情形**点名 raise**（R16），零格文案明说「没有格 ⇒ 删键」。
- 盖章调用移到 `step_ab_bc_tail()` **之后**，并在 Python 侧加 `if self._fixed_wall_count > 0:` 守卫 ⇒ 不写 `fixedWall` 的算例连 kernel 都不进，逐位不变。
- `src/LBM/app.py` 新增 `_load_fixed_wall_temperature`，在 `_load_solid_ic` 之后（`init_simulation` 之前）按 zone 读键：2D/ax、非数值、≤0 K、两 zone 不同 K、zone 无掩码全部 raise；同 K 多 zone 取并集一次盖章。
- 两道固相密度守卫继续豁免 flag 格（`_initialize.py:199-201`、`:226`）。

验收状态（§8.78 四条）：

| 判据 | 门 | 状态 |
|---|---|---|
| ① 100 步漂移 < 1e-6 K | `tests/scalar/test_3d_fixed_wall_stamp.py`（单 test 单 solver）| **通过**：门 `0.00e+00 K`、thin20 案例 `0.000e+00 K`（§8.80.1）|
| ② 相邻气相 10 步 > 400 K | 同上 | 需先补气侧换热通道，见 **§8.80**（通过后读数 501.4 K / 764.7 K）|
| ③ 无键 30 s 逐位相同 | `scripts/experiments/fixed_wall_bitwise_ab.py` | 见 §8.80.2 |
| ④ 颗粒区读数不变 | 门内「床」断言 + 探针 bed 区间 | **通过**（颗粒 `solid = 0.6`，从不进 flag）|

配置契约门（快道）：`tests/core/test_fixed_wall_temperature_flag.py`（21 条，含 mutation 验证）。
复现探针：`python scripts/experiments/probe_fixed_wall.py configs/_tube/_thin20.yaml tube --steps 100`（内存注入 `fixedWall`，不写盘，R50）。

通用教训：**「钉住某个场」的内核不能放在 BC 尾核之前**——面 BC 的 zeroGradient 分支会把面格当场抄成邻格值，而它读的是 `TS.S`、不看 flag。
### 8.80 定温壁的第二道缺口：3D 根本没有 `solid>=1` 的气固界面换热（2026-11-17 夜，接 8.79）

§8.79 把盖章挪到 BC 尾核之后，定温格 100 步漂移变成 `0.00e+00 K`（首步之后逐位不动），但验收②
（相邻气相 10 步内 > 400 K）**仍然是红的**：`gas next to the pinned wall only reached 305.0 K in 10 steps`，
7 位有效数字一位不动。这不是盖章没生效，而是**这套求解器里气与 `solid>=1` 之间根本没有换热通道**。

两处代码把这件事写死了：

1. 流送：`_ab_fluid_streaming`（`src/LBM/LBM3D/_evolution.py:1334`）对 `solid[ip] >= 1` 的邻居走 `bounce=True`，
   而 `_ab_stream_fluid_pop`（同文件 `:1279`）的 bounce 分支是 `G[LR[k]][i] = g[k][i]`——**原样反射、不读 `TS.S`**，
   即绝热反弹（不是 Dirichlet 反弹，也不是抗反弹）。
2. 体积换热：只有 `0 < solid < 1` 的多孔混合格才做（`_aa_macro_point`，同文件 `:598`；
   `set_porous_solid` 也只把 `exchangeSurface/exchangeCoef` 写在固相占据格上，
   `src/LBM/common/_shared_io.py:1167-1170`）。纯固格（`solid == 1`）既不碰撞也不流送，自然不参与这条通道。

所以「§8.78 第 3 条：气相侧仍是普通 `solid>=1` 壁，不引入新流体 BC」与「验收②：相邻气相 10 步内被加热」
在 3D 里**互斥**——要让 flag 真的当温度边界，必须给气侧补一条热流闭合。这与 ax 的 `wallBC` 完全同构：
ax 也不是靠 Dirichlet 加热气体的，`apply_solid_zone_temperature` 只负责把锥/环隙钉在壁温，真正加热气体的是
`apply_solid_interface_flux`（`src/LBM/LBM_ax/_step_sources.py:1451-1484`，界面通量 `h = 2·k_g/dx`，
保能解析式 `analytic_exchange_heat`）。

#### 走过的弯路：抗反弹 Dirichlet 单槽注入（已撤）

第一版按标准 D3Q7 抗反弹写法，在气格上把指向壁的那一槽写成 `-g[LR[q]] + 2·w_q·S_wall`。实测 10 步后
`gas_10.max() = -62.9 K`：`S_wall` 换到 TF 口径是 `0.6`，而气格自身 `S ≈ 0.0052`（305 K），单槽被抬高约 30×；
下一步 BGK（`ω ≈ 1.61`，`D_lu = 0.03`）对这个单槽大偏离过冲成负值（`g_out[1] ≈ 0.149 − 1.61×0.148 ≈ −0.09`），
逐槽累加成负和。⇒ 在这套 `ω`/温差下，单槽硬边界不是稳定闭合；且 10 步内气格节点（离面 dx/2）本来也到不了 400 K。

#### 采用的做法：移植 ax 的界面通量

`_stamp_fixed_wall_temperature`（`src/LBM/LBM3D/_evolution.py:1042-1117`）改成两段，仍在 `step_ab_bc_tail()` 之后：

- **固相段**（不变）：被标记格写 `TS.S = S_wall` 与 7 个 `TS.geq7(q, S_wall)`；
- **气相段**（新）：遍历非标记的气格，统计 6 邻居里 `is_fixed_wall == 1` 的个数 `n_wall`，用对每个共享面
  `hA = 2·k_g/dx·dx²` 的保能解析通量入账：

  ```
  _cv   = TF.volumetric_heat_capacity(i)          # C_v = cp·rho（与该格式体积换热同一口径）
  _alpha = TF.diff_coefficient(i)·dx²/dt          # m²/s
  _c_g  = _cv·dx³                                 # J/K
  _h_a  = 2·_alpha·_cv·dx·n_wall                  # W/K（k_g = alpha·C_v ⇒ 2k_g/dx 乘面元 dx²）
  _q    = analytic_wall_heat(Tg − T_wall, _h_a, dt, _c_g)
  TF.dS[i] -= _q / (max(_c_g, tol)·TF.v_scale)    # 下一步标量碰撞消费（与体积换热同一流水线）
  ```

  `a = dt·hA/c_g` 在这个几何下退化为 `2·D_lu·n_face`——**与单位制无关**（系数里 dx、dt、C_v 全对消），
  所以口径（`capacityDensity: physical`、`fluidCapacityVolumetric`）怎么变都不会把换热放大或关掉。
- 新助手 `analytic_wall_heat(d_t, hA, dt, c_f)`（`src/LBM/common/_thermal_base.py:137`）= `analytic_exchange_heat`
  的「`1/C_s → 0`」极限（壁按无限热容储热库，正是 flag 语义），避免在 kernel 里塞一个 `c_s = 1e30` 的魔法数（R19）。
- 通量只写**本格** `dS`，无跨格写、无竞争；`_fixed_wall_count == 0` 时整个 kernel 不 launch ⇒ 无键算例逐位不变。

#### 门读数（`tests/scalar/test_3d_fixed_wall_stamp.py`，8³、`D_lu = 0.03`、壁 900 K、气 305 K）

| 读数 | 值 |
|---|---|
| `gas(SHELL+1)` 初值 | 305.0 K |
| 10 步 | **501.4 K**（验收② 阈值 400 K 已满足）|
| 100 步 | 830.3 K（趋向壁温 900 K）|
| 远端 `(0,0,0)` 100 步 | 555.2 K（梯度在气里扩散，不是整块被抬平）|
| 定温格 100 步最大漂移 | `0.00e+00 K` |
| 未标记固格（“床”）10 步 | 305.0 K（逐位不动 ⇒ flag 没漏到别的固格）|

整轮 11.4 s（Taichi offline cache 命中；首轮冷编译 310.8 s）。

#### 验收状态（§8.78 四条）

| 判据 | 门 | 状态 |
|---|---|---|
| ① 100 步漂移 < 1e-6 K | `tests/scalar/test_3d_fixed_wall_stamp.py` | **通过**（0.00e+00 K）|
| ② 相邻气相 10 步 > 400 K | 同上 | **通过**（501.4 K；thin20 案例 100 步 764.7 K，见 §8.80.1）|
| ③ 无键 30 s 逐位相同 | `scripts/experiments/fixed_wall_bitwise_ab.py` | 见下 |
| ④ 颗粒区读数不变 | 探针 bed 区间 + 门内“床”断言 | **通过**（门 305.0 K 逐位不动；thin20 案例 10,138 格、被钉 0 格，见 §8.80.1）|

通用教训（写给下一次）：**「把 `solid>=1` 的格子钉在某个温度」不等于「它是气相的温度边界」**——
要先确认气侧到底有没有一条读该温度的通量/闭合；3D 在这之前是纯绝热反弹，钉固相只对固相自己有效。
同理，验收判据里写「不能引入新 BC」时，必须先检查原 BC 是否携带该物理通道。

#### 8.80.1 真算例读数（thin20，100 步，2026-11-17 夜）

`python scripts/experiments/probe_fixed_wall.py configs/_tube/_thin20.yaml tube --steps 100`（内存注入 `fixedWall: 783.0`，不写盘）exit 0：

| 读数 | 值 |
|---|---|
| `_load_all` / `_load_initial` / `init_simulation` | 57.6 s / 2.6 s / 2.0 s |
| first step（本改动动过 kernel 源码，Taichi 只重编那一个 kernel）| 16.1 s |
| flagged 格 | 9,600（四个侧壁面上的环格 2,400 + 内部环格 7,200）|
| t=0 时 flag 格 `TS` | 305.000000 K（盖章是**步内**性质：`set_fixed_wall_temperature` 只写 flag 与仿射标量）|
| 100 步后壁温最大漂移 | **0.000e+00 K**（验收① < 1e-6 K）|
| 邻壁气相（6-邻 1 环，36,000 格）| `TF` mean **764.74 K**、max 788.33 K；`TS` mean 305.00 K（验收②：气侧确实被界面通量加热到接近壁温）|
| 未标记固相（颗粒 porous 区 `solid = 0.6`，10,138 格含 PLIC 界面格）| `TS` 305.00..305.00 K → 304.92..306.29 K；等于 783 K 的格数 **0**（验收④：钉住没漏进颗粒）|

两条口径说明：

1. 100 步 = 0.25 s 物理时（`DT = 0.0025`），不是 30 s——本探针只验「钉住 + 气侧受热 + 颗粒不受影响」，30 s 生产读数另跑。
2. 颗粒区 10,138 格比球体解析体积（8,578 格 `occ > 0.5`）多，是 PLIC 界面格（`0 < solid < 1`）也计入 `solid > 0`；它们的 `TS` 与内部格一起演化，正说明 flag 只落在 `solid >= 1` 的管壁上。

#### 8.80.2 验收③ 位级 A/B：不写 `fixedWall` 的算例逐位不变

`python scripts/experiments/fixed_wall_bitwise_ab.py --ref 91751ba7^ --steps 20`（`91751ba7` 是定温壁第一个功能提交，`^` 即功能之前的树；`git archive` 隔离出 tmp `src`，两棵树各起一个子进程，R69）。exit 0：

| 树 | `rho` | `TF.S` | `TS.S` | `TF.dS` | `TS.dS` |
|---|---|---|---|---|---|
| `91751ba7^`（无该功能，`has_fixed_wall_api=False`）| `187d9a1445d3f754` | `3a03d6a7b9a8acdc` | `45cb0d98b6048ffa` | `e5a00aa9991ac8a5` | `e5a00aa9991ac8a5` |
| 工作树（`has_fixed_wall_api=True`）| `187d9a1445d3f754` | `3a03d6a7b9a8acdc` | `45cb0d98b6048ffa` | `e5a00aa9991ac8a5` | `e5a00aa9991ac8a5` |

`differing=none`。夹具 8³、AB+BGK、`D=3e-3`、壳 `solid[3,:,:]=1` 900 K、气 305 K、20 步（梯度活性腿：`TF.S` 与 `TS.S` 的哈希不同、且都不是均匀场）。

两道牙（`NO TEETH` ⇒ exit 2）：子进程必须打印 `RESULT `；`LBM.__file__` 必须落在传入的 `src` 下（防止 `PYTHONPATH` 失效让两臂其实是同一棵树）。
另一处必须显式做的初始化：脚本直接 `LBM3DSolver(...)`、不经配置加载器，所以 `ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)` 要自己调（与 `tests/conftest.py:66` 同一组参数），否则两臂都 `Cannot create field, maybe you forgot to call ti.init()`。

### 8.81 30 s 圆管（定温壁 783 K）vs ax 圆管：L19「方盒≠圆管」判否

§8.78 收尾要求：定温壁机制做完后跑 30 s 圆管 vs ax 同刻对比。此前 3D 一侧只有方盒腿（四面 783 K 气体
Dirichlet）；ax 是圆管（`solidInteriorTemperature: wallBC`）。如果 3D↔ax 的表面温差主要来自「方盒 vs 圆管」
几何（L19：ax 一面壁/周长 166 mm，3D 方盒四面壁/212 mm），那么把 3D 换成同轴圆管 + 圆柱定温壁之后，
表面偏差应当显著缩小。本节是这条命题的判决，**结论是判否**。

三条腿：

| 腿 | 壁面处理 | run 目录 |
|---|---|---|
| ax tube | `solidInteriorTemperature: wallBC`（钉 `solid≥1` 到 783 K，再由 `apply_solid_interface_flux` 加热气体），r = 26.5 mm 圆管 | `runs/park6_six/T783_ax30/T783` |
| 3D box | 53×53×300 方盒，四面 `thermalFluid: fixedValue 783.0`（气体直接 Dirichlet） | `runs/park6_six/T783_3d30/T783` |
| 3D tube | 53×53×300 + STL 圆管（voxel 环半径 26.565 mm）+ `geometry.tube.fixedWall: 783.0`（本节的机制） | `runs/_tube/_fw30/T783` |

同口径核验：三条腿的配置除了 `geometry.tube.*` 与 `initialCondition.solid.wall.*`（共 16 个叶子）以外**逐字相同**
——与已发表的方盒腿 `configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe30s_judge.yaml` 扁平化逐叶比对，
跳过 `/outputControl`、`/sampling`、`/basic/name|author|date`。粘性 sutherland、NASA7 容量、辐射（`bandAbsorption 180`、
`bandVolumeWeighting solid`）、四面 + 入口 783 K、`DT 0.0025`、`Trange [250, 2300]` 全部一致。

配置不在库里（`configs/_tube/` 被 `.gitignore` 忽略）：以 `configs/_tube/T783_3d_tube30_reg.yaml` 作文本外科（R50）
改三处 —— `endTime: 0.0075 → 30.0`、`geometry.tube` 下加 `fixedWall: 783.0`、输出与 checkpoint 目录改到
`runs/_tube/_fw30/`（checkpoint 间隔 25.0 → 10.0）。`python -m cli -c configs/_tube/_fw30.yaml --check-config` PASSED。

跑：`python -m cli -c configs/_tube/_fw30.yaml`，约 18 min（首步 JIT 62.9 s，之后 11–13 步/s），末行
`step 12000, t 30.0025, vmax 0.052709, tmax 787.869`。三条腿的采样行都落在 t = 30.000 s（脚本会打印实际用的 t）。

| 量 | ax tube | 3D box | 3D tube | tube−ax | box−ax |
|---|---|---|---|---|---|
| `TS_center` [K] | 305.396 | 305.232 | 305.240 | −0.156 | −0.164 |
| `TS_surface` [K] | 419.802 | 430.704 | 431.557 | **+11.755** | **+10.902** |
| `TF_center` [K] | 305.437 | 305.232 | 305.241 | −0.195 | −0.204 |
| `TF_surface` [K] | 430.005 | 478.509 | 479.911 | **+49.906** | **+48.504** |
| `wood_S` [−] | 5.40556e-3 | 5.40556e-3 | 5.40556e-3 | −0.000 | −0.000 |
| `char_S` [−] | 1.49252e-17 | 0 | 0 | −0.000 | −0.000 |
| `tar_S` [−] | 2.64181e-10 | 0 | 0 | −0.000 | −0.000 |
| `syngas_S` [−] | 2.98317e-11 | 0 | 0 | −0.000 | −0.000 |

定温壁在本算例的旁证：`solid≥1` 的 177,600 格全部被 flag，30 s 时壁温 `782.999980 .. 782.999980 K`
（max drift `1.955e-05 K`；10 s 的 `step_0004000.npz` 漂移 `0.0`）；颗粒区（`0 < solid < 1`，10,138 格）
`TS` 从 305.24 K 升到 487.21 K（mean 395.02 K）且被钉格数 0；中截面有效孔半径 `0.026565 m` vs ax `0.026500 m`
（差 `6.488e-05 m` = 6.49 % 一格）。`TF_S`/`TS_S` 全有限。

判读：

1. **换几何没有缩小偏差，反而略增**：`TS_surface` +10.90 → +11.76 K，`TF_surface` +48.50 → +49.91 K，
   球心 −0.164 → −0.156 K。⇒ L19「方盒 ≠ 圆管」不能解释 783 K / 30 s 的 3D-vs-ax 表面偏差。
2. **壁面加热方式也不解释**：方盒靠四面气体 Dirichlet，圆管靠固体定温 + 气侧界面通量，两种机制完全不同，
   却给出几乎相同的 `TF_surface`（478.5 vs 479.9 K，差 1.4 K）。⇒ 近球气体温度由颗粒-气体耦合与采样深度
   （L17：点采样 `int(round(z/dx))`，`src/LBM/sampling.py:422-424`）控制，不由壁面形状或壁面加热方式控制。
3. **化学三条腿都未点燃**：ax 有 f32 尺度的极小非零（`char 1.49e-17`、`tar 2.64e-10`、`syngas 2.98e-11`），
   3D 两腿精确 0；`wood_S` 三条腿一致到 1e-9。⇒ 30 s 内气固转化尚未开始，本节读数是纯热问题。
4. **表面读数仍不作定量结论**：`TS_surface`/`TF_surface` 是点采样（L17），3D 与 ax 的采样深度不同。
   跨格式判据继续只用同簿 + 球心/等深度/转化率（L19 的处置条款不变，但归因需要改）。

复现：`python scripts/experiments/tube_vs_ax_30s.py --t 30`（打印实际用的 t；缺 CSV / checkpoint 缺数组 /
场非有限 ⇒ `NO TEETH` exit 2；壁漂移 > 1e-3 K 或孔半径差 > 一格 ⇒ exit 1）。

遗留：L19 的归因需要在**同一方盒几何**下改变采样深度（L17 的等深度对齐）再判——若表面偏差随等深度对齐而消失，
L19 就应降级为「采样深度问题」而不是「几何不可比」。

## §8.82 输入口径两则：darcy 覆盖 与 3D 进/出口面 porting（2026-11-19）

**两条都不是求解器行为，但都会让「照着 yaml 重跑一遍」落到另一条腿上。读任何 park6 3D 读数之前先看这一节。**

### 8.82.1 `darcy: 6e10` 不是归档腿实际跑的 1e7

- 六个 base 文件 `configs/park6_3d_2026-11-01/T{T}_park6_3d.yaml` 里写的是 `darcy: 60000000000.0`。
- 归档腿由起跑前改写生成：`scripts/experiments/run_park6_3d_campaign.py:77-95` 用正则
  `(?m)^(\s*darcy:\s*)\S+\s*$` 按 `--darcy` 覆写，六温度战役一律 `--darcy 1e7`。
- 直接跑 yaml（6e10）：`set_poro_Darcy_high` 的 `target = coefDarcy·dx²·solid = 6e10 × 1e-6 × 0.6 = 3.6e4`，
  阻力弛豫 `a = eps·ν·coefDarcy ≈ 6e2 / 步` ⇒ 床层近乎不可渗透，与归档腿不是同一条腿。
- 归档帧反解 `coefDarcy / solid = 16.667`（`1e7 × 1e-6 / 0.6 = 16.6667`）⇒ 实际 darcy = **1e7**。
- ax 参照腿可以用 6e10（有解耦压力臂），3D 只能跑在阻力稳定包络内 —— 这个不对称是**有意**的，
  不是漏改（`scripts/experiments/run_park6_ax_dar1e7.py:8-18`、`scripts/experiments/build_park6_3d.py:451-465`
  的注释都写了「twin 必须带 1e7，否则不是那条 ax 腿的孪生」）。
- 六个 base 文件已在 `darcy:` 上方加 5 行告示（2026-11-19）。全仓 `darcy ≥ 1e9` 的配置有 147 条
  （772 条语料），所以**没有**加 loader 级警告（会刷屏），改为「文件注释 + 本节」。

### 8.82.2 3D 的 `down` 不是 z-min：照抄 ax 的边界块会造出闭式炉

- 面法向（`src/LBM/config/_bc_throughflow.py:17-37`）：`left/right` = x、**`down/up` = y**、`forward/back` = z；
  `_bchandler._neighbor_3d` 里 forward 在 `k=0`、back 在 `k=nz−1`，`FACE_INWARD_SIGN_3D` = forward `+1` / back `−1`。
  即 **`forward` 才是 z-min**，与 ax 的 `down`（z-min）同物理，但名字不同。
- base 配置原来写的是 `down: inlet` + `velocity [0.0, 0.0, 0.01]`：`down` 是 y 法向，法向分量恰好 0
  ⇒ 入流恒 0，域是**闭式炉**（R91 的「零法向入流」形态）。
- 判据配置 `parity/*_judge.yaml` 早已是正确 port（`forward: inlet` / `back: outlet_pressure` / `down`,`up` = 783 K wall）。
- 日志普查（`tests/docs/experiments/park6_3d_2026-11-01/logs/` 下 343 个日志的 BC 横幅）：

  | 横幅 | 条数 | 归属 |
  |---|---|---|
  | `forward: INLET` / `back: OUTLET` | 66 | 六温度 150 s、300 s 长程、parity 系列（**正确**） |
  | `bottom: INLET` / `top: OUTLET` | 81 | `depth/`、`mesh/`、`variants/`、`_bench_*`（**闭式炉**） |
  | `forward: OUTLET` / `back: INLET` | 1 | `g2sfix_axial40_T879.log`（反向入口） |
  | `bottom: INLET` 且无出流 | 4 | `*_closed*`（有意闭域） |

- **归档六温度表与 300 s 长程腿全部是 `_judge`**（采样 CSV 首行横幅形如 `park6_T783_3d150_judge`）
  ⇒ §8.36 / §8.57 的读数不受这条影响。
- 处置（2026-11-19）：六个 base 配置改成 `forward`/`back`（与 `_judge` 同 port），并从
  `scripts/experiments/legacy_tangential_inlet_baseline.txt` 删除这 6 条（冻结项 95 → 80）；
  `--check-config` 由 `0 error / 1 warning` 变 **PASSED（no errors or warnings）**。冻结的
  `depth/`、`mesh/`、`variants/`、`_bench_*` 不动（归档读数已入库）。
- **后果（2026-11-19 逐条核过日志横幅，按名字猜会猜错）**：

  | 实验 | 3D 臂日志 | 横幅 | 判决 |
  |---|---|---|---|
  | 盒尺寸 §8.39（48 / 53 / 68 mm） | `pp_3d_box48_30s.log`、`pp_3d_box68_30s.log` | `forward: INLET` / `back: OUTLET` | **开盒，排除成立**（§8.39 不用重导） |
  | 加密 §8.60（0.5 / 0.66 / 2 / 4 mm、dt） | `probe_dx0p66mm_*.log`、`probe_dx2mm_*.log` | `bottom: INLET` / `forward: WALL` | **闭式炉，排除不成立**（需重导） |
  | 深度剖面 §8.35 | `depth_3d_0p66mm.log`、`depth_3d_1mm.log`、`depth_3d_2mm.log` | 同上 | **闭式炉，排除不成立** |
  | 106 mm 盒 §8.39 旁证 | `box106_T879_20s_poly.log`、`probe_box106_T879*.log` | 同上 | **闭式炉，不可作旁证** |

  ⇒ 作废的只有 **加密 §8.60 与深度剖面 §8.35**；「残差不是盒尺寸」这条**仍然成立**（三个盒都是开盒、只有边长不同）。
  重导清单见 OI-10：`dx = 0.66 / 1 mm` 两条开盒腿。
  ~~另外 §8.81 的 3D 圆管腿跑在 B1 面通量修复之前 ⇒ 壁附近气相过热（TF_surface +49.9 K），不能用来否证 L19。~~
    **更正（2026-11-19，实测）：这条不成立 ⇒ 见 §8.83。** 定温壁（`is_fixed_wall`）两侧被
  `_apply_solid_interface_flux` 明确排除（`_evolution.py:1197-1199`、`:1220`、`:1227`），新树重跑与归档腿
  逐位相同；+49.9 K 的真实来源是 **ax 采样点落在球内固相格**（0.162 m vs 3D 的 0.1629 m），等深度重读后
  只剩 +10.64 K。

## §8.83 30 s 圆管/方盒/ax 三腿在等深度采样下的重读（2026-11-19）

**为什么要重读**：§8.81 的三腿表里 3D 的 `TF_surface` 比 ax 高 **+49.9 K**，曾被当成「壁面气侧过热」的证据。
2026-11-19 逐条核对**采样点坐标**后发现这条读数是采样错位：3D 的 `TF_surface` 落在 `z = 0.1629 m`
（k=163，格心 0.1635，球面外 0.8 mm，气相），而 ax 的 `TF_surface` 落在 `z = 0.162 m`（k=162，格心 0.1625，
球面内 0.7 mm，**固相**）——两者隔了一个格，且分别在球面两侧。

**做法**：ax 腿用同一份配置（`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe30s_judge.yaml`）把两个
采样点改成与 3D **同格心**（`TS_surface` → 0.1615、`TF_surface` → 0.1629，即都用 k=162 / k=163），
其余（几何/边界/反应/辐射/darcy）不动，30 s 重跑（配置入库为 `..._probe30s_eqdepth.yaml`）。
3D 圆管腿在新树（B1 之后）重跑一次确认。

| 腿 | `TS_surface` (k=162) | `TF_surface` (k=163) | `TS_center` |
|---|---|---|---|
| ax tube（旧采样 0.162 / 0.162） | 419.802 | **430.005** | 305.396 |
| ax tube（等深度 0.1615 / 0.1629） | 419.803 | **469.269** | 305.396 |
| 3D box 53 mm | 430.704 | 478.509 | 305.232 |
| 3D tube r=26.5 mm（新树重跑） | 431.557 | 479.911 | 305.240 |

**读数三条**：

1. **`TS_surface` 对 0.5 mm 位移不敏感**（419.802 → 419.803，**+0.001 K**）⇒ §8.81 的固相列一直有效，
   3D−ax = **+11.75 K**（tube）/ **+10.90 K**（box）是真的（与 §8.36 的 150 s 同量级）。
2. **`TF_surface` 的 +49.9 K 有 39.3 K 是采样错位**：把 ax 的点挪到同格心，它自己就从 430.005 跳到 469.269
   （+39.3 K，0.9 mm 跨过球面）⇒ 等深度下 3D−ax 只剩 **+10.64 K**（tube）/ **+9.24 K**（box）。
   §8.81 的 `TF_surface` 列（+49.906 / +48.504）**作废**，按本表读。
3. **圆管与方盒在 30 s 几乎相同**：`TS` 差 0.85 K、`TF` 差 1.40 K，而两者都比 ax 高 ~10 K
   ⇒ 30 s 窗口内**支撑几何（四面壁 vs 单面壁）不是差值来源**，L19 的机制在这个窗口里没有证据；
   150 s 的距离分箱对照（§8.69，+6…19 K）仍是唯一有效的几何量度。

**B1 与这条腿无关（撤回一处旧说法）**：`src/LBM/LBM3D/_evolution.py:1197-1199` 与 `:1220`、`:1227` 明确把
`is_fixed_wall` 两侧排除在新面通量之外（`_stamp_fixed_wall_temperature` 已按无限容量极限耦合，再记一次会双计）
⇒ 全壁都打 flag 的圆管腿**根本走不到 B1**。新树重跑与归档腿逐位相同（`TS_surface` 431.55684359 →
431.55684359、`TF_surface` 479.911、壁漂移 1.955e-05 K / 177,600 格、孔径 0.026565 m），实测确认了这一点。
因此 devlog `e-2026-11-19-03` 与 §8.82.2 里「圆管腿跑在 B1 之前 ⇒ 壁附近气相过热」的表述**不成立**，
按本条更正：那条腿没被 B1 污染，但它被**采样错位**污染。

**复现**：

```
# ax 等深度腿（配置已入库，30 s）
.venv\Scripts\python.exe src\cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe30s_eqdepth.yaml
# 3D 圆管腿（由 configs/_tube/_fw30.yaml 文本外科：name + 输出目录，几何/边界不动）
.venv\Scripts\python.exe src\cli.py -c _tmp/T783_3d_tube30_b1.yaml
# 三腿表 + 壁漂移 + 孔径自检
.venv\Scripts\python.exe scripts/experiments/tube_vs_ax_30s.py --t 30 --tube-dir runs/_tube/_fw30_b1
```

3D 圆管腿不可复现的部分：`configs/_tube/` 是 gitignore 目录（STL 与配置都不入库），只能按上表配方重建。

## §8.84 等深度采样下的 150 s 读数（ax 侧完工，圆管腿待补）

§8.83 把 30 s 的采样点对齐到同一格心后，150 s 的旧表（§8.36 / §8.57）同样要按等深度重读。ax 侧已用
`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth.yaml`（endTime 150、ckpt 每 25 s、
采样 `TS_surface` 0.1615 m / `TF_surface` 0.1629 m）在 `runs/_axprobe/T783_ax150_eqdepth` 跑满 60,000 步（9 min）。

| 150 s | ax（等深度） | ax（旧采样 0.162） | 3D box（归档 `runs/park6_six/T783_3d150`） | 等深度 3D−ax | 旧读法 3D−ax |
|---|---|---|---|---|---|
| `TS_surface` [K] | **610.321** | 610.321 | 627.439 | **+17.12** | +17.12 |
| `TF_surface` [K] | **622.881** | 608.951 | 634.683 | **+11.80** | +25.73 |
| `TS_center` [K] | 452.423 | 452.423 | 461.900 | +9.48 | +9.48 |
| `X` [%] | 4.572 | 4.572 | 8.691 | +4.12 pp | +4.12 pp |

三条读数：

1. **`TS_surface` 对 0.5 mm 的采样位移不敏感**：ax 侧 0.1615 与 0.162 两个点读到 610.321 完全相同（30 s 时
   419.803 vs 419.802，差 0.001 K）⇒ TS 的等深度差 +17.12 K 不是采样错位，是真差。
2. **`TF_surface` 必须等深度才可比**：旧 ax 采样点 0.162 m 落在球内 0.7 mm（固相格），把气相温度读低了
   **13.93 K**，于是「3D 气相高 25.73 K」里有 13.93 K 是读法造成的；等深度后 **+11.80 K**（30 s 为 +9.24 K）。
3. **差距随时间增长**：`TS_surface` +11.75 K（30 s）→ **+17.12 K**（150 s），`TF_surface` +9.24 → +11.80 K；
   与「3D 侧固相储热速率 1.085 倍」的时间累积图像一致（`e-2026-11-19-02`），而不是某个算子的常值偏置。

## §8.85 150 s 圆管腿完工：L19「方盒≠圆管」出局（2026-11-20）

判 L19 的唯一实验是「把支撑几何从四面平壁换成单面圆管壁，再比同一时刻」。腿用
`_tmp/T783_3d_tube150_b1.yaml`（`configs/_tube/_fw30.yaml` 的 150 s 版：STL 圆管 + `geometry.tube.fixedWall: 783.0`）
跑到 `runs/_tube/_fw150_b1`：60,000 步、**10.1 MLups**、约 85 min（22:54:54 由排队器在显卡空载后自动起跑；
此前 GPU 腿在 t=10.69 s 被 `ThermalWatchdog` 以「84 °C ≥ 83 °C」停下，详见
`docs/devlog/2026-11/2026-11-19.md` `e-2026-11-19-05`）。

| 150 s（全部等深度采样） | ax tube | 3D box | 3D tube | tube−ax | box−ax |
|---|---|---|---|---|---|
| `TS_center` [K] | 452.423 | 461.900 | 463.024 | +10.60 | +9.48 |
| `TS_surface` [K] | 610.321 | 627.439 | **628.254** | **+17.93** | +17.12 |
| `TF_center` [K] | 453.685 | 463.231 | 464.352 | +10.67 | +9.55 |
| `TF_surface` [K] | 622.881 | 634.683 | **635.513** | **+12.63** | +11.80 |
| `wood_S` [-] | 5.15843e-3 | 4.93574e-3 | 4.91322e-3 | — | — |
| `X` [%] | 4.572 | 8.691 | 9.104 | +4.53 pp | +4.12 pp |

自检两条：定温壁 **177,600 格**漂移 **1.955e-05 K**（782.999980 K 恒定）；孔径 **26.565 mm** vs ax 26.5 mm，
误差 6.49 % 一格。三腿数据均由 `scripts/experiments/tube_vs_ax_30s.py --t 150 --ax-dir runs/_axprobe/T783_ax150_eqdepth
--box-dir runs/park6_six/T783_3d150 --tube-dir runs/_tube/_fw150_b1` 生成。

**判决**：圆管与方盒在 150 s 上只差 **0.8 K（表面）/ 1.1 K（球心）/ 0.41 pp（X）**，而两者与 ax 都差
**+17.1…+17.9 K**。也就是说——**把四面平壁换成单面圆管壁，残差一点没动**。L19 记录的
「方盒 4 面壁周长 212 mm vs ax 单壁 166 mm（+27.7 %）」因此**不能**作为 3D 与 ax 残差的解释：
入口 783 K 气体把热量带进壳层的路径与壁面周长无关。§8.39/§8.81 里「换几何不缩小偏差」的**原因**要从
「几何差」改写为「几何无关」，残差回到**两格式的传热/输运路径**上找（候选：气侧容量
`fluidCapacityVolumetric` + `capacityDensity: physical`、ax `apply_solid_interface_flux` 的 `h = 2 k_g/dx`
口径、标量输运算子差异）。这与 `e-2026-11-19-02` 的通道预算不矛盾：那里量到 `Q_ex` 只占固相储热
0.02 %、储热速率比 1.085 倍 ⇒ 差值不在「壁面换热系数」，而在「气相把热送进壳层」的整体路径上。

## §8.86 开盒加密重导：30 s 表面温度不是网格收敛量（2026-11-20）

§8.82.2 的普查把归档 `mesh/` 加密腿判为闭式炉（`bottom: INLET` / `forward: WALL`），所以 §8.60 的
「加密不缩小残差」需要开盒重导。重导腿：`_tmp/T879_3d30_dx0p66_open.yaml`（`configs/park6_3d_2026-11-01/parity/
T879_park6_3d_probe30s_judge.yaml` 只改 `DX: 0.001 → 0.00066`，BC 保持 `forward: inlet` / `back: outlet_pressure`）
→ `runs/_mesh_open/T879_3d30_dx0p66`，12,000 步 / 约 70 min（2.9 M 格，2.9 步/s），收尾 `tmax 882.81 K`、
`vmax 0.0939`，无 NaN。

| T879，30 s | `dx = 1.0 mm`（开盒，归档 `runs/park6_six/T879_3d30`） | `dx = 0.66 mm`（开盒，本轮） | ax（1.0 mm） |
|---|---|---|---|
| `TS_surface` [K] | 491.501 | **458.971** | 472.928 |
| `TF_surface` [K] | 547.635 | 530.057 | 484.852（旧采样，不可比） |
| `TS_center` [K] | 305.3435 | 305.3403 | 305.5927 |
| `wood_S` [-] | 5.4054828e-3 | 5.4055536e-3 | 5.4055462e-3 |

**两条读数**：

1. **表面温度强网格依赖**：`dx` 1.0 → 0.66 mm，`TS_surface` 降 **32.5 K**（斜率 ≈ **+96 K/mm**，与 §8.60
   记录的 1.0 → 0.8 mm 降 22.2 K、≈ +111 K/mm 一致）。因此 1 mm 网格上「3D 表面比 ax 高 +18.6 K」
   在 0.66 mm 上翻成 **−14.0 K**——**表面读数在 1 mm 上根本不能判决**，它落在网格误差带内（ax 侧
   1.0 → 0.5 mm 直接 NaN，L18，无法对齐加密）。
2. **球心温度对网格不敏感**：305.3435 → 305.3403（**0.003 K**），与 L18 的「三臂差 0.01 K」一致
   ⇒ 球心、转化率、物种积分这些量才是可比的；表面只能在两侧 ≤0.5 mm 同网格下定量（L18 退役条件）。

**对 §8.85 的影响**：150 s 的 +17.93 K（`TS_surface`）同样是 1 mm 读数，必须按本条打折；但**球心**
+10.60 K 与 +4.53 pp（`X`）不是网格噪声（球心对 `dx` 不敏感）⇒ 3D 与 ax 的真实差异在**内部储热/输运**，
不在壁面几何（§8.85）也不在表面读数（本条）。

## §8.87 0.66 mm × 150 s：球心差也是离散化（124 s 三代表，2026-11-20）

§8.85 把残差收敛到「内部储热」后，剩一个二选一：球心 +10.60 K、`X` +4.53 pp 是格式级物理差，还是 1 mm 网格不够。
这条腿就是判它的：T783、`dx = 0.66 mm`、其余与 §8.85 的 3D box 腿逐字相同（parity T783 150 s 判据配置只改 `DX`）。

**事故**：第一版在 **t = 124 s（step 50,000）写第 6 帧 ckpt 时崩** —— `OSError: [Errno 28] No space left on device`，
D 盘当时 **0.0 GB free / 174.7 GB**（2.9 M 格单帧 ckpt ≈ 1.08 GB）。采样 CSV 完整（127 行到 t = 124 s），
核对后删掉该腿 `ckpt/`（6.5 GB，含 1.08 GB 的 `.tmp.npz`）腾出 4.7 GB，并按「ckpt 关闭（`interval: 1e9`）+ 新输出目录」
重起 v2 腿（`_tmp/T783_3d150_dx0p66_v2.yaml` → `runs/_mesh_open/T783_3d150_dx0p66_v2`，60,000 步约 5.7 h）跑满 150 s。

### t = 124 s 三代对照（等深度采样 0.1615 / 0.1629 m）

| 124 s | ax 1.0 mm | 3D 1.0 mm | 3D 0.66 mm | 3D(1.0)−ax | 3D(0.66)−ax |
|---|---|---|---|---|---|
| `TS_surface` [K] | 586.493 | 605.434 | 572.457 | +18.94 | **−14.04** |
| `TF_surface` [K] | 607.739 | 621.089 | 601.828 | +13.35 | −5.91 |
| `TS_center` [K] | 409.061 | 415.866 | **403.720** | +6.81 | **−5.34** |
| `TF_center` [K] | 410.233 | 417.125 | 404.812 | +6.89 | −5.42 |
| `X` [%] | 1.2881 | 2.9102 | **0.9607** | +1.62 pp | **−0.33 pp** |

### 两条读数

1. **球心差不是格式级物理差**：`dx` 1.0 → 0.66 mm 让 `TS_center` 从 **+6.81 K** 翻成 **−5.34 K**，
   `X` 从 2.91 % 降到 **0.96 %**（ax 1.29 %，差 −0.33 pp）。若真有格式级热差，细化不该改变符号。
   ⇒ **1 mm 上的 3D−ax 差主要由 3D 离散化造成**；0.66 mm 只把 3D 抹到 ax 略下方，两侧对网格的敏感度不同
   （ax 这边 1.0 → 0.5 mm 直接 NaN，L18，无法对齐加密）。
2. **表面列仍然不可判**：`TS_surface` 在 0.66 mm 上比 1 mm 低 32.9 K、比 ax 低 14.0 K —— 与 §8.86 的 30 s 结论同向，
   表面读数只在两侧 ≤ 0.5 mm 同网格下才有意义（L18 退役条件）。

### 对 OI-11 的处置

OI-11 的三个候选（气侧 `fluidCapacityVolumetric` + `capacityDensity: physical` / ax 面通量 `h = 2k_g/dx` / 标量输运算子）
**按本条全部降级为「不需要动」**：符号由网格决定、且 0.66 mm 上残差已降到 −0.33 pp（`X`）。
OI-11 保留为「等 v2 跑满 150 s 后关闭」，判据是同一张表在 150 s 的 `TS_center` 与 `X`。

**跑 2.9 M 格腿前先算 ckpt 预算**（每帧 ≈ 1.08 GB × 帧数），或者直接把 `checkpoint.interval` 拉到 `1e9`：
这条腿的 ckpt 对判决没贡献（本算例 `solid>=1` 格数为 0，壁漂移检查对它无意义）。

## §8.88 0.66 mm × 150 s 跑满：球心与转化率翻号，两格式在连续极限一致（2026-11-20）

§8.87 的 v2 腿（ckpt 关闭）跑满 150 s（60,000 步、9.88 MLups、`tmax 786.042`、`vmax 0.11945`、
`LBM finished.`），拿到判 OI-11 的终值。三腿全在**等深度采样**（`TS_surface` 0.1615 m、
`TF_surface` 0.1629 m），`X = 1 − wood_S/m0`，`m0 = 5.4055550136e-03`。

| 150 s | ax 1.0 mm | 3D 1.0 mm | 3D 0.66 mm | 3D(1.0)−ax | 3D(0.66)−ax |
|---|---|---|---|---|---|
| `TS_surface` [K] | 610.321 | 627.439 | 599.485 | +17.118 | **−10.836** |
| `TF_surface` [K] | 622.881 | 634.683 | 619.770 | +11.803 | −3.111 |
| `TS_center` [K] | 452.423 | 461.900 | 445.949 | +9.476 | **−6.474** |
| `TF_center` [K] | 453.685 | 463.231 | 447.126 | +9.546 | −6.559 |
| `X` [%] | 4.5716 | 8.6914 | 3.6405 | +4.120 pp | **−0.931 pp** |

**判决（OI-11 关闭）**：符号在 150 s 同样翻转（球心 +9.48 → −6.47 K、`X` +4.12 → −0.93 pp），
与 124 s 中间读数（+6.81 / −5.34 K、+1.62 / −0.33 pp）同向且单调。三条量的零交点都落在
**dx ≈ 0.72…0.80 mm**（`TS_center` 0.798、`X` 0.723、`TS_surface` 0.792，按 1.0 / 0.66 两点线性内插）
⇒ 干净的 O(`dx`) 行为，说明**两格式收敛到同一条连续极限**，1 mm 上的 +9.5 K / +4.1 pp 是 3D 离散化误差。
OI-11 列的三个格式候选（气侧 `fluidCapacityVolumetric` + `capacityDensity: physical`、ax 面通量
`h = 2k_g/dx`、标量输运算子）**全部不需要动**，已按 C-06 关闭。

**仍然成立的两条限制**：

1. 表面温度在任何单一网格上都不可判（1.0 → 0.66 mm 变 27.95 K，约 +82 K/mm；§8.86 的 30 s 是 +96 K/mm），
   判据只能用球心 / 等深度 / 转化率 / 物种积分（L18）。
2. ax 侧无法对齐加密（1.0 → 0.5 mm 直接 NaN），所以「两格式在 ≤ 0.5 mm 同网格复跑」这条 L18 退役条件
   目前无法满足；本条只能证明 3D 侧的差随 `dx` 线性消失。

**复现**：`python scripts/experiments/tube_vs_ax_30s.py --t 150 --ax-dir runs/_axprobe/T783_ax150_eqdepth
--box-dir runs/park6_six/T783_3d150 --tube-dir runs/_tube/_fw150_b1` 给 3D 两腿与 ax 的同刻表；
0.66 mm 腿读 `runs/_mesh_open/T783_3d150_dx0p66_v2/T783/*.csv`（v1 目录 `..._dx0p66` 的 CSV 只到 124 s）。

## §8.89 Chapman–Enskog 展开：D3Q7 标量格式恢复出什么方程、系数对不对（2026-11-21）

「3D 能不能算热解」有两层：物理/实现层（B1–B7 已收口，§8.84–§8.88 给出网格括号）与**离散层**——
代码里那套 D3Q7 到底恢复成什么偏微分方程、扩散系数是不是 `(τ−½)/4`、源项进得对不对。这一节把后者
按代码实际公式做 CE 展开，并用 `scripts/experiments/ce_d3q7_scalar_check.py` 数值复核。

### 一、代码里用的是哪几个式子（行号绑 2026-11-21 的 HEAD）

| 角色 | 位置 | 式子 |
|---|---|---|
| 权重/速度 | `src/LBM/LBM3D/_initialize.py:513-522` | `w7 = (1/4, 1/8×6)`、`e7 = {0, ±x, ±y, ±z}` |
| 平衡态 | `src/LBM/common/_eq.py:48-55 equilibrium_cs4` | `w_q S (1 + 4 e·u + 8 (e·u)² − 2 u²)`，`cs² = 1/4` |
| 松弛时间 | `src/LBM/LBM3D/_scalarField.py:120-122` | `τ = 4 D_lu + 1/2` ⇒ `D_lu = (τ−½)/4` |
| 碰撞 + 源 | `src/LBM/LBM3D/_evolution.py:1350-1363` / `:1406-1427` | `g* = g − ω(g − geq) + geq(dS, u)`，`ω = 1/τ`（上限 1.8） |
| 宏观恢复 | `src/LBM/LBM3D/_evolution.py:1906-1918` | `S = Σ_q g_q`（**流送之后**的零阶矩） |
| 固相 TS | `src/LBM/LBM3D/_thermal.py:69-71` | `geq7 = w_k T`（零速度 ⇒ 纯扩散） |

三个矩恒等式（脚本自查）：`Σ w_q = 1`、`Σ w_q e_q = 0`、`Σ w_q e_{q,a} e_{q,b} = cs² δ_{ab}`，
`cs² = 1/4` —— 正是展开需要的那一组。

### 二、展开（格子单位 `dt = dx = 1`，`ε` 为 Knudsen 小量）

一阶（取零阶矩；源项零阶矩 `Σ w_q dS = dS`、一阶矩 `Σ e_q geq(dS,u) = dS·u`）：

```
∂₁S + ∇₁·(S u) = R₁
```

二阶（`g¹ = −τ(∂₁ + e·∇₁)g⁰ + τ w R₁(1 + 4e·u)`，代入 `O(ε²)` 后取零阶矩）：

```
∂₂S + (½ − τ)[∂₁²S + 2 ∂₁∇·(S u) + cs² ∇²S] + (1/cs²) τ R₁ ∇·u = R₂
```

合并 ⇒ 恢复出**对流–扩散–反应方程**，扩散系数与代码一致：

```
∂_t S + ∇·(S u) = ∇·(D ∇S) + R + O(ε²),      D = cs²(τ − ½) = (τ − ½)/4   [格子单位]
D_phys = D_lu · dx²/dt
```

O(`dt`) 修正三项，逐项说清它们在这套求解器里是否可忽略：

1. `(τ−½) ∂_t[∇·(S u)]` —— 速度场缓变时可忽略；热解期主导项是注入（见第 3 条），整体是 `O(ε²)`。
2. `(τ−½) ∂_t R` —— 与源项「半步中心化」的 `(dt/2)∂_t R` 同阶（见下文相位）。
3. `−(τ/cs²) R ∇·u` —— **本求解器不恒零**：热解把质量源 `drho` 注入流动
   （`src/LBM/LBM3D/_evolution.py:1291-1324` 的 `f_coll += w·drho·(1+3eu+4.5eu²−1.5uv)` + `rho += drho`），
   于是 `∇·u ≈ S_mass/ρ ≠ 0`。但该项本身是源项的**二阶小量**（`R·R/ρ`），不是格式误差。

**源项进入的相位**：`g*` 在碰撞之后、流送之前注入 ⇒ 源在 `t` 与 `t+dt` 之间生效（半步中心），
所以台阶状源（点火）的偏差是 `O(dt)` 的半步相位，平滑源接近 `O(dt²)`；
与「从 `g = geq` 起步会有一到两步模板平滑瞬态」是同一件事的两个侧面。
这一点是**解析结论**：下面的数值腿只验证了守恒与扩散系数，没有单独做时间分辨实验。

### 三、数值验证（`python scripts/experiments/ce_d3q7_scalar_check.py`）

| 腿 | 读数 | 判决 |
|---|---|---|
| 三个矩 | `Σw=1.00000000000000000`、`Σwe=[0,0,0]`、`diag Σwee=[0.25,0.25,0.25]` | `cs²=1/4` ✓ |
| 扩散（24/32/48 格，余弦模态） | `D_meas/D_CE = 1.006827 / 1.003833 / 1.001701`（k=0.2618/0.1964/0.1309） | 对 k² 线性外推 ⇒ **0.999991**（slope 0.0997） |
| 源项（均匀场，50 步 `R=1e-4`） | `gained 5.00000000e-03` vs `R·steps 5.00000000e-03`，`rel 2.29e-12`、`std 0.00e+00` | 每步恰好 +dS，且**不制造梯度** |

`worst deviation 9.38e-06 (tol 2.0e-03)` ⇒ PASS。扩散腿的残余正比于 `k²`（≈`0.0997 k²`），
是标准离散色散项，与系数无关。

**两条脚本层踩坑（也是这条腿的活性证明）**：余弦模态在 **axis 0**，取剖面必须 `S.mean(axis=(1,2))`
（取错轴会把模态平均掉，读数恒 0）；从 `g = geq` 起步有一步模板平滑瞬态，单点比值恒偏 **+1.3 %**，
必须跳过热身 40 步再取衰减率（跳过前 1.0135 / 1.0157，跳过 1.0068 / 1.0038）。

### 四、ω 上限不是可以忽略的细节

3D BGK 把 `ω` 压到 `≤ 1.8`，等价于

```
D_lu ≥ (1/1.8 − 0.5)/4 = 0.013889    ⇔    D_phys ≥ 0.013889 · dx²/dt
```

⇒ **粗化网格**（`dx` 变大、`D_lu = D_phys·dt/dx²` 变小）才撞上限，加密方向安全。
park6 实测：物种 `diffusitivity.value = 8.92770945475e-05 m²/s` ⇒ `D_lu = 0.223`（`ω = 0.74`）；
气相热扩散（`thermalDiff: derived` + `conductivity: eucken`，`capacity: NASA7`，`capacityDensity: physical`）
给 `α ≈ 1e-4` ⇒ `D_lu ≈ 0.25`（`ω ≈ 0.8`）。撞线判据 `dx > sqrt(D_phys·dt/0.013889)`：
物种在上式下是 **4.0 mm** —— 正好是 `mesh/` 里最粗那条腿，它已在钳位边缘，读数只能当趋势。

### 五、这一节对「3D 能不能算热解」的判决

- **算符层**：恢复的方程与系数正确（`D=(τ−½)/4` 到 1e-5，源项守恒到 2e-12），没有隐藏的额外扩散或源项偏置；
- **耦合层**：气/固共用一套 `dS` 账簿（R32/R89），源项以「带当地速度的平衡态」注入 = 新生成气体携带当地动量，
  与 `drho` 注入同构；
- **可信度**：park6 这类「多孔颗粒 + 六反应 + 辐射」3D 腿，**单次跑完**的球心 / 等深度 / 转化率 / 物种积分可信
  （§8.84–§8.88 的网格括号 + 本节算符核验）；**表面温度**在任何单一网格仍不可判（L18）；**分段续跑不可信**（OI-12）。

## §8.90 验收判据落地：网格括号 C1–C4 与一条命令（2026-11-21）

§8.85–§8.88 把残差拆成「几何（已否证）+ 离散化（符号翻转）」之后，剩下的问题不是「还差多少 K」，
而是「**凭什么算过关**」。这一节把判据写成可执行的四条：

| ID | 判据 | 状态 |
|---|---|---|
| C1 | 1.0 mm 与 0.66 mm 的 `ΔTS_center`、`ΔX` 必须**反号** | PASS（+9.476 / −6.474 K；+4.120 / −0.931 pp） |
| C2 | 线性内插零交点 `dx0 ∈ (0.66, 1.0) mm` | PASS（`TS_center` 0.798 mm、`X` 0.723 mm） |
| C3 | `|ΔTS_center| ≤ 2.0 K @ dx = 0.8 mm` | PASS（+0.133 K = 容差的 7 %） |
| C4 | `|ΔX| ≤ 1.5 pp @ dx = 0.8 mm` | PASS（+0.649 pp = 容差的 43 %） |

容差不是圆整出来的：C3/C4 = 1 mm 实测偏差（9.476 K / 4.120 pp）的 1/4 与 1/3，而 0.66 mm 已反号到
−6.474 K / −0.931 pp ⇒ 该带**已证明可达成**。五个量的零交点：`TS_center` 0.7980、`TF_center` 0.7985、
`TS_surface` 0.7918、`TF_surface` 0.7309、`X` 0.7227 mm。

读数底账落在 `tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv`，
`check` 子命令只读它（不需要 `runs/`）：

```
# 一条命令：逐腿接缝检查 -> 抽数写底账 -> 判 C1-C4（任一步不过就不重写底账）
.venv\Scripts\python.exe scripts/experiments/lbm3d_acceptance.py finalize
# 只读判决（不碰 runs/）
.venv\Scripts\python.exe scripts/experiments/lbm3d_acceptance.py check
# 879 K 复核电池（腿清单与底账都由电池决定，不覆盖 783 K 底账）
.venv\Scripts\python.exe scripts/experiments/lbm3d_acceptance.py finalize --battery t879
```

判定逻辑本身有门：`tests/core/test_lbm3d_acceptance_criteria.py`（23 腿，1.3 s，快道）+ 
`tests/core/test_segmented_seam_check.py`（8 腿，0.5 s）——合成 CSV 钉住「通过 / 缺目标点 PENDING / 不反号 /
目标点出带 / 无 ax 参考」五种结局、`measure` 的两行表头往返、`finalize` 的接缝拒绝与起步瞬变容忍、
两条电池的注册一致性（腿清单与底账不得互相借用）、`m0` 基准守卫（表头被截断 / 换了颗粒必须 NO TEETH）、
以及**腿标签的 dx 与采样横幅的 dx 必须对上**（标签写 0.66 mm 而运行打印 1 mm、或横幅没有 `dx=` 都拒绝）；
并按 R62 做过变异（容差放大到 10 K、`flips` 恒真、`t879` 指向 783 K 底账、`--battery` 去掉 `choices`、
`HEAD_TOL_S` 放开、`M0_REL_TOL` 放开**与收紧到 1e-12**、`DX_REL_TOL` 放大到 1e9、横幅缺失分支改 `continue`）
都变红。

**现状（2026-11-21 21:56）：四条腿齐、C1–C4 全 PASS，`finalize` exit 0。**
> **口径修正（2026-11-21 夜，§8.94）**：C3/C4 的 ax 参考臂固定在 1.0 mm，所以它是**跨网格弦线**判据。
> ax 也跑 0.8 mm 之后，**同网格**上两格式差 **+17.471 K / +3.665 pp**（C5/C6，容差的 8.7 / 2.4 倍）⇒
> 本节表格里的「PASS」只在「3D 曲线在 0.8 mm 附近穿过 ax 的 1.0 mm 读数」这个意义上成立，**不是**「两格式一致」。

```
leg          dx [mm]  dTS_center  dTF_center  dTS_surf  dTF_surf   dX [pp]
3d:0.66mm      0.66      -6.474      -6.559   -10.836    -3.111    -0.931
3d:0.80mm      0.80      +0.133      +0.125    -1.124    +5.455    +0.649
3d:1.0mm       1.00      +9.476      +9.546   +17.118   +11.803    +4.120
C3 +0.133 K (7% of tolerance)   C4 +0.649 pp (43% of tolerance)   ACCEPTED
```

四条腿的守卫读数：`t` 极差 0.000 s、`dx` 标签与采样横幅逐位一致、`m0` 相对离散 8.6e-8、接缝
`--skip-head 9` 逐条 clean（每序列 151 行，dup=0 back=0 nan=0 spikes=0）。0.8 mm 腿是**分段**跑的
（1,633,500 格、热闸停了 8 次），它入表靠的是 §8.92 的两道守卫，不是「一次跑到底」。

**弦线在 `X` 上高估 1.8 倍**：预注册的 0.8 mm 期望值（1.0/0.66 两点内插）是 `+1.149 pp`，实测 `+0.649 pp`
——`ΔX(dx)` 是凸的；`ΔTS_center` 几乎共线（二次零交点 0.797 mm vs 弦线 0.798 mm），所以 C3 的弦线预期
可信、C4 的不可信。这正是下面「同网格枢轴」要量的东西；判据本身没放宽（按弦线 1.149 pp 也是容差的 77 %，
两条路径都 PASS）。审计 §5.4 记了完整对比。

报告文本由 `report` 子命令从同一判决器渲染（`acceptance_report_T783.md`），没有任何格子靠手抄。

**两条必须在读数旁一起读的边界**：表面温度在任何单一网格上都不可判（1.0 → 0.66 mm 变 27.95 K，
≈ +82 K/mm，`L18`）；分段腿的读数要过两道（§8.92 修好 restart 后仍要：`run_segmented.py` 驱动 +
`segmented_seam_check` clean，未分段腿只查 dup/back/NaN）。判据全文与取舍理由见
`docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md`。
**同网格枢轴（2026-11-21，预注册）**：C3/C4 的期望值来自 1.0/0.66 mm 的线性内插，而 ax 参考腿只有 1 mm
（ax 1.0 → 0.5 mm 直接 NaN）。为了让 ax 也站在 0.8 mm 上，新增
`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p80.yaml`
（= 等深度 150 s 配置只改 `name` / `DX: 0.0008` / 输出路径 / ckpt 关闭，`--check-config` PASSED），
输出 `runs/_axprobe/T783_ax150_eqdepth_dx0p80`。判读规则写在判据文档 §5.2：跑到 150 s 就报
`Δ = 3D(0.8) − ax(0.8)` 与内插预测比；NaN 则把 ax 的稳定阈值收窄到 (0.8, 1.0] mm（`L18` 的边界，
不是 3D 缺陷）。
**判据的时间稳定性（2026-11-21）**：C1–C4 钉在 t = 150 s，但「只在终点成立」等于单点巧合。
`scripts/experiments/acceptance_time_sweep.py` 把同一批腿在多个时刻的 `3D − ax` 打印成表
（`tests/docs/experiments/park6_3d_2026-11-01/acceptance_time_sweep.md`），0.8 mm 腿跑到 121 s 时：
翻号在 **t ≈ 60–75 s** 之间出现（50 s 时三条腿全是负的、−0.6…−1.1 K，粒子还冷），此后一直成立；
`dTS_center` 1.0 mm 是 +0.74/+3.70/+6.44 K @ 75/100/121 s，0.66 mm 是 −2.56/−4.04/−5.19 K，
0.8 mm 是 −1.06/−0.73/−0.32 K；`dX` @ 121 s 是 +1.41 / +0.19 / −0.28 pp。**翻号必须两端都越过噪声地板**
（0.05 K / 0.01 pp）才允许报，否则报 `floor` —— 不加这条，t = 50 s 的 `dX = −0.004/+0.001 pp` 会被印成
「翻号 yes」，等于把 C1 要证明的性质从舍入噪声里造出来。
**C2 的两点内插 vs 三点二次（2026-11-21，诊断项）**：C2 的零交点是用 1.0 mm 与 0.66 mm 两点连直线
算出来的，那是模型选择而不是测量。三条腿齐了以后 `check` 会多打一行 `quadratic crossing`：过三点的
二次拟合的根，与直线那个数并排（`shift` 是两者之差）。它**不参与判决**（C2 仍按注册的两点规则判），
只负责回答「三点里有没有一条腿明显偏离直线、把两点数字变得不可信」。
**时间收敛（2026-11-21，预注册）**：四条腿都用 `DT = 0.0025 s`，所以 C3/C4 的差值里混着一份参考腿自己的
时间离散误差。新增 `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dt0p00125.yaml`
（只改 `DT` 与输出路径，`--check-config` PASSED，`arch: cpu`，约 20 min）；判读规则见判据文档 §5.3：
`|dTS_center| ≤ 0.2 K` 且 `|dX| ≤ 0.15 pp`（各为容差的 10 %）才算参考腿时间收敛。

## §8.92 restart 不忠实的两个根因：BC profile 从不重建、`rhos_ref` 不进 checkpoint（2026-11-21）

本节回答 §8.90 留下的第二条边界（「分段续跑不可信」，`OI-12`）：**不是** checkpoint 写坏了，也**不是**
`import_checkpoint` 漏了字段，而是重启路径少跑了两段 Python 侧初始化。两处都已修，修完在多物种 + 辐射 +
多孔 + 热解的真实帧上**逐位**忠实。

### 症状与判据

0.8 mm 腿（`_tmp/T783_3d150_dx0p80c.yaml`，66×66×375 = 1,633,500 格）在本机 RTX 4060 Laptop 上满载
~18 min 就到热闸（`src/LBM/run/thermal_guard.py:29 gpu_block_c = 83.0`，无 config 键可改，R92）⇒ 150 s
必须分段。分段跑出来的 CSV：t=0…16 s 正常（305.00000101 → 305.00254026 K），**t=17 s 跳到 344.48450636 K**，
**t=18 s 起全 nan**。

判据不用 CSV（它只是下游症状）：从**同一帧**跑 A（一口气 N 步）与 B（N/2 + N/2 两段），逐场比 npz。

### 定位（每一步都留了读数）

| 步骤 | 读数 | 结论 |
|---|---|---|
| import 后 dump 71 键 vs 种子帧 | 0 处差异 | 导入本身逐位忠实 |
| `prepare_restart_fields()` 前后 dump | 0 处差异 | 晚放置的 `dS` 的 `place()` **不是**腐坏源（把它提前到 import 之前也一样） |
| 一步内两处 dump：`ab_step_fluid()` 之后 / `step_ab_bc_tail()` 之后 | stream 后 k=299 `f_0` 仍 0.333333、`rho` 1.0000007；bc 后 k=299 `f_0` = −2.5e-10、`rho` = −4.7e-08 | 腐坏发生在 **BC 尾核**里 |
| 逐格差异分布 | 只有 k=0 与 k=299 两个 z 面（其余 k=1…298 **完全相同**） | 进/出口两面 |

### 根因 1：`init_boundary()` 只在 `init_simulation()` 里跑过

`src/LBM/LBM3D/_initialize.py` 的 `init_boundary()`（`@ti.func`）把六个面的 `v_BC[face]` / `rho_BC[face]`
摊平进 `v_bc_profile[face]` / `rho_bc_profile[face]`；它的**唯一**调用点是 `_init_distribution_kernel`
末尾，而那个 kernel 只由 `init_kernel()` ← `init_simulation()` 启动。重启路径只跑 `init_python()`
⇒ 两个 profile 场保持初值 0。下游读的又正是它们：

- `src/LBM/LBM3D/_bchandler.py:239` `_nee_velocity_bc` 读 `v_bc_profile[face]`（**不是** `v_BC`）⇒ 入口速度 0；
- `:283` `_nee_density_bc` 读 `rho_bc_profile[face]` ⇒ 出口密度 0。

于是 `f = feq(0, ·) ≈ 0`、`rho` 被 `max(rho, tol)` 夹到 0、`|v|` 被 `VELOCITY_LIMIT` 钉在 0.3，一步之内
从两面吃进整个域。

**为什么 t=0 起跑的续跑是忠实的**（`runs/_rt/A` vs `B+B2`，202 键 rel 全 0）：那条路径 `init_simulation()`
跑过，profile 建过。这也解释了旧门 `tests/core/test_restart_continuity_3d.py` 为什么一直绿——它是闭盒
夹具（无 inlet/outlet）+ 12 步。

### 根因 2：`rhos_ref` 不在 checkpoint 里

`thermalPropertiesSolid.thermalDiff.type: derived` 时

```
D_s = conductivity / max(rhos_ref[i], tol) / capacity_m * dt / dx**2
```

`rhos_ref` 只由 `_seed_rhos_ref()` 在 `init_simulation()` 播种 ⇒ 重启后恒 0 ⇒ `D ≈ 2.8e7`、`tau ≈ 1.1e8`、
`ω ≈ 9e-9`，壳层固相导热被冻死。修 1 之后残余的 17 个差异键**全是固相标量**（`TS_S` 2.534e-04、
`TF_dS` 1.682e-04、`TS_g/G_1..6` ~1.19e-04），正是这个症状。

### 修法与读数

| 改动 | 文件 |
|---|---|
| `resume_python_init()` = `init_python()` + `refresh_boundary_profiles()`（后者是 `@ti.kernel`，体内调 `init_boundary`；`@ti.func` 不能从 Python scope 调） | `src/LBM/LBM3D/_initialize.py` |
| `_run_production` **与** `_run_verify` 的重启分支都改调 `resume_python_init()` | `src/LBM/run/runner.py` |
| `export_checkpoint` 写 `rhos_ref`；`import_checkpoint` 有键则恢复、无键则用当前 `rhos` 冻结并 `logger.warning` | `src/LBM/LBM3D/_io_output.py` |

逐位读数（全部是 150 s 判据配置的派生，只改 `name`/`endTime`/输出目录/ckpt interval）：

| 对比 | 修 1 后 | 修 2 后 |
|---|---|---|
| 种子 t=0.5 s 帧续 2 步 vs 直跑 202 步 | 204 键中 17 键不同（全是固相标量） | **204 键全 0 差异** |
| 种子 t=0.5 s 帧续 200 步 vs 直跑 400 步 | `TS_S` 1.557e-03、`TF_S` 9.703e-04、`v` 4.742e-05 | **204 键全 0 差异** |

### 门

- `tests/core/test_restart_continuity_3d.py` 新增 `test_restart_rebuilds_bc_profiles_and_rhos_ref`
  （slow 道，**1 passed / 733 s**，JIT 主导）：6×6×8 开盒夹具（face4 inlet `[0,0,0.02]`、face5 outlet_pressure
  `rho=1`）、`thermalDiff: derived`、固相只占 z 前半、`_seed_rhos_ref()`；straight 跑 10 步 export 再跑
  10 步，resumed 走 `prepare_restart_fields → import_checkpoint → resume_python_init` 再跑 10 步，
  逐场比对 TOL 2e-5，另有三条独立断言（`v_bc_profile[4]` z 分量 0.02、`rho_bc_profile[5]` 1.0、
  `rhos_ref` 和回到种子值）。
- 新 `tests/core/test_restart_wiring_3d.py`（默认道，**3 passed / 0.26 s**，AST 静态门）：`resume_python_init`
  必须同时调两件事、`_run_production` 与 `_run_verify` 都必须调它、export/import 必须带 `rhos_ref` 守卫。
  变异验证：把 `_run_production` 换回裸 `init_python()` ⇒ `1 failed`；删 `refresh_boundary_profiles()`
  ⇒ `1 failed`；复原 ⇒ `3 passed`。

### 对验收的影响

`OI-12` 的退役条件（「两段续跑与单跑逐位一致」）在 204 个数值场上已满足，但**本节的忠实只覆盖
checkpoint 写读到的状态**；`0.8 mm × 150 s` 的 C3/C4 仍需实测读数才算过关（§8.93）。

## §8.93 `rhos_ref` 跨格式收口 + 2D 标量分布从没进过 checkpoint（2026-11-21）

§8.92 修的是 3D。同一类缺口在 2D / ax 上完全一样；补运行时门时又挖出两个更早的缺陷。

### 为什么 2D / ax 同险

`src/LBM/run/runner.py:344-366 _load_initial` 在 `restart_path` 非空时**只**做
`prepare_restart_fields()` + `import_checkpoint()`，跳过 `load_initial_conditions`。
2D/ax 的 `rhos_ref` 同样只由配置路径播种（`src/LBM/common/_shared_io.py:1156` 的
`set_porous_solid`、`:1186` 的 `set_solid_density`、`src/LBM/LBM_ax/_io.py:179`）
⇒ 重启后回到 0 ⇒ `thermalDiff: derived` 的分母落 `tol` 地板，壳层导热被冻死。

### 改动

| 文件 | 改动 |
|---|---|
| `src/LBM/LBM2D/_io_output.py` | export 写 `rhos_ref`（`:141-142`，紧跟 `data["rhos"]`）；import 在 `_ckpt_load_poro` 之后恢复，无键则回退到 `self.rhos` + warning，**回退前再守一层 `getattr(self, "rhos", None)`**（2D 的 `rhos` 只在 isPoro 时存在，flow-only 档两个键都没有） |
| `src/LBM/LBM_ax/_io.py` | export `:2956-2957`；import `:3083-3091`（都在 `_ckpt_load_poro` 之后）；ax 恒有 `rhos` ⇒ 回退不需要额外守卫 |
| `src/LBM/LBM3D/_io_output.py` | 恢复块从 `_ckpt_load_flow` 之后**移到** `_ckpt_load_poro` 之后（`:310-328`）——否则 legacy 回退冻结的是还没恢复的 `rhos`（0） |

### 顺带挖出的两个更早缺陷（都不是本次改动引入）

1. **2D 标量分布从来没进过 checkpoint**：`export_checkpoint` 写的是稠密镜像 `scalar.g`
   （`(nx,ny,nz,5)`），而 2D 内核流的是 SOA `g_comp`/`G_comp`（每方向一个 `(nx,ny)` 场）；
   镜像只在质量分数 BC 那一小段里当快照用，两步之间**全是 0**。导入侧又优先读 `g_comp` 键
   ⇒ 直接 `ValueError: ti.field shape (4, 4) does not match the numpy array shape (4, 4, 1)`
   （`src/LBM/common/_shared_io.py:872`）。修法：export 优先归档 `g_comp`/`G_comp`；旧档的
   `(nx,ny,1)` 切片由新增的 `_ckpt_squeeze_legacy_scalar` 压掉尾随单轴（旧档值本来就是 0）。
2. **2D 无热档 init 崩**：`src/LBM/LBM2D/_initialize.py:65-89` 两处条件**无条件**读
   `self.TF.conductivity_model`，而 `TF` 只在 isThermal 时创建（引入提交 `48bb30d4`，2026-11-15）
   ⇒ `AttributeError: 'LBM2DSolver' object has no attribute 'TF'`，`tests/core/test_checkpoint_restart.py`
   里 7 条腿一直红。两个条件各加 `self.temperature and` 前置。

用 `git stash push -- src/LBM/LBM2D/_io_output.py src/LBM/LBM_ax/_io.py` 做过同树 A/B：那 7 条红
与本次改动无关。

### 门与读数

| 门 | 道 | 读数 |
|---|---|---|
| `tests/core/test_restart_rhos_ref_archive.py`（新，4 腿，纯 AST） | 默认 | **4 passed / 0.70 s**；含两条牙齿腿（换键名 ⇒ 红；合成模块验「必须在 `_ckpt_load_poro` 之后」） |
| `tests/core/test_restart_rhos_ref_runtime.py`（新，3 腿） | slow | **3 passed / 62.1 s**：2D 往返 + `g_comp` 逐方向复原 + 无键档回退到 `rhos`；2D 旧形状档仍可加载；ax 往返 |
| `test_checkpoint_restart.py` + `test_restart_rhos_ref_archive.py` + `test_restart_wiring_3d.py` | 默认 | **22 passed / 73.0 s**（修前同树 7 failed / 15 passed） |
| `test_2d_checkpoint_fingerprint.py` + `test_export_snapshot.py` + `test_sparse_silent_errors.py` + `test_solver_protocol.py` | 默认 | **21 passed / 87.3 s**（另修一条陈旧断言：`test_export_snapshot.py:192` 钉的是旧文案 `step-0`，现行文案是 `step 0 only`，见 `src/LBM/run/_vtk_cadence.py:47`） |

### 对验收的影响

C3/C4 仍要 `0.8 mm × 150 s` 的实测读数（判据见 §8.90）。本节只保证：**分段续跑在 2D/ax/3D
三格式上都不会因为「配置路径的场没被存档」而在接缝处变成另一个算例**。

---

## §8.94 同网格枢轴：C3/C4 是跨网格弦线，同网格差 +17.5 K（2026-11-21 夜）

§8.90 的 C3/C4 拿 3D 的 0.8 mm 腿去比 ax 的 **1.0 mm** 腿——比的是两条不同网格的曲线，靠两点内插
（弦线）预计 0.8 mm 上的「应有值」。§5.2 的预注册就是为了把这条内插假设去掉：让 ax 也站到 0.8 mm 上。

腿跑完了：`runs/_axprobe/T783_ax150_eqdepth_dx0p80`，60,000 步 / 12 min CPU / `tmax 784.002` /
`vmax 0.0759` / `LBM finished.`。同网格比较用新加的 `pivot` 子命令（`--dx` 必须与两侧采样横幅一致，
否则 NO TEETH 退 2）：

```
.venv\Scripts\python.exe scripts/experiments/lbm3d_acceptance.py pivot ^
  --ax-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80/T783 ^
  --td-dir runs/_mesh_open/T783_3d150_dx0p80c/T783 --dx 8.0e-4 --t 150 ^
  --out tests/docs/experiments/park6_3d_2026-11-01/acceptance_pivot_0p80mm.md
```

| 量 | ax 0.8 mm | 3D 0.8 mm | 3D − ax |
|---|---|---|---|
| `TS_center` | 435.086 | 452.557 | **+17.471 K** |
| `TF_center` | 436.186 | 453.810 | +17.623 K |
| `TS_surface` | 593.690 | 609.197 | +15.507 K |
| `TF_surface` | 615.759 | 628.336 | +12.577 K |
| `X` [%] | 1.5562 | 5.2211 | **+3.665 pp** |

| 判据 | 读数 | 容差 | 判决 |
|---|---|---|---|
| C5 同网格 `dTS_center` | +17.471 K（容差的 874 %） | 2.0 K | **FAIL** |
| C6 同网格 `dX` | +3.665 pp（容差的 244 %） | 1.5 pp | **FAIL** |

**判决**：C1/C2 不受影响（符号翻转、零交点 0.798 / 0.723 mm 仍成立），但 C3/C4 的 PASS 只说明「3D 曲线在
0.8 mm 附近穿过 ax 的 1.0 mm 读数」，**不是**「两格式在同网格上一致」。同网格上差 8.7 / 2.4 倍容差。
判据不放宽、容差不改，结论按口径分开写（审计 §5.5）。

### 为什么 1 mm 上的 +9.5 K 不是格式差

| dx [mm] | ax `TS_center` | 3D `TS_center` | 3D − ax |
|---|---|---|---|
| 1.0 | 452.423 | 461.900 | +9.476 |
| 0.8 | 435.086 | 452.557 | +17.471 |
| 0.66 | NaN（`L18`） | 445.949 | — |

ax 1.0 → 0.8 变化 **−17.34 K**，3D 1.0 → 0.8 → 0.66 是 **−9.34 / −6.61 K**。两点线性外推到 dx → 0 得
ax ≈ 366 K / 3D ≈ 415 K，而 1 mm 读数是 452 / 462 K ⇒ 两侧都远没进渐近区，1 mm 上的 +9.5 K 是两个
都很大、部分抵消的离散误差之差。**同网格差随加密变大**（9.48 → 17.47 K），两条曲线在 0.72–0.80 mm
交叉，交叉点两侧谁更热取决于站哪边——这就是 C3/C4 在 0.8 mm 「恰好通过」的真实机制。

同网格差随时间（0.8 mm，t = 50/75/100/125/150 s）：`TS_center` +0.213 / +3.065 / +7.916 / +13.102 /
+17.471 K；`X` +0.0000 / +0.0237 / +0.2464 / +1.2054 / +3.6648 pp ⇒ 单调张开，不是终点巧合。

### 网格敏感通道不是辐射（A/B）

两条 ax 腿关掉辐射（`radiation: false`，其余逐键相同）：

| ax 腿 | `TS_center` | `TF_center` | `TS_surface` | `TF_surface` | `X` [%] |
|---|---|---|---|---|---|
| 1.0 rad-on | 452.423 | 453.685 | 610.321 | 622.881 | 4.5716 |
| 0.8 rad-on | 435.086 | 436.186 | 593.690 | 615.759 | 1.5562 |
| 1.0 rad-off | 389.624 | 390.278 | 477.745 | 518.697 | 0.0098 |
| 0.8 rad-off | 371.233 | 371.724 | 447.970 | 498.193 | 0.0003 |

| 通道（1.0 → 0.8 mm） | `dTS_center` | `dTF_center` | `dTS_surface` | `dTF_surface` | `dX` [pp] |
|---|---|---|---|---|---|
| rad-on | −17.337 | −17.499 | −16.631 | −7.122 | −3.0154 |
| rad-off | **−18.391** | −18.555 | **−29.776** | −20.505 | −0.0095 |

关掉辐射后网格敏感度**不降反升**（球心 −18.4 vs −17.3 K）⇒ 敏感通道是**导热/换热**（壳层温度剖面），
不是辐射带沉积。辐射自身几乎与网格无关（同网格 on−off 的球心 +62.799 / +63.853 K，差 1.7 %），
但它决定点火：关辐射时 150 s 转化率只有 0.0003–0.0098 %，开辐射是 1.56–4.57 %。

### 门与工具

`pivot` 子命令（`scripts/experiments/lbm3d_acceptance.py`）复用 `_leg_row` 与 `_banner_dx`：`--dx` 与任一腿的
采样横幅相对差 > `DX_REL_TOL` 即 `NO TEETH` 退 2，两条腿的取样时刻也必须一致。门
`tests/core/test_lbm3d_acceptance_criteria.py` 加 4 条腿（同网格 FAIL 读数逐字钉住、容差内 PASS、横幅不符
退 2、缺腿退 2）⇒ **36 passed / 1.48 s**；变异（把横幅判据的 `DX_REL_TOL` 换成 `1.0e9`）使
`test_pivot_refuses_a_leg_on_another_mesh` 变红。产物 `acceptance_pivot_0p80mm.md` 由 `pivot --out` 生成，
没有手抄格子。

### 还没回答的

为什么 ax 的网格敏感度（−17.3 K/0.2 mm）比 3D（−9.3 K/0.2 mm）大约 1.9 倍、以及这份差在壳层里由哪一项
承载（导热 / 换热 / 反应热路由）。ax 0.66 mm 是 NaN（`L18`），所以两侧同网格的收敛序列目前只有两个点，
「收敛阶」测不了。审计 §7 按可判性排了下一步；§8.95 已把「壳层逐深度剖面」做完——差是深度均匀的，气固温差两侧相同。
---

## §8.95 同网格差落在「整颗颗粒都更热」上，不是壳层分辨率或气固换热（2026-11-21 夜）

§8.94 把同网格差量到 +17.471 K（`TS_center`），但没说它长什么样。审计 §7 的第 1 项要求「按同一离球心距离
比 `T_solid`、`T_gas`、`T_solid − T_gas` 的剖面」，据此脚本 `scripts/experiments/park6_shell_profile.py` 读两侧
t=150 s 的 checkpoint，按**到球心距离**分箱（两侧网格不同，只有这种切法可比）：

腿：ax `runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck`（本轮新跑，60,000 步 / 12 min CPU，ckpt 25 s 一帧）、
3D `runs/_mesh_open/T783_3d150_dx0p80c`（帧是 144 / 150 s，早期帧被磁盘巡边员删了）。

| 到球心 [mm] | n_ax | Ts_ax | Ts_3D | dTs | Tg_ax | Tg_3D | dTg | gap_ax | gap_3D |
|---|---|---|---|---|---|---|---|---|---|
| 0–1 | 3 | 413.03 | 428.49 | +15.46 | 414.00 | 429.60 | +15.60 | −0.97 | −1.10 |
| 1–2 | 6 | 415.59 | 430.89 | +15.30 | 416.57 | 432.00 | +15.42 | −0.99 | −1.11 |
| 2–3 | 13 | 419.28 | 435.72 | +16.43 | 420.29 | 436.85 | +16.56 | −1.00 | −1.13 |
| 3–4 | 17 | 426.45 | 443.06 | +16.61 | 427.49 | 444.21 | +16.73 | −1.04 | −1.15 |
| 4–5 | 23 | 435.93 | 452.74 | +16.81 | 437.01 | 453.93 | +16.92 | −1.08 | −1.18 |
| 5–6 | 26 | 447.16 | 464.31 | +17.15 | 448.28 | 465.51 | +17.23 | −1.12 | −1.20 |
| 6–7 | 33 | 459.30 | 477.86 | +18.56 | 460.45 | 479.07 | +18.61 | −1.15 | −1.21 |
| 7–8 | 35 | 474.38 | 493.44 | +19.06 | 475.56 | 494.61 | +19.05 | −1.18 | −1.17 |
| 8–9 | 45 | 491.84 | 510.40 | +18.55 | 493.02 | 511.43 | +18.41 | −1.18 | −1.03 |
| 9–10 | 43 | 510.56 | 528.36 | +17.80 | 511.60 | 528.99 | +17.39 | −1.04 | −0.64 |
| 10–11 | 50 | 526.73 | 547.43 | +20.70 | 527.33 | 547.06 | +19.72 | −0.60 | +0.38 |
| 11–12 | 55 | 546.76 | 567.35 | +20.59 | 545.97 | 564.88 | +18.90 | +0.79 | +2.47 |
| 12–13 | 67 | 560.74 | 582.28 | +21.54 | 563.39 | 581.07 | +17.68 | −2.65 | +1.21 |

两条读法（都不支持「壳层分辨率」这种解释）：

1. **差是深度均匀的**：连球心（0–1 mm，梯度 ≈ 0）都差 +15.46 K，越靠表面才缓慢涨到 +21.5 K。若是「壳层
   被气体夹住的程度不同」或「辐射带在 1.5 mm 内沉积的格数不同」，差应集中在表面、球心接近 0；实测球心已经
   是容差的 7.7 倍。⇒ **整颗颗粒在 3D 里都更热**，来源是进到固相的总热量（或分配它的那本账），不是边界层。
2. **气固温差几乎相同**：`gap = Ts − Tg` 在两侧都是 −1.0…−1.2 K（10–12 mm 处 3D 变正，+2.5 K，表面格），
   且逐深度差 ≤0.4 K。⇒ **换热通道不是差值的载体**（与 §8.94 的辐射 A/B 一致：关辐射后网格敏感度不降反升）。

顺带一个**工具陷阱**（`park6_channel_budget.py` 的账本守卫）：它用每腿的**第一帧**算 `V_solid` 与 `m_wood`，
而 3D 腿的早期帧已被磁盘巡边员删除 ⇒ 第一帧是 t=144 s，读到 `m_wood 5.1858e-03`（已烧掉 4 %）而 ax 是
5.4056e-03（t=0）⇒ 打印 `rel 2.8 % / 4.1 %` 的「账本不一致」，**那不是几何差，是缺帧**。同网格能量预算因此
暂时做不了（3D 侧没有 25 s 间隔的帧）；要做得重跑一条带 ckpt 的 3D 0.8 mm 腿（约 5 h）。

### 下一步（可判性排序，接审计 §7）

1. **进到固相的总热量**：把 `Q_rad` 与反应热沿时间积分，比两侧在 0–150 s 累加进固相的焦耳数。这一项不需要
   3D 的 25 s 帧——只需 t=0 与 t=150 s 两帧加一次窗口积分（ax 侧帧齐，3D 侧两帧够用起点/终点），但要把
   「固相体积」用同一本账（含 3D 体素化 vs ax 环体积的 2.8 % 几何差），否则差值与几何差混在一起。
2. **同一本账下的能量比对**：用 `Σ cp_s·rhos·(Ts−305)·V` 而不是温度比，消除「温度高但体积少」的歧义
   （0.8 mm 上 3D 的 `V_solid` 比 ax 小 2.8 %，而 `Ts` 高 3.3 %，两者相乘几乎抵消 ⇒ 这条线索值得先查）。
3. 壳层分辨率（本章第 1 项已排除）不再优先。

---

## §8.96 绝对存能账：1 mm 上两格式吸的热一样多（差 0.16 %），点温度差来自「分给更少的固相」

§8.95 把差落到「进到固相的总热量 / 分配它的那本账」之后，审计 §7 第 2 项要求用同一本账比**绝对存能**。
`park6_channel_budget.py` 新增 `--abs`：它只要**一帧**（窗口预算要相邻两帧，3D 0.8 mm 腿的早期帧已被
磁盘巡边员删掉），算

```
E = sum cp_s * rhos * (Ts - 305) * V        # 固相显焓（同一约定下的相对焦耳）
C_tot = sum cp_s * rhos * V                 # 固相总热容
Ts_bar = C_tot 加权的平均温度
```

`cp_s` 由各固体物种的 `S` 分数加权（`CP_SOLID`：wood 1800 / intermediate 1054 / char 1054 / moisture 1800），
`rhos` 是 checkpoint 里的 `Σ is_solid S`（**不是密度**）、`V` 是逐格体积（3D `dx³`、ax `2πr·dx²`）。所以 `E` 的
绝对值不是物理焦耳，**只读两腿的比值**。

### 1 mm（两侧都有完整 25 s 帧，`runs/park6_six/T783_{3d,ax}150`）

| t [s] | E_3D [J] | E_ax [J] | E 3D/ax | Ts_bar_3D | Ts_bar_ax |
|---|---|---|---|---|---|
| 25 | 613.86 | 565.74 | 1.085 | 368.09 | 363.14 |
| 50 | 1181.60 | 1088.42 | 1.086 | 426.44 | 416.86 |
| 75 | 1667.45 | 1546.49 | 1.078 | 476.46 | 463.97 |
| 100 | 2069.13 | 1943.28 | 1.065 | 518.79 | 505.10 |
| 125 | 2349.74 | 2261.28 | 1.039 | 552.68 | 539.92 |
| 150 | 2461.34 | 2457.51 | **1.0016** | 577.82 | 567.37 |

两条读法：

1. **终点能量几乎相同**（0.16 %），但**点温度差 +9.48 K**（§8.90 的 `TS_center`）——因为 3D 的固相热容账更小：
   `C_tot` 9.0219 对 9.3666（**−3.6 %**），`V_solid` 4.825e-06 对 4.986e-06（−3.2 %，两侧 t=0 都是 5.148e-06，
   差是反应烧掉的那部分：3D 的 `X` 是 8.69 %、ax 是 4.57 %）。同样的热量分给更少的固相 ⇒ 平均温度高 1.8 %
   （+10.4 K），而 `E` 不变。⇒ **1 mm 上 C3 的 +9.48 K 主要是「分配」不是「多吸热」**。
2. **早期 3D 吸得更快**（t=25 差 +8.5 %，之后单调收窄到 +0.16 %）⇒ 分歧发生在化学还没起来的时候（t=25 的 `X`
   还在 1e-4 量级），指向辐射/换热这类外源通道的**早期速率**，不是反应热。

### 0.8 mm（`--abs`，3D 只有 144/150 s 两帧，`ax` 七帧齐）

| 量 | 3D | ax | 3D/ax |
|---|---|---|---|
| `V_solid` [m³] | 4.960353e-06 | 5.097533e-06 | 0.9731 |
| `C_tot` | 9.311625 | 9.611228 | 0.9688 |
| `E` [J] | 2.452049e+03 | 2.319546e+03 | **1.0571** |
| `E/m0` [J/kg] | 4.536164e+05 | 4.291041e+05 | 1.0571 |
| `Ts_bar` [K] | 568.332 | 546.337 | 1.0403 |

⇒ 与 1 mm 相反：0.8 mm 上 3D **多存 5.7 % 的热**，热容账只小 3.1 %，所以平均温度高 4.0 %（+22.0 K）。
把两个网格连起来看更有意思：

| 腿 | E @1.0 mm | E @0.8 mm | 1.0 → 0.8 |
|---|---|---|---|
| 3D | 2461.34 | 2452.05 | **−0.4 %** |
| ax | 2457.51 | 2319.55 | **−5.6 %** |

**3D 的存能与网格几乎无关，ax 的存能随加密掉 5.6 %**。ax 0.8 mm 比它自己的 1 mm 少吸 5.6 % 的热，却只多
反应了一点点（`X` 1.56 % 对 4.57 %，反而更少）⇒ 少吸的那份热不是被反应吃掉的。这让 §5.5 的「ax 敏感度约是
3D 的两倍」有了一个可查的载体：**ax 的外源通道（辐射带沉积 / 气固交换）在 0.8 mm 上少送热**，而不是化学。

⚠️ 读这张表的前提：两腿的 `E` 只用各自 `dx` 算体积，`V_solid` 的差（0.9676）里含体素化 vs 环体积的几何差，
所以 5.7 % 是「能量差 + 几何簿记差」的合成；把它拆开需要同一本账（`R88` 类工作）。

### 这条读法对判据的影响

C3/C5 比的是**点温度**，而点温度同时受「吸了多少热」和「这些热分给多少固相」影响。1 mm 上后者是主项
（`E` 差 0.16 %，`C_tot` 差 3.6 %），0.8 mm 上前者是主项（`E` 差 5.7 %）。⇒ 判据不该只报温差，`--abs` 的
`E`、`C_tot`、`Ts_bar` 应当和温度一起报；下一步是把「外源通道在 ax 0.8 mm 少送热」定位到具体项（辐射面积簿记 /
气固交换门 `0 < solid < 1`）；§8.97 已把这项定位到「气相场的数值扩散」，不是源项。
---

## §8.97 网格敏感度是「整颗颗粒（气相+固相）一起偏移」，ax 约是 3D 的两倍

§5.5 说「ax 的网格敏感度约是 3D 的 1.9 倍」，但没说它长什么样。用 §8.95 的剖面工具把**同一格式的两个网格**
摆在一起（按到球心距离分箱，t=150 s）：

### ax 1.0 → 0.8 mm（`runs/_axprobe/T783_ax150_eqdepth` vs `..._dx0p80_ck`）

| r [mm] | Ts_1.0 | Ts_0.8 | dTs | Tg_1.0 | Tg_0.8 | dTg | gap_1.0 | gap_0.8 |
|---|---|---|---|---|---|---|---|---|
| 0–1 | 428.33 | 413.03 | −15.29 | 429.44 | 414.00 | −15.44 | −1.11 | −0.97 |
| 3–4 | 443.85 | 426.45 | −17.40 | 445.03 | 427.49 | −17.54 | −1.18 | −1.04 |
| 6–7 | 477.85 | 459.30 | −18.55 | 479.09 | 460.45 | −18.64 | −1.25 | −1.15 |
| 9–10 | 528.49 | 510.56 | −17.94 | 529.30 | 511.60 | −17.70 | −0.80 | −1.04 |
| 12–13 | 577.19 | 560.74 | −16.45 | 576.80 | 563.39 | −13.41 | +0.39 | −2.65 |

### 3D 1.0 → 0.8 mm（`runs/park6_six/T783_3d150` vs `runs/_mesh_open/T783_3d150_dx0p80c`）

| r [mm] | Ts_1.0 | Ts_0.8 | dTs | Tg_1.0 | Tg_0.8 | dTg | gap_1.0 | gap_0.8 |
|---|---|---|---|---|---|---|---|---|
| 0–1 | 436.63 | 428.49 | −8.13 | 437.81 | 429.60 | −8.21 | −1.18 | −1.10 |
| 3–4 | 451.91 | 443.06 | −8.85 | 453.14 | 444.21 | −8.92 | −1.23 | −1.15 |
| 6–7 | 487.41 | 477.86 | −9.55 | 488.65 | 479.07 | −9.58 | −1.24 | −1.21 |
| 9–10 | 537.44 | 528.36 | −9.08 | 537.77 | 528.99 | −8.77 | −0.32 | −0.64 |
| 12–13 | 591.85 | 582.28 | −9.57 | 587.89 | 581.07 | −6.82 | +3.96 | +1.21 |

**两条读法**：

1. **两条格式的「加密冷却」都是深度均匀的**（ax −15…−20 K、3D −8…−9.6 K，连球心都一样），而且**气相跟着固相一起降**
   （`gap` 在加密前后都还是 −1.0…−1.2 K）⇒ 位移的载体是**气相温度场**，不是固相导热、不是辐射面积簿记（§5.6 的
   `Σ rad·V` 两侧都恰好 ∝ 1/dx，1.0 → 0.8 变 1.25 倍，但那是两个格式**相同**的簿记，且关辐射后敏感度反而更大）。
   物理解释：入口是 783 K 的炉气，颗粒是可渗透的（`solid ≤ 0.6`），粗网格把热气体**数值扩散**进颗粒内部；加密后
   这种伪混合减弱，整颗颗粒（连同孔隙里的气）一起变冷。
2. **量级差 2 倍**：ax 掉 −15…−20 K，3D 掉 −8…−9.6 K。1 mm 上两侧只差 +9.48 K、0.8 mm 上差 +17.47 K，就是
   「3D 掉 8、ax 掉 17」的直接结果 ⇒ §8.94 的 C5/C6 差值是**两个格式数值扩散量级不同**，不是化学或辐射。


---

⚠️ 这条读法给出**一个新的、可判的问题**：scalar 输运的数值扩散在两格式上差 2 倍（ax 的标量对流算子更弥散）。
这才是「谁对」的真问题——两侧都在降温，3D 的斜率小一半，谁更接近连续极限要靠第三条网格点；3D 侧有 0.66 mm
（445.95 K，斜率与 1.0→0.8 同族），ax 侧 0.66 mm 是 NaN（`L18`），所以目前只能读出「ax 更弥散」，读不出「谁对」。

复现（`park6_shell_profile.py` 本轮新增 `--also-dir/--also-dx/--also-format`，把同格式的第二个网格摆在基线旁边）：

```
python scripts/experiments/park6_shell_profile.py --ax-dir runs/_axprobe/T783_ax150_eqdepth/ckpt --dx 1e-3 \
  --also-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt --also-dx 8e-4 --also-format ax --also-label 0p8
python scripts/experiments/park6_shell_profile.py --td-dir runs/park6_six/T783_3d150/ckpt \
  --ax-dir runs/_axprobe/T783_ax150_eqdepth/ckpt --dx 1e-3 \
  --also-dir runs/_mesh_open/T783_3d150_dx0p80c/ckpt --also-dx 8e-4 --also-format 3d --also-label 0p8
```

## §8.98 ax 参考腿的时间误差：DT 减半给 +0.300 K / +0.0772 pp（越过 0.2 K 预注册）

审计 §5.3 预注册了「ax 自己的 DT 误差」这条腿（`configs/park6_ax_dar1e7_2026-11-02/
T783_park6_dar1e7_probe150s_eqdepth_dt0p00125.yaml`，`DT: 0.00125`、120,000 步、CPU 约 20 min、输出
`runs/_axprobe/T783_ax150_eqdepth_dt0p00125`）。t=150 s 读数：

| 腿 | `TS_center` | `TS_surface` | `TF_surface` | `X` [%] |
|---|---|---|---|---|
| DT = 0.0025 | 452.423 | 610.321 | 622.881 | 4.5716 |
| DT = 0.00125 | 452.723 | 611.201 | 623.586 | 4.6488 |
| 差（DT/2 − DT） | **+0.300 K** | +0.880 K | +0.706 K | **+0.0772 pp** |

**判决**：`X` 通过预注册（0.0772 ≤ 0.15 pp），`TS_center` **越过 0.2 K**（0.300 K = 限的 150 %）⇒ 按 §5.3 的规则 3，
读数必须标「含未分辨的时间误差」。量级上 0.300 K 只占 C5 容差（2.0 K）的 15 %、占同网格差（+17.471 K）的 1.7 %，
**不影响 C5/C6 的 FAIL 判决**；但两件事要记住：① 表面列对 DT 更敏感（+0.88 K，是球心的 2.9 倍），
② 2.0 K 的容差其实已经贴着「参考腿自己的时间离散误差」，不是富余的尺子。

⚠️ 这条只覆盖 ax 侧；3D 侧仍在 `DT = 0.0025`（DT/2 要 2 倍机时，本次没跑）。所以现在的口径是「ax 的时间误差
已量到 0.3 K」，不是「双侧时间收敛」。

## §8.99 无对流 A/B：网格敏感度不是对流带进来的（2026-11-21 夜）

§8.97 把网格敏感度的载体定在「气相温度场」，最自然的怀疑是**强制穿流**：入口 0.01 m/s 把 783 K 炉气灌进
可渗透颗粒，粗网格把它抹进内部。本节把这个怀疑做成 A/B：同一份 ax 配置，只把 `down`/`up` 两个边界的
flow 从 `inlet`/`outlet_pressure` 改成 `wall`（其余逐键不变，辐射两臂都开），跑满 150 s。

配置：`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_noflow.yaml`（1.0 mm）、
`..._eqdepth_dx0p80_noflow.yaml`（0.8 mm）；输出 `runs/_axprobe/T783_ax150_eqdepth_noflow/`、
`runs/_axprobe/T783_ax150_eqdepth_dx0p80_noflow/`。

| ax，150 s，辐射开 | TS_center | TF_center | TS_surface | TF_surface | X [%] |
|---|---|---|---|---|---|
| 1.0 mm，有穿流 | 452.423 | 453.685 | 610.321 | 622.881 | 4.5716 |
| 1.0 mm，无穿流 | **451.636** | **452.764** | **621.795** | **639.192** | **4.1789** |
| 0.8 mm，有穿流 | 435.086 | 436.186 | 593.690 | 615.759 | 1.5562 |
| 0.8 mm，无穿流 | **433.727** | **434.804** | **606.717** | **633.174** | **1.3139** |

网格敏感度（1.0 → 0.8 mm）：

| 量 | 有穿流 | 无穿流 | 无/有 |
|---|---|---|---|
| `TS_center` | −17.337 K | **−17.909 K** | 103 % |
| `TF_center` | −17.499 K | −17.960 K | 103 % |
| `TS_surface` | −16.631 K | −15.078 K | 91 % |
| `TF_surface` | −7.122 K | −6.018 K | 84 % |
| `X` | −3.0154 pp | **−2.8650 pp** | 95 % |

读数含义：

1. **穿流本身只值 ~1 K**：1.0 mm 上关掉它，`TS_center` −0.79 K、`TF_center` −0.92 K、`X` −0.39 pp；
   0.8 mm 上 −1.36 K / −1.38 K / −0.24 pp。
2. **网格敏感度几乎不动**（球心 103 %、`X` 95 %）⇒ §8.97 的「气相场」不是靠**对流**平移的，
   载体落在**导热/换热**这条路上（783 K 壁 → 气相的导热边界层 + 气固交换），下一步该查的是
   ax 的气相导热算子在 1 mm 上比 3D 多抹了多少。
   已排除的岔路：ax 启动横幅「radial-FV substep coverage not armed（m stays 1）」不是原因——按本案例
   的物性手算 `d_lu = α·dt/dx² ≈ 1.9e-4`（600 K）/ 3.7e-4（1000 K），离 0.25 的 CFL 窗两个量级；
   该横幅只因 `thermalDiff: derived` 时宿主读不出 κ/cp 而发，属**误报**（见 devlog e-2026-11-21-25）。
3. 无穿流腿里球内仍有残余流动（`mean |v|` 1.893e-03，来自热解气注入），有穿流腿是 6.018e-03
   （1.0 mm）/ 4.143e-03（0.8 mm）⇒ 「无对流」指**没有强制穿流**，不是速度严格为零。
4. 表面温度两臂差得比球心多（0.8 mm 上 −13.0 K）：冷进气把壳层表面吹凉，这层差异只影响表面读数，
   而表面在 1 mm 上本来就不可判（L18）。

事故与恢复（同一节记，避免再犯）：这两条 no-flow 配置的**第一版沿用了父本的输出路径**，
运行时把参考腿 `runs/_axprobe/T783_ax150_eqdepth{,_dx0p80}` 的采样 CSV 与 ckpt 覆盖掉了。
读数本身没丢（底账 `tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv`、
`acceptance_pivot_0p80mm.md`、§8.94–§8.98 都记着），两条参考腿已按原配置原样重跑以恢复原始场；
配置里的输出路径已改成各自的 `..._noflow` 目录（单旋钮性不变：只多改了 4 个路径键）。

复现：

```
python src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_noflow.yaml
python src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p80_noflow.yaml
```

## §8.100 收敛阶测不出来：0.8 mm 是交叉，不是收敛（2026-11-22）

§8.88 把「1.0 mm +9.48 K → 0.66 mm −6.47 K、零交点 0.72…0.80 mm」读成「两格式收敛到同一条连续极限」。这条读法要撤回：
`scripts/experiments/park6_dx_convergence.py`（新入库，门 `tests/core/test_park6_dx_convergence.py` 11 条）把斜率与阶算出来，
五个 series 在同一批网格上给出 p = **0.95 / 2.31 / 0.94 / 0.05 / 3.05** —— 1.5 倍的窗口测不出阶。

3D（1.0 / 0.8 / 0.66 mm，t=150 s）：

| series | 0.66 | 0.80 | 1.00 | 斜率 (per mm) | p |
|---|---|---|---|---|---|
| `TS_center` | 445.949 | 452.557 | 461.900 | −47.197 / −46.715 | 0.951 |
| `TS_surface` | 599.485 | 609.197 | 627.439 | −69.370 / −91.211 | 2.307 |
| `TF_center` | 447.126 | 453.810 | 463.231 | −47.743 / −47.105 | 0.936 |
| `TF_surface` | 619.770 | 628.336 | 634.683 | −61.186 / −31.737 | 0.050 |
| `X` [%] | 3.640 | 5.221 | 8.691 | −11.290 / −17.352 | 3.047 |

ax（1.0 / 0.8 mm，两点定不了阶，极限按固定阶括起来）：

| series | 0.80 | 1.00 | 斜率 (per mm) | 极限 p=1 | 极限 p=2 |
|---|---|---|---|---|---|
| `TS_center` | 435.086 | 452.423 | −86.686 | 365.737 | 404.264 |
| `TS_surface` | 593.690 | 610.321 | −83.154 | 527.167 | 564.124 |
| `TF_center` | 436.186 | 453.685 | −87.493 | 366.192 | 405.078 |
| `TF_surface` | 615.759 | 622.881 | −35.610 | 587.271 | 603.097 |
| `X` [%] | 1.556 | 4.572 | −15.077 | −10.505 | −3.804 |

读法：

1. 只有 `TS_center` / `TF_center` 的两个相邻区间斜率几乎不变（−47.2 与 −46.7、−47.7 与 −47.1）⇒ 这两条**局部**可当一阶；
   `TS_surface`（−69.4→−91.2）与 `X`（−11.3→−17.4）的斜率在变 ⇒ 三点不对应任何单一误差项。
2. **同阶假设下两条极限不相交**：`TS_center` 3D [415.0, 434.1] K、ax [365.7, 404.3] K，3D 高 **30…49 K**；`TF_center` 同形。
   两个区间都不窄，缺口比区间本身还宽 ⇒「同一阶下汇合」不成立。
3. `X` 的外推给出**负转化率**（ax −10.5 / −3.8 pp，3D −6.5 / −0.4 pp）⇒ 外推在本窗口对 X 明确不可信，X 的极限不作结论。
4. 极限对阶的假设极敏感（ax `TS_center` 从 p=1 到 p=2 位移 38.5 K）⇒ 上表只能当**括号**，不是极限值。

⇒ **C1/C2 仍是测量结论**（符号翻转、交点位置都在 0.72…0.80 mm），**C3/C4 的 PASS 只表示两个离散误差在 0.8 mm 上抵消**，
不是两侧算得一样。要判「谁更接近连续极限」，需要第三条两侧都可信的网格点（ax 0.66 mm 是 NaN，L18）、更宽的窗口（0.5 mm 起），
或换不依赖 dx 的判据（惰性纯导热 `D_eff`，§8.99 的下一步）。审计 §5.9。

复现：

```
python scripts/experiments/park6_dx_convergence.py --leg td0.66=runs/_mesh_open/T783_3d150_dx0p66_v2@0.66 \
    --leg td0.80=runs/_mesh_open/T783_3d150_dx0p80c@0.8 --leg td1.0=runs/park6_six/T783_3d150@1.0 --extrapolate
python scripts/experiments/park6_dx_convergence.py --leg ax0.80=runs/_axprobe/T783_ax150_eqdepth_dx0p80@0.8 \
    --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth@1.0 --order 1 --extrapolate
```

### §8.100.1 ax 第三点（0.9 mm）：序列非单调（2026-11-22）

补跑 `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p90.yaml`（60,000 步 / CPU 约 13 min，
`vmax 0.0886`、`tmax 783.37 K`、无 NaN）：

| dx [mm] | NR×NZ | 域半径 [mm] | 壁距 [mm] | `TS_center` | `TF_center` | `TS_surface` | `TF_surface` | `X` [%] |
|---|---|---|---|---|---|---|---|---|
| 1.00 | 27×300 | 26.50 | 13.80 | 452.423 | 453.685 | 610.321 | 622.881 | 4.5716 |
| 0.90 | 30×333 | 26.55 | 13.85 | **455.787** | **457.048** | 594.344 | 617.681 | **5.9185** |
| 0.80 | 34×375 | 26.80 | 14.10 | 435.086 | 436.186 | 593.690 | 615.759 | 1.5562 |

- **非单调**：0.9 mm 比 1.0 mm 高 3.36 K、比 0.8 mm 高 20.70 K；`X` 中间凸起。三点阶拟合出 p = 6.000（撞搜索上限）⇒ 脚本
  拒绝报极限。
- **案例随网格重贴**：域半径 =(NR−0.5)·dx ⇒ 壁距 13.80 / 13.85 / 14.10 mm（1.0→0.8 **+2.2 %**）；z 长 300.00 / 299.70 / 300.00 mm。
  3D 盒子同理（66×0.8 = 52.8 mm 对 53 mm）。
- **固相簿记不是来源**：ax 三条腿 `V_solid` 都是 5.148148e-06 m³（逐位相同，解析积分 + 环体积权重）；3D 在 t=0 帧上 1.0 与
  0.66 mm 也是 5.148148e-06（0.8 mm 腿首个现存帧是 t=144 s，不可比几何）。⇒ 非单调在气侧（壁距重贴 + 气相算子）。

⇒ 1.5 倍窗口 + 案例重贴 + 非单调三者同时在场时**阶不可测**，0.8 mm 的交叉是两条各自不单调的曲线碰巧相交。要测阶，先把几何
在网格间钉死（同一域、或壁面钉到解析位置），再谈收敛。
### §8.101 气相导热算子：同网格同精度，格式差不在这里（2026-11-22）

§8.99 判「载体是导热不是对流」之后，审计 §7 第 4 项要的是**算子本身**的比较：同一网格、同一初值、
同一 `D_lu`，两个格式的有效扩散各是多少。

探针 `scripts/experiments/scalar_conduction_deff.py`：横向均匀的高斯温度包（σ = 4 格）在一维上扩散，
`sigma^2(t) = sigma^2(0) + 2 D_eff t`（格点单位 `dx = dt = 1`），最小二乘解 `D_eff`；三个 mode：
`planar`（沿 z）、`ring`（r 向环带，曲面二维）、`diag`（斜向一维）。每腿一个进程（R60）。
对照组是独立的 **numpy D3Q7**（`w = [1/4, 1/8×6]`、镜像边界、同一初值、同一矩估计）。

| 场 | `dl` | 3D | ax | 精确格点控制 |
|---|---|---|---|---|
| 平坦（沿 z） | 0.1 | **1.0039** | **1.0069** | 1.0038 |
| 平坦（沿 z） | 0.3 | 0.9803 | 0.9875 | 0.9746 |
| 径向环带 σ = 4 | 0.1 | 0.8470 | 1.0895 | 0.8303 |
| 径向环带 σ = 4 | 0.3 | 0.7616 | 0.9148 | 0.7603 |

读法：

1. **平坦场**：3D 与 ax 互差 **0.4 %**，两者与控制组差 ≤ 1 % ⇒ 算子没有精度差。
2. **曲面场**：3D 与控制组差 2.0 % / 0.2 %；ax 高 12–20 %，但 ax 的矩按 r 行**等权**，前一轮偏差研究
   已量过等权高估约 10 %（同真值 0.962 等权读 1.056）⇒ 修正后只剩 2–9 %，方向是「ax 径向抹得略多」。
3. 方向与 park6 观测相反：径向抹得多 ⇒ 壁热更早进颗粒 ⇒ ax 应更热，但同网格 ax 更冷（§8.94：0.8 mm 处
   −17.471 K）⇒ **导热算子解释不了 park6 的格式差**。剩下的候选只有壁–气耦合的入热与入流气的热状态。

**播种是硬前提（R25）**：写在 `init_simulation()` 之后的 `TF.S` / `TF_S` 不进入输运场——未播种时均匀
400 K 浴一步变 **422.2222 K**（= 400/0.9，S 1/3 → 10/27），环形腿质量先跳 3.3× 再稳；补上
`init_scalar_g_comp()`（3D）/ `scalar.init_scalar_g_from_S()`（ax）后浴温逐位守恒（40 步 400.000006 K）。
第一版探针漏了这一步，量出「3D 环形多抹 2.5–3×」——那是**探针假象**，已撤回（审计 §5.10）。

另外两个探针坑：`--nxy` 默认 8 被 diag 路径吃掉（σ = 4 的高斯被 8×8 域裁掉 ⇒ 假 `D/D_lu = 0.0795`，
补 `--nxy 61` 后 0.913）；`fit_deff` 的截距曾把 D 换算的 0.5 带进去（打印 `sigma2_0 = 19.7` 而非 16.0，
被新门抓出）。

顺带：同一夹具换 `--streaming aa`，中心漂 **0.6263 格**、`D/D_lu = 1.1586`，且 `nz` = 61/121/181 三个网格
漂移完全相同 ⇒ 单缓冲 AA 的固定偏置（L01 同类，登记为 L21）。park6 判据腿走 AB，不受影响。

复现：

```
python scripts/experiments/scalar_conduction_deff.py --format 3d --mode planar --axis z --streaming ab \
    --nxy 61 --nz 61 --dl 0.1 --sigma 4 --steps 60 --chunk 15
python scripts/experiments/scalar_conduction_deff.py --format ax --mode planar --axis z \
    --nz 61 --dl 0.1 --sigma 4 --steps 60 --chunk 15
python scripts/experiments/scalar_conduction_deff.py --format 3d --mode ring --streaming ab \
    --radius 30 --nz 8 --dl 0.1 --sigma 4 --steps 60 --chunk 15
```

门 `tests/scalar/test_scalar_conduction_operator.py`（4 快 + 1 慢，慢道 16.4 s）：快道钉分析式与「两个格式都
必须在写 S 之后播种」的顺序，慢道在 AB 上要求 `|D/D_lu − 1| ≤ 0.05` 且两格式互差 ≤ 0.01。

## 8.102 0.8 mm 上的一致是两个大误差之差：网格误差 × 容差倍率（2026-11-22）

C3/C4 判「同一网格 0.8 mm 上两格式一致」。这一节给它加前置条件：**每个格式自己在这个网格上的
网格误差是多大？** 工具 `scripts/experiments/acceptance_grid_convergence.py` 按格式分组，斜率和
dx → 0 极限直接复用 `park6_dx_convergence.py`（全点最小二乘，h 用 mm；那条工具自带 11 条腿的门）。

t = 150 s：

| 序列 | 3D 网格误差 @0.8 mm | ax 网格误差 @0.8 mm | 3D T0（p=1 / p=2） | ax T0（p=1 / p=2） |
|---|---|---|---|---|
| `TS_center` | 18.46..37.55 K = **9.2..18.8×** tol | 30.82..69.35 K = **15.4..34.7×** | 415.010 / 434.098 | 365.737 / 404.264 |
| `TF_center` | 18.64..37.91 K = 9.3..19.0× | 31.11..69.99 K = 15.6..35.0× | 415.895 / 435.167 | 366.192 / 405.078 |
| `TS_surface` | 31.51..65.08 K = 15.8..32.5× | 29.57..66.52 K = 14.8..33.3× | 544.117 / 577.683 | 527.167 / 564.124 |
| `TF_surface` | 18.33..36.03 K = 9.2..18.0× | 12.66..28.49 K = 6.3..14.2× | 592.310 / 610.011 | 587.270 / 603.097 |
| `X_pct` | 5.62..11.69 pp = 3.7..7.8× | 5.36..12.06 pp = 3.6..8.0× | −6.471 / −0.395 | −10.505 / −3.804 |

读法三条：

1. **最小的一对（`X_pct`, ax）也是容差的 3.6 倍**，最大 35 倍 ⇒ 0.8 mm 上的「通过」只能读成
   「在这个网格上可复现地一致」，不能读成「收敛到同一极限」。
2. p = 1 的 T0（415.010 / 365.737）与 §8.99 的手算外推逐位相同 —— 同一份数据两套算法互相校验。
3. 两格式的 T0 差 49 K（p=1）**大于** 0.8 mm 上的差 17 K，与 §8.95 的「差随加密变大」同向：加密把
   两者推向各自不同的极限。

因此 `lbm3d_acceptance.py check` 每次判决前都打 `SCOPE_NOTE`（18..38 K / 31..70 K / 9..19× / 15..35×），
门 `test_check_prints_the_scope_note` 把这四个数字钉死。

复现：

```
python scripts/experiments/acceptance_grid_convergence.py --t 150 --orders 1,2
```

附带（同日）：ax 加密到 0.66 mm 且 DT 仍 0.0025 时 t ≈ 13–41 s 在球体底极点出 NaN，**DT 减半到 0.00125
后正常** ⇒ 是显式径向闭包的稳定性上限，不是 L18 的几何奇异（审计 §5.12.1）。ax 的收敛阶改由同一
DT 的三点序列测；0.66 mm 因此不进默认腿表。0.9 mm 那颗非单调点还带着「同时删掉
`bandVolumeWeighting: solid`」的混杂，补回并重跑前也不进腿表。

## 8.103 ax 的网格下限是 0.8 mm：0.66 mm 在 DT 0.0025 下 NaN，在半 DT 下偏 +268 K（2026-11-22）

为了给 ax 侧也凑出第三个网格点（测观测阶），把参考腿加密到 0.66 mm。**这条腿不可用**，两种模式都失败：

| 0.66 mm ax 腿 | 结果 |
|---|---|
| DT 0.0025 | t ≈ 13–41 s 球体底极点 NaN（`[NANCHECK step=5200] TS: NaN/Inf at (0,208)`，轴行 r = dx/2、z ≈ 0.1373 m），随后 `V` 也 NaN |
| DT 0.00125 | 跑满 150 s 不 NaN，但**不是同一个解**：`TS_center` 573.03 K（0.8 mm 435.09，**Δ +268 K**）、`X` 17.47 %（1.56 %）、`TS_surface` 606.0 |

触发量是 dx 不是 dt —— 同一条 0.8 mm 腿把 DT 减半只动 +0.249 K（`X` +0.018 pp）：

| 腿 | dx | DT | Δ`TS_center`（相对 305 K）@ t = 20 / 36 / 60 / 100 / 150 s |
|---|---|---|---|
| ax | 1.0 mm | 0.0025 | +0.0 / +1.2 / +13.2 / +64.5 / +147.4 |
| ax | 0.8 mm | 0.0025 | +0.0 / +1.0 / +11.2 / +55.8 / +130.1 |
| ax | 0.8 mm | 0.00125 | 终点与 0.0025 相差 +0.249 K ⇒ DT 减半良性 |
| ax | 0.66 mm | 0.00125 | **+21.8 / +74.2 / +143.2 / +221.2 / +268.0** |
| 3D | 0.8 mm | 0.0025 | +0.0 / +0.8 / +12.2 / +63.8 / +147.6 |

0.66 mm 腿在最初 20 s 就把球心烧到 +21.8 K：早于化学（点火 ≈ 60–70 s），也超过固相导热扩散长度
（√(α_s·t) ≈ 2.1 mm）⇒ 热从气相/辐射侧灌进来。辐射只解释一部分：同 dx、同 DT、endTime 40 s 的
`radiation: false` 对照在 t = 16 s 给 309.27 K（rad on 315.83 K）⇒ +10.8 K 里 6.6 K 是辐射，关掉后仍远快于
0.8 mm 腿在 t = 20 s 的 +0.0 K。

**几何簿记已排除（不是播种错位）**。`_tmp_ax_geom_probe.py` 读四条腿 t = 0 的场、乘环体积 2πr·dx·dx 积分：

| 量 | 1.0 mm | 0.8 mm | 判读 |
|---|---|---|---|
| `V_solid = Σ clip(solid,0,1)·V` | 5.148148e-06 | 5.148148e-06 | 逐位同 ⇒ 体积分数与网格无关 |
| `Σ exchangeSurface·V` | 8.580247e-01 | 8.580247e-01 | 逐位同，= 1e5·V_sphere（V_sphere = 4/3πR³ = 8.580e-6）；种子打在几何球上 |
| `Σ coefDarcy·V` | 8.580247e-05 | 5.491358e-05 | 比 0.64 = (0.8/1.0)²，且 = darcy·dx²·V_sphere ⇒ `set_poro_Darcy` 的 `coefDarcy *= dx**2` |
| `Σ radiation_surface·V` | 4.795895e-07 | 3.836716e-07 | 比 1.25 = 1/0.8；`radiation_surface` 定义为无量纲 S/V·dx |

拖曳率 `beta = eps·nu_lu·coefDarcy`、`nu_lu = nu_phys·dt/dx²` ⇒ `beta/dt = eps·nu_phys·darcy` **与 dx、dt 都无关**，
所以 `Σ coefDarcy·V ∝ dx²` 是设计；`exchangeSurface` 不乘 dx 也同样自洽（`set_porous_solid` 只乘 `occ`）。

**处置**：ax 的已验证网格下限 = **0.8 mm**；0.66 mm 的三种失败（DT 0.0025 NaN / 半 DT 偏 268 K / 无辐射仍过热）
登记为能力边界（与 L18 并列）。ax 的网格误差只用 (1.0, 0.8) 两点括号——`scripts/experiments/acceptance_grid_convergence.py`
的默认腿表本来就是这两点。3D 侧 0.66 mm 腿不受影响（445.949 K 落在 1.0 → 0.8 → 0.66 的单调序列上）。

两条机制证据（同晚复核，读的是既有日志里的原话，不是新假设）：

1. **park6 的 ax 腿没有径向子步覆盖**：每条腿构造期都打 `no d_lu is known and no radial-FV substep coverage
   can be armed (m stays 1)`（12 条 ax 腿逐字相同）。判定在 `src/LBM/LBM_ax/_io.py:1502`：`TF` 走 Eucken、
   `TS` 走 mixture + `porosityEvolution`，宿主算不出 d_lu ⇒ `m` 恒为 1、闭包是纯显式。所以 §8.7.3 那句
   「ax `m = ceil(4·d_lu) = 2`、每级 0.135」只属于 CONSTANT 扩散率时代，**对当前 park6 口径不再成立**；
   同一文件 `:1453-1454` 记的越窗实测（`d_lu > 1/4` 后退化为增长的周期-2 径向模）才是这条腿的形态。
2. **NaN 在轴上、在球南极**：`[NANCHECK step=5200] TS: NaN/Inf at (0,208)` 是 0 号行（r = dx/2）、
   z ≈ 0.1373 m，即球心 0.150 m 减 R 12.7 mm 再往下 0.3 mm。颗粒圆心就在轴上 ⇒ 该格同时是 1/r 放大最强、
   固相体积分数最高、轴/球面/入口三面交汇处。若失败由这个局部奇异点触发，就解释了 0.8 mm 为何稳定
   （那里全局 d_lu 还大 1.56 倍，却不在轴上失衡）。

⇒ 要下移这个下限只有两条路：（a）让宿主能评估 park6 的 d_lu（Eucken + mixture + 体积分数演化）以武装子步，
（b）给轴行的径向闭包做极点处理。两件都是 ax 侧的独立开发项，与 3D 验收判据无关。
门：`tests/core/test_poro_coefficient_mesh_scaling.py`（3 passed / 0.34 s）把两条缩放律与上表的四个积分钉死；
把 `coefDarcy *= self.dx**2` 改成 `*= self.dx` 会立刻变红。

复现：

```
python -m pytest tests/core/test_poro_coefficient_mesh_scaling.py -q
.venv\Scripts\python.exe _tmp_ax_geom_probe.py configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p80.yaml
```

## 8.104 同位转化率对比：同网格残差里有一块与时钟无关的径向再分布（2026-11-22）

`acceptance_pivot_0p80mm.md` 那张同网格表是**同一时刻**的读数（C5/C6 = FAIL：`TS_center` +17.471 K、
`X` +3.665 pp）。但两侧点火时钟不同（3D 早 9–24 s 到同一转化率），所以同刻差里混着「时钟不同」和
「同一转化率被摊在不同温度分布上」。`lbm3d_acceptance.py equalx` 把两条腿各自插值到共同转化率网格，
在匹配时钟上比温度，并把时钟偏移一起打印。

### 8.104.1 同网格 0.8 mm

ax `runs/_axprobe/T783_ax150_eqdepth_dx0p80/T783` 对 3D `runs/_mesh_open/T783_3d150_dx0p80c/T783`
（两侧 `dx = 8.0000e-04 m`），产物 `acceptance_equalx_0p80mm.md`：

| X [%] | t_ax [s] | t_3D [s] | dt [s] | dTS_center | dTF_center | dTS_surface | dTF_surface |
|---|---|---|---|---|---|---|---|
| 0.20 | 114.8 | 94.5 | −20.4 | −22.15 | −22.17 | −11.33 | −4.12 |
| 0.50 | 129.0 | 106.4 | −22.6 | −24.27 | −24.26 | −10.61 | −3.68 |
| 1.00 | 141.3 | 117.0 | −24.3 | −25.16 | −25.11 | −9.66 | −2.92 |

`Matched-conversion rows compared: 3 of 7`；`Widest matched-X centre offset: -25.16 K at X=1.00 %`。
ax 150 s 只走到 1.556 %，所以 2 % 以上只有 3D 一侧有数（打印 `--`，不外推）。

### 8.104.2 同网格 1.0 mm

ax `runs/_axprobe/T783_ax150_eqdepth/T783` 对 3D `runs/park6_six/T783_3d150/T783`（两侧 `dx = 1.0000e-03 m`），
产物 `acceptance_equalx_1p00mm.md`：

| X [%] | t_ax [s] | t_3D [s] | dt [s] | dTS_center | dTF_center | dTS_surface | dTF_surface |
|---|---|---|---|---|---|---|---|
| 0.20 | 96.7 | 84.8 | −11.9 | −15.77 | −15.87 | +1.08 | +0.82 |
| 1.00 | 119.7 | 105.6 | −14.1 | −18.91 | −18.95 | +2.09 | +1.65 |
| 3.00 | 140.3 | 124.6 | −15.7 | −19.51 | −19.50 | +3.51 | +3.08 |
| 4.00 | 146.8 | 130.6 | −16.2 | −19.44 | −19.40 | +4.03 | +3.67 |

`Matched-conversion rows compared: 6 of 7`；`Widest ... -19.51 K at X=3.00 %`。

### 8.104.3 读法

1. 对齐时钟**没有把差消掉**：3D 球心在匹配 X 上仍冷 19–25 K，且 0.8 mm 比 1.0 mm 更大。⇒ 同网格残差不是相位假象。
2. 符号不同：1.0 mm 上 3D 表面反而热 +1…+4 K、球心冷 −19.5 K；0.8 mm 上两者都冷（表面 −3…−11 K）。
   ⇒ 同一份全局转化率被摊在**不同径向分布**上，3D 更表层集中。
   **更正（§8.105）**：这一条的机制读法已被直接度量否定——转化深度剖面在归一化后一致到 ±15 %，平均反应半径只差 0.041 mm。
3. 与「固定时刻 3D 全线更热」不矛盾：t=150 s 的剖面（§8.95）里 3D 全线 +15…+21 K，那是 X 已高 3.4× 的后果。
4. 球心探针不在反应区（反应集中在外壳），所以「球心更冷」只说明温度分布不同，**不能**直接当动力学缺陷。

### 8.104.4 复现

```
python scripts/experiments/lbm3d_acceptance.py equalx --ax-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80/T783 --td-dir runs/_mesh_open/T783_3d150_dx0p80c/T783 --out tests/docs/experiments/park6_3d_2026-11-01/acceptance_equalx_0p80mm.md
python scripts/experiments/lbm3d_acceptance.py equalx --ax-dir runs/_axprobe/T783_ax150_eqdepth/T783 --td-dir runs/park6_six/T783_3d150/T783 --out tests/docs/experiments/park6_3d_2026-11-01/acceptance_equalx_1p00mm.md
```

三个插值边界坑（都会把表弄成 `+nan`，已修）：`w` 必须夹到 `[0,1]`（末样本浮点会返回 t = 150.00000009989662，
被 `_interp` 判越界）；X 恰好落在末样本时会读成 `0.9999999993340225 < 1.0` ⇒ 用 `EQX_X_TOL = 1.0e-6` 个百分点；
`--ax-dir/--td-dir` 必须指到 `<run>/<case>/` 层（指到 run 根会报没有 `dx=` 横幅）。

门：`tests/core/test_lbm3d_acceptance_criteria.py` 5 条新腿，42 passed / 1.47 s。

## 8.105 转化发生在哪一层：深度剖面在归一化后一致，「3D 更表层集中」被判否（2026-11-22）

§8.104.3 第 2 条把「3D 把转化摊得更靠表层」写成了机制。这一节直接量它：取包围目标转化率的**帧区间**
（不是单帧），把该窗口消耗的木质按到球心距离分箱、体积加权（ax 用环体积 `2πr·dx²`），两侧同网格 1.0 mm、
同一对 t = 100–125 s 帧（`runs/_axprobe/T783_ax150_eqdepth/ckpt` 对 `runs/park6_six/T783_3d150/ckpt`）。

| 到球心距离 [mm] | ax 份额 | 3D 份额 | Δ份额 [pp] | ax burn/pp | 3D burn/pp | 相对差 |
|---|---|---|---|---|---|---|
| 9–10 | 1.55 % | 1.28 % | −0.28 | 0.12 | 0.10 | −15.3 % |
| 10–11 | 8.42 % | 7.10 % | −1.32 | 0.50 | 0.43 | −13.5 % |
| 11–12 | 30.55 % | 32.61 % | +2.06 | 1.80 | 1.66 | −7.5 % |
| 12–13 | 58.86 % | 55.75 % | −3.11 | 3.49 | 3.68 | +5.4 % |
| 13–14 | 0.44 % | 3.13 % | +2.69 | 4.56 | 4.80 | +5.3 % |

0–8 mm 两腿份额恒 0.00 %；**平均反应半径 ax 11.963 mm / 3D 12.004 mm（差 +0.041 mm）**。
窗口：ax X 0.2591 → 1.3638 %，3D 0.6792 → 3.0603 %。

读法：

1. 两侧都只在 10–14 mm 这层薄壳里烧，平均反应半径差 0.04 mm（不到格的 5 %）。
2. 必须看 `burn/pp`（每百分点全局转化率对应的局部燃尽率）：两腿窗口内的转化率宽度不同（3D 2.38 pp、
   ax 1.10 pp），绝对燃尽率之比 2.16 恰好等于窗口宽度比，比绝对量会把窗口差读成格式差。
   归一化后活跃箱差 −13.5 % … +5.4 %，方向是 3D 在 12–14 mm 略高 +5 %、9–12 mm 略低 −8…−14 %。
3. 13–14 mm 份额差 +2.69 pp 是采样簿记：ax 该箱 8 格（0.10 % 木）、3D 1016 格（0.65 % 木），半占据壳层表示差；
   同箱 `burn/pp` 只差 +5.3 %。

**结论：§8.104.3 第 2 条被否。** 同一全局转化率在两种格式里落在同一层壳、同一个平均半径上，
equalx 的「球心冷 / 表面热」只能归到温度场自身的径向梯度差；C5/C6（+17.471 K / +3.665 pp）的载体
因此进一步收窄到「气相/固相温度场的径向剖面」，与反应深度无关。

探针自己的三个坑（都会造假读数，已修）：① 未掩膜的 gas 噪声（`clip(S0−S_t,0)` 对 t=0 无木的格给 1e-9 级正值，
百万格合计超过真实消耗 ⇒ 首版把 4.06 % 的转化报在球外）⇒ 掩膜 `S0 > 1e-8·max(S0)`；
② ax 质心不能取径向（曾返回 `(0, 7.482, 150.000) mm` 把中心挪离轴）⇒ ax 只估 z；
③ 25 s 帧间距匹配不上转化率 ⇒ 用 `burn/pp`。

产物 `reaction_depth_1p00mm.md`；门 `tests/core/test_park6_reaction_depth.py`（5 passed / 0.32 s）。复现：

```
python scripts/experiments/park6_reaction_depth.py \
  --ax-dir runs/_axprobe/T783_ax150_eqdepth/ckpt --ax-dx 0.001 \
  --td-dir runs/park6_six/T783_3d150/ckpt --td-dx 0.001 --x 1.0
```

## 8.106 固相导热算子：轴向两格式都是配置值，径向不可跨格式判（2026-11-22）

§8.104 / §8.105 之后，候选清单只剩固相导热（align 时钟后 3D 球心比 ax 冷 19–25 K，球心是惰性区、只靠固相导热取热）。
新探针 `scripts/experiments/solid_conduction_deff.py`：均匀固相里一个高斯鼓包，一维扩散 `sigma² = sigma²(0) + 2·D_eff·t`，
拟合 `D_eff/D_lu`。隔离：`solid = 1`、`rhos = 0`（两侧换热门判据都是 `solid > 0 and rhos > tol`）、无化学、`v = 0`、无辐射。

| 模式 | dl | 3D | ax | 互差 |
|---|---|---|---|---|
| 平坦场沿 z（可比） | 0.1 | 0.999808 | 1.000558 | 0.075 % |
| 环带（径向，不可比） | 0.1 | 0.6183 | 0.5633 | 9.7 % |

1. 轴向两格式都回到配置值（−0.02 % / +0.06 %）⇒ 固相导热没有口径差。
2. 环带行不可比：3D 的环在方形平面里质心向角点漂 +3.75 格，ax 的环在柱坐标里向轴漂 −1.45 格 ⇒ 「平均半径」不是同一几何量。
3. 即便把 9.7 % 当真，符号也反：ax 径向更慢 ⇒ ax 球心应更冷，而实测 3D 球心更冷 19–25 K。

**结论：候选清单全部关闭**（几何 / 辐射 / 换热通道 / 气相导热算子 / 多孔簿记 / 反应深度 / 固相导热算子）。剩下的唯一解释是
「点火把亚 K 级离散种子放大」：`d ln|ΔTS_center|/dt` = +1.77（1.0 mm）/ +1.31（0.8 mm）per min，只到 `d ln X/dt`（+3.72 / +4.06）的
0.32–0.48；Δ 在 0.8 mm 上恒为 1.0 mm 的 1.84 倍且随时间单调、无阶跃。

门 `tests/scalar/test_solid_conduction_operator.py`：快道 6 腿（拟合还原、两条 NO TEETH 守卫、环带不因漂移被否、播种顺序、隔离开关）；
慢道 1 腿（两格式平坦场 `|D_eff/D_lu − 1| ≤ 0.02`、互差 ≤ 0.01）。

复现：

```
python scripts/experiments/solid_conduction_deff.py --format 3d --mode planar --axis z --dl 0.1 --nxy 61 --nz 100
python scripts/experiments/solid_conduction_deff.py --format ax --mode planar --axis z --dl 0.1 --nr 61 --nz 100
```

## 8.107 ax 0.66 mm 的第一现场是轴行速度（2026-11-22）

§5.12.1/§5.12.2 把 ax 0.66 mm 的失败归到「无 `d_lu` ⇒ 无径向子步 + 轴-极点耦合」。用三条 3 s 腿把现场拉开后，
第一现场是**速度**，而且不是入流导致的：

| 腿 | 步数 | NANCHECK | 第一条 | `vmax` |
|---|---|---|---|---|
| 0.80 mm，inlet / outlet_pressure | 1,200 | **0 条** | — | 0.06075 |
| 0.66 mm，inlet / outlet_pressure | 1,200 | 31 条 | `step=200` `V: NaN/Inf at (0,0) comp=0` | −1e10 |
| 0.66 mm，`down`/`up` = `wall` | 1,200 | 20 条 | `step=600` `V: NaN/Inf at (0,0) comp=0` | −1e10 |

- 顺序固定：`V (0,0)` → `TF (0,1)`（同步） → `TS (0,208)`（step 400），`check_python` 每 100 步按 RHO/V/TF/TS
  打印（`src/LBM/LBM_ax/_io.py:3386-3442`）⇒ 标量 NaN 是下游。
- `_tmp_ax066.log`（150 s 长腿，467 条）第一行与 3 s 短腿逐字相同；§5.12.1 引的 `step=5200` 不是第一条。
- 关掉入流只把时钟从 0.5 s 推到 1.5 s，崩溃点同格同分量，且更彻底（`RHO: range [0.000, 49687800.000]`）⇒
  触发点是 0 号径向行与 `z = 0` 面的交线格，即**轴行自己的闭包**；来流只加速。

处置：ax 网格下限仍是 0.8 mm，但理由改成「轴行闭包在 0.66 mm 上不稳定」；`d_lu` 缺口（`TS` 的 `capacity_model`
是 `MIXTURE` ⇒ 宿主算不出 `d_lu` ⇒ `m` 恒 1）是并存的第二缺口、不是触发点。DT 减半能让 0.66 mm 跑满 150 s，
但解不同（§5.12.2 的 +268 K），球心探针正好在轴上 ⇒ 与「轴列被加热」一致，机制未定。

复现：

```
python src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe3s_eqdepth_dx0p66.yaml
python src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe3s_eqdepth_dx0p66_noflow.yaml
```

## §8.108 格式差在点火之前就存在：壳层 +14.5 K、内圈反而更冷（2026-11-22）

§8.104（equalx）与 §8.105（反应深度）之后，剩下的问题是「同网格差是什么时候长出来的」。本节用两侧**同一批 ckpt 帧**
按到球心距离分箱（每箱体积加权：3D `dx^3`、ax 环体积 `2*pi*r*dx*dz`），逐帧打印 `dT = 3D - ax`。

工具：`scripts/experiments/park6_shell_gap_timeseries.py`（门 `tests/core/test_shell_gap_timeseries.py`，4 腿 / 0.3 s，
变异「去掉体积权重」即变红）。产物：`shell_gap_timeseries_1p00mm.md`。

1.0 mm 对（`runs/_axprobe/T783_ax150_eqdepth` vs `runs/park6_six/T783_3d150`，帧 t = 0/25/50/75/100/125/150 s，
`X_ax` = 0.000 / 0.000 / 0.000 / 0.025 / 0.258 / 1.359 / 4.558 %）：

| 箱 [mm] | 25 s | 50 s | 75 s | 100 s | 125 s | 150 s |
|---|---|---|---|---|---|---|
| 0-1 `dTs` | **-0.05** | -0.51 | +0.66 | +3.25 | +6.08 | +8.30 |
| 5-6 `dTs` | -0.49 | +0.41 | +3.01 | +5.82 | +8.06 | +9.17 |
| 9-10 `dTs` | +0.50 | +4.92 | +8.16 | +9.97 | +10.15 | +8.91 |
| 11-12 `dTs` | **+6.23** | +11.23 | +13.38 | +13.64 | +12.15 | +10.30 |
| 12-13 `dTs` | **+14.53** | +18.69 | **+19.74** | +18.91 | +16.56 | +14.83 |
| 12-13 `dTg` | +10.16 | +14.46 | +15.77 | +14.86 | +12.17 | +10.78 |

三条读法：

1. **t = 25 s（`X = 0`）差值已经 +14.5 K，且内圈是负的**（0-9 mm 全在 -0.05…-1.07 K）⇒ 不是「点火放大亚 K 级种子」，
   开头就是一次**径向再分配**：3D 把热堆在壳层、内圈更冷。
2. **气固两列同形**：每箱每帧 `dTg` 与 `dTs` 相差 <= 0.5 K ⇒ 固相差是继承气相差的，载体在气相，不在固相算子
   （与 §8.101 的算子读数一致）。
3. **不单调**：峰值在 75-100 s，150 s 回落 ⇒ 与指数放大形状相反，更像「壳层灌热 -> 向内扩散 -> 被更大范围平均拉平」。

4. **孔道速度控制腿**：同一批帧的固相内 `|v|`（solid >= 0.05、体积加权）ax/3D 在 t = 25 / 50 s 是
   3.5925e-03 / 3.5178e-03（0.979）与 3.0671e-03 / 3.0623e-03（0.998），到 125 / 150 s 才长到 1.589 / 1.729
   ⇒ 穿流差是转化更多的**后果**，「穿流更快灌热壳层」被否。
5. **环隙气相**：`solid < 0.05` 的 13–28 mm 分箱显示 3D 紧贴颗粒更热、贴壁更冷，t = 25 s 即 +8.77 K（13–14 mm）
   对 −3.98 K（25–26 mm）⇒ 种子在**壁—颗粒整条气柱**，不在颗粒内部，也与化学无关。

限制：0.8 mm 两条腿的 ckpt 被 janitor 只留了 144/150 s 两帧 ⇒ 早期窗口只有 1.0 mm 可读，结论按 1.0 mm 单点登记。

复现：

```
python scripts/experiments/park6_shell_gap_timeseries.py
python -m pytest tests/core/test_shell_gap_timeseries.py -q
```

## 8.109 温度标尺修正（探针 bug）+ 壁距气相剖面：壁邻格两侧都是 783.00 K，差从壁上为零长到颗粒侧 +17 K（2026-11-22）

**① 探针的温度标尺错了 12 %。** `scripts/experiments/park6_shell_profile.py` 把 `TRANGE` 写死成
`(250, 2050)`，而两条 park6 判据腿的 `normalize.Trange` 都是 `[250, 2300]`（`thermalPropertiesFluid`
与 `thermalPropertiesSolid` 都是，本轮由门直接读配置）。凡 import 这个 helper 的探针都按 1800 K 的带宽
解码 `TS_S`/`TF_S`，于是每个温差读数都被低报 1800/2050 = 0.878，绝对温度被压缩。

- **指纹**：两格式的壁邻格都被 `fixedValue 783.0` 钉住，而探针读出**恰好 718.00 K**（= 250 + 0.26×1800，
  0.26 = (783−250)/2050，是一个精确的整数解，不是巧合）。
- **交叉核对**：修正后 3D 1.0 mm、t=150 s 的剖面在 12–13 mm 箱读 `Ts = 639.33`，插值到 r=12.7 mm ≈ 627 K，
  与采样器 CSV 的 `TS_surface = 627.439 K` 对上；用 1800 带宽读只有 ~580 K，差 47 K。
- **修正量（审计 §5.5 的 0.8 mm 对，`--t 150`）**：`dTs` 0–1 mm **+17.61 K**（旧 +15.46，比值 1.139 ✓）、
  5–6 mm +19.53（旧 +17.15）、6–7 mm +21.14（旧 +18.56）、12–13 mm **+24.53**（旧 +21.54）；
  `gap_ax`/`gap_3D` 仍是 −1.10/−1.26 K。⇒ 结论方向不变，幅度整体上调 13.9 %。
  **本文 §8.95 / §8.97 / §8.108 里由探针产生的温差都按 ×1.139 修正**（绝对温度用 `T = 250 + (T_old − 250)×1.1389`）。
- 门：`tests/core/test_park6_trange_constant.py`（3 腿）从两条判据配置里读 `normalize.Trange` 并钉住
  `park6_shell_profile.TRANGE`；另一条腿把「0.26 ↔ 783 K」与「1800 带宽读成 718、差 65 K」钉成判据。

**② 壁距气相剖面（新探针 `scripts/experiments/park6_wall_gas_profile.py`）。** 只取气格（`solid < 0.05`），
按到**最近壁**的距离分箱：3D 取四面侧壁（left/right/down/up）的最近者，ax 取 `r = NR·dx` 的外壁面（R29）；
轴向只取 35–65 % 段，因为 forward/back 是 inlet/outlet 而不是壁。体积加权（3D `dx^3`、ax 环体积，R23）。
产物 `wall_gas_profile_1p00mm.md`（t = 25/50/150 三段）。

| 到最近壁 | Tg_ax (25 s) | Tg_3D (25 s) | dTg | Tg_ax (150 s) | Tg_3D (150 s) | dTg |
|---|---|---|---|---|---|---|
| 0–1 mm | 783.00 | 783.00 | **−0.00** | 783.00 | 783.00 | **−0.00** |
| 1–2 mm | 778.04 | 779.84 | +1.81 | 779.56 | 780.82 | +1.26 |
| 5–6 mm | 758.10 | 764.53 | +6.43 | 766.07 | 770.70 | +4.63 |
| 9–10 mm | 731.55 | 742.64 | +11.09 | 749.36 | 756.93 | +7.57 |
| 13–14 mm | 690.96 | 708.04 | **+17.07** | 727.88 | 737.77 | **+9.90** |

三条读法：
1. **壁温口径没问题**：壁邻气格两侧都是 783.00 K、差 −0.00 K，说明 `fixedValue 783` 在两侧都被正确盖章，
   格式差不是壁边界条件造成的（这条以前只能从 CSV 的 `TS_surface` 间接推，现在直接量到）；
2. **差随离壁距离单调增长**，t=25 s（`X_ax = 0`，化学之前）就从 +1.81 K 长到 +17.07 K；
   3D 的气柱「留住」更多壁面焓，ax 的气柱丢得更快 ⇒ 两侧气柱的等效热阻不同；
3. **梯度比**：t=25 s 首格梯度 ax (783−778.04)/1 mm = 4.96 K/mm 对 3D (783−779.84) = 3.16 K/mm，
   **1.57×**；整条气柱（14 mm）ax 掉 92.0 K、3D 掉 75.0 K ⇒ **1.23×**。

⇒ 本轮的定位：种子不在壁上、也不在颗粒内部算子里（§8.105/§8.106/§8.108 已分别否掉反应深度、
两个导热算子），而是**气柱的换热能力**；下一个可比量是「壁面与颗粒表面各自的法向热流 k∂T/∂n」与
环隙轴向流速（判断是输运还是纯导热）。

## 8.110 轴向焓通量：化学前单位面积一致（1.01–1.04×），+17 K 是柱内的径向再分配（2026-11-22）

§8.109 留下的问题：壁邻格两侧都是 783.00 K，差在 14 mm 气柱上单调长到 +17 K —— 这 17 K 是「3D 多进了热」
还是「同一份热被摆在别的半径上」？新探针 `scripts/experiments/park6_gas_column_flux.py` 量两件事：
水平面上的轴向焓通量代理 `Phi(z) = Σ ρ·T_g·u_z·dA`（cp 常定，只比比值），以及环隙（到颗粒轴 14–17 /
17–20 / 20–25 mm）的面积加权轴向速度与气温。1.0 mm 对、`runs/_axprobe/T783_ax150_eqdepth` 与
`runs/park6_six/T783_3d150`：

| t [s] | `Phi(0.050)` ax | 3D | 比 | `Phi(0.150)` ax | 3D | 比 | `Phi(0.250)` ax | 3D | 比 |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 4.3395e-02 | 5.5911e-02 | **1.288** | 3.6377e-02 | 4.8185e-02 | **1.325** | 4.3308e-02 | 5.5589e-02 | **1.284** |
| 50 | 4.3427e-02 | 5.5977e-02 | 1.289 | 3.7457e-02 | 4.9481e-02 | 1.321 | 4.3372e-02 | 5.5735e-02 | 1.285 |
| 150 | 4.3953e-02 | 5.7703e-02 | 1.313 | 5.2656e-02 | 7.3498e-02 | 1.396 | 6.6814e-02 | 9.5025e-02 | 1.422 |

**先除掉截面**：方盒 53 × 53 mm = 2809 mm²，ax 圆柱 π·(26.5 mm)² = 2206 mm²，比 **1.273**。把 1.273 除掉，
t = 25 s 得 **1.012 / 1.041 / 1.009**，t = 50 s 得 1.012 / 1.038 / 1.010 ⇒ 化学之前**单位面积**上两条腿把同样多的
焓送出域外（差 ≤4 %）；绝对量的 +28…+33 % 就是方盒截面大 27.3 %（L19 的同一件事）。点火后（150 s）比值升到
1.03…1.12，因为 3D 已注入更多热解气。

环隙读数（面积加权，z ∈ 0.05…0.25 m）：

| 到轴 | `u_z` ax | `u_z` 3D | 比 | `Tg` ax | `Tg` 3D | 差 |
|---|---|---|---|---|---|---|
| 14–17 mm | 3.2801e-02 | 3.8032e-02 | 1.16 | 749.1 | 748.7 | −0.4 |
| 17–20 mm | 2.7748e-02 | 3.3009e-02 | 1.19 | 761.2 | 760.1 | −1.1 |
| 20–25 mm | 1.6475e-02 | 2.1976e-02 | 1.33 | 773.3 | 771.3 | −2.0 |

三个壳层的气温在化学之前**一致到 2 K**，而壁距剖面上同一批格差到 +17 K ⇒ 两件事同时成立：总量一样、
径向摆放不同（3D 把焓堆在颗粒侧，ax 堆在壁侧）。所以 §8.109 的 +17 K 是**柱内的径向再分配**，不是额外的
入热；按 §5.17 的梯度数字，颗粒侧 12→14 mm 的径向梯度 ax 12.35 K/mm 对 3D 10.14 K/mm（1.22×）⇒ ax 把更多
热往颗粒里送、3D 更多留在气柱里。这条与 §8.104 的径向再分配同向。

两个探针坑（都已修、都有门）：① ax 的 ckpt 存 `v = (u_r, u_z, 0)`（`src/LBM/LBM_ax/_slbm.py:152`），轴向分量是
**index 1**，按 index 2 读会整列 0（本探针首版就打了三个 0.0000e+00）；② 用 `half = 0.5·dx` 的窗口选平面会漏掉
两个邻层（`0.0495 − 0.05 = 5.000000000000004e-4 > 5e-4`），现按 `k = round(z/dx − 0.5)` 取最近层并打印实际用
的层（本轮 k = 50/150/250，z = 0.0505/0.1505/0.2505 m）。

复现：

```
.venv\Scripts\python.exe scripts\experiments\park6_gas_column_flux.py --t 25
.venv\Scripts\python.exe scripts\experiments\park6_gas_column_flux.py --t 150
```

产物 `tests/docs/experiments/park6_3d_2026-11-01/gas_column_flux_1p00mm.md`；门
`tests/core/test_park6_gas_column_flux.py`（6 腿，含「分量顺序」与「最近层」两条牙齿腿）。

## 8.111 ax 的横截面积匹配到方盒：同网格球心差反而从 +9.5 涨到 +12.9 K（2026-11-22）

§8.110 之后剩下的最粗一条怀疑是**域大小**：3D 方盒横截面 53×53 mm = 2809 mm²，ax 圆柱 `r_max = 27 mm` 只有
2290 mm²（比 1.227）。同样的入流速度下 3D 每小时多带入 23 % 的焓，颗粒遮挡率也不同（507/2809 = 18 % 对
507/2290 = 23 %）。若「3D 更热」只是这个大域效应，那么把 ax 的面积补到方盒大小，gap 就该收缩。

补法：`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_nr30.yaml`（`--check-config` PASSED，
网格 30×300 = 9000 格，CPU 单线程 150 s 约 45 min），横截面 2827 mm² 与方盒只差 0.6 %。

| 腿 | 横截面 mm² | `TS_center` | `TF_center` | `TS_surface` | `TF_surface` | `X` [%] |
|---|---|---|---|---|---|---|
| ax NR27 | 2290 | 452.423 | 453.685 | 610.321 | 622.881 | 4.5716 |
| ax NR30 | 2827 | **448.957** | 450.212 | **606.783** | 619.782 | **3.8545** |
| 3D box 53 mm | 2809 | 461.900 | 463.231 | 627.439 | 634.683 | 8.6914 |

- 面积匹配让 ax **更冷** 3.5 K ⇒ 球心差 +9.476 → **+12.943 K**、`X` 差 +4.120 → +4.837 pp。**域尺寸不是载体，
  方向相反**（若它是载体，ax 该升温、gap 该收缩）。
- 同格式的域尺寸效应是整颗颗粒一起平移：逐深度 −3.38…−3.76 K，`gap = Ts − Tg` 逐深度都在 −0.03 K 以内
  （1.26/1.27 … 1.42/1.43）⇒ 换热代数不随域尺寸变。
- 差集中在外壳一层：12–13 mm 箱 `gap` ax **+0.45 K** 对 3D **+4.51 K**（11–12 mm +3.15 对 +5.12），而 0–11 mm
  两侧都是 −1.27…−1.43（差 ≤0.1 K）⇒ 下一个落点是「表面那层格子的交换面积/占用率」或那里的固相导热。

复现：`.venv/Scripts/python.exe scripts/experiments/park6_shell_profile.py --ax-dir runs/_axprobe/T783_ax150_eqdepth/ckpt
--dx 0.001 --t 150 --also-dir runs/_axprobe/T783_ax150_eqdepth_nr30/ckpt --also-dx 0.001 --also-format ax --also-label nr30`。

**同 dx ≠ 同几何实现**（1.0 mm，t = 25 s 的帧）：两格式 `Σ solid·V` 5.148148e-06 / 5.148149e-06、`Σ exchangeSurface·V` 都
8.580247e-01，且**每一箱**的 `exchangeSurface / Σ solid·V` 都是 **166666.67**（= 1e5/0.6）⇒ 交换能力没有格式差；
但逐箱 `Σ solid·V` 互差可达 ±15 %（7–8 mm 4.092e-07 对 4.788e-07；11–12 mm 1.009e-06 对 8.746e-07），箱内格数 682 对 26
⇒ 立方格与柱面环格切同一个球的壳层结构不同。所以上一段「12–13 mm 箱 `gap` +0.45 对 +4.51 K」不能单独当证据，
且 C5/C6 的「同 dx」并不等于「同几何实现」。

## 8.112 关反应 A/B：ax 的网格敏感度是输运的，不是化学反馈（2026-11-22）

两条 nochem 配置（`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_nochem.yaml`、
`..._eqdepth_dx0p80_nochem.yaml`，只把 `module.chemistry` 关掉，其余逐键不变）在 CPU 单线程各跑满 150 s：

| 腿 | `TS_center` | `TF_center` | `TS_surface` | `TF_surface` | `X` [%] |
|---|---|---|---|---|---|
| ax 1.0 化学 | 452.423 | 453.685 | 610.321 | 622.881 | 4.5716 |
| ax 1.0 关反应 | 452.679 | 453.996 | 617.519 | 637.854 | 0 |
| ax 0.8 化学 | 435.086 | 436.186 | 593.690 | 615.759 | 1.5562 |
| ax 0.8 关反应 | 435.146 | 436.270 | 596.337 | 622.361 | 0 |

网格敏感度 1.0 → 0.8：球心 **−17.337**（化学）对 **−17.533 K**（关反应），`TF_center` −17.499 对 −17.726，
`TS_surface` −16.631 对 **−21.182 K**，`TF_surface` −7.122 对 **−15.493 K** ⇒ 关掉化学后敏感度不消失、
表面还变大（化学在表面层起缓冲）。同一网格上开/关化学只动球心 **−0.256 K**（1.0 mm）/ **−0.060 K**
（0.8 mm），但动表面 −7.198 / −2.647 K（固相）、−14.973 / −6.602 K（气相），方向是「开化学反应让表面更冷」。

⇒ ax 的 1.9× 网格敏感度是**输运**问题，速率律/反应热路由（B4/B6 已修）不参与。审计 §5.20、§7 第 5 项关闭。

复现：`.venv/Scripts/python.exe src/cli.py -c configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_nochem.yaml`
（另一条换 `..._eqdepth_dx0p80_nochem.yaml`）；读数用已入库的验收脚本——
`.venv/Scripts/python.exe scripts/experiments/lbm3d_acceptance.py measure --t 150 --out _tmp/chem_ab.csv --leg ax1.0chem=runs/_axprobe/T783_ax150_eqdepth/T783 --leg ax1.0nochem=runs/_axprobe_nochem/T783_ax150_eqdepth_nochem/T783 --leg ax0.8chem=runs/_axprobe/T783_ax150_eqdepth_dx0p80/T783 --leg ax0.8nochem=runs/_axprobe_nochem/T783_ax150_eqdepth_dx0p80_nochem/T783`
（`dx=0.00 mm` 是标签未给的默认值，不影响本表的五列；m0 四腿都是 5.4055554792e-03）。
注意这两条配置原先沿用化学腿的输出路径，2026-11-22 已把 `vtk`/`ckpt`/`snap` 改到 `runs/_axprobe_nochem/`。

## 8.113 3D 圆管腿的流通截面就是 ax 的圆截面（r ≤ 26.5 mm、0 个角部气格），两条配置已入库可复现（2026-11-22）

§8.85 用「3D 圆管 vs ax 圆管」否掉了 L19（四面热壁 vs 单面热壁）。当时这个对比有两处欠账：配置与 STL 都在
gitignore 的 `configs/_tube/` 里（复现不了），以及「3D 圆管真的是圆管」只是从孔径读数推断的。今天两处都补上了。

**入库的复现件**：`configs/park6_3d_2026-11-01/parity/T783_park6_3d_tube30.yaml`（30 s）、
`..._tube150.yaml`（150 s）、`data/stl/tube_r27p2_l300.stl`（r_in 27.2 mm / r_out 38 mm / L 300 mm），
STL 由 `scripts/experiments/make_tube_stl.py --r-in 0.0272 --r-out 0.038 --length 0.3 --cx 0.0265 --cy 0.0265`
**逐字节**再生；门 `tests/core/test_tube_leg_geometry.py`（4 腿 / 0.35 s）钉住逐字节再生、r_in > 半宽、
格数与等效半径、两条配置只差运行时/标签/输出节奏。两条 `--check-config` 均 PASSED。

**流通截面实测**（`runs/_tube/_fw150_b1/ckpt/step_0060000.npz` 的 `solid`，53×53×300、dx = 1 mm）：

| 量 | 3D 圆管腿 | ax NR27 | 方盒腿 |
|---|---|---|---|
| 气格最大到轴心距离 | **26.5 mm**（r > 26.5 的格子 **0** 个） | 壁面 r = 27.0 mm | 半宽 26.5 mm（角部通气） |
| 中高 z 截面气格 | **2217**（角部气格 **0**） | 2290 mm² | 2809 mm² |
| 等效半径 | 26.57 mm | 27.0 mm | — |
| 与 ax 的面积差 | **3.2 %** | — | **22.7 %** |

原因是 STL 的内圆（r_in = 27.2 mm）**大于方盒半宽 26.5 mm**，被四个侧面裁掉；体素化再把界面往内推半格 ⇒
有效壁半径 26.57 mm（与 §8.83 的孔径读数 26.565 mm 同一个数）。所以这条腿的流通域是**圆**，不是方盒。

**同几何 1.0 mm 对（150 s，等深度采样）**：

| 腿 | `TS_center` | `TF_surface` | `X` [%] |
|---|---|---|---|
| ax 圆柱 NR27 | 452.423 | 622.881 | 4.572 |
| 3D 圆管 | 463.024 | 635.513 | 9.108 |
| 差 | **+10.60 K** | **+12.63 K** | **+4.54 pp** |

按 §5.19 的面积敏感度（ax 2827 → 2290 mm² 使 `TS_center` −3.47 K，即每 −100 mm² 约 +0.65 K）折算剩下的
3.2 % 面积差（−73 mm²）后，同几何球心差约 **+11.1 K** ⇒ 面积扣除只会让差略微变大，不会消失。

⇒ C5/C6 的同网格残差是**同几何下的格式/离散差**，不是 L19 的「四面壁 vs 单面壁」：把壁形状换成与 ax 一致的圆、
把面积差从 22.7 % 压到 3.2 %，150 s 球心差仍有 +10.6 K（1 mm）。

复现：`.venv/Scripts/python.exe src/cli.py -c configs/park6_3d_2026-11-01/parity/T783_park6_3d_tube150.yaml`
（1.63 M 格、60,000 步；本机 1.0 mm 圆管腿 150 s 实测 10.1 MLups ≈ 85 min，需 janitor 保盘），
读数 `.venv/Scripts/python.exe scripts/experiments/lbm3d_acceptance.py measure --t 150 --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth/T783 --leg tube1.0=runs/_tube/_fw150_b1/T783`。
注意：归档的两条腿（`runs/_tube/_fw30_b1`、`runs/_tube/_fw150_b1`）当时用未入库的副本跑的，DX/DT/endTime/BC/
几何/STL 与入库配置逐键相同，只有输出路径与 ckpt 节奏不同。


## 8.114 给 ax 补第三个网格点：0.9 mm 反而更高，ax 的网格响应是非单调的（2026-11-22）

§5.12（审计）把 ax 的网格误差写成「(1.0, 0.8) 两点、跨假定阶 p 的括号」，并留了一句待澄清：那颗 0.9 mm
的腿同时删掉了 `bandVolumeWeighting: solid`。这一节把两件事一起做完：补回该键重跑 0.9 mm，并把「有键 /
无键」两条腿放在同一网格上比。**结论：0.9 mm 不能当网格点，而且它暴露的问题比丢键严重——ax 的 dx
响应在 0.8–1.0 mm 之间是非单调的。**

三条 ax 腿（同配置，只改 `spaceControl.geometry[0]`；壁面都在 27.0 mm，`NX = int(0.0265/DX)+1` 给
27 / 30 / 34 行；`m0` 三腿逐位同为 `5.4055554792e-03`），t = 150 s：

| 序列 | 0.8 mm | 0.9 mm | 1.0 mm |
|---|---|---|---|
| `TS_center` | 435.086028 | **458.792185** | 452.423286 |
| `TF_center` | 436.186253 | **460.081071** | 453.684847 |
| `TS_surface` | 593.690196 | 593.394987 | 610.320985 |
| `TF_surface` | 615.758724 | 616.918394 | 622.880784 |
| `X_pct` | 1.556243 | **6.933273** | 4.571609 |

球心与转化率在 0.9 mm 上同时高于两侧（`TS_center` 比 1.0 mm 高 +6.37 K、比 0.8 mm 高 +23.71 K；
`X` 高 +2.36 / +5.38 pp），三点拟合的阶撞上限（`order p=6.00 is outside [0.5, 3]`）。补键前
（`_dx0p90_nobw`）与补键后（`_dx0p90_bw`）两次独立运行都落在 1.0 mm 之上 ⇒ 不是抖动。

同网格 A/B（只有该键不同）给出这颗键的价格：`TS_center` **+3.005526 K**、`TF_center` +3.033110 K、
`TS_surface` −0.949443 K、`TF_surface` −0.762676 K、`X` +1.014805 pp ⇒ 丢键在球心上是 **1.5× 的 2 K
容差**（足以单独改写一个 C3/C4 结论），所以那颗腿不能进斜率；但它只解释 ±3 K，0.9 mm 的 +23.7 K
凸起来自别处（机制未定，见审计 §5.22.3）。

处置：

1. §5.12 的 ax 括号（[366, 404] K）作废，只剩 3D 的 [415, 434] K 可引用；0.8 mm 上的 ax 值自身带
   ~±10 K 的网格响应（5× 容差），不是「距极限 31..70 K」。
2. `SCOPE_NOTE` 改写（3D 的 18..38 K 保留；ax 只保留单调的 `TF_surface` 13.58..29.29 K = 6.8..14.6× tol，
   其余写「非单调、不判」）。
3. **守卫在工具里**：`park6_dx_convergence.monotonicity()` 让 `report()` 在反向序列上打印
   `NON-MONOTONIC: ...` 并不给阶/极限（`--extrapolate` 也不给）；`acceptance_grid_convergence.analyse()`
   对反向格式打印 `T0 suppressed`、判决行写 `non-monotonic in dx, not judged`。噪声地板 0.05 K / 0.01 pp。
4. 新增家族配置门 `tests/core/test_park6_ax_mesh_leg_configs.py`（4 腿）：`T783_park6_dar1e7_probe150s_eqdepth*`
   的 16 个配置都必须带 `bandVolumeWeighting: solid`（`_nobw` 豁免）、`units: si`、与基腿同 `timeControl`
   与几何、且输出路径不撞车。由来正是这颗丢键的野腿与两次「同物理两条腿写进同一目录」的事故。

⇒ 判据读法不变但更硬：C5/C6 的判决是**同网格可复现性**，不是格式正确性的证书；2 K 容差比参考格式
自己的网格响应小一个量级。

复现：`.venv/Scripts/python.exe scripts/experiments/park6_dx_convergence.py --leg ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80@0.8 --leg ax0.9=runs/_axprobe/T783_ax150_eqdepth_dx0p90b@0.9 --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth@1.0 --extrapolate`
与 `.venv/Scripts/python.exe scripts/experiments/acceptance_grid_convergence.py --t 150`。

## 8.115 C5/C6 的适用范围写进 pivot 输出（2026-11-22 夜）

§8.114 之后，同网格判决（ax 0.8 mm vs 3D 0.8 mm）多了一个必须一起读的数：ax 参考腿自己的网格
响应在 0.8 / 0.9 / 1.0 mm 上是 435.086 / 458.792 / 452.423 K，跨度 23.7 K，是非单调的。判决本身
（`TS_center` +17.471 K、`X` +3.665 pp、**SAME-MESH FAIL**）不变，但它只描述这一对离散。

`scripts/experiments/lbm3d_acceptance.py pivot` 现在在判决表后固定打：

```
SCOPE: C5/C6 hold dx fixed, but the ax reference own mesh error does not vanish there:
  ax TS_center reads 435.086 / 458.792 / 452.423 K at 0.8 / 0.9 / 1.0 mm (23.7 K spread,
  and non-monotonic), 12x the 2 K tolerance (audit 5.22). A FAIL here says the two codes
  differ at THIS mesh pair; it does not locate the difference in the continuum limit.
```

复现（两条腿都在盘上）：

```
.venv/Scripts/python.exe scripts/experiments/lbm3d_acceptance.py pivot \
  --ax-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80 \
  --td-dir runs/_mesh_open/T783_3d150_dx0p80c --dx 8.0e-4 --t 150
```

两条腿的 `TS_center` / `X` 读数与 §8.94 逐位相同，只是这次轴标题下多了那段 `SCOPE`。

顺带修掉一个读取陷阱：采样器写 `<output_dir>/<case>/`，所以腿既可用采样目录寻址也可用父目录；
2026-11-21 的恢复重跑把 ax 0.8 mm 的 CSV 写进 `.../dx0p80/T783/` 之后，上面这条命令曾报
`NO TEETH: ax leg has no sampler banner`。`_sampler_dir()` 现在两种布局都接受（父目录下恰好一个
`*/TS_center_point.csv` 才下潜）。

判决与适用范围的分工写在审计 §5.23；门 `tests/core/test_lbm3d_acceptance_criteria.py`（43 腿）、
`tests/core/test_park6_dx_convergence.py`、`tests/core/test_acceptance_grid_convergence.py`、
`tests/core/test_park6_ax_mesh_leg_configs.py` 四条合跑 67 passed / 4.14 s。

## 8.116 0.9 mm 的凸起是入热、不是化学：t=25 s 就反向，整颗颗粒一起平移（2026-11-22 夜）


接 §8.114 / §8.115：ax 的 `TS_center` 在 0.8 / 0.9 / 1.0 mm 上 435.086 / 458.792 / 452.423 K。
用存能账（`scripts/experiments/park6_mesh_energy.py`）拆开看，凸起与化学无关，t = 25 s 就在：

```
leg        dx[mm]       E[J]      C_tot     V_solid    Ts_bar
ax:1.0mm    1.000    565.738    9.73000  5.1481e-06    363.14
ax:0.9mm    0.900    598.064    9.73000  5.1481e-06    366.47
ax:0.8mm    0.800    488.730    9.73000  5.1481e-06    355.23
  capacity spread across legs: 9.625e-08 (floor 1.0e-05)
  E: middle leg is +32.326 vs the first and +109.334 vs the last -- a reversal, not a trend
```

容量库存逐位相同（`C_tot` 离散 9.6e-8、`V_solid` 完全相同），所以 t = 25 s 的反向纯粹是**入热量**：
0.9 mm 比 1.0 mm 多吸 5.7 %、比 0.8 mm 多吸 22.4 %。

到 150 s 故事变成两段（`--t 25 50 150`）：`E` 在 1.0 与 0.9 之间已打平（2457.506 对 2457.622，4.7e-5），
但 0.9 的 `C_tot` 低 2.1 %（转化 6.93 % 对 4.57 %）⇒ `Ts_bar` 仍高 5.7 K；0.8 mm 两头都输（`E`
−5.6 %）。

空间上凸起是**整颗颗粒一起平移**，不是壳层局部（`park6_shell_profile.py --also-*`，t = 150 s）：
0.9 对 0.8 逐深度 `dTs` +21.59…+27.51 K、`dTg` +18.68…+27.58 K、`gap` 只动 ≤1.5 K；0.9 对 1.0
`dTs` −3.0…−6.9 K（球心最大、靠壁最小）。气固温差不变 ⇒ 抬的是整条气相温度场，与 §8.97 对
1.0→0.8 的判决同一签名。

复现：

```
.venv/Scripts/python.exe scripts/experiments/park6_mesh_energy.py --t 25 50 150
.venv/Scripts/python.exe scripts/experiments/park6_shell_profile.py \
  --ax-dir runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt --dx 8.0e-4 \
  --also-dir runs/_axprobe/T783_ax150_eqdepth_dx0p90c/ckpt --also-dx 9.0e-4 \
  --also-format ax --also-label "ax 0.9" --t 150
```

排队中的判定腿：`configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe150s_eqdepth_dx0p90_norad.yaml`
（同腿关辐射）—— `E(25 s)` 的反向若消失，载体是 `bandThickness: 1.5e-3` 与 dx 的相对相位；若仍在，
载体在气侧（入流边界层与交换面分辨）。门 `tests/core/test_park6_mesh_energy.py`（6 腿 / 0.49 s）。

## 8.117 凸起不在辐射侧：关辐射后反向更大（2026-11-22 夜）

接 §8.116。三条 ax 腿各关辐射重跑（`..._norad.yaml` 家族，其余逐键不变），t = 25 s 的存能：

| 量 | 1.0 mm | 0.9 mm | 0.8 mm |
|---|---|---|---|
| `E` 辐射开 [J] | 565.738 | **598.064** | 488.730 |
| `E` 辐射关 [J] | 318.800 | **355.831** | 243.399 |
| 辐射贡献 [J] | 246.938 | 242.233 | 245.331 |

⇒ 关掉辐射后反向**更大**（0.9 对 1.0 +11.6 %、对 0.8 +46.1 %，开辐射时 +5.7 % / +22.4 %）；
0.9 mm 拿到的辐射还是三者中最少的 ⇒ 辐射不是载体，甚至略微抵消凸起。非辐射通道占 0.9 mm 入热的
**59.5 %**。

**顺带发现一条账簿不一致**：`park6_channel_budget.py` 的体积换热项在 0–25 s 只给 `Q_ex = 0.12 J`，
而关辐射的守恒账是 355.8 J；`Q_rad = 241.63 J` 与「开−关」的 242.233 J 却吻合到 0.7 %。也就是说
账本的残差 356.31 J 其实就是那条被记成「未建模」的非辐射入热。**§5.9 的「`Q_ex` 仅 0.02 %、换热
不是载体」不能再用**，任何份额表在这条账对齐之前都不引用。

同网格 1.0 mm、t = 25 s 的格式差：3D 存 613.862 J 对 ax 565.738 J（**+8.5 %**），容量两侧逐位相同
⇒ C5/C6 的 +17.471 K 也生在化学前的入热，与 ax 自己的网格摆动同一条通道。

复现：

```
.venv/Scripts/python.exe scripts/experiments/park6_mesh_energy.py \
  --leg nr1.0=runs/_axprobe/park6_T783_ax150_norad:0.001 \
  --leg nr0.9=runs/_axprobe/park6_T783_ax150_dx0p90_norad:0.0009 \
  --leg nr0.8=runs/_axprobe/park6_T783_ax150_dx0p80_norad:0.0008 --t 25 150
```

门 `tests/core/test_park6_mesh_energy.py`（7 腿 / 0.36 s）含 `test_the_reversal_survives_with_radiation_off`。

## 8.118 固相入热账簿：源项闭合，三分之一从输运算子进来（审计 5.26）

`scripts/experiments/park6_channel_budget.py` 新增 `--dense LABEL=DIR:dx` 与 `--sources LABEL=DIR:dx`。
稠密腿 = `configs/park6_ax_dar1e7_2026-11-02/T783_park6_dar1e7_probe5s_eqdepth_ckpt0p1.yaml`
（parity 1.0 mm 腿只改 `endTime 5.0`、`checkpoint.interval 0.1`，输出 `runs/_axprobe/T783_ax5s_eqdepth`，
51 帧，CPU 约 1 min）。

```
python scripts/experiments/park6_channel_budget.py \
    --dense ax5s=runs/_axprobe/T783_ax5s_eqdepth/ckpt:0.001
python scripts/experiments/park6_channel_budget.py \
    --sources ax5s=runs/_axprobe/T783_ax5s_eqdepth/ckpt:0.001
```

0 -> 5 s：`dE = +98.802 J`，`Q_ex = +22.469 J`（22.7 %），`Q_rad = +49.712 J`（50.3 %），残差 26.621 J
（26.9 %）。`--sources` 在 t=5 s 给 `TS_dS` 侧 15.43 J/s = 换热 5.543 + 辐射 9.89，rest **-0.00**：求解器
写进固相温度的量就是这两条闭式，没有第三项。

但按帧差分的 `dE/dt` 是 26.2 J/s（4.6..5.0 s，稳定 0.1 %）⇒ 源项只解释 **66 %**，剩下 34 % 从 `TS` 的
输运算子进来（气固界面处标量 stream/equilibrium 把气相温度带进固相格，不写 `dS`）。这条通道在 3D 是
立方格、ax 是柱面环格，是 C5/C6 的候选载体。

标尺陷阱：`Trange = [250, 2300]` 是带的两端，`V_SCALE = 2050` 不是 2300（我改错过一次，全部焦耳高 12 %）。
新门 `tests/core/test_park6_channel_budget.py`（5 passed / 0.33 s）直接读孪生配置的 `normalize.Trange` 钉住它。

## 8.119 输运通道在第一类量上就是「同 dx 差 5–9 pp、随加密缩三分之一」（审计 5.27）

`park6_channel_budget.py` 新增 `--windows LABEL=DIR:dx`：逐区间把固相焓升拆成
「求解器写进 `TS_dS` 的部分」与「其余部分」——后者就是气固界面处标量输运直接把气相焓带进固相格、
从不写 `dS` 的那条通道。同一批帧上它必须与 `--dense` 互相求和一致（门里有腿钉住）。

### 同 dx = 1.0 mm（归档 25 s 帧）

| 窗口 [s] | 3D `dE/dt` | 3D `dS-side` | 3D transport | ax `dE/dt` | ax `dS-side` | ax transport |
|---|---|---|---|---|---|---|
| 0–25 | 24.554 | 11.392 | **13.162（53.6 %）** | 22.629 | 11.719 | 10.910（48.2 %） |
| 25–50 | 22.717 | 11.943 | 10.775（47.4 %） | 20.914 | 12.664 | 8.250（39.4 %） |
| 50–75 | 19.432 | 10.381 | 9.050（46.6 %） | 18.321 | 11.228 | 7.093（38.7 %） |
| 75–100 | 16.052 | 8.944 | 7.107（44.3 %） | 15.856 | 9.958 | 5.897（37.2 %） |
| 100–125 | 11.213 | 7.316 | 3.897（34.8 %） | 12.708 | 8.623 | 4.085（32.1 %） |

累计 0–150 s：`dE` 2457.506（ax）/ 2461.337（3D）——只差 0.16 %；但 `Q_ex` 319.131（13.0 %）对
226.672（9.2 %）、输运残差 925.768（37.7 %）对 1076.912（43.8 %）。**同样的总热量，从哪条通道进来不同。**

### 加密把这条通道砍掉三分之一

ax 的两条 1 s 帧距 5 s 腿，4–5 s 窗：1.0 mm `dE/dt` 23.313 / `dS-side` 15.455 / 输运 7.858（33.7 %）；
0.8 mm 20.183 / 15.078 / **5.105（25.3 %）**。加密时换热项只降 2.4 %，输运项降 **35 %**。
⇒ ax 的网格敏感度几乎全在这条通道上（标量界面处的数值扩散），与 §8.109 的「整颗颗粒一起平移、
`gap` 不变」互相印证。比值 5.105/7.858 = 0.650 对 (0.8/1.0)² = 0.640（差 1.6 %），换热项比值 0.976——两点不足以定阶，但与「界面数值扩散 ∝ dx²」相容，与「系数/几何变了」不同向。

### 读法与边界

- 25 s 帧距只够看趋势，末窗（125–150 s）3D 读数 −0.923 J/s 是降温 + 粗梯形噪声，不引用；
- 要把 C5/C6（+17.471 K / +3.665 pp @ 0.8 mm）的归因做实，还差 3D 侧的同帧距读数：两条 3D 5 s 腿
  （`configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe5s_ckpt1p0.yaml`、
  `..._probe5s_dx0p80_ckpt2p5.yaml`）已排在 GPU 空档；判据是「3D 加密时输运份额降不降」。

复现：

```
python scripts/experiments/park6_channel_budget.py \
    --windows ax1.0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001 \
    --windows 3d1.0=runs/park6_six/T783_3d150/ckpt:0.001 \
    --windows ax1.0d=runs/_dens/T783_ax5s/ckpt:0.001 \
    --windows ax0.8d=runs/_dens/T783_ax5s_dx0p80/ckpt:0.0008
python scripts/experiments/park6_channel_budget.py \
    --dense ax1.0slow=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001 \
    --dense 3d1.0slow=runs/park6_six/T783_3d150/ckpt:0.001
```

## 8.120 界面接触面积：同 dx 下 3D 多 19 %，但面积不解释网格响应（审计 5.28）

§8.119 的输运通道要有「几何载面」才成立。新探针 `scripts/experiments/park6_interface_area.py`
把气固界面数出来：数每一个 gate 格（`0 < solid < 1`）与纯气格相邻的面，按格式各自的离散几何给面积
（3D 每面 `dx²`；ax 径向面 `2πr_face·dx`、轴向面 `2πr_c·dx`，0 号行不产生穿过 r=0 的面）。

### 三条腿（t=0 与 t=25 s 逐位相同——25 s 内固相还没被烧掉）

| 腿 | 接触面积 [m²] | `V_solid` [m³] | `A/V` [1/m] | 面积比（对 ax 1.0） |
|---|---|---|---|---|
| ax 1.0 mm | 2.8086e-03 | 5.1481e-06 | 5.4555e+02 | 1.0000 |
| 3D 1.0 mm | **3.3540e-03** | 5.1481e-06 | 6.5150e+02 | **1.1942** |
| ax 0.8 mm | 2.7344e-03 | 5.1481e-06 | 5.3115e+02 | 0.9736 |

第一条读法：**同一个 dx、同一个 `V_solid`（逐位相同），3D 解析出的接触面多 19.4 %**。这不是几何输入
不同——两条腿的 `Σ exchangeSurface·V` 都是 8.580247e-01（§8.111）——而是「球壳贴在立方格上」与
「球壳贴在柱面环格上」离散出来的面不同：立方格用更多小面去逼近同一个球面。

第二条读法同样重要：**ax 加密几乎不动面积**（1.0→0.8 mm 只降 2.6 %，球面积是固定的，粗网格的阶梯
高估在两种分辨率上差不多），但 §8.119 里 ax 的输运通道降了 35 %。⇒ 面积解释**格式差**，不解释
**网格响应**；后者是每个面上的泄漏强度（标量界面处的数值扩散），两件事必须分开说。

### 与逐窗输运速率的对照

| 窗口 [s] | 3D [J/s] | ax [J/s] | 3D/ax | 面积比 |
|---|---|---|---|---|
| 0–25 | 13.162 | 10.910 | **1.206** | 1.194 |
| 25–50 | 10.775 | 8.250 | 1.306 | 1.194 |
| 50–75 | 9.050 | 7.093 | 1.276 | 1.194 |
| 75–100 | 7.107 | 5.897 | 1.205 | 1.194 |
| 100–125 | 3.897 | 4.085 | 0.954 | 1.194 |

首窗与 75–100 s 窗跟面积比只差 1 %，中间两窗高 7–9 %（3D 的气固温差在这些深度更大），末窗是噪声。
能负责的说法是：**同 dx 下 3D 多送的那部分输运热，量级由接触面积决定（±8 %），剩余差异来自两侧温差**。
不把它写成等式。

### 预注册（3D 稠密腿出读数后按此判）

- **P1**：`A(3D, 0.8)/A(ax, 0.8)` 与 `A(3D, 1.0)/A(ax, 1.0) = 1.194` 相差 ≤0.03；
- **P2**：`transport(3D, 0.8)/transport(ax, 0.8)` 落在 [1.10, 1.30]；落空即说明 3D 的界面泄漏对网格的
  响应与 ax 不同，那正是 C5/C6 残差的载体。

门 `tests/core/test_park6_interface_area.py`（7 腿 / 0.47 s）：单 gate 立方 6 面、gate/气角色互换不变、
`solid == 1` 不算 gate、ax 环形面解析式、0 号行不漏面、CLI 两条拒绝路径、本机两条 1.0 mm 腿的 1.194
回归（`runs/` 不入库，缺失则 skip）。变异（`hit` 改成 `gate_a & gas_a`）⇒ 5 腿红。

复现：

```
python scripts/experiments/park6_interface_area.py \
    --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:ax \
    --leg 3d1.0=runs/park6_six/T783_3d150/ckpt:0.001:3d \
    --leg ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80/ckpt:0.0008:ax
```

## 8.121 0.9 mm 的凸起就是界面输运通道：显式源项三网格一致到 0.2 %（审计 5.29）

§8.116 把 0.9 mm 的凸起定在「化学点火之前、整颗颗粒一起平移」，机制留着三个候选（球面体素化相位、
径向闭包子步未武装、轴行极点）。§8.119 的逐窗通道账一出来，这条就不用猜了。

### 0–25 s 窗口（25 s 帧距）

| 腿 | `dE/dt` [J/s] | `dS-side` [J/s] | transport [J/s] | 份额 |
|---|---|---|---|---|
| ax 1.0 mm | 22.629 | 11.719 | 10.910 | 48.2 % |
| ax 0.9 mm | 23.922 | 11.697 | **12.224** | 51.1 % |
| ax 0.8 mm | 19.549 | 11.724 | 7.825 | 40.0 % |

显式源项（体积换热 + 辐射 = 求解器写进 `TS_dS` 的那部分）三网格是 **11.719 / 11.697 / 11.724**，
相对离散 **0.23 %**——建模的那部分物理已经收敛。全部网格敏感度在残余的输运通道上，而且它**非单调**：
10.910 → **12.224** → 7.825。

### 凸起能逐焦耳算出来

| 腿 | 输运速率差 [J/s] | 预测 ΔE(25 s) [J] | 实测 ΔE(25 s) [J] | 偏差 |
|---|---|---|---|---|
| ax 0.9 vs 1.0 | +1.314 | **+32.85** | **+32.326** | 1.6 % |
| ax 0.8 vs 1.0 | −3.085 | **−77.13** | **−77.008** | 0.2 % |

=> 0.9 mm 的凸起与 0.8 mm 的下沉都由「界面输运通道的速率」解释完，不需要体素化相位、子步未武装、
轴行极点这些额外机制。非单调性（0.9 mm 是局部最大）来自球壳在 0.9 mm 网格上被阶梯化的方式——
不是时间积分、不是化学，也不是辐射（§8.117 已排除）。

### 累计账（0–150 s）

| 腿 | `dE` [J] | `Q_ex` [J] | `Q_rad` [J] | transport [J] |
|---|---|---|---|---|
| ax 1.0 mm | 2457.506 | 319.131（13.0 %） | 1212.607（49.3 %） | 925.768（37.7 %） |
| ax 0.9 mm | 2457.622 | 342.535（13.9 %） | 1195.030（48.6 %） | 920.057（37.4 %） |
| ax 0.8 mm | 2319.546 | 355.875（15.3 %） | 1264.668（54.5 %） | **699.002**（30.1 %） |

累计输运与早期速率同序（0.9 与 1.0 几乎相同、0.8 掉 24 %）；累计显式源项在后期分开（0.8 的 `Q_ex`
+11.5 %、`Q_rad` +4.3 %），那是颗粒更热后的反馈，不是离散化差。

### 与 C5/C6 的关系（数量级检验，不是证明）

0.8 mm 上 3D 比 ax 多存 +132.50 J。若通道的格式差就是接触面积比 1.1942（§8.120），预测
(1.1942−1)·699.002 = **+135.8 J**，与实测差 2.4 %。但同一算式在 1.0 mm 上预测 +179.8 J 而实测只有
+3.83 J——1.0 mm 上 3D 的 `Q_ex`（−92.5 J）与 `Q_rad`（−54.9 J）把差额抵消了。⇒ 这条算术不足以当
机制证明，只给出 P2 的定量目标：若 3D 在 0.8 mm 的通道确实是 1.19 倍，150 s 累计输运应约 834 J，
存能差就是 +135 J。3D 稠密腿（§8.120 的 P1/P2）是唯一判据。

复现：

```
python scripts/experiments/park6_channel_budget.py \
    --windows ax1.0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001 \
    --windows ax0.9=runs/_axprobe/T783_ax150_eqdepth_dx0p90c/ckpt:0.0009 \
    --windows ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt:0.0008
python scripts/experiments/park6_channel_budget.py \
    --dense ax0.9=runs/_axprobe/T783_ax150_eqdepth_dx0p90c/ckpt:0.0009 \
    --dense ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt:0.0008
```

## 8.122 速率 = 面积 × 单位面积速率：格式差在面积，网格响应在泄漏强度（审计 5.29.5）

把 §8.120 的面积与 §8.121 的输运速率并到一张表（ax 三条腿，t=0 帧，`V_solid` 逐位相同）：

| 腿 | 接触面积 [m²] | 面积比 | 输运速率 [J/s]（0–25 s） | 速率比 | 单位面积速率 [J/(s·m²)] |
|---|---|---|---|---|---|
| ax 1.0 mm | 2.8086e-03 | 1.0000 | 10.910 | 1.0000 | 3884 |
| ax 0.9 mm | **2.8908e-03** | **1.0293** | **12.224** | **1.1204** | 4229（+8.9 %） |
| ax 0.8 mm | 2.7344e-03 | 0.9736 | 7.825 | 0.7172 | 2862（−26 %） |

**面积本身也在 0.9 mm 取局部最大**——和输运同向，这坐实了「凸起是球壳在该网格上的阶梯化方式」。
但它不是比例因子：0.9 mm 面积只多 2.9 % 而输运多 12.0 %，0.8 mm 面积只少 2.6 % 而输运少 28.2 %。
拆成 `速率 = 面积 × 单位面积速率` 之后两件事分开：面积是**几何**（格式相关、随网格非单调），
单位面积速率是**泄漏强度**（随网格变化大，格式无关——见下）。

同一张尺子量格式差（1.0 mm 同 dx）：3D 13.162 J/s ÷ 3.3540e-03 m² = **3924**，ax 10.910 ÷ 2.8086e-03
= **3884**，差 **1.0 %**。⇒ 同一网格上两个格式的**单位面积输运速率一样**，格式差几乎全部由离散出来的
接触面积（1.1942×）承担；网格响应则主要落在单位面积速率上（0.9 mm +8.9 %、0.8 mm −26 %）。

这也说明 §8.121 的「逐焦耳对账」为什么只在 0.8 mm 成立：它默认单位面积速率格式无关，那只在**同一 dx**
上成立（1.0 % 内），而两侧累计输运里已经混进不同的时间演化。

复现：

```
python scripts/experiments/park6_interface_area.py \
    --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:ax \
    --leg ax0.9=runs/_axprobe/T783_ax150_eqdepth_dx0p90c/ckpt:0.0009:ax \
    --leg ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt:0.0008:ax --t 0
```

## 8.123 验收电池不再静默变小：任何一条腿读不出数就整体拒绝（审计 §1）

`measure` / `finalize` 原先把「没读到数的腿」当作跳过：四条腿的电池里丢掉一条，剩下的三条（1 条 ax +
2 条 3D）仍然能括住零交点，`check` 会把它当成一个更小的电池照判，**甚至可能印 ACCEPTED**——而丢掉的
那条恰好可能是失败的那条。2026-11-22 之前就是这个行为。

现在 `measure` 收集完所有腿后先看 `missing`：非空就打印

```
NO TEETH: 3d:0.80mm produced no reading at t=150 s; the table was left untouched
  (a battery table that silently drops a leg would be judged as if the battery were smaller)
```

并 exit 2，**一个字节都不写底账**。门 `tests/core/test_lbm3d_acceptance_criteria.py` 增一条腿：三条腿里
丢掉未完成的那条必须被拒、拒绝文案点名该腿、预置的哨兵底账逐字不变；变异（把 `missing` 守卫短路成
`if False`）⇒ 该腿红。全门 **44 passed / 1.53 s**。

这条守卫对长跑特别重要：验收腿本身要跑几个小时，而中途跑一次 `finalize` 正是最容易「表被悄悄改小」的
时刻。
## 8.124 P1 判读：0.8 mm 上 3D 仍多 19.9 % 接触面积（审计 5.28.4）

§8.120 量出同 dx 1.0 mm 下 3D 的气固接触面积比 ax 多 19.4 %（`A/V` 6.515e+02 对 5.455e+02），并预注册了
P1/P2。P1 只要 `solid` 场，所以不必等稠密腿——`t=0` 帧就够（1.0 mm 两条腿的 `t=0` 与 `t=25 s` 面积逐位相同）：

| 腿 | 接触面积 [m²] | `A/V` [1/m] | 对 ax 1.0 |
|---|---|---|---|
| ax 1.0 mm | 2.8086e-03 | 5.4555e+02 | 1.0000 |
| ax 0.9 mm | 2.8908e-03 | 5.6152e+02 | **1.0293** |
| ax 0.8 mm | 2.7344e-03 | 5.3115e+02 | 0.9736 |
| 3D 1.0 mm | 3.3540e-03 | 6.5150e+02 | 1.1942 |
| 3D 0.8 mm | 3.2794e-03 | 6.5537e+02 | 1.2013 |

`A(3D,0.8)/A(ax,0.8) = 1.1994`（预注册 1.194 ± 0.03）⇒ **P1 PASS**。两条边界：3D 0.8 腿只剩 t=144 s 帧
（`V_solid` 已缩 2.8 %；按 `A ∝ V^(2/3)` 补回去是 1.2226，仍贴边 PASS）；加密方向上两侧都在收面积
（3D ×0.9777、ax ×0.9736），所以那 19–20 % 是**离散差**，不会因两边同时加密而消失。

ax 阶梯非单调（0.9 > 1.0 > 0.8，体素相位），但只 ±3 %，解释不了 §8.121 的 0.9 mm 焓凸起（+12 %）。
P2（`transport(3D,0.8)/transport(ax,0.8) ∈ [1.10,1.30]`）仍等两条 3D 稠密腿。

复现：

```
.venv/Scripts/python.exe scripts/experiments/park6_interface_area.py --t 0 \
  --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth:0.001:ax \
  --leg ax0.9=runs/_axprobe/T783_ax150_eqdepth_dx0p90c:0.0009:ax \
  --leg ax0.8=runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck:0.0008:ax \
  --leg td1.0=runs/park6_six/T783_3d150:0.001:3d \
  --leg td0.8=runs/_mesh_open/T783_3d150_dx0p80c:0.0008:3d
.venv/Scripts/python.exe -m pytest tests/core/test_park6_interface_area.py -q   # 9 passed
```
## 8.125 把输运通道按深度拆开：格式差 85 % 落在壳层账簿（审计 5.30）

`park6_channel_budget.py --bands LABEL=DIR:dx[:fmt]` 把 §8.119 的通道账再拆一层：逐格同一个
`solver_capacities` + `exchange_heat` + 辐射代数，按**到球心距离**分 1 mm 箱，给每箱 `dE`（固相焓升）、
`dS`（建模源项）、`transport = dE − dS`。所有帧参与积分（与 `--dense` 同一个梯形）。

箱和逐位等于全局账（这是判据的一部分）：

| 腿 | Σ `dE` | Σ `dS` | Σ transport | `--dense` 三列 |
|---|---|---|---|---|
| 3D 1.0 mm | 2461.337 | 1384.426 | 1076.912 | 2461.337 / 1384.426 / 1076.912 |
| ax 1.0 mm | 2457.506 | 1531.738 | 925.768 | 2457.506 / 1531.738 / 925.768 |

三条读法：

1. **内区 0–11 mm 每 cm³ 只高 2–7 %**，比例从球心向外单调降（1.065 → 1.023）。19 % 的接触面积比是
   「界面在哪儿」，这条量的是「热落在哪儿」。
2. **151 J 的输运差只有 23 J 在内区**（1434.4 对 1411.4，+1.6 %），**128 J（85 %）在最外三箱**：
   那三箱 `dS` 是 ax 1413.0 对 3D 1267.5 J——ax 把建模换热更多放在 11–12 mm（530.1 对 330.5），3D 放在
   13–14 mm（61.1 对 10.5）。这就是 §8.111 的「同 dx ≠ 同几何实现」（立方格 vs 柱面环格的壳层 ±15 %）。
3. **焓升分布整体内移一格**：3D 在 11–12 mm 是 528.0（ax 469.4）、12–13 mm 367.3（ax 455.4）；总焓
   几乎相同（+0.16 %）而 3D 把约 90 J 从最外壳搬到次外壳。

对 C5/C6 的意义：候选载体再削掉一个——**不是「3D 内区泄漏更强」**（内区只差 1.6 %），同 dx 的差主要来自
球壳被离散成什么样。0.8 mm 的 P2 仍要两条 3D 稠密腿（排在 T879 0.66 mm 验收腿之后）。

复现：

```
.venv/Scripts/python.exe scripts/experiments/park6_channel_budget.py \
  --bands td1.0=runs/park6_six/T783_3d150:0.001:3d \
  --bands ax1.0=runs/_axprobe/T783_ax150_eqdepth:0.001:ax
.venv/Scripts/python.exe -m pytest tests/core/test_park6_channel_budget.py -q   # 11 passed
```
## 8.126 P2 的数值预注册：1.21（2026-11-22）

§5.30.3 只给了 P2 的带 `[1.10, 1.30]`；这里在 0.8 mm 稠密 3D 数据到盘之前把点值也钉住（审计 §5.31）。
两条互相独立的算法给出同一个数：

- 路径一：同 dx 1.0 mm 的输运比 1.2064 × 面积比之比 `1.1994/1.1942` ⇒ **1.2116**；
- 路径二：面积比 1.1994 × 每单位面积强度比 1.0103 ⇒ **1.2117**。

预测 `transport(3D,0.8)/transport(ax,0.8) = 1.21 ± 0.02`；否证条件三条（出带 / 带内偏离 >0.05 /
抽掉面积后每单位面积强度相差 >15 %）写在审计 §5.31。

复现（两条 5 s 稠密腿到盘后）：

```
.venv/Scripts/python.exe scripts/experiments/park6_channel_budget.py \
  --windows 3d=runs/_dens/T783_3d5s_dx0p80:0.0008 \
  --windows ax=runs/_dens/T783_ax5s_dx0p80:0.0008
```
## 8.127 `--per-area`：把输运通道除以接触面积（2026-11-22）

P2 的否证条件「抽掉面积后每单位面积强度相差 >15 %」现在是一个命令（审计 §5.31.1）：

```
.venv/Scripts/python.exe scripts/experiments/park6_channel_budget.py \
  --per-area ax=runs/_axprobe/T783_ax150_eqdepth:0.001:ax \
  --per-area 3d=runs/park6_six/T783_3d150:0.001:3d
```

1.0 mm 孪生腿（逐窗 J/(s·m²)）：ax 3884.5 / 2937.4 / … / 280.2；3D 3924.3 / 3212.4 / … / −275.2；
时间加权比值 `transport x1.1633`、`contact x1.1942`、`per-area x0.9741`。

两条读法：（1）首窗 per-area 只差 **1.0 %**、全腿差 **−2.6 %** ⇒ 漏热强度本身随时间衰减，
「per-area 与格式无关」只在同一窗口内成立；（2）P2 的实际测量协议是 5 s 稠密腿，而 1.21 那个点值来自
0–25 s 窗 ⇒ 预注册拆成协议无关的两条：`R(0.8)/R(1.0) = 1.1994/1.1942 = 1.0044` 落在 `[0.90, 1.10]`，
且同一窗口的 per-area 比在 1.0 与 0.8 之间漂移 ≤15 %。

门 `tests/core/test_park6_channel_budget.py` 15 passed（新增面积口径与 `park6_interface_area` 对齐腿、
per-area = transport/area 腿、单帧拒绝腿、未知格式腿；两条变异各自变红）。
**补充（同日，审计 §5.31.2）**：把 `--per-area` 跑到 ax 自己的三条腿上，同一协议（0–25 s 窗）得到
3884.5（1.0 mm）/ 4228.8（0.9）/ 2861.5（0.8）J/(s·m²)，**跨网格最多差 1.48×**，而 `dS-side` 三项只差
0.23 % ⇒ per-area 强得像体素相位、不像物理。

所以 P2 的窄带（±10 %）在噪声里判不出东西：可判部分只剩「同一 dx 上两格式的 per-area 比」，1.0 mm 是
 **1.0103**（1.0 %），0.8 mm 的容差必须放到 `[0.75, 1.30]` 且落带内不算支持、只有出带才是求解器信号。
C5/C6 的收口因此只靠 §5.28（面积 1.1942×）+ §5.30（85 % 差异在壳层）+ §5.31.1 的同 dx 读数。

### 8.128 接触面积比在 0.2 mm 上仍 1.17：同网格判据带的是几何项（审计 §5.32）

§5.28 量到同 dx 下 3D 的气固接触面积比 ax 多 19.4 %，§5.31.1 量到单位面积输运强度两格式互差 1.0 %。两个数只能拼出「1.0 mm 上 transport 比 1.1633 = 1.1942 × 0.9741」。要让这条链对 C5/C6 有判决力，还得知道**面积比会不会随加密放松**。

新探针 `scripts/experiments/park6_contact_area_ladder.py`：用加载器同一份解析占用（`src/LBM/GEO/_volume_fraction.py`）在任意 dx 上重建 solid，再数同一套 gate↔gas 面。`--fast` 只判「可证全满 / 可证全空 / 切格」三类，跳掉盒-球积分——接触判据只读类别，所以面积逐位相同（1.0 / 0.8 mm 两档 `--fast` 与精确路径同为 3.3360e-03 / 3.2870e-03）。

| dx [mm] | A_3D [m²] | A_ax [m²] | A_3D/A_ax | A_3D/A_sph | A_ax/A_sph |
|---|---|---|---|---|---|
| 1.000 | 3.3360e-03 | 2.8086e-03 | 1.1878 | 1.6459 | 1.3857 |
| 0.800 | 3.2870e-03 | 2.7505e-03 | 1.1951 | 1.6218 | 1.3571 |
| 0.660 | 3.2330e-03 | 2.7972e-03 | 1.1558 | 1.5951 | 1.3801 |
| 0.500 | 3.1875e-03 | 2.7300e-03 | 1.1676 | 1.5727 | 1.3470 |
| 0.300 | 3.1239e-03 | 2.6883e-03 | 1.1620 | 1.5413 | 1.3264 |
| 0.200 | 3.0953e-03 | 2.6525e-03 | 1.1669 | 1.5272 | 1.3087 |

读法三条：① 比值在 0.2–1.0 mm 之间摆 1.146–1.195，无下行趋势（0.3 mm 只走到 1.162，比 1.0 mm 细 3.3 倍）；② 两侧绝对值都没收敛，0.2 mm 上 A/A_sph 仍 1.53 / 1.31；③ 合成阶梯逐档对得上归档腿（ax 1.0 mm 逐位相同，其余差 0.2–0.6 %）。

所以 C5/C6 的 +17.471 K 里始终夹着 ~17 % 的几何项，它在可及网格上不会消失 ⇒ C5/C6 留作诊断，验收仍用 C1–C4 的跨网格括号。界面上那条**未建模的标量输运泄漏**（占固相焓升 34–44 %，§5.26）另立 OI-14。

复现：

```
python scripts/experiments/park6_contact_area_ladder.py --fast --dx 0.001 --dx 0.0008 --dx 0.0005 --dx 0.0003
```

门：`tests/core/test_park6_contact_area_ladder.py`（快道 3 passed / 3.40 s，慢道 2 腿）。

### 8.129 879 K 电池跑满：温度列过，转化率列不过

审计 §5.1 预注册的高温电池在 2026-11-22 11:53 跑满四条腿（0.66 mm 腿 2.9 M 格、分段驱动、接缝 clean）。
表 `lbm3d_acceptance_legs_T879.csv`，报表 `acceptance_report_T879.md`。

| 腿 | dx [mm] | TS_center [K] | TF_surface [K] | X [%] |
|---|---|---|---|---|
| ax:1.0mm | 1.00 | 503.270 | 656.043 | 40.031 |
| 3d:1.0mm | 1.00 | 512.095 | 844.740 | 53.135 |
| 3d:0.80mm | 0.80 | 503.649 | 793.811 | 48.244 |
| 3d:0.66mm | 0.66 | 497.717 | 716.859 | 45.125 |

判决（`finalize --battery t879`，rc=1）：C1/C2 TS_center PASS（+8.824 → −5.554 K、零点 0.791 mm）、
C3 PASS（+0.379 K = 19 % 容差）、**C1/C2 X FAIL**（+13.104 → +5.094 pp 同号、括号内无零点）、
**C4 FAIL**（+8.213 pp = 548 %）。

三条读法：① 温度列与 783 K 同构（零点 0.791 mm 在括号内）；② 转化率列单调但不翻（每 1.0→0.66 mm 掉 61 %，
按该斜率外推零点在 dx ≈ 0.35 mm，只是方向指示）；③ 表面温度列本来就不判：879 K 的 1 mm 3D `TF_surface` 已到 844.7 K，
超过 783 K 进气温度（点火脉冲期气相被自身反应热加热），0.66 mm 又掉到 716.9 K（≈ −211 K/mm）⇒ L18 在高温端更极端。

复现：

    .venv/Scripts/python.exe scripts/experiments/lbm3d_acceptance.py finalize --battery t879
    .venv/Scripts/python.exe scripts/experiments/lbm3d_acceptance.py report --table tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs_T879.csv --out tests/docs/experiments/park6_3d_2026-11-01/acceptance_report_T879.md

### 8.130 OI-14 的机制：标量算子守恒温度、不守恒焓

均匀多孔夹具两臂（`scripts/experiments/interface_leak_uniform_porous.py`，10³ 格、AB、无流动/辐射/化学）：
均匀容量时 `dE/booked` = 0.9566（容量乘孔隙时 0.9534）⇒ 算子在该介质里守恒；把一半域写成
`solid = 1e-6`（交换门仍是 `solid > 0`，容量小 6 个数量级）后 `dE` = +10.565 J 而 booked = +3.80e-03 J，
比 **2783**、99.96 % 未记账。

机制：标量求解器解的是仿射 S（温度），扩散系数却按 1/rhos 放大 ⇒ 容量台阶上的温度梯度通量不受源项送达能量
约束。park6 1.0 mm、t = 25 s 的普查（`Σ cp_s·rhos·V = 9.730 J/K`）：`solid ≤ 0.05` 的 768 格只持 **0.26 %** 容量，
Ts 均值 454.80 K，比主体（`solid > 0.2`，98.58 % 容量，370.51 K）高 84 K；它们离气温（499.21 K）还差 45 K。
3D/ax 接触面积 1.194 与输运通道比 1.163 一致到 2.6 % ⇒ OI-14 按接触面积记账，也是 C5/C6 不能当判据的原因。

门：`tests/scalar/test_scalar_capacity_gradient_leak.py`（slow，2 passed / 13.66 s；均匀臂 0.90–1.10、台阶臂 > 100）。
修法（未做，需预注册）：交换门加固体分数地板，或标量输运按焓加权。

### 8.131 容量台阶夹具的更正：2783 属于「面积均匀」，park6 排列只漏百分之一量级

§8.130 的 `skin` 臂把建模换热面积写成均匀的 1e3，而 park6 的 `exchangeSurface` 与固相分数成正比
（`1e5 × occupancy`）。给 `interface_leak_uniform_porous.py` 加 `prop_area`（面积 ∝ solid）、`derived`
（D = k/(rhos_ref·cp)）与 `--h-mult` / `--steps` / `--skin-solid` 后重测：

| 臂 | 面积 | D | skin 固相 | 步 | Ts 终 [K] | dE/booked |
|---|---|---|---|---|---|---|
| off | 均匀 | 恒定 | — | 20 | 305.007 | 0.9566 |
| skin | **均匀** | 恒定 | 1e-6 | 20 | 521.317 | **2783.35** |
| skin_prop | ∝solid | 恒定 | 1e-6 | 20 | 305.007 | 0.9497 |
| skin_prop_derived | ∝solid | derived（重播 rhos_ref） | 1e-6 | 20 | 305.007 | 0.9514 |
| skin_prop h100 | ∝solid | 恒定 | 1e-6 | 20 | 305.493 | 0.9989 |
| skin_prop_derived h100 | ∝solid | derived（重播） | 1e-6 | 20 | 305.493 | 1.0308 |
| skin_prop h100 | ∝solid | 恒定 | 0.05 | 20 | 305.478 | 0.9896 |
| skin_prop h100 | ∝solid | 恒定 | 0.05 | 60 | 305.985 | 1.0251 |
| skin_prop_derived h100 | ∝solid | derived（重播） | 0.05 | 20 | 305.478 | 0.9928 |
| skin_prop_derived h100 | ∝solid | derived（重播） | 0.05 | 60 | 305.985 | 1.0459 |

读法：① 只有「面积均匀 + 低容量格」会造出 2783（交换在那一格饱和，`dT →` 全部气固温差，记账被该格
`cp·rhos` 封顶）；面积 ∝ solid 时 `dT = Q/C` 不再饱和，同一 1e6 倍台阶只读到 0.95。② 泄漏仍在，但单位 ΔT
的量级是百分之一，且随 ΔT 与步数累积（C 比 10、hA ×100：20 步 1.0 %、60 步 2.5–4.6 %）。③ 探针自身坑：
`rhos_ref` 在 `init_simulation()` 末播种，夹具却在那之后写 `solid/rhos` ⇒ derived 臂原先读到默认密度；
补 `s._seed_rhos_ref()` 后 1.0976/1.1848 回落到 0.9928/1.0459。

### 8.132 帧差里的容量簿记：输运份额去掉它之后不再衰减

`park6_channel_budget.py --windows` 现在把帧差拆成 `dE = dT + dC + 进入 − 退出`（残差 ≤1e-12）并多打两列
（`dC/dt`、`transp_dT`、新份额）。1.0 mm 孪生腿：

| 腿 | 窗口 [s] | dE/dt | dS-side | dC/dt | transp_dT | 旧份额 | 新份额 |
|---|---|---|---|---|---|---|---|
| ax | 0–25 | 22.629 | 11.719 | 0.000 | 10.910 | 48.2 % | 48.2 % |
| ax | 125–150 | 7.842 | 7.055 | -3.209 | 3.996 | 10.0 % | **36.2 %** |
| 3D | 0–25 | 24.554 | 11.392 | 0.000 | 13.162 | 53.6 % | 53.6 % |
| 3D | 125–150 | 4.460 | 5.383 | -6.020 | 5.097 | -20.7 % | **48.6 %** |

全窗见审计 §5.36。要点：ax 36.2–48.2 %（均值 39.6）、3D 46.1–53.6 %（均值 48.1），同刻格式差稳定
+5.4…+12.4 pp（均值 +8.5），与接触面积比 1.194 同量级；旧表的「衰减」与末窗负值全是 `dC`（末窗 ax −159.3 J、
3D −292.5 J）。累计 `E(t)−E(0)` 与逐窗 `dE` 之和差 110.8 / 216.0 J，引用累计份额时必须注明用哪种账。

下一步已预注册（审计 §5.37，P3）：把固相导热改成焓加权（面通量 `k_face·ΔT`、更新除以本格 `C_i`），
三格式同改；判据 = 夹具全部 1.00 ± 0.02、park6 `transp_dT` <10 % 且格式差 <3 pp、C1–C4 重测。

复现：

```
python scripts/experiments/interface_leak_uniform_porous.py skin_prop --h-mult 100 --steps 60 --skin-solid 0.05
python scripts/experiments/park6_channel_budget.py --windows ax=runs/_axprobe/T783_ax150_eqdepth:0.001 \
    --windows 3d=runs/park6_six/T783_3d150:0.001
```

门：`tests/scalar/test_scalar_capacity_gradient_leak.py` 4 passed / 25.84 s（slow）、
`tests/core/test_park6_channel_budget.py` 17 passed / 0.55 s。

### 8.133 两个「假 ax 专属键」归口（2026-11-22）

`diffusivityDensity`（`reference`/`instantaneous`）与 `capacityReference` 原先只放行 ax，理由是
「2D/3D have no rhos_ref」；两个格式其实早就有该字段（3D 还入了 ckpt），消费端也在共享核里。
归口后三格式都接受，默认 `reference` 逐位不变。审计 §5.38/§5.38.1 有表与三个坑。

门：`tests/core/test_solid_diffusivity_density_book.py` 6 passed / 6.60 s（3 AST + 1 代数 + 2 真编译）。

### 8.134 `ti.static` 两支必须各自写全值（3D 5 s 腿的 `TaichiNameError`）

分母写成「两支各赋 `dens`、块后算 `D`」时 AST 门全绿，3D 腿一编译就
`TaichiNameError: Name "dens" is not defined`；改成两支各自把 `D` 写全即通过。
另外两条：Taichi 编译期从磁盘读源码 ⇒ 进程活着时别改 Taichi 模块（会把行号编错）；
本机无 Taichi offline cache ⇒ 3D 腿的 12 min 静止是编译，不是死锁。

## 8.135 P3 路线 A 被证伪：容量梯度源项在壳层奇异（审计 §5.39）

审计 §5.37 预注册的修法是「给固相温度方程加 `S_corr = D·∇lnC·∇T`」，让扩散侧守恒焓而不是温度。
先量它的大小再动手，结果这条路直接走不通：

| 腿（存档帧 t=3 s） | 壳层格 | `|S_corr|` p50 | p99 | p99/p50 | 能量积分 |
|---|---|---|---|---|---|
| ax 1.0 mm | 270 | 2.039e-12 | 5.346e+04 | 2.6e+16 | +5.905e+09 W |
| ax 0.8 mm | 416 | 1.730e-12 | 1.486e+05 | 8.6e+16 | +1.652e+10 W |

同一批腿的输运通道实测 10.910 J/s（§5.27）⇒ 这个「源项」要注 1e10 W 量级、逐格集中在
`rhos` 掉到 0 的那一格上，正是 `ln C` 发散的地方。解析上也一样：跨一格容量比 κ、温差 ΔT 时
`S_corr ~ D·lnκ·ΔT/dx`，网格越细越大 —— 不是闭合项，是奇异性。

**结论**：路线 A（源项）撤回，只剩路线 B（逐面容量：面通量 `k_face·(T_j−T_i)`、更新除以本格
`C_i`，见 `src/LBM/LBM_ax/_step_sources.py:487-497` 的既有注释）。在那之前，`transport` 份额只能
当离散误差读（同批腿 1.0→0.8 mm 时该通道降 35 %）。

证据与门：`scripts/experiments/capacity_gradient_source_probe.py`、
`tests/core/test_capacity_gradient_source_is_singular.py`（4 passed / 0.84 s）。

## 8.136 逐面容量参考算子：守恒到舍入、二阶，但温度算子只漂 1e-7（审计 §5.40）

P3 路线 B 的正确离散是什么样，先写成 numpy 参考（`scripts/experiments/fv_solid_conduction_reference.py`）：
逐面通量 `k_f (T_j − T_i)`，除以本格容量 `C_i`。它满足三条：封闭域守恒焓 `Σ C·T` **1.5e-16**、
均匀介质二阶（对 `cos(πx)e^(−π²Dt)` 误差比 **3.96 / 4.00 / 4.01**）、导热阶跃处稳态通量连续
（k₂/k₁ = 1/10/100 时两端通量相对差 **6.8e-13 / 2.0e-12 / 3.8e-12**）。

但同一张表里有个反读数：三种方案在同一容量台阶（C 比 1e4）上跑 2000 步，相对焓漂移全部 <1e-5
（逐面 1.5e-16、instantaneous −2.16e-7、reference 1.0e-9）⇒ **温度算子的守恒误差比要解释的
34–48 % 小七八个数量级**，所以算子守恒不是那笔帐的成因，OI-14 的下一候选是「`dS` → `ΔT` 的换算
口径」（源项与容量簿记不匹配）。

门：`tests/core/test_fv_solid_conduction_reference.py`（5 passed / 0.55 s；变异逐面除以常数容量 ⇒ 3 腿红）。

## 8.137 固相焓账第二路：dS 只解释 68–76 %（审计 §5.41）

`scripts/experiments/solid_enthalpy_ledger.py` 只读求解器自己写的 `TS_dS`（仿射 S 每步），
问它解释了多少实测温升。两条 5 s 稠密 ax 腿：

| 窗口 | ax 1.0 mm gap 份额 | ax 0.8 mm gap 份额 |
|---|---|---|
| 0–1 s | 45.3 % | 42.5 % |
| 1–5 s | 23.9 / 28.5 / 31.9 / 33.7 % | 16.1 / 20.8 / 23.5 / 25.3 % |
| 0–5 s 合计 | dE 98.802 / booked 67.417 / **gap 31.385 (31.8 %)** | **24.5 %** |

⇒ 与 §5.27 的预算（ax 1.0 mm 0–25 s 48.2 %）同量级同号，加密同时压低 ⇒ 不是口径 artifact；
再结合 §5.40（固–固导热守恒到 1e-16），这 25–32 % 只能是**焓穿过气固界面、跟着共享标量格子走**。

```bash
python scripts/experiments/solid_enthalpy_ledger.py --leg ax1.0=runs/_dens/T783_ax5s/ckpt:0.001 --leg ax0.8=runs/_dens/T783_ax5s_dx0p80/ckpt:0.0008
```

门：`tests/core/test_solid_enthalpy_ledger.py` 5 passed / 0.46 s。

## 8.138 同网格格式差住在这条通道：单位面积通量格式无关，总量差 = 接触面积差（审计 §5.42）

| 腿（1.0 mm，0–150 s） | `dE` [J] | `booked` [J] | `gap` [J] | 份额 | 面积 [m²] | `gap`/面积 [J/m²] |
|---|---|---|---|---|---|---|
| ax | 2567.90 | 1393.97 | 1173.93 | 45.7 % | 2.8086e-03 | **4.1798e+05** |
| 3D | 2685.83 | 1235.86 | 1449.96 | 54.0 % | 3.3540e-03 | **4.3231e+05** |

总量 +23.5 % ≈ 面积 +19.4 % × 单位面积 +3.4 %（1.234）；而 `booked` 单位面积 3D 反而低 25.7 %
⇒ 「3D 更热」不是建模换热给的，多出来的是这条不记账的界面通道。

同窗（125–150 s）`gap` 份额：ax 1.0 39.5 % / 3D 1.0 **54.8 %**；ax 0.8 28.2 % / 3D 0.8 **47.9 %**。

C5/C6 量级检验：0.8 mm 的 ax 单位面积未记账通量 3.1342e5 J/m² × 3D 接触面积 3.2870e-03 m²
= 1030.2 J ⇒ 多 168 J ⇒ /固相容量 9.6 J/K = **17.5 K**，对实测同网格 **+17.471 K**。方向与量级吻合，
（不是闭合的账：3D 的 `booked` 更小，两者相抵后的净差才是温升；0.8 mm 3D 的全程帧已被清，无法逐窗对消。）

判据：把界面通量记进账后，3D 的 `booked` 应当补上约 168 J（0.8 mm）。

```bash
python scripts/experiments/solid_enthalpy_ledger.py --leg ax1.0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001 --leg 3d1.0=runs/park6_six/T783_3d150/ckpt:0.001 --contact ax1.0:ax --contact 3d1.0:3d
```

门：`tests/core/test_solid_enthalpy_ledger.py` 7 passed / 4.06 s。

## 8.139 界面通量的量级检验：真实界面传导（k_eff 0.036–0.087），不是造热，也不是常数闭合

`scripts/experiments/solid_enthalpy_ledger.py` 新增两个开关：`--flux K`（界面平均气固温差 `ΔT` × 接触面积
`A` × `k/dx`，与同窗 `gap` 对读）与 `--gas-side`（贴壁气层的焓变，用于排除「气侧供能」这条假设）。

1.0 mm、25 s 帧、`k = 0.2046`（木料）：逐窗估计/实测比 ax 5.70→3.78、3D 4.73→2.34；合计 ax 3705.83 J 对
`gap` 1173.93 J（3.16×）、3D 3692.23 J 对 1449.96 J（2.55×）。反解 `k_eff = gap/Δt·dx/(A·ΔT)` 得
ax 0.0359→0.0542、3D 0.0433→0.0874 W/(m·K)。

读法三条：① 未记账量比体相导热**小** 2.3–5.7 倍且随梯度同步变小 ⇒ 真实界面通道，不是凭空造热；
② `k_eff` 逐窗上升 ⇒ **不能**用一个界面换热系数替代，必须在源项里记账；③ 估计总量 3D/ax = 0.996 而实测
`gap` 比 1.235（面积比 1.194，差 3.4 %）⇒ 3D 多出的未记账焓来自**更多接触面**，不是每个面搬得更多。

死路：贴壁气层焓变 ≤ 0.51 J 对 `gap` 110–454 J（准稳态、被上游即时补足）⇒ 不能用邻层气格存能对账，
只能走面通量。审计 §5.43。

复现：

```
.venv/Scripts/python.exe scripts/experiments/solid_enthalpy_ledger.py \
  --leg ax=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:2050 --contact ax:ax --flux 0.2046 --gas-side
```

## 8.140 879 K 的同转化率对照：残差不是时钟差，是剖面形状（审计 5.44）

T879 电池在同时刻口径下 X 列不过（t=150 s 时 3D 比 ax 高 5.1–13.1 pp）。用两条 300 s 归档腿
按**同一转化率**对齐，检验「只是点火早」这条辩解：

```
.venv/Scripts/python.exe scripts/experiments/park6_equal_conversion_compare.py --window 300
```

| T_wall | X | t_ax − t_3d [s] | `dTs` @同一 X | `dTs` @同一时刻 | `dTc` @同一 X |
|---|---|---|---|---|---|
| 879 | 0.05 | −11.01 | **+6.85 K** | +21.84 K | **−20.27 K** |
| 879 | 0.10 | −12.22 | **+9.27 K** | +22.91 K | **−23.31 K** |
| 879 | 0.20 | −14.62 | **+13.49 K** | +34.51 K | **−27.42 K** |
| 879 | 0.40 | −19.61 | +41.04 K | +148.53 K | −32.17 K |
| 879 | 0.60 | −17.16 | +74.07 K | +85.60 K | −15.35 K |
| 783 | 0.20 | −21.23 | +9.55 K | +21.25 K | −17.49 K |

对齐转化率抹掉一半以上的表面差（+34.5 → +13.5 K @ X=0.2），但**符号不翻、量级不消失**，
而球心列**始终为负** ⇒ 3D 的径向剖面更陡（表面更热、核心更冷），不是时钟问题。
这与 §8.120（同 dx 接触面积 1.19×）、§8.138（未记账焓 ∝ 接触面积）指向同一条界面输运通道。

产物：`tests/docs/experiments/park6_3d_2026-11-01/equal_conversion_300s.md`（10 行全表，
`max |dTs|` 同 X 82.02 K 对同时刻 148.53 K，`mean dTs` +26.69 K，`mean dt` −18.97 s）。

## 8.141 容量台阶让标量算子丢/造焓：OI-14 的机制（审计 §5.45）

§5.41 把固相焓账里 34–45 % 的差额记成「未经体源的界面输运」，§5.43 证明它不能用常数界面换热系数
闭合。成因现在坐实了：**标量求解器扩散的是 S（温度），每格 `D = k/(cp*rhos)`，所以容量逐格变化时
它搬的是温度而不是焓** —— 闭合域、零源、零流动也会漂。

最小复现（`interface_leak_uniform_porous.py`，10³ 格、闭合、`--h-mult 0`、400 步；三条臂同一个
线性初值 `grad=2.0e4 K/m`，只改容量分布）：

| 臂 | 容量分布 | `dE` [J] |
|---|---|---|
| `grad` | 均匀 `rhos=600` | `+9.887695e-06`（舍入级） |
| `capstep` | 冷半域 `rhos=60` | **`-4.003341e+00`** |
| `capstep_hotlow` | 热半域 `rhos=60` | **`+4.003352e+00`** |
| `capstep_derived` | 冷半域 + `derived` | `-5.841039e+00` |

要点：① 均匀容量那条是控制组，闭合域守恒到 1e-5 J（总扰动能量 108 J）⇒ 门槛/边界/格式都不解释下面
的数；② 只要容量有台阶，零源也丢 4.00 J（3.7 %）；③ 镜像到热端变成 +4.003352 J，两臂之和 1.1e-5 J
⇒ **符号只由「低容量在哪一侧」决定**，park6 烧空的壳层贴在热燃气侧，正是正号那一侧。

阶梯：容量比 2/5/10/20 ⇒ −2.224074 / −3.558524 / −4.003341 / −4.225749 J（对数饱和）；步数 100/200/400
⇒ −3.677636 / −3.984671 / −4.003341 J（快速饱和）。带源臂（`--h-mult 120`）：`dE = -3.473174`、
`booked = +0.292265`、transport share **108.41 %** ⇒ 这条通道能压过源项。

与 park6 的对应：壳层 `c_s` p50 `1.134e+06` / p1 `2.248e+05`、径向面跳变 p90 0.075 / max 0.669（1.0 mm，
t=25 s）；消融腿 `flow` +45.72 % / `noflow` +45.37 % / `norad` **+67.21 %** ⇒ 关流动、关辐射都不动这条账，
与夹具「无源也漏」同性质。

复现：

```
.venv/Scripts/python.exe scripts/experiments/interface_leak_uniform_porous.py grad --h-mult 0 --steps 400
.venv/Scripts/python.exe scripts/experiments/interface_leak_uniform_porous.py capstep --h-mult 0 --steps 400
.venv/Scripts/python.exe scripts/experiments/interface_leak_uniform_porous.py capstep_hotlow --h-mult 0 --steps 400
.venv/Scripts/python.exe -m pytest tests/scalar/test_scalar_capacity_step_energy.py -q -m slow
```

门：`tests/scalar/test_scalar_capacity_step_energy.py`（slow，3 passed / 31.57 s）。修法（把守恒量换成
`cp*rhos*S`，三格式同步）登记为 AGENTS §10 的 **L23**，本轮不动求解器。

## 8.142 3D 稠密 5 s 腿跑通：「挂死」其实是首步 JIT 15 min（审计 5.46）

## 现象与真因

3D 稠密 5 s 腿（`configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe5s_ckpt1p0.yaml`）此前六次被记成
「卡在 t=0」：采样 CSV 恒 3 行、ckpt 只有 `step_0000000.npz`（663 KB）、`nvidia-smi` util 恒 0 %、
进程单核 100 % CPU（75 s 墙钟涨 74.8 s user CPU），`faulthandler` 栈恒在
`taichi/lang/kernel_impl.py:969 launch_kernel` ← `src/LBM/LBM3D/_evolution.py:203/210/211`。

真因是**首步冷编译**，不是挂死。同族腿的日志里本来就写着这一行（T879 0.8 mm，2.9 M 格）：

```
first window (40000 steps):8616.53s, Total:8803.34s (excluded from MLUPS);
startup = loader 186.81s + first step 885.89s
```

`first step 885.89s` = 第一个 `lb.step()` 里编译 `step_ab_fluid`/`step_ab_macro_scalar`/
`step_ab_bc_tail` 全套融合内核的墙钟。本机没有 Taichi offline cache，每次冷启动都要重编；
`_tmp/bench_cuda2.log` 记 792 s，同量级。此前每次都在 10-20 min 处被判「挂死」并 kill，正好差几分钟。

## 跑通后的读数（1.0 mm、0-5 s、同 dx 同协议）

| 腿 | dE [J] | Q_ex [J] | Q_rad [J] | 未记账输运 [J]（份额） |
|---|---|---|---|---|
| 3D 1.0 mm（`runs/_dens/T783_3d5s`） | 99.570 | 19.190（19.3 %） | 49.664（49.9 %） | 30.716（30.8 %） |
| ax 1.0 mm（`runs/_dens/T783_ax5s`） | 98.802 | 22.700（23.0 %） | 49.710（50.3 %） | 26.392（26.7 %） |

逐窗表与三条读法见审计 §5.46。一句话：总量一致（+0.8 %）、分账不同（未记账 3D 多 16.4 %），
而 16.4 % 正好等于接触面积比 1.1942 乘上单面积强度比 0.9746。

## 复现

```
python scripts/experiments/run_with_stack.py configs/park6_3d_2026-11-01/parity/T783_park6_3d_probe5s_ckpt1p0.yaml
python scripts/experiments/park6_channel_budget.py --windows 3d1p0=runs/_dens/T783_3d5s:0.001 --windows ax1p0=runs/_dens/T783_ax5s:0.001
python scripts/experiments/park6_channel_budget.py --dense 3d1p0=runs/_dens/T783_3d5s:0.001 --dense ax1p0=runs/_dens/T783_ax5s:0.001
python scripts/experiments/park6_channel_budget.py --per-area 3d1p0=runs/_dens/T783_3d5s:0.001:3d --per-area ax1p0=runs/_dens/T783_ax5s:0.001:ax
```

判「腿是否挂死」的口径：给足 25 min（首步编译上限 886 s + 余量）再看采样 CSV 有没有新行；
`run_with_stack.py --every 300` 只用来在真挂时留栈，不能用 60-120 s 的栈刷屏当判据。

## 8.143 TS 矩边界的改动面盘点 + 验收底账回归门（审计 5.48）

## 一、改动面（为 L23 焓形式做预算）

八条 `git grep` 模式扫 `src/`，`TS` 的矩边界共 **206 处**：矩本体 50（`g_comp`）+ 38（`G_comp`）
必需改；源项 51（`dS`）必需乘 `C`；读温度的 44 处不改但要逐处确认；`geq7` 5、`tau` 4、
`solid_local > 0` 14 是落点与守卫。三格式命名不同（2D/3D 是 `TS.g_comp`/`TS.S[`，ax 是
`TS_g_comp`/`TS_S[`），只扫一种会漏掉 ax 的 37 处。完整表见审计 §5.48。

## 二、新的底账回归门

`tests/core/test_acceptance_battery_regression.py`（快道 **4 passed / 0.44 s**）直接读入库的两张
底账表，用同一个裁判 `_evaluate` 重算判决：

- `lbm3d_acceptance_legs.csv`：4 条腿、全 PASS、`rc=0`，并把 C3 `+0.1334 K`、C4 `+0.6494 pp` 钉到
  1e-3 —— 已通过的验收不会再被某个内核改动悄悄挪走。
- `lbm3d_acceptance_legs_T879.csv`：钉住**当前失败状态**（`TS_center` 列翻转 PASS、`X` 列
  `+13.104 -> +5.094 pp` 不翻转 FAIL、`rc=1`）。按 R86 的口径记已知缺口：哪天 `X` 开始翻转，
  这条腿会红，逼着改判据而不是让缺口从记录里消失。
- 牙齿腿：把 0.8 mm 的 `TS_center` 抬 3 K，C3 立刻翻 FAIL。

## 复现

```
python -m pytest tests/core/test_acceptance_battery_regression.py -q
python scripts/experiments/lbm3d_acceptance.py check --table tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv
```

## 8.144 焓矩换装不成立：容量台阶上「守恒的是错的东西」（审计 5.49）

L23（标量输运不守恒焓）的修法原本定为「把 TS 的矩从 T 换成 h = C·T」（审计 §5.47 候选 A，§5.48 盘出 206 处触点）。在动 Taichi 之前先用 numpy D3Q7 在同类夹具上对拍，结论是**换装不成立**：

| 形式 | 夹具 A 的 `sum(C·T)` 漂移 | 夹具 A 的 `T_max` | 夹具 B 对 FV 的 `max\|ΔT\|` |
|---|---|---|---|
| `temperature`（现行） | −2.183e−02 | 441.92 K | **2.61 K** |
| `enthalpy`（裸换矩） | +2.402e−16 | **1118.18 K** | **1393.59 K** |
| `enthalpy_corrected`（+`k·T·∇lnC` 面通量） | +2.702e−03 | 587.77 K | 588.21 K |

- 夹具 A = 8³ 周期盒、10× 容量台阶、线性初值、400 步；夹具 B = 1×64 链、40 K 高斯包（σ = 4 mm）、t = 2 s，基准是 `fv_solid_conduction_reference.step_per_face`（守恒 +1.5e−16）。
- 裸换矩守恒到舍入却把 40 K 的坡走成 1118 K——**它守恒的是错的东西**；一阶 `∇lnC` 修正只抵掉约一半，而且自己开始破坏守恒（+0.026 %）。三条都与 `dt` 无关（2e−4 / 5e−4 / 1e−3 同表）⇒ 结构性。
- 对比度扫描（2/5/10/20×）的裸换矩违约 221 / 748 / 1394 / 2339 K ⇒ 伪通量 `k·T·∇lnC` 随容量对比增长，而 park6 的表面恰好是 `rhos: 630 → 0` 且 `∇T ≈ 0` 的地方。
- 设计后果：L23 的修法必须是**面通量格式**（FV 式：`k_f (T_j − T_i)/dx` 写焓，容量只进除法）或界面容量平滑 + TRT/交错通量，不是换 88 处矩触点。C1–C4 不受影响（同一台阶在两格式上共模）。

复现：

```bash
python scripts/experiments/enthalpy_moment_prototype.py --against-fv
```

门 `tests/core/test_enthalpy_moment_prototype.py`（快道 5 passed / 17.1 s）钉住上面每个数与对比度扫描的单调性。

顺带补齐 P2 的 0.8 mm 监控点（同协议 0–5 s 累计，审计 §5.49.6）：per-area 3D/ax 在 1.0 mm 是 0.975、0.8 mm 是 1.393，落在 §5.31.2 的 [0.75, 1.30] 监控带外——但动的是归一化面（ax 自身 per-area 从 1879 掉到 1188，−37 %），维持「监控、不判决」。

### 8.145 温度形式算子在真实容量场上每秒造 3.2–8.5 J（审计 5.50）

§8.144 否掉了换矩，但没回答「那笔未记账焓有多少来自算子」。新工具 `scripts/experiments/capacity_drift_on_real_field.py`
读求解器自己的 checkpoint，用同一模板 / 同一面面积与格体积 / 同一步长推两条算子（`temp` = 今天的 T 矩形式，
`fv` = 面通量守恒形式），在活动掩膜边缘绝热、无流动、无源。

| 腿 | dx [mm] | t [s] | 格 | C 范围 [J/(m³·K)] | temp 漂移 | fv 漂移 | 恒等式残差 | >2× 面承载 | max|temp−fv| |
|---|---|---|---|---|---|---|---|---|---|
| ax 5 s | 1.0 | 5 | 278 | 4.36e+03…1.13e+06 | **+3.2005 J/s** | −2.3e−13 J | 3.5e−14 | 79.2 % | 8.16 K |
| ax 5 s | 0.8 | 5 | 424 | 1.99e+04…1.13e+06 | **+2.4534 J/s** | +1.1e−13 J | 8.8e−14 | 71.5 % | 7.25 K |
| ax 25 s | 1.0 | 25 | 278 | 4.36e+03…1.13e+06 | **+4.7446 J/s** | 0.0e+00 J | 4.1e−14 | 77.3 % | 12.75 K |
| 3D 5 s | 1.0 | 5 | 10 138 | 3.82e+01…1.13e+06 | **+8.4835 J/s** | −1.1e−13 J | 2.1e−14 | 80.0 % | 8.59 K |

对照 §8.139 的未记账速率：ax 1.0 mm 0–5 s 是 5.28 J/s（算子占 **61 %**）、3D 1.0 mm 是 6.14 J/s（**138 %**）、
ax 0–25 s 是 10.91 J/s（25 s 场上是 **43 %**）。恒等式 `dE/dt = Σ_faces A·flux·(C_lo − C_hi)` 逐面残差 ≤2.1e−14 ⇒
这不是实现 bug，是「矩是 T、更新式里没有 C」的代数后果。71.5–80.0 % 落在两侧容量比 >2 的面上，即 `rhos`
从 630 掉到个位数的那一两格。

代价：`fv` 臂在 3D 场上显式刚性 —— 最坏格 `C = 38.2`、`k = 0.0936` ⇒ `6·D·dt/dx² = 81` ⇒ **89 个子步**。
所以 L23 的修法必须同时给刚性定价（子循环 / 局部隐式 / 容量地板），不是换一行算子。

门 `tests/core/test_capacity_drift_real_field.py`（**5 passed / 0.49 s**，变异 3 条腿红）。复现：

    python scripts/experiments/capacity_drift_on_real_field.py --leg ax5s=runs/_dens/T783_ax5s/ckpt/step_0002000.npz:0.001:ax --steps 400
    python scripts/experiments/capacity_drift_on_real_field.py --leg td5s=runs/_dens/T783_3d5s/ckpt/step_0002000.npz:0.001:3d --steps 20
### 8.146 守恒算子的刚性定价：容量地板把 89 子步压到 1，残差是缺陷的 1.2 %

审计 §5.51 的实验。`§5.50` 说温度形式在 park6 3D 壳层上每秒造 **+8.4835 J**；修法是面通量除以容量
（守恒形式），但它的显式稳定性由**最坏格**决定。本轮探针
`scripts/experiments/capacity_floor_tradeoff.py` 把「子步数 / 残差 / 能量格温度偏移」三个数一起量出来。

#### 刚性只在 3D

| 腿 | 活跃格 | `C_min` [J/(m³·K)] | 需要的子步 |
|---|---|---|---|
| ax 1.0 mm | 278 | 4.3618e+03 | 1 |
| ax 0.8 mm | 424 | 1.9947e+04 | 1 |
| 3D 1.0 mm | 10 138 | **3.8219e+01** | **89** |

最坏格是壳层里被体素化成「几乎是气」的那层（`C` 只有纯木料 1.134e6 的 3.4e-5）。ax 柱面环格把
固相抹得更均匀，没有这种格 ⇒ 刚性是 3D 体素化的产物。

#### 地板读数（3D 1.0 mm，5 步 = 0.0125 s）

| `f`（相对 `C_max`） | 地板 [J/(m³·K)] | 子步 | 被抬格 | 容量占比 | 残差 [J] | heavy 最大 \|ΔT\| [K] | 全部格 [K] |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 89 | 0 | 0 | 0 | 0 | 0 |
| 1.0e-3 | 1.1340e+03 | 3 | 96 | 0.0003 % | +2.7443e-04 | 0.0051 | 0.1052 |
| **3.0e-3** | **3.4020e+03** | **1** | 144 | **0.0013 %** | **+1.2577e-03** | **0.0210** | 1.0515 |
| 1.0e-2 | 1.1340e+04 | 1 | 304 | 0.0121 % | +4.2682e-03 | 0.0526 | 4.2930 |
| 1.0e-1 | 1.1340e+05 | 1 | 800 | 0.2949 % | +1.6460e-02 | 0.0804 | 6.8126 |

同窗口温度形式的缺陷是 **0.106 J** ⇒ `f = 3e-3` 的残差是它的 **1.2 %**，子步 89 → **1**，被抬的 144 格
只持有容量的 **0.0013 %**。窗口加到 0.05 s（20 步）残差 1.7762e-3 J（时间 4×、残差 1.41×）⇒ 亚线性，
缺陷同窗 0.424 J 时残差份额降到 **0.42 %**。

#### 三条要点

- 残差列与物理 `dE` 列**逐位相等** ⇒ 唯一通道是逐面恒等式 `A·q·(C/C_eff − 1)`，门把它钉住。
- `heavy`（`C > 0.1·C_max`，9338 格）的温度偏移 0.021 K，而全部格 1.05 K ⇒ 地板改的是「存不住能量的那层」
  自己的温度轨迹，不是主体。
- 决定：实现取 `f = 3×10⁻³·C_max`，落地后按审计 §5.51.4 的 P1/P2/P3 判（守恒不破、残差 ≤2 % 缺陷、
  heavy 偏移 ≤0.1 K）；越界就回到 89 子步或局部隐式。

#### 门与复现

`tests/core/test_capacity_floor_tradeoff.py`：快道 **6 passed / 1.11 s**、慢道 **1 passed / 26.50 s**（慢腿钉
3D 的子步 **89 → 3 → 1**）。变异（`floor_capacity` 恒等返回）⇒ `raised` 腿与慢腿一并变红。

```
python scripts/experiments/capacity_floor_tradeoff.py --leg 3d1=runs/_dens/T783_3d5s/ckpt/step_0002000.npz:0.001:3d --steps 5
python scripts/experiments/capacity_floor_tradeoff.py --leg ax1=runs/_dens/T783_ax5s/ckpt/step_0002000.npz:0.001:ax --steps 250
```

### 8.147 整条腿上的定价：修法拿掉 45–84 % 的未记账焓，地板残差 1.96 %（审计 5.52）

§8.145/§8.146 都是单帧。验收要的是「150 s 腿上，换算法拿掉多少焦耳、留下多少」，所以把两条面恒等式
沿归档帧逐窗积分：`scripts/experiments/conservative_conduction_pricing.py`。

#### 四条腿（`--factor 3e-3`）

| 腿 | 帧 | drift [J] | drift [J/s] | 未记账 gap [J] | drift/gap | 地板残差 [J] | 残差/drift | 被抬格 | 容量份额 | 子步 |
|---|---|---|---|---|---|---|---|---|---|---|
| ax 1.0 mm | 7 | +528.006 | +3.5184 | 1173.93 | **45.0 %** | +0.0299 | 0.006 % | 0 | 0.0000 % | 1 → 1 |
| ax 0.8 mm | 7 | +425.973 | +2.8385 | 862.05 | **49.4 %** | +0.0000 | 0.000 % | 0 | 0.0000 % | 1 → 1 |
| 3D 1.0 mm | 7 | +1220.996 | +8.1363 | 1449.96 | **84.2 %** | +23.9657 | **1.963 %** | ≤168 | 0.0040 % | **102 → 1** |
| 3D 0.8 mm | 2 | +36.129 | +6.0157 | 28.80 | 125.4 % | +1.1254 | 3.115 % | ≤360 | 0.0049 % | **4087 → 2** |

#### 五条读法

- **3D 的未记账焓几乎全由这条算子贡献**（84.2 %），ax 只有一半（45.0 / 49.4 %）。
- 地板残差在腿尺度是 **1.96 %**（3D 1.0），正好压在 §5.51.4 的 P2 线上；0.8 mm 单窗 **3.12 %** 越线 ——
  它的最坏格要 4087 子步，`f=3e-3`（3402 J/(m³·K)）只买到 2 子步（`moisture` 的 `k=0.2046` 是 `char` 的
  2.19 倍，1 子步需 `C ≥ 5275`）。
- 单位接触面积的发明率 3D `3.64e5 J/m²` 对 ax `1.88e5` ⇒ **1.94×**，比接触面积比（1.19×）更陡 ⇒
  「3D 烧得更快」的直接能量来源候选。
- 被抬格只承担 **0.012–0.013 %** 的 `Σ|TS_dS|·C·V` ⇒ 源项路径的 Arrhenius 扰动可忽略（温度路径未量）。
- drift 逐窗跟随 `|TS_dS|`（峰 +10.82 J/s 后单调降）⇒ 非常数偏置，加常数修正项无意义。

#### 地板只抬容量，不抬导热

`--floor-k` 把导热按同一因子抬（`α` 不变）：残差 **23.97 → 41.04 J**（1.96 % → 3.36 %），子步一个没省
（`k_eff/C_eff = k/C`）。⇒ 地板必须是**纯容量地板**。

#### 门与复现

`tests/core/test_conservative_conduction_pricing.py`：**8 passed / 0.57 s**（两格台阶解析、均匀容量零代价、
地板关时严格 0、`--floor-k` 与容量版残差不同（90.0 对 163.636）、`NO TEETH` 两条）。

```
python scripts/experiments/conservative_conduction_pricing.py \
  --leg ax1p0=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:ax --gap ax1p0=1173.93 \
  --leg ax0p8=runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt:0.0008:ax --gap ax0p8=862.05 \
  --leg 3d1p0=runs/park6_six/T783_3d150/ckpt:0.001:3d --gap 3d1p0=1449.96 \
  --leg 3d0p8=runs/_mesh_open/T783_3d150_dx0p80c/ckpt:0.0008:3d --gap 3d0p8=28.80
```

### 8.148 验收工具开始强制执行电池预注册：879 K 只判 C1/C2

§5.1 在 879 K 两条细网格腿出数**之前**就写下了判读规则：C1/C2 要判，**C3/C4 只记录**（t=150 s 落在点火脉冲里，
且表面温度在 1 mm 上不是收敛量，L18）。但工具不知道这条约定 —— `check` 见 C3/C4 出带就判 FAIL，
`NOT ACCEPTED: 4 criterion/criteria not satisfied` 里混进两条没人承诺过的判据，读起来像「879 K 四门全红」。

现在策略写进工具，按**表格文件名**认电池（出处跟着数据走，不需要新 CLI 参数）：

```
RECORD_ONLY = {"t879": ("C3", "C4")}
_battery_of(table)   # Path(table).name 与 BATTERIES[b][1] 的文件名比对
_evaluate(rows, t_tol, record_only=())   # C3/C4 -> "RECORDED"，且不计入 rc
```

`check` / `report` / `finalize` 三条路径同时生效（`finalize` 用 `Namespace(table=out, t_tol=...)` 调 `check`，
自动继承）。判词里另起一行说明豁免：`recorded, not judged (battery pre-registration, audit 5.1): ...`。

重判 T879（`lbm3d_acceptance_legs_T879.csv`，rc 仍是 1）：

| criterion | verdict | detail |
|---|---|---|
| C1 sign flip TS_center | PASS | +8.824 -> -5.554 |
| C2 crossing inside bracket TS_center | PASS | dx0=0.791 mm |
| C1 sign flip X_pct | **FAIL** | +13.104 -> +5.094 |
| C2 crossing inside bracket X_pct | **FAIL** | no crossing |
| C3 \|dTS_center\| | RECORDED | +0.379 K at 0.80 mm (19% of tolerance) |
| C4 \|dX\| | RECORDED | +8.213 pp at 0.80 mm (548% of tolerance) |

⇒ 879 K 电池唯一被判失败的是 **X 列**。报表 `acceptance_report_T879.md` 已按新口径重生成。

门 `tests/core/test_lbm3d_acceptance_criteria.py` **48 passed / 1.59 s**，四条新腿：记录不进判决（C3 出带 + X 同号 ⇒
rc 1 且只算 2 条失败）、豁免不外泄（同样数据存成 `handmade.csv` ⇒ C3 `FAIL`、4 条失败）、判据全过时仍
`ACCEPTED`（豁免不是免费通行证）、只认登记过的表名（`RECORD_ONLY == {"t879": ("C3", "C4")}`）。

### 8.149 L23 第一段的施工图：面通量通道 2D 无、3D 无、ax 有（审计 5.53）

§5.49 否掉了「换矩」，§5.52 给了面通量的代价（容量地板 `3e-3*C_max` ⇒ 1 子步、残差 1.96 %）。
开工前把三个格式的现状钉成机器可读的表：`scripts/experiments/solid_conduction_scope.py`。

```
site                              fmt      line  status
------------------------------------------------------------------------
solid_k_over_c                    common    196  found
d3q7_per_cell_tau                 3d        122  found
3d_ts_relaxation                  3d       1358  found
ax_face_flux_ts                   ax        961  found
ax_arming_gate                    ax       1502  found

face-flux files [2d]: none
face-flux files [3d]: none
face-flux files [ax]: ['_step_sources.py']

VERDICT: 3D has NO conservative face-flux channel for TS;
         ax has one (radial links only) but park6 cannot arm it -- audit 5.12/5.52.
```

读法：3D 的 84.2 % 未记账焓不是系数错 —— 这个格式**根本没有面通量通道**（温度形式：
`src/LBM/LBM3D/_scalarField.py:122` 的 `tau_i = 4·D_i + 0.5`，容量只出现在 `k/C` 那一步）；
ax 有通道（`_step_sources.py:961 _substep_face_flux_TS`，径向链、kernel 内现算 `d_lu`）但 park6 武装不起来
（`_io.py:1502`「no d_lu is known and no radial-FV」，12 条腿同一条消息）。两格式各有各的漏账方式，
这也解释 ax 的份额（45–49 %）为何低于 3D 却不为零。

施工约束：`TS.S` 仍是温度 ⇒ 源项/盖章/采样/Arrhenius 全不用动（与 §5.48 的 206 处触点相比差两个量级）；
子步必须内联进同一 kernel（R10，地板压到 1 子步才可满足）；`solid_conduction: faceFlux|temperature` 走 `ti.static`（R11）；
`d_lu` 必须 kernel 内现算（不重演 `m stays 1`）；地板因子是配置键（R19）。

落地判据 P1–P4（守恒 ≤1e−9·E0、残差 ≤ 缺陷 2 %、heavy `max|ΔT| ≤ 0.1 K` @0.0125 s、§5.45 夹具经真求解器 `|dE| < 1e−6 CT`）
与重跑顺序写在审计 §5.53.3。门 `tests/core/test_solid_conduction_scope.py` **5 passed / 0.76 s**；
变异（把 `_substep_face_flux_TS` 改名）⇒ 扫描腿红、`restored True`。

### 8.150 拆掉未记账通道会过冲：3D 从 +4.6 % 变成 −11.3 %（审计 5.54）

§8.149 给了面通量的施工图，但施工前有个更便宜的问题：拆掉 `gap` 之后两格式会不会靠拢？两侧的
`booked`（`TS_dS` 的体积换热 + 辐射）本来就不相等，所以答案不是「当然」。`scripts/experiments/postfix_expectation.py`
把 `dE = booked + gap` 拆开算「首阶像」：拆掉 gap ⇒ `dE` 比 → `booked` 比。

| 腿（1.0 mm，同窗 0–150 s） | 帧 | `dE` [J/s] | `booked` [J/s] | `gap` [J/s] | gap 份额 |
|---|---|---|---|---|---|
| ax | 7 | 17.11 | 9.29 | 7.82 | 45.7 % |
| 3d | 7 | 17.90 | 8.24 | 9.66 | 54.0 % |

`3D/ax`：现状 `dE` **1.046**、`booked` **0.887**、`gap` **1.235**；拆掉 gap 后 `dE` 比 → **0.887**。
⇒ 3D 今天是更热的一侧（+4.6 %），修完变成更冷的一侧（−11.3 %）：**过冲，残差换符号**。

含义（审计 §5.54.3）：① 面通量修法的正当性回到「记账正确性」，不能拿它当关 C5/C6 的手段；
② 真正的格式差在 `booked` 那一项（单位接触面积 3D 低 25.7 %，属 §5.19.1 的体素化差）；
③ 想收 879 K 的 X 列，优先级更高的是 `booked` 侧的 face-level 口径，而不是 L23。

0.8 mm 对只剩 144–150 s 两帧（3D）对 ax 的 125–150 s（不同窗），脚本打 `WARNING: windows differ` 并把判词
降级为 indicative only —— 要它可判只需给 3D 0.8 mm 一条 25 s 帧距的腿（改 `checkpoint.interval`，约 14 h 或分段）。

门 `tests/core/test_postfix_expectation.py` **7 passed / 2.38 s**；真实 1.0 mm 对复现 1.046 / 0.887 / 1.235 与
`OVERSHOOTS`。

### 8.151 「3D 换热量少 11 %」是净额，不是强度（审计 5.55）

`booked`（求解器经 `TS_dS` 写进固相的那部分）在 3D 比 ax 小 11 %，但它是**净额**：同一帧里有的接触面吸热、
有的放热会互相抵消。新探针 `scripts/experiments/exchange_saturation_book.py` 逐格复算求解器同一份
`analytic_exchange_heat`，把交付项与未饱和上限分开，并给出 `gross = Σ|q|` 与 net/gross。

| 腿（1.0 mm，0–150 s） | `booked`ex [W] | 上限 [W] | loss% | gross [W] | net/gross | 辐射 [W] | ex+rad [W] |
|---|---|---|---|---|---|---|---|
| ax | 2.127 | 3.199 | 33.5 % | 2.384 | 89.2 % | 8.080 | 10.207 |
| 3d | 1.510 | 2.388 | 36.7 % | 2.068 | 73.1 % | 7.715 | 9.225 |

`3D/ax`：`booked`ex **0.710**、上限 **0.746**、`gross` **0.868**、`ex+rad` **0.904**（独立账簿 0.887，差 2 %
⇒ 探针活着）。

读数：① 交换**强度**只差 13 %（gross），差的是抵消结构（net/gross 89.2 % → 73.1 %）；② 末帧 t=150 s
「固相比气相热」的 gate 格：ax **81/278**（`h*V` 38.1 %）对 3D **5 263/10 138**（**52.9 %**）⇒ 3D 一半以上的
接触面上热量从固相流向气相；③ 饱和（按设计、保能）只解释剩下的 14 %（(1−0.710)/(1−0.746) = 114 %）；
④ 低容量近气壳层（3D 833 674 格、`Cs≈3.7`）只占 `h*V` 的 0.88 %，饱和发生在**体相**格（中位 `Cs` 1.12e6、
`a` 1.72）⇒ 「交换丢失在壳层」的假设被否掉。

闭环（审计 §5.55.4）：未记账的界面输运把气相焓搬进固相 ⇒ 固相在一半以上接触面上更热 ⇒ 体积交换反向、
净额变小 ⇒ `booked` 比 ax 小 ⇒ 这也正是 §5.54「拆掉 gap 会过冲」的机制。因此不能拿这 25.7 % 去改
`exchangeCoef/Surface`（两侧逐位同播种）。

预注册 P5（面通量修法落地后判，不参与 C1–C6）：1.0 mm、t=150 s 的「固相更热」份额 ≤45 %、net/gross ≥85 %、
gross 变化 ≤5 %；不成立则 §5.55.4 的闭环作废。

门 `tests/core/test_exchange_saturation_book.py` **8 passed / 3.48 s**。

- **单帧跨网格**（`t=150.1 s`，同一探针）：`intensity = gross/Σh·V` 在 1.0 mm 是 0.905（ax）/ 1.342（3D，+48 %），
  0.8 mm 变成 0.821 / 0.831（+1.2 %）⇒ 交换强度是 1 mm 的体素化产物；而「固相更热」份额 38.1 → 52.9 %（缺口
  14.8 pp）在 0.8 mm 反而扩到 21.6 → 44.8 %（23.2 pp，掉的是 ax）⇒ 结构差是格式级的，细化不消。
  引用纪律：单帧 `net/gross` 是抵消主导量（ax 1.0 只 4.1 %），跨网格不可引用；可引用 `intensity` 与份额。

### 8.152 879 K（判据不过的那一档）结构翻转：3D 交换反而更弱（审计 5.56）

把 §8.151 的仪器搬到 T879 电池判不过的那一档。ax 侧归档腿没有场帧，用同一 judge 配置新跑一条带 25 s 帧的腿
（`configs/park6_ax_dar1e7_2026-11-02/T879_park6_dar1e7_probe150s_satbook.yaml`，CPU 单线程 18 min，孪生性 m0 相对差 8.6e-8）；
3D 侧用归档 300 s 腿截到 150 s。

| 腿（0–150 s，各 7 帧） | `ex+rad` [W] | 末帧 net [W] | 末帧 gross [W] | intensity | 固相更热 |
|---|---|---|---|---|---|
| ax 879 | 12.356 | −8.359 | 8.931 | 5.205 | 167/278（71.0 %）|
| 3d 879 | 9.235 | −6.451 | 6.922 | 4.034 | 8 183/10 138（78.4 %）|

首窗输运通道（0–25 s）：ax `dE/dt` 32.110 / `dS` 17.955 / transport 14.155（44.1 %）；3D 34.695 / 17.464 / 17.231（49.7 %）。

三条读法：① 783 K 的结构差在 879 K 不成立（两个格式都让固相在大部分接触面上更热，差额 14.8 → 7.4 pp）⇒ P5 阈值
必须限定 783 K；② 「3D 交换更强」在 879 K 反号（intensity 3D 低 22 %）；③ 两种格式的净交换都是固相放热给气相，
3D 少放 1.9 W（22 %）⇒ 同样 150 s 内 3D 固相保留更多焓 ⇒ 更热 ⇒ 反应更快。与 783 K 的「多拿一份未记账焓」方向不同：
这里是「少还一份」。

门 `tests/core/test_exchange_saturation_book.py`：快道 **9 passed / 1 deselected / 3.90 s**，slow 道 **1 passed / 3.90 s**
（钉 71.0 % / 78.4 % 与 intensity 5.205 / 4.034）。

### 8.153 固相熵账的容量漏洞（探针 bug，已修）+ 879 K 的两本账（审计 5.57）

`solid_enthalpy_ledger.window()` 原写 `dE = Σ c_s(a)·ΔT·V`：879 K 转化 40–53 % 时容量本身在掉，
这条式子把「容量变小」记成「温度升高」，879 K 上 `dE` 偏高 65 %（ax）/ 111 %（3D）。改成状态口径
`dE = Σ c_s(b)(T_b−305)V − Σ c_s(a)(T_a−305)V`，并把 `d_kin`、`d_cap` 单列（三者满足 `dE = d_kin + d_cap`）。

修后四条腿的 `dE` 与独立账簿 `park6_channel_budget.py --dense` 逐腿吻合 <0.1 %：ax 783 2457.506 /
3d 783 2461.328 / ax 879 1920.208 / 3d 879 1618.871（`--dense` 给 2457.506 / 2461.337 / 1920.090 / 1618.799）。
`d_cap`：783 K −110.4 / −224.5 J，879 K **−1248.0 / −1798.0 J**（−65.0 / −111.1 % of `dE`）。

已发读数的影响：783 K 未记账份额 ax 43.3 %（旧 45.7）、3D 49.8 %（旧 54.0）；§5.54 的 `3D/ax` 变
`dE 1.002` / `gap 1.152`（旧 1.046 / 1.235），判词仍是 OVERSHOOTS。

879 K 两本账（0–150 s）：`dE` 1920.21 / 1618.87、`booked` 1618.08 / 1078.44、`gap` **302.13（15.7 %）/
540.43（33.4 %）**、单位面积 1.08e+05 / 1.61e+05 J/m² ⇒ 泄漏在 879 K 仍是 3D 的（1.8× / 1.5×）。

新开放问题：`--sources` 逐帧对读显示 879 K 上求解器自写的 `TS_dS` 比它自己的闭合式少 **12.8 %**
（1618.08 对 1854.3 J），`rest` 随温度长大（783 K t=150 只 −0.80 J/s，879 K t=125 −2.55 J/s）；
关辐射腿逐帧 **−0.00** ⇒ 交换项重算精确，残差全在辐射项。已排除 `quartic_exchange` 恒等式与 emissivity UDF
（config 无 `emissivityUdf`）；未排除 f32 在 `T ≈ Tamb` 的相消与端点梯形。判别实验已预注册，本轮未做。

门：`tests/core/test_solid_enthalpy_ledger.py` + `test_postfix_expectation.py` 合跑 **19 passed / 9.58 s**
（新增容量拆分腿 + 与 `--dense` 的一致性腿；`--dense` 现在可重复，原来第二个会静默覆盖第一个）。

### 8.154 879 K 的「辐射少记 12.8 %」撤回：`TS_dS` 是三个通道（审计 5.58）

§5.57.4 留的开放项是「求解器自写的 `TS_dS` 比『换热+辐射』少 12.8 %」。本轮把它当辐射缺陷去判，
结论是**撤回**：

**一、3D 辐射代数精确。** `scripts/experiments/radiation_book_probe.py` 用 10^3 均匀多孔块
（`solid=0.5`、`rhos=630`、无流动无化学、换热系数与面积都置 0）、只开辐射、跑一步，比内核 `TS.dS` 与
`eps*sigma*(S/V)*(Tamb^4-T^4)*dt/(cp*rhos)`：

| Ts | Tamb | 相对差 |
|---|---|---|
| 305 | 1200 | +6.60e-05 |
| 900 | 1200 | +6.60e-05 |
| 1200 | 305 | -6.60e-05 |
| 880 | 879 | -6.37e-05 |

⇒ f32 级一致，含 T 接近 Tamb 的强相消区（park6 879 K 末段的真实工况）。

**二、缺口是反应热。** `src/LBM/LBM_ax/_chemical.py:470` 的 `_route_reaction_heat` 也写同一个
`TS_dS`（`dT = -dH_solid/(cp_s*rhos*TS_v_scale)`）。逐格拟合 `TS_dS = alpha*换热 + beta*辐射` 给
alpha=0.750 / beta=0.748（879 K）与 0.988 / 0.955（783 K），但**逐格**比值 p50=1.05、只有低 solid 的
带状表面格偏离 ⇒ 不是系数错，是第三通道（热解吸热）在高温下变大。

**三、改读法的地方。** `--windows` 的 `transport` 列含反应热，应读作「dE/dt 扣掉建模源项后的剩余
（反应热 + 界面输运）」，不能整列当界面泄漏；`gap = dE - booked` 不受影响（`booked` 本来就含反应热）。

门：`tests/scalar/test_radiation_book_is_exact.py`（慢道 2 passed / 17.3 s，快道 2 passed）。

复现：

```
.venv\Scripts\python.exe scripts/experiments/radiation_book_probe.py --all
.venv\Scripts\python.exe scripts/experiments/radiation_book_fit.py --leg ax879=runs/_axprobe/T879_ax150_satbook:0.001
```

## 8.155 879 K 的三通道账簿：辐射是唯一大正项，反应热归一后 3D 低 13 %（2026-11-22）

§8.154 把 `TS_dS` 的三个写入者认全之后，把两支 879 K 腿的 `--sources` 逐帧表积到 150 s：

| 腿 | exchange [J] | radiation [J] | reaction [J] | `ΣdS` [J] | `X` [%] |
|---|---|---|---|---|---|
| ax 1.0 mm | **+129.8** | +1652.3 | −94.2 | +1488.0 | 40.03 |
| 3D 1.0 mm | **−91.4** | +1543.2 | −108.7 | **+1143.1** | 53.14 |

读法：① 辐射是唯一大正项（占 `ΣdS` 111 % / 135 %），交换与反应热都是负的；② 交换净额反号
（ax 净得 129.8 J、3D 净付 91.4 J），与 §8.152 末帧「固相更热」份额 71.0 / 78.4 % 同向；
③ 3D 的辐射少 6.6 % 是反馈不是驱动（表面越热 `Tamb^4−Ts^4` 越小）；④ 3D 的可记账热少 23 %
却更热 ⇒ 供热只能来自 §8.145 的界面输运泄漏（879 K 缺额 ax 302.13 J / 3D 540.43 J）。

按转化量归一：`|Q_rxn|`/转化量 ax **43.5 kJ/kg**、3D **37.8 kJ/kg**（低 13 %）⇒ 同一份转化
对应的吸热惩罚更轻，是「更热 ⇒ 更快」的正反馈，不是记账矛盾。是路由差异还是反应组合差异
本节不裁（需按物种拆账，未做）。

工具修复：`--sources` 原为普通 `store`，两个 flag 时第二个静默覆盖第一个（本轮第一次跑只印出
`3d879`）⇒ 改 `action="append"` + 循环；门新增 `test_sources_books_every_leg_the_cli_names`，
全门 18 passed / 1.00 s。

复现：

```
python scripts/experiments/park6_channel_budget.py \
  --sources ax879=runs/_axprobe/T879_ax150_satbook/ckpt:0.001 \
  --sources 3d879=runs/park6_long/T879_3d300:0.001
```

预注册 P6（审计 §5.59.4）：L23 面通量落地后重跑本节，要求 3D `ΣdS` ≥1339 J（ax 的 90 %）、
`|Q_rxn|`/转化量的格式差 ≤5 %、§5.57 缺额份额 ≤10 %。

### 8.156 面通量算子（L23 第一段）：算子级守恒证据

独立模块 `src/LBM/LBM3D/_solid_fv.py`（未接线）：每个内部面只存一份通量、两端按 +/− 使用，
所以 `Σ C·T` 只由边界通量改变。门 `tests/scalar/test_solid_fv_conduction.py`（快道 3 passed / 3.41 s）：

| 腿 | 实测 |
|---|---|
| 10× 容量台阶、零梯度边界、400 步 | `E0 = 552.96 J`、drift **3.250e-07**、`max|ΔT| = 113.644 K` |
| 线性剖面、两端 Dirichlet、50 步 | `max|ΔT| = 0.000e+00 K`、内面 `flux = 5.000000e-03 W`、spread 0 |
| 地板 | `floor = 3.000e+03`、被抬格 3.000e+03、未触及格 1.000e+06 |

对照 §5.45 的同一条台阶：LBM 温度形式 400 步丢 −4.003341 J（0.72 %），面通量算子在同样的台阶上
漂 3.25e-7 相对。差七个数量级 ⇒ 「漂移住在逐格容量里」在算子层面独立成立。

低侧面 Dirichlet 的符号第一版写反，被「线性剖面是定点」这条腿抓住（1.25 K、通量 spread 4.9 %）；
修好后 `max|ΔT|` 与 spread 都逐位 0。

接线（未做）见审计 §5.60.4：配置键 `solidConduction: temperature|faceFlux`（缺省保住逐位）+
`solidConductionFloorFactor`、`_evolution.py` 三处 guard + 一步 `solid_fv_step()`、BC 六面映射。
判据 P1–P4 见 §5.60.4 / §5.53.3。

复现：`.venv\Scripts\python.exe -m pytest tests/scalar/test_solid_fv_conduction.py -q -s`。

