# ax 无钳位基准重置：cap 移除裁决 + OF 设置审计/重做 + 三参数对齐（）

分支 `feat/ax-remove-drho-cap`（`a1b8e611`，自 develop 42fae096）。原始数据与
逐表读数：`_tmp/axgrid/REPORT.md`（Part 1-4，含全部腿的 CSV/VTK 路径）。

## 0. 裁决：`pyroMassSourceCap` 不物理，永不恢复（用户裁决）

±对称钳位（历史硬编码 1e-4 kg/m³/步）实测只放行烧失质量的 **3.66 %** 给流场
（物种/热保持全强度，报告 §20.1）——不是稳定护栏（无钳位 600 s 验收腿含爆发窗
全程有限），而是隐藏节流；688 K 时刻锚点与 OF 的「一致」曾被它承重（同日实测：
cap 1e-4→0 → te50 304→233 s）。已整体删除（`set_drho_cap`/字段/config 键，
键被 loader 命名拒绝），**不得以任何形式恢复**；2D/3D 的 F05 同名机制是另一
语义（#22 的 3D 侧裁决另行）。行为钉：`test_ax_pyro_mass_source` 26 项
（`test_the_cap_is_gone` / `test_chemistry_source_reaches_the_flow_uncapped` /
`test_cap_key_is_refused_loudly`）。

## 1. 口径发现：`units: si` 下入口速度是物理量（m/s）

`_load_flow_bc` 经 `si_velocity_to_lattice`（u_lu=u·dt/dx）逐格换算；
benchmark 文档 §17.4 的「直通无换算」只适用 `units: lattice`，已过时。
网格研究中按 LU 抄写会静默改变物理入口（本次 coarse 初版 2× 错误即此，
vmax 恰 2 倍暴露后修正重跑）。

## 2. 网格无关性（三网格，DT∝DX²、物理入口保恒、全在当前代码）

| 判据 | coarse 21×35 | base 41×69 | fine 81×137 | OF ofax |
|---|---|---|---|---|
| char/m0 @600s | 0.2016 | **0.2034** | **0.2034** | 0.2296 |
| te_Ys090 (s) | 195.9 | 197.0 | 195.1 | 171.5 |
| te_Ys050 (s) | 304.1 | 303.7 | 291.3 | 310.7 |
| TS_center 峰 (K) | 780.2 | 794.1 | 830.9 | 1011 |

产率网格无关（char 差 <0.01%）；时刻类单调收敛、每级 ±1-6%。**引用时刻类
判据须带 ±6%/加密级误差带**。（以上为 cap-时代轨迹；无钳位后的同表见 §3。）

## 3. OF 设置审计与无钳位重做（`axgrid_ofvel` 腿）

设置逐项核对（详见 `_tmp/axgrid/REPORT.md` §Part3）：颗粒/机理/壁温/入口
T/入口速度（本次修至 0.01 m/s）/换热/质量源语义 ✓；**不可对齐的结构差**：
Darcy ÷24000（§4）、孔隙气不可压 ρ=1、固相物性单值（§5）、P1 vs 表面等效
辐射（§4 已对齐为 border 层形式）、域截断（气隙 7.3 vs 40.3 mm）。

无钳位 + 0.01 m/s 与 OF ofax 的真实差异（Y_solid 曲线 rms 0.184，OF 自身
ofax↔of3d 离散 0.028 的 6.5 倍）：

| 判据 | LBM | OF ofax/of3d | 差 |
|---|---|---|---|
| Ys050 | 228.1 s | 310.7 / 320.0 | 早 27% |
| wood≤0.10 | 244.7 s | 361.7 / 369.7 | 早 32% |
| char 终产率 | 0.1715 | 0.2296 / 0.2295 | **−25%** |
| 中心放热峰 | 867 K @260s | 994 K @447s | −127 K、早 187 s |

capped 旧缺省参照：Y_solid rms 0.025（≈OF 自身离散，但由钳位买来；中心峰
−200 K、char1 600 s 未烧完）。**无任何现配置同时复现 OF 的时刻与放热峰。**

## 4. 三参数对齐（darcy / 换热比表面积 / 辐射）

- **气固换热**：OF constCONV 字典 `h=2.0 × SAV=1e5`；现配置逐字相同——
  **已在值，无可调**。
- **Darcy**：×64（1.6e8 m⁻²，coef_lu≈40）**NaN**——实证 §16 显式天花板
  （含孔隙演化后更紧）；×16（2.5e7）稳定但锚点仅 +4~7 s（噪声级）。孔内
  贯穿流量由产气速率决定（§26.1 闭合 0.74-1.07 同逻辑），渗透率不控烧失
  节奏；**忠实 6e10 只能走 DARCY_HIGH 隐式**（设计在档未实现）。
- **辐射**：对齐 OF 字典 `borderAs 180 1/m × borderL 1.5e-3 m`（只沉积
  边界层）= `volumetricSV + absorptionCoeff:180 + absorptionLayerThickness:
  1.5e-3`（S/V=540 1/m、220 壳格，求解器日志自称 "border-layer radiation
  (Zuk Eq.22)"）。**真杠杆**：wd050 260.2 s 落在 OF 252.9 上（+3%）、
  Ys050 缺口 −82→−39 s、Y_solid rms 0.184→0.134；combo（+darcy16）0.125。

对齐后最好腿仍差 4.5×（0.125 vs 0.028）；剩余缺口=①放热峰通道
（char1 温度史）②转化尾形（OF 减速尾 109 s vs 我们 29 s）③char −25%
（不受 darcy/辐射影响）——指向 §5 的固相物性与不可压孔隙气两项结构简化。

## 5. 固相物性：单值还是函数？（问答）

- **LBM 当前 688K 基准配置 = 单值常数**：k_s=0.20487 W/mK（=0.6×0.341，
  孔隙率折进导热，与 OF composedK 同口径）、cp=1800 J/kgK、α=1.807e-7
  （=OF wood α）。这是**选定的基准定义**，不是能力缺口。
- **求解器能力 = 函数**：`solid_capacity_model`（`_collision.py`，
  起单一定义）支持 CONSTANT / POLYNOMIAL / NASA7 / **MIXTURE**（按质量分数
  加权，Zuk Table 3：c_p,s=ΣY_k·c_p,k，wood 2400 / char1 1500 / char 1500），
  输运源（换热/辐射/扩散）与反应热归一（`_effective_solid_cp`）共用同一
  定义（修复了此前「两套 cp 口径」）；导热同样有 mixture 开关。切法 =
  `thermalPropertiesSolid.capacity/conductivity.type: mixture` +
  `thermalDiff.type: derived`。
- **OF = 多值**：`solidThermophysicalProperties` 按物种字典 wood
  K=0.341/Cp=1800/ρ=1050（表观 630）、char1/char K=0.156/Cp=1054，
  逐格 ρCp=rho·Cp·(1−porosity) 随组分演化（porGasiFoam-v2606 源码逐行读）。
- **mixture 不是免费午餐（已有实测）**：plic 忠实腿族 `_688_plic_drymix`
  （§18.2）tec99 1040 s vs dry 1095 s（te 略向 OF 移 5%）但 T_eff 634 K
  方向不利（§22）；688 cleanout 家族因此钉单值 OF-wood α 作为基准定义。
  若要在无钳位新物理下重测 mixture，应作为独立腿（`axgrid_mix`）而非缺省。

## 6. 测试与复现

- 回归（全部在本分支通过）：`test_ax_pyro_mass_source` 26、smoke_ax_drho +
  config_path 13/8skip、strict multiphysics 守恒 14、format hygiene 28、
  axisym 快速道（见报告尾）。
- 腿数据：`_tmp/axgrid/run_{coarse,base,fine,nocap,uncapped,ofvel,rad,
  darcy16,combo}/`；对比工具 `_tmp/axgrid/{analyze_legs,profiles,
  of_bench_compare}.py`；入口逐步探针 `inlet_probe.py`。

## 7. 反应动力学对齐核验（ 补，用户质疑点：反应不一定完全一致）

逐项对照 `data/reference/park2010_kinetics.csv`（Park 2010 原文提取）与
`data/reference/zuk2022_tga_reference.md`（Zuk Table 5/9/10 = OF 实跑值）：

| 项 | Zuk T5（OF 实跑） | 本配置 | 判 |
|---|---|---|---|
| k1 wood→tar | A=2.0e10, E=1.48e5, dH=+1.1e5 | 同 | ✓ |
| k2 wood→char1 | A=2.51e7, E=1.17e5, dH=0 | 同 | ✓ |
| k3 char1→char+gas | A=1.38e10, E=1.61e5, dH=−2.1e5, γ=0.65 | 同 | ✓ |
| 初始组成 | **macro TGA: moisture 0, wood 1.0, ε0.4**（T9） | 无 moisture、wood 1.0、ε0.4 | ✓（干燥反应 k0 两侧都不激活） |
| 速率形式 | Park 一阶 dX/dt=A·exp(−Ea/RT)(1−X) | mass-based 一阶（rate=k·ρ_reactant） | ✓ 数学等价（ρ0=630 归一） |
| ΔH 路由 | 固相反应热进固相能量方程；气得出生焓（heatUpGas） | has_solid_reactant→TS + §27 焓伴生 | ✓ |
| 入口 N2 T=688 K | T10 记 `T=305K?`（提取存疑），算例文件核为壁温 | fixedValue 688 | ✓（§15 已裁定） |

**结论：反应动力学的全部可对齐项已经与 OF 逐字一致**（不是近似）——常数、
化学计量、产率 γ、初始水分态、速率形式、热路由。剩余的不可比点只有集合态
物种定义（OF 的 lumped "gas" vs 我们 syngas，在不可压 ρ=1 孔隙气里只影响
物种簿记，不影响 ρ/u）。因此 §3 的 char −25% 与放热峰缺口**不是动力学错位**，
而是同一套动力学在不同温度史下的必然结果（k1/k2 分支比随温度指数变化：
快而热的烧失走 wood→tar 多、char1 少 ⇒ char 少；OF 慢烧在低温区停留长 ⇒
char1 分支多 ⇒ char 多）。改善路径在热通道（固相物性/孔隙气口径/放热峰
温度史），不在动力学常数。

## 8. 浓度场诊断（用户质疑：实际浓度/氮气补位/分数扩散；ofvel 帧 t=250s 定量）

**三个语义问题的直接答案（代码+帧证据）**：

1. **浓度场 = 绝对浓度 ✓**：D2Q5 输运/平衡态作用在 φ（kg/m³，`use_rho=True`
   时 Heq=r·(S·ρ)）；分数 sp_S=max(0, φ/ρ_local) 是导出量，**无上夹持**
   （实测 Y_tar 最高 1.060、38 个格 >1，集中在颗粒表面格——物种扩散 d_lu=0.02
   快于流密度松弛 ⇒ 局部 ΣY≠1：全域 ΣY∈[0.001, 1.06]，1820 格偏离 1 超 5%）。
   OF 的 ΣY=1 约束在我们这里不成立。
2. **惰性氮气 = 独立输运场，无补位语义；且入口不补入（实锤缺陷，A8）**： 守恒修复有意删除了 legacy 的 N2=1−Σothers 补位（防 Σφ>ρ 时销毁
   惰性质量），N2 按普通非 FIX 物种守恒输运（φ_N2 全局守恒，审计漂移 6e-10）。
   **但入口 fixedValue 面是零穿透**（A8，`_reseed_scalar_face(…, phi_own)` 用
   本格库存重播种，prescribed 值只写读出）：帧证据——t=0 全域 N2=1.0000；
   t=30 s（热解未开始、d N2≡0、几乎零产气）**全域 2788 格只剩入口面 j=0 的
   41 个读出格 N2=1.0，其余全部 <0.01**；颗粒内 Y_N2=0 从此永久保持。物理
   图景：初始 N2 库存 ~2 个通道冲刷时间（≈7 s）内被载流吹出出口，而入口
   组成永远补不进来 ⇒ 600 s 腿的 99% 时间里"载气组成"不存在（入口角区
   ΣY≈0.0009 的组成空穴即此）。OF 的入口是真 Dirichlet，N2 连续入库。
   "数值上无害"的旧判读（ A8 登记时）**只对闭域/短程成立**，
   开放长程流动下不成立——升格为已确认缺陷（修复方向 = 入口真水库播种，
   A8 登记时已注明需专项验收）。
3. **扩散通量 = 绝对浓度梯度，非分数形式**：mass_fraction 形式
   （∇·ρD∇Y，含密度修正）只在 2D 非轴对称 AB-BGK 实现
   （`config/_species_diffusion.py::_mass_fraction_supported` 明确排除
   axisym/3D/AA/MRT）；ax 走 concentration 形式。定量（t=250s 表面壳）：
   两种形式的通量差 |Y·∇ρ|/|∇φ| ≈ **3%**（本不可压格子里 ρ 仅 ±12%）——
   **次级**；但 OF 的 ρ_g(T) 变化 ~2×，该差在 OF 口径下会被放大。

**对"27% 快"的归因链（关键）**：model-3 无二次气相反应——反应速率只吃
固相密度（FIX 场）与温度；tar/syngas 是惰性终产物；气体质量源 drho=产率。
⇒ **浓度场的全部上述缺陷不反馈烧失节奏**。它们污染的是组成读数（作为
"组分场"是坏的）与未来启用二次化学（park_open 家族速率吃 φ_tar）的正确性。

**三通道诊断判决**：
- 流场：清白（入口交付 1.004、质量账 0.74–1.07、壁动量自闭合、守恒门全绿）。
- 浓度场：语义三缺陷如上；A8 入口是实锤 bug（升格登记），但对本基准的
  烧失节奏无反馈。
- 温度场（能量）：守恒门绿，但**放热峰 −127 K / 早 187 s** 的热通道是
  剩余主嫌疑——孔隙气热容口径（我们的 ρ_cfg·cp=1000 vs OF ε·ρ_g·cp≈207，
  5× 差，§26.4）、固相物性单值（char 段 k/cp 不随组分）、不可压 ρ=1
  （吹流一半）——与 §4-§5 的结构差清单收敛到同一组。

## 9. 修复落地（ 第二批，用户指令：修 bug + ax 改 2D 扩散处理 + 热通道对齐）

**A8 真水库（bug 修复）**：`sync_scalar_g_at_boundary` 物种 fixedValue 面的重播种
源从 `phi_own`（本格库存 = 零穿透）换成**处方值** `sp_bc_val[face]`，轴入口角
(0,0) 单独补喂（此前既不在 `elif i!=0` 里也无任何写入者）。告示
`_warn_species_fixedvalue` 随零穿透语义退役；`test_ax_species_fixedvalue_advisory`
重命名为 `test_ax_species_fixedvalue_reservoir`（4 项正向契约：壁面馈入 /
轴入口角馈入 / zeroGradient 库存语义不变 / 告示退役）；
`test_ax_wall_dirichlet_max_principle` 物种匀场腿按新语义改写（内部单调升向
壁值、不越界、峰值钉壁邻行）。**注意：fixedValue 入口腿的物种轨迹相对归档
改变（N2 现在被连续补入）——这正是修复目的；烧失节奏不受影响（§8）。**

**ax mass_fraction 扩散（2D 形式移植）**：物种碰撞后加
`(1−ω/2)·w5·Y·(e·∇ρ)·r` 修正（z 向生效；径向由 F_des 记账全权）+ 径向
`F_des ⊃ +d_lu·r_face·Y_face·(ρ_here−ρ_nb)`（融合记账与
`_substep_face_flux_SP` 子步两处）。配置走
`chemicalProperties.diffusionForm: mass_fraction` 显式 opt-in（ax + AB + BGK；
缺省仍 concentration 保归档对齐；3D/AA/MRT 仍拒绝）。反捕获契约测试：
同 ∇ρ 同窗，mass_fraction 的 Y 漂移 < concentration 的 1/10
（`test_ax_species_mass_fraction.py`）。

**顺带修复（develop 既有）**：`RE_ADV_WINDOW/RE_ADV_CALIBRATED_EPS` 类属性
在合并中被单侧丢弃而用途保留——多孔 Re_adv 告示一触发即 AttributeError
（aligned 腿的 MIXTURE/derived 路径首次踩中）。从 0db3e614/97c1054a 恢复
（窗口 3.0、已标定域 eps≤0.1）。

**热通道对齐（无 cap、无魔法数）**：aligned 腿 = ofvel + mass_fraction +
固相 MIXTURE（`thermalDiff: derived` + `conductivity/capacity: mixture` +
`solidCond` wood 0.25/inter 0.2/char 0.2、`solidCp` 2400/1500/1500 —— Zuk
Table 6 逐字）+ border 层辐射（ab=180×λ=1.5mm，OF 字典逐字）。读数见
`_tmp/axgrid/REPORT.md` Part 5（腿完成后补）。

## 10. 收尾状态（ 晚）：几何延长 + NaN 二分（用户指令：颗粒前后留长区域）

- **几何**：轴向 34→64 mm（颗粒居中 z=32 mm，上下游各 19.3 mm ≈ 1.5R，
  原 4.3 mm ≈ 0.34R 太短——进出口射流/回流直接影响颗粒）。新基准腿
  `axgrid_long`（41×129，DX=5e-4/DT=1e-3，MIXTURE 固相 + border 层辐射 +
  入口 0.01 m/s + 真水库入口 + 无 cap）运行中（ETA ~4 h）。
- **NaN 二分（34 mm 几何上，判定完成）**：aligned2 = concentration 扩散 +
  MIXTURE 固相 + border 层辐射 + 水库入口 → **同样在 ~342–381 s NaN**
  ⇒ 排除 mass_fraction 与 cap 移除；**NaN 在 MIXTURE 固相 + border 辐射
  的热通道组合**（rad/darcy16/combo 三腿 = 常数固相 + 同样辐射/入库，全部
  600 s 干净）。NaN 相位 = char1 富集段，签名指向烧失后期孔隙率↑/ρ_s↓
  ⇒ 每焦耳 dT 放大（容量塌缩）+ k3 放热的局部尖峰。下一步 = MIXTURE
  路径专项探针（小夹具逐步 dump cp/ρ_s/α/dT）。
- **对齐腿锚点方向（NaN 前有限数据）**：te_Ys090 = 295.1 s（ofvel 无钳位
  基线 181.2 s、OF 171.5/199.5）——热通道包把烧失从「过快」推到「过慢」，
  **OF 位于两档物理旋钮之间**：border 辐射/固相 MIXTURE 的形式已把方向
  摆对，过慢的修正（例如辐射边界层与固相 k 的口径细调）待 NaN 修复后进行。

## 11. NaN 定位与解决（ 深夜，用户指令：100mm + 定位并解决）

**定位（密集帧重放探针，2 s 分辨率）**：NaN 出生于 t≈343–344 s——**速度 v、
Ts、Tf 全 NaN 而 ρ、ρ_solid 有限**（质量矩幸存、动量/温度死亡）；出生前
最后有限帧（t=342）所有导出量（含源项 dTs/dTf）完全健康、无任何前兆尖峰。
该签名 = **多孔 `_geq` 平衡态 1/ε 放大的对流不稳定**（AGENTS「低 darcy
发散」节的已记录根因）：无钳位爆发放把孔隙 Re_adv 推过不稳定窗，动量矩
爆穿 f32 而 §质量矩（ρ）独立守恒。

**触发要素二分（34 mm，同死亡窗 342–381 s）**：
| 腿 | 组合 | 结果 |
|---|---|---|
| aligned2 | concentration + MIXTURE + border + 水库 | NaN @342–381 |
| B4/B3（互为重复对照）| 同上**去 MIXTURE**（常数固相）| **420 s 全程干净**（末端 vmax 0.0312，两腿一致）|
| superficial 验收 | MIXTURE + border + 水库 + **去 1/ε** | **420 s 全程干净**（vmax 0.0303）|

⇒ MIXTURE 固相把烧失相位后移，使爆发放撞上孔隙率演化后期（热容塌缩格）；
而不稳定本身的根因是 1/ε 放大的动量矩。

**解决（派生修复，非 cap 非魔法数）**：`flowProperties.
porousEquilibriumSuperficial: true` = `_geq` 二阶项去掉 1/ε 放大（superficial
速度平衡，AGENTS「低 darcy 发散」节四次独立验证「去掉即干净」的根因修复）。
缺省 **False**（归档逐位不变）；新管线测试
`test_porous_eq_superficial_flag_reaches_solver`（12 passed 守卫套件）。
**注意**：该开关改变多孔动量本构（superficial vs interstitial 读法），
多孔 V&V（Brinkman 界、渗流族）需按族重验——Brinkman 界验收当时是在
1/ε 形式上做的，`u = ε·a/β` 的推导需按新平衡重推（开放项）。

**100 mm 正式腿**：`axgrid_long100`（41×201，MIXTURE + border + 水库 +
mass_fraction OFF + superficial ON + 入口 0.01 m/s + 无 cap）已启动（过夜）。
NaN 前测试全绿；其 600 s 轨迹 = 新几何 + 全对齐物理的基准读数。

## 12. 100 mm 基准腿终读数（修复验证 + 新几何，600 s 全程零 NaN）

`axgrid_long100`（41×201，颗粒居中 z=50 mm 上下各 ~24 mm；MIXTURE 固相 +
border 层辐射 + 水库入口 + 入口 0.01 m/s + concentration 扩散 + superficial
平衡 + 无 cap）600 s 完成、**零 NaN 哨兵**——修复在延长几何上成立。

| 判据 | long100 | OF ofax / of3d | 差 |
|---|---|---|---|
| te_Ys≤0.90 | 297.6 | 171.5 / 199.5 | 慢 48–73% |
| te_Ys≤0.50 | 345.9 | 310.7 / 320.0 | +8–11% ✓ |
| te_wood≤0.10 | 357.0 | 361.7 / 369.7 | −1–3% ✓ |
| te_Ys≤0.25 | 358.5 | 441.7 / 450.7 | 快 19% |
| char/m0 终值（char1 已耗尽=真终值） | 0.1706 | 0.2296 / 0.2295 | −26%（结构性，不变） |
| TS_center 峰 | 848.1 K | 1011 / 966 | −118–163 K |

**形状判读**：与前 34 mm 各腿相比，转化窗被**压缩**——起始慢于 OF
（Ys090 297 vs 172–200）、中段与末段木消耗落进 OF（±1–11%）、但 char1 尾段
快于 OF（Ys025 358 vs 442–451）。OF 的烧失有更长的减速尾（char1 步在
较低温度下拖更久）。char −26% 与放热峰 −120~160 K 两项结构性缺口不变。

## 13. 开发项收口（）

**① 多孔 V&V 迁移（superficial 平衡）：解决 ✓**
`test_guo2009_porous_brinkman_profile` 加 superficial 孪生腿：三网格收敛序
与 0.055 容差与原腿一致——稳态主平衡 u = ε·a/β·[1−I0(λr)/I0(λR)] 不依赖
平衡态二阶项的 ε 标定（该项只进 Brinkman 边界层修形的 λ）。主验收迁移
成立（e73a3ef9）。

**② mass_fraction 生产积分稳定性：未解决，降级为实验性 opt-in**
复测腿 `axgrid_mf_sup`（mass_fraction + superficial + z-only 修正，34 mm，
400 s）：**无 NaN**（momentum 修复对 mass_fraction 同样成立），固相/热
轨迹完好（wood 燃尽、char 平台 0.165×m0、TS_c 707.9 K——再证 §8「浓度场
不反馈烧失」）。但 **tar/syngas 场在燃烧段爆炸**：全局积分冲到 1.33e18 kg
（物理量级 ~1e-5）。z-only 去双重计数后仍炸 ⇒ 移植还有未定位的生产级
缺陷（点火相位触发；均匀场/小夹具不可见）。处置：
- `diffusionForm: mass_fraction` 在 ax 保持**实验性 opt-in**，基准族用
  concentration（与归档一致、稳定）；
- 复现 = `_tmp/axgrid/axgrid_mf_sup.yaml`（400 s 即可，爆炸在燃烧段）；
- 移交线索：爆炸出现在 tar 生产开始后；F_des 的 Y·Δρ 项与碰撞侧 z 修正
  均为嫌疑；ΔΗ 记账（`_validate_chem_ledger` 类）与 FCT 资金钳的交互未查。

## 14. mass_fraction 反扩散模定性 + develop 演进版重验（）

- **bisect 定率**（AX_MF_ZCORR/AX_MF_FDES 环境门，150s 窗口对数斜率）：
  全形式 0.151/s；仅 F_des Y·Δρ 项 **0.149/s（主载体）**；仅碰撞侧 z 修正
  **0.247/s（单独更糟）**——两部件携带同号反扩散耦合，全开时部分相消。
- **模形态**：tar 自 t=5s（f32 尘埃 6e-17）起以恒定速率指数增长（~1.4e-4/步），
  与产气（点火在 ~300s）无关——修正项以**体积源**（∝ Y·∇ρ）而非守恒通量
  （∇·(Y∇ρ)）的形式进入 ⇒ 纯放大无阻尼。2D Cartesian 版通过其收敛测试的
  语境（预设光滑 ρ、无生产、短窗）不可迁移到 ax 的融合 FV 结构。
- **develop 演进版重验**（本地 develop eaa2f291 含 3D 移植与分阶段请求，
  `axgrid_mf_dev` 腿 400s）：**同样爆炸**——tar 1.329e18 / syngas 1.63e15
  （与 4a793db2 版逐字同量级）；无 NaN（superficial 修复有效）、固相/热轨迹
  完好（再证浓度场不反馈烧失）。⇒ 发现适用于演进版，**修复需要专门推导
  （flux 形式 + 离散 CE），移植保持休眠**。
- 复现数据：`_tmp/axgrid/sampling_axgrid_mf_dev/`（develop 代码）；
  复现配置 `axgrid_mf_dev.yaml`（400 s 即可）。

## 15. MIXTURE 固相 100mm 对照：实测不可区分（）

`axgrid_long100_mix`（100mm + MIXTURE 固相 + border 辐射 + 水库入口 +
superficial，600s **零 NaN**——superficial 修复解锁了此前被 `_geq` 1/ε
不稳定阻塞的 MIXTURE 组合）vs `axgrid_long100`（常数固相 1800/0.20487）：

| 探针 | max 差 |
|---|---|
| TS_center | 0.005 K |
| 孔隙气 r=6.25mm | 0.013 K |
| 固相 r=12.2mm | 0.037 K |
| wood 积分 | 1.5e-8 kg（相对 ~5e-6） |

全部锚点（te 族/char 终值/峰温）四到五位一致。**机制**：本基准是
交换/辐射的体积加热控制（§24「辐射驱动」），热量按格就地沉积而非
导热限制——固相 k/cp 的单值 vs 按物种加权（wood 2400→char 1500、
k 0.25→0.2）几乎不动轨迹。⇒ §5 的「单值 vs 多值」问题**实测结案**：
单值选择有背书，MIXTURE 复杂度对本家族不必要。烧失尾形/char −26%
缺口的归因进一步收窄到**不可压孔隙气口径与孔隙-骨架几何**。

(实现注意：`capacity/conductivity: mixture` + `solidCond/solidCp` 表
按 drymix 版式配置，loader 接线经 `_config_loader.py:1013` 验证生效。)

## 16. Darcy×64 + superficial 探针：显式力天花板确认，判决数据移交 expint 线（）

`axgrid_sf_darcy64`（×64 Darcy = coef_lu 40 + superficial，420s 窗）：
**t=73.2 s NaN**——内置 NANCHECK 抓到种子 = 轴格 (0,0) 径向速度。比旧版
（pre-superficial，即时死）撑得更久但仍在爆发相失稳。

**机制定位**：t≈73 s 恰为孔隙率演化把 ε 推过 0.4 之时——β = ε·ν·coef_lu
穿过 **2.0 = 代数隐式解 Padé (1−β/2)/(1+β/2) 的符号翻转边界**（`_acceleration`
docstring 明载 β>2 时 Padé 变负 = 动量反射）。即：×64 的死因不是 sink 率
上限本身，而是**大 coef × 孔隙演化耦合触发的 Padé 反射**。

**判决数据移交 `feat/ax-drag-expint-default` 线**：该线的 exact-integrator
否决（G2 红，「不是管高 Darcy 墙的旋钮」，09-28）是在 **pre-superficial** 下
做出的；superficial（去 1/ε）+ exact-integrator（阻尼不翻号）的**组合未测**——
本探针的 β 穿越签名提示该组合值得一条腿。DARCY_HIGH 隐式力项
（§16.1，无条件稳定）仍是忠实 6e10 的终局方案（coef_lu 1.5e4 距 ×64 的
40 还差 375 倍，任何显式/Padé 形式都到不了）。

×64 探针即废（NaN 后无采样价值）；结论以本节为准。

## 17. ×64 Darcy 失稳：已解决（superficial + exact-integrator 组合，）

`axgrid_sf_darcy64_ei`（×64 Darcy + superficial + `darcyExactIntegrator: true`，
420s）：**全程零 NANCHECK、exit 0**——对照：无 EI 时 superficial 版死于
t=73.2 s（Padé 符号翻转）、无 superficial 时即时死。**该组合解决 ×64 级
Darcy 的生产稳定性**：精确指数积分器的阻尼 (0,1] 对任意 β（含孔隙演化
推过的 β>2）永不翻号，正是该缺陷的设计对策；其 09-28 的"缺省"否决
（G2 红）不适用于高 Darcy 腿的 opt-in 使用。

| 判据 | EI 腿 (×64) | 无 EI ×64 | superficial 基线 (darcy ×1) | OF ofax |
|---|---|---|---|---|
| 420s 末端 vmax (LU) | 0.0389（有限） | NaN | — | — |
| t=342s（旧 NaN 窗）vmax | 有限 | — | — | — |

锚点读数见 `analyze_legs.py axgrid_sf_darcy64_ei`。**边界不变**：
coef_lu 40 距忠实 6e10（1.5e4 LU）仍差 375 倍——终局方案仍为
DARCY_HIGH 隐式力项（§16.1）；EI 只是把显式可用域从 ×1 抬到 ×64。
expint 线（feat/ax-drag-expint-default）的"缺省"否决维持：本结果只
支持**高 Darcy 腿的显式 opt-in**，不支持全局缺省翻位。
