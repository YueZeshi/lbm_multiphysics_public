# 几何测度、物种台账与边界采样的不变量（R88–R91 详情）

> `CONTRIBUTING.md` 的 R88–R91 只留规则句 + 一条怎么查；本文件存「为什么」的完整叙事与证据指针。
> 行号引用绑 `ec882ea6`（2026-11-05）。

## R88 几何测度算出来，不采样分配

2026-11-04 的 3D `surfaceAreaMode: analyticSphere` 用 Fibonacci 球面采样把 `4πR²/count ≈ 1.25e-7 m²`
整份塞给 `cKDTree` 找到的最近**下角点**单元。样本面积之和恒等 `4πR²`，所以「总量守恒」腿一直是绿的；
但 R=12.7 mm / DX=1 mm 实测 3002 个 cut cell 里 **1047 个（35 %）拿不到任何面积**、其余格逐格相对误差
中位 100 %（mean 339 %、p90 270 %）——等于一半球面永不加热，且面积落点与真实 patch 无对应关系。

修法是解析积分：`src/LBM/GEO/_volume_fraction.py` 的 `_arc_in_rect`（圆周落在 (y,z) 矩形内的角测度）/
`_sphere_box_patch`（patch = `∫R·arc(ρ(x))dx`，面板在矩形边界与角半径处切分，自适应 Gauss-Legendre）/
`cartesian_sphere_patch_areas`。实测 Σ = `4πR²` 到 +8.9e-16、3025→3002 个 cut cell 全部有面积、
每轴 25 个内部薄片满足 Archimedes `2πR·dx` 到 1e-15。

PLIC 本体（`run_strict_geometry` → `linear_cube_fraction_and_area`）**无需调整**：cut cell 数 3002 =
精确计数、复原前总面积 −0.006 %、逐格中位误差 3.6 %、无缺失格也无幽灵格（一阶局部重建，曲率误差由
总面积复原吸收）——这条读数就是「用户问 PLIC 要不要调」的答案。

**判据**：逐格门必须同时含「行/壳不变量」（球面 = Archimedes `2πR·h` 逐行成立）与「无缺失格」两条腿。
只钉总量的门会被采样分配骗过。门 `tests/core/test_analytic_radiation_area.py`；
证据 `tests/docs/experiments/park6_3d_2026-11-01/README.md` §7.18、devlog `2026-11-05.md`
e-2026-11-05-06，提交 `e60fd054`。

## R89 反应源项与固相库存必须同相位

显式源项方案里，气相物种在**碰撞相**消费上一宏量步写下的 `dS`（3D `_ab_scalar_collide_source`、
`_aa_chemistry_point`；ax `step_ab_scalar_sources` 的 D2Q5 碰撞）。如果同一宏量步里先用**新算出的**
`dS` 更新 FIX（固相）库存，固相就领先气相一步：气→固反应（`tar => char`）第一步固相已经涨了，而气相
要等下一步才付款，首步的付款永远不发生。

实测（`A => B`，气→固）：

| 格式 | 修前 | 修后 |
|---|---|---|
| ax（5 步，环体积权重） | A 100 → 99.617432，B 0 → **0.477862**，净 **+0.0953**（转移量的 25 %） | B 0 → 0.382577，净 **+9e-6**（f32 舍入） |
| 3D（每步） | 首步 A **+3.2e-6** 而 B **+106.2999**，第二步 B 只 +53.99；10 步净 +0.239（0.11 %） | 逐步 `dgas = −dsol` |
| 2D（对照） | 每步 dA ≈ −dB（净 ≤ 4e-7/步） | 同前（不动） |

2D 一直同相位（`_macro_fix_inventory_step` 在 `update_dS` 之前；MRT 分支另有
`_macro_species_mrt_correction` 用 dS 差值补偿），3D SLBM 也同相位（`_slbm_macro_chemistry` 在同一遍里
既应用 FIX 又注入气相源）。只有 3D AB/AA 与 ax AB 曾错位，修法是把 FIX 库存应用挪到 `update_dS` 之前。

ax 子循环的隐藏陷阱：跳过步（`src/LBM/LBM_ax/_step_sources.py:1600-1606`）原本把 `sp_FIX_dS` 也清零，
改成「下一个活跃步才消费」之后必须只清 `sp_dS`/`drho`、保留 FIX pending，否则 interval>1 时固相份额
永久丢失（`tests/axisym/test_ax_chemistry_subcycle.py` 立刻红）。

门 `tests/core/test_gas_solid_ledger_2d3d_ax.py`（3D AA/AB + 2D 对照 + ax 四腿；逐步闭合 + 首步不得
单边动 + 累计漂移 ≤1e-6）；种回修前的代码三条腿全红。提交 `f5313cee`，devlog e-2026-11-05-10。

## R90 边界通量采样必须点名面

`sampling.items` 的 `outlet_flux`/`inlet_flux` 用 `_parse_flux_face`（`src/LBM/sampling.py:153-180`）
解析 `face`，缺省是 `x+`/`x-`（ax 缺省 `z+`/`z-`）。2D/ax 的流向面恰好就是缺省轴，所以缺键一直没出事；
3D 盒子的 `left`/`right` 通常是 `wall`（`_face_axis_3d`，`src/LBM/LBM3D/_bchandler.py:70-81`：faces 0-1
= x 法向、2-3 = y 法向、4-5 = z 法向）⇒ 采样面通量按构造恒 0。

后果是**账**不是解：归档 T879 150 s 臂追踪质量 5.4056e-3 → 3.417e-3 kg、产物只解释 7.63e-4 kg、outlet
累积 1.18e-13 kg ⇒ 「初值 36.8 % 的质量缺失」。同一算例的化学内核自证守恒（完整 park6 七反应 3D 400 步
净漂移 5.4e-9 相对），气相容量反证（自由体积 8.43e-4 m³ × ρ≈0.4 ⇒ 最多容 3.4e-4 kg，装不下缺的
2.75e-3 kg）⇒ 质量早已出域，只是没人记账。

修法 `scripts/experiments/fix_flux_sampler_face_3d.py`（全语料 34 个 3D 配置 / 68 项补 `face`，
`--check` 归零）+ 生成器 `scripts/experiments/build_park6_3d.py` 直接写 `face: y+`/`y-`。门
`tests/misc/test_flux_sampler_face.py`（4 腿；种回删一个 `face: y+` 即红）。提交 `ec882ea6`，
README §7.22，devlog e-2026-11-05-11。

## R91 3D 入口面必须与来流方向同法向

同一次排查暴露的更深一层：twin 的入口挂在 `down`（y 法向），速度却写 `[0, 0, 0.01]`（z 向）
⇒ 入口面法向分量恒 0、不透流，域变成**闭合炉**。温度/物种曲线本身看不出异常，只有「出流通道恒 0」和
「质量对不上」会指向它。

判据 `src/LBM/config/_bc_throughflow.py::inlet_throughflow_advice(face, velocity)`：按
`FACE_NORMAL_AXIS_3D` 取面法向轴，要求速度在该轴上非零；文案点名面、法向轴、速度分量、`closed furnace`、
`forward/back for a z-axis tube` 与 baseline。`--check-config` 对**不在 baseline 的**切向 inlet 报
ERROR 并 exit 1；运行期 `app.load_boundary_conditions` 打 ERROR 级日志。已归档的 47 份历史 twin 冻结在
`scripts/experiments/legacy_tangential_inlet_baseline.txt`（只 warning，不追溯）。

门 `tests/misc/test_bc_throughflow.py`（6 腿：语料分母、新 offender 即红、baseline 陈旧条目也红、
advice 语义、文案 token、2D 不判、planted 牙腿）。种回：把一份切向 inlet 配置 `git add -f` 进语料
⇒ 门红、`-k` exit 1，清理后回绿。devlog e-2026-11-05-12。

**后果必须与读数一起读**：历史六温度战役是在闭合炉里跑的，它们的物种/温度曲线不含对流出流；轴向忠实版
（入口挂 `back`、出口挂 `forward`）是
`configs/park6_3d_2026-11-01/variants/T879_park6_3d_end50_dar1e07_axial_bc.yaml`，等 GPU 空出后与
闭合炉版对跑，替换现役归档前要先记清口径差别。
