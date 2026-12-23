# benchmarks/dev2d — LBM2D 开发算例套件

四个 2D 原生开发算例，每个带数值判据（`pass` 字段 + `metrics/<case>.json`）。
开发回归用，非论文级对标（论文级 V&V 在 `benchmarks/vv2d/`）。

```bash
.venv/Scripts/python.exe benchmarks/dev2d/run_dev_suite.py            # 全套
.venv/Scripts/python.exe benchmarks/dev2d/run_dev_suite.py --cases couette
```

## 算例与判据

| # | 算例 | 构造 | 验证对象 | 判据 |
|---|---|---|---|---|
| 1 | couette | 直接构造 f64，20×40 | on-grid 无滑移壁、线性剪切 | 斜率误差 <1e-3、R²>0.999999、上下剪切对称 |
| 2 | combustion_0d | config dict，12²，F=>P 放热 | 化学链质量/能量账本 | 碳守恒 <1e-3、绝热温升 (1060 K) <2%、物种和 =1 |
| 3 | combustion_front | 直接构造，240×24，热条带点火 | 反应-扩散锋面传播 | 速度锚 0.2193 m/s ±10%、账本闭合、T≤1500 |
| 4 | pyrolysis_particle | thick_particle_2d.yaml 全程 45 s | 2D 热解链回归锚 | conv 87.56% ±10%、TS_c 440.25 K ±2 |
| 5 | h2_0d_ignition | GRI H2 机理 yaml（NASA7+elementary） | chemkin 输入链 + 元素/能量守恒 | T_max 在 cv 绝热窗 [3950,4200]、H 元素漂移 <1.5%、质量精确 |
| 6 | pyrolysis_layer | 全域多孔生物质层 + 热气穿层（小达西） | 稳定性回归锚（见开放缺陷） | 有限性、v_max<0.1、T_max=873（三达西腿 2.5e4..2.5e6 稳定） |

当前读数（ 建立）：couette 斜率 1.3e-7%/R²=1.0；0D 碳账本
8.3e-7、绝热温升误差 4.6e-5%；front 0.2193 m/s；热解 conv 87.56%/
TS_c 440.25 K；H2 点火 T_max 达 cv 绝热窗、元素漂移 H 0.59%/O 0.12%。
全套 ~16 min CPU。

## H2 化学链（h2_0d_ignition + h2o2_gri_mech.yaml）

`h2o2_gri_mech.yaml` = GRI-Mech 3.0 H2/O2 子机理转换的 app yaml
（9 物种 NASA7 + 27 条 `kinetics: elementary` 反应）；转换器
`scripts/experiments/gri_h2o2_to_yaml.py`。elementary 模式 = 非首反应物
浓度折入速率 + 摩尔化学计量记账（`_reaction_base.py`，opt-in，park
一阶路径逐位不动）。注意：NASA7 物种输入曾被
`set_specie_NASA7` 静默丢弃（thermo_model 未翻转，反应热恒 0）—— 修复。机理为正向不可逆 + N2 显式三体近似（见 _meta）。

## 构建过程中实测的求解器特性（结论已写进算例注释）

1. **直接构造的 TF.capacity 默认 0**：不调 `set_fluid_capacity` 时反应热
   dS 除以 0 → 场 NaN（combustion_front 首版锋面钉死不动的真因）。
   config 路径不受影响（loader 显式设置）。
2. **直接构造默认 COMPRESSIBLE eos**：反应升温驱动 rho 场（实测 0.6→4e23、
   |v| 打满限幅器、全场状态 wipe）。front 算例显式
   `s.eos = INCOMPRESSIBLE`。做反应-扩散开发算例必须设。
3. **流动粘度贴稳定性悬崖会放大舍入噪声**：nu=0.01（ω=1.887）时一个
   固定域内点的 1e-12 扰动 4k 步长满限幅器；nu=0.05（ω=1.5）阻尼。
4. **锋面速度由 kr·dt 主控，扩散缩放（dx/2, dt/4）不构成 dt 收敛**：
   dx/2+dt/4 细化对跑出 4.08×（= dt 比）速度差、跨越步数相同。front
   算例因此定位为回归锚，不做收敛判据。
5. **临界点火尺寸**：热条带物理宽度减半（dx 减半时格数不变）会低于
   临界尺寸熄火——front 算例按物理宽度（1.2e-4 m）取格数。
6. **config 路径 temperature=true 必须有 thermalPropertiesSolid 段**、
   outputControl 需要 log/vtk/snapshot 三段——纯流体反应算例的最小
   config 骨架见 `_combustion_config`。

## 已知边界

- combustion_front/pyrolysis_particle 是回归锚（确定性单配置读数），
  改动求解器后读数漂移超出锚带即信号，不代表精度等级。
- pyrolysis_particle 的锚点是 2D 闭式炉（无辐射）自身读数；CONTRIBUTING.md
  的 2.11%/629.3 K 属于 ax mode-20 DT=5e-4，勿混用。
- thick_particle_2d.yaml 原文件 arch: gpu（Windows 原生机落 Vulkan 触发
  SPIR-V u64 硬错），套件内强制覆盖 cpu。

## 开放缺陷：2D 固相标量体积源项饥饿（pyrolysis_layer 复现器）

生物质层算例（40×20mm 全域多孔床、873K 热气穿层 0.05 m/s、dc=2.5e4..2.5e6、
eps=0.5、有效床层 D_solid=3e-5）实测：气固换热 TS.dS 入账精确（面柱
+2.55e-3/步 = 2.55 K/步），但 TS 实际仅 ~0.1 K/步，45s 即达伪稳态
（TS_max ≈ 375K 恒定，300s 逐位相同）。该伪稳态**违反能量守恒**：
入口气 873K 进、出口气 ~300K 出（携带殆尽）、绝热侧壁、床温恒 375K
——热量被删除。G 场级定位：TS 的 G_comp 恒零（collide→G 写入丢失），
物种路径 bgk_collide_D2Q5 全权重精确（0D F=>P 热账本 4.6e-5%）→
定域于 TF/TS 温度 collide/stream 链的 TS 支路。稳定性本身干净：
三达西腿无 NaN 无振铃（u=0.1 时 dc≤2.5e5 会 NaN——小达西欠阻尼
边界，u=0.05 稳）。修复后启用 front_frac>0.7 / conv>40 物理判据。

G 分布场级定位（，pyrolysis_layer 逐点时间序列）：TS.dS 入账
精确（面柱 +2.55e-3/步，热交换公式逐位吻合），但 TS 的 G_comp 分布
恒为 0——源项在 collide→G 写入环节整体丢失，2 步延迟后仅 ~8% 从 +x
单一方向槽泄漏到达；纯炉模式（无流动）同样被压 → 与流动无关，定域
于 TF/TS 温度 collide/stream 链的 TS 支路（物种路径 bgk_collide_D2Q5
全权重入账精确无此问题：0D F=>P 热账本 4.6e-5%）。注意到
_split_temperature_stream 的 TS bounce 写 `G_comp[LR[k]][i]`（原地），
而 solid=0.5 的多孔格 TS 与 TF 共享同一 confine 门（solid>0 vs solid<1），
两个温度场在多孔格各自 collide+stream 但接口处的 LR/bounce 语义待
内核级复刻探针（wall_pair_probe 范式）逐句核验。

位标志插桩（）：TS 门控与 collide 分支**在执行**；实测
边界格应用 ~0.1-0.2 K/步 vs 账本 2.53（12-25×），对 D_lu 不敏感
（排除 (1−ω/2) 权重主因）。独立重放同算术守恒 99.7%
（`scripts/experiments/ts_source_replica_probe.py`）——算术无罪，
删除点在生产链特有环节。

修复尝试与当前状态（ 第二轮）：
- 定位到 `apply_NEE_scalar_face_AB` 末尾的振幅 snap：温度 zeroGradient
  把边界格 total_target snap 到**邻居温度**——边界列每步刚入账的
  体积源（换热/反应热）被 snap 删除。物种路径早有 own_raw 保留先例
  （3D 4214c55），温度路径漏修。
- 修复：`is_solid_temperature` 标志（_core 设 TF=False/TS=True，
  getattr 在 @ti.func 内不可靠故显式赋值）+ TS 支路
  total_target = own_raw + dS[i,j,k]（本步入账的源保留）。
- 注入测试：0.0905 → 0.0（行为改变证明 BC 路径参与，但仍有第二层
  删除——snap 保留的源在后续环节仍被清）。层算例 300s 转化仍 0。
- 内嵌床几何（r=15mm 内缩留气隙，避开边界列）亦未解锁。
- 结论：TS 支路存在**多层删除**，snap 只是其中一层；完整修复需
  复刻探针逐件补齐生产环节二分（BC apply → inert residual →
  macro_species_concentration → porous capacity grow → update_dS
  路由）。当前 5 验证算例回归 ALL PASS（BC 修改对 periodic-TS
  默认的既有算例无影响）。
