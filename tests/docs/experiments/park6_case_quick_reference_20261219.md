# Park6 算例速查（2D 颗粒解析 / 均质 REV / 纤维状胶囊床）

日期：2026-12-19 · 机名：yuezeshi 本机（代码树 `/home/yuezeshi/lbm_multiphysics`，数据在 `/data/yuezeshi/lbm_multiphysics`）

本文件只做"查表"：每个算例一行，状态以最后一行动史为准；`orchestrator_status.json` 在进程被外部 SIGTERM
终止时可能停在 `running`，不能单独当状态依据。

## 1. 已完成的参考对比（200 µm，400×800，20×40 mm，500→1000 K / 20 K/min）

| 算例 | 目录 | 状态 | 终点 step / t | 终点 max wood/intermediate/tar |
|---|---|---|---|---|
| 颗粒解析源算例 | `runs/packed_disks_2d_thermochem_200um_phi50_park6_table10_20261210` | 完成 `species_done` | 15,968,000 / 798.4 s | 2.64e-34 / 5.99e-4 / 0 |
| 均质 REV（v70） | `runs/packed_disks_2d_thermochem_200um_phi50_park6_rev_rectangle_homogenized_v70_20261214` | 完成 `species_completion_reached` | 15,782,000 / 789.1 s | 2.81e-34 / 5.99e-4 / 4.2e-19 |

- REV 初始闭合：solid 0.13990055、rho1 1200、rhos=rhos_ref 167.88065、SAV 279.801 m²/m³-bed、Darcy 1.8889358e7 m⁻²、wood 积分 8,038,125.32、TS 500 K。
- 对比产物：`.../v70_20261214/particle_vs_rev_final/`（报告、误差表、对齐 CSV、曲线 PNG）。
- 结论摘要：平均温度差 <1.5 K（最大 ≤6 K），归一化 wood 曲线平均差 −1.6 %。

## 2. 纤维状（胶囊链）算例

几何：40 目筛宽 380 µm 的胶囊；求解器把每根胶囊展开成重叠子圆盘链，solid 场取并集。

| # | 目录 / 配置 | 域 × 床 | 纤维 | 子圆盘 | O（胶囊/链并集） | 状态 | 终点 t / step | 终点 max W/I/T |
|---|---|---|---|---|---|---|---|---|
| F1 | `runs/packed_disks_2d_thermochem_380um_ar5_fiber_park6_20261217`（`configs/fiber_bed_d380um_ar5_seed20261217_*`） | 20×40 mm × 床 3 mm | 55 根，L=1.9 mm，AR=5 | 935 | 0.3167 / 0.3175 | 已停止（外部终止） | 58.8 s / 1,176,001 | 600 / 0 / 0 |
| F3 | `..._L2_fiber_bed12_park6_20261217`（`..._L2mm_bed12mm_seed20261217_*`） | 20×40 mm × 床 12 mm | 302 根，L=2 mm，AR=5.26 | 5738 | 0.4587 / 0.4598 | 已停止（外部终止） | 49.45 s / 989,000 | 600 / 0 / 0 |
| F4 | `..._L2_fiber_bed12_buf4_park6_20261217`（`..._buf4mm_*`） | 20×48 mm（y 方向 4 mm 缓冲，**误加的对照**）× 床 12 mm | 302 根 | 5738 | 0.4587 / 0.4598 | 已停止（外部终止） | 14.0 s / 280,001 | 600 / 0 / 0 |
| F5 | `..._L2_fiber_bed12_inbuf8_park6_20261217`（`..._inbuf8mm_*`） | **28×40 mm**（入口/出口各 8 mm 缓冲）× 床 12 mm（x=8–20 mm） | 302 根 | 5738 | 0.4587 / 0.4598 | **已完成** `species_completion_reached` | 961.3 s / 19,226,000 | 7.0e-35 / 5.93e-4 / 2.8e-18 |

- F5 已完成：达到共同阈值 6e-4（t=961.3 s；比 200 µm 两例晚约 160–170 s，原因是纤维床比表面低、内部有冷核）。
- F4 的 y 方向缓冲是误读"前后端"的产物，只作对照保留，不作为结果引用。
- 纤维床的 O 比 200 µm 圆盘床（0.2798）高：短纤维在 12 mm 床内更容易填满空隙；12 mm 长纤维最松（0.33）。

## 3. 本轮新增工具（脚本）

| 脚本 | 作用 |
|---|---|
| `scripts/experiments/packing_porosity_model.py` | 粒径/形貌 → 投影分数（matched/power/table + aspect 项，经验模型） |
| `scripts/experiments/random_capsule_rsa.py` | 胶囊（纤维）RSA，支持贴壁、饱和判据、periodic |
| `scripts/experiments/capsule_cutcell.py` | 胶囊并集切格体积分数（子格积分，对圆盘解析解对齐） |
| `scripts/experiments/make_fiber_bed_park6_case.py` | 生成 capsule-chain packing / case 请求 / Park6 manifest（可设床宽、纤维长、入口出口缓冲） |
| `scripts/experiments/compare_particle_vs_rev_park6.py` | 颗粒 vs REV 时间对齐、误差表、曲线 |
| `scripts/experiments/plot_particle_vs_rev_park6.py` | 对比图绘制 |
| `scripts/experiments/outlet_flux_ledger.py` | 从 checkpoint 积分入口/出口物种通量，写 CSV+摘要 |

对应门：`tests/core/test_packing_porosity_model.py`、`test_random_capsule_rsa.py`、`test_capsule_cutcell.py`。

## 4. 已知问题 / 不能引用的数

1. **出口边界是吸收型（储气库）而非零梯度**：出口列在多个时刻保持初始值（tar=0、N2=1）；通量账本显示出口 N2 通量涨到入口的约 5.4 倍，即出口在注入 N2。tar/syngas 出口通量极小（≤1e-7）。该边界会通过扩散影响缓冲区与床下游边缘。
2. **物种最大值不可逐格比较**：颗粒内部与均匀 REV 的库存容量不同（rho1=1200 vs 局部 rhos≈167.9），char/intermediate 的最大值差异主要是口径差异。
3. **O 与孔隙率是 2D 投影口径**，不是 3D 体积分数；形貌项是经验模型，需实测标定。
4. **未完成的算例只作诊断**，不能当产率或结论引用。
5. 所有 S 值都是 solver units，不是 kg 或产率；出口通量账本同样是 solver units。

## 5. 图集（机器路径；图片不在仓库内，均在 `/data/yuezeshi/lbm_multiphysics/runs/`）

> 200 µm 对比两个算例都已完成；纤维算例的场图是运行中的诊断快照（未完成），只用于看形态和分布，不作结论。

### 5.1 已完成的 200 µm：颗粒解析 vs 均质 REV

![200 µm particle vs homogeneous REV summary](/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_rev_rectangle_homogenized_v70_20261214/particle_vs_rev_final/particle_vs_rev_summary.png)

平均温度与温度差、归一化 wood 最大值、前驱物最大值、物种场和、误差汇总。温度全程平均差 <1.5 K。

### 5.2 纤维形态（solid 场）

![2 mm fibres, 12 mm bed](/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_380um_L2_fiber_bed12_park6_20261217/solid_field_L2mm.png)

2 mm 纤维，12 mm 床（x=4–16 mm），20×40 mm 域。



### 5.3 主算例 F5（28×40 mm，入口/出口各 8 mm 缓冲）

![F5 fields](/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_380um_L2_fiber_bed12_inbuf8_park6_20261217/fields_masked_step2519000.png)

solid、速度幅值、气体温度、固相温度（只画 solid 格，其余灰色）、气−固温差、wood 库存。温度色带只取有效数据范围。

![F5 species distribution](/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_380um_L2_fiber_bed12_inbuf8_park6_20261217/species_distribution_step5479000.png)

wood / intermediate / char（固相格）与 tar / syngas（气相格）的分布。

### 5.4 多算例曲线叠加

![case comparison curves](/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_380um_L2_fiber_bed12_inbuf8_park6_20261217/curves_partial/case_comparison_curves.png)

