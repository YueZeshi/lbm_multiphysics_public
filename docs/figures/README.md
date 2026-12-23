# 论文配图 / Paper figure set

AI-generated schematic series (wan2.7-image-pro via provider API, automated vision QC).
For final typesetting, trace the correct geometry in TikZ/matplotlib — these establish layout and style.

| Figure | 算法/几何 | QC |
|---|---|---|
| ![f01_lattice_velocity_sets](f01_lattice_velocity_sets.png) `f01_lattice_velocity_sets` — 离散速度模型：D2Q9 / D3Q19 / D3Q7 速度格子 / Discrete velocity sets D2Q9, D3Q19, D3Q7 | algorithm | ok score=9 |
| ![f02_streaming_modes](f02_streaming_modes.png) `f02_streaming_modes` — 三种流布方案：AB 双缓冲 / AA 奇偶单缓冲 / 半拉格朗日 / Streaming modes: AB split (double buffer), AA even-odd (single buffer), semi-Lagrangian | algorithm | ok score=9 |
| ![f03_bgk_vs_mrt](f03_bgk_vs_mrt.png) `f03_bgk_vs_mrt` — 碰撞模型：BGK 单松弛 vs MRT 多松弛力矩空间 / Collision: BGK single relaxation vs MRT in moment space | algorithm | ok score=8 |
| ![f04_boundary_nee](f04_boundary_nee.png) `f04_boundary_nee` — 非平衡外推边界条件 NEE / NEBB / Non-equilibrium extrapolation boundary (NEE/NEBB) | algorithm | ok score=9 |
| ![f05_solver_architecture](f05_solver_architecture.png) `f05_solver_architecture` — 多物理场架构总览：三格式 × 内核管线 × 物理模块 / Framework overview: three solver formats, fused kernel pipeline, physics modules | algorithm | ok score=9 |
| ![f06_contraction_expansion](f06_contraction_expansion.png) `f06_contraction_expansion` — 突扩突缩通道 + 内嵌障碍物（复合格几何测试） / Contraction–expansion channel with embedded obstacle | geometry | ok score=8 |
| ![f07_cylinder_wake](f07_cylinder_wake.png) `f07_cylinder_wake` — 方柱绕流与卡门涡街 / Flow around a square prism — vortex shedding | geometry | ok score=8 |
| ![f08_closed_furnace_pyrolysis](f08_closed_furnace_pyrolysis.png) `f08_closed_furnace_pyrolysis` — 密闭炉内单颗粒热解（3D 封闭边界+质量源） / Single pyrolyzing biomass particle in a closed furnace | geometry | ok score=9 |
| ![f09_open_furnace_park](f09_open_furnace_park.png) `f09_open_furnace_park` — 开口炉 Park 基准：热烟气冲刷与挥发分出口输运 / Open furnace (Park benchmark): hot gas stream carrying volatiles to the outlet | geometry | ok score=8 |
| ![f10_axisymmetric_packed_bed](f10_axisymmetric_packed_bed.png) `f10_axisymmetric_packed_bed` — 轴对称填充床：3D 回转体 ↔ (r,z) 二维计算域 / Axisymmetric packed bed: revolved 3D cylinder and its 2D (r,z) computational plane | geometry | ok score=8 |
