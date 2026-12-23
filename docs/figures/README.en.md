# Paper Figure Set

AI-generated schematic series (wan2.7-image-pro via provider API, automated vision QC).
For final typesetting, trace the correct geometry in TikZ/matplotlib — these establish layout and style.

| Figure | Algorithm / Geometry | QC |
|---|---|---|
| ![f01_lattice_velocity_sets](f01_lattice_velocity_sets.png) `f01_lattice_velocity_sets` — Discrete velocity sets: D2Q9 / D3Q19 / D3Q7 / Discrete velocity sets D2Q9, D3Q19, D3Q7 | algorithm | ok score=9 |
| ![f02_streaming_modes](f02_streaming_modes.png) `f02_streaming_modes` — Streaming schemes: AB double buffer / AA even-odd single buffer / semi-Lagrangian / Streaming modes: AB split (double buffer), AA even-odd (single buffer), semi-Lagrangian | algorithm | ok score=9 |
| ![f03_bgk_vs_mrt](f03_bgk_vs_mrt.png) `f03_bgk_vs_mrt` — Collision models: BGK single relaxation vs MRT in moment space / Collision: BGK single relaxation vs MRT in moment space | algorithm | ok score=8 |
| ![f04_boundary_nee](f04_boundary_nee.png) `f04_boundary_nee` — Non-equilibrium extrapolation boundary NEE / NEBB / Non-equilibrium extrapolation boundary (NEE/NEBB) | algorithm | ok score=9 |
| ![f05_solver_architecture](f05_solver_architecture.png) `f05_solver_architecture` — Multiphysics framework overview: three solver formats × fused kernel pipeline × physics modules / Framework overview: three solver formats, fused kernel pipeline, physics modules | algorithm | ok score=9 |
| ![f06_contraction_expansion](f06_contraction_expansion.png) `f06_contraction_expansion` — Contraction–expansion channel with embedded obstacle (compound geometry test) / Contraction–expansion channel with embedded obstacle | geometry | ok score=8 |
| ![f07_cylinder_wake](f07_cylinder_wake.png) `f07_cylinder_wake` — Flow around a square prism — vortex shedding / Flow around a square prism — vortex shedding | geometry | ok score=8 |
| ![f08_closed_furnace_pyrolysis](f08_closed_furnace_pyrolysis.png) `f08_closed_furnace_pyrolysis` — Single pyrolyzing biomass particle in a closed furnace (3D closed boundary + mass source) / Single pyrolyzing biomass particle in a closed furnace | geometry | ok score=9 |
| ![f09_open_furnace_park](f09_open_furnace_park.png) `f09_open_furnace_park` — Open furnace (Park benchmark): hot gas stream carrying volatiles to the outlet / Open furnace (Park benchmark): hot gas stream carrying volatiles to the outlet | geometry | ok score=8 |
| ![f10_axisymmetric_packed_bed](f10_axisymmetric_packed_bed.png) `f10_axisymmetric_packed_bed` — Axisymmetric packed bed: revolved 3D cylinder and its 2D (r,z) computational plane / Axisymmetric packed bed: revolved 3D cylinder and its 2D (r,z) computational plane | geometry | ok score=8 |
