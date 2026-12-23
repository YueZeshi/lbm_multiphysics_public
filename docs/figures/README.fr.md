# Jeu de figures d'article / Paper figure set

Série de schémas générés par IA (wan2.7-image-pro via l'API du fournisseur, QC visuelle automatisée).
Pour la mise en page finale, retracer la géométrie correcte dans TikZ/matplotlib — ces figures
établissent la mise en page et le style.

| Figure | Algorithme/Géométrie | QC |
|---|---|---|
| ![f01_lattice_velocity_sets](f01_lattice_velocity_sets.png) `f01_lattice_velocity_sets` — Ensembles de vitesses discrètes : D2Q9 / D3Q19 / D3Q7 / Discrete velocity sets D2Q9, D3Q19, D3Q7 | algorithme | ok score=9 |
| ![f02_streaming_modes](f02_streaming_modes.png) `f02_streaming_modes` — Modes de propagation : tampon double AB / tampon unique interleave AA / semi-lagrangien / Streaming modes: AB split (double buffer), AA even-odd (single buffer), semi-Lagrangian | algorithme | ok score=9 |
| ![f03_bgk_vs_mrt](f03_bgk_vs_mrt.png) `f03_bgk_vs_mrt` — Modèles de collision : BGK relaxation simple vs MRT dans l'espace des moments / Collision: BGK single relaxation vs MRT in moment space | algorithme | ok score=8 |
| ![f04_boundary_nee](f04_boundary_nee.png) `f04_boundary_nee` — Condition aux limites par extrapolation hors-équilibre NEE / NEBB / Non-equilibrium extrapolation boundary (NEE/NEBB) | algorithme | ok score=9 |
| ![f05_solver_architecture](f05_solver_architecture.png) `f05_solver_architecture` — Vue d'ensemble de l'architecture multiphysique : trois formats × pipeline de noyau fusionné × modules physiques / Framework overview: three solver formats, fused kernel pipeline, physics modules | algorithme | ok score=9 |
| ![f06_contraction_expansion](f06_contraction_expansion.png) `f06_contraction_expansion` — Canal à contraction-dilatation avec obstacle intégré (test de géométrie composée) / Contraction–expansion channel with embedded obstacle | géométrie | ok score=8 |
| ![f07_cylinder_wake](f07_cylinder_wake.png) `f07_cylinder_wake` — Écoulement autour d'un prisme carré — détachement de tourbillon / Flow around a square prism — vortex shedding | géométrie | ok score=8 |
| ![f08_closed_furnace_pyrolysis](f08_closed_furnace_pyrolysis.png) `f08_closed_furnace_pyrolysis` — Pyrolyse d'une seule particule de biomasse dans un four fermé (limite 3D fermée + source de masse) / Single pyrolyzing biomass particle in a closed furnace | géométrie | ok score=9 |
| ![f09_open_furnace_park](f09_open_furnace_park.png) `f09_open_furnace_park` — Four ouvert (référence Park) : jet de gaz chaud transportant les volatils vers la sortie / Open furnace (Park benchmark): hot gas stream carrying volatiles to the outlet | géométrie | ok score=8 |
| ![f10_axisymmetric_packed_bed](f10_axisymmetric_packed_bed.png) `f10_axisymmetric_packed_bed` — Lit fixe axisymétrique : cylindre 3D de révolution et son plan computationnel 2D (r,z) / Axisymmetric packed bed: revolved 3D cylinder and its 2D (r,z) computational plane | géométrie | ok score=8 |
