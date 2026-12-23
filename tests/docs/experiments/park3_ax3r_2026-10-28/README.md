# Park ax three-reaction leg (2026-10-28)

## Scope

Re-run of the Park macro-TGA axisymmetric case with exactly the model content of the
OpenFOAM reference case, after the four conditions the user named were checked one by
one. Source of truth for the parameters: the WSL tutorial/reference case
`//wsl$/Ubuntu2204/home/yzs/dev/porousGasificationFoam-openFoam8/tutorials/macroTGA_879K/constant/`
and its v2606 twin `.../benchmarks/v2606/T879/constant/`.

| User condition | Implementation | Evidence |
|---|---|---|
| Three reactions, no drying | `M1 wood => tar`, `M2 wood => intermediate`, `M3 intermediate => 0.65 char + 0.35 syngas`. The `D0_drying` reaction, the `moisture` species and the `H2O` species are **removed** (not merely left inert) | OF `chemistryProperties` keeps `hum = H2O` commented out and lists only `(targas gas N2)` |
| Species 28 | Every gas species (`N2`, `tar`, `syngas`) has `molemass: 28.0134`; `H2O` (18 g/mol) no longer exists in the case | OF `thermo.compressibleGas`: all three gases `molWeight 28.0134`, N2 NASA7 coefficients |
| Porosity evolution | `porosityEvolution: true`, `porosity: 0.4`, `porousModel: darcy-high`, `darcy: 6.0e10` | OF `porosityF` is a solved field rising 0.4 → ~0.89 |
| Radiation correct | `deposition: band`, `bandAbsorption: 180` 1/m = OF `borderAs`, `bandThickness: 1.5e-3` m = OF `borderL`, `bandEnergyBook: continuous` (Beer–Lambert depth profile, the heterogeneousP1 analogue) | OF `heterogeneousConstantAbsorptionEmissionCoeffs` |

Additional OF-alignment carried over from `park3_ofaligned_2026-10-28`:

- Activation energies from OF activation temperatures with the solver's `R = 8.314441`:
  `1.78e4/1.4e4/1.9e4 K → 147997.0498/116402.174/157974.379 J/mol`; prefactors, reaction
  heats and mass yields unchanged.
- `referencePressure: 100000` Pa, `conductivity: eucken`, `pyroMassSourceEnthalpy: true`,
  `exchangeCoef: 2.0` / `exchangeSurface: 1e5` (OF `h=2.0`, `SAV=1e5`).
- Solid bulk mapping kept: `K = 0.6·K_OF` (0.2046 / 0.0936 W m⁻¹ K⁻¹) with apparent
  reference density 630 kg/m³, i.e. OF `composedK = K(1−φ)`, `rhoCp = ρCp(1−φ)` at φ=0.4.

Removed relative to the previous alignment directory: the drying pair and its inert
initial condition. Everything else is byte-identical apart from names and output paths.

## Configuration and instrument

- `configs/park3_ax3r_2026-10-28/T{633,688,736,783,831,879}.yaml`
  (`make`-free generation: `scripts/experiments/park3_ax3r_2026-10-28.py`).
- All six files pass the canonical config codec; `manifest.json` records species,
  reactions, molar masses, `porosityEvolution`, radiation block and `endTime` per leg.
- Equator probes were added at the OF radii (`r = 0.4 / 6.25 / 12.2 mm`, y = 0.15 m) so
  temperature columns are comparable without a checkpoint frame.
- Comparison: `scripts/experiments/park3_ax3r_compare.py` against
  `data/reference/park_macro_tga` (OF ax snapshot the user ruled authoritative, plus the
  Park experiment).

## 879 K result (complete, 200000 steps / 500 s, exit 0, 6427 s wall)

| series | te10 | te25 | te50 | te75 | X@100 | X@200 | X_end | t_end |
|---|---|---|---|---|---|---|---|---|
| experiment | 51.4 | 83.2 | 139.9 | 223.0 | 33.0 | 70.4 | 82.9 | 360 |
| OF ax (correct snapshot) | 36.7 | 68.3 | 128.5 | 215.0 | 39.2 | 71.9 | 80.8 | 800 |
| **LBM 3-reaction** | **34.9** | **68.1** | **116.1** | **191.0** | **42.5** | **76.7** | **81.5** | 500 |

Against the previous best leg (`ofp_sc_b2`: te50 84.2 s, te75 137.3 s, X@200 82.9 %),
removing the drying pair, fixing all gas molar masses at 28.0134, enabling porosity
evolution and using the OF band pair moves te50 from −44 s to −12 s, te75 from −78 s to
−24 s, and X@200 from +11.0 to +4.8 percentage points versus the correct OF run. The
final conversion lands within 0.7 points of OF and 1.4 points of the experiment.

Residual: the near-surface solid temperature still rises faster than OF before 250 s
(LBM 808 K vs OF ~660 K at t = 140 s), so the early front is still driven by a hotter
shell; the centre and mid-radius curves track OF within a few K up to 200 s, and the
centre runaway step at ~250 s is ~15–20 s early. Peak temperature stays bounded
(`tmax = 879.9 K`, no overshoot above the furnace).

## Runtime note

With `porosityEvolution: true` the leg costs ≈13 s wall per 1 s physical on this
single-thread CPU machine (no discrete GPU): 500 s took 6427 s wall at 161 MLUPS, versus
556 MLUPS for the same grid without porosity evolution. The remaining five temperatures
span 600–1500 s each and were not started.
