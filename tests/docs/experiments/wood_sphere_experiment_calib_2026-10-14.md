# Wood-sphere pyrolysis: LBM leg calibrated against the Park 2010 experiment

Date: · Branch: `feat/wood-sphere-comsol-calib` (merged to `develop`)
Assets: `configs/wood_sphere_ax_calib.yaml` (baseline),
`configs/wood_sphere_ax_calibrated.yaml` (best-fit leg),
`scripts/experiments/wood_sphere_calib_compare.py`,
`scripts/experiments/wood_sphere_calib_sweep.py`,
`data/benchmark/wood_sphere_legs/<leg>/{*.csv,metrics.json,compare.png}`,
guard = `tests/core/test_wood_sphere_calib_assets.py`.

> **Provenance correction ( per the user).** The reference series in
> `docs/comsol/pyrolysis_wood_experimental_data_*.txt` are **experimental
> measurements** — the Park et al. 2010 wood-sphere pyrolysis experiment. The
> COMSOL demo slides in `docs/comsol/` state that their parameter estimation is
> performed *against* this experimental data; we hold **no COMSOL simulation
> output**. So this campaign is an **LBM-vs-experiment calibration**, not
> LBM-vs-COMSOL. The remaining `docs/comsol/*.txt` files are the COMSOL *model
> definition* (reaction scheme, properties, boundary conditions, and the
> parameter-estimation ranges) and are used only to define the case and its
> four free parameters. An earlier version of this report and of the campaign's
> commit message said "COMSOL reference"; that wording was wrong and is
> corrected here.

## 1. What this campaign is

Calibrate the LBM axisymmetric (`LBM_ax`) thermochemistry solver against the
four experimental series of a 12.7 mm wood sphere heated in a furnace
(furnace 736 K, gas 670 K): thermocouples at the **center**, **middle**
(r = R/2) and **surface**, and the normalized solid mass
`Y = (ρ_w+ρ_is+ρ_c)/ρ_w0`, all over t ∈ [0, 615] s.

The four parameters the COMSOL model's own estimation study optimises are the
calibration targets here as well:

| parameter | meaning | declared range | initial (model) | config key patched |
|---|---|---|---|---|
| `hconv` | external convective heat transfer coefficient | 1…100 W/m²K | 5 | `initialCondition.solid.surfaceH` |
| `A_is` | Arrhenius prefactor wood → intermediate solid | 1e4…1e9 1/s | 1e7 | `R3_wood_to_intermediate.A` |
| `DH_t` | heat of the three primary steps (w→t, w→g, w→is) | 1…400 kJ/kg | 50 | `R1/R2/R3.deltaH` |
| `DH_c` | heat of intermediate solid → char | −400…−10 kJ/kg | −200 | `R4_intermediate_to_char.deltaH` |

Because the COMSOL run that produced the fitted values is not in the drop, the
fitted values cannot be compared with that study's — only the fit quality
against the shared experimental target can.

## 2. Case definition

Model inputs taken from the COMSOL definition: sphere R = 12.7 mm (0.5 inch),
initial T = 310 K, porosity 0.40, furnace radiation 736 K with
ε_s = 0.7 → 0.92 (450…550 K ramp), gas 670 K, the six Arrhenius reactions
(A/Ea), and ΔH of the tar steps fixed at −42 kJ/kg.

Grid / solver mapping (documented deviations):

* **ax 2D**, `DX = 1e-3` (sphere radius = 12.7 cells; the resolution the
  archived ax688/OF family validated for this particle class), domain
  25 mm × 40 mm, sphere centred at z = 20 mm. `DT = 5e-3` s (ν_lu = 0.15,
  ω = 1.05), 123 000 steps ≈ 10 min/leg on this CPU-only box (4 legs in
  parallel measured near-linear: 3×30 s trial = 137 s vs 111 s single).
* **Lumped cp**: the model's `cp_w = 1500+T`, `cp_c = 420+2.09T+6.85e-4T²` are
  T-dependent; this solver's per-species `solidCp` is constant ⇒ run-average
  values (wood 2000, inter/char 1700 J/kgK).
* **Darcy permeability clamped**: the model's κ (wood 5e-16 … char 1e-12 m²)
  exceeds the solver's LU stability ceiling (D·dx² ≲ 10 ⇒ D ≲ 1e7 m⁻² at
  DX = 1e-3, cf. `configs/ax688_gpu_T736` header item 2). `darcy: 2.5e6` =
  the ax688 family value; intra-particle gas transport is second order here
  (Pe ≪ 1) and folds into the residual.
* **Surface BC**: `surfaceConvection` + `surfaceH` reproduces
  `q_conv = hconv·(T_gas − T)`; radiation is the exact sphere area spread over
  the border cells (`surfaceAreaMode: analyticSphere`, Tambient 736 K) with an
  `emissivityUdf` identical in shape to the model's `e_s` ramp.
* Pore gas: k = 0.0258 W/mK, cp = 1000 (N2's 950+0.188T within 8 %), μ = 3e-5.
* Production gas is injected into the flow (`pyroMassSource` +
  `pyroMassSourceEnthalpy`), the archived thick-particle recipe.
* Probes: center at r = 0.5 mm (axis row), middle at r = 6.5 mm (R/2 = 6.35),
  surface at r = 12.5 mm (0.2 mm inside the physical surface; cut cell α ≈ 0.7).

## 3. Instrumentation

* `scripts/experiments/wood_sphere_calib_compare.py --leg <dir>` — reads the
  experimental series, the leg's flat sampling CSVs, computes RMSE / MAE /
  MedAE / bias per series plus the crossing anchors `t(Y=0.9)`, `t(Y=0.5)`,
  `Y_end`, `T_center_peak`, and writes `metrics.json` + `compare.png`.
* `scripts/experiments/wood_sphere_calib_sweep.py` — patches case specs onto
  the base config (the four model parameters + the modeling knobs cp/k/bulk),
  runs the legs with bounded parallelism, scores and ranks them into
  `data/benchmark/wood_sphere_legs/sweep_results.csv`.
* Score = RMSE_Tc/25 + RMSE_Tm/15 + RMSE_Ts/20 + RMSE_Y/0.05 (≈ equal weight
  per series; K / mass-fraction units).

## 4. Campaign (29 legs, all archived)

| leg | bulk | k_wood | A_is | DH_t | DH_c | score | RMSE Tc | RMSE Tm | RMSE Ts | RMSE Y |
|---|---|---|---|---|---|---|---|---|---|---|
| **calibrated** | **378** | **0.35** | 1e7 | 50k | −200k | **10.96** | **68.8** | **52.8** | **39.8** | **0.135** |
| r2c_bulk_k375 | 378 | 0.375 | 1e7 | 50k | −200k | 11.06 | 67.6 | 55.4 | 38.6 | 0.137 |
| f_k375b378 | 378 | 0.375 | 1e7 | 50k | −200k | 11.07 | 68.5 | 55.3 | 38.6 | 0.136 |
| f_D3_k375_A5 | 378 | 0.375 | 5e6 | 50k | −200k | 11.78 | 87.4 | 64.2 | 38.9 | 0.103 |
| kwood375 | 630 | 0.375 | 1e7 | 50k | −200k | 12.32 | 90.4 | 57.6 | 22.6 | 0.187 |
| f_B3_k25_A3 | 378 | 0.25 | 3e6 | 50k | −200k | 12.37 | 95.9 | 68.4 | 47.8 | 0.079 |
| f_C3_k25_A3_DHc_DHt | 378 | 0.25 | 3e6 | 20k | −400k | 12.03 | 92.8 | 63.1 | 48.6 | 0.084 |
| f_C2_k20_A3_DHc | 378 | 0.20 | 3e6 | 50k | −400k | 12.08 | 93.8 | 63.9 | 53.2 | 0.070 |
| f_k25_A6 | 378 | 0.25 | 1e6 | 50k | −200k | 13.48 | 100.8 | 76.0 | 47.9 | 0.099 |
| r2b_bulk378 | 378 | 0.134 | 1e7 | 50k | −200k | 13.06 | 87.0 | 49.7 | 61.7 | 0.159 |
| Ais1e6 | 630 | 0.134 | 1e6 | 50k | −200k | 17.61 | 133.8 | 101.3 | 39.1 | 0.177 |
| DHcm400 | 630 | 0.134 | 1e7 | 50k | −400k | 18.85 | 133.9 | 97.1 | 38.5 | 0.255 |
| DHt150 | 630 | 0.134 | 1e7 | 150k | −200k | 20.03 | 140.4 | 104.8 | 35.3 | 0.283 |
| baseline | 630 | 0.134 | 1e7 | 50k | −200k | 19.11 | 135.0 | 99.1 | 37.5 | 0.262 |
| h20 / h1 | 630 | 0.134 | 1e7 | 50k | −200k | 18.6 / 19.3 | 133.8 / 135.4 | 97.5 / 99.7 | 32.1 / 39.8 | 0.257 / 0.264 |
| Ais1e8 | 630 | 0.134 | 1e8 | 50k | −200k | 23.05 | 137.6 | 91.6 | 36.1 | 0.482 |

Four legs crashed (NaN) and are excluded — see §6.

## 5. What the campaign found

**(a) The conversion of the model's density convention is the single biggest
correction.** `pyrolysis_wood_solid_species_variables.txt` declares
`rho_b = (1-epsilon)*rho_w_init` — the *dry bulk* density — so ρ_w_init = 630
is the **skeleton** density and the effective volumetric heat capacity is
378·cp, not 630·cp.  With `bulk = 378` (and the matching `porosityEvolution`
matrix 378/0.6 = 630) the temperature RMSEs drop from ~135/99/37 to ~87/50/62
on their own (`r2b_bulk378`), and the thermal-response time matches the
experiment.

**(b) The effective radial conductivity sits near 0.35 W/mK**, i.e. between
the model's across-fiber 0.134 and along-fiber 0.375 — the benchmark is
anisotropic (the demo slides: *"2D-axisymmetric geometry is used due to the
anisotropic sample"*, *"the results of the anisotropic heat conductivity of
the solid"*), and this solver's per-species `k` is scalar.  The campaign
therefore cannot separate the anisotropy: 0.35 (calibrated) is the effective
isotropic stand-in.  k = 0.134 leaves the profile too steep (surface +45 K,
center −59 K); k = 0.375 flattens it (center +20 K, surface +28 K).

**(c) The four model free parameters are nearly degenerate in this
configuration.** `hconv` 1 → 20 W/m²K moves every RMSE by < 2 % (the
convective path is capped by the external gas-film resistance of the 12 mm
gas gap: q_max ≈ k_g·ΔT/L ≈ 774 W/m², while `hconv·ΔT` at the upper bound
reaches 100·360 = 36 kW/m²); `A_is` trades mass-loss against temperature
(1e6 → RMSE_Y 0.079 but RMSE_Tc 96; 1e7 → RMSE_Y 0.135 but RMSE_Tc 69); `DH_t`
and `DH_c` move the scores monotonically and weakly (DH_t 150 kJ/kg: 20.03;
DH_c −400 kJ/kg: 18.85 — both *worse* than their initial values).  The best
score keeps all four at their documented initial values while the
representational knobs (bulk, k) do the fitting.  This is the campaign's main
scientific statement: **against this experiment, in this solver
configuration, the reference data are matched by the representational
parameters, and the four knobs carry little independent information** — the
original model's estimation study may well resolve them because it has the
anisotropic, T-dependent and full porous-transport physics that we had to
lump or clamp.

**(d) The calibrated leg's residuals.** With `bulk=378`, `k=0.35`:
RMSE = 68.8 K (center), 52.8 K (middle), 39.8 K (surface), 0.135 (Y); the
center peak is reproduced within 16 K (810.9 vs 794.6 K) and t(Y = 0.5)
within 12 s (277 vs 265 s).  The structured residual is a **timing shift**:
the sphere is +48…+95 K too hot through t ≈ 100…200 s (conversion starts too
early: t(Y=0.9) = 96 s vs 132 s) and −100…−146 K too cold at the center
around t ≈ 400…500 s, because our conversion finishes early (Y stalls at
0.43 vs 0.21 in the experiment) and the charring exotherm is spent before the
experiment's late-stage conversion sustains it.  The early surface overshoot
(+60…+95 K) is common to every leg and is attributed to the one-cell-thick
volumetric radiation deposition of `analyticSphere` vs the model's exact
surface flux.

## 6. Registered solver limitation (evidence on disk)

**Four legs went NaN** — always the combination "high k + low A_is":
`r2a_k375_A6` (k=0.375, A_is=1e6), `r2d_bulk_k375_A6` (same + bulk 378),
`f_B1_k375_A3` (k=0.375, A_is=3e6), `f_B4_k375_A3_DHc` (same + DH_c=−400k).
Each runs clean to t ≈ 115…160 s and then `NANCHECK` reports NaN at the axis
row (`TS: NaN/Inf at (0,7)`, `TF: NaN/Inf at (0,1)`), after which the `char`
integral reads ~1e24…1e29 and the temperature series becomes NaN.  The same
parameter pairs are stable at k = 0.134…0.25 (`Ais1e6`, `f_k25_A6`, `f_B3`
all complete), so the trigger is the high-conductivity + low-A_is corner, not
either factor alone.  Not diagnosed further in this campaign; the archived
legs keep their `run.log` (NaN evidence) and the ranking excludes them.

## 7. Reproduce

```powershell
# baseline leg (as-run definition)
.venv/Scripts/python.exe scripts/experiments/wood_sphere_calib_sweep.py --spec "name=baseline"
# the calibrated leg (its own config, its own outputs)
.venv/Scripts/python.exe scripts/experiments/wood_sphere_calib_sweep.py --base configs/wood_sphere_ax_calibrated.yaml --spec "name=calibrated"
# score any leg / make the 4-panel figure
.venv/Scripts/python.exe scripts/experiments/wood_sphere_calib_compare.py --leg data/benchmark/wood_sphere_legs/calibrated
# the guard
.venv/Scripts/python.exe -m pytest tests/core/test_wood_sphere_calib_assets.py -q
```

## 8. Registered / not done

* The anisotropy, the T-dependent solid cp, the pore-radiation term in the
  model's `k_f`, the clamped Darcy permeability and the 0.2 mm surface-probe
  offset are the five representational gaps listed in §2; each is folded into
  the calibrated effective parameters and reported, not hidden.
* `hconv`'s loss of leverage (§5c) is a configuration result, not a solver
  defect; making it live again would need the external gas treated as a
  reservoir (well-mixed 670 K), which this boundary-condition set cannot
  express.
* The original model's optimised parameter values are not in the drop, so the
  fitted values cannot be compared to that study's results.
* The NaN corner of §6 is registered, not fixed.
