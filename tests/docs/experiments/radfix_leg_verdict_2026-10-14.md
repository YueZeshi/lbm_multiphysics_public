# The radfix leg: verdict on `ax_ofcp_T688_paperprop_radfix` 

Leg: `configs/ax_ofcp_T688_paperprop_radfix.yaml`, CPU, 240000 steps, t_end = 1200 s,
`tmax = 698.58 K`.  Park 2010 25.4 mm dry wood sphere, R = 12.7 mm, eps = 0.4,
furnace / wall / inlet BC 688 K, T0 = 305 K.  PAPER solid properties (Zuk Table 6:
cp 2400/1500/1500, k 0.25/0.20/0.20) **plus** the solid-weighted radiation-area split.

Figure: `_viz_flow_attribution/sweep/radfix_verdict.png`
(`scripts/experiments/plot_radfix_verdict.py`, ASCII-only prints, GBK console safe).

Field and curve plates: `_viz_flow_attribution/sweep/radfix_fields.png` (gas and solid
temperature, the anomaly, wood and char fractions -- 8 times, r in [0, 25] mm,
z in [115, 185] mm) and `_viz_flow_attribution/sweep/radfix_curves.png` (conversion,
temperature, radial and axial profiles), both from
`scripts/experiments/plot_radfix_fields.py`.

Measured fields, per frame (`Ts` max / `Tf` max / char max, kg/m3):

| t [s] | 100 | 200 | 300 | 400 | 500 | 600 | 800 | 1200 |
|---|---|---|---|---|---|---|---|---|
| Ts max [K] | 592.0 | 648.5 | 670.6 | 681.3 | 688.0 | **695.9** | 690.0 | 688.7 |
| char max | 0.00 | 4.03 | 38.33 | 90.24 | 125.81 | 139.41 | 148.70 | 149.27 |

`Ts` is only physical where `solid > 0`; outside the particle the field stays at its
305 K initial value because there is no solid there, so the plates mask it.  The gas
field `Tf` carries the cold wake the particle leaves behind it (Tf min 359.9 K at
t = 100 s, recovering to 661.4 K by t = 800 s).

---

## 1. The criterion the user set

> peak solid-centre MINUS ambient, and whether the curve then falls.

`Ts - Tf` is **not** used anywhere in this report; it was established as a numerical
residual, not a physical hot spot.

| | ambient | peak centre | t of peak | **hot spot** | fall after peak |
|---|---|---|---|---|---|
| experiment (Park 688 K) | 688 K (nominal setpoint) | 722 K | 720 s | **+34.0 K** | −46.0 K |
| experiment (same, other convention) | 670.8 K (its own late plateau) | 722 K | 720 s | **+51.2 K** | −46.0 K |
| ours, radfix leg | 688 K (the BC) | 696.03 K | 590 s | **+8.03 K** | −7.57 K |

**Verdict: a hot spot exists and it decays — the shape is right, the size is not.**
It is 4.2x too small against the nominal setpoint, 5.8x too small against the
experiment's own plateau, and it peaks 130 s early.

The second convention is drawn because the experiment's particle never reaches 688 K:
its surface plateaus at 670.8 K and its centre at 676 K at t = 1200 s.  Its centre
therefore exceeds *what it can actually reach* by 51 K, not 34 K.  Either way the
experiment's hot spot is several times ours.

## 2. The radiation-area fix: the registered prediction is confirmed

The config header registered, before the run:

> after the fix the two surface probes must agree with each other, and the
> pole/experiment ratio must fall from 5-9x toward the equator ratio 1.4-1.9x.
> If the pole probe does not move, the fix is inert on this path and that is the finding.

**(a) Field level.** `radiation_surface` is a per-volume area density, so the per-cell
share is `radiation_surface * V`.  Measured on the real geometry (36 border cells,
occupancy 0.0040..0.6000):

| frame | unique values | sum(share) | increment `share/(rho_solid*V)` spread |
|---|---|---|---|
| PRE-FIX `vtk_ofcp_T688_rhosfix_0.vts` | **1** (uniform) | 2.0268300103e-06 | **151.849143x** |
| POST-FIX `..._radfix_0.vts` | **25** | 2.0268298965e-06 | **1.000000x** |

The total is preserved to 5.6e-8 relative (the algebra promises `sum = A_sphere`
exactly), and only the split moved: pre-fix `share ∝ V_i` so the increment was
`∝ 1/solid_i`; post-fix `share ∝ solid_i*V_i` so the increment is constant.  The
151.849x is `solid_max/solid_min = 0.6/0.003951` — the bottom-pole sliver was being
heated 152x faster per unit mass than a full cell.  Both the field is unchanged in
time (frame 0 == frame 240000), so this is geometry, not a transient.

**(b) Probe level.** `max |TS_surface - TS_ofs|` over the whole run:

| leg | two-probe spread |
|---|---|
| `..._radfix` (post-fix, paper props) | **11.22 K** |
| every other T688 leg (15 of them, all pre-fix) | 113 .. 215 K |

**(c) Phase portrait** — `dT/dt` at a shared T, the assumption-free comparison, since
the experiment's surface record starts at 432 K and a raw rate comparison is invalid:

| T [K] | experiment surface | our pole | x | our equator | x |
|---|---|---|---|---|---|
| 450 | 2.873 | 3.137 | **1.09** | 2.694 | 0.94 |
| 500 | 2.280 | 2.568 | **1.13** | 2.269 | 1.00 |
| 550 | 1.190 | 1.889 | **1.59** | 1.648 | 1.38 |
| 600 | 0.646 | 0.913 | **1.41** | 0.817 | 1.26 |
| 650 | 0.175 | 0.290 | **1.66** | 0.295 | 1.68 |

Pre-fix (OF properties, `sampling_ofcp_T688`) the pole sat at **6.5 / 6.0 / 8.7x** at
450 / 500 / 550 K against an equator of 1.41 / 1.49 / 1.85.  The pole probe has fallen
onto the equator probe.  **Prediction met.**

## 3. Temperature match: the best of the 15 T688 legs

RMS and bias over the experiment's own 0..1200 s grid:

| run | centre RMS | centre bias | surface RMS | surface bias |
|---|---|---|---|---|
| **`ax_ofcp_T688_paperprop_radfix`** | **25.9 K** | **+8.6 K** | **24.8 K** | **+7.1 K** |
| `ax_ofcp_T688_eps025` | 29.7 | +14.5 | 25.5 | +14.9 |
| `ax_ofcp_T688_delay30` | 39.1 | +7.9 | 39.9 | +16.4 |
| `ax_ofcp_T688` (the OF-property base) | 42.9 | +10.7 | 38.9 | +23.6 |
| `ax_ofcp_T688_strictgeom` | 74.6 | +42.7 | 44.1 | +27.0 |

Best on all four numbers simultaneously, and the only leg whose two surface probes agree.

## 4. The original question: does the reaction conserve mass?

`wood == tar + syngas + char`, with the two outlet ledgers added:

```
closure(t) = [char + intermediate + tar_in + syngas_in + tar_out + syngas_out] / wood(0)
```

`wood(0)` measures 5.405555e-03 kg = `4/3 pi R^3 * 630` exactly, so the integral is in kg.

| t [s] | closure |
|---|---|
| 300 | 0.9984 |
| 400 | 0.9894 |
| 500 | 0.9863 |
| 600 | 0.9849 |
| 1200 | **0.9842** |

**The reaction stoichiometry itself conserves mass to 0.16 % (at t = 300 s); the
final figure is 98.42 %, i.e. 1.58 % of the wood is unaccounted for, and the whole
deficit accumulates during the transport phase (t = 300..600 s).**

**Attribution: it is the outlet ledger, not the chemistry.**  Tar has exactly one sink
in this config (there is no tar reaction), and its domain integral is 0.0 at t = 1200 s,
so all tar produced must have left:

- tar produced = `wood(0) - char/0.65 - intermediate` = 3.478761e-03 kg
- `tar_outlet` cumulative = 3.405781e-03 kg  ->  **ratio 0.97902, 2.10 % short**
- syngas predicted from `0.35 * char/0.65` = 6.743707e-04 kg, measured in-domain +
  outlet = 6.619782e-04 kg  ->  **ratio 0.98162, 1.84 % short**

Both product species come out ~2 % short of their stoichiometric prediction, in the
same direction and by the same amount, while char (which the reaction defines) is
exact.  A ~2 % systematic under-count in `outlet_flux` (its header says
"distribution-ledger") is the candidate; a real 2 % mass loss would have to be
species-selective in a way that hits tar and syngas identically.  **Registered, not
adjudicated.**

Conversion: `Y_char_end = 0.2317` (Zuk 2022 terminal char 0.27 at 688 K; the 736 K
comsol experiment gives 0.21 at a different furnace temperature).

## 5. Defect found in the run itself: one leg deleted another leg's baseline

`ax_ofcp_T688_paperprop.yaml` and `..._paperprop_radfix.yaml` share all three output
paths (`outputControl.vtk.path`, `sampling.output_dir`, `checkpoint.path`) and both
set `clear: true`.  The radfix leg therefore **deleted the pre-fix leg's 61 VTK frames,
rewrote its 18 sampling CSVs and overwrote its 24 checkpoints.**  `sampling_ofcp_T688_paperprop`
now contains only `ax_ofcp_T688_paperprop_radfix` data (verified from the `#` header).

Consequence: the designed paper-properties pre-fix / post-fix pair is **gone**, and
section 2's (b) row cannot be a same-properties control — every other leg in that table
uses OF properties.  Sections 2(a) (field arithmetic) and 2(c) (phase portrait) are
unaffected: (a) is measured on two different legs' fields but is a pure geometry
identity, and (c) is anchored by the pre-fix OF-property probes plus the experiment.

**Fix applied.**  `scripts/experiments/sweep_leg_guard.py` already contained exactly
this guard, and it was never armed: `read_series()` had no `expect_run` parameter, so
the only caller that could trip it was `solid_state()`, used by that module's own CLI.
Two changes, both with teeth:

1. `read_series(d, stem, expect_run=None)` now calls `check_leg` when `expect_run` is
   given — the arming that was missing.
2. `header_run()` reads **any** sampling CSV instead of only
   `wood_S_global_integral*.csv`, so a probe-only leg is identified rather than
   refused for want of a run name.

`python scripts/experiments/sweep_leg_guard.py --self-test` = **6 probes, 0 failed**,
including the negative probe (unarmed read still works, so probe 2 tests the guard and
not an always-raising function).  On the real directory:

```
sampling_ofcp_T688_paperprop: holds run 'ax_ofcp_T688_paperprop_radfix',
                              not 'ax_ofcp_T688_paperprop'.
```

`compileall` EXIT=0; the repo's standing `ruff --select F821` gate passes; ruff's
finding profile on the edited file is **identical to HEAD** (N818 `WrongLeg` and
W292 no-trailing-newline are both pre-existing, verified against `git show HEAD:`).

## 6. What is still open

- **The hot spot's size.**  Our net exotherm at the centre is what the declared
  thermochemistry predicts: 64 % of the wood leaves by the strongly endothermic
  M1 (+110 kJ/kg), and the char route is 0.65 x (-210 kJ/kg), so the arithmetic gives
  a net rise of ~11 K against the measured 8.03 K.  The Park M1/M2/M3 set cannot
  produce the experiment's +34 K without a larger net exotherm.  The calibration
  campaign's five-reaction scheme has a much more exothermic net
  (wood=>intermediate +50 kJ/kg then intermediate=>char -200 kJ/kg), which is the
  prime registered candidate.  The `dH0` control supports the mechanism: with
  DeltaH = 0 the base leg's hot spot is +0.03 K against +0.37 K.
  The hot spot is *not* monotone in any single knob: across the 15 T688 legs it runs
  0.03 .. 12.73 K, and the largest physical one (`h5e4`, +12.73 K) has centre RMS
  59.7 K.
- **The ~2 % outlet-ledger deficit** (section 4).
- **The 1.58 % mass closure is a ledger statement**, not a proof of conservation
  inside the kernel.
- **A genuine A/B of the radiation fix on paper properties** requires either separate
  output directories per leg (now guarded, not yet enforced) or a checkpoint restart
  A/B: `ckpt_ofcp_T688_paperprop/step_0010000.npz` (t = 50 s) is a valid common
  initial state, and `git show HEAD:src/LBM/app.py` is the pre-fix code, so the A/B is
  cheap (20000 steps) if it is wanted.

---

## 7. The residual centre excess and the derived-alpha A/B 

### 7.1 The parameter delta, and which of it is live

Non-comment diff `ax_ofcp_T688.yaml` -> `ax_ofcp_T688_paperprop.yaml`: **six numbers**
plus names/paths. `solidCp` 1800/1054/1054 -> 2400/1500/1500; `solidCond`
0.341/0.156/0.156 -> 0.25/0.20/0.20; `thermalDiff` constant
3.0070546737213404e-07 -> 1.6534391534391535e-07. Nothing else.

Which of the three are live, from the code:

| key | live? | evidence |
|---|---|---|
| `thermalDiff` constant | **yes** -- this IS the solid conduction | `_step_sources._solid_diffusivity` starts `D = lbm.TS_thermal_diff`; every k-reading branch is inside `if ti.static(TS_diff_model == DERIVED)` |
| `solidCp` | **yes** | `solid_capacity_model` / `_chemical._effective_solid_cp` |
| `solidCond` (+ `conductivity: mixture`) | **NO, dead** | `_io.py` `set_solid_k_species` docstring: "with `thermalDiff: constant` k never enters TS at all"; the LTNE exchange uses `exchangeCoef: 2.0` (VTK measures `solid_fluid_exchange_coef/solid = 3.33333 = 2.0/0.6`) |

### 7.2 Why the trend snapped into place -- three measurements

**(a) The early centre excess was cut by the alpha ratio.** Phase portrait, `dT/dt` at a
shared T (centre probe; the centre is a full-solid cell at r=0, so the radiation-area
defect -- a surface-cell defect -- does not touch it):

| T [K] | experiment | OF | OF/exp | paper | paper/exp | paper/OF |
|---|---|---|---|---|---|---|
| 350 | 1.140 | 2.375 | 2.08 | 1.386 | 1.22 | **0.584** |
| 400 | 0.996 | 2.631 | 2.64 | 1.704 | 1.71 | 0.648 |
| 450 | 0.976 | 2.394 | 2.45 | 1.684 | 1.72 | 0.703 |
| 500 | 0.894 | 1.908 | 2.13 | 1.448 | 1.62 | 0.759 |

The alpha ratio predicts `1/1.8190 = 0.550`; measured 0.584 at 350 K (6 % off).

**(b) The OF leg's centre STALLS at 590 K; the paper leg does not.** That stall is what
suppresses the OF hot spot -- the exotherm only lifts a 592 K plateau to ~600 K, 88 K
below ambient:

| T [K] | experiment | OF | OF/exp | paper | paper/exp |
|---|---|---|---|---|---|
| 550 | 0.827 | 1.096 | 1.33 | 1.041 | 1.26 |
| 570 | 0.864 | 0.554 | 0.64 | 0.827 | 0.96 |
| **590** | 0.851 | **0.100** | **0.12** | **0.582** | **0.68** |
| 610 | 0.585 | 0.182 | 0.31 | 0.328 | 0.56 |

Time-domain consequence: the OF centre is **+114 K ahead** of the experiment at t=100 s
and **-54 K behind** at t=500 s; the paper leg is -24 K then +54 K, i.e. it crosses the
experiment instead of diverging from it.

**(c) The spatial gradient matches too.** Centre-to-equator at t = 100 s: experiment
**207.0 K**, OF **134.1 K** (0.65x, too flat), paper **222.0 K** (1.07x).

### 7.3 The residual, and the A/B that tests it

The centre is still 1.22-1.72x too fast at 350-500 K. The paperprop config anchors
`thermalDiff` on the APPARENT density: 0.25/(630*2400) = 1.6534e-07. The `derived` path
uses the MATRIX density: 0.25/(1050*2400) = 9.9206e-08, a factor **1.6667**, which sits
inside the measured 1.22-1.72x band.

Two legs, launched, **distinct output paths**, both carrying the paper
properties and the radiation fix:

- `configs/ax_ofcp_T688_derivedA.yaml` -- `thermalDiff: derived` + `solidCond`
  0.25/0.25/0.25. Isolates the alpha DENOMINATOR (k uniform, alpha varies only through
  `cp_mix`).
- `configs/ax_ofcp_T688_derivedB.yaml` -- `thermalDiff: derived` + `solidCond`
  0.25/0.20/0.20. Adds the per-phase k (`conductivity: mixture` becomes live).

**Pre-registered predictions** (full text in the config headers):

| | prediction | status |
|---|---|---|
| P1 | alpha(0) = 0.25/(2400*1050) = 9.9206e-08 m^2/s on both legs | **CONFIRMED by the loader**: 9.920635e-08 |
| P2 | the centre's 1.22-1.72x excess collapses toward 1.0x | pending |
| P3 | **FALSIFIER**: a 1.6667x smaller alpha must raise the t=100 s gradient from 222 K to ~286 K (1.38x the experiment). If it does, the paperprop alpha was right and the `_step_sources` back-inference was wrong | pending |
| P4 | B's char region is 1.25x less diffusive than A's (1.2698e-07 vs 1.5873e-07), so B runs slightly colder late | pending |
| P5 | conversion is the control: beat te10 358.6 s / char_end 0.2317 / centre Y_char=0.9 at 633.9 s | pending |

Canary before launch (`_tmp/derived_ab_canary.py`, 1000 steps): `TS_diff_model=DERIVED`,
`TS_cond_model=MIXTURE`, `_fix_cond` = [0.25,0.25,0.25,0.58] (A) / [0.25,0.20,0.20,0.58] (B),
281 solid cells + 15919 empty cells with TS on the empty cells unchanged at 0.026829
(the degenerate `rhos/solid` ratio does not leak), lattice `d_lu = 4.960e-04` against the
0.25 explicit limit (**504x margin**), TS/TF finite.

### 7.4 Two comments deleted or corrected (both by measurement, not by preference)

1. **`_step_sources._solid_diffusivity`** carried an "independent check, NOT a fit" that
   does not reproduce: it read "the Park 688 K experiment's own centre-shell gradient at
   t=100 s (207 K against our 73 K) back-infers alpha ~ 9.2e-8". The experiment's 207 K
   reproduces exactly, but "our 73 K" is neither of the legs that exist (134.1 K at
   alpha=3.0071e-07, 222.0 K at 1.6534e-07), and the inference runs the wrong way -- a
   smaller alpha makes the profile steeper, so 9.92e-8 would give ~286 K, i.e. 1.38x the
   experiment rather than within 7 % of it. **The paragraph is deleted and replaced by
   the measurement.** The `1/(1-eps)` algebra it sat under is untouched and is confirmed
   by P1.

2. **`_io.py::set_solid_k_species`** attributed this repo's porous-folded convention to
   OF's own dictionary: "porousGasificationFoam's values are wood 0.2046 = 0.341*(1-eps)
   and char1/char 0.0936 = 0.156*(1-eps)". The line-by-line read of porGasiFoam-v2606
   recorded in `configs/ax688_long_solidK.yaml`'s header  says OF's
   `solidThermophysicalProperties` is wood K=0.341 / Cp=1800 / rho=1050 with the
   (1-eps) applied separately in `volPyrolysis::solveEnergy`. The two keys in fact use
   two conventions -- `solidK` is passed the folded value (only
   `ax688_long_solidK` / `ax688_long1200_solidK` use it, both 0.2046/0.0936) while
   `solidCond` is passed the matrix value -- and no config carries both, so the mismatch
   is latent. But `_step_sources` gives `solidK` precedence when both are present, so a
   config mixing the conventions would silently mix them. **The docstring now states
   both conventions explicitly instead of misattributing one.**

Both edits are **provably inert**: `scripts/experiments/ast_docstring_only_diff.py HEAD`
= `OK: 40 files, executable code identical to HEAD`; `compileall` EXIT=0; the standing
`ruff --select F821` gate passes.

---

## 8. The derived-alpha A/B: RESULT 

Both legs completed t = 1200 s (`LBM finished.`, step 240000, `tmax` 698.58 / 698.57 K).
Verdict table: `scripts/experiments/derived_ab_verdict.py`; figure:
`_viz_flow_attribution/sweep/derived_ab_verdict.png`
(`scripts/experiments/plot_derived_ab.py`).

### 8.1 Pre-registered predictions, scored

| | prediction | outcome |
|---|---|---|
| P1 | alpha(0) = 9.920635e-08 on both derived legs | **CONFIRMED** (loader read it) |
| P2 | the centre's 1.22-1.72x phase-portrait excess collapses toward 1.0 | **CONFIRMED** -- 1.02/1.46/1.45/1.35 at 350/400/450/500 K |
| P3 | **FALSIFIER**: the t=100 s gradient goes 222 K -> ~286 K (1.38x exp) | **FIRED** -- 268.07 K, **1.295x** |
| P4 | B's char region 1.25x less diffusive, so B runs colder/slower late | **CONFIRMED in direction, small in size** |
| P5 | conversion control: te10 358.6 s / char_end 0.2317 / centre Yc=.9 633.9 s | see 8.3 |

### 8.2 Temperature (window 0..1200 s, all three legs complete)

| leg | alpha | peak | t of peak | HOT SPOT | fall | RMS centre | bias centre | RMS surf | bias surf |
|---|---|---|---|---|---|---|---|---|---|
| experiment | -- | 722.0 | 720 | **+34.0** | -46.0 | -- | -- | -- | -- |
| paperprop | 1.6534e-07 | 696.03 | 590 | +8.03 | -7.57 | 25.9 | **+8.6** | 24.8 | +7.1 |
| derivedA | 9.9206e-08 | 695.60 | 640 | +7.60 | -7.09 | 22.7 | **-6.0** | 23.4 | +8.7 |
| derivedB | 9.9206e-08 | 695.73 | 665 | +7.73 | -7.09 | **21.5** | **-7.2** | 23.4 | +8.8 |

- **RMS improves** (centre 25.9 -> 22.7 -> 21.5; surface 24.8 -> 23.4) and the peak time
  moves toward the experiment (590 -> 640 -> 665 s against 720 s).
- **But the centre bias changes SIGN, not size**: +8.6 -> -6.0 / -7.2. The swap does not
  remove the error, it mirrors it.
- **The hot spot barely moves**: +8.03 -> +7.60 / +7.73 K. Alpha is not what limits the
  overshoot. That is a negative result for the hypothesis that motivated the leg.

### 8.3 Conversion

| leg | te10 | te01 | char_end | t(Y=.9) | t(Y=.5) | centre Yc=.9 | closure |
|---|---|---|---|---|---|---|---|
| paperprop | **358.6** | 431.5 | 0.2317 | 191.3 | 315.0 | **633.9** | 0.98423 |
| derivedA | 401.9 | 481.3 | 0.2329 | 194.6 | 349.2 | 687.6 | 0.98466 |
| derivedB | 409.6 | 494.3 | **0.2340** | 194.9 | 354.6 | 707.1 | 0.98475 |
| anchors | OF full3D **369.7** | | Zuk @688 K **0.27** | | | Zuk te **591** | |

- **char yield moves TOWARD Zuk** (0.2317 -> 0.2329 / 0.2340, i.e. -14.2 % -> -13.3 %).
- **every timing moves AWAY from its anchor**: te10 358.6 -> 401.9 / 409.6 against the OF
  anchor 369.7 s, and the centre's Y_char = 0.9 goes 633.9 -> 687.6 / 707.1 s against
  Zuk's te = 591 s.
- Closure is unchanged (~0.9847), so the swap does not disturb the mass ledger.

### 8.4 The result: no single alpha satisfies both diagnostics

The two independent diagnostics point in **opposite** directions:

| diagnostic | wants |
|---|---|
| centre time-domain bias over 0..1200 s | a **smaller** alpha (bias 0 at alpha ~ 1.265e-07 by linear interpolation, i.e. 0.765x the apparent-density value) |
| t = 100 s centre-equator gradient | a **larger** alpha (1.6534e-07 already gives 1.072x; 9.9206e-08 gives 1.295x) |

**So the residual is a profile-SHAPE error, not a diffusivity-scale error.** Tuning alpha
trades one against the other; it cannot satisfy both. That is why the derived swap is not
a net improvement: it is a trade, and on the spatial shape and the conversion anchor
paperprop is still the better-validated leg while derivedA/B win on time-domain RMS.

**Registered next levers, none of them alpha:** the LTNE exchange (`exchangeCoef 2.0`,
`exchangeSurface 100000`), the gas-side conductivity polynomial, the boundary-input split
between radiation and convection, and the temperature dependence of cp/k (neither leg has
any -- both are constants plus a linear mixture).

### 8.5 Four defects found in the RESTART path (all measured, all silent)

The legs were killed at t = 1035 s (86 %) when the job registry dropped them, and were
finished from the t = 1000 s checkpoint. That restart exposed four behaviours:

1. **The restart is NOT bit-exact.** Over the 1000..1035 s overlap, `max |pre-kill -
   restarted| = 1.28e-3 K` (A) / `1.13e-3 K` (B). Four orders below every signal here,
   so no number above moves -- but it is a measured property, not an assumption, and it
   should be attributed before any "restart is exact" claim is made elsewhere.
2. **The outlet flux cumulative is NOT checkpointed** -- it resets to 0 at the restart
   time. Measured: the pre-kill CSV reads 3.39801693e-03 kg for tar at t = 1000..1035 s,
   the restarted rows read 0.0 -> 4.6e-45. **Any mass closure computed on a restarted leg
   is silently wrong.** The verdict reads the ledger from `_part1` for this reason.
3. **The sampling CSVs are APPENDED to, not truncated** -- 8 timestamps appear twice
   (1000..1035 s), so the series is no longer monotone and `np.interp` on it is silently
   wrong. `derived_ab_verdict.py::rd` de-duplicates on t keeping the first occurrence.
4. **`clear: true` clears the VTK directory but not the sampling directory** on restart,
   so the two halves of one leg end up in different places:
   `vtk_ofcp_T688_derived{A,B}` now holds only frames >= 200000, and the 0..196000 frames
   are in `vtk_ofcp_T688_derived{A,B}_part1`.


