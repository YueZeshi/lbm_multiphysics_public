# ax BGK fleet: where every scalar relaxation rate sits against the measured accuracy edge

Date:
Branch: `develop` (parent `d53f9559`)
Scope: **ax, BGK, AB only** -- AA, SLBM and the 2D/3D formats are out of scope
by explicit instruction, and nothing here touches them.

## 0. What this is

Commit `9207d0e3` measured the D2Q5 accuracy edge:

```
omega*  in  (1.99013, 1.99703)
```

and the Park 879 K leg was then found running its **solid** temperature at
`omega = 1.983812`, i.e. 0.317 % below that edge, while temperature fields are
never omega-capped (`_step_sources.py:219` passes `ti.static(not is_specie)`
**positionally**). One case is an anecdote. This turns it into a fleet reading.

**Result: 3 of 162 ax BGK configs run a scalar field OUTSIDE the measured
accuracy edge, all three on TS, and one of them is the biomass gasifier case
this session already ran.** Separately, 85 configs sit INSIDE the narrow band
and 146 within 1 % of it -- the fleet's real exposure is that the band is thin
relative to how many cases crowd its edge.

## 1. The fleet reading

```
ax BGK configs with a derivable scalar diffusivity : 162
scalar fields placed                                : 789
  OUTSIDE the band (omega > 1.99703)                : 3 fields / 3 configs
  INSIDE the band (1.99013 .. 1.99703)              : 85 fields / 85 configs
  within 1 % below the lower edge                    : 147 fields / 146 configs
```

The three outside, sorted:

| omega | field | config | vs edge |
|---|---|---|---|
| **1.998070** | TS | `configs/studies/biomass_gasifier_ax.yaml` | **−0.399 %** |
| 1.997399 | TS | `configs/ax688_diag_surf_finedt2.yaml` | −0.365 % |
| 1.997399 | TS | `configs/ax688_diag_surf_dtr2p5e4.yaml` | −0.365 % |

All three are the **solid** temperature, and all three are **not** capped (the
cap is species-only). The gasifier case is the one whose gasification result
this session reported from `configs/studies/biomass_gasifier_ax.yaml`; its TS
runs 0.4 % past the edge that the `test_ax_conduction_analytic` strict-xfails
were re-adjudicated against.

Just inside the band and worth knowing about: the three
`park_macro_ax_m3_T{783,831,879}_asphere_dry_ofgeom_h300_kt_dt1p5e3.yaml` legs
sit at TS `omega = 1.997028`, i.e. **0.0004 % below the upper edge**.

## 2. Two tiers, and the derived one is licensed

* **DERIVED** = read from config text: `D_lu = D*DT/DX**2`,
  `omega = 1/(3*D_lu + 0.5)`. Covers all 162 configs, costs nothing.
* **MEASURED** = the solver's own baked rate arrays
  (`s_mrt_q5_TF` / `s_mrt_q5_TS` / `sp_s_mrt_q5`), read through
  `SimulationRunner._load_all`.

A hand re-derivation can drift from the run, so the fleet table is printed as
DERIVED and **cannot be quoted until `--verify` agrees**. It does:

| config | closest field | derived | measured | delta |
|---|---|---|---|---|
| `biomass_gasifier_ax` | TS | 1.998070 | 1.998070 | ~1e-8 |
| `ax688_diag_surf_dtr2p5e4` | TS | 1.997399 | 1.997399 | −5.6e-8 |
| `ax688_diag_surf_finedt2` | TS | 1.997399 | 1.997399 | −5.6e-8 |
| `park_macro_ax_m3_T783..._dt1p5e3` | TS | 1.997028 | 1.997028 | −1.8e-10 |

**4/4 configs agree to <= 5.6e-8** (float32 bake rounding). The deltas are
negative and consistent with the rate arrays being stored as `float32` while
the derived tier is `float64`. The tier is licensed.

## 3. Three defects in the census itself, all found by the numbers not making sense

The first run of this instrument produced a **false finding**: it reported
"30+ configs run outside the measured accuracy edge". They did not. Three
separate bugs, in descending order of how badly each would have misled:

1. **The lattice conversion lost its square.** Written
   `diffusivity * dt / dx * dx` -- left-associative, so the two `dx` factors
   cancel and `D_lu` collapses to `D*dt`. Every fluid-temperature field then
   read `omega ~ 1.999999`, which is *outside* the band by 0.5 %, and the
   script dutifully printed a long OUTSIDE list. The tell was available for
   free: the solver reads `0.588235` for the Park case where this printed
   `1.999999`. Fixed to `diffusivity * dt / (dx * dx)`, with the bug written
   into the function's own comment so it cannot be reintroduced silently.
2. **The spot-check verdict was inverted.** It ranked fields by
   `max(abs(margin(w)))` -- the field **furthest** from the edge -- and then
   flagged every config, because TF at `omega ~ 1.35` has a 32 % margin. The
   field nearest the edge is the one with the **largest omega**. This produced
   "0 agree, 4 disagree" on a run where all four agreed.
3. **`configs/` and `configs/studies/` overlap in the glob**, so every config
   under `configs/studies/` printed twice and the counts were inflated. Fixed
   with a `realpath` dedupe.

Lesson, and it is the one this repo keeps re-learning: **a derived tier with no
spot-check is a liability, not a convenience.** Bugs 1 and 2 would each have
produced a confident, wrong, physics-flavoured paragraph. What caught them was
cross-reading against a number the solver had already printed.

## 4. What this does NOT say

* It does not say the three outside configs are *wrong*. It says they run their
  solid temperature 0.4 % / 0.37 % past a band measured at gate 0.06 on a
  1-D leading-edge fixture (L = 24, Fo in [0.03, 0.15]). The edge is measured,
  not derived; whether a 3-D porous particle at that relaxation rate shows a
  visible error is a separate experiment and is **not** run here.
* It does not cover the 12 configs whose `thermalDiff` is `type: derived` with
  an unclosed rho chain, nor species declared without a `diffusitivity`. Those
  fall out of the derived tier and are marked `(not in the derived tier)` when
  the spot-check reaches them. They are not zero-risk, they are unmeasured
  here.
* It says nothing about AA or SLBM, by instruction.

## 5. Registered, not done

* A measurement of whether the three outside configs actually **err** -- the
  natural experiment is the two `test_ax_conduction_analytic` strict-xfails
  re-run against these three lattice diffusivities. That is the gate that would
  convert "past the edge" into "and here is by how much".
* Whether the species-only `OMEGA_SCALAR_MAX` cap should extend to temperature.
  That is a physics decision, and the reading above is the evidence for it --
  the band is thin and 146 of 162 configs sit within 1 % of its edge.
* `scripts/experiments/ax_relaxation_rate_probe.py` (single config, solver-read)
  remains the right tool when one case matters; this census is the fleet view.
