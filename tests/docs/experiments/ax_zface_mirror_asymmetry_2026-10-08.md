# The ax solver was not left-to-right symmetric: the z-face closure was keyed on the BC type

Date:.  Branch `develop`.
Instruments: `scripts/experiments/ax_mirror_symmetry.py` (run + compare),
`ax_mirror_symmetry_figure.py` (draw), `tests/axisym/test_ax_zface_mirror.py` (guard).
Figures: `figs/ax_mirror_tube.png`, `figs/ax_mirror_jet.png`.

## 0. Answer in one line

**Yes -- there was an inherent left/right asymmetry, and it was in the boundary condition, not
in the geometry: the axial Zou-He closure picked WHICH population trio to rebuild from the BC
TYPE (`inlet` -> {2,5,6}, else -> {4,7,8}) while the face index picked `j = 0` or `j = nz-1`,
so a velocity inlet on the `up` face was reconstructed against the trio that had arrived from
the interior and its density came out of `/(1 - u0z)` with `u0z < 0` -- an inlet holding
`1/(1+|u|) < 1` against the `1.0` it was feeding.  Measured before the fix at step 1:
`0.980392` against the forward arm's `1.020408`; measured after the fix, the fully mirrored
orifice jet reproduces the forward jet to `3.3e-5` of the field peak over all 32 812 steps
(and the tube arm to `1.15e-4` over 75 000).**

## 1. Why mirror the whole configuration

The sharp form of "is there a left/right bias" is not to look for symmetry in the flow -- a
jet need not be symmetric.  It is to run the SAME case twice, the second time with the ENTIRE
configuration mirrored in z: inlet moved from the `down` face to `up` with its velocity
negated, outlet the other way round, every geometry z-range reversed.  The mirrored
configuration is a different configuration whose exact solution IS the mirror of the first
one's, so the z-flipped difference between the two arms is a direct measurement of solver
asymmetry -- no assumption about the flow, no need for it to be developed or steady.

`mode tube` runs it with no geometry, so any residual difference belongs to the BC pair, the
z-streaming arithmetic and the BC kernels.  `mode jet` adds the plate, so the geometry
rasteriser enters as well.  Checkpoints at steps 1, 2, 10, 100 exist to separate ROUNDING
(which cannot be structural at step 1) from BIAS.

Two traps were hit while building this, both worth recording:

* **The mirror of a velocity field negates the axial component.**  Comparing `u_z` without the
  sign flip reports `2*u_in` -- twice the entire signal -- as "asymmetry": the first version of
  `compare()` printed `d/peak = 2.000` at step 1 and it was purely the sign of the inlet stamp.
* **A defect applied to both arms mirrors perfectly.**  The first version of the geometry in
  `build_cfg` declared the plate band itself instead of its complement, which inverted to
  "annulus solid downstream, inlet face wide open".  The mask comparison returned **0
  mismatches** and both arms had the *same* peak velocity, because the same error was applied
  symmetrically.  What caught it was the independent geometric check (the inlet face must be
  open only over the bore) and the flux budget.  Both are now printed by the runner and the
  inlet-face check REFUSES to run the arm.  A mirror test is a *relative* instrument; it needs
  an absolute one beside it.

## 2. The defect

`src/LBM/LBM_ax/_flow.py`, `AxialFlowSolver.open_z_missing_pop_bc`, before this commit:

```python
j = 0 if ti.static(face == 2) else nz - 1                      # keyed on the FACE
if ti.static(lbm.bc[face] == BC_FLOW.inlet or ...inlet_flow):  # keyed on the BC TYPE
    rrho = (H0 + H1 + H3 + 2*(H4 + H7 + H8)) / ti.max(1.0 - u0z_bc, EPS)
    ...rebuilds G[2], G[5], G[6]...
else:
    ...rebuilds G[4], G[7], G[8]...
```

The docstring stated the coupling it broke: *"the inlet (j=0, e_z=+1 into the domain) is
missing q=2,5,6 and knows their antipodes q=4,7,8; the outlet (j=nz-1) is the mirror image."*
Both halves were keyed on the same thing, so an `inlet` on face 3 rebuilt {2,5,6} at
`j = nz-1` -- the populations that had streamed in from the interior, which are already
correct -- and left the trio wrapped in from the far face untouched.  The density then came
out of `/(1 - u0z)` evaluated with `u0z < 0`:

    velocity inlet on `up`:   rho_inlet = 1/(1 + |u|) = 0.980392   (u_lu = 0.02)
    mirror of the forward arm demands 1/(1 - |u|) = 1.020408

i.e. an inlet that holds a LOWER density than the outlet it feeds: the pressure would drive
the flow backwards.  This is `O(|u|)`, not round-off, and it is not a subtle half-cell
convention -- it is the wrong slots.

**Nothing could have caught it in the existing suite.**  The author's static inventory
(subagent, verified by me against `_core.py:43` E9 and the always-periodic z-wrap at
`_flow.py:608-614`) found no orientation guard in `config/_config_loader.py`,
`config/_config_validator.py` or `app.py`, and every directed-z fixture in `tests/` --
`test_ax_scalar_outflow.py`, `test_ax_tf_outlet_q4_closure.py`, `test_ax_config_flow_format.py`,
`test_ax_scalar_outflow_bc.py` -- puts the inlet on face 2 and the outlet on face 3.  The
orientation was simply never run.

Measured, before the fix (`ax_mirror_symmetry.py`, tube, u_lu = 0.02, 12 steps):

| steps | max\|du_z\| | max\|du_r\| | max\|drho\| | peak \|v\| | d/peak |
|---|---|---|---|---|---|
| 1 | 2.687e-07 | 1.355e-08 | **4.002e-02** | 0.02000 | 1.343e-05 |
| 2 | 3.844e-02 | 2.370e-03 | 6.085e-02 | 0.02000 | **1.922e+00** |
| 10 | 2.591e-02 | 3.676e-03 | 9.988e-02 | 0.02000 | 1.295e+00 |

Note the signature: the VELOCITY matches to round-off at step 1 (1.3e-5) while the DENSITY is
already 4 % wrong -- that is the `1/(1 - u0z)` denominator, and it is what the guard test
asserts directly.

## 3. The fix

The dispatch is now keyed on the FACE, and each face has its velocity-prescribed and its
density-prescribed closure (`_flow.py`, dispatch comment added with the algebra):

| face | BC type | unknowns | closure |
|---|---|---|---|
| `down` (j=0) | inlet | {2,5,6} | **unchanged** |
| `down` (j=0) | outlet* | {2,5,6} | NEW: `u0z = +C1/rrho`, `H5 = H7 + C1/6 + D/2` |
| `up` (j=nz-1) | inlet | {4,7,8} | NEW: `rrho = (H0+H1+H3+2K)/(1 + u0z)`, `H4 = H2 - (2/3)mz` |
| `up` (j=nz-1) | outlet* | {4,7,8} | **unchanged** |

Each new branch carries its derivation and the three moment checks
(`Sum H = rrho`, `Sum e_z H = rho u0z`, `Sum e_r H = rho u0r`) in the source, because the
mirrored algebra is where a sign error would hide.  `*` = `outlet` / `outlet_pressure` /
`outlet_convective`.

**Bit-neutrality for every configuration that was already correct**: the two pre-existing
bodies are textually unchanged.  Verified end-to-end rather than argued -- the 40-cell orifice
jet was re-run after the fix and compared against the pre-fix dump field by field:

```
uz, ur, rho, solid, mag, half, Q, M, hist_v, hist_lo, hist_hi
    -> bitwise identical: True   max|diff| 0.000e+00   (ALL BITWISE IDENTICAL)
```

with the same summary (theta 9.01 deg, peak |v| 0.03918, Q 1.3054, M 1.2935).

## 4. What the mirror test says now

Tube (`mode tube`, no geometry, DX 0.2 mm, Lz 25 mm, Re_D = 5, u_lu 0.005, 75 000 steps):

| steps | max\|du_z\| | max\|du_r\| | max\|drho\| | peak \|v\| | d/peak |
|---|---|---|---|---|---|
| 1 | 4.191e-08 | 9.170e-08 | 2.384e-07 | 0.00500 | 1.834e-05 |
| 100 | 3.925e-07 | 3.549e-07 | 7.153e-07 | 0.00585 | 6.709e-05 |
| 5 000 | 2.387e-07 | 1.439e-07 | 6.557e-07 | 0.00932 | 2.560e-05 |
| 40 000 | 9.038e-07 | 2.670e-07 | 4.768e-07 | 0.00821 | 1.101e-04 |
| 74 999 | 9.481e-07 | 3.996e-07 | 5.960e-07 | 0.00822 | **1.154e-04** |

Jet (`mode jet`, the orifice configuration, DX 0.05 mm, Lz 12 mm, Re 12.5, u_lu 0.02, 32 812
steps -- the whole run):

| steps | max\|du_z\| | max\|du_r\| | max\|drho\| | peak \|v\| | d/peak |
|---|---|---|---|---|---|
| 1 | 5.200e-08 | 2.642e-08 | 2.384e-07 | 0.02000 | 2.600e-06 |
| 100 | 7.027e-07 | 5.274e-07 | 1.609e-06 | 0.02529 | 2.779e-05 |
| 5 000 | 5.499e-07 | 4.323e-07 | 1.907e-06 | 0.03885 | 1.416e-05 |
| 20 000 | 6.575e-07 | 4.977e-07 | 1.550e-06 | 0.03916 | 1.679e-05 |
| 32 812 | 1.280e-06 | 6.694e-07 | 4.172e-06 | 0.03918 | **3.266e-05** |

Both arms end with the *same* peak `|v| = 0.03918`, and the forward arm reproduces the
standalone forward jet (`jet_current_field.py`) to its printed digits -- so the arm that
agrees with the mirror is also the arm that agrees with the previously measured case.

**Geometry is an exact mirror, with teeth.**  `forward solid cells 19840, reversed solid cells
19840, mirror mismatches 0`; and the same comparison after an extra ±1 index roll gives 560
mismatches, so the 0 is a reading and not a blind spot.  The inlet face is open over 20/301
cells (r <= 0.975 mm) in both arms; the outlet face over 300.  This is the legacy voxel path;
the same zones with `volumeFraction: true` would go through the strict PLIC path, whose axial
mirror plane differs by half a cell (see §6) -- not exercised here.

## 5. Theory anchor, and its own instrument bugs

The tube arm doubles as a credibility leg: Re_D = 5 puts the entrance length
(`0.06*Re*D ~ 9 mm`) inside a 25 mm domain, so "developed" is measured before it is used --
the two stations at z = 18.0 and 23.4 mm differ by **3.85 %**, i.e. nearly but not fully
developed, and the fit is quoted with that caveat.

* mass flux along z: flat to **0.03 %** (min/max over the last 30 % of the domain = 0.99970);
* parabola fit `u(r) = u_c(1 - (r/R_eff)^2)`: `u_c = 8.714e-03` lu, `R_eff = 16.31 mm`
  against the nominal 15.00, max residual **12.5 %** of `u_c`;
* `u_c / Ubar = 1.70` (from the flux) and 1.74 (from the profile) against the exact
  parabola's 2 -- consistent with a profile that is still flatter than Poiseuille in the core;
* Hagen-Poiseuille, in lattice units: measured mean `d(rho/3)` over the window
  `2.542e-05` lu against `8 nu_lu Ubar L/R_lu^2` = `2.958e-05` lu, ratio **0.8592**
  (`R_lu = 75`) -- 14 % below the developed pipe value, which is the expected direction for a
  profile whose core is still flatter than Poiseuille.

Three instrument bugs were found inside this anchor, each caught by an absurd number rather
than by inspection: (i) `R_TUBE` in metres inside an otherwise lattice-unit formula reported a
ratio of 0.0002 -- a 5000x "physics discrepancy" that was a unit error; (ii) fitting on `r^2`
in metres puts four orders between the two least-squares columns and made `R_eff` ill
conditioned; (iii) a 200-step run has flow at both stations and still "fitted" `R_eff = 29.6 mm`
against a 15 mm radius, so the anchor now refuses to print a fit unless the two stations agree
to 5 %.  The honest reading of the anchor is therefore: **the through-flow budget and the
mirror relation are exact to 1e-4, while the Poiseuille profile is only approached at
1.6 viscous times** -- a statement about the run length, not about the solver.

## 6. The rasteriser's axial mirror plane (registered, not exercised)

The static inventory found that the two rasteriser paths disagree about the axial mirror
plane: `GEO/strict_geometry.py:92` uses `gz = (arange(nz+1) - 0.5)*dx` (cell centres at
`j*dx`, symmetric about `lz/2 - dx/2`) while the legacy voxel samples
(`GEO/stl_reader.py`) are symmetric about `nz*dx/2 = lz/2`.  The legacy path is what the jet
zones take, and it was measured here to be an exact mirror (0 mismatches, §4), so the
disagreement is latent for zones carrying `volumeFraction: true`.  The `mask_check` ±1-roll
test in the runner is what would localise it.

## 7. Also measured on the way: a tau stability boundary

The straight tube with a full-face velocity inlet went non-finite at the **axis-inlet corner**
`(r, z) = (0.025, 0.025) mm` in both orientations, and one variable settles it -- vary the
lattice viscosity alone and nothing else:

| case (u_in, u_lu) | nu_lu | tau | outcome |
|---|---|---|---|
| DX 0.2 mm, u = 2.5e-3 | 0.600 | 2.30 | NaN @ step 50 |
| DX 0.2 mm, u = 2.5e-3 | 0.150 | 0.95 | survived 2000 |
| DX 0.05 mm, u = 0.09375 | 0.064 | 0.69 | survived 2000 |
| DX 0.05 mm, u = 0.09375 | 0.427 | 1.78 | NaN @ step 250 |

So strict AB BGK + a velocity inlet over a full radial face is stable to `nu_lu ~ 0.15` and
non-finite by `nu_lu ~ 0.43` at the axis corner, independent of the direction and of the case.
**Registered, not diagnosed.**  It is why the tube arm above runs at `u_lu = 0.005`
(`nu_lu = 0.15`): the configuration was chosen to be inside the stable window, and the window
was measured rather than guessed.

## 8. Registered, not done (static inventory, verified where marked)

* `_step_sources.py:2173-2174` -- `open_outlet = ti.static(lbm._open_z_scalar_bc and int(lbm.bc[3]) in
  _Z_FACE_OUTLET)`: only the HIGH face can ever be an open scalar outlet, and the mirror of
  that skip is never applied to face 2.  LIVE for `configs/studies/jet_bed_case1_ramp.yaml`
  (`temperature: true`, `openZScalarBC: true`, `up.flow: outlet_pressure`).  Same class as
  §2, on the scalar side; needs its own A/B before it is touched.
* `_step_sources.py:1670-1673` -- the `_scalar_outflow_incoming_only` outlet reseed has no
  face-2 twin.
* `app.py:2378-2379` (`_parse_flux_face`) -- `inlet_flux` defaults to the `z+` face and
  `outlet_flux` to `z-`, so a mirrored config's flux sampling attaches to the wrong ends
  unless `face:` is written explicitly.  An instrument trap, not a solver defect.
* The scalar side's correct pattern (`_step_sources.py:1574`
  `e_z = ti.static(1.0 if q_miss == 2 else -1.0)` with mirror call sites at `:1630`/`:1644`)
  is what the flow side now follows; the two sides are keyed consistently as of this commit.
* The tube's Poiseuille anchor would need ~4-5 viscous times to be a fully developed reading;
  what is here is 1.6.

## 9. Files, gates

Added: `scripts/experiments/ax_mirror_symmetry.py`,
`scripts/experiments/ax_mirror_symmetry_figure.py`,
`tests/axisym/test_ax_zface_mirror.py` (two legs: the sign of the inlet density, and the
mirror comparison; both red on the pre-fix closure), and the two figures.
Changed: `src/LBM/LBM_ax/_flow.py` (the 2x2 dispatch + its derivation comments).

`compileall src tests scripts` EXIT=0; `ruff check --isolated --select F821,E9 src tests scripts`
All checks passed; `_gbk_print_scan.py` on the changed/new files 0 hits.

**The guard is a gate, not a decoration -- seeded-back validation.**  Reverting only the
closure (`git checkout -- src/LBM/LBM_ax/_flow.py`, the fix kept aside) and re-running
`tests/axisym/test_ax_zface_mirror.py` turns BOTH legs red:

```
test_velocity_inlet_on_the_up_face_raises_the_density
    AssertionError: inlet row density 1.000760 is not above the outlet's 1.000000
test_z_face_closure_is_mirror_covariant
    AssertionError: axial velocity is not mirror-covariant: 5.568e-01 of peak
```

i.e. 56 % of the field peak, against the 2e-3 bound, on a fixture with `u_in = 0.01`.  With
the fix restored the same two legs pass in 39 s (default lane, no `slow` marker).  The
covering module for this closure, `tests/axisym/strict/test_guo2009_directed_z_bc.py`, was
re-run on the fixed tree as well: **6 passed in 59 s** (`-m "slow or not slow"`; the module is
`pytestmark = pytest.mark.slow`, so a default-lane run deselects all six -- which is how a
module that covers this closure can look "green" while not executing).  The bitwise A/B of §3
is nevertheless the stronger statement for the pre-existing paths, because it compares the
fields themselves rather than the assertions built on them.
