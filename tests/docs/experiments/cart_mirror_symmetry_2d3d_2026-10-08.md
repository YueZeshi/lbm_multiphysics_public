# Do the 2D and 3D Cartesian solvers lose mirror symmetry?

Date:.  Branch `develop`.
Instruments: `scripts/experiments/cart_mirror_symmetry.py` (two probes, run + compare),
`tests/flow/test_lbm3d_nebb_tables.py` (JIT-free table gate).
Static inventories: two read-only audits, one per format, findings verified by me where they
were acted on.

## 0. Answer in one line

**2D: no structural asymmetry in anything probed** -- the residual is round-off, proven by
running the same probe in f64 where it drops seven orders.  **3D: yes, and it is a real
defect**: `_D3Q19_NEBB_OPPOSITE` listed the wrong antipodes on the two faces whose normals
are `+y` and `+z` (2 wrong entries on `y-hi`, 4 on `z-hi`; `x` was correct), and the NEBB
closures ZIP that row against the missing-population row to bounce populations back -- so
**up-down and front-back symmetry was broken at O(u) on those faces while left-right was
clean**.  The density was unaffected (it reads the SET, order-free); the populations were not.
Fixed, and gated by an invariant that is red before and green after.

## 1. The instrument, and the three bugs it had first

Two probes, because they test different things:

* **`--probe periodic`** -- all faces periodic, and the initial state is made EXACTLY
  invariant under every axis reflection by construction (rho and the two transverse velocity
  components symmetrised, the component along the mirror normal ANTIsymmetrised: the mirror of
  a vector flips that component).  No BC is involved, so this measures the streaming index
  arithmetic, the periodic wrap, the collision and the macro recovery -- on all axes at once.
* **`--probe duct`** -- one axis driven (inlet on the low face, outlet on the high face),
  walls on the transverse axes.  Two readings: the AXIAL mirror (run the mirrored arm -- inlet
  on the high face, velocity component negated -- and flip it back: the BC-dispatch test, i.e.
  the ax-F1 analogue), and the TRANSVERSE mirror read internally, since a duct with a wall on
  both transverse faces is reflection-symmetric as a configuration and a uniform IC is
  symmetric.
* **The discriminator**: run in f64.  Round-off scales with the precision; a structural
  asymmetry does not.

Three defects in the instrument itself, all worth recording because each produced a confident
wrong reading:

1. the through-flow plane was `idx[axis] = 1` **for both arms** -- in the reversed arm index 1
   is the plane next to the OUTLET, so the "inlet flux" was the outlet flux on one side
   (printed as such; it read `+0.84` forward and `-1.61` reversed);
2. it passed `BC_FLOW.outlet_pressure`, which has **no entry in `_FLOW_BC_PRESETS`**, so the
   flags stayed at their `BC.periodic` constructor default and the face fell through to the
   model's generic outflow rule -- a closure no config can produce.  `app.py` maps the config
   strings onto `BC_FLOW.outlet`; the probe now does the same;
3. it only ever drove **axis 0**.  The x axis is the one axis on which the 3D defect does NOT
   appear -- a rig that only reproduces on x sees nothing, which is exactly what happened
   until the static audit pointed at `y` and `z`.

## 2. Measurements

`eta/axis` = `max|state - mirror_axis(state)|` over cells, normalised by the field peak.  The
f32 round-off floor is measured, not assumed: for each format the periodic probe is run in
both precisions on the identical fixture.

| probe (f32 unless noted) | step | eta | absolute asymmetry |
|---|---|---|---|
| 2D periodic, x and y | 1 | 4.8e-06 | 1.19e-07 |
| 2D periodic | 200 | 1.8e-04 / 1.3e-04 | 8.35e-07 |
| **2D periodic, f64** | 1 | 8.9e-15 | 2.22e-16 |
| **2D periodic, f64** | 200 | 1.9e-13 | 1.11e-15 |
| 2D duct, NEE, axial mirror | 1 / 200 | 6.3e-06 / 3.9e-05 | -- |
| 2D duct, NEE, transverse mirror | 1 / 200 | 1.2e-06 / 2.2e-05 | -- |
| 2D duct, NEBB, axial mirror | 1 / 100 | 3.7e-06 / 1.7e-05 | -- (NaN at 200, see below) |
| 3D periodic, x, y and z | 1 | 6.5e-06 | 1.19e-07 |
| 3D periodic | 100 | 1.3e-04 / 1.3e-04 / 9.7e-05 | 4.77e-07 |
| **3D periodic, f64** | 1 / 100 | 1.2e-14 / 2.4e-13 | 2.22e-16 / 8.88e-16 |
| 3D duct, NEE, axial mirror | 1 / 100 | 3.7e-07 / 1.9e-05 | -- |
| 3D duct, NEE, transverse (y, z) mirror | 1 / 100 | 5.6e-07 / 1.4e-05 | -- |

**The f64 rows are the argument.**  Identical fixture, identical code path: the asymmetry
falls from `1.19e-07` to `2.22e-16` at step 1 and from `8.35e-07` to `1.11e-15` at step 200 --
seven orders, i.e. exactly the ratio of the working precisions.  A structural asymmetry would
not move.  So for everything the two probes reach, **2D and 3D are mirror-covariant to their
round-off floor**, with the single 3D exception below.

## 3. The 3D defect: the NEBB opposite-population table

`src/LBM/LBM3D/_bchandler.py`, before this commit:

```python
_D3Q19_NEBB_MISSING  = [..., [4, 9, 10, 16, 18], [6, 13, 14, 17, 18]]     # faces 3, 5
_D3Q19_NEBB_OPPOSITE = [..., [3, 7, 8, 17, 15], [5, 11, 12, 15, 16]]      # faces 3, 5
```

The closures ZIP the two rows -- `f_comp[missing[k]] = f_comp[opposite[k]] + correction`
(`_nebb_wall_3d`, `_nebb_inlet_3d`, `_nebb_outlet_3d` and their AA twins, plus
`_nebb_velocity_term_3d` and `_NEBB_TANG`) -- so `opposite[k]` must be the **true antipode** of
`missing[k]`.  Against the module's own `_D3Q19_E` table (verified by reading it, not from the
comment):

    face 3 (y-hi): missing[1]=9 must pair with 8, table said 7;  missing[2]=10 must pair with 7, table said 8
    face 5 (z-hi): 13<->12, 14<->11, 17<->16, 18<->15 -- all four reversed in the table

Faces 0, 1, 2 and 4 were correct, and the SETS were correct on all six faces -- which is why
`_nebb_rho_3d` (order-free) never moved and why the density readout looked healthy.  The
independent arithmetic check (mirror a random state through the exact closure and compare
against the twin face) gives `|out_lo - mirror(out_hi)| = 8.8e-02` on the y pair and
`1.3e-01` on the z pair, against `0.0` on the x pair -- and `0.0` on all three axes once the
row is the true negation.

**Fix**: `[3, 8, 7, 17, 15]` and `[5, 12, 11, 16, 15]`.  Reachability, stated: `BC_MODEL.NEBB`
is a Python-API setting (the constructor default is NEE and no config key selects it), so no
config-driven run changes; the defect was live for any NEBB fixture, and for the wall closure
specifically.

**Gate**: `tests/flow/test_lbm3d_nebb_tables.py` -- JIT-free, default lane, 8 tests in ~2 s.
It asserts the invariant for all six faces (`missing` = the inflow hemisphere, `opposite` =
the true negation, zip by zip), carries a teeth leg built from the LITERAL historical rows
expecting exactly 6 problems (2 on `y-hi`, 4 on `z-hi`, none on x), and a per-face shape leg.
Measured: **red on the unfixed tree with exactly those 6 problems, green after the fix**.  The
2D twin of this invariant has existed all along
(`tests/flow/test_lbm2d_wall_bc_regression.py`, the `_D2Q9_E[m] == -_D2Q9_E[o]` zip
assertion) and the 2D table passes on all four faces -- **3D simply had no counterpart**, which
is the whole reason this survived from `d68bb96d`.

A teeth-leg note worth keeping: the first version of the teeth leg swapped only entries [1] and
[2] of each row and expected >= 4 problems, and it FAILED with 2 -- because the live defect
also had [3]<->[4] swapped on `z-hi`.  The leg was wrong, not the checker; it now uses the
historical rows verbatim.

## 4. 2D: no structural asymmetry, but six one-sided paths (static, not measured)

The head-line static result is that **the ax-F1 shape is absent in 2D**: no site chooses the
population trio by BC TYPE while choosing the index by FACE.  Every 2D closure keys both halves
on the same object (`D2Q9_INFLOW[face]` / `_D2Q9_NEBB_MISSING[face]` / `_D2Q9_BOUZIDI_NB[face]`
for the trio, `idx[0] == 0 / nx-1 / idx[1] == 0 / ny-1` for the index), and BC type only picks
the closure family.  What IS one-sided:

| # | site | what | reachability |
|---|---|---|---|
| 2D-1 | `_evolution.py:371-374` | host-side `rho[0, j, 0] = 1.0` over the whole inlet row, face 0 only, gated on `bc[0]==inlet and (bc[2] or bc[3] == periodic)` | needs a periodic y-face; mirrored arm loses the clamp |
| 2D-2 | `_bchandler.py:586-587` | in-kernel twin of 2D-1, `ti.static(face == 0 and ...)`, gated with **AND** on both y faces | as 2D-1; the two gates disagree (`or` vs `and`) |
| 2D-3 | `_boundary.py:772,779-791` | the `inlet_flow` controller exists for face 0 only; `flow_kp/ki/error_int/measure_plane` have no reader in LBM2D at all | `flow.type: inlet_flowrate` on any face is accepted by the loader |
| 2D-4 | `_bchandler.py:568-573` (+1977, +2111) | AB/regularized fixed-density inlet reads `rho_bc_profile[0]` on face 0 and the scalar `rho_BC[face]` elsewhere | masked today; live once 2D-3 mutates the profile |
| 2D-5 | `_flow.py:1774-1779` vs `_initialize.py:649-652` | SLBM negates the normal component on faces 1/3; AB/AA take `flow_BC[face]` raw | same `flowrate` means opposite inflow direction in the two formats |
| 2D-6 | `_boundary.py:462-465` | the y-pair NEE is gated on `bc[2]` alone and stamps face 3 even when `bc[3]` is periodic | only for a lone periodic y-face (degenerate) |

Corner ownership in 2D is asymmetric *as arithmetic* (NEE-AA lets the x-rule own the corner,
BOUZIDI lets the y-rule) but is invariant under either reflection, so it cannot break a
whole-config mirror.

## 5. 3D: the same inventory, seven items

| # | site | what | measured? |
|---|---|---|---|
| 3D-1 | `_bchandler.py:660,662` | the NEBB opposite table on `y-hi`/`z-hi` | **yes -- fixed and gated (§3)** |
| 3D-2 | `_boundary.py:410,422,...,482` | AA NEE corner periodicity flags hard-coded to `bc[0]`, `bc[2]`, `bc[4]` for all 8 corners, while the `active` triple in the same call is per-corner; the AB twin is correct | bites only in mixed-periodicity pairs |
| 3D-3 | `_evolution.py:1161-1167` | `_restore_pressure_inlet_macros` covers faces 0/2/4 only, so a `pressure_inlet` on a high face is overwritten every step | Python API only (`BC_FLOW.pressure_inlet` has no config string) |
| 3D-4 | `_initialize.py:721-723` | the `inlet_flow` pre-seed is `face == 0` only | Python API; early-step transient |
| 3D-5 | `_bchandler.py:605-619` | `apply_bouzidi_flow_face_3d` still takes 13 parameters and is called with 16 -- 3D AB BOUZIDI has never compiled | no face reachable |
| 3D-6 | `_boundary.py:575-583` vs `:820-828,896` | AA-NEBB gives every edge/corner to the last face enumerated; AB-NEBB excludes them and uses `_nebb_priority_face` | mirrors perfectly, so a two-arm test **cannot** see it; needs a corner readout or an AB/AA cross-check |
| 3D-7 | `_slbm.py:400,413,426` | SLBM's periodic wrap is pair-keyed (`bc[0] and bc[1]`), so a lone periodic face gets no wrap copy, while AB/AA/NEE wrap per face | mixed-periodicity pairs only |

Verified symmetric (both formats, by reading and, for the tables, numerically): the
face→axis mappings, the direction tables **as sets**, the streaming index arithmetic in both
signs on every axis (no `nz == 1` / `is_2d` / `ti.static(axis == ...)` fast path anywhere in
`LBM3D/`), the D3Q19 and D3Q7 MRT operators under every reflection (`max|C[Pq,Pq'] - C[q,q']|`
<= 5.6e-17), the 8 corners and 12 edges of AB NEBB / AB / AA NEE, the per-face scalar
machinery, and the geometry rasteriser's per-axis sample counts and conventions (all axes
`round(L/dx)`, node-based, no axis short by a cell and no half-cell offset -- the ax defect's
geometry form does **not** exist in either Cartesian format).

## 6. Also found, registered not fixed

* **2D NEBB + a velocity inlet + a pressure outlet goes non-finite around step 200** on the
  probe's 24x16 x 200-step fixture, with peak `|v|` climbing 0.02 -> 0.107 by step 100.  The
  axial mirror reading up to that point is at round-off (`1.7e-05`), so this is an instability
  of the configuration, not of the mirror relation.  Registered: same family as the ax
  `nu_lu` window measured earlier today, but this one is at `nu_lu = 0.02`.
* The dynamic before/after for 3D-1 (`--probe duct --axis 1 --bc-model NEBB` with the table
  reverted and restored) was still compiling when this report was written: 3D NEBB recompiles
  its whole kernel set per process (the Taichi offline cache lock fails in this environment),
  which turns a 10-step probe into a multi-minute one.  The static evidence for 3D-1 is
  nevertheless executable rather than argued -- the gate reproduces the 6 wrong entries and
  goes green on the fix.

## 7. Gates, files

Changed: `src/LBM/LBM3D/_bchandler.py` (2 table rows + the invariant comment).
Added: `tests/flow/test_lbm3d_nebb_tables.py`,
`scripts/experiments/cart_mirror_symmetry.py`.
Readings: `compileall` EXIT=0; `ruff check --isolated --select F821,E9` all passed;
`_gbk_print_scan` on the new/changed files 0 hits; the new gate 8 passed / ~2 s (default lane,
no JIT); the 2D counterpart gate re-run *not* needed (untouched).
