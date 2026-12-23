# Two 3D boundary paths repaired, each with the gate that would have caught it

Date:.  Branch `develop`.
Source: the registered items of `cart_mirror_symmetry_2d3d.md` (the 3D static
mirror inventory), item by item, highest value first.
New gates: `tests/flow/test_lbm3d_bc_model_smoke.py`,
`tests/flow/test_lbm3d_aa_nee_corner_flags.py`.

## 0. What this batch did

1. **`BC_MODEL.BOUZIDI` on 3D AB could not run at all** -- the orchestrator was defined with 13
   parameters and called with 16, so it raised at *trace* time.  Fixed (the 16-parameter
   contract plus the `pressure_inlet` branch the call sites were already passing), with the
   per-model compile smoke leg that CONTRIBUTING.md asked for in its own words.
2. **The AA corner orchestrator tested the wrong face's periodicity for 7 of its 8 corners** --
   all eight passed `bc[0], bc[2], bc[4]` (the low face of each axis) while the `active`
   argument in the same call named each corner's own faces.  Fixed, with an AST gate whose
   seed-back reading is the historical code.

Both are the class of defect the mirror audit was looking for: a path that is one-sided or
unreachable, which no mirror test can see (one is unreachable, the other is source-level).

## 1. The dead Bouzidi path

`src/LBM/LBM3D/_bchandler.py`, before:

```python
def apply_bouzidi_flow_face_3d(face, i, j, k, rho, v, solid, f_comp, v_BC, rho_BC,
                               bc_is_wall, bc_is_inlet, bc_is_outlet):   # 13
```
and its three call sites (`_boundary.py`, `_bouzidi_3d_face_{x,y,z}`) pass 16 positional
arguments -- `self.e19, self.w19` and `bc_is_pressure_inlet` having been copied from
`apply_NEBB_flow_face_3d` next door (which takes exactly those 16 and handles all four BC
types).

**Measured, before the fix** (`test_bc_model_compiles_and_steps[BOUZIDI]`, 7.3 s):

```
E   taichi.lang.exception.TaichiSyntaxError:
E   Too many arguments. Expected (face, i, j, k, rho, v, solid, f_comp, v_BC, rho_BC,
E       bc_is_wall, bc_is_inlet, bc_is_outlet), got (0, <Expr>, <Expr>, <Expr>, <field>, ...,
E       <3x1 Matrix.field>, <field>, False, True, False, False).
```

**Fix**: the signature gains `e19, w19` and `bc_is_pressure_inlet: ti.template() = False`, and
the branch order becomes wall -> pressure_inlet -> inlet -> outlet, i.e. the NEBB
orchestrator's order, so the two cannot disagree about which type wins if a caller sets two
flags at once.  The wall branch keeps the Bouzidi interpolation; everything else is the NEBB
closure for that type, which is what the function's own docstring already claimed.

**Verified**: the same leg now **passes in 44.6 s**; the two default-lane legs (velocity inlet
and `pressure_inlet`, the branch that had no parameter slot at all) pass in 92 s.

**Reachability, stated**: `BC_MODEL.BOUZIDI` is Python-API only (there is no config key), and on
AA the model is rerouted to NEE-AA with a warning -- so 3D + AB + an explicit API call was the
only way in.  That is exactly why the enum needs a smoke leg: the model is *exposed* and was
*silently impossible*.

## 2. The AA corner periodicity flags

`src/LBM/LBM3D/_boundary.py`, the eight `apply_corner_equilibrium_aa` calls, before and after:

| corner | flags before | flags after | its own faces |
|---|---|---|---|
| (0, 0, 0) | 0, 2, 4 | 0, 2, 4 | 0, 2, 4 (**was right**) |
| (nx-1, 0, 0) | 0, 2, 4 | **1**, 2, 4 | 1, 2, 4 |
| (0, ny-1, 0) | 0, 2, 4 | 0, **3**, 4 | 0, 3, 4 |
| (nx-1, ny-1, 0) | 0, 2, 4 | **1, 3**, 4 | 1, 3, 4 |
| (0, 0, nz-1) | 0, 2, 4 | 0, 2, **5** | 0, 2, 5 |
| (nx-1, 0, nz-1) | 0, 2, 4 | **1**, 2, **5** | 1, 2, 5 |
| (0, ny-1, nz-1) | 0, 2, 4 | 0, **3, 5** | 0, 3, 5 |
| (nx-1, ny-1, nz-1) | 0, 2, 4 | **1, 3, 5** | 1, 3, 5 |

The `active` argument beside each triple was always correct, so only the flags were wrong --
which is why nothing ever failed loudly.

**Impact bound**: a corner only consults these flags to decide whether to wrap or drop the
even-phase write, and with both faces of every pair non-periodic all three read False either
way.  So this bites only in a **mixed-periodicity pair** (`bc[0]` periodic while `bc[1]` is
not), which the 3D loader accepts.  The AB twin never had the defect: `_nee_ab_corner_3d(fx,
fy, fz, ...)` is called with each corner's own triple.

**Why the neighbouring guard could not see it**: `test_3d_ab_nee_corner_guard.py` asserts
`aa.count("BC_FLOW.periodic") >= 6` -- a *count* of flag mentions.  All eight calls mention the
same three faces, so the count is 24 whether they are the right faces or not.  The new gate
checks the mapping.

**New gate** `tests/flow/test_lbm3d_aa_nee_corner_flags.py`: AST, no JIT, **0.31 s**, default
lane.  It pairs each call's three flags against the faces implied by its own coordinates,
requires all eight corners to be present, and carries a teeth leg built from the historical
pattern (rewriting `bc[1]/bc[3]/bc[5]` back to `bc[0]/bc[2]/bc[4]`) expecting **exactly 7
problems** with `(0,0,0)` clean.

**Seed-back, run**: reverting `_boundary.py` alone turns the gate red with all seven corners
listed and their expected faces (`corner ['self.nx - 1', '0', '0']: flags test faces [0, 2, 4],
its own faces are [1, 2, 4]`, ...); restoring it is green.

## 3. Gates on this batch

`compileall src tests scripts` EXIT=0; `ruff --isolated --select F821,E9 src tests scripts`
All checks passed; `_gbk_print_scan` on the four changed/new files 0 hits; resident gates
`test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py` **5 passed**; the new
Bouzidi legs **2 passed / 92 s**; the corner-flag gate **2 passed / 0.31 s**; the neighbouring
corner guard together with it **9 passed / 0.84 s**.

**The per-model sweep needed trimming, and its cost is a reading of its own.**  The first
version parametrised 5 models x 2 BC kinds = 10 legs; it was still running after **40 minutes**
with a single process at **1603 s CPU and 7.7 GB RSS**, and I killed it.  The cost is
accumulated Taichi JIT state, not the two steps each leg takes, so the sweep is now
velocity-inlet only (5 legs) with `pressure_inlet` covered once in the default lane -- that
branch reaches the same `_nebb_pressure_inlet_3d` for every model, so covering it five times
bought nothing.  Registered: if the sweep grows again it needs one process per module, which is
the repository's own rule for accumulated Taichi solvers.  **I did not obtain a green reading of
the ES / REGULARIZED 3D legs** -- they are collected, not run.

## 4. Still registered from the same audit (not done here)

* 3D `_restore_pressure_inlet_macros` covers faces 0/2/4 only -- a `pressure_inlet` on a HIGH
  face is overwritten every AB NEBB step.
* 3D `inlet_flow` pre-seed is face-0 only.
* AA-NEBB gives every edge/corner to the last face enumerated while AB-NEBB uses a priority
  rule: the two disagree with each other, identically in both arms of any mirror test.
* SLBM's periodic wrap is pair-keyed (`bc[0] and bc[1]`), so a lone periodic face gets no wrap
  copy while AB/AA/NEE wrap per face.
* 2D: the face-0-only `rho := 1.0` inlet clamp (host and kernel twins, gated on `or` and on
  `and` respectively), the `inlet_flow` controller that exists only for face 0 (and whose PID
  fields have no reader in 2D at all), and the SLBM-vs-AB sign disagreement for a `flowrate` on
  faces 1/3.
* `int(Lx/dx) + 1` for the ax radial count: `0.045/5e-5 = 899.9999999999999` built a 900-cell
  domain for a declared 45 mm.  A one-line `round` fix, but it changes `nr` for every config
  whose ratio is just below an integer -- needs the ax case corpus A/B before it moves.
* 2D NEBB + velocity inlet + pressure outlet goes non-finite near step 200 on the mirror
  probe's fixture (registered with its numbers; not diagnosed).
