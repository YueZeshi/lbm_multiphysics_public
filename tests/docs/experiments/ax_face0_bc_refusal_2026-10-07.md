# ax face-0 BC refusal, and two corrections it uncovered —

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Source: `_io._check_axis_face_bc`, called from the shared first-step hook.
Gate: `tests/axisym/test_ax_axis_face_bc_refusal.py`.

## 1. What is refused, and the measurement behind it

On ax, face 0 is the geometric symmetry axis (the domain starts at r = 0, the
axis row sits at the half-spacing r = dx/2), and the distribution-carrying
formats **always** solve it as the axis.  Measured on the strict-AB path:

| `bc[0]` | AB u_max |
|---|---|
| axis | 2.4866e-04 |
| wall | 2.4866e-04 (bit-identical) |
| symmetric | 2.4866e-04 (bit-identical) |

while `set_axis_bc("bb")` *does* change the profile (max |diff| 2.461e-07,
u_max 2.507769e-04 -> 2.505308e-04).  So `bc[0]` never reaches the kernel and a
declared wall at the symmetry axis is a silent lie.  The guard refuses it at
load time, naming the offending value and both sanctioned routes
(`bc[0] = BC_FLOW.axis`, or `set_BC(0, BC_FLOW.symmetric)` which maps to it),
plus `set_axis_bc('specular' | 'bb')` as the real knob.

## 2. Two deliberate carve-outs

* **`periodic` is not refused.**  It is the CONSTRUCTOR DEFAULT
  (`_core.py`: `self.bc = [BC_FLOW.periodic] * 4`), i.e. a placeholder for "not
  chosen yet", not a claim.  Five modules step an ax solver without choosing any
  `bc`, and two of them are AB-only.  The guard fires on CLAIMS
  (wall/inlet/outlet/...), which is also why it needs no test churn.
* **SLBM is exempt.**  It stores no distributions and DOES read `bc[0]`
  (measured: setting it to wall moves u_max 2.6950e-04 -> 7.1869e-05), so
  refusing would reject a configuration it genuinely acts on.  The format
  asymmetry is registered, not resolved: SLBM's face-0 semantics (and its
  annulus) remain unverified.

## 3. Blast radius, measured

* All **192** ax configs declare the left face as `symmetric` (182, mapped to
  `axis` by `set_BC`) or `axis` (10) -- so no shipped config is refused.
* The only non-axis face-0 assignment in the whole test tree is
  `tests/axisym/test_ax_format_hygiene.py:222`, `s.bc = [0, 3, 1, 2]` commented
  *"axis, wall, inlet, outlet"*: the other three comments match their values, but
  index 0 is `periodic`, i.e. the default -- so it is not refused either.  Left
  unchanged as a witness that the refusal has teeth if the value is ever
  corrected to a real face type.

Gate readings (`tests/axisym/test_ax_axis_face_bc_refusal.py`, **6 passed /
86.66 s**): the refusal fires and names the value; it leaves `tLattice == 0`, so
nothing is half-applied; the axis value keeps working; the `periodic` default is
not refused; SLBM is not refused; and the advice in the error message is
machine-checked (`set_BC(0, symmetric)` really does land on `axis`), so the
message cannot rot into a loop.

## 4. CORRECTION: round 2's refusal had a blast radius I had not measured

Verifying this change surfaced a **pre-existing red in the DEFAULT lane**:
`tests/axisym/test_ax_porous_advective_guard.py::test_porous_eq_superficial_flag_reaches_solver`
(1 failed / 12 passed).  It is caused by round 2's `_check_bgk_omega_floor`
(commit `9b254748`): the fixture declares `value: 1.5e-5`, below
`OMEGA_BGK_NU_FLOOR = 3.3333e-05`, so the config path
(`load_flow_properties` -> `set_viscosity`) now refuses it -- the old behaviour
silently ran that fixture at 2.2x the requested viscosity.

Round 2's blast-radius analysis was about **bit-identity of runs** (166 of 169
ax legs bit-identical).  A *refusal* does not show up as a bit-difference; it
shows up as an error, and this fixture is exactly one that now refuses.  So the
"provably inert" reading did not cover the error mode.  Fixed here by giving the
fixture a valid operating point (`value: 1.0e-3`) -- the value is incidental to
what that leg tests (that `porousEquilibriumSuperficial` reaches the solver) --
with a comment recording the floor and why.  Module now **13 passed / 43.53 s**.

The other sub-floor hits in the test tree are unaffected and were checked:
`test_ax_fixture_operating_point` 8 passed, `test_omega_cap_provenance` 6 passed
(its two 1e-9 values are this branch's own synthetic provenance legs),
`test_config_json_codec` 29 passed (round-trip only, no solver).

## 5. CORRECTION: my first A/B was invalid, and said so falsely

The first attribution attempt ran the test with `PYTHONPATH` pointed at an
extracted `src` and concluded "pre-existing, fails on HEAD too".  **That
conclusion was wrong and the instrument was broken**: `tests/conftest.py:42-43`
inserts the *repo-relative* `src` at `sys.path[0]`, so both runs actually
imported the CURRENT tree -- guaranteed to agree, proving nothing.  The tell was
in the traceback: the "pre-refusal" run still showed `_check_bgk_omega_floor`.

Redone with a self-contained tree (`git archive ab802568 src tests
pyproject.toml`), where conftest inserts *that* tree's `src`: the leg **passes**
there (1 passed / 4.01 s, `LBM from ...revtree\src`).  So round 2 did cause it.
**Rule: PYTHONPATH alone does not isolate a pytest run in this repo** -- the
conftest re-inserts `src` relative to the test file, so isolation requires a
self-contained tree, and the reading must be confirmed by printing `LBM.__file__`
from inside the run.

## 6. Registered: the BGK floor guard is bypassable by direct assignment

Measured while scanning for other sub-floor fixtures:

```
s.visco = 1.0e-5        -> stepped WITHOUT refusal   (guard bypassed)
s.set_viscosity(1.0e-5) -> refused by the guard
```

`_check_bgk_omega_floor` is called from `set_viscosity` only, whereas the SLBM
twin (`_check_slbm_tau_floor`) also runs from `_step_slbm` -- which is exactly
why the SLBM one covers default-built solvers and direct assignment, and the BGK
one does not.  Two sites in `tests/axisym/test_ax_conduction_analytic.py` set
`s.visco = 1.0e-5` directly and pass *because* of the bypass.  Not fixed here
(it needs the check moved to the first-step hook plus those two fixtures given a
valid operating point, i.e. the same treatment as section 4); registered as the
next tenet step.
