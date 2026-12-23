# SLBM lattice control: is the ax inaccuracy ax-specific? —

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Instrument: `scripts/experiments/slbm_lattice_control.py`.
Predecessor: `ax_slbm_lane_first_reading.md` (ax SLBM finite but
8-18x less accurate than AB on the shared Poiseuille fixture).

## The question this answers

The ax SLBM lane measured 8.4x / 13.6x / 17.6x AB's shape error at
nr = 8/12/16. The registered explanation was "the ax SLBM pull weight has no
derivation for the cylindrical reconstruction" (`_io._check_slbm_tau_floor`'s
docstring). That explanation was **assumed from code reading, not measured** --
and it does not survive the control below. Before spending research effort on a
derivation, the shared scheme had to be cleared.

`tests/flow/test_lbm2d_slbm_flow.py` documents the 2D Cartesian channel at
R² = 0.99996..1.00000, but at nu_lu = 0.0375 and in f64 -- neither matches this
comparison (ax is forced to nu >= 0.18333 by the tau floor). So the 2D scheme is
re-run here at the same nu_lu, the same resolution ladder and **both**
precisions, with an AB row as the control in every case.

Cross-format quantity: `R = shape_err(SLBM) / shape_err(AB)` at the same nu, n
and fp -- the error norm's weighting (r on ax, plain on Cartesian) cancels.

## Result 1: the shared 2D scheme is shape-EXACT

Cartesian channel, walls on faces 2/3, periodic x, dx = dt = 1, f64, 4000 steps,
n = 8/12/16, nu = 0.20167:

| mode | shape L2 (n=8 / 12 / 16) | amplitude |
|---|---|---|
| 2D AB | 8.67e-14 / 3.26e-13 / 5.26e-13 | 1.000000 |
| 2D SLBM | 6.95e-14 / 2.43e-13 / 1.80e-13 | **1.273684** |

2D SLBM reproduces the parabola **to machine precision** and gets the amplitude
wrong by **+27.4 %**, resolution-independently. So the shared reconstruction does
**not** corrupt the shape. Whatever corrupts the ax shape is ax-only.

## Result 2: the 2D amplitude error IS the pull cap

`w = min(5.98*nu, 0.95)`; predicted cap onset at nu = 0.95/5.98 = 0.158862.
Amplitude ratio SLBM/AB at n = 16, f64:

| nu | w = min(5.98nu, 0.95) | SLBM/AB |
|---|---|---|
| 0.0375 | 0.2243 | 1.0033 |
| 0.1 | 0.5980 | 1.0033 |
| 0.15 | 0.8970 | 1.0033 |
| 0.1589 | 0.9500 (onset) | 1.0036 |
| 0.2017 | 0.9500 (capped) | **1.2737** |
| 0.3 | 0.9500 (capped) | **1.8947** |

While the pull is uncapped, 2D SLBM is accurate to **0.33 %**. The moment the
cap engages, the amplitude goes +27 % then +89 %. The defect is the `0.95`
limit, not the scheme -- and `0.95` is exactly the kind of underived margin this
objective is about (the sibling `5.98` is already documented as a calibration,
whose derived value is `2*nu`).

**The existing 2D gate cannot see this.** `test_poiseuille_profile_r2` asserts
`R² > 0.98` on an amplitude-normalised profile, and R² is invariant to a global
amplitude scale, so a +27..+89 % amplitude error passes. Its own operating point
(nu_lu = 0.0375) is in the uncapped regime, which is why it reads green. This is
the "amplitude-level gate is not a gate that sees the defect" family already
recorded in CONTRIBUTING.md.

## Result 3: the ax shape error is ax-specific and INTERIOR-distributed

ax, f64, nu = 0.20167:

| n | AB shape L2 | SLBM shape L2 | SLBM/AB |
|---|---|---|---|
| 8 | 1.2126e-02 | 1.0200e-01 | 8.4 |
| 12 | 5.4370e-03 | 7.4052e-02 | 13.6 |
| 16 | 3.0665e-03 | 5.7695e-02 | 18.8 |

f32 vs f64 moves the SLBM shape error by <2 % relative (1.0229e-1 -> 1.0200e-1,
7.3326e-2 -> 7.4052e-2, 5.6985e-2 -> 5.7695e-2), so **precision is not the
cause**.

Trimming boundary rows at n = 16 (interior-only fit):

| trim | AB L2 | SLBM L2 | SLBM/AB |
|---|---|---|---|
| 0 | 3.0665e-03 | 5.7695e-02 | 18.8 |
| 1 | 2.3701e-03 | 4.1261e-02 | 17.4 |
| 2 | 1.8183e-03 | 2.8947e-02 | 15.9 |
| 3 | 1.3774e-03 | 1.9867e-02 | 14.4 |

Both fall together and the **ratio stays 14-19x**: the error is not a boundary
artifact of the axis or the wall rows, it is distributed through the interior.
A flat spot at the axis (u identical at r = 0.5 and 1.5 at nr = 8) is visible in
the profiles but is not where the error lives.

Dependence on relaxation, n = 16:

| nu | tau | omega = 1/max(tau,1.05) | AB L2 | SLBM L2 | SLBM/AB |
|---|---|---|---|---|---|
| 0.1835167 | 1.0506 | 0.9519 | 2.1360e-03 | 5.0250e-02 | 23.5 |
| 0.2017 | 1.1050 | 0.9050 | 3.0665e-03 | 5.7695e-02 | 18.8 |
| 0.25 | 1.2500 | 0.8000 | 5.7019e-03 | 7.8391e-02 | 13.7 |
| 0.30 | 1.4000 | 0.7143 | 8.5920e-03 | 1.0080e-01 | 11.7 |

The ratio falls as nu rises (23.5 -> 11.7), so the error has a relaxation-dependent
part as well as a geometric one -- it is not a single clean mechanism.

## Result 4 (live confirmation): the round-1 refusal works at the boundary

At nu = 0.18333 exactly, ax SLBM does **not** run at the inflated viscosity --
it raises the round-1 `ValueError` from `_check_slbm_tau_floor` (the floor is
0.183333..., so 0.18333 is genuinely below it; 0.1835167 runs). Combined with the
table above, the ax SLBM lane's *entire* usable window is nu >= 0.18333, and
across that window it is 11.7x-23.6x less accurate than AB on the simplest
axisymmetric fixture there is.

## Result 5: the mutual metric, validated before use

`--pair` runs AB and the requested stream on the same fixture and reports the
amplitude-removed difference *between them*, needing no analytic reference.  It
is validated on the 2D Cartesian case, where AB and SLBM are known to have the
same shape: mutual L2 = 1.5552e-13 (n=8) and 4.6599e-13 (n=16).  So a reading of
1e-13 means "same shape" and the metric carries no false signal.  (It also
reproduces the amplitude defect independently: u_max 3.09e-04 vs 2.43e-04, i.e.
1.274x.)

## Result 6: the axis test was ATTEMPTED and is INVALID -- and why is a finding

The intended causal test was: run the ax leg with `bc[0] = wall` (annulus, no
axis, no pole) and compare the SLBM-vs-AB mutual difference against the
`bc[0] = axis` case.  Collapse would implicate the axis; survival would implicate
the radial pull.

The measured mutual difference did not collapse -- it *grew*, from 5.81e-02
(axis) to 3.00e-01 (annulus) at n=16, with Linf = 1.0000.  That is not a physics
result.  **The AB control never saw the change:**

| `bc[0]` | AB u_max | SLBM u_max |
|---|---|---|
| axis | 2.4866e-04 | 2.6950e-04 |
| wall (annulus) | **2.4866e-04** | 7.1869e-05 |
| symmetric | **2.4866e-04** | 2.6950e-04 |

AB's profile is **bit-identical for all three values** (`--show` at n=8 prints
2.507770e-04, 2.429363e-04, ... at every row in both the axis and the wall case).
So the annulus leg compared *SLBM on an annulus* against *AB on the axis* -- two
different problems -- and the 3.00e-01 is that mismatch, not SLBM error.

**Finding: `s.bc[0]` is silently ignored by the ax AB path, while the ax SLBM
path honours it.**  The two formats disagree about whether that field is live.
This is the "silently ignored setting" class the objective targets, and it also
means the repo's own fixtures (which set `bc = [axis, wall, periodic, periodic]`)
get their axis behaviour from the geometry/construction, not from that
assignment.

Ruled out while checking (all measured or read, not assumed):

* `BC_FLOW.axis` and `BC_FLOW.wall` are **not** aliases -- axis = 7, wall = 3,
  `axis is wall` is False, so this is not an IntEnum alias collapsing two
  branches;
* `set_strict_flow()` does **not** touch `self.bc` (`_io.py:602-632`), so the
  assignment is not being overwritten there;
* `set_axis_bc()` **is** the live knob for that face, measured: `set_axis_bc("bb")`
  changes the profile (max |diff| = 2.461e-07; u_max 2.507769e-04 ->
  2.505308e-04) while `bc[0] = wall` leaves it bit-identical.  So on ax, face 0
  is structurally the axis and its treatment is selected by `set_axis_bc()`;
  `s.bc[0]` simply has no effect on the AB path.  The defect is therefore not
  "wrong geometry" but a **silently ignored configuration field**, and the
  tenet-aligned fix is a loud refusal (or a loud validation) rather than a
  docstring, matching how this branch already treats the other silent settings.

Consequence for this study: **the axis-vs-pull question is still open.**  What
Result 6 establishes is that the intended test cannot be run until a route that
AB actually honours is found (or the ignore is fixed), so the next step is:
first prove `bc[0]` takes effect on AB, then repeat the annulus comparison.

## Result 7: the module documents a cylindrical radial weight and implements none

`src/LBM/LBM_ax/_slbm.py` states its own reconstruction as

```
rho_new = SUM [ (1-omega)*(r_nb/r_local)*f^eq(rho_nb,u_nb) + omega*f^eq(rho_local,u_local) ]
```

(module docstring, and again in the class docstring: *"r-ratio applied to account
for cylindrical cross-section change during streaming"*), but the implemented
update is the **Cartesian** one:

```python
eff_rho = (1.0 - omega) * rho_nb + omega * rho_local     # BGK kernel, line 132
                                                          # MRT kernel, line 355
```

Verified by AST over the module (stronger than grep: comments and docstrings are
invisible to it): **zero** executable identifiers matching
`ratio` / `r_nb` / `r_local` / `r_field` / `r_lu`, while the docstrings mention
`r_nb` and `r_local`.  So the ax SLBM update is documented as axisymmetric and
implemented as Cartesian -- consistent with the measured signature (Result 3:
an interior-distributed shape error converging at order ~0.85, i.e. a *scheme*
error, not a boundary or precision artefact).

## Result 8: the documented formula is NOT a drop-in fix (measured)

If the omission were the whole defect, knocking the docstring's own factor in
should collapse the deficit.  It does not -- it breaks the scheme.  The exact
patch applied to the **BGK** kernel (byte-exact, restored afterwards; the MRT
kernel has its own byte-identical `eff_rho` line and was left alone):

```diff
-                eff_rho = (1.0 - omega) * rho_nb + omega * rho_local
-                f_total = invar * eff_rho
+                r_ratio = 1.0
+                if 0 <= ni < lbm.nr:
+                    r_ratio = (ni + 0.5) / (i + 0.5)
+                eff_rho = ((1.0 - omega) * r_ratio * rho_nb
+                           + omega * rho_local)
+                f_total = invar * eff_rho
```

(The `f_total` line is the anchor that keeps the match kernel-unique; the ratio
falls back to 1.0 where the neighbour is out of range and `rho_nb` falls back to
`rho_local`.)  Measured:

| n | baseline shapeL2 | knock-in shapeL2 | knock-in fit amplitude |
|---|---|---|---|
| 8 | 1.0200e-01 | **NaN** | NaN |
| 12 | 7.4052e-02 | 6.3207e+01 | 655.76 |
| 16 | 5.7695e-02 | 1.3713e+01 | 112.85 |

The file was restored and `sha256` compared (e00c9d86ec35dbfd before and after,
`RESTORED byte-identical: True`); the working tree is clean.

So the negative result is real and useful: the docstring's formula is **not** a
valid drop-in -- either the stated form is wrong, or the weight has to be applied
consistently across the whole update (the local term, the momentum sum, and the
boundary rows), which is precisely the derivation that is registered as open.
It rules out the cheapest hypothesis rather than confirming it.

## Result 9: the independent viscosity measurement is IMPOSSIBLE on ax (design refuted)

Before committing to a derivation, I tried to answer the cheaper question -- *is
the SLBM relaxation itself right, or is only the geometry missing?* -- by
measuring an effective viscosity that does not depend on the (wrong) Poiseuille
shape: a radially uniform axial mode `u_z = u0*sin(k z)` should decay as
`exp(-nu_eff k^2 t)`.

**The design fails, and the refutation is the result.** That mode is not
divergence-free (`du_z/dz != 0`), so it is a standing **acoustic** mode.
Measured on the AB control (`--every 1`, 120 steps, nz = 32): the sign changes
fall at steps 13 and 41, i.e. a half-period of **28.0 steps**, against the
predicted acoustic half-period `Lz/(2*cs) = 32/(2*0.57735) = 27.7`.  The first,
wrong reading (sign-flipping amplitudes decaying ~10x faster than `nu*k^2`) was
therefore acoustics, not viscosity, and its fitted slope must not be quoted as
one.

Two things this establishes:

1. **The instrument's fault was mine, and the cause is now measured rather than
   guessed.**  A self-check added to the instrument (`--decay` reports the
   initial-condition mismatch before stepping) showed the IC does take
   (mismatch 0.0), which ruled out the IC and left the mode type.
2. **No repair is available on ax.**  A viscometric decay needs a *transverse*,
   divergence-free mode; on ax the only transverse direction is azimuthal, which
   the nonswirling strict construction does not represent.  The remaining
   divergence-free shear is the **radial** one -- exactly the configuration the
   missing cylindrical weight governs.  So `nu_eff` is **not separable from the
   geometry** on ax by this route.

Consequence: the "is the relaxation or the geometry at fault?" question cannot
be settled on ax directly.  It is already settled by the **2D Cartesian
control** (Result 1): there the shared scheme is shape-exact (1e-13) and its
amplitude is right to 0.33 % while the pull is uncapped.  So the relaxation is
sound and the defect is the missing cylindrical geometry of Result 7 -- which is
exactly the derivation that remains open.

## Result 10: the ax SLBM blocker is ARCHITECTURAL, not a missing edit

Following Result 7 (the module documents a cylindrical r-ratio it does not
implement) and Result 8 (knocking that formula in diverges), the r-ratio's
provenance settles the question.  The repository's own record, in
`_io.set_strict_flow`'s docstring:

```
_io.py:749  the legacy volumetric G=r*f form was removed
_io.py:750  (r-ratio destroys mass: C_j != 0, -7.5 % inlet-to-outlet flux decay)
_io.py:767  raise ValueError("Guo2009 transformed g_hat requires stored
            distributions; SLBM is not yet supported")
```

So:

1. the **r-ratio is the retired volumetric form**, removed in-repo for destroying
   mass (-7.5 % flux decay);
2. the SLBM docstring documents exactly that retired scheme -- which is why
   knocking it in diverged (Result 8), and it must not be re-implemented;
3. the surviving correct formulation is the **strict transformed** family, and
   `set_strict_flow` **refuses SLBM by construction** because the transformed
   variables require stored distributions -- which a distribution-free scheme
   does not have.

Therefore ax SLBM+BGK cannot be "developed and verified" by wiring: it needs a
*new* distribution-free axisymmetric formulation (a research item, e.g. an
axisymmetric source term of the Halliday/Rong family applied to the
reconstructed equilibrium), or the lane should be retired.  That is a scope
decision, not an implementation gap, and it is why this branch has stopped
trying to un-park the SLBM legs.

The lane's measured status stands unchanged: finite, 8.4x-18.8x less accurate
than AB, and marked by
`tests/axisym/strict/test_guo2009_slbm_accuracy_gate.py` (strict xfail).

## Consequence

The registered hypothesis is **refined, not confirmed**: the 2D scheme's shape
is exact, so "the pull weight lacks a cylindrical derivation" is not what
corrupts the ax shape. What is established:

* the corruption is **ax-only** (2D is shape-exact at 1e-13);
* it is **interior-distributed** (trimming does not collapse it);
* it has **both a geometric and a relaxation-dependent part** (ratio 23.6 -> 11.7
  across the allowed nu window);
* it is **not precision** (<2 % f32->f64).

So the next step is a targeted study of the ax radial reconstruction -- not a
global re-derivation of the SLBM pull, and not un-parking the SLBM test legs.
Results 7 and 8 sharpen that: the reconstruction **documents a cylindrical
radial weight it does not implement** (AST-verified), and the documented form is
**not** a drop-in fix (measured divergence).  So the lane needs the weight
*derived* and applied consistently, not copied from its own docstring.
The axis-vs-pull split also remains **unresolved** (Result 6), and must be
settled with a control that AB actually honours before either candidate is
blamed -- noting Result 7 makes the "pull weight" framing look secondary to the
missing geometry itself.

## Registered (not chased)

**1. `s.bc[0]` is ignored by ax AB.**  Measured in Result 6: three different
values (axis / wall / symmetric) give a bit-identical AB profile, while SLBM
responds; `set_axis_bc()` is the live knob for that face (measured there too).
Not an enum alias, and not `set_strict_flow`.  Consequence: a user who sets the
radial-inner face to a wall on the AB path gets the axis silently, and any
experiment (like this round's annulus test) that relies on that assignment is
comparing two different problems without knowing it.  **Fix candidate (not
done): refuse `bc[0] != BC_FLOW.axis` on the distribution-carrying paths at load
time, naming `set_axis_bc()` as the real knob** -- the same loud-refusal pattern
as `_io._check_slbm_tau_floor` and `_check_bgk_omega_floor`.  Note the asymmetry
this exposes: SLBM *does* read `bc[0]`, so today the same field means different
things in different formats.

  Independent corroboration found while measuring the blast radius: **zero of
  the 192 ax configs** declare a non-axis left face (182 `symmetric`, which
  `set_BC` maps to `axis`, and 10 `axis`), so no shipped config is affected --
  but `tests/axisym/test_ax_format_hygiene.py:222` reads

  ```python
  s.bc = [0, 3, 1, 2]  # axis, wall, inlet, outlet (directed!)
  ```

  where the *other three* comments match their values (3 = wall, 1 = inlet,
  2 = outlet) but index 0 is `BC_FLOW.periodic` (0), not `axis` (7).  So a test's
  stated intent already disagrees with the value it stores, and it survives only
  because face 0 is ignored.  Left unchanged on purpose: it is the kind of thing
  the proposed refusal is *supposed* to surface, so it doubles as a ready-made
  witness that the refusal has teeth.

**2. ax AB (strict) returns NaN at nu = 0.4** (`tau = 1.7`, `omega = 0.588`,
well inside the BGK stability bound) at both n = 16 and n = 24, while nu = 0.3
is finite (shape 8.5920e-03).  Outside anything this round changed; an AB row
that diverges at moderate nu on a plain channel is worth its own investigation.

**3. `LBM_ax/_slbm.py` documents a cylindrical radial weight it does not
implement** (Result 7, AST-verified), and the documented formula is not a valid
drop-in (Result 8, measured divergence).  Not fixed: it is the research item the
objective's SLBM half actually depends on, and copying the docstring into code
would have shipped a divergent scheme.  The two docstrings that claim the
r-ratio (module and class) are left as-is on purpose rather than quietly
weakened, so the mismatch stays visible until the derivation lands.

## Reproduce

```powershell
$env:PYTHONPATH='<worktree>/src'
# Result 1 + 2 (Cartesian control, both precisions):
.venv/Scripts/python.exe scripts/experiments/slbm_lattice_control.py `
    --mode 2d --streaming SLBM --fp 64 --res 8,12,16
.venv/Scripts/python.exe scripts/experiments/slbm_lattice_control.py `
    --mode 2d --streaming AB   --fp 64 --res 8,12,16
# Result 3 (ax, interior-only fit):
.venv/Scripts/python.exe scripts/experiments/slbm_lattice_control.py `
    --mode ax --streaming SLBM --fp 64 --res 16 --trim 0,1,2,3
```
