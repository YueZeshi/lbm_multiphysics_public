# ax AB (strict): an upper-nu instability at the axis —

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Instrument: `scripts/experiments/ax_ab_highnu_divergence.py`.

This is a **production-lane** finding (AB+BGK, the only verified ax flow format),
not a research-path one.  It was first noticed as a footnote in
`slbm_lattice_control.md` ("Registered anomaly: ax AB NaN at
nu = 0.4") and is localized here.

## 1. What happens

On the shared Poiseuille fixture (axis at i=0, halfway wall at R = n*dx,
z-periodic, body force a = 2e-4/n^2), ax strict AB:

| nu | force | finite | first bad step | state one step earlier |
|---|---|---|---|---|
| 0.300 | on / off | yes | - | - |
| 0.350 | on / off | yes | - | - |
| 0.375 | on / off | yes | - | - |
| 0.400 | on | **no** | 481 | max\|u\| 2.793e-01, rho up to 2.6e149 |
| 0.400 | **off** | **no** | 477 | max\|u\| 2.615e-01, rho up to 8.9e33 |
| 0.450 | on / **off** | **no** | 157 / 157 | - / max\|u\| 8.8e-13 |

nu = 0.375 was held for **20000 steps** without diverging (n = 8, 16 and 24);
nu = 0.400 diverges at all three.  So the onset is between 0.375 and 0.400, i.e.
tau between 1.625 and 1.700 -- and it gets **earlier as nu rises** (157 steps at
nu = 0.45 against ~478 at 0.40), which is backwards from the usual intuition that
more viscosity means more damping.

**It is not the forcing.**  With `ext_f = 0` and the velocity at 8.8e-13 (no flow
at all) rho still runs to 1e33-1e150.  It is a spontaneous (round-off-seeded)
instability of the scheme.

## 2. It is a z-uniform, axis-centred radial mode

The blow-up step is **bit-identical** across configurations that change the axial
problem:

| zbc | nz | first bad (force off) |
|---|---|---|
| periodic | 8 | 477 |
| wall | 8 | 477 |
| periodic | 32 | 477 |

and the reported state before the blow-up is identical to the printed digits in
all three.  So the mode carries **no z-structure** and does not care about the
axial boundary.  Combined with the growth rate being the same at n = 8, 16 and 24
(475-481), the instability is a **radial, axis-localized mode whose rate is set
by nu alone**.

Its radial shape (nu = 0.4, n = 16, force off, j = 0 column):

```
step 440  rho[:,0] = [1.1019119486 0.994715367 0.9972557178 0.9983065161 ...]
step 460  rho[:,0] = [3.6588651653 0.8636989159 0.9226463357 0.9516717554 ...]
step 440  u_r[:,0] = [-1.2946353782e-01 -4.6645796065e-03 -2.2636580089e-03 ...]
step 460  u_r[:,0] = [-2.9999924277e-01 -1.4158984822e-01 -6.6528870336e-02 ...]
```

rho at the **axis row** goes 1.10 -> 3.66 while the interior is dragged along;
`u_r` at the axis row saturates at **-0.3000** -- i.e. the velocity limiter
(`limit_velocity_axial(u, VELOCITY_LIMIT)`, `VELOCITY_LIMIT = 0.3`,
`util/constant.py:217`) is binding while rho keeps growing.  So the runaway
protection covers velocity and not density, and the mode is only *masked* until
rho reaches its own finite-time blow-up (rho[0] 3.66 at step 460 -> 1e33 at 477).

Force-on and force-off runs agree to ~1e-9 at step 440, which is the same
statement as section 1 from the other direction.

## 3. Why this matters for the objective

The ax BGK path's documented stability envelope is the **lower** bound:
`tau > 0.5` (`TAU_MIN`, `OMEGA_BGK_NU_FLOOR` = 3.3333e-5), refused loudly since.  This measurement shows there is also an **upper** limit around
nu ~ 0.38 that nothing documents, warns about or enforces -- a user choosing a
perfectly ordinary nu = 0.4 (tau = 1.7, omega = 0.588, comfortably inside
omega < 2) gets a silent blow-up at step ~480 on a fixture as simple as a
channel.

**No bound is added here on purpose.**  `0.375 < nu* < 0.400` is a *symptom*, and
hardcoding it would be exactly the underived margin this objective exists to
remove.  What the root cause needs is the axis row's radial update: the mode is
axis-localized, z-free and rate-set-by-nu, which points at the axis-row term of
the strict transformed formulation (the same region CONTRIBUTING.md already flags for
"axis-region large-number cancellation amplification").  Registered,
not fixed.

## 5. It is SHARED between AB and AA (not an AB defect)

The lattice-control instrument now covers all three ax streams (`--streaming
AB|AA|SLBM`, with `single_buffer_aa` wired for AA).  On the same fixture, n = 16,
f64, 4000 steps:

| nu | AB | AA | SLBM |
|---|---|---|---|
| 0.375 | 1.30893e-04, amp 1.008022, L2 1.3237e-02 | **identical to all printed digits** | finite (amp 2.574284) |
| 0.400 | **NaN** | **NaN** | finite |
| 0.450 | **NaN** | **NaN** | finite |

AB and AA agree **bit-for-bit** at 0.375 and fail together at 0.400 and 0.450,
while SLBM -- whose reconstruction is a different (Cartesian) update -- stays
finite.  So the instability lives in the **shared strict axisymmetric
machinery** that both distribution-carrying formats use, not in AB's streaming
and not in SLBM's.  That removes the streaming layer from the suspect list and
leaves the common radial/axis treatment, which is where the next round should
look.

(The first attempt to ask this question printed "<<raised>>" for AA: the
instrument's `--streaming` only accepted AB/SLBM, so argparse rejected it.  That
was an instrument gap, not a physics result -- recorded because a silently
mislabelled error is exactly the failure mode this branch keeps catching.)

## 6. ROOT CAUSE: the explicit u_r feedback inside `at_r` (knock-out proof)

`_flow.py::_source` builds the radial acceleration of the transformed source as

```python
sf   = tau_paper + 0.5                       # == 1/omega
at_r = acceleration[0] + (1.0/3.0)/r_lu * (1.0 - 2.0*sf*u[0]/r_lu)
```

i.e. `at_r = a_r + (1/3)/r - (2/(3*omega)) * u_r / r^2`.  The last term is an
**explicit feedback in u_r** whose coefficient `2/(3*omega)` grows as omega falls
(i.e. as nu rises) and whose `1/r^2` makes it strongest at the axis row
(r_lu = 0.5 -> 4x) and decaying inward -- exactly the measured mode shape.

Byte-exact, self-restoring knock-out of that factor (both textually identical
copies, the BGK `_source` and the MRT `_mrt_source_moments`):

```diff
-        at_r = acceleration[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u[0] / r_lu)
+        at_r = acceleration[0] + (1.0 / 3.0) / r_lu
```

| nu | baseline | term removed |
|---|---|---|
| 0.375 | finite | finite |
| 0.400 | **DIVERGES (481 on / 477 off)** | **finite** |
| 0.450 | **DIVERGES (157 both)** | **finite** |

The file was restored and `sha256` compared (3507de96e1e40fc0 before and after,
`RESTORED byte-identical: True`).  So the term is the destabiliser, established
by knock-out rather than by reading.

## 7. Provenance, and why the term is NOT simply deleted

`git log -S` puts the factor in **`528ec9b6` — "fix(axisym): align porous Guo
source with Rong 2010"**; `7a8d679e` only rescaled `r` to `r_lu` (lattice units).
So it is a **derived term from the cited axisymmetric source**, not an arbitrary
addition, and deleting it would trade a stability bug for a fidelity bug.

It is also **inert on this fixture**: removing it leaves the validated readings
**bit-identical** at nu = 0.20167 and nu = 0.375 (2.48657e-04 / 1.005483 /
3.0665e-03 and 1.30893e-04 / 1.008022 / 1.3237e-02, all printed digits).  That is
not evidence of harmlessness in general -- it is because a z-driven channel has
`u_r ~ 0`, so a term proportional to `u_r` cannot act.  A fixture with genuine
radial flow (the sphere/duct configs) is where it would be load-bearing, and that
has **not** been tested.

So the honest statement is: **the upper-nu limit is an explicit-scheme stability
limit introduced by the Rong2010 source's radial correction, not by the
streaming.**  The right fix is therefore not to delete the term but to either
treat its feedback implicitly, or to **derive** the stability condition from its
coefficient `2/(3*omega)` against the BGK damping -- which is what makes this a
tenet-shaped problem: the limit is *derivable*, so it should not be hardcoded.
That derivation is the next step, and no bound is added here.

## 8. The threshold, bisected (the target for the derivation)

Force off, n = 16, **20000** steps:

| nu | result | first bad step |
|---|---|---|
| 0.375 | finite | - |
| 0.380 | finite | - |
| 0.385 | **diverges** | 4623 |
| 0.390 | **diverges** | 1085 |
| 0.395 | **diverges** | 652 |
| 0.400 | **diverges** | 477 |

So `nu* in (0.380, 0.385)`, and the divergence step falls smoothly (4623 -> 1085 ->
652 -> 477) as nu rises, i.e. the growth rate passes continuously through zero --
a marginal-stability crossing rather than a switch.  In relaxation terms:

```
nu* ~ 0.3825   ->   omega* = 1/(3 nu* + 0.5) ~ 0.6070
                     (1 - omega*) ~ 0.3930,   2/(3 omega*) ~ 1.098
```

Those numbers are recorded as the **target** for the derivation, not as a
criterion: none of them is obviously a closed form, and inventing one by fitting
would be the underived margin this objective exists to remove.  The next round
should derive the marginal condition from the coupled update (the explicit
feedback `2/(3 omega) * u_r / r^2` against the BGK damping of that mode) and only
then decide whether to treat it implicitly or to refuse above it.

## 9. The term IS load-bearing for radial flow (so deletion is not the fix)

Section 7 could only say the term is *inert on this fixture* (u_r ~ 0).  The probe
now seeds a genuine radial flow -- `u_r(r) = U0*sin(pi*i/(n-1))`, zero at both
radial ends, U0 = 1e-3, nu = 0.2, n = 16, 200 steps -- so a term proportional to
u_r has something to act on:

| | max abs(u_r) at step 200 | rho range |
|---|---|---|
| **with** the Rong2010 term | 7.14e-06 | 0.999976-1.000010 |
| **without** it | **1.72e-05** (2.4x larger) | 0.999956-1.000020 |

A factor 2.4 in the radial velocity and a 2x larger density variation.  So the
term materially shapes radial flow and **cannot simply be deleted** -- deleting it
would remove the high-nu instability (section 6) at the cost of changing every
radial-flow result by a comparable amount.  Combined with its provenance
(`528ec9b6`, Rong 2010), the fix must be to treat the feedback implicitly or to
**derive** the marginal condition from its coefficient, not to drop it.

(Note the two measurements are not in tension: the term is inert when u_r == 0
and material when u_r != 0, which is exactly what a term proportional to u_r
predicts.  The seeded test is a transient, not an eigenmode, so it establishes
"load-bearing", not the sign of the feedback -- that is the derivation's job.)

## 10. Linear rates: the mode is UNDAMPED and the term supplies all the gain

**This section corrects section 8.**  The probe now fits the mode's linear rate
(`--track`: `max|u_r|` over the interior, fitted over the exponential window
1e-12 .. 1e-4), which replaces the step-count trend with the actual eigenvalue.
Force off, n = 16, 3000 steps:

| nu | lambda WITH term | lambda WITHOUT term | gain = difference |
|---|---|---|---|
| 0.200 | +3.785e-06 | -7.739e-07 | +4.56e-06 |
| 0.300 | +7.686e-06 | -1.302e-06 | +8.99e-06 |
| 0.350 | +1.766e-05 | -1.605e-06 | +1.93e-05 |
| 0.375 | +6.086e-05 | -1.765e-06 | +6.26e-05 |
| 0.385 | +3.249e-03 | -1.829e-06 | +3.25e-03 |
| 0.390 | +1.543e-02 | -1.860e-06 | +1.54e-02 |
| 0.400 | +3.805e-02 | -1.924e-06 | +3.81e-02 |
| 0.420 | +7.848e-02 | -2.049e-06 | +7.85e-02 |
| 0.450 | +1.306e-01 | -2.240e-06 | +1.31e-01 |

Two facts, and one correction:

1. **The scheme's own axis mode is marginally stable -- essentially UNDAMPED.**
   With the Rong2010 term removed, `lambda` is only -0.8e-6 .. -2.2e-6 per step,
   i.e. over 3000 steps the amplitude changes by ~0.2-0.7 %.  So the term does
   not have to "overcome" any real damping; it acts on a neutral mode.

2. **The term's gain is POSITIVE AT EVERY nu, including nu = 0.2** (+4.6e-06).
   It grows by about four orders of magnitude across the range, with a sharp
   change of regime between nu = 0.375 (+6.3e-05) and 0.385 (+3.2e-03).

3. **CORRECTION to section 8.**  I described nu* in (0.380, 0.385) as "a
   marginal-stability crossing rather than a switch", inferred from the
   divergence-step trend.  That inference was wrong: the gain never changes
   sign, so there is **no marginal-stability crossing at nu ~ 0.38**.  What the
   step-count trend measures is the **practical** blow-up threshold -- the nu at
   which a positive gain of order 1e-3/step drives round-off to overflow within
   a run of a few thousand steps.  The 20000-step survival at nu = 0.375 is
   consistent: gain 6.3e-05 grows round-off by only e^1.26 ~ 3.5x in that time.
   The *true* boundary, if one exists, is where the gain reaches zero, which is
   at or below nu = 0.2 and was not reached by these measurements.

So the derivation target is now sharper and different from what section 8 said:
**why is the strict scheme's axis mode undamped at all, and what is the
Rong2010 term's gain as a function of nu?**  The measured gain table above is the
data any such derivation must reproduce; no closed form is proposed here, since
fitting one to nine points is exactly the underived margin this objective
removes.

## 11. The mode identified -- and the rest state is NOT a fixed point

**Which mode is it?**  At matched amplitude (`--dump-amp 1e-6`, i.e. all runs
compared in the linear regime, force off, n = 16) the normalized `u_r` shape is
almost ν-independent across the fast branch:

| ν | max abs diff vs ν=0.385 |
|---|---|
| 0.390 | 1.31e-03 |
| 0.400 | 4.13e-03 |
| 0.420 | 1.02e-02 |
| 0.450 | 1.95e-02 |

with the peak always at the **axis row** (i=0) and `u_r[0] < 0`.  So the fast
branch is **one** mode, not a mixture -- which is what makes its gain table
(section 10) a meaningful eigenvalue curve.  (The slow branch, ν <= 0.375, cannot
be brought to a matched amplitude in feasible time at its ~1e-6/step gain, so its
identity is untested; the 50x jump in gain between ν = 0.375 and 0.385 over
Δν = 0.01 leaves a mode switch possible there.)

**The rest state is not a fixed point.**  With the Rong2010 term REMOVED the
tracked amplitude does not decay to round-off -- it is **stationary at ~1e-10**.
One step from a uniform rest state (ρ = 1, u = 0, no force) already gives

```
nu=0.2  u_r[:,0] = [-1.075e-10, +1.328e-10, 8.362e-11, 6.102e-11, ...]
nu=0.4  u_r[:,0] = [-3.788e-10, +5.382e-10, 3.526e-10, 2.622e-10, ...]
```

Three things follow, and they are why this matters:

1. that level is **100x `EPS`** (`EPS` = 1e-12) and ~6 orders above f64
   round-off (1e-16), so it is **not numerical noise**: a uniform rest state is
   not a fixed point of the ax strict scheme to that level;
2. it **scales like ν²** -- 1.33e-10 at ν = 0.2 against 5.38e-10 at ν = 0.4, a
   ratio of 4.05 for a 2x change in ν;
3. with the term present this residual is what gets **amplified** at the gain
   G(ν) of section 10, which is why a run started at rest blows up above
   ν ~ 0.38 rather than staying at rest.

So the derivation target is now two questions, not one:

* **why does a uniform rest state produce `u_r ~ 1e-10 * (ν/0.4)²` at the axis?**
  (the candidate sites are the seed pair `+1/(6 r_lu)` / its inverse in
  `_macro_local`, whose algebraic cancellation is exact but may be
  catastrophically conditioned, and the source's `(1/3)/r_lu` radial term, which
  is non-zero at rest); and
* **what is the Rong2010 term's gain as a function of ν?**

Neither is answered here.  The practical consequence is registered rather than
fixed: any ax strict run that starts at rest carries a small radial perturbation,
harmless at low ν and amplified above ν ~ 0.38.

## 12. The residual is NOT one bad term -- it is a three-way near-cancellation

Section 11 named two candidate sites for the `u_r ~ 1e-10 * (nu/0.4)^2` rest-state
residual: the source's `(1/3)/r_lu` radial term (non-zero at rest), and the seed
pair `+1/(6 r_lu)`.  Three byte-exact, self-restoring knock-outs settle it -- and
they REFUTE the "one bad term" framing:

| variant | step-1 `u_r` at the axis (nu = 0.2 / 0.4) |
|---|---|
| baseline | -1.075e-10 / -3.788e-10 |
| **A**: `at_r = acceleration[0]` (drop the source's geometric term, both sites) | **+4.263e-02 / +4.279e-02** |
| **B**: drop the forward seed `+1/(6 r_lu)` in `_macro_local` | **-0.3000000119** (both nu) |
| **A+B** together | -0.1785714 / -0.1388889 |

Readings:

1. **A makes it eight orders WORSE, not better.**  The source's geometric term is
   not the residual's cause -- it *suppresses* it.  So my prime suspect from
   section 11 is refuted.
2. **B slams the axis row into the velocity limiter** (`-0.3000000119`, i.e.
   exactly `VELOCITY_LIMIT`), which is the failure mode `_flow.py:1390` already
   documents for the BC path ("the `+1/(6 r_lu)` radial seed ... slams the corner
   into VELOCITY_LIMIT").  So the seed is load-bearing, not decorative.
3. **With both removed the answer is a clean algebraic value**:
   `u_r(axis) = -0.25 * r_lu/(r_lu + nu)` -- exactly -0.25 for both nu once the
   `r/(r+nu)` factor is divided out.  A clean number here means the *remaining*
   path is simple algebra; the 1e-10 in the baseline is what is left of a much
   larger cancellation between the seed, the source's geometric term, and the
   transformed state the initialiser writes.

Conclusion for the derivation: the rest state is maintained by a **three-way
near-cancellation**, and its 1e-10 residual (scaling as nu^2) is the leftover --
so the target is the *consistency of that cancellation chain*, not a single
offending term.  That is a larger, more architectural question than section 11
posed, and it is why no bound and no "remove this line" fix is proposed.

Also registered: the clean `-0.25` in the A+B case implies the transformed radial
velocity at the axis row is `-1/(6 * (2/3))` rather than the `-1/(6 r_lu) =
-1/3` the `_flow.py:1397` inverse map would give, i.e. the initialiser's inverse
is **not** that BC-path inverse.  Not chased; it is the natural next probe.

## 13. The third leg measured -- and it CORRECTS section 12

Instrument: `scripts/experiments/ax_strict_rest_state_probe.py`, which reads the
transformed radial velocity straight out of the strict field
(`u0r = sum_k e9[k][0]*G[k] / (r*rho)`) before and after one step, for a uniform
rest state with no force:

| i | r_lu | u0r before step | u0r after 1 step | u_r stored |
|---|---|---|---|---|
| 0 | 0.5 | **-0.333333333333** | -0.333333334839 | -1.075e-10 |
| 1 | 1.5 | -0.111111111111 | -0.111111109606 | +1.328e-10 |
| 2 | 2.5 | -0.066666666667 | -0.066666666576 | +8.362e-11 |
| 3 | 3.5 | -0.047619047619 | -0.047619047555 | +6.102e-11 |

1. **The initialiser's inverse IS exact**: `u0r = -1/(6 r_lu)` at every row
   (-1/3, -1/9, -1/15, -1/21 ...).  So it agrees with the `_flow.py:1397` inverse
   map after all.
2. **CORRECTION to section 12.**  I inferred from the clean `-0.25` of the
   (i)+(ii) knock-out that "the initialiser's inverse is NOT that BC-path
   inverse".  That inference was **wrong** -- the initialiser matches it exactly,
   and the `-0.25` was a property of the *both-removed* configuration (where the
   forward seed is gone too, so `-0.25` is not the initialiser's u0r at all).
   The lesson is the one this branch keeps relearning: a number that falls out of
   a doubly-modified configuration does not identify either single term.
3. **The forward map's cancellation is algebraically exact.**  With
   `u0r = -1/(6 r_lu)` and `a_r = 0`, the map's numerator
   `u0r + 0.5 a_r + 1/(6 r_lu)` is identically zero -- so the residual is NOT a
   cancellation defect of the inverse/forward pair.
4. **The residual comes from a nu^2 drift of the transformed state INSIDE the
   first step**: `u0r` moves by -1.506e-9 at nu = 0.2 and -6.818e-9 at nu = 0.4,
   a ratio of 4.5 for a 2x change in nu (nu^2 would give 4.0).  The forward map
   then converts that drift into the observed `u_r ~ 1e-10`.

So the derivation target is now a single, sharp question: **what in one step
injects a radial-momentum drift into the transformed state that scales as nu^2?**
The candidates are the collision's equilibrium and the source term -- and both can
be knocked out the same way (i) and (ii) were, which is the next probe.

## 14. The chain closes: the seed and the source are a MATCHED PAIR

Section 13 left the initialiser's `u0r = -1/(6 r_lu)` unexplained -- it looked
like an explicit seed inverse.  Running the same probe with the source zeroed
(knock-out A) shows otherwise:

| i | u0r before step, source PRESENT | u0r before step, source ZEROED |
|---|---|---|
| 0 | -0.333333333333 | **0.000000000000** |
| 1 | -0.111111111111 | **0.000000000000** |
| 2 | -0.066666666667 | **0.000000000000** |

So the initialiser's base stamp is a pure rest equilibrium (`_core.py:1192`:
`G_comp[i,j][k] = r * w9[k] * rho_i`, which gives `u0r = 0`), and the
`-1/(6 r_lu)` is **produced by the source's geometric term being stamped into the
initial state**.  The arithmetic checks out and pins the weight:

* a FULL-weight stamp of `at_r = (1/3)/r_lu` would give
  `delta u0r = +(1/3)/r_lu` (since `sum_k w9 e_r^2 = 1/3`, so
  `delta mr = (r rho/r_lu)(1/3)` and `delta u0r = delta mr/(r rho)`);
* the measured value is exactly `-1/(6 r_lu)` -- **half that magnitude, opposite
  sign**, i.e. the Guo half-step split.

Therefore the forward seed `+1/(6 r_lu)` in `_macro_local` and the source's
stamped `-1/(6 r_lu)` are a **matched pair by construction**, which is why a
uniform rest state is a fixed point of the ax strict scheme at all -- and why its
failure is only ~1e-10 rather than order one.

This also retires the "three-way near-cancellation" phrasing of section 12: it is
really a **two-way exact cancellation** (the source's half-step stamp against the
forward map's seed), with the initialiser merely the carrier, plus a nu^2 residual
that comes from the step's own dynamics (section 13, item 4) -- the remaining
question, and the one the next probe should attack: what in one step perturbs the
pair by an amount scaling as nu^2?

## 15. The residual is ROUNDING-driven (and the drift is linear in (1-omega))

Five nu points, one step, source present (`--fp 64`), drift = `u0r(after) -
u0r(before)` at the axis row:

| nu | drift | drift / (1-omega) |
|---|---|---|
| 0.20 | -1.506e-10 | 1.657e-09 |
| 0.25 | -3.312e-10 | 1.656e-09 |
| 0.30 | -4.731e-10 | 1.656e-09 |
| 0.35 | -5.875e-10 | 1.656e-09 |
| 0.40 | -6.818e-10 | 1.656e-09 |

**CORRECTION (again).**  Section 11 called this a `nu^2` scaling on the strength
of two points.  With five it is **exactly linear in `(1 - omega)`** -- the BGK
post-collision non-equilibrium weight -- constant to four significant figures
across the whole range.  Two points were not enough to tell `nu^2` from
`(1-omega)`, and I should not have named a law on two.

**Is the constant physical or numerical?**  Running the same probe in f32 and f64
answers it:

| nu | drift, f64 | drift, f32 |
|---|---|---|
| 0.2 | -1.506e-10 | -5.588e-09 |
| 0.4 | -6.818e-10 | **+2.235e-08** |

The drift is **format-dependent and sign-unstable** (f32 is ~37x larger and flips
sign at nu = 0.4).  So it is **rounding-driven, not a systematic discretisation
term**: the ax strict rest state has no systematic defect, and the perturbation
that seeds the instability is numerical.

**A testable prediction, and it is only half-confirmed.**  If the instability is
that rounding seed amplified at the measured gain, f32 (seed ~33x larger at
nu = 0.4) must blow up earlier.  Predicted lead `ln(33)/gain`:

| nu | f64 first bad | f32 first bad | predicted lead |
|---|---|---|---|
| 0.45 | 157 | **127** | 27 steps -> measured **30** |
| 0.40 | **477** | **never (finite for 3000 steps)** | 92 steps -> **contradicted** |

At nu = 0.45 the model works well (30 measured against 27 predicted).  At
nu = 0.4 it **fails outright**: f32 does not diverge at all, its amplitude
decaying from 2.2e-08 to 1.1e-08 over 3000 steps while f64 grows at +3.8e-02/step.
So "rounding seed x fixed gain" is **incomplete** -- the *net* rate itself is
precision-sensitive at nu = 0.4.

Registered as the open discrepancy, with the reading that fits it: section 10
showed the underlying axis mode is essentially UNDAMPED, so the scheme sits at a
marginal balance and a rounding-level change in the perturbation's *shape* can
project onto a different (stable) mode.  That is a hypothesis, not a measurement,
and it is the next thing to test -- by dumping the f32 and f64 mode SHAPES at
nu = 0.4 (the instrument already has `--dump-amp`) rather than by more arithmetic.

## 16. The instability's EXISTENCE is precision-dependent

Section 15 left an open discrepancy (f32 stable at nu = 0.4 where f64 diverges).
Three measurements resolve what it is and what it is not.

**(a) It is not a different mode.**  At matched *step* 300 (force ON, n = 16), the
normalized `u_r` shapes agree to **5.97e-04** (0.06 %) between f32 and f64, peak
at the axis row in both.  So the "rounding changes which mode is excited"
hypothesis is refuted.

**(b) It is a qualitative difference in the long-time behaviour**, force OFF:

| fp | outcome at nu = 0.4 | max abs(u_z) | max abs(u_r) |
|---|---|---|---|
| f64 | **diverges at step 477** | 2.615e-01 | 3.000e-01 (the limiter) |
| f32 | **finite** | 1.052e-08 | **3.643e-07, frozen** |

The f32 trace is flat at 3.643e-07 from step 200 to 3000 (sampled every 200), while
f64 grows exponentially at +3.805e-02/step.  So at nu = 0.4 the f64 run is
unstable and the f32 run converges to a fixed point -- the **existence** of the
instability depends on the arithmetic precision, not just its onset time.

That is consistent with section 10 (the underlying axis mode is essentially
UNDAMPED): the scheme sits at a marginal balance, and whether a given nu diverges
is decided by the precision-level perturbation.  **The practical reading is that
this is a MARGINAL NUMERICAL instability, not a robust physical one** -- which is
also why "derive a bound on nu" is the wrong shape of answer: the honest fix, if
one is wanted, is to give the axis mode some damping, not to bound nu.

**(c) Instrument defect found and fixed (mine).**  The probe's `prev` field was
printed under the label "state before (max|u|, rho)" but computed
`max|v_raw[:,:,1]|` -- the **axial** component -- while `--track` measures
`max|u_r|` (component 0).  That mislabelling is why the section-15 f32 reading
(1.052e-08) looked inconsistent with this section's trace (3.643e-07): they are
different quantities.  The probe now prints **both** components separately, so the
two can never be confused again.  The earlier numbers were not wrong, but the
comparison I drew between them was.

## 4. Reproduce

```powershell
$env:PYTHONPATH='<worktree>/src'
# onset + forcing independence
.venv/Scripts/python.exe scripts/experiments/ax_ab_highnu_divergence.py `
    --nu 0.35,0.375,0.4,0.45 --n 16 --steps 4000
# z-uniformity and axial-boundary independence
.venv/Scripts/python.exe scripts/experiments/ax_ab_highnu_divergence.py `
    --nu 0.4 --n 16 --nz 32 --zbc wall --steps 3000
# the mode's radial shape
.venv/Scripts/python.exe scripts/experiments/ax_ab_highnu_divergence.py `
    --nu 0.4 --n 16 --steps 470 --dump-at 440,460
```
