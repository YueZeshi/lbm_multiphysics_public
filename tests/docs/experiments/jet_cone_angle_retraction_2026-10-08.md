# The jet cone angle: retraction of `theta ~ 200/Re`, and what is actually converged

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_angle_vs_re.py`,
`jet_angle_convergence_matrix.py`, `jet_angle_grid_convergence.py`,
`jet_reynolds_ladder.py`, `jet_re50_fine.py`, `jet_wide_cone.py`,
`jet_wide_cone_nan.py`, `jet_development_check.py`, `jet_inlet_velocity_probe.py`.

## 0. Summary

The relation **`theta ~ 200/Re` degrees is RETRACTED**.  It was fitted over
Re = 12.5..50 from three points, each on a different nozzle resolution, and a
convergence matrix at fixed Re = 12.5 shows the angle is **not converged in either
DX or `u_lu`** and is **still falling** as both refine.  The true angle at Re = 12.5
is therefore **smaller than every number measured**, on the trend roughly 5-6 deg.

The user's request -- a 45 or 30 degree cone -- is **not achievable** at this
geometry, and that conclusion is robust: the trend points *below* 6.5 deg, more than
a factor 3 from 20 deg.

## 1. The retraction, and the mistake behind it

Three answers at one Reynolds number:

| arm | DX | cells/nozzle | `u_lu` | theta |
|---|---|---|---|---|
| earlier ladder | 0.16 mm | 12.5 | 0.02 | **14.10 deg** (NaN'd on re-run) |
| grid check | 0.05 mm | 40 | 0.02 | **8.48 deg** |
| ladder re-run | 0.05 mm | 40 | 0.10 | **11.50 deg** |

8.5 to 14.1 deg at Re = 12.5, and the two knobs that move it are the **nozzle
resolution** and the **lattice velocity**.

**The mistake, named:** the ladder set `DX = nu/u` per arm -- the *constraint limit*,
which is where the stability requirement stops binding.  That is a different question
from whether the measured angle has stopped moving, and I answered the first and
reported it as the second.  Every point in the ladder therefore sat at a different
nozzle resolution and the exponent was fitted through contaminated readings.

This is the fourth error of this line of work and the first that is **methodological**
rather than dimensional.  The three before it:

* `lb.v` read as m/s when it holds lattice units (inlet read 0.00500 against a
  declared 0.001 -- the declared value was right, the label was wrong);
* a flux-ratio plot dividing a lattice velocity by a physical one (produced a
  spurious "9x acceleration"; the flux is conserved to 0.27 %);
* the angle fit in m per mm fed to `arctan` (a real 3.92 deg cone reported as 0.00,
  i.e. "no cone", three times).

## 2. The convergence matrix (Re = 12.5 fixed)

| DX [mm] | cells/nozzle | `u_lu` | `nu_LU` | tau | steps | theta [deg] |
|---|---|---|---|---|---|---|
| 0.1000 | 20 | 0.020 | 0.032 | 0.60 | 18 749 | 9.80 |
| 0.0500 | 40 | 0.020 | 0.064 | 0.69 | 37 499 | 8.39 |
| **0.0250** | **80** | **0.020** | 0.128 | 0.88 | 74 999 | **7.20** |
| **0.0250** | **80** | **0.010** | 0.064 | 0.69 | 149 999 | **6.56** |
| 0.0500 | 40 | 0.050 | 0.160 | 0.98 | 14 999 | 9.40 |
| 0.0500 | 40 | 0.100 | 0.320 | 1.46 | 7 499 | 11.28 |

Two trends, **both still moving**:

* fixed `u_lu = 0.02`, refining DX 0.10 -> 0.05 -> 0.025 mm: **9.80 -> 8.39 -> 7.20**;
* fixed DX = 0.025 mm, halving `u_lu` 0.02 -> 0.01: **7.20 -> 6.56**.

**`u_lu` is a pure numerical parameter with no physical meaning.**  A physical cone
angle cannot depend on it, so the measurement carries a systematic numerical error
that scales with it.  It is not purely `nu_LU` either: (0.05 mm, `u_lu` 0.02) and
(0.025 mm, `u_lu` 0.01) share `nu_LU = 0.064` and read 8.39 vs 6.56 deg, so **DX acts
independently of `nu_LU`**.

**Consequence:** no physical cone angle can be quoted from any measurement in this
document.  The 14.1 deg first reported is about 2.5x too high; the best current
reading (6.56 deg) is still falling.

## 3. What survives the retraction

These do not depend on the angle measurement:

* **`nu_LU <= ~0.2` is a hard ceiling.**  Measured boundary at DX 0.05 mm:
  `u_lu` 0.100 -> `nu_LU` 0.909 -> NaN at step 500; 0.050 -> 0.455 -> NaN at step 500;
  0.020 -> 0.182 -> survived 1.5 s; 0.010 -> 0.091 -> survived.  The first
  non-finite cell is `lb.v` at (r=0, z=0), the axis-inlet corner, with the velocity
  essentially **zero** beforehand (`|v|max` 1.65e-8) and `rho` on its 1e-12 floor --
  a **collapse**, not a blow-up, and the velocity clamp is not involved.
* **`DX <= 2*nu/u`**, equivalently **the nozzle carries at least Re/2 cells**.  This
  is the lattice constraint `Re*(DX/d) <= 2` rewritten; it is independent of the
  nozzle diameter and says the grid must resolve the viscous length `nu/u`.
  Confirmed by failure: at `DX/d = 0.125` (allows Re <= 16) Re 100 and 400 NaN'd at
  step 2000 because the DT forced by `u_lu <= 0.1` drives `nu_LU` to 0.008, i.e.
  tau = 0.524.
* **`steps >= 5*T*u^2/nu`** -- cost grows as `u^2/nu`.
* **`nu_LU = nu*u_lu/(u*DX)`**: resolving the nozzle and keeping `nu_LU` low pull
  against each other, because a finer DX raises `nu_LU` at fixed `u_lu`.  The
  resolution is to **lower `u_lu`**, not to coarsen DX.
* **45 and 30 deg are not reachable.**  Nothing measured came within a factor 2 of
  20 deg, and the highest reading is the dirtiest one.

## 3b. A figure in the tree that carries the retracted fit

	ests/docs/experiments/figs/jet_angle_vs_re.png plots the three ladder
points against the 	heta ~ Re^(-0.92) fit, with the fit drawn as a dashed line and
labelled.  That fit is VOID by section 1.  The file is left in place because it is
the artefact the retraction refers to, but **it must not be read as a result** -- the
three points on it each sit at a different nozzle resolution, which is the whole
problem.  Superseded by the convergence matrix in section 2, which is a table rather
than a figure precisely because a table can show that the numbers are still moving
and a plotted fit invites the opposite reading.

## 3c. DIAGNOSIS: solver discretisation, not geometry and not my bookkeeping

The question the user asked: is the angle a solver problem, or is it genuinely only
this much?  The test was stated before the numbers were read -- if the EFFECTIVE
nozzle radius is stable across DX and the effective Re is close to nominal, then the
arms really are all at Re = 12.5 and the angle trend is a discretisation error.

MEASURED (jet_effective_nozzle.py, short 6 mm domain, plate region only):

| DX [mm] | cells/nozzle | u_lu | theta | r_eff [mm] | A_eff/A_nom | Re_eff |
|---|---|---|---|---|---|---|
| 0.0250 | 80 | 0.010 | 6.56 | 0.7617 | 0.580 | 12.7 |
| 0.0250 | 80 | 0.020 | 7.20 | 0.7508 | 0.564 | 12.7 |
| 0.0500 | 40 | 0.020 | 8.39 | 0.7355 | 0.541 | 12.7 |
| 0.0500 | 40 | 0.050 | 9.40 | 0.7329 | 0.537 | 12.7 |
| 0.0500 | 40 | 0.100 | 11.28 | 0.7400 | 0.548 | 12.7 |
| 0.1000 | 20 | 0.020 | 9.80 | 0.7243 | 0.525 | 12.7 |

Re_eff is 12.7 against a nominal 12.5 for EVERY arm, and 
_eff moves only
0.724 -> 0.762 mm across a 4x resolution change.  **So the criterion is met: the
arms are all at the same effective Reynolds number and the angle's monotone decrease
with refinement is a SOLVER DISCRETISATION ERROR.**

Two things that look like defects and are not:
* **
_eff = 0.75 mm against a nominal 1 mm is a PROFILE SHAPE FACTOR, not a
  geometric deficit.**  The mask was measured directly: solid spans r 1.00..15.00 mm
  and z 1.00..3.50 mm, row 0 is NOT solid, and the hole is rows 0..19 whose ring area
  sums to exactly pi*(1 mm)^2.  A_eff = Q/u_peak is by construction the area a
  FLAT profile would need, so with u_peak/u_mean = 1.82 it must come out below the
  true area.  The name was wrong; the number is right.
* **Re_eff = 1.36..5.69 in the first run was a UNIT ERROR of mine**, the sixth of
  this line of work: Q is uz(lattice) * area(m^2), so u_jet_eff = Q/A_nom is a
  LATTICE velocity, and feeding it into Re = u*d/nu gave a 4.6x error that read as
  a geometry defect.  With u_phys = u_lu*DX/DT the value is 12.7 as above.

## 3d. What the answer therefore is

* **It is a solver discretisation issue**, and it is NOT a wrong geometry, a wrong
  effective Re, or a wrong flux formula.
* **But the physics is roughly right at the converged end**: the trend points at
  ~5-6 deg, and the free round-jet value is 5.7 deg.  So the scheme is not producing
  a nonsense cone; it is INFLATING the cone at coarse DX and at large u_lu, by up
  to 2.5x (14.1 vs ~5.6 deg).
* The numerical error responds to TWO independent numerical knobs (DX and u_lu)
  and to neither of the physical ones, which is why no physical angle can be quoted
  until both are refined together.

## 4. Registered as UNFINISHED

* **A trustworthy cone angle.**  It needs simultaneous convergence in DX and `u_lu`.
  On the present trend the finest arm here (DX 0.025 mm, 480k cells) is not enough,
  so the next step is a proper refinement study, not more angle reporting.
  Until then the honest statement is a bound: **theta <= ~6.5 deg at Re = 12.5**,
  decreasing with refinement.
* **The source of the numerical error.**  It scales with `u_lu` and acts
  independently of `nu_LU`.  Not located.  Candidates not yet separated: the
  half-width definition `r_1/2` read off a discrete profile; the first-order
  open-face scalar closure (irrelevant here -- these are flow-only runs); the
  velocity clamp; and the `concrete` plate's bounce-back near the orifice lip.
* **A physical reading of the saturation.**  ~5.7 deg is the free round-jet value, so
  a 1 mm orifice in a 15 mm tube producing ~5-6 deg would mean confinement changes it
  little.  That is a plausible reading of the trend and it is **not established**.

## 5. Cost, for whoever picks this up

Per-arm costs measured here, at `u_lu = 0.02`, Lz = 20 mm, 0.4 s of flow:

| DX | cells/nozzle | cells | steps | cell-steps | ~wall at 3.42e6 cell-steps/s |
|---|---|---|---|---|---|
| 0.100 mm | 20 | 30 100 | 18 749 | 5.6e8 | 3 min |
| 0.050 mm | 40 | 120 400 | 37 499 | 4.5e9 | 22 min |
| 0.025 mm | 80 | 481 600 | 74 999 | 3.6e10 | 2.9 h |
| 0.0125 mm | 160 | 1 926 400 | 149 999 | 2.9e11 | 23 h |

A refinement study that halves DX twice more is therefore a ~26 h proposition, which
is why it is registered rather than started.
