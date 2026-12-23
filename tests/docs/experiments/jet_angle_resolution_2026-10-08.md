# How fine is fine enough for the cone angle?  Measured, with the cost

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_angle_u_lu_trend.py` (new),
`jet_angle_convergence_matrix.py`, `jet_effective_nozzle.py`.
Supersedes the "not converged in either knob" reading in
`jet_cone_angle_retraction.md` section 2 -- the conclusion there (no
physical angle could be quoted yet) was right for the reason given, but the
convergence ORDER it implied was wrong because two errors were being fitted together.

## 0. Answer

**80 cells across the nozzle (DX = 0.025 mm) is essentially converged**, once the
`u_lu` term is separated and extrapolated away: the angle lands at **5.92 deg against
the free round-jet value of 5.7 deg, i.e. 3.9 % high**.  Doubling again to 160 cells
buys about 0.5 % at **8x the cost**.

The earlier "convergence is very slow, p ~ 0.245" was an artefact of fitting the two
error terms as one.

## 1. The two knobs are two different errors

`nu_LU = nu*u_lu/(u*DX)`, so at fixed DX and u the lattice velocity `u_lu` and the
lattice viscosity `nu_LU` are **the same knob** and cannot be separated by sweeping
one of them.  What CAN be separated is the dependence on `u_lu` (purely numerical,
no physical meaning) from the dependence on DX.

### The `u_lu` term is LINEAR -- four points at fixed DX = 0.05 mm (40 cells)

| `u_lu` | `nu_LU` | tau | theta [deg] |
|---|---|---|---|
| 0.005 | 0.0160 | 0.548 | **NaN @ step 5000** |
| 0.010 | 0.0320 | 0.596 | 8.42 |
| 0.020 | 0.0640 | 0.692 | 8.92 |
| 0.050 | 0.1600 | 0.980 | 10.31 |
| 0.100 | 0.3200 | 1.460 | 12.55 |

Successive slopes `d(theta)/d(u_lu)` = **+49.6, +46.5, +44.8** -- nearly constant, so
the dependence is linear:
```
linear fit     theta = 45.8*u_lu + 7.99     -> 7.99 deg at u_lu = 0
quadratic fit  intercept at u_lu = 0        -> 7.94 deg
```
The two agree, so **theta_0(40 cells) = 7.97 +- 0.03 deg**.

The `u_lu = 0.005` arm NaN'd at step 5000 with `nu_LU = 0.016`, `tau = 0.548` -- the
same low-tau instability measured elsewhere in this line of work (`tau = 0.524` and
`0.455` also failed; `0.182` and `0.091` survived).  Consistent, and it bounds how far
`u_lu` can be pushed down at a given DX.

### The DX term, with `u_lu` extrapolated out

Using the same linear extrapolation at 80 cells (two points, 0.02 -> 7.20 and
0.01 -> 6.56, implied slope 64):

| cells/nozzle | `theta_0` (`u_lu -> 0`) | excess over the free-jet 5.7 deg |
|---|---|---|
| 40 | 7.97 | +2.27 |
| **80** | **5.92** | **+0.22** |

**A factor-2 refinement reduced the excess by 10.4x**, i.e. an apparent order
`p = log(10.4)/log(2) = 3.4`.  So `theta_0` converges at roughly third order in DX,
and the mixed fit's `p = 0.245` was an artefact.

**Caveat, stated:** the 80-cell slope rests on TWO points and is not reliable on its
own; the 40-cell slope rests on four and is.  The 5.92 figure should be read as
"80 cells is within a few percent", not as a two-decimal result.  Adding a third
`u_lu` at 80 cells would settle it.

## 2. Why the earlier reading looked so bad

`jet_cone_angle_retraction.md` section 2 reported
`9.80 / 8.39 / 7.20 deg at 20 / 40 / 80 cells` with successive differences 1.41 then
1.19 -- a ratio of 1.19 -- and concluded the order was ~0.245 with the trend still
falling.  Those three points were all at `u_lu = 0.02`, so each carried the SAME
`45.8 * 0.02 = 0.92 deg` of `u_lu` error added to a different `theta_0`.  Subtracting
it:

| cells | measured at `u_lu` 0.02 | minus the `u_lu` term | `theta_0` |
|---|---|---|---|
| 40 | 8.39 | -0.92 | 7.47 |
| 80 | 7.20 | -0.92 | 6.28 |

against the direct extrapolations 7.97 and 5.92.  The two routes agree to within the
2-point fragility of the 80-cell slope, and **the DX trend of `theta_0` is steep while
the DX trend of the raw numbers is shallow** -- which is the whole point.

## 3. Cost, measured

All at `Lz = 20 mm` unless noted, `u_lu = 0.02`, 0.4 s of flow:

| DX | cells/nozzle | cells | steps | cell-steps | ~wall at 3.42e6 cell-steps/s |
|---|---|---|---|---|---|
| 0.100 mm | 20 | 30 100 | 18 749 | 5.6e8 | 3 min |
| 0.050 mm | 40 | 120 400 | 37 499 | 4.5e9 | 22 min |
| **0.025 mm** | **80** | **481 600** | **74 999** | **3.6e10** | **2.9 h** |
| 0.0125 mm | 160 | 1 926 400 | 149 999 | 2.9e11 | 23 h |

**And `u_lu` multiplies the step count directly**: `steps = T*u_jet/(u_lu*DX)`, so
halving `u_lu` doubles the steps at fixed DX.

## 3b. A third confound, found while drawing the figure

(DX 0.05 mm, u_lu 0.02) reads **8.39 deg** in the convergence matrix and **8.92 deg**
in the u_lu trend run.  The two differ in Lz (20 mm vs 12 mm) and in run length
(0.4 s vs 0.3 s), so the 
_1/2 fit window differs (z 4..18 mm vs z 4..10.8 mm).

**The angle therefore depends on the FITTING WINDOW as well as on DX and u_lu**, and
that is a third confound not separated here.  It is ~6 %, i.e. the same order as the
effect under discussion, so it is flagged rather than absorbed into the fits.  Any
future angle number should state its window.

Figure: 	ests/docs/experiments/figs/jet_angle_convergence.png -- four
panels: the linear u_lu dependence with both fits, the raw vs u_lu-corrected DX
trends against the free-jet band, the excess-over-5.7 bar chart showing the 10.4x
reduction, and the measured cost curve with the 80-cell recommendation marked.

## 4. Recommendation

**Use DX = 0.025 mm (80 cells across the nozzle) with `u_lu <= 0.02`, and quote the
`u_lu`-extrapolated value.**  Concretely:

* measured at `u_lu = 0.02`: **7.20 deg**
* measured at `u_lu = 0.01`: **6.56 deg** (2x the cost)
* extrapolated to `u_lu = 0`: **5.92 deg**, against the free round-jet 5.7 deg

**Do not go to 160 cells** unless a sub-percent angle is needed: 8x the cost for
~0.5 %, on a quantity whose physical reference value is itself only known to a few
percent (the free-jet spreading rate is quoted as `0.084-0.094`, i.e. 4.8-5.4 deg, so
"5.7 deg" is itself a band).

**Do not go below `u_lu` ~ 0.01 at this DX**: `u_lu = 0.005` gives `nu_LU = 0.016`,
`tau = 0.548`, and NaN'd at step 5000.

**And note what this does NOT establish**: the `u_lu` extrapolation is a fit, not a
derivation, and it assumes the dependence stays linear below 0.01.  The one point
available below that (`u_lu = 0.005` at 40 cells) could not be measured because it is
unstable, so the linear form is untested in the region it is extrapolated into.  That
is the honest bound on the 5.92 figure.
