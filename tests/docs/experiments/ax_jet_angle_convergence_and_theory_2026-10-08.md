# Can the ax jet's cone angle converge, is the scheme at fault, and what is the right theory to compare against?

Date:.  Branch `develop`.
Instruments: `scripts/experiments/ax_jet_angle_window.py` (window/local-slope study, no solver),
`ax_jet_regime_check.py` (similarity shape, momentum budget, and the laminar similarity
prediction).  Data: `_tmp/jetflow/field_{40c,80c,40c_rt45}.npz` from `jet_current_field.py`.
Continues `jet_angle_resolution.md` (which established the `u_lu` extrapolation and
estimated `theta_0 = 5.92 deg` at 80 cells against the free jet's 5.7).

## 0. Answers

1. **The fitted angle is not a sharp observable of this configuration.**  The LOCAL spreading
   slope is not a plateau: it runs `-7 deg` at the orifice, crosses zero at z = 2.9 mm (the end
   of the potential core), peaks at **9.7 deg at z = 7.2 mm** and falls back to **4.4 deg** by
   z = 11.4 mm.  Any single "cone angle" is therefore a window average, and the window moves it:
   over a table of 25 windows the 40-cell dump reads **6.6 to 9.9 deg** (excluding one degenerate
   window at 16.7 deg) -- a spread of ~33 %, i.e. larger than the excess over 5.7 deg that the
   convergence work is about.
2. **Refinement helps slowly and is the least valuable lever.**  40 -> 80 cells moves the
   window-fitted value 9.01 -> 7.52 deg (16 %, apparent order ~0.85 in the raw number; the
   repo's `u_lu`-extrapolated *excess* over 5.7 falls 10.4x, but that rests on a two-point
   slope).  By contrast: a **3x wider reservoir changes it by 0.7 %** (9.01 -> 8.95 deg), the
   **window choice by 33 %**, and the **theory reference itself is ambiguous by 4x** (below).
3. **No evidence that the scheme limits it.**  Four independent checks pass: the geometry is
   exact (the open-cell area `sum 2 pi r dr` over the bore equals `pi R^2` to the last digit, by
   the midpoint rule, at any DX), the mirror symmetry is machine-exact (f64: 0.0 on every
   observable), the profiles carry the similarity *shape* to 4-8 %, and the combined
   momentum+pressure budget closes to **2e-5 relative**.
4. **The theory gap was a regime mismatch, not an error to fix.**  The 5.7 deg value is the
   TURBULENT free-jet far-field constant.  The solution that belongs to `Re_bore = 12.5` is
   Schlichting's LAMINAR round jet, and computing it from the measured momentum flux and nu
   gives **23 to 43 deg** -- four times the measurement.  That is not a defect in either: it says
   the jet is nowhere near the similarity state (its measured centreline is 5x what the
   similarity relation allows for its own momentum flux).  **There is no universal theoretical
   cone angle for a low-Re near-field confined jet**; what can be checked is self-consistency, and
   that passes.

## 1. The observable is not well defined (measurement, not inference)

`ax_jet_angle_window.py`, 40-cell dump, local slope of r_1/2 over a +-2 mm sliding window:

| z [mm] | 0 | 1.8 | 3.0 | 4.2 | 5.4 | 6.0 | 7.2 | 8.4 | 9.6 | 10.8 | 11.4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r_1/2 [mm] | 0.975 | 0.725 | 0.725 | 0.725 | 0.875 | 0.975 | 1.175 | 1.375 | 1.575 | 1.675 | 1.725 |
| local slope [deg] | -7.1 | -2.9 | +0.6 | +4.1 | +7.6 | +9.0 | **+9.7** | +9.1 | +7.1 | +5.9 | +4.4 |

The window table (start 3..7 mm, end 7.2..12 mm) spans **6.59 .. 9.25 deg** for non-degenerate
windows at 40 cells and **5.28 .. 8.46** at 80 cells.  The number the line of work quotes (8.99 /
7.52 deg) is the window `z in [4, 0.9 Lz]`, and it is reproducible -- but the same field fitted
two millimetres differently gives several percent, and the report's flagged "third confound" is
therefore not a small correction: **it is the dominant uncertainty of the quantity.**

The axis decay says the same thing from a second, independent direction: the local exponent
`dln(u_axis)/dln(z)` peaks at **-1.86** (40 cells) / **-1.65** (80 cells) around z = 5 mm and
relaxes to -0.3 at z = 11 mm.  The laminar/turbulent far-field laws want a constant -1 there.
**The jet is never in a similarity region inside this domain.**

## 2. The confinement, tested directly

Same nozzle, same DX, same `u_lu`, same 0.35 s; only the reservoir radius changes:

| reservoir radius | cells | angle (window [4, 10.8] mm) | M(last)/M(0) | wall time |
|---|---|---|---|---|
| 15 mm (the case) | 301x240 | 9.01 deg | 1.294 | 211 s |
| **45 mm (3x)** | 900x240 | **8.95 deg** | 1.081 | ~11 min |

The angle moves 0.7 %, the *storage* term drops by 2/3 (a bigger reservoir fills more slowly) --
so the recirculation/storage is real and the **angle is insensitive to it**, which retires the
"entrainment is confined" hypothesis as the source of the excess over 5.7 deg.  The wide-tube mask
was audited separately: the plate seals `r = 1.025..44.975 mm` over z <= 3.5 mm and nothing is
solid downstream, so the case is a genuine (much less confined) jet.

## 3. The scheme, checked four ways

| check | reading | verdict |
|---|---|---|
| open-cell area of the bore vs `pi R^2` | `sum_{i=0}^{N-1} 2 pi (i+.5) dx dx = pi R^2` exactly (midpoint rule on a linear integrand) | geometry exact at any DX |
| mirror symmetry (earlier work) | f64: every observable identical; `Q/M` to 5.3e-18 | direction-blind |
| similarity shape collapse | residual 4-8 % of the peak for z >= 5.9 mm, 24-31 % inside the core | shape right downstream |
| `(J + p A)` budget, z = 5.4..10.8 mm | change `+1.81` lu against a total `9.49e+04` = **1.9e-5 relative** | pressure recovery accounts for the jet's momentum loss |

The budget is worth stating carefully because its *residual* is not small: the jet's own momentum
flux **J falls to 0.44x** across that window (a free jet needs 1.0), the pressure term rises by
`+1.96`, and my wall-drag estimate (`-0.047`) is too crude to close the rest -- the unsteady term
was not computed either.  So the honest line is: `(J+pA)` is constant to 2e-5, which is a strong
statement about the pressure-momentum bookkeeping, and the drag/unsteady decomposition is
**registered as not done**.

**One genuine scheme fragility found** (unrelated to the angle): the axial cell count is
`int(Lx/dx) + 1` on a float division, and `0.045/5e-5 = 899.9999999999999` -> `int` = 899, so the
45 mm run built an **900**-cell domain (one cell narrower than declared) while 15 mm built 301.
Deterministic for a given DX and radius, but it silently changes the domain extent; it should be
`round` (which is what the axial `nz` already uses, and what `stl_reader` uses for the geometry).

## 4. The theory, computed rather than assumed

Schlichting's laminar round jet (`K = rho J` conserved):

    u(x,r) = (3K)/(8 pi rho nu x) * (1 + eta^2/4)^-2,   eta = sqrt(3K/(16 pi rho nu^2)) * r/x
    => r_1/2/x = eta_1/2 / C,   C = sqrt(3J/(16 pi nu^2)),   eta_1/2 = sqrt(4(sqrt2-1)) = 1.287

fed with **the measured J at each station** and `nu = 1.5e-5`, on the 80-cell dump:

| z [mm] | 2 | 4 | 6 | 8 | 10 | 11 |
|---|---|---|---|---|---|---|
| measured J [m^4/s^2] | 3.66e-08 | 2.61e-08 | 1.30e-08 | 9.06e-09 | 7.59e-09 | 7.29e-09 |
| similarity angle from that J [deg] | 22.5 | 26.1 | 34.7 | 39.7 | 42.2 | 42.8 |
| measured (same field) | ~7 | ~7.5 | ~8 | ~9 | ~6 | ~4 |

Two readings, both fatal to a naive theory comparison:

* the similarity angle is **4x the measurement**, so the flow is not in the similarity state --
  equivalently, the similarity relation `u_c = 3J/(8 pi nu x)` would put the centreline at
  0.009 m/s at z = 8 mm where the field measures **0.046 m/s**: the jet is still a thin fast core,
  and its own momentum flux is inconsistent with the similarity scaling by 5x;
* J is **not constant** (0.44x over the window), and the similarity solution's premise is
  J = const -- so even the *prediction* is drifting because the flow it describes is not the flow
  that is running.

And the turbulent far-field value 5.7 deg belongs to a different solution entirely.  **So the
numerical-vs-theory difference is not a defect that can be fixed in the solver: the configuration
has no universal cone angle to converge to.**  What remains checkable is self-consistency, and
§3's four checks pass.

**Self-criticism of the shape check**: my collapse test scaled `eta` by the *measured* half-width,
so it only shows the profiles *resemble* `(1+eta^2/4)^-2`; it cannot test the similarity scaling
with J and nu.  The J-based prediction above is the real test, and it fails by 4x.  The two
results are consistent -- similar shape, wrong scaling -- and only the second one is evidence.

## 5. What to do with the number

* Quote it as a **window-defined** quantity and always state the window (the instrument prints
  the table).  The line of work's 8.99 / 7.52 deg are the `z in [4, 0.9 Lz]` windows.
* **Do not spend 8x on 160 cells** for the cone angle; the ranking of levers measured here is
  window (33 %) > theory-reference ambiguity (4x) > DX (16 % per doubling) > `u_lu` (10 % at
  0.02, separable and already extrapolated) > reservoir radius (0.7 %).
* If a *free-jet* angle is wanted, the configuration has to be a free jet: an open reservoir
  boundary rather than a closed tube, and a domain long enough that J is constant over the fitted
  window (here it varies 2.3x -- measured).
* Registered: the wall-drag/unsteady decomposition of §3, and the `int` -> `round` grid fix.

## 6. Gates, files

Added: `scripts/experiments/ax_jet_angle_window.py`, `ax_jet_regime_check.py`;
`--rtube` on `jet_current_field.py` (and `r_tube` on `build_inverted_plate`) so the confinement
is a parameter rather than a constant.
`compileall` EXIT=0; `ruff --isolated --select F821,E9` all passed; `_gbk_print_scan` 0 hits on
the touched scripts.
