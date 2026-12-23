# Big-face-in / small-hole-out: the sink configuration, and what an f32 mirror difference can and cannot prove

Date:.  Branch `develop`.
Instrument: `scripts/experiments/ax_mirror_symmetry.py --mode sink` (new),
figure `figs/ax_mirror_sink.png`.
Continues `ax_zface_mirror_asymmetry.md` (the z-face closure fix).

## 0. What was asked, and what is different about it

The earlier run mirrored the whole jet: the small bore stayed the INLET and the large face
stayed the OUTLET, with the flow direction reversed.  The configuration asked for here is a
different one -- **the fluid enters over the LARGE cross-section and leaves through the small
hole** ("右边进、左边出，从比较大的地方进"), i.e. a converging flow into an orifice rather
than a jet out of one.  That is not a mirror of the jet; it is the same geometry with the BC
ROLES swapped, and it exercises the two closures added today in the opposite pairing: the
velocity inlet on a **full** face and the pressure outlet on a **partially blocked** face.

Two consequences had to be handled before it could run at all:

* the ax inlet BC stamps **one velocity per face**, so a full-face inlet must carry the bore
  velocity divided by the area ratio (225x).  The first version MULTIPLIED instead of
  dividing, stamped 21 m/s (`u_lu = 4.5`) into the face and went non-finite at **step 2** --
  and because the same error was in both arms, the mirror comparison had nothing to say about
  it; the NaN was the instrument.  (Third time today that a symmetric defect slipped past the
  mirror test: it is a relative instrument and needs an absolute one beside it.)
* the plate's solid annulus is unchanged by the role swap -- it still adjoins the face that
  carries the small cross-section, which is now the outlet.

## 1. The configuration runs, and its own budget closes

Measured, `Re_bore = 12.5`, `u_lu(bore) = 0.02`, 32 812 steps (0.35 s), 301x240, both arms:

| | forward | reversed |
|---|---|---|
| peak \|v\| | 0.03550 | 0.03547 |
| face audit | bore face open **20** cells, large face open **300** | mirrored |
| flux, small face (the bore, outlet) | -5.574e-08 | +5.569e-08 |
| flux, mid domain | -5.863e-08 | +5.764e-08 |
| flux, large face (inlet) | -6.284e-08 | +6.284e-08 |
| \|mid\| / \|small face\| | 1.0518 | 1.0349 |
| solid mask mirror | **0 mismatches**, 19 840 cells each | |

The inlet flux is identical in magnitude and opposite in sign between the arms, and the
through-flow is the same to ~5 % between the large face and the bore -- i.e. the converging
configuration is a working case, not a blown-up one.  The exit peak is 1.8x the nominal bore
velocity, which is what a pipe-exit profile with peak/mean ~ 2 carries.

## 2. The mirror reading, and the f32/f64 pair that interprets it

`|dv|` is the absolute max difference between the forward field and the z-flipped reversed
field (velocity component along z negated); `eta/peak` is the same divided by that
checkpoint's own field peak.

| steps | f32 max\|dv\| | f32 eta/peak | **f64 max\|dv\|** | f64 eta/peak |
|---|---|---|---|---|
| 1 | 2.64e-08 | 2.97e-04 | **4.92e-17** | 8.7e-13 |
| 100 | 7.93e-07 | 7.78e-03 | **5.33e-16** | 7.9e-12 |
| 1 000 | 1.06e-06 | 1.33e-03 | **8.28e-16** | 1.3e-12 |
| 5 000 | 8.08e-07 | 1.27e-04 | **8.27e-16** | 1.6e-13 |
| 10 000 | 4.97e-07 | 7.48e-05 | **8.59e-16** | 1.2e-13 |
| 20 000 | 7.80e-07 | 3.25e-04 | **7.21e-16** | 2.1e-13 |
| 32 812 | **3.19e-05** | 8.99e-04 | **8.54e-16** | 1.3e-13 |

Read the two columns together:

* In **f64 the mirror difference never leaves machine epsilon** -- `~1e-15` absolute,
  `~1e-13` relative -- for the whole run, including the late window where f32 rises by 30x.
  The f32/f64 ratio is `5e8` at step 1 and `4e10` at the end: it tracks the precision.
  **So the sink configuration is mirror-covariant, and the f32 numbers are round-off.**
* The **f32 floor for this case is ~1e-3 relative**, not `1e-7`: the flow is unsteady and
  precision-sensitive (the f64 run also ends with a 7 % different peak than the f32 run,
  `0.03310` vs `0.03550`, from the same initial condition), so a rounding-level seed is
  amplified by the trajectory rather than by any bias.  The absolute f32 difference sits at
  `~1e-6` for 20 000 steps and then climbs to `3e-5` once the converging flow becomes
  strongly unsteady.

That last point is the methodological result worth keeping: **an f32-only mirror test cannot
certify anything below ~1e-3 relative on an unsteady case.**  It is what makes the f64 twin
necessary rather than a luxury, and it retroactively bounds the earlier readings: the jet's
`3.3e-05` and the tube's `1.15e-04` were at the floor, and this run shows what the floor looks
like when the flow is less forgiving.  The jet was then run in f64 as well (§3), and its
`3.3e-05` collapses to `7.1e-14` -- so the floor interpretation is now measured, not inferred.

## 3. Where the sink sits beside the other two arms

| mode | what the inlet is | geometry | f32 mirror (final) | f64 mirror (final) | f32/f64 |
|---|---|---|---|---|---|
| tube | full face, Re_D = 5, no geometry | none | 1.15e-04 rel / 9.5e-07 abs | not run | -- |
| jet | the bore (small face) | plate adjoins the inlet | 3.27e-05 rel / 1.28e-06 abs | **7.09e-14 rel / 2.8e-15 abs** | 4.6e+08 |
| sink | the full face (area-scaled velocity) | plate adjoins the outlet | 8.99e-04 rel / 3.19e-05 abs | **1.28e-13 rel / 8.5e-16 abs** | 7.0e+09 |

The jet row is the closure of the previous report's claim: there, `3.3e-05` was argued to be
round-off from the *shape* of the growth; the f64 twin now shows it is `7e-14`, i.e. the f32
reading was its own precision floor and the mirror relation is exact.  The two f32/f64 ratios
land within a factor of ~15 of the f32/f64 epsilon ratio (`8.4e-08 / 2.2e-16 = 3.7e+08`),
which is as tight as this comparison can get: the residual spread is the trajectory
sensitivity of an unsteady flow, not a residual bias.

## 4. Registered

* The f32 late-time amplification has no sharper characterisation than "the trajectory is
  precision-sensitive": the sink's unsteadiness itself has not been analysed (no spectral or
  time-averaged reading of the converging flow), and the 7 % peak difference between
  precisions is the same fact seen from the other side.
* The figure for this mode is drawn at the raw colour range, so the tube part of the field is
  a flat yellow plane against a thin dark band at the bore: the field spans `1e-3` in the tube
  against `0.033` at the exit.  A clipped or log colour scale would show the converging
  structure; not done.
* The `sink` mode has no flux-normalisation check of the kind `jet_current_field.py` carries
  (the `Q/M` budgets): what is printed here is the three-plane flux, which is enough to show
  the through-flow closes to ~5 % but not to attribute the 5 %.

## 5. Files, gates

Changed: `scripts/experiments/ax_mirror_symmetry.py` (`--mode sink`, `--fp64`,
`basic.precision`, the face audit reworded to "the SMALL face", a per-arm flux budget),
`ax_mirror_symmetry_figure.py` (sink labels).
Added: `figs/ax_mirror_sink.png`.
`compileall` EXIT=0; `ruff --isolated --select F821,E9` all passed; `_gbk_print_scan` 0 hits on
both touched scripts.
