# Left-solid jet (shooting right) vs right-solid jet (shooting left): are the observables identical, and does the theory value match?

Date:.  Branch `develop`.
Instrument: `scripts/experiments/ax_mirror_observables.py` (loads the two-arm dumps and
recomputes every observable with the SAME function and the same fit window).
Figure: `figs/ax_jet_left_vs_right_solid.png`.
Fields: `_tmp/mirror/mirror_jet.npz` (f32) and `mirror_jet_f64.npz` (f64), both from
`ax_mirror_symmetry.py --mode jet`.

## 0. Answer in two lines

**Symmetry: yes, exactly.**  In f64 the two arms agree to `0.000e+00` on the cone angle, the
peak velocity, the potential-core peak and its location, the rho band, and the whole r_1/2
profile; `Q(z)`/`M(z)` differ by `5.3e-18` (machine epsilon).  In f32 the same observables
agree to `~1e-6` -- the f32 floor, not a residual bias.
**The absolute theory value: no, and that is a different question.**  The free round jet is
`5.7 deg`; this configuration measures `8.99 deg` at 40 cells and `7.52` at 80, i.e. the
discretisation is not converged (`jet_cone_angle_retraction.md`).  The mirror agrees
with itself exactly while both arms miss the free-jet value by the same amount -- the error is
in the resolution, not in the direction.

## 1. The setup, stated

Forward arm: the solid plate + blocked annulus adjoin the `down` (left) face, the bore is the
inlet there, the outlet is the full `up` face -- the jet shoots `+z`, to the right.
Mirrored arm: everything reversed -- solid adjoins the `up` (right) face, the bore is the inlet
there with the velocity negated, the outlet is the full `down` face -- the jet shoots `-z`, to
the left.  Both at `Re_bore = 12.5`, `u_lu = 0.02`, 32 812 steps (0.35 s), 301x240, same
initial condition.

The comparison flips the mirrored arm in z AND negates its axial velocity component (the
mirror of a vector field does both), then recomputes the observables from the flipped field.

## 2. Observable table, both precisions

| observable | f32: left | f32: right | f32 diff | f64 diff |
|---|---|---|---|---|
| cone half-angle [deg] | 8.992277 | 8.992277 | **0.000e+00** | **0.000e+00** |
| peak \|v\| [lu] | 0.03918242 | 0.03918263 | 2.012e-07 | **0.000e+00** |
| peak u_z [lu] | 0.03918242 | 0.03918263 | 2.012e-07 | **0.000e+00** |
| axis peak u_z [m/s] | 0.183668 | 0.183669 | 9.388e-07 | **0.000e+00** |
| axis peak at z [mm] | 2.5250 | 2.5250 | **0.000e+00** | **0.000e+00** |
| rho min / max | 0.998980 / 1.030581 | 0.998979 / 1.030577 | 3.219e-06 | **0.000e+00** |
| r_1/2, all 240 stations [mm] | -- | -- | **0.000e+00** | **0.000e+00** |
| axis u_z, all 240 stations [lu] | -- | -- | 1.280e-06 | **0.000e+00** |
| Q(z), all stations [lu] | -- | -- | 3.791e-10 | 5.300e-18 |
| M(z), all stations [lu] | -- | -- | 3.790e-10 | 5.300e-18 |

The f64 column is the statement: **every scalar observable and every station of the two
profiles are identical to the last printed digit**, which is what "the mirrored configuration's
solution is the mirror of the first one's" means discretely.

The one row that is *not* zero even in f64 is `Q(z)`/`M(z)`, at `5.3e-18` -- the fluxes are
surface sums accumulated in a different order on the two faces, so they land a few ulp apart.
That is the honest floor of the claim, and it is worth stating as such rather than as "exact".

## 3. Why f32 differs and f64 does not

The two arms are mathematically equivalent but **not term-by-term identical**: the `j = 0` and
`j = nz-1` closures of the reconstructed population trio have the same three moment constraints
written with opposite signs (`rrho = (A + 2K)/(1 -+ u0z)`, `H4 = H2 -+ (2/3) mz`), so the
floating-point roundings differ from the first step, and the f32 floor is `~1e-7` on the field.
The f64 run drops that floor to `~1e-15`, and the observables collapse onto each other.

So: the mirror symmetry is **exact in the equations** and **machine-precision in f64**; in f32
what remains is the precision, and the ranking of the two arms' tiny differences is not
physical.

## 4. The "does it match the theoretical value" part, separated

There are three different things that could be called the theoretical value, and they answer
differently:

1. **The symmetry-theoretic value** (the mirror-image solution): matched exactly -- §2.
2. **The free round-jet spreading angle** `5.7 deg`: NOT matched, `8.99 deg` at 40 cells and
   `7.52` at 80.  Both arms miss it by the same amount, so this is the known non-convergence of
   the cone measurement at these resolutions, independent of the flow direction.  The figure
   draws both references side by side so the two errors cannot be confused.
3. **The mass-conservation expectation** (a closed tube with one inlet and one outlet must carry
   the same mass flux through every cross-section at steady state): NOT matched at the sampled
   instant -- `M(last)/M(0) = 1.293539` forward and `1.296716` mirrored in f32, and **identical**
   (`1.186459` both) in f64.  This is the registered STORAGE term: the domain's total mass moves
   only `+0.009 %`, so the along-z climb is the recirculation sloshing, and the two arms agree on
   it exactly once the precision stops deciding the phase.

The f32 spread of that last number (`0.25 %` between arms) is a good illustration of the whole
point: it looks like a physical asymmetry and it is entirely the sampling phase of an unsteady
field seeded at the rounding level.

## 5. Registered

* The f64/f32 pair is now the standard reading for this instrument, but the *tube* arm has not
  been run in f64 (`ax_mirror_symmetry.py --mode tube --fp64`, ~10 min): its `1.15e-04` is
  expected to collapse the same way and is currently only argued.
* The sink configuration's observable table has not been computed the same way.
* Nothing here fixes or changes the solver; `--mode jet --fp64` is a reading.
