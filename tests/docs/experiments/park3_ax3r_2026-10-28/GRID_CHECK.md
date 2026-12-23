# Grid-refinement check on the three-reaction Park ax leg (879 K)

## The scaling rule that makes refinement possible

Changing `DX` alone is not a valid refinement: the lattice book is only invariant when
`DT / DX²` is held, i.e. **DT scales as DX²** (diffusive scaling). `DT / DX` (CFL, hence
`u_LU`) is then an *upper* bound, and `DT / DX²` too small is a **lower** bound that
breaks the run.

| leg | DX | DT | DT/DX² [s/m²] | steps for the run | cells | outcome |
|---|---|---|---|---|---|---|
| `T879_dx20scaled` | 2.0 mm | 1.0e-2 | 2500 | 50 000 (500 s) | 4050 | **clean**, 0 NaN |
| `T879_dx15scaled` | 1.5 mm | 5.625e-3 | 2500 | 88 889 (500 s) | 7200 | **clean**, 0 NaN |
| `T879` | 1.0 mm | 2.5e-3 | 2500 | 200 000 (500 s) | 15900 | **clean** (reference leg) |
| `T879_dx05scaled` | 0.5 mm | 6.25e-4 | 2500 | 240 000 (150 s) | 63600 | clean probe, full leg launched |

Every "fixed DT" variant crashed, and every "DT ∝ DX²" variant runs:

| variant | DT/DX² | outcome |
|---|---|---|
| 2.0 mm, DT 2.5e-3 | 625 | NaN at step 100, `vmax = -1e10` |
| 1.5 mm, DT 2.5e-3 | 1111 | NaN at step 500, (0,0) |
| 0.5 mm, DT 2.5e-3 | 10000 | NaN at (0,0) |
| 0.5 mm, DT 1.25e-3 | 5000 | NaN at (0,0) |
| 0.5 mm, DT 6.25e-4 | 2500 | **stable** |
| 2.0 mm, DT 1.0e-2 | 2500 | **stable** |

So the failure found earlier is a **DT lower bound**, not a grid-size effect: at fixed
`DT/DX²` the 0.5 mm grid runs fine.

## Failure signature of the undersized-DT runs (kept for reference)

With `porosityEvolution` disabled the 0.5 mm / DT 2.5e-3 grid does not blow up globally
(`|v|max = 5.8e-7` LV) but two columns stay NaN: `TF_S` at `j = 1, 2` for all `i`, and
`V` at `(0,0)`. A 5-step checkpoint dump dates the first non-finite value to **step 35**;
the frame before shows `v[0,1] = (-0.2976, 0.0382, 0)` with `|v|max = 0.2986` (6× the
imposed inlet velocity) and `rho` up to `1.333`. The axisymmetric carrier stores
`G = r·f` and divides by `mrho = r·rho` (`_flow.py:178 _mom_divisor`), so at `r = DX/2`
the distribution noise is amplified as DX shrinks; the inlet closure
`rrho = [...]/(1 - u0z)` then returns a radial momentum the axis face cannot absorb.
Factors ruled out one by one on that grid (each a 0.5 s probe): `porosityEvolution`,
`DT` halved, `darcy` ×4 (β restored to 1e4), `pressureEvolution`, `radiation`, radial
cell-count parity — all still NaN. The one that cures it is DT ∝ DX².

## Results (all legs at DT/DX² = 2500 s/m²)

| leg | te10 | te25 | te50 | te75 | X@100 | X@200 | X_end | t_end |
|---|---|---|---|---|---|---|---|---|
| DX = 2.0 mm | 26.8 | 41.2 | 89.5 | 164.3 | 54.2 | 80.9 | 82.3 | 500 |
| DX = 1.5 mm | 17.7 | 39.3 | 90.6 | 163.5 | 53.9 | 80.9 | 82.3 | 500 |
| DX = 1.0 mm | 34.9 | 68.1 | 116.1 | 191.0 | 42.5 | 76.7 | 81.5 | 500 |
| DX = 0.5 mm | — | — | — | — | — | — | — | running (150 s) |
| OF ax (correct) | 36.7 | 68.3 | 128.5 | 215.0 | 39.2 | 71.9 | 80.8 | 800 |
| experiment | 51.4 | 83.2 | 139.9 | 223.0 | 33.0 | 70.4 | 82.9 | 360 |

2.0 mm and 1.5 mm agree within 1.2 % on te50 (89.5 vs 90.6) and coincide on X@200, but
1.0 mm jumps 26 s further. Because these legs share the same `DT/DX²`, the large DT of
the coarse legs (1e-2 and 5.6e-3 s) is itself a discretisation: the coarse pair agreeing
with each other does not demonstrate grid convergence, it demonstrates that the coarse
legs are both dominated by their own time step. The 0.5 mm leg is what separates the two
error sources — if its te50 lands within a few seconds of the 1.0 mm value, the 1 mm
result can be called grid-converged; if it continues the 89 → 116 trend, 1 mm is still
under-resolved and the earlier 879 K numbers are grid-limited.

Cost note: at `DT ∝ DX²` the cell count and the step count both grow as DX⁻², so the
total cost grows as DX⁻⁴ — the 0.5 mm leg is 16× the 1 mm leg for equal physical time,
which is why it is limited to 150 s.

Artifacts: `T879_dx20scaled.yaml`, `T879_dx15scaled.yaml`, `T879_dx05scaled.yaml`,
logs `T879_*scaled.log`, probe `T879_dx05scaled_probe.log`.
