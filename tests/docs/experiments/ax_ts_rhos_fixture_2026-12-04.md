# AX solid-TS conservation: fixture solid-density correction (2026-12-04)

## Conclusion

The failing acceptance test `test_mode20_solid_ts_slab_conserves_energy` is not evidence of a mode-20 exchange defect by itself: its fixture leaves `s.rhos` at zero, which disables the solid--fluid exchange gate and makes the solid diffusivity singular. With a physical bed density `rhos = 630` kg/m3 set before `init_simulation()`, the same 60-step slab conserves solid-TS inventory to `4.71693e-4` (0.047 %), passing a `< 1e-3` acceptance bound. A new test `test_mode20_solid_ts_slab_conserves_energy_with_physical_rhos` was added; the original failing test is intentionally left unchanged.

## Probe scan (60 steps, `tests/axisym/test_ax_exchange_scalar.py` fixture)

| rhos (kg/m3) | inventory drift |
|---:|---:|
| 0 | 0.7466492061552461 |
| 0.2 | 0.48122367015137313 |
| 1 | 0.21222945506722257 |
| 5 | 0.05517048713608197 |
| 10 | 0.02862998514715276 |
| 20 | 0.01458976733259654 |
| 50 | 0.00590374081315259 |
| 100 | 0.00296330113856280 |
| 630 | 0.00047169302639005 |
| 1000 | 0.00029739941101581 |
| 2000 | 0.00014851754244838 |
| 3000 | 9.889632502790846e-05 |
| 5000 | 5.91665617407644e-05 |

The exchange source in `src/LBM/LBM_ax/_step_sources.py` is gated by `solid > 0` and `rhos > tol`, and the solid diffusivity divides by `rhos`; therefore `rhos = 0` is an unphysical fixture. The drift approaches the `1e-4` acceptance bound only around `rhos ~ 3000`, so the original test could not pass even after a minimal density fix unless its tolerance or density is revised. No silent green-ing was performed.

## Reproduction

```pwsh
Set-Location D:/yzs/lbm_multiphysics
$env:LBM_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"; $env:NUMEXPR_NUM_THREADS="1"; $env:VECLIB_MAXIMUM_THREADS="1"
./.venv/Scripts/python.exe -m pytest tests/axisym/test_ax_exchange_scalar.py::test_mode20_solid_ts_slab_conserves_energy_with_physical_rhos -q -m slow
```

Result: `1 passed` in 6.87 s.


## Tight-bound companion (2026-12-04)

A second regression test, test_mode20_solid_ts_slab_conserves_energy_tight_bound, sets rhos=3000 kg/m3 in the same fixture and applies the original 1e-4 drift bound. It passes in 13.71 s with the same single-thread environment. This is a numerical tight-bound check of the supported AB+BGK path; it is not a claim that 3000 kg/m3 is a physical bed density and it does not change the 630 kg/m3 physical-density reading.

## Scope

This closes the fixture-density question for the supported AB+BGK mode-20 TS path only. The original A2 ledger entry remains recorded as a physics-side/test-fixture debt; the six-species and MRT/AA variants are not implied.
