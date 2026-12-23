# Fixed-grid AMR: accuracy and cost (2026-12-06)

Setup: Taichi CPU, one thread; 64x32 coarse cells, dx=dt=1e-3, nu=1e-5 m2/s, u0=0.02 LU, periodic BCs, D2Q9 AB/BGK. Gaussian density pulse centre=(32,16) coarse-cell index units, sigma=2.5, amplitude=0.15. 40 coarse steps (5 warmup discarded for timing). Reference: uniform r=4 restricted by 4x4 cell averaging onto coarse cell centres. Error metrics are RMS/Linf of coarse rho vs that reference; patch columns restrict to the 16x12 cells inside the r=2 patch.

## Accuracy and cost

| case | L2 all | L2 patch | L2 outside | Linf | wall ms/coarse step | solver ms | interface ms | cell updates/step | mass drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform_coarse_r1 | 7.722e-04 | 4.618e-04 | 7.974e-04 | 3.094e-03 | 0.99 | nan | nan | 2048 | 4.77e-07 |
| amr_two_level_r2 | 6.394e-04 | 1.303e-03 | 5.248e-04 | 2.605e-03 | 7.22 | 2.57 | 4.65 | 3816 | 1.08e-04 |
| uniform_fine_r2 | 1.524e-04 | 1.057e-04 | 1.564e-04 | 6.371e-04 | 3.35 | nan | nan | 8192 | 8.34e-07 |
| amr_three_level_r2x2 | 7.841e-04 | 1.343e-03 | 7.013e-04 | 2.606e-03 | 10.01 | 6.16 | 3.85 | 7216 | 1.16e-04 |
| uniform_fine_r4 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 15.52 | nan | nan | 32768 | 1.43e-06 |

Uniform r=2/r=4 have no separate interface timing; their 'interface' column is not applicable. All cells remain finite in every case.

## How to read

- `amr_two_level_r2` and `amr_three_level_r2x2` use a fixed patch at coarse cells [24,40)x[10,22); the nested run adds an inner patch [28,32)x[14,20) at level 2 (r=2 at each level).
- AMR cell-update counts include halo cells and r substeps; wall time includes Python-level coarse/fine exchange and all solver `step()` calls.
- Mass drift is `(m_end/m_start - 1)` of the driver's active mass (coarse cells plus fine active cells, counted once).

## Conclusion (after GPU-backed cached interface exchange, 2026-12-06)

- The cached Taichi-kernel exchange is **numerically equivalent** to the vectorized host exchange (identical L2/Linf to 4 digits for both AMR cases), while removing host DDF round trips: interface time dropped from 45.52/175.87 ms to 4.65/3.85 ms per coarse step in this 64x32 case. Fixing the coarse-to-fine child-index mapping (children at `halo+r*coarse_index`, `r*r` iterated inside the kernel, not pre-expanded) also removed a −22.8 % mass-loss bug found during the A/B.
- **Accuracy still does not beat a uniform fine grid.** Two-level AMR patch L2 is 1.303e-3 vs uniform coarse 4.618e-4 and uniform r=2 1.057e-4; three-level is worse (1.343e-3 patch). The interface still overwrites fine halo distributions with coarse-cell values without non-equilibrium extrapolation or flux matching, so coarse numerical diffusion contaminates the refined patch.
- **Cost is now between the coarse and uniform fine grids for the solver part** (two-level 2.57 ms vs r1 0.99 and r2 3.35; three-level 6.16 ms vs r2 3.35 and r4 15.52), but the exchange keeps the total at 7.22/10.01 ms, above uniform r=2 (3.35 ms).
- **Mass drift** remains ~100× worse than uniform (1.08e-4 / 1.16e-4 vs 4.8e-7 / 8.3e-7 over 40 steps).
- A/B on a larger 128x64 coarse grid with a 40x80 patch: CPU medians 7.26 ms/step (host) vs 7.22 ms/step (GPU-backed kernels, Taichi CPU backend) — no CPU win; GPU (Vulkan) medians 30.33 vs 23.31 ms/step — **~1.3× faster on GPU**, where removing per-step device→host copies matters. See `tests/docs/experiments/amr_gpu_exchange_ab_2026-12-06.md`.
- Recommendation unchanged for production accuracy: prefer uniform fine grids until a conservative (neq-extrapolated, flux-matched) interface is implemented; the cached GPU exchange is a performance foundation, not an accuracy fix.
