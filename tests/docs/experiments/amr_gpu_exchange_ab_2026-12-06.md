# Cached GPU-backed AMR interface exchange: A/B (2026-12-06)

## Scope

Static two-level fixed-grid AMR (`FixedAMR2D`), 128x64 coarse grid, one patch
[40,80)x[15,49), r=2, halo=1, periodic BCs, nu=1e-5 m2/s, uniform u=(0.02,0.005).
20 timed coarse steps after 5 warmup; Taichi 1.7.4, Python 3.12.12, Windows.
Both arms run the same script (`scripts/experiments/amr_coupling_bench.py`,
`amr_gpu_exchange_bench.py`) from isolated trees: BEFORE = `HEAD` 1e774a071
(vectorized NumPy host exchange), AFTER = working tree with
`src/LBM/amr/_gpu_exchange.py` (cached Taichi kernels).

## What changed

- Interface mappings (coarse->fine injection triples, fine->coarse child
  indices) are computed once at construction and stored in Taichi fields;
  no Python loops or `to_numpy`/`from_numpy` DDF transfers per step.
- `_restrict` averages each r×r child patch into the coarse distributions
  (and rho/v); `_store_pre` / `_store_post` snapshot coarse DDFs on device;
  `_overlay` writes interpolated fine halo DDFs and recomputes fine rho/v.
- Nested `NestedAMR2D` uses the same exchange on every parent/child pair.

## Readings

Accuracy case (64x32 coarse, Gaussian pulse, 40 steps, see sibling
`amr_accuracy_cost_2026-12-06/report.md`): L2/Linf identical to four digits
between the vectorized host and GPU-backed exchange (two-level 6.394e-4 /
2.605e-3, three-level 7.841e-4 / 2.606e-3). Interface time 45.52/175.87 ms
-> 4.65/3.85 ms per coarse step.

CPU backend (`ti.cpu`, single thread), ms/coarse step on the 128x64 case:

| pass | BEFORE | AFTER |
|---|---:|---:|
| 1 | 14.5709 | 17.8657 |
| 2 | 10.5372 | 9.6675 |
| 3 | 9.6501 | 10.4712 |

Median 10.5372 -> 10.4712 ms: essentially flat. The NumPy path is already
vectorized; small Taichi kernels add launch overhead on CPU.

GPU backend (`ti.gpu` -> Vulkan; CUDA DLL absent on this machine), same case,
ms/coarse step:

| pass | BEFORE | AFTER |
|---|---:|---:|
| 1 | 37.8516 | 26.0434 |
| 2 | 30.3253 | 23.3103 |
| 3 | 23.5954 | 22.0507 |

These three paired passes suggested a 1.3x win, **but longer repeat runs did
not reproduce it**. With the remaining per-step host DDF read removed, 10-step
paired runs gave BEFORE 8.45 / 9.98 / 23.63 vs AFTER 9.58 / 14.48 / 10.65 ms,
and 100-step paired runs gave BEFORE 25.85 / 8.15 / 7.88 vs AFTER
7.92 / 8.14 / 15.76 ms. The distributions overlap almost completely; the
honest reading is **no reliable wall-clock gain in this environment**, not a
1.3x speedup. Mass drift was identical (-2.086e-7) and fields stayed finite.
Per-kernel phase costs on GPU: restrict 0.341 ms, store_pre 0.428 ms,
store_post 0.296 ms, overlay 0.441 ms (about 1.5 ms of device work per coarse
step), so the exchange itself is now device-resident and bounded; the noisy
total is dominated by solver launches and the Vulkan runtime on this host.

## Defect found and fixed during A/B

The first kernel mapping pre-expanded r×r children into the index arrays and
wrote coarse cells in a different order than the NumPy path, losing 22.8 %
mass over 20 steps. Fixed by mapping one coarse cell per kernel element and
iterating the r×r children inside `_restrict`. Regression gates after the fix:
`tests/amr/test_fixed_amr_2d.py` 9 passed (99.94 s),
`tests/amr/test_nested_amr_2d.py` 7 passed (198.64 s). After removing the
leftover host snapshot read: `tests/amr` 16 passed (295.91 s).
`syntax` + `doc-links` + `ruff` clean.

## Limits

- Only Vulkan was available (no CUDA DLL); GPU timings on this host are noisy,
  so the absence of a measured win is not evidence that a CUDA device would
  behave the same way. Need a CUDA A/B on a real GPU before drawing that conclusion.
- D2Q9 AB/BGK only; no heat/species on the fine levels; static patches only.
- The interface remains non-conservative/neq-unextrapolated: accuracy does not
  improve over a uniform fine grid (see sibling report).
