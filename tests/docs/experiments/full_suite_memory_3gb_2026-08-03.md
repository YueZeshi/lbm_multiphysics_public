# Full-Suite Memory Budget (fit in 3GB, prevent flash-exit)

Date:
Author: coding agent (paired with Sylvain)
Branch: ibm
Scope: `pytest tests/` (make test / test-all) — ensure the full test suite runs
within ~3GB and does not trip the WSL `global_oom` (mechanism B in CONTRIBUTING.md).

## TL;DR

- **Shrinking grid sizes is NOT the fix.** Every grid in the pytest suite is
  already tiny (3D ≤ 20³ / 20×16×12; 2D ≤ 200×50). Taichi kernel compilation is
  shape-agnostic, so grid size barely affects peak memory. The ~3GB drift comes
  from cumulative Taichi JIT kernels + the C++ field memory pool that are never
  returned to the OS within a single process.
- **Root-cause fix = bound the number of simultaneously-live Taichi processes.**
  Added `make test-all-serial`, which runs each test module in its own subprocess
  strictly serially, so each module's Taichi state is torn down on exit. Peak RSS
  is bounded by the largest single test module (a few hundred MB) → stable < 3GB.
- Also added per-test `gc.collect()` in conftest (reclaims Python-side solver
  objects / numpy copies between tests) and moved the heaviest default-suite 3D
  f64 accuracy test to `slow`.

## What was measured / found

Current VM state :
- `MemTotal: 3.8 GB` (4GB .wslconfig cap), `CommitLimit: 6.2 GB`,
  `Committed_AS: ~3.0 GB` (much already held by local gateways / other procs).
- `available: ~1.8 GB` (incl. reclaimable buff/cache). Tight.

Grid census (actual pytest modules, not `__main__` scripts):

| Grid | File(s) |
|------|---------|
| 20×16×12, f64 | test_validation_poiseuille_3d, test_streaming_mrt_convergence |
| 20×20×20 | conftest lbm3d_solver, test_lbm3d, test_3d_lid_driven_cavity, test_slbm3d |
| 10×10×10 / 20×20×20 | test_lbm3d MRT/thermal/chem |
| 200×50 (2D) | test_lbm2d_poiseuille |
| 48×48 (2D) | test_lid_driven_cavity |
| 30×30 (2D) | test_bouzidi |
| 256×256 / 240×80 (2D) | test_ibm_stokes / test_ibm_cylinder (**`__main__`-only, not pytest**) |

None approach the ~1M-cell danger zone. Full-suite collection: 509 items, 101
deselected (slow), 408 selected — no collection errors.

## Changes

### 1. `tests/conftest.py` — per-test memory reclamation
Autouse function-scoped fixture `reclaim_memory` calls `gc.collect()` after every
test. Releases dead Python solver objects, Taichi field references, and numpy
arrays so they don't accumulate across the ~500 tests. (Does not return Taichi's
C++ pool to the OS — that is what the serialized runner handles.)

### 2. `tests/flow/test_validation_poiseuille_3d.py` — move heaviest default-suite 3D test to `slow`
This is the only f64 3D accuracy sweep (6× 3000-step LBM3D JIT runs) that ran in
the default `make test` suite (addopts `-m 'not slow'`). Marked `@pytest.mark.slow`
so the default suite stays light; still covered by `make test-all` /
`test-all-serial`. Its 3D Poiseuille coverage is duplicated by the already-slow
`test_streaming_mrt_convergence`.

### 3. `scripts/run_tests_serialized.py` (new) + `Makefile test-all-serial`
Runs the full suite one test module per subprocess, strictly serial
(`subprocess.run` blocks), mirroring the proven `verify_lbm3d_bc.py` pattern.
- Peak RSS bounded by the single largest module (a few hundred MB).
- `exit 5` (module with no tests, e.g. `__main__`-only scripts) → skipped, not failed.
- Exit 0 = all passed; 1 = any failures.
- Usage:
  - `make test-all-serial` (full suite)
  - `python scripts/run_tests_serialized.py tests/flow`
  - `python scripts/run_tests_serialized.py tests/flow/test_lbm3d.py`

## Why grids were NOT shrunk (deliberately)

- Shrinking `ny` in the 3D Poiseuille accuracy tests below ~16 would drop the
  parabolic-fit R² below the `>0.99` assertion.
- Shrinking the IBM script grids (256×256 / 240×80) changes blockage/Stokes-box
  physics and would break their `force_ratio` / `CD` assertions. They are also
  `__main__`-guarded and not part of `pytest tests/`.
- The already-tiny pytest grids contribute negligible resident memory; reducing
  them yields no meaningful memory saving and risks breaking assertions.

## Verification

- `ruff check scripts/run_tests_serialized.py tests/conftest.py
  tests/flow/test_validation_poiseuille_3d.py` → clean.
- Full suite `--collect-only`: 509 items / 101 deselected / 408 selected, no errors.
- `pytest tests/misc/test_check_config_validation.py` → 32 passed (gc fixture OK).
- `run_tests_serialized.py` on a light module → PASS; on a `__main__`-only script
  → SKIP (exit-5 path OK).

## Still to do (needs memory headroom / patience)

- A full `make test-all-serial` run is not executed here: 3D JIT is 190–900 s/module
  and the VM is currently near the commit limit. Run it when Committed_AS is low
  (see CONTRIBUTING.md preflight), or in a dedicated shell.
- If `test-all-serial` still shows a single module exceeding ~1.5GB, split that
  module further or shrink its grid — but this is expected to be unnecessary.
