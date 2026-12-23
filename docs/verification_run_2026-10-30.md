# Verification run — release basis `v0.2.0-paper`

Date: 2026-10-30. Platform: Windows x64, Python 3.12.13, Taichi 1.7.4 (llvm 15.0.1), NumPy 2.5.3.
Base: `develop` tip `e85c1df8` ("merge: sync verified origin develop updates") + license commit + 2D
capacity-reference fix. Every command below is run from the repository root; the code under test is
`D:\yzs\lbm_multiphysics-release` (本机路径) via `PYTHONPATH=<worktree>\src`, with the development
virtual environment interpreter.

## What is in the release and what is not

The 88 uncommitted entries present on `develop` at `e85c1df8` were frozen for reference in commit
`8cb920da` (branch `wip/freeze-8cb920da`) but are **not** part of the release basis: running the two
benchmark suites on that working tree fails a canonical case and an application gate (§2 and §4).
The release branch therefore contains the clean tip plus two commits only:

| commit | content |
|---|---|
| `99581ea2` | license: name the project copyright holder, refresh `CITATION.cff`, add a README license section |
| `036f1869` | fix(lbm2d): declare `_p_capacity_ref` so the shared thermal base compiles |

`_p_capacity_ref` is declared only in `src/LBM/LBM3D/_core.py` and `src/LBM/LBM_ax/_core.py`; the shared
thermal base reads it through `ti.static` from `src/LBM/common/_thermal_base.py`, so every planar 2D case
that touches the thermal path raised `AttributeError` at `e85c1df8` as well. The fix initialises the
attribute to `False` in the 2D solver core.

## 1. Layer A — operator identities (targeted)

```
pytest tests/core/test_mrt_D2Q9_matrix.py tests/reference -q
```

Result: passed. The MRT round trip, the deliberately wrong coefficient set (must fail), and the porous
moment tuples reproduce.

## 2. Frozen-tree attempt (reference only, not the release basis)

`benchmarks/vv2d/run_vv_suite.py` on the frozen working tree aborted in `case_diffusion` with
`AttributeError: 'LBM2DSolver' object has no attribute '_p_capacity_ref'`; `benchmarks/dev2d/run_dev_suite.py`
failed `case_combustion_0d` with `RuntimeError: run_case: verify run FAILED (NaN or exception — see log);
solver state is not trustworthy`. Both are repaired at `036f1869` and re-run below.

## 3. Layer B — canonical solutions

```
python benchmarks/vv2d/run_vv_suite.py
```

All five cases run. Metrics land in `benchmarks/vv2d/metrics/*.json`, digest in `benchmarks/vv2d/RESULTS.md`,
figures in `benchmarks/vv2d/figs/`. Headline values:

| case | metric | value |
|---|---|---|
| Poiseuille BGK | R² / fitted u_max error / nodal u_max error / uniform offset | 0.999964 / −0.0036 % / −0.281 % / +0.0002 % |
| Poiseuille MRT | R² / fitted u_max error / nodal u_max error / uniform offset | 0.999920 / −0.865 % / −1.143 % / −0.854 % |
| Lid-driven cavity Re = 100 | max abs Δu / mean abs Δu / u_min | 0.04021 / 0.01332 / −0.20433 (Ghia −0.2109) |
| Cylinder Re = 100 | Strouhal number | 0.1750 (band 0.164–0.166 ⇒ +6.06 %; old reading 0.1583) |
| Taylor–Green | decay-rate error | −0.052 % |
| Gaussian diffusion | D_meas / D_set / R² of σ²(t) | 1.00152 / 0.999984 |

The MRT wall offset (−0.85 % against −0.33 % in the 2026-09-19 reading) is a real regression of the
planar MRT path after the ghost-mode relaxation floor of 2026-10-15; it is registered as L13. The
cylinder value changed sign relative to the old reading (was −4.04 %); the IBM force weighting was
modified in the same period and the closure, not the collision operator, is the suspect.

## 4. Layer C — conservation, coupling and restart (targeted)

```
pytest tests/flow/test_lbm2d_conservation_gates.py tests/core/test_checkpoint_restart.py \
       tests/axisym/test_ax_conduction_analytic.py tests/misc/test_conduction_oracle_single_copy.py -q
```

Result: passed together with Layer A in one invocation — 58 passed, 2 skipped, 8 deselected in 499.66 s.

## 5. Layer D — application gates

```
python benchmarks/dev2d/run_dev_suite.py
```

| case | outcome |
|---|---|
| couette | pass (slope error 1.3 × 10⁻⁷, R² = 1.0) |
| combustion_0d | pass (carbon book error 2.6 × 10⁻⁸, T_final 1060.0001 K vs 1060.0 K) |
| h2_0d_ignition | pass (T_ad 4119 K inside the declared 3950–4200 K window; element drift < 2 × 10⁻⁵) |
| combustion_front | **fail**: front speed 2.705 m/s against the 0.2193 m/s anchor (1133 %), T_max 4813 K |
| pyrolysis_particle | **crash**: `initialCondition.solid.zone ['wood_particle'] covers 0 cells of the (32, 600, 1) domain` |
| pyrolysis_layer | **crash**: `BC type None of chemical not valid — use fixedValue | zeroGradient | periodic | noSlip` |

The combustion-front anchor predates the removal of the normalised-temperature clamps (the source was
throttled when the anchor was taken), and the two crashing cases carry configuration that the stricter
loader and zone projection no longer accept. Both are case-side defects: L14 and L15.

## 6. Scope of this record

The full test lane (`pytest tests/ -q -m "not slow"`, 2,644 tests) was not run in this sitting —
JIT-heavy Taichi tests cost roughly 8 minutes per 60 tests on this machine, and the paper's claims are
carried by the targeted layers above plus the two benchmark suites. Any statement of the form "the whole
suite passes" is therefore **not** supported by this run and must not be made.
