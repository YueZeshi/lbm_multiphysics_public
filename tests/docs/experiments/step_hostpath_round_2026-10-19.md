# Step-path host overhead round — (feat/opt-round-)

Measurements and fixes for the per-step HOST cost of the three solvers, plus one
production-breaking regression found while profiling.  All timings are wall
clock on the target machine (Intel i7-10700, Taichi 1.7.4, arch=x64, CPU only),
one format per process.

Commits: `d5378115` (host-path optimisations), `8c222cd3` (ax scalar fix; kept on the
branch, **not** taken by the merge — see §7), `e28e288d` (merge into develop).

## 1. What the step actually spends its time on

`scripts/bench/three_format_step_bench.py` (per-step wall clock),
`scripts/bench/kernel_profile_step.py` (Taichi kernel profiler),
`scripts/bench/host_hotpath_profile.py` (cProfile),
`scripts/bench/host_microbench.py` (per-primitive cost).

Baseline, flow-only:

| format | grid | ms/step | MLUPS |
|---|---|---|---|
| 2D AB/BGK | 256x64 | 1.348 | 12.15 |
| 3D AB/BGK | 48^3 | 15.81 | 6.99 |
| ax AB/BGK | 64x128 | 1.291 | 6.44 |
| 2D AB/BGK +T +C | 256x64 | 3.506 | 4.67 |

Kernel profiler: 2D spends 0.40 ms/step inside kernels out of 1.22 ms; ax 0.32 of
1.29.  So both are **host/launch bound**, not compute bound.

Microbenchmarks (`host_microbench.py`, `taichi_launch_cost.py`):

| primitive | cost |
|---|---|
| empty `@ti.kernel` launch | **~90 us** |
| device scalar read `field[None]` | **~42 us** |
| device scalar write | ~41 us |
| `field.to_numpy()` (110k cells) | **~580 us** |
| `ti.sync()` | 3.7 us |

The launch figure is the same on a bare Taichi install with no LBM code, so it is
a property of the environment (Taichi/x64 on this Windows host), not of the
solver.  A 110k-cell kernel doing 19 FLOPs/cell costs ~150 us total, i.e. the
fixed per-launch cost is comparable to real work at these grid sizes.

Thread scaling is real but only visible on large workloads
(`taichi_parallel_check.py`: 2M cells x 64 FLOP -> 2.46 ms at 1 thread,
1.17 ms at 16); at solver grid sizes it is inside the launch floor.  The
earlier "3D got 20 % faster" reading was run-to-run noise — see §3.

## 2. Fixes

### 2.1 2D: the inlet-density reset was a per-cell host write loop

`LBM2D/_evolution.py::_step_ab` ran, when face 0 is a fixed-velocity inlet and
the y-faces are periodic:

```python
for j in range(self.ny):
    self.rho[0, j, 0] = 1.0
```

Every one of those is an individual host->device write (~70 us measured), so the
branch cost `ny * 70 us` per step.  Replaced by a one-line device kernel
`_reset_inlet_density` (same cells, same value, order-independent).

### 2.2 2D / ax: the per-step `t[None]` read is now taken only when used

2D `step()` read `self.t[None]` unconditionally; ax `step()` evaluated
`self.t[None]` as the argument of `update_temperature_BCs`, which early-returns
without temperature — so both paid ~42 us/step for a discarded value on every
non-thermal run.  Consumers are exactly: the temperature BC profiles, the
chemistry delay, and the time-dependent BC callbacks (`UpdateBCfunc`); the read
is now gated on those three.  `t` itself still advances (the step body writes
it), and 3D already had this gate.

### 2.3 ax SLBM: the capability validation ran every step, including
`solid.to_numpy().max()`

`AxialEvolution._step_slbm` re-ran three config-invariant checks every step;
one of them materialises the whole solid field on the host (~580 us for 110k
cells).  Moved into the existing `tLattice == 0` block (the same place
`_seed_scalars_from_S` / `set_rho_unity` already live).  A checkpoint restart
inherits the verdict of the run that produced the checkpoint.

### 2.4 Bit-level evidence

`scripts/bench/bitwise_two_tree_probe.py` — SHA-256 over rho/v/TF_S/TS_S/sp_S
after N steps, run once on the pristine tree (`git checkout develop -- src/`)
and once on the patched tree.  Pristine vs patched digests, all equal:

| config | steps | digest |
|---|---|---|
| 2D inlet+periodic | 300 | 185fb250… |
| 2D closed | 300 | 47874764… |
| 2D closed +T | 300 | 47874764… |
| ax closed | 300 | bf7bf7df… |
| 3D closed (control) | 120 | 5ecb9bfd… |

## 3. Interleaved A/B (3 rounds, alternating trees, same session)

`ms/step` (median of 3):

| case | pristine (develop) | patched | ratio |
|---|---|---|---|
| 2D inlet + periodic y | **5.768** | **1.556** | **3.71x** |
| 2D closed | 1.193 | 1.105 | 1.08x |
| 2D closed +T +C | 3.095 | 3.076 | 1.01x |
| ax AB closed | 1.211 | 1.155 | 1.05x |
| 3D closed (control) | 13.145 | 13.228 | 0.99x |

The 3D control is the important row: single-run readings had suggested a 20 %
"improvement" there, and the interleaved design shows it was noise.  Raw
per-round values are in the job log; the patched tree has occasional outliers
(1.72 / 1.92 ms on 2D) that do not overlap the pristine band for the inlet case.

## 4. Regression found: ax with temperature or chemistry could not run at all

`27bbc52b` ("CPU-GPU performance optimizations (Phases 1-5)") replaced
`step_ab_scalar_sources` / `reset_scalar_G` in `LBM_ax/_step_sources.py` with a
"fused" pair whose bodies were `@ti.kernel` methods calling another
`@ti.kernel` (`_fused_scalar_body`).  Taichi rejects that, so the first scalar
step raised `TaichiSyntaxError: Kernels cannot call other kernels`.  The inlined
body was not a working port either: it read `H_local` outside the branch that
defines it and referenced a non-existent `LBM.TS_g_comp`.

Why it survived: **every module that covers the ax scalar lane is
`slow`-marked**, so the default pytest lane deselects them (5 deselected in
`test_ax_thermal_pressure_coupling.py`, 8 across the three `test_ax_scalar*`
modules).  Default-lane PASS counts were counts over modules that never ran this
path.

Evidence and fix:

* pristine develop, ax + temperature, step 1 -> `TaichiSyntaxError`
  (`bitwise_two_tree_probe.py --format ax --thermal`).
* `tests/axisym/test_ax_thermal_pressure_coupling.py` on the pre-fix tree:
  **1 failed / 4 passed**; on the fix: **5 passed**.  (Four of the five legs only
  exercise load/validation, which is why the count was not 5 failures.)
* Fix = revert the fusion: the scalar kernels are restored verbatim from
  `27bbc52b^`, and the call sites return to the pre-fusion sequence — AB calls
  the process-only kernel (the pyro fused twin already reset the buffers), AA and
  SLBM call `reset_scalar_G()` then `step_ab_scalar_sources()`.  The deleted
  name is not re-declared as a wrapper (AGENTS rule); the two ax probes and the
  vestigial `async_stream_manager` were re-pointed, and
  `scripts/optimization_validation.py` now asserts the shape that works
  (no nested-kernel alias) instead of the broken name.
* After the fix: ax AB + thermal, AB + chemistry, SLBM + thermal all step 120x
  with finite `rho`/`v`/`TF_S`/`TS_S`, and the slow-lane module above is green.

## 5. Regression tests run

* fast lane — `tests/flow/test_lbm2d.py`, `test_lbm2d_evolution.py`,
  `test_velocity_profile_inlet.py`, `tests/axisym/test_ax_config_flow_format.py`,
  `test_ax_init_split_guard.py`: **21 passed / 3 deselected** (151 s).
* slow lane — `tests/axisym/test_ax_thermal_pressure_coupling.py`:
  **5 passed** (50 s).
* `tests/core/test_optimization_validation.py`: 2 failed / 5 errors both before
  and after this branch (pre-existing on develop), 10 passed.

## 6. Registered, NOT done

1. `LBM_ax/_evolution.py::_step_ab` still launches
   `pyro_inject_and_reset_scalar_G` on every chemistry-free step (the dispatch
   gate is `temperature or chemistry or _pyro_mass_source_strict`, and the last
   term defaults True).  A vetted fix exists on `perf/ax-step-noop-launches`
   (`ab5d1d6b`) but needs a rebase and a documented contract change (manual
   `drho` injection would have to declare chemistry).  Worth ~90 us + one sync
   per step.
2. `refresh_evolution_fields` is likewise launched every ax AB step because
   `_ab_refresh_rhos` defaults on; it writes nothing when the evolution mask is
   empty (~127 us/step incl. the launch on the measured build).  A host-side
   "mask is empty" flag would remove it, but the mask has several writers and the
   gate needs its own retirement condition.
3. The ~90 us launch floor dominates every grid below ~10^5 cells.  Reducing
   launch count is the lever, and kernel fusion is only safe where the fused
   passes share a cell's state (collide+stream+macro cannot fuse: the macro read
   sees neighbours' partially written post-stream state).
4. 3D at 110k cells costs 16 ms/step at ~7 MLUPS and scales with grid, i.e. it is
   compute bound; no attempt was made to optimise its kernels in this round.
5. Four untracked files appeared in the working tree during this session and were
   not created here: `configs/studies/flow_only_minimal.yaml`,
   `docs/handoff_biomass_pyrolysis_simulation.md`, `scripts/run_flow.py`,
   `scripts/pipeline_run_all_phases.ps1`.  Left alone; flagging in case another
   session is writing into the same checkout.

## 7. Merge into develop  and what it means for §4

`gitee/develop` moved while this branch was open (`ff43c208..ef2a495b`) and already
contains its own fix for the §4 defect: `ce5f3d73` "
fix(ax): ... fused scalar body kernel nesting". That fix is **different from
this branch's** and, on the measured evidence, incomplete:

| tree | ax AB + thermal, 120 steps | TF_S sum | TS_S sum |
|---|---|---|---|
| upstream fix (`_fused_scalar_body` demoted to `@ti.func`, single launch) | runs | **2.15e-05** | 158.40 |
| this branch's revert (`8c222cd3`: reset and process as two kernels) | runs | **158.40** | 158.40 |

The fixture is a closed ax box with a uniform 300 K initial condition and no
source, so the exact answer is `TF = TS = 300 K` = 0.15 normalised, i.e. a sum of
158.4 over 33x32 cells.  Upstream's tree destroys the fluid field by 8 orders of
magnitude while leaving the solid field intact; the revert reproduces the exact
answer.

Mechanism (why demoting the decorator is not enough): the fused body zeroes a
cell's `*_G_comp` **and** streams into *neighbour* cells' `G_comp` in the same
parallel sweep.  A cell whose zeroing runs after a neighbour's stream wipes that
contribution, so the streamed scalar never accumulates.  Demoting
`_fused_scalar_body` from `@ti.kernel` to `@ti.func` fixes the nested-kernel
error (loud) but leaves this race (silent).  The pre-darcy-high-16 code avoided it
by construction: `reset_scalar_G()` and `step_ab_scalar_sources()` were
separate launches.

**Merge resolution taken here:** the conflict (`_step_sources.py`, one file) was
resolved **toward upstream**, so develop keeps upstream's fix, its shape gate
`tests/axisym/test_ax_fused_scalar_body_shape.py` (19 passed together with the
other new gates) and its call sites; this branch's revert is not merged.  That
keeps the merge from reverting the owner's hotfix, but it means **develop still
contains the silent TF collapse** — the shape gate passes because it asserts the
decorator/shape, not a number.

To adopt the measured-correct version instead, cherry-pick the branch commit
(the call sites and the probe/aux references come with it):

```text
git cherry-pick 8c222cd3        # or: git checkout 8c222cd3 -- \
    src/LBM/LBM_ax/_step_sources.py src/LBM/LBM_ax/_evolution.py
```

Doing so makes `tests/axisym/test_ax_fused_scalar_body_shape.py` red by design
(it asserts the fused shape), so that gate would have to be re-pointed at the
two-kernel shape **plus a numerical leg** on `TF_S` — a shape-only gate cannot
see this defect (R63: "amplitude-level gate" is not "sees the defect").

### Merge gates actually run on the merge tree (`e28e288d`)

| gate | reading |
|---|---|
| `compileall src tests scripts` | exit 0 |
| `ruff --isolated --select F821 src tests scripts` | 15 findings, **identical file:line set** to the base tree `ef2a495b` ⇒ branch increment 0 |
| `tests/misc/test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py` | 5 passed |
| `extract_kernel_formulas.py compare` per format | LBM_ax SAME (19/19), LBM2D SAME (14/14), LBM3D SAME (14/14) |
| upstream's new gates (`test_ax_fused_scalar_body_shape`, `test_bc_periodic_guard_scan`, `strict/test_ax_mrt_*`) | 19 passed / 3 deselected |
| `scripts/no_future_annotations.py` (R17) | OK, 1158 files, 0 new (one hit in `host_microbench.py` fixed in the follow-up commit) |
| fast lane (2D flow/evolution/inlet + ax config) | 21 passed / 3 deselected |
| `tests/axisym/test_ax_thermal_pressure_coupling.py` (slow) | 5 passed |
