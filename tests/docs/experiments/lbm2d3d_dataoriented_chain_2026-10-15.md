# 2D/3D host hotpath: the `@ti.data_oriented` chain ( perf/2d3d-host-hotpath)

Branch: `perf/2d3d-host-hotpath` (from `feat/ax-idealgas-expansion-source` @ `f73fd7e9`, which is
strictly 11 commits ahead of `develop`, no divergence).

Purpose: port the ax perf playbook to LBM2D/LBM3D.  This report covers **layer 1** — changes that
are bit-level neutral (they may not alter the per-step statement sequence or any field value) —
and the measurements that locate where 2D/3D step time actually goes.

## 1. Verdict

| item | measured | evidence |
|---|---|---|
| 2D production step (32×600, T+C, 16 threads) | **3.0665 → 2.8310 ms (−7.7%)** | `--config _tmp/perf/configs/thick_particle_2d.yaml`, 32/32 fields SHA256 identical |
| 2D small chemistry case (512 cells, 1 thread) | **2.5416 → 2.2364 ms (−12.0%)** | synthetic probe case, 29/29 fields identical (aggressive variant) |
| 3D production step (480000 cells, 16 threads) | bitwise identical, **4.00× fewer hook calls**, step time unchanged within drift | `--config configs/park_macro_3d_688.yaml`, 48/48 fields identical |
| 3D production step budget | fully accounted: leaf sum = step − **0.68 ms** (0.4%) | `--mode raw,staged,profile` |
| registered "3D 0.28–0.46 s/step" account | **per-instance JIT compile, not per-step** | 3D full-physics JIT ≈ **635 s** per instance |

## 2. Mechanism (why 2D/3D paid more host time than ax)

Taichi's `@ti.data_oriented` decorator ends with `cls.__getattribute__ = _getattr` and
`cls._data_oriented = True` (`taichi/lang/kernel_impl.py:1214-1240`).  `_getattr` resolves through
`super(cls, self).__getattribute__(item)` — i.e. **the next decorated class in the MRO runs its own
hook** — so one `self.X` read on a solver instance recurses once per data-oriented class, each hop
costing one `mappingproxy.get` (`cls.__dict_.get(item, None)`) plus one `hasattr(x,
"_is_wrapped_kernel")`.

Measured MRO shape (class-only probe, no instance, no JIT):

| solver | MRO classes | data-oriented classes |
|---|---|---|
| `LBM2DSolver` | 12 | **8** (leaf, 6 mixins, base) |
| `LBM3DSolver` | 12 | **8** |
| `LBM2DAxialSolver` | 8 | **2** (leaf + `AxialEvolution`) |

That asymmetry is why ax's host bookkeeping measured 12.6 % of a step while 2D measured 29 %.
Both formats were fixed by keeping the hook on the composed leaf + the shared base only.

## 3. Instrument

`scripts/experiments/lbm2d3d_dataoriented_chain.py` (new, zero-dependency, no taichi import at
module level):

- `--audit [--format F] [--aggressive]` — static MRO report per format: hook / data-oriented /
  kernel / class-kernel / property counts per class, strip candidates, hooks after strip, and the
  **kernel count as read-teeth witness**.  Zero JIT.
- `--leg {intact,collapsed,aggressive} [--config C] [--steps N] [--count-steps K] [--threads T]
  [--arch A] [--no-scalars]` — one process per leg (in-process monkeypatching is defeated by
  taichi's specialization cache).  Counts hook invocations deterministically by wrapping every
  data-oriented class's own `__getattribute__`, then times the step loop and hashes every field.
- `--compare A.json B.json` — bitwise verdict + hook-call ratio + step-time delta; refuses to
  compare a leg with itself (`NO TEETH`), and reports a missing JSON instead of a traceback.

Supporting instrument (extended in this branch, ax path unchanged so archived ax readings stay
comparable): `scripts/experiments/ax_perf_profile.py` gained format awareness
(`solver_format`, per-format parent sets, `grid_size` for 2D/3D), multi-phase `--mode raw,staged,
profile,kernels` in one JIT, `--arch` override, and a new `--mode profile` (cProfile ranking) with
caller attribution.

### Instrument lesson (do not repeat)

`--mode profile` reported `_getattr` at **941 calls/step** and implied ~0.03 ms of chain cost.
The deterministic counter says **8560 calls/step**, and the A/B says the chain costs 0.24 ms/step.
cProfile undercounts the nested `super().__getattribute__` chain (~9×) *and* inflates each call
(~30×), so it is a **ranking** instrument only — never a per-call cost basis.  When a criterion
does not hold, suspect the instrument first.

## 4. Measurements

### 4.1 2D production, 16 threads (`_tmp/perf/configs/thick_particle_2d.yaml`, 32×600, T+C, BGK/AB)

| leg | hook calls/step | step_ms median | hashed fields |
|---|---|---|---|
| intact (8 hooks) | 8560.0 | 3.0665 | 32 |
| collapsed (2 hooks) | 2140.0 | 2.8310 | 32 (identical) |

`4.00×` fewer hooks, `−0.2355 ms (−7.7%)`.
⚠ **The per-hop cost derived from this row is retracted** (it was `Δcalls/Δt` = 36.7 ns): the Δt came
from the steady-state *timed* window (steps 6–35) while the Δcalls came from the *counting* window
(steps 1–5), and those windows differ by **10×** in solver attribute reads (§4.4 lesson 2). The valid
per-hop cost is **≈0.36 µs**, from the paired run where both are measured in the same window.
JIT ≈ 111 s per instance (offline cache unusable on this machine).

⚠ **This row is one-process-per-leg and therefore below the noise floor of this machine**: a
re-run of the *landed* tree on the same config read raw median 2.991 ms vs the pre-fix 3.023 ms
(−1.1 %) while every staged kernel was 5–15 % *slower* in the same run (drift ~8 % swamps the
effect). The decisive reading is §4.4.

### 4.2 2D synthetic probe (512 cells, `mass_fraction`, 1 thread)

| leg | hook calls/step | step_ms median | vs intact |
|---|---|---|---|
| intact | 10250.7 | 2.5416 | — |
| collapsed | 2562.7 | 2.3346 | −8.1% |
| aggressive (base stripped too) | 1281.3 | 2.2364 | −12.0% |

29/29 fields identical in all three pairings; `8.00×` hooks intact→aggressive. The "34 ns per hop"
derived here is **retracted** for the same reason as §4.1 (both Δcalls numbers come from the steps 1–5
window).
This case is ~11× the production hook traffic because `mass_fraction` arms the per-step species
transport validation host path; `configs/thick_particle_2d.yaml` pins `concentration` instead.

### 4.3 3D production, 16 threads (`configs/park_macro_3d_688.yaml`, 40×40×300 = **480000 cells**)

| leg | hook calls/step | step_ms median | hashed fields |
|---|---|---|---|
| intact | 18739.2 | 178.2598 | 48 |
| collapsed | 4684.8 | 184.5396 | 48 (identical) |

`4.00×` fewer hooks and bitwise identical, but the step time difference (+3.5%) is **noise**: the
staged profile puts the *entire* unattributed host residue at **0.682 ms/step**, and the chain's
steady-state cost (~1400 removed calls/step × 0.36 µs ≈ 0.5 ms) is ~0.3 % of a step
that is 99.6 % device kernel time.

### 4.4 Paired interleaved A/B — the decisive reading (`--interleave`)

§4.1–4.3 are one-process-per-leg, and on this machine the run-to-run spread of the *same* arm
is ~8 % (the ax substep-cache round measured ±21 %) — the same size as the effect. `--interleave N`
removes that: both arms run in ONE process on ONE solver, alternating every N-step block with the
order flipped each block. Arms = `landed` (as it stands, 2 hooks) vs `prefix` (the same classes with
`@ti.data_oriented` re-applied, 8 hooks); the "before" arm is rebuilt by the decorator that installed
the hook (`.venv/Lib/site-packages/taichi/lang/kernel_impl.py:1239`), not by an imitation.

`--format 2d --interleave 8 --config _tmp/perf/configs/thick_particle_2d.yaml --steps 50
--count-steps 5 --threads 16 --arch cpu` → `_tmp/perf/chain_2d_interleaved.json`:

| arm | hooks | step_ms median | mean | min | max | n |
|---|---|---|---|---|---|---|
| landed | 2 | **3.0479** | 3.1784 | 2.7033 | 4.9124 | 400 |
| prefix | 8 | **3.3138** | 3.4741 | 2.9324 | 7.8273 | 400 |

Paired per-block saving (prefix − landed): mean **+0.2384 ms**, median **+0.2572 ms**, range
[+0.0331, +0.4254], **8/8 blocks positive**; hook calls/step 220 → 880 = **4.00×** (2 → 8 hooks).
⇒ the chain collapse is worth **≈0.24 ms/step ≈ 7.8 %** of the 2D production step at 16 threads
(6.30 MLUPS landed vs 5.79 prefix, i.e. the reverse direction).

Two instrument lessons, each of which cost a run:

1. **Warm up both arms before timing.** The first `lb.step()` of the process compiles the step
   kernels lazily; the first run of this mode put **125087 ms into one "landed" sample** and
   inflated that arm's mean to 315.9 ms (`_tmp/perf/chain_2d_interleaved_nowarm.json`, kept as the
   artifact). The mode now warms `max(5, steps // 5)` steps per arm and prints a `[WARN]` when any
   sample exceeds 20× its arm median, so a stall inside a timed block cannot be averaged away
   silently.
2. **The absolute hook count depends on WHEN you count — and this bit a derived number.** The `--leg`
   path counts steps 1–5 (one-time host paths are inside that window) and reads 2140 calls/step for a
   2-hook chain; the paired path counts at steady state (~step 820) and reads 220. **Proven to be a
   window effect, not a tree effect**: the landed tree (2 hooks, nothing left to strip) re-measured
   through `--leg` reads the same **2140.0 calls/step** (`_tmp/perf/landed_2d_legintact.json`), i.e.
   the first steps carry ~**1070 solver attribute reads/step** against ~110 at steady state (a 10×
   one-time host path — registered as its own curiosity in §7).
   Consequence: the per-hop cost previously derived as `Δcalls/Δt` = 34–37 ns divided a *steady-state*
   Δt by a *steps 1–5* Δcalls and was **10× too small**. Both Δt measurements agree (cross-process
   −0.2355 ms, paired +0.2384 ms), so with the steady-state Δcalls (660/step) the valid figure is
   **≈0.36 µs per hook call** — which is also what `_getattr`'s body costs
   (`mappingproxy.get` + two `__class__` compares + `super(cls, self).__getattribute__` + `hasattr`).
   The *ratio* between arms (4.00×) is window-independent and remains the load-bearing number.

## 5. What was landed

Hard cut, no flag, no alias (repo convention):

- **12 decorator removals** — `@ti.data_oriented` deleted from the 6 mixins per format:
  `LBM2D/LBM3D` × `{_step_sources, _evolution, _boundary, _io (Input), _io (Output), _initialize}`.
  Each site carries a 2-line NOTE pointing at the composition site.
- **2 composition sites documented** — `src/LBM/LBM2D/__init_.py` and `src/LBM/LBM3D/__init_.py`
  above `LBM2DSolver`/`LBM3DSolver`: why the hook belongs there + on the shared base, the measured
  numbers, and the gate command.
- **Gate polarity flipped** in the chain script's `--audit`: post-collapse the expected state is
  *zero* strip candidates, so "0 candidates" is a PASS; the gate now fails (exit 1) if any format
  still carries >2 hooks, and returns exit 2 (`NO TEETH`) if the class table read yielded no
  kernels at all.  Current reading: `OK: every format carries 2 hooks (composed leaf + base);
  87 kernels bound` (2d 38 / 3d 35 / ax 14), exit 0.

Safety basis (verified, not assumed):

- Kernels still bind: `_getattr` finds kernels via `super().__getattribute__` regardless of which
  MRO class runs the hook; the `cls.__dict_.get` result only feeds the `property`/`staticmethod`
  tests.  The MRO contains **no `@ti.kernel`-decorated `@property`** and no class kernels
  (the three class kernels in `LBM3D/_slbm.py` are not in the composed MRO) — the only branches
  that could behave differently.
- Precedent in-tree: `LBM2DInfo`, `SharedIOMixin` (6 kernels, production), ax's `AxialLBMBase`
  (5 kernels + 4 properties) are all undecorated and bind fine through a decorated base.
- No mixin is instantiated standalone anywhere (all declare `class LBM2D*(LBM2DBase)`); even if one
  were, it would still inherit the decorated base's hook.
- Static gates after landing: `compileall src/LBM` exit 0 · `ruff check` on the 12 changed files =
  only the pre-existing `W293` at `src/LBM/LBM3D/_io.py:350` (confirmed present at HEAD via
  `git show HEAD:... | ruff --stdin-filename`) · repo-wide `ruff --isolated --select F821,F811`
  clean · `scripts/experiments/_gbk_print_scan.py` OK on all 12 files.

### 5.1 Landing verification: the landed tree must BE the simulated post-fix tree

The A/B simulated the fix by stripping the hooks at runtime (`--leg collapsed`).  The landing
removes them from the source.  So the landed tree's **default** run (`--leg intact`, which now
finds nothing to strip) must reproduce the pre-fix `collapsed` leg **bit for bit** — a
cross-version check that the commit does exactly what was measured and nothing more:

| pairing | hashed fields | verdict | hook calls/step |
|---|---|---|---|
| pre-fix `collapsed` vs landed `intact` (2D) | 32 = 32, common 32 | **BITWISE OK** | 2140.0 = 2140.0 (1.00×) |
| pre-fix `collapsed` vs landed `intact` (3D) | 48 = 48, common 48 | **BITWISE OK** | 4684.8 = 4684.8 (1.00×) |

The identical hook counts are the load-bearing part: they prove the landed MRO has the same two
hooks the simulated leg produced (2D median 2.7732 vs 2.8310 ms = run-to-run drift on the same
state, −2.0%; 3D 183.2481 vs 184.5396 ms, −0.7%).  (The first 3D attempt aborted with
`--format 2d does not match the solver this config built: 3d` — the script's own guard, because
that leg was launched without `--format 3d`.)

### 5.2 Test-suite evidence on the landed tree

`scripts/run_tests_serialized.py` (one module per process, `-m "not slow"`) on the modules that
compose 2D/3D solvers, exercise the UDF mixin, or police the class layout — **PASS 9 / FLAKY-PASS 0
/ SKIP 0 / FAIL 0**:

| module | time |
|---|---|
| `tests/flow/test_lbm3d.py` | 1332.8 s |
| `tests/flow/test_lbm2d_evolution.py` | 68.9 s |
| `tests/core/test_solver_protocol.py` | 16.7 s |
| `tests/misc/test_no_shadowed_definitions.py` | 4.9 s |
| `tests/core/test_solid_shape_factor_scope.py` | 4.7 s |
| `tests/flow/test_lbm2d.py` | 4.6 s |
| `tests/misc/test_case_factory.py` | 2.5 s |
| `tests/core/test_evo_udf_2d3d.py` | 2.5 s |
| `tests/core/test_empty_solid_zone.py` | 1.9 s |

`test_solid_shape_factor_scope.py` is the MRO-order gate (`assert mro.index(LBM2DInput) <
mro.index(SharedIOMixin)`), so the composition order is covered too; `test_lbm3d.py` is the 3D
kernel-coverage leg (the strip must not break a single 3D launch).

## 6. The 3D production step budget (new, and it closes the registered account)

`scripts/experiments/ax_perf_profile.py --config configs/park_macro_3d_688.yaml --mode
raw,staged,profile --steps 10 --warmup 2 --arch cpu --threads 16`:

- `[raw]` **177.648 ms/step** (median 176.656, min 173.881) = **2.702 MLUPS**.
- `[staged]` 180.045 ms, leaf sum 179.364 ms, **unattributed 0.682 ms (0.4 %)**;
  `sync` 1.0/step (0.019 ms); `to_numpy` 3.0/step, `from_numpy` 1.0/step;
  272 ti fields = 306.20 MiB; RSS 638.2 MiB.

| stage (inclusive) | ms/step | % |
|---|---|---|
| `lb.ab_step_fluid` | 120.6194 | 67.0 |
| `lb.step_ab_macro_scalar` | 31.0067 | 17.2 |
| `lb.step_ab_bc_tail` | 14.5705 | 8.1 |
| `lb.maybe_refresh_evolution` | 12.5315 | 7.0 |
| ↳ `lb.refresh_evolution_fields` | 12.5004 | 6.9 |
| `lb.step_ab_solid_stream` | 0.6544 | 0.4 |
| `lb.update_temperature_BCs` | 0.0431 | 0.0 |

Per-cell/per-direction comparison with 2D (same machine, same thread count):

| | cells | step | MLUPS | flow kernel per lattice direction |
|---|---|---|---|---|
| 2D `thick_particle_2d` | 19200 | 3.07 ms | 6.25 | `ab_step_fluid_bgk` 0.3396 ms / 172800 dirs = **1.97 ns** |
| 3D `park_macro_3d_688` | 480000 | 177.6 ms | 2.70 | `ab_step_fluid` 120.62 ms / 9120000 dirs = **13.2 ns** |

3D per-cell is 2.3× the 2D cost, which is the expected D3Q19/D2Q9 ratio (2.1×) — **no 3D anomaly at
steady state**.  (An earlier note in this branch's working log said 54 400 cells; the instrument's
grid report is authoritative: **nx=40, ny=40, nz=300 ⇒ 480 000 cells**.)

### The registered "0.28–0.46 s/step @16³" account

`tests/docs/experiments/of_macro_tga_benchmark.md` §28.10/§28.11 registered that figure as
an unlocated perf account, with §28.12.6 item 5 noting it does not reproduce at 12×4×4.
It is **per-instance JIT compile cost, not a per-step cost**:

- The same 3D full-physics config in this branch: **635.494 s / 641.515 s incl. JIT** for
  `--count-steps 5 --steps 30` — i.e. ≈ **635 s of compile** against 5.3 s of device work
  (30 × 177 ms).  2D for comparison: 111.4 s incl. JIT for 30 × 3.07 ms.
- The fixture runs 400 steps per leg with one solver instance, so its wall clock per leg
  (BGK 112.06 s / MRT 182.71 s) is dominated by that same compile: the doc's own in-process reuse
  reading (`test_bgk_step` 23.78 s → `test_bgk_multi_step` 2.07 s) and the 12×4×4
  non-reproduction (a much smaller kernel set, ≈12 s total incl. `ti.init`) are the two controls.
- Environmental amplifier: taichi's offline cache is unusable on this machine
  (`[W] Lock C:/taichi_cache/ticache/ticache.lock failed` on every run), so every process/instance
  recompiles from scratch — which is exactly why the doc measured "warm ≈ cold" (638.8 vs 628.5 s)
  and why its caching attempt was ineffective.

⇒ Registered account resolved as **test-infrastructure JIT cost**.  The steady-state 3D step is
fully accounted for by its kernels (§6 table).

## 7. Registered next steps (layer 2 — NOT bit-level neutral, needs its own A/B and a user call)

1. **Evolution-refresh device port for 2D/3D** — `lb.refresh_evolution_fields` costs **12.5 ms/step
   (6.9 %)** of the 3D production step and is still the host numpy path (staged shows
   `to_numpy` 3.0 + `from_numpy` 1.0 per step).  The work order already exists in
   `docs/design/evolution_refresh_device_only.md` §6 (ax did it for 2.52×).  Caveat: the document's
   own equivalence口径 allows `coefDarcy` to differ by ≤1 f32 ulp vs the numpy twin (device f32
   `ti.func` vs float64 numpy) ⇒ **not bit-identical**, hence layer 2.  Only configs with
   `emissivityUdf`/`darcyUdf`/`porosityEvolution` pay it at all
   (`thick_particle_2d.yaml` has none: 0 transfers/step).
2. **3D flow kernel** — `ab_step_fluid` is 67 % of the step at **13.2 ns per lattice direction**
   (2D: 1.97 ns).  Cutting launch count/statement count is the ax-proven lever (~47 µs fixed floor
   per launch there), but this kernel is the core D3Q19 physics and any change to it is layer 2.
3. **Per-launch floor for 2D/3D** (not yet measured): time one kernel N times to price the
   launch-count lever before attempting kernel fusion.
4. The host 0-d scalar cache is **not** a lever: the profile shows the 0-d reads are ~0.10 ms of the
   residual, and 71 external writers (`[None] =` sites in tests/scripts/src) would silently desync
   (the exact failure mode ax batch 2 recorded).
5. **The first-steps 10× host read path (§4.4 lesson 2) is unlocated.** The first ~5 steps of the 2D
   production leg carry ~**1070** solver attribute reads/step against **110** at steady state, on the
   same tree and config (`_tmp/perf/landed_2d_legintact.json` 2140 vs `chain_2d_interleaved.json`
   220, both 2-hook chains).  Candidates: the one-time latches (`_drag_stability_checked`,
   `_initialized`, `_evo_solid0_taken`) and the per-step validation/BC host loops.  Not a steady-state
   cost, but it is the only place where the solver's own Python is 10× heavier than the number the
   staged budget assumes — worth locating before any future "host path" claim is calibrated on
   first-step timings.

## 8. Reproduction

```powershell
$env:PYTHONPATH='src'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'

# static MRO audit + gate (zero JIT)
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_dataoriented_chain.py --audit

# one process per leg, then the bitwise verdict
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_dataoriented_chain.py `
  --config _tmp/perf/configs/thick_particle_2d.yaml --leg intact --steps 30 --count-steps 5 `
  --arch cpu --threads 16 --out _tmp/perf/chain_2d_intact.json
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_dataoriented_chain.py `
  --config _tmp/perf/configs/thick_particle_2d.yaml --leg collapsed --steps 30 --count-steps 5 `
  --arch cpu --threads 16 --out _tmp/perf/chain_2d_collapsed.json
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_dataoriented_chain.py `
  --compare _tmp/perf/chain_2d_intact.json _tmp/perf/chain_2d_collapsed.json

# the paired interleaved A/B (drift-cancelled; the decisive effect number, §4.4)
.venv/Scripts/python.exe scripts/experiments/lbm2d3d_dataoriented_chain.py `
  --format 2d --interleave 8 --config _tmp/perf/configs/thick_particle_2d.yaml `
  --steps 50 --count-steps 5 --arch cpu --threads 16 --out _tmp/perf/chain_2d_interleaved.json

# the 3D step budget
.venv/Scripts/python.exe scripts/experiments/ax_perf_profile.py `
  --config configs/park_macro_3d_688.yaml --mode raw,staged,profile --steps 10 --warmup 2 `
  --arch cpu --threads 16 --skip-bwref --out _tmp/perf/prof3d_688.json
```

Config note: the three tracked 2D production configs (`park_open_2d`, `thick_particle_2d`,
`park_macro_2d_m3`) are **unloadable at HEAD** — their `wood_particle` cylinder is centred at
z = 0.15 in a 1-cell-deep 2D grid, so `app.py::_load_poro_solid` raises "covers 0 cells".  The
measurements above use untracked shadow copies under `_tmp/perf/configs/` with the z centre set to
0.0 (the fix blessed by `tests/core/test_empty_solid_zone.py`); changing the tracked configs would
revive a solid phase the archived 2D numbers were never computed with, so that stays a user call.
