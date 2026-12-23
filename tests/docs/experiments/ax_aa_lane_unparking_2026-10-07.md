# ax AA lane un-parking —

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Companion gate: `tests/axisym/test_ax_aa_lane_parking_gate.py`.

This round makes the strict axisymmetric single-array (AA) test lane's status
truthful. It is the first half of the user's direction "develop ax AA+BGK, then
ax SLBM+BGK"; the second half is registered at the bottom.

## 1. What the lane read before this round

The ruling ("only AB+BGK is supported") was implemented as a
module-level `pytestmark = pytest.mark.skip(...)` in the AA test modules, so the
legs that exercise AA never ran in any lane.

Verified by running this round's gate scanner over `git show HEAD:<module>` --
i.e. against the committed state, not against my memory:

| | count |
|---|---|
| AA modules | 9 |
| AA legs | 20 |
| modules parked wholesale at HEAD | **8 of 9** |
| legs never executed | **17 of 20** |
| legs that did run | 3 (the pure-Python oracle module) |

A full-lane run therefore read *3 passed / 17 skipped*; a default-lane run
collects only 9 of the 20, because the other 11 are slow-marked and
`pyproject.toml` sets `addopts = "-m 'not slow'"`.

**Corrigendum.** An earlier note in this branch claimed the lane read
"3 passed / 10 skipped", and separately described the lane as "17 legs". Both
figures were wrong: the real full-lane reading is 3 passed / 17 skipped, and 17
is the number of *parked* legs, not the number of legs. The stale figure had
been copied into five files; all six occurrences are corrected. (Found by
computing the HEAD state with the gate's own scanner instead of quoting the
number forward.)

## 2. Measurement protocol

One process per module -- ~9 accumulated Taichi solvers in one process hit an
access violation at kernel launch (CONTRIBUTING.md, IBM section item 3).

```powershell
$env:PYTHONPATH='<worktree>/src'
.venv/Scripts/python.exe -m pytest tests/axisym/strict/<module>.py `
    -m "slow or not slow" -q -rA
```

`-m "slow or not slow"` is required: with the default addopts a slow-marked
module reports "no tests collected (N deselected)" and collects **nothing**, so
an unqualified `pytest <module>` is not a reading. The interpreter's import root
was printed on the first run of the batch (`LBM from
...\_tmp\tenet2\src\LBM\__init_.py`); every run below used the same PYTHONPATH.

## 3. Readings (all measured this round, not inferred)

| module | lane | result | wall |
|---|---|---|---|
| `test_guo2009_aa_single_buffer_oracle` | fast | 3 passed | 1.85 s |
| `test_guo2009_aa_dual_buffer` | fast | 1 passed | 93.71 s |
| `test_guo2009_aa_single_buffer_taichi` | fast | 4 passed | 586 s |
| `test_guo2009_aa_single_buffer_restart` | fast | 1 passed | 727.12 s |
| `test_guo2009_aa_reaction` | slow | 2 passed | 480.25 s |
| `test_guo2009_aa_reaction_restart` | slow | 1 passed | 793.41 s |
| `test_guo2009_aa_thermal` | slow | 2 passed | 849.47 s |
| `test_guo2009_aa_thermal_convergence` | slow | 2 passed | 1164.32 s |
| `test_guo2009_aa_single_buffer_convergence` | slow + sweep | 2 passed, 2 xfailed | 1576.69 s |

16 of the 20 legs now pass with a recorded reading; the remaining 4 are the two
tau=1.25 convergence legs, each instantiated twice (see below).

## 4. The two parked legs: skip -> `xfail(strict=True)`

`test_guo2009_aa_single_buffer_convergence.py` previously parked its tau=1.25
params with `pytest.mark.skip`. Measured here: at tau=1.25 the leg reports NaN
for **both** streamings (`AA nan, AB nan`), so it cannot discriminate an AA
defect from anything else -- the *fixture* diverges.
`scripts/experiments/ax_aa_poiseuille_nan_probe.py` localises it: a healthy
plateau at the analytic amplitude (~1.13e-4 at nr=8), then a growing
axis-region rho anomaly (rho_min 0.99992 -> 0.99436 over steps 125-200), then
blow-up -- AA near step 225, AB near step 375, same signature.

A skip has no retirement trigger: the park outlives its reason. The legs are now
`pytest.mark.xfail(strict=True)`, which runs them on every pass and turns the
suite **RED** (XPASS) the day the shared divergence is fixed. Measured under the
sweep lane the legs fail cleanly through their assertions (pattern `.x.x`), i.e.
an xfail, not a crash or an error.

They also carry `pytest.mark.sweep`. Lanes, verified by `--collect-only`:

| invocation | collected |
|---|---|
| `-m "not slow"` (default) | 0/4 |
| `-m "slow and not sweep"` (`make test-slow`) | 2/4 |
| `-m "sweep"` (`make test-sweep`) | 2/4 |
| `-m "slow or not slow"` (`make test-all`) | 4/4 |

So the daily slow lane pays ~13 min less (1576.69 s measured with them, against
roughly half without), while `make test-sweep` and `make test-all` still run
them. The park is skipped by the daily lane but is never invisible: the full
reason string is printed in every run that does execute it.

## 5. The gate, and its teeth

`tests/axisym/test_ax_aa_lane_parking_gate.py` -- pure stdlib AST, zero JIT,
default lane, **5 passed / 0.55 s**. It asserts:

1. no unconditional skip call (`pytest.mark.skip`/`pytest.skip`) in any of the 9
   modules;
2. every `pytest.mark.xfail` in them passes `strict=True` (a non-strict xfail
   reports XPASS instead of failing, so the park survives its own reason);
3. the inventory is the measured one: the 9 module names, the per-module leg
   counts (sum 20), the slow-marked set (5 modules / 11 legs), and the
   sweep-marked module set.

Its leg-count expansion was checked against `pytest --collect-only` for all 9
modules and agrees exactly, so the frozen numbers are a reading rather than a
derivation.

Seed-back verification (each probe applied to the real tree, then restored):

| probe | gate reading |
|---|---|
| baseline | 5 passed |
| A: blanket `pytestmark = pytest.mark.skip` added | red: `..._carries_an_unconditional_skip` |
| B: `strict=True` removed from the xfail | red: `..._every_aa_park_has_a_retirement_trigger` |
| C: `pytestmark = pytest.mark.slow` added to a fast module | red: `..._inventory_is_the_measured_one` |
| after restore (SHA256 compared) | 5 passed |

Three mechanisms, three distinct red legs, file bytes restored bit-identical.

## 6. Instrument traps hit while doing this (all cost real time)

1. **The piped exit code is not pytest's.** These runs pipe pytest through
   `Select-Object`, so the reported `[exit code]` belongs to `Select-Object`.
   One `reaction_restart` run finished with `1 deselected` and exit status 1 --
   neither is a reading. Only the printed summary line is evidence. (Same family
   as CONTRIBUTING.md's "`cmd | tail; echo EXIT=$?` reads tail's exit code".)
2. **`grep` is the wrong instrument twice over.** It matched `pytest.mark.skip`
   inside four docstrings/comments (prose, not a park), and it *missed*
   `reaction_restart`'s park because that one is written in list form
   (`pytestmark = [pytest.mark.slow, pytest.mark.skip(reason=_WIP_REASON)]`).
   The AST scanner sees both correctly; the gate now self-tests the prose
   direction so the false positive cannot come back.
3. **`Set-Content` corrupted the file during probe B.** `Get-Content -Raw` +
   `-replace` + `Set-Content` made the module unparseable, which lit up three
   gate legs at once and looked like a gate defect. A probe whose failure mode is
   ambiguous is not a probe: redone with byte-exact edit/restore in Python, it
   isolates exactly one leg. Any probe that edits a tracked file must compare
   bytes.
4. **An inventory I trusted was short by one module.** The first pass listed 8 AA
   modules / 17 legs; the glob actually matches 9 / 20
   (`test_guo2009_aa_single_buffer_oracle.py` was missing). Caught only because
   the gate's own count disagreed with my table.

## 7. Registered, not done

* **The next lane is SLBM.** The same superseded ruling still parks
  AA/MRT/SLBM legs in 18 further modules under `tests/axisym`:
  `strict/`{axis_closure_parity, mrt, mrt_bgk_limit, mrt_convergence,
  passive_species, poiseuille_acceptance, porous_darcy,
  porous_four_format_parity, porous_long_time_diagnostic, porous_mrt_bgk_limit,
  porous_mrt_brinkman, wall_mass_projection, rong2010_forchheimer_four_format}.py
  plus {test_ax_aa_scalar_closure, test_ax_config_path, test_ax_exchange_scalar,
  test_ax_species_transport_conservation, test_smoke_ax_drho}.py. Note
  `test_ax_aa_scalar_closure.py` is AA by name but outside this gate's glob.
  The gate deliberately does **not** freeze that list: those modules mix the
  ruling's parks with sanctioned loud skips (e.g. "git unavailable" in
  `test_ax_tau_rho_independence.py`), so a blanket assertion there would be
  mostly false reds -- the mistake CONTRIBUTING.md records for the P4 switch census.
  Each leg must be measured before it is un-parked, exactly as the 9 modules
  here were. There is no ax-SLBM test module at all today; the ax SLBM legs are
  parametrized cases inside the shared modules above.
* **Pre-existing, unrelated:** `tests/axisym/test_ax_species_property_rejection.py`
  emits `PytestUnknownMarkWarning: Unknown pytest.mark.axisym` (the marker is not
  registered in `pyproject.toml`).
* **The shared axis-region divergence** that makes the tau=1.25 legs NaN is still
  unattributed; it affects AA and AB equally and is the reason those two legs are
  parked rather than fixed.
