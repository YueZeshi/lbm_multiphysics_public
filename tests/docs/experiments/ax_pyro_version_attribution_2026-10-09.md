# ax 热厚颗粒热解：这一批版本变更里，哪一个真的动了结果（四树 × 50 000 步归因）

Date:.  Branch `develop`.
Instrument: `scripts/experiments/ax688_pyro_long_canary.py` (new).
Case: `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt_ab1.yaml` --
the ax thick-particle pyrolysis flagship (53 x 300 = 15 900 cells, DX = 1 mm, DT = 5e-3 s,
`Re`-bearing carrier 0.01 m/s -> u_lu = 0.05, inlet on the `down` face / `outlet_pressure` on
`up`, `surfaceAreaMode: analyticSphere`, solid `thermalDiff: type: constant`,
`porousModel: darcy-high` + `darcy: 6.0e10`, kappa(T) on the fluid).
Supersedes the reading timeliness of `ax_thick_particle_darcy_high.md` (see the
banner added there).

## 0. Answers

1. **Only ONE thing in this batch moves the ax thick-particle pyrolysis result: the per-family
   radial-FV substep booking fix** (`31fc35e6`, from `feat/ax-idealgas-expansion-source`).
   Without it the gas ledger reads **119-136 %** of its initial inventory for the whole run --
   the tree manufactures carrier/gas mass -- and the particle burns roughly **2x too fast**
   (at t = 250 s: 36.7 % of the solid left against 68.7 % with the fix).
2. Its sibling in the same batch, the **analytic-sphere radiation area fix** (`e51b55f7`),
   moves the early flow/thermal transient (u_max at t = 25 s: 0.08047 -> 0.13985) but leaves the
   ledger and the burn-out trajectory essentially where they were (gas 119.6 % vs 118.8 % at
   t = 250 s).  So it is a *second-order* effect on THIS case, not the mechanism of the defect.
3. **Everything else in the batch is bit-neutral on this case, measured**: my whole session
   (ax z-face Zou-He closure dispatch, 3D NEBB table, the 2D/3D audits) and the remote's
   TODO#1-#9 refactor contribute **exactly zero** -- bit-identical on all 11 checkpoints from
   t = 0 to t = 250 s.
4. **The current version is the more correct one on this case**, and the reason is checkable:
   its gas ledger closes around 100 % where the previous develop ran 20-36 % high, with no
   other change needed to explain it.

## 1. Method, and the three instrument bugs found on the way

The line of work's standard canary is `cli --verify`, and it is **capped at 10 000 steps**
(`n_steps = min(n_steps, 10000)`, `run/runner.py:667`) -- t = 25 s at DT = 5e-3 s, while the
anchor this family quotes (te10) lives at t ~ 250-400 s.  The ledger is not verify-only,
though: `_print_diagnostic` and `_species_mass_totals` are module-level functions in
`LBM.run.runner`, so a plain runner plus those two calls reproduces the verify line exactly at
any length.  The new instrument does that.

**It is calibrated against the verify anchor**: at index 5000 it must print
`u_max=0.08066  T_c=661K  ... gas=16143.5 [99.65%]` for the current tree, digit for digit.

Three bugs of my own were caught by that calibration, each of which would have produced
confident wrong numbers:

1. **Path shadowing**: the script inserted its own tree's `src` on `sys.path` before the
   caller's `PYTHONPATH`, so every worktree leg silently ran the MAIN tree's code (the log line
   `[canary] LBM from D:\YZS\lbm\src\LBM\__init_.py` gave it away on a leg that was supposed to
   be tree B).  Fixed by removing the insert; the `LBM from ...` line is the guard.
2. **A missing ramp**: `_run_verify` calls `self._apply_ramps(lb)` before every step; the first
   version did not.
3. **A one-step sampling offset**: `_run_verify` prints at the TOP of the iteration whose index
   is a multiple of 5000 (i.e. after index+1 steps), the first version printed after `n` steps.
   Because `u_max` is a ~1 % transient quantity it read 0.08136 instead of the anchored 0.08066,
   while the ledger -- insensitive at the printed precision -- matched anyway.  **A canary
   validated on the ledger alone would have carried this offset unnoticed.**

## 2. Four trees, one config, 50 000 steps (t = 250 s)

Each leg is one process, each verified to import its OWN `src/LBM` (the `LBM from` line).

| leg | tree | what it contains | u_max | T_c [K] | wood | tar | char | solid [%] | **gas [%]** |
|---|---|---|---|---|---|---|---|---|---|
| **B** | `9336ed58` | develop before the branch | 0.09551 | 679 | 17 616 | 1 847 | 5 406 | 36.73 | **119.56** |
| **F** | `e51b55f7` | + sphere-area fix only | 0.09532 | 679 | 20 224 | 1 769 | 5 736 | 37.68 | **118.76** |
| **G** | `31fc35e6` | + per-family booking fix | 0.09615 | 675 | 84 864 | 2 819 | 1 494 | 68.71 | **99.98** |
| **C** | `f5513bc9` | current develop (G + remote refactor + my repairs) | 0.09615 | 675 | 84 864 | 2 819 | 1 494 | 68.71 | **99.98** |

**C is bit-identical to G on all 11 checkpoints** (t = 0, 25, 50, ... 250 s) -- and so is the
current tree to the branch tip.  **B and F are also mutually close** (gas 119.6 vs 118.8 %,
solid 36.7 vs 37.7 %), which is the reading that localises the defect to the booking fix.

The ledger's whole trajectory separates the two physics cleanly -- gas inventory relative to
its t = 0 value:

| t [s] | 25 | 50 | 100 | 150 | 200 | 250 |
|---|---|---|---|---|---|---|
| **B** (no fix) | 130.61 | 133.74 | 135.63 | 131.90 | 124.06 | 119.56 |
| **F** (sphere only) | 131.66 | 134.96 | 133.58 | 132.52 | 124.81 | 118.76 |
| **G/C** (both) | 99.65 | 97.29 | 96.16 | 95.55 | 96.17 | 99.98 |

## 3. Reachability: why the rest CANNOT matter here (and the measurement agrees)

| change in this batch | this case's config | verdict |
|---|---|---|
| ax z-face Zou-He closure dispatch (mine) | `down: inlet`, `up: outlet_pressure` -- the standard orientation, so the fix executes the textually UNCHANGED branches | unreachable; B == A bit-identical (10 000-step canary) |
| solid-k `derivedK: solidFraction` repair (mine) | solid `thermalDiff: type: constant` -- the whole DERIVED branch, matrix-density denominator included, is never entered | unreachable; and **no config in the repo arms that flag** (grep empty), matching its new no-op + retirement note |
| 3D NEBB opposite-table fix (mine) | 3D-only path | not this format |
| 2D boundary work (mine) | 2D-only path | not this format |
| remote TODO#1-#9 refactor | extraction / renames / an enum consolidation that kept a compatibility alias (`BC_FLOW.outlet is BC_FLOW.outlet_pressure`, member value 2) | measured zero: C == G on all 11 checkpoints |
| per-family radial-FV substep booking (branch) | fluid is `thermalDiff: derived` -> radial substeps armed | **the one that moves it** |
| analytic-sphere area by cell volume (branch) | `surfaceAreaMode: analyticSphere` | on-path; second-order here (F vs B) |

## 4. Is the current version the most correct?

**On this case, yes, on evidence**: the pre-fix tree *creates* gas mass (a ledger above 100 %
of the initial inventory while the only inflow is a fixed-velocity carrier) and burns the
particle twice as fast; the fixed tree closes the ledger around 100 % and the burn-out follows
the family's own OF-anchored lane.  Nothing in the merge does anything else to it.

Three bounds, stated:

* **My canary reaches t = 250 s**, not the 1200 s of the production leg, and it is the *ledger*
  and *inventory* reading, not te10.  The te10 anchors (255 / 280 / 402 s) transfer only because
  **C == G bit-identical** means develop now carries exactly the branch tip's physics for this
  case; they are not re-measured here.
* The batch contains ONE more thing I did not bisect: `6a593ab8` (sampler field names
  `TF`->`TF.S`) touches only the two *jet-bed* configs, so it cannot be on this case's path --
  but that is a reachability argument, not a run.
* The family's own registered open item stands: the 3D p7cal leg blows up at t = 131 s
  (limiter + thermal runaway), by the branch's own report.

## 5. Instrument findings, registered

* **`cli --verify` cannot look past t = 25 s** at this DT (hard cap in `run/runner.py:667`).
  The new canary exists for that; it is calibrated against the verify anchor, so the two agree
  where they overlap.
* **`_run_verify` dies with a GBK `UnicodeEncodeError` at the very end** of every run: its last
  line is `log.info("  Status: %s", "✅ PASS" ...)` (and the `❌`/`³` in the same function), and a
  Windows console or a redirected stream is GBK.  The four-leg canary first run reported
  `exit=0` with no final status because of it; `PYTHONIOENCODING=utf-8` works around it.
  **The repository's `_gbk_print_scan.py` cannot see this**: it scans `print` arguments,
  `help=`, `description=`, `epilog=` and `raise` messages, but not `logger.*` calls.  That is a
  coverage gap in the gate, not in this report -- the fix is either sanitising those literals or
  extending the scanner to logging calls.
* Float-precision note for whoever repeats this: the ledger prints to 0.1 absolute, so a
  one-step sampling offset is *invisible in the ledger* and visible in `u_max`.  Calibrate on
  `u_max`.

## 6. Gates, files

Added: `scripts/experiments/ax688_pyro_long_canary.py`,
`tests/docs/experiments/ax_pyro_version_attribution.md`.
Edited: `tests/docs/experiments/ax_thick_particle_darcy_high.md` (a timeliness
banner: its canary numbers are bound to `170214b2`, an ancestor of the branch tip, i.e. the
pre-fix state).
`compileall src tests scripts` EXIT=0; `ruff --isolated --select F821,E9` all passed;
`_gbk_print_scan` on the new script 0 hits.
