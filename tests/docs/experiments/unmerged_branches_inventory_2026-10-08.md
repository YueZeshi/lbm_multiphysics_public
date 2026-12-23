# Unmerged local branches: a read-only inventory 

Requested: "check and then sync the other branches' changes, make sure develop is up
to date".

**What was done: nothing was merged.**  This is a read-only inventory, because every
candidate conflicts and several conflict in physics-critical files.  Merging stale
branches into `develop` is irreversible and can silently change the solver, so the
decision belongs to whoever owns each line -- this document is what that decision
needs.

## 1. The sync question is already answered

```
local  develop : 7a833b4d
gitee  develop : 7a833b4d
ahead/behind   : 0    0
```

`gitee/develop` is the **only** develop branch.  `github` has none; `usb` has four
ancient refs (`AApattern`, `doc`, `master`, `v20251230`) all with `ahead = 0`.  All 17
key commits of this session were verified individually reachable from `gitee/develop`
(`git merge-base --is-ancestor`, all YES).

So "sync to gitee/develop" was already complete before this document was written.

## 2. What `develop` does NOT have

Twelve local branches carry commits absent from `develop`.  `git cherry` separates
"already merged by content" from "genuinely missing" (patch-id, not hash):

| branch | missing | already | behind | conflicts |
|---|---|---|---|---|
| `feat/batch-ax` | 16 | 0 | 224 | **6 core files** |
| `feat/ax-strict-coupled` | 18 | 0 | 1137 | 5, incl. `_core.py` |
| `feat/ax-drag-expint-default` | 13 | 0 | 341 | **2 files** |
| `feat/3d-biomass-fixedbed` | 6 | 0 | 1135 | **`.gitignore`, `src/cli.py` only** |
| `MLUPS_test` | 5 | 0 | 2427 | `LBM3D/_core.py`, `util/flag.py` |
| `SRLBM` | 3 | 0 | 2434 | `pyproject.toml`, `uv.lock` |
| `perf/ax-step-noop-launches` | 1 | 0 | 186 | `_evolution.py`, one test |
| `refactor/ax-naming-lint` | 1 | 0 | 268 | 6 files |
| `feat/ax-remove-drho-cap` | 1 | 0 | 347 | `_species_diffusion.py`, one test |
| `diag/radiation-trace` | 1 | 1 | 2254 | `LBM2D/_collision.py`, `cli.py` |
| `DPM` | 1 | 0 | 2390 | `LBM3D/_core.py` |
| `master` | 0 | 0 | 2429 | `examples/2D/pyrolysis/config.yaml` |

`master` has **nothing missing** -- its `ahead = 3` commits are ancient
(`Add GPUtil and cpuinfo package`, `merge usb master`) and `git cherry` finds no patch
of value.

## 3. The value is real, and it is NOT in develop by content

For the most substantial candidate, `feat/batch-ax`, the work was checked against the
live tree rather than against hashes:

* distinctive markers (`flowProperties` shape collapse, `basic.axisym` value-range,
  config census, value-range guarantee) -- **0 hits** in `src/LBM/config/_config_loader.py`
  and `src/LBM/app.py`;
* the files it adds do not exist: `scripts/experiments/ax_config_census.py`,
  `scripts/experiments/ax_census.py`, `tests/misc/test_config_value_range.py`,
  `tests/misc/test_flow_leaf_value_range.py` -- all absent.

What it adds is a set of **config-validation instruments**, i.e. the class of gate that
catches "a value the loader silently ignores":

```
scripts/experiments/basic_section_key_parity.py   + tests/misc/test_basic_section_key_parity.py
scripts/experiments/bc_flow_bc_surface_probe.py
scripts/experiments/cfg_axisym_neutrality_scan.py
scripts/experiments/cfg_axisym_value_domain_probe.py
scripts/experiments/cfg_bare_truth_census.py
scripts/experiments/cfg_flow_properties_surface_probe.py
tests/axisym/test_ax_naming_lint_gate.py
```

`feat/ax-drag-expint-default` is the same line of work: its 13 commits are a subset of
`feat/batch-ax`'s 16, and it is the *cheaper* of the two to merge -- **2 conflicting
files instead of 6**.

## 4. Two branches should probably NOT be merged

* **`feat/ax-strict-coupled`** (18 commits).  Its own subjects declare it unfinished:
  `[WIP]`, `diverges, WIP`, `NaN under debug`, `NaN: all alphas`, and the structural
  verdict `g-hat open-z incompatible`.  It conflicts in `_core.py`, `_evolution.py`,
  `_flow.py`, `_io.py` and `CONTRIBUTING.md`.  This reads as an abandoned exploration whose
  value is its *conclusions*, which belong in a report, not its code.
* **`master` / `DPM` / `MLUPS_test` / `SRLBM`** (2390-2434 behind).  Build-file and
  3D-core conflicts from lines that diverged thousands of commits ago.

## 5. The conflicts that matter

`feat/batch-ax` conflicts in exactly the files where a careless merge changes physics:

```
src/LBM/LBM_ax/_chemical.py
src/LBM/LBM_ax/_evolution.py
src/LBM/LBM_ax/_flow.py
src/LBM/LBM_ax/_io.py
src/LBM/LBM_ax/_step_sources.py
src/LBM/config/_config_loader.py
```

This repository's history has that accident on record -- a merge with zero textual
conflict that moved a whole role's implementation (the
`extract_kernel_formulas.py compare` gate was added for it), and a merge whose only
fatal delta was a deleted import (`NameError: name 'BC' is not defined`).  So a merge
here needs, at minimum:

1. `compileall(src tests scripts)` -- syntax;
2. `ruff --select F821` over the whole tree -- names;
3. the full ax fast lane on the merged tree;
4. the other line's new gates re-run on the merged tree;
5. a bit-level A/B if any conflict lands inside a kernel body.

## 6. Recommendation, in cost order

1. **`feat/3d-biomass-fixedbed`** -- 6 commits, conflicts only in `.gitignore` and
   `src/cli.py`, i.e. no physics.  Cheapest real value: a 3D fixed-bed pyrolysis case
   plus two reports.
2. **`feat/ax-drag-expint-default`** -- 13 commits, 2 conflicting files, and it is the
   subset of `feat/batch-ax` that carries the config value-range hardening.
3. **`feat/batch-ax`** -- the full 16 including the census tooling, at the cost of 6
   core-file conflicts.
4. **Everything else**: leave, or take only the *conclusions* as a report.

**Nothing was merged here, and no branch was modified.**  The inventory above was
produced with `git cherry` (content) and `git merge-tree --write-tree --messages`
(preview), neither of which touches the working tree or any ref.
