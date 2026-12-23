# Remote develop merge — 2026-12-14

Tree: branch `develop`, local HEAD `a30ffd1f1` (with 81 tracked local changes =
the AB cleanup committed as `8508a3032`), remote `origin/develop @ 7aea5dfa4`
(15 new commits). Machine: Windows native.

## Merge strategy (why not a plain fast-forward)

`git merge-base HEAD origin/develop == HEAD` (0 ahead / 15 behind), but the
working tree carried 81 tracked + 388 untracked local changes, two of which
(`docs/devlog/2026-12/2026-12-08.md`, `-09.md`) collided with remote-added
files at the same paths. A direct fast-forward was refused by git. Steps:

1. Snapshot local work: `git diff --binary` + untracked list + the two
   colliding devlogs under `.git/merge-backup-20261214/` (not committed).
2. Reset tracked files to base, fast-forward HEAD to `origin/develop`, then
   discovered `git apply -3` cannot reconstruct local blobs. Corrected by
   rewinding to the base, re-applying the patch cleanly, and committing the
   local work as `8508a3032`.
3. `git merge --no-ff origin/develop` → 2 real conflicts, both devlogs
   (`2026-12-07.md`, `INDEX.md`). Resolved by keeping BOTH arms' entries
   (R83) and regenerating INDEX with
   `scripts/maintenance/split_legacy_devlog.py --index-only`
   (726 entries / 478 days). Merge commit `5c987f1cd`.
4. The two moved untracked devlogs had disjoint anchors from the remote
   versions; appended the local entries under an explicit merge banner
   (R72: no rewriting of dated docs) and regenerated INDEX again.
   Commit `d9f778b64`.

## Conflicts resolved

| File | Our side | Remote side | Resolution |
|---|---|---|---|
| `docs/devlog/2026-12/2026-12-07.md` | 2 AB perf entries | 1 suite-measurement entry | kept all 3 |
| `docs/devlog/INDEX.md` | 83 Dec entries / 472 files | 73 Dec entries / 475 files | union of entries, regenerated counts |
| `docs/devlog/2026-12/2026-12-08.md` | 9 local anchors | 5 remote anchors | remote body + appended local anchors |
| `docs/devlog/2026-12/2026-12-09.md` | 7 local anchors | 1 remote anchor | remote body + appended local anchors |

`CONTRIBUTING.md`, `src/LBM/LBM_ax/_evolution.py`, `tests/misc/test_ab_traffic_census.py`,
`tests/scalar/test_solid_fv_solver.py` auto-merged; verified by grep that both
sides' changes survive (R21 tombstone + remote lane table; face-flux `if
self.temperature` + remote AA z-closure; census signature; removed setter).

## R81 post-merge gates

- `compileall src tests scripts` exit 0; `check_syntax.py` 0 errors.
- `ruff check src tests`: all passed.
- `ruff --isolated --select F821 src tests scripts`: 11 errors, **all
  pre-existing on `origin/develop`** (verified in a detached worktree at that
  tip) ⇒ zero merge-introduced.
- `test_no_shadowed_definitions.py`: 2 passed.
- `extract_kernel_formulas.py compare <origin/develop worktree> src`:
  `SAME roles A=19 B=19`, exit 0.
- Remote-new gates + local AB gates (serialized, `-m not slow`): 7 PASS,
  1 no-tests (ax z-closure is slow-only); slow gate run explicitly: 2 passed.
- Auto-merged modules (serialized): `test_solid_fv_solver`,
  `test_ab_traffic_census`, `test_solid_fv_axisym` — 3 PASS.
- Slow lane and full suite NOT run; no green claim for them (R59).
