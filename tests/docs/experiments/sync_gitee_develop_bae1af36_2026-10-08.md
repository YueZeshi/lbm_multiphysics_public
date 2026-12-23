# Sync `gitee/develop@bae1af36` — merge verification 

Branch `feat/ax-shell-heat-input-chain`, worktree `_tmp/tenet2`.
Merge commit **`1d8dcf29`**.

## Divergence, established before merging

| | |
|---|---|
| merge-base | **`ab802568`** (= this branch's previous sync point) |
| this branch ahead | **28** |
| `gitee/develop` ahead | **95** |

So this is a genuine two-sided divergence, not "purely behind": both sides added
commits on top of `ab802568`.  `merge-tree --write-tree` preview reported a clean
tree (`f484e7d6`) with **zero conflict markers**, and the merge itself produced
**0 unmerged paths**.

The remote's 95 commits are the ax variable-sound-speed round (`cs^2 = theta/3`),
the volume-source projection, the TDW audit and a large pyrolysis/parity doc
batch.  **The textual cleanliness is not the interesting part**: those commits
touch `_flow.py::_source`'s prefactor (`3.0` -> `3/theta`) and `_macro_local`'s
geometric terms -- precisely the two sites this branch has been measuring by
knock-out for six rounds.  So the merged tree was re-measured rather than assumed.

## Static layer (all on the merged tree)

| gate | reading |
|---|---|
| `compileall src tests scripts` | **EXIT=0** |
| `ruff --isolated --select F821 src tests scripts` | **All checks passed** |
| `tests/misc/test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py` | **5 passed** |
| A2 header inventory | **40/40 carry `Role:` + `Callers:`** |
| A2 header audit | every identifier named in a header block is live |
| `ast_docstring_only_diff.py gitee/develop` | `CODE CHANGED=4, UNCHANGED=36` |

The four flagged files are **exactly** the ones this branch changed in executable
code among the 40-module A2 set (`LBM2D/_evolution.py`, `LBM_ax/_evolution.py`,
`LBM_ax/_io.py`, `LBM_ax/_slbm.py`).  This branch changed six src files in total;
the other two (`common/_ibm.py`, `util/constant.py`) are outside that gate's
scope, which is why they are not listed.  **No merge-induced code drift.**

## This branch's gates, on the merged tree

| gate | pre-merge | merged |
|---|---|---|
| `test_ax_aa_lane_parking_gate.py` | 5 passed | **5 passed** |
| `test_ax_axis_face_bc_refusal.py` | 6 passed / 86.66 s | **6 passed** / 393.94 s |
| `test_ax_bgk_omega_bound_advisory.py` | 4 passed / 35.44 s | **4 passed** / 213.25 s |
| `test_ax_rest_state_is_a_fixed_point.py` | 3 passed / 16.93 s | **3 passed** / 318.14 s |

⚠ The wall-clock column grew 4-6x.  **Cause not established.**  No stray load was
present (two python processes, one at 1.1 s CPU), so the leading explanation is
cold JIT caches / larger kernels after the src change, but that is a hypothesis
and **no A/B was run** to confirm it.  Recorded, not concluded.

## The semantic check: this branch's measurements are BIT-IDENTICAL after the merge

Re-run on the merged tree, against the pre-merge readings:

| measurement | pre-merge | merged |
|---|---|---|
| rest state, nu = 0.2, `u0r` after 1 step | `-3.333333334839e-01` | **`-3.333333334839e-01`** |
| rest state, nu = 0.2, stored `u_r` | `-1.075120e-10` | **`-1.075120e-10`** |
| instability onset, nu = 0.4, force off | diverges at step **477** | diverges at step **477** |
| blow-up state (max abs u_z, max abs u_r) | `2.615e-01`, `3.000e-01` | `2.615e-01`, `3.000e-01` |
| rho blow-up magnitude | `8947416823...e+...` | identical digits |

So the remote's theta-scaling is **exactly neutral at theta = 1** on this
branch's fixtures, and the six-round axis-mode investigation survives the merge
unchanged.  That is the check the merge actually needed.

Also verified: the remote did **not** touch `tests/axisym/strict/test_guo2009_aa_*`
(`git diff --name-status ab802568..gitee/develop -- tests/axisym/strict/` is
empty), so this branch's AA un-parking is intact -- the parking gate still reads
**9 modules / 20 legs**, with the same 5 slow-marked modules.

## The remote's own gates, re-run on the merged tree

| gate | reading |
|---|---|
| `tests/axisym/test_ax_zface_mirror.py` | **2 passed** / 76.93 s |
| `tests/axisym/test_ax_pyro_volume_projection.py` | **13 passed** / 64.35 s |
| `tests/axisym/test_ax_conduction_analytic.py` | **2 passed, 2 xfailed, 2 warnings** / 184.02 s |
| `tests/misc/test_conduction_oracle_single_copy.py` | **13 passed** / 17.53 s |
| `tests/axisym/test_ax_variable_sound_speed.py` | **1 failed, 2 passed, 2 xfailed** |

The two warnings in `test_ax_conduction_analytic` are this branch's BGK omega-bound
advisory firing on that module's two sub-floor direct `visco` assignments -- the
expected behaviour, and the same reading as before the merge.

**The one red is INHERITED, not caused by the merge.**  Isolated-tree A/B
(`git archive gitee/develop src tests pyproject.toml`, `LBM from ...devtree\src`):

```
test_ax_variable_sound_speed.py::test_uniform_temperature_off_reference_drives_no_flow
  remote tree : 1 failed, 2 passed, 2 xfailed   (143.17 s)
  merged tree : 1 failed, 2 passed, 2 xfailed   (119.40 s)
```

Identical leg, identical counts.  It is also consistent with the remote's own
commit messages, which record the uniform-theta residual as unresolved and
unarchived ("the uniform-theta residual is a MASS violation concentrated on the
AXIS ROW ... the axis-local residual remains fatal").  It is **left alone**: it is
their live research item, not this branch's to fix.

## Not done

* No full ax fast-lane run on the merged tree.  The last recorded full-lane
  reading on this branch's ancestor was PASS 44 / SKIP 56 / FAIL 1 over 101
  modules (~2h53m, 77 % of it one module), and the remote added 7 modules.  A
  full-lane reading of the merged tree is **not** claimed here.
* The 4-6x wall-clock growth above is unexplained (hypothesis recorded, no A/B).
