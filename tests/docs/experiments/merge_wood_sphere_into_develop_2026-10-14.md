# Merge gitee/develop@ec91b3bd into the wood-sphere campaign 

Branch: `feat/wood-sphere-comsol-calib` → merge commit `38969575`
Then fast-forwarded `develop` to the same commit and pushed to gitee.

## 1. Topology (proved, not assumed)

```
merge-base(HEAD, gitee/develop) = d3087266        (the campaign's own parent)
HEAD..gitee/develop  = 1 ahead / 2 behind
incoming = ec91b3bd (merge commit) + 9242a8b3 (2D stability-edge round)
```

The incoming round touches **three files**, none of which the campaign touches:

| incoming file | campaign overlap |
|---|---|
| `tests/docs/experiments/lbm2d_historical_review.md` | none |
| `tests/flow/test_lbm2d_channel_stability_edge.py` (new) | none |
| `tests/flow/test_lbm2d_poiseuille.py` | none |

Merge executed with `--no-ff`: **zero text conflicts** (as the disjoint paths
predict).  Per the standing rule, "zero text conflicts" is not accepted as
"the tree is sound" — the gates below were run **on the merged tree**.

## 2. Gates on the merged tree

| gate | reading |
|---|---|
| `compileall(src tests scripts)` | EXIT=0 |
| `ruff --isolated --select F821 src tests scripts` | All checks passed |
| `tests/misc/test_no_shadowed_definitions.py` + `test_merge_orphan_call_scan.py` | 5 passed (19.1 s) |
| A2 header gate `module_role_inventory.py --check` | 40/40 carry `Role:`+`Callers:` |
| `_gbk_print_scan.py` on the campaign's two new scripts | OK (both) |
| campaign guard `tests/core/test_wood_sphere_calib_assets.py` | 8 passed |
| incoming side's changed gate `tests/flow/test_lbm2d_poiseuille.py` + `test_lbm2d_channel_stability_edge.py` | 9 passed (88.9 s) |
| `tests/core` (serialized per-module runner, 64 modules) | 63 modules PASS / no-tests, **1 FAIL** — see §3 |
| tests/core remainder (trange_linear_map_2d/3d, unit_converter, util, yaml_units_si, band_guard, campaign guard) | 84 + 13 passed |
| `tests/misc/test_cad.py` | 3 passed (exit-section crash is the registered environment phenomenon; pytest summary is 3 passed) |

## 3. The one residual failure — pre-existing, A/B-proved, registered

`tests/core/test_taichi_kernels.py::TestSplitScalarBCAccuracy::test_split_temperature_boundary_endpoint`
fails: after 50 steps `T_boundary=nan, total=nan` ⇒
`Total TF.S mass drift nan% exceeds 80% bound`.

**It is not introduced by this merge.** A/B on an isolated worktree at
`d3087266` (the pre-merge tip = `gitee/develop`), with `PYTHONPATH` pinned to
that tree's `src`:

```
$ pytest tests/core/test_taichi_kernels.py::TestSplitScalarBCAccuracy -q
1 failed, 1 passed          # same node, same failure
```

This matches the incoming side's own attribution note (commit `d3087266`):
「test_taichi_kernels 温度边界腿：2D 数值发散 NaN（core/flow 批次），物理专项」.

**Characterisation** (probe `scripts/experiments/probe_split_scalar_bc_inlet_nan.py`,
60-step runs on the isolated tree, first-NaN step / peak |TF|):

| fixture | result |
|---|---|
| dt=1e-5, inlet u=0.1 (the failing test) | NaN @ step 25 |
| dt=5e-6, inlet u=0.1 | NaN @ step 26 |
| **dt=1e-5, inlet u=0.0** | **stable, peak TF = 0.3000** |
| dt=1e-5, inlet u=0.01 | NaN @ step 51, peak TF = 2.3e14 |
| dt=5e-6, inlet u=0.01 | NaN @ step 51, peak TF = 1.1e15 |

So the divergence **requires inlet flow** — it is the LBM2D SPLIT/NEE scalar
boundary reconstruction with a *moving* fixed-value inlet face, not a dt or
velocity-magnitude artefact (both 1e-3 and 1e-4 lattice velocities diverge),
and not a fixture that can be stabilised by re-choosing an operating point
(u=0 makes it vanish, which is exactly the closed-system sibling leg that
passes).  The gate is working and reports a real defect; deleting or loosening
it would be masking, so it stays as-is.

**Not fixed in this merge** (deliberate): a solver-path fix belongs to a
2D scalar-BC physics专项, not to a merge commit — the same boundary the
incoming side drew.  The defect is now characterised (the table above is the
reproduction recipe), which is the part this campaign could add.

## 4. What was pushed

`gitee develop` ← `feat/wood-sphere-comsol-calib` (fast-forward,
`d3087266..38969575`).  The github remote has no credentials in this
environment, so only gitee was updated.
