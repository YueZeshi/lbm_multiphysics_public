# ax slow-lane test audit  — 15 red modules, classified

Branch `develop` @ `3cb032cd`. Scope: `tests/axisym`, **slow lane included**.

## 0. Why this audit existed

The default lane collects **206 of 553** ax items (347 deselected = 62.7 %).
Everything below lives in the part nobody runs. That is where "stale test" stops
being an opinion: a leg can sit red for months because no lane collects it.

> **驱动器已退役（2026-12-01）**：`scripts/experiments/run_modules_isolated.py` 已删除。
> 它存在的唯一理由是不用 `capture_output`（当年 `text=True` 按 GBK 解码把某个模块卡了
> 27 min），而 `scripts/run_tests_serialized.py` 现在显式 `encoding="utf-8",
> errors="replace"` 且带崩溃隔离/重跑/耗时表 —— 两个驱动器 = 两套行为。下面命令里的
> 那个路径请换成 `python scripts/run_tests_serialized.py --lane every`。

**Method.** `scripts/experiments/run_modules_isolated.py` runs one module per
process (the repo rule: ~9 accumulated Taichi solvers in one process crash on
kernel launch). Each of the 15 red modules was then re-run on an isolated
worktree at **`9207d0e3`** — the develop tip from before this session — with the
same interpreter, marker and driver. That single comparison splits "pre-existing
rot" from "introduced", with evidence instead of argument.

Result: **11 red before this session, 4 introduced.** Nothing in the 11 is
attributable to anything done after `9207d0e3`.

## 1. A mechanical sweep that found nothing

`scripts/experiments/dead_symbol_census.py`: every name `src/` defines vs every
name the tests reference, minus builtins / stdlib / site-packages / test-local.
**0 modules** reference a name `src/` no longer has.

⇒ The rot is **not** "calls a deleted function". It is "calls a function that
still exists but no longer does what the test assumes". No static scan finds
that class; only running the lane does.

Also measured: **no XPASS** anywhere in the slow lane, so no `strict=True`
xfail has flipped — that whole class of staleness (a gate whose defect got
fixed, silently blocking coverage) is clean here.

## 2. Resolved this pass (3 modules, 13 legs)

### `test_ax_pyro_mass_tcalib.py` — **4 red -> 4 passed**
The whole module tested `pyroMassSourceTCalib`, which was **retired
as physically wrong**: "a fitted multiplier whose sign is OPPOSITE to the
ideal-gas volume response it claimed to implement, and it broke the
species/continuity mass identity." Four legs asserted "the multiplier scales
injection by T/T_ref" — i.e. they pinned the behaviour of a defect.

Replaced with a **retirement gate** in the shape of
`test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so`: the setter
refuses, the message names the removal date **and** the replacement
(`flowProperties.gasState.referencePressure`), the loader refuses the config
key with the same specificity, and the refusal is not a generic unknown-key
complaint. Coverage of the *replacement* lives in `test_ax_pyro_mass_source.py`
and is not duplicated.

### `test_ax_pyro_mass_source.py` — **4 red -> 25 passed**
Four plain-format sites, all dead for the same reason (plain removed, so `_solver(plain=True)` raises before each assertion):

| site | action |
|---|---|
| `test_the_switch_is_refused_where_there_is_no_consumer[plain]` | **deleted** — its referent is *vacuous*, not merely broken: with plain gone there is no consumerless format left to refuse |
| `("plain", None, False)` row of `test_config_switch_lands_or_warns_loudly` | dropped; three strict rows stay |
| `("plain", False)` row of `test_the_post_stream_kernel_dispatches_only_on_strict` | dropped; the surviving row pins the half that still exists |
| `test_the_scalar_zero_fill_half_runs_for_plain_too` | **deleted**, with the gap registered (below) |

Plus the dead `plain=` keyword removed from the `_solver` helper, so the module
cannot drift back into a state where a plain leg reads as live coverage.

⚠ **Registered coverage gap from that last deletion.** The deleted leg proved
the fused launch's scalar zero-fill half runs even when the pyro half does
not — it used a plain case as the witness. That property is still real and is
now **unguarded in this module**. Re-witnessing it needs a second format whose
pyro half is off, and none exists. Do not fabricate a witness by re-adding a
format; the guard belongs on the dispatch itself.

## 3. Introduced by the merge, not by this session (4 modules)

All four are green at `9207d0e3` and red now. `test_ax_strict_multiphysics_conservation`
was bisected to a single commit:

```
9207d0e3  (develop before this session)   13 passed
313f2285  ax BGK omega cap                 13 passed      <- ruled out
8bc846d3  visco 3*visco/rho -> visco      3 failed, 10 passed
e415135f  (pure remote tip)               3 failed, 10 passed
```

`8bc846d3` is "fix(ax): kinematic-viscosity convention", from the other
development line. The same root cause plausibly covers
`test_guo2009_porous_brinkman_bounds` (2.12 % against a 2 % gate on the high-drag
plug limit — computed from drag, i.e. exactly what that commit rescaled) and the
two other porous reds. **Not adjudicated here**: it is a physics-vs-gate
conflict, and neither relaxing the gates nor reverting the commit is mine to
choose.

## 4. Pre-existing rot in the never-run lane (7 modules) — registered, not touched

| module | failure character | why it is not a stale-gate call |
|---|---|---|
| `strict/test_guo2009_porous_brinkman_profile.py` | analytic Brinkman profile | numeric assertion against theory |
| `strict/test_guo2009_porous_darcy_range.py` | 4 legs, drag/velocity hook matrix | numeric |
| `strict/test_guo2009_porous_source_channel.py` | zero-net-source ring-mass drift | numeric |
| `strict/test_guo2009_porous_source_channel_thermal.py` | 2 legs, enthalpy at production lamR | numeric |
| `strict/test_rong2010_forchheimer_four_format.py` | steady ratio, wall projection | numeric |
| `test_ax_exchange_scalar.py` | Dirichlet Bessel bounded | numeric |
| `test_ax_solid_k_species.py` | `alpha` drifted 1.084e-07 -> 2.168e-08 (a factor of 5) | numeric drift, **not** wording |

Plus one wording-drift case kept separate on purpose:

* `test_ax_format_hygiene.py::test_darcy_high_rejects_paths_where_the_lane_cannot_act`
  — "Regex pattern did not match". The gate matches on a **message string**; the
  message has since been reworded. Which wording is canonical is a decision, and
  "loosen the regex" is exactly the reflex to refuse.

## 5. The lesson worth keeping

Every fix in §2 was a **removal of a claim about a format that no longer
exists**, not a relaxed tolerance. Every module in §3/§4 asserts something
numeric that moved, and none of those were touched — a numeric assertion that
has drifted is a question about the solver, not about the test.

The trap this audit walked into, twice:

1. A first patch script anchored on a run of box-drawing characters, mismatched,
   and **aborted before writing anything**. The symptom was "the fix did not
   work" — a silent no-op that reads exactly like a failed fix. All anchors are
   now located by content.
2. A `Get-Content | Set-Content` round-trip on a UTF-8 test file **corrupted its
   CJK** through the GBK console; it surfaced as an unterminated f-string 433
   lines later. Restored from HEAD and redone in Python. Third occurrence of
   this in the session, all times on a file containing CJK.

## 6. Registered, not done

* `8bc846d3`'s physical ruling (§3) — the only thing that can clear 4 modules.
* The scalar zero-fill dispatch witness (§2) — a real gap, no witness exists.
* The 7 numeric-drift modules (§4) — each needs its own measurement before any
  decision.
* `test_ax_h300_of_compare::test_archived_sweep_rereads…` (from the previous
  turn): a true alarm about an incomplete archive, deliberately left red.

## 7. Reproduce

```powershell
python scripts/run_tests_serialized.py tests/axisym --lane every   # 原 run_modules_isolated.py
# attribution: same driver on an isolated worktree at the parent commit
git worktree add --detach _tmp/base 9207d0e3
python scripts/run_tests_serialized.py <the red modules> --lane every
```