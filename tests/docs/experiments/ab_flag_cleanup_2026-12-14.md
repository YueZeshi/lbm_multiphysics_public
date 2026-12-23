# AB flag/branch cleanup — 2026-12-14

Tree: `develop @ a30ffd1f1` + dirty working tree (the 12-08 fused-stream / ping-pong /
auto-block-dim WIP). Machine: Windows native. No GPU timing was taken this round.

## What changed (bitwise-neutral, verified)

1. **3D `_ab_scalar_collide_source`: redundant MRT guard collapsed.** The source
   injection was wrapped in `if ti.static(not MRT) or ti.static(k != 0 and not MRT)`
   followed by an identical inner `if ti.static(not MRT)`. Both predicates reduce
   to `collision_model != MRT`; the outer one was compiled into the kernel for no
   reason. Now a single guard. R13 checked: 2D has no second guard (`grep` of
   `LBM2D/_flow.py` found none), so no third-arm edit was needed.

2. **2D/3D AB: empty NEE BC-tail host launch skipped in all-periodic pure flow.**
   In that subset every face/corner call in `boundary_condition_nee` is compile-time
   skipped (3D `_boundary.py:145/170/195`, `:235-240`; 2D `_boundary.py:408-449`)
   and `sync_macro_from_f` / `_sync_macro_faces` guard all planes on `!periodic`.
   The kernel is kept intact (R12); only the host call is gated. ES/REG/BOUZIDI and
   temperature/chemistry keep the launch (their face helpers have no periodic
   guard). ax is not touched — it uses the strict Guo BC pipeline (R40), not this
   tail (R13 registration).

## Verification

`scripts/experiments/ab_empty_launch_bitwise.py --tree <pre|post> ...` runs the
same 30-step pure-flow case on a snapshot of the pre-edit `src` and on the current
tree, four legs (2D/3D × all-periodic/one-wall). All four field SHA-256 digests
(`rho`, `v`, selected `f_comp`) are **identical**; all legs are finite and the
wall leg has non-zero `peak_u` (R70 liveness: the gate does not suppress a real BC
launch).

Evidence: `ab_empty_launch_pre_2026-12-14.json` / `..._post_...json`.
Gates: `tests/misc/test_ab_empty_launch_gate.py` (4 legs + 3 mutation legs),
`test_ab_pingpong_structure.py`, `test_closed_optimization_directions.py`,
`test_sync_macro_boundary_only_3d.py` — 15 passed.
`ruff`, `scripts/check_syntax.py`, `scripts/check_doc_links.py` all clean.

## What was NOT removed, and why (no silent contract changes)

| Candidate | Class | Why it stays |
|---|---|---|
| `LBM_AB_PINGPONG` / `_ab_pp_active` / `do_copy` | legitimate opt-in | 1.17–1.24× measured, periodic fields bitwise, NEE few-ulp band; default-OFF pinned by `test_closed_optimization_directions.py:70-76`. Removing it deletes a measured optimization (R86). |
| `FORCE_COPY` (`LBM_AB_PINGPONG_COPY`) | test-only | Default-OFF pinned by the same gate; used as the split-kernel control arm in `scripts/experiments/ab_pingpong_*`. Removing it needs the A/B arms replaced first. |
| `LBM_GPU_BLOCK_DIM` / `_AB_FLOW_AUTO_BLOCK_DIM` | GPU perf only | 3D AB 74.9→90.2 MLUPS; CPU no-op by design; gate `lbm3d_block_dim_bitwise_ab_*`. |
| `LBM_STEP_SYNC_INTERVAL` | host cadence | Removing `ti.sync()` measured 3D −25 % and L12 says it is intentional. |
| `guo_shift=False` | **REMOVED** (was physically wrong, 0.23076·g) | Setter now tombstone-raises with "was removed"; kernel reads deleted in 2D/3D/SLBM; IBM weight no longer reads the flag (ax `r_field` discriminator). R86 legs flipped to assert-raise. Verified 21 passed + arity/syntax/ruff/doc-links. |
| `solid_conduction_face_flux` default OFF | **REMOVED** (was must-on for correctness, L23) | FV is now unconditional for AB thermal; setter is a tombstone raising "was removed"; `solidConduction: temperature` raises; `faceFlux`/absent key only carry the floor. 17 wallBC configs migrated (key dropped), 1 probe config switched periodic thermalSolid faces to zeroGradient. Gates 20 passed + ax FV leg; physics intentionally changed (old operator moved heat uphill). |
| 3D inlet-flowrate PI gains | dead (gains never assigned) | `tests/core/test_inlet_flow_control_is_not_wired.py` deliberately pins the deadness with a user ruling "do not retire the fields yet". |
| `_pres_source_momentum` (3D, no kernel consumer) | dead stored value | Part of the shared `pressureSourceMomentum` config contract (2D/ax consume it); removing the 3D field breaks `test_basic_key_registration`. |
| `REAL_RADIATION` / `P1_APPROACH` enums | placeholders | Already loud-fail via `NotImplementedError`; removing them would downgrade the error to "unknown enum". |

## Remaining memory/perf candidates (need a separate decision)

- Dense `f`/`F` AOS mirrors: 152 B/cell resident in 3D (76 MiB @ 128×64×64),
  used only for checkpoint export/restore. Dropping them saves memory and one
  export kernel, but `s.f` is public API read by four tests and likely user
  scripts (R16 requires a full call-site scan); the change also mirrors to 2D
  (R13). Not done here.
- Copy-mode F→f population pass (364→212 B/cell, 161.5→191.8 MLUPS) is only
  reachable via the opt-in `LBM_AB_PINGPONG=1`; the 2026-12-09 decision A kept
  the default off because `f_comp` canonicality is a user-visible contract.
- `wall_mask`/`solid` reads in collide: unproven, needs a decisive A/B; the
  analogous `solid[ip]` hoist was measured and rejected (devlog 12-08).

## Update (same session): memory change executed

- Dense `f`/`F` AOS mirrors REMOVED in 2D/3D (was 152 B/cell in 3D, 72 B/cell in 2D). Replaced by `_SoAFieldView` over `f_comp`/`F_comp` preserving `s.f`/`s.F` and the `f_k`/`F_k` checkpoint keys; 3D `sync_f_mirrors` kernel deleted. Dense+sparse checkpoint roundtrip bitwise; full checkpoint/pingpong/bitwise gate set 46 passed, 6 deselected.

## Final verification (same session, develop @ a30ffd1f1 + working tree)

- Static: syntax 0 errors; ruff src+tests clean; doc-links 2584 tokens / 71 known / all resolve; 3D arity scan 203 ti funcs / 0 mismatches.
- Structural gates: 26 passed (empty-launch, ping-pong, closed directions, inlet-flow deadness, conduction scope).
- Serialized fast lane (8 touched modules, -m 'not slow'): PASS 8 / FAIL 0 (359 s, 8 processes).
- Checkpoint/mirror gates: 46 passed / 6 deselected (1330 s). FaceFlux ax: 7 passed (134 s).
- Earlier bitwise A/B (empty-launch cleanup): 4/4 legs identical, all finite. Memory change: dense+sparse checkpoint roundtrip bitwise (agent smoke, 4x4x4 and 13x6x5).

R59 lane note: slow lane and full suite were NOT run this round; no green claim for them.
