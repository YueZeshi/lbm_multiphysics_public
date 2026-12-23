# DEM gate readings — 2026-11-30
> 路径迁移说明（2026-12-01）：本文为历史读数，文中 `src/LBM/DEM` / `python -m LBM.DEM` 为迁移前路径；现行路径为 `src/DEM` / `python -m DEM`（正文按 R72 不回写）。

- tree: `D:\sylvain\projets\lbm_multiphysics`, branch `develop`, base commit `c6c5525d5` (work tree dirty: the DEM work itself is uncommitted)
- machine: Windows 11, CPU only, single thread (`OMP_NUM_THREADS=1` … `TI_CPU_MULTI_THREAD=0`), Python 3.12.12, Taichi 1.7.4 (x64)
- lane: **direct gate invocation**, one gate per process — not the pytest lanes. Command shape:

  ```powershell
  $env:PYTHONPATH="src;."; $env:PYTHONIOENCODING="utf-8"
  .venv\Scripts\python.exe _tmp\dem_gate.py <gate> [k=v ...]
  ```

  `_tmp/` is gitignored, so the readings below are reproduced by calling the same
  `tests/dem/_gates.py` entry points directly, e.g.

  ```python
  from tests.dem._gates import gate_freefall
  print(gate_freefall(ndim=2))
  ```
- the pytest lanes are green separately: `pytest tests/dem -q -m "not slow"` →
  **30 passed, 21 skipped, 4 deselected** (the physics gates are opt-in behind
  `DEM_GATES=1`, and `-m slow` is not run here).

| gate | status | n_particles | key readings |
|---|---|---|---|
| `gate_freefall` (2D) | PASS | 1 | `pos_err=7.54e-12 m`, `pos_err_over_drop=5.03e-10`, `vel_err_over_speed=4.18e-10`, `moved=0.01517 m` |
| `gate_restitution` (2D, e=0.9) | PASS | 2 | `e_meas=0.89999999`, `v1_post=0.005`, `v2_post=0.095`, `momentum_err=1.9e-13`, `energy_ratio=0.905` (= 0.5(1+e²)), `contact_window=5.75e-4 s` |
| `gate_coulomb` (2D, μ=0.5) | **FAIL** | 2 | `slip(dv_t)=0.0231 m/s` vs `cap=0.0475` (rel 0.514, tol 0.10); `normal_restitution=0.1436` vs 0.9; `momentum_err=2.1e-15`; `cap_is_reachable` check is broken (see note) |
| `gate_coulomb_frictionless` (2D, μ=0) | **FAIL** | 2 | `slip_abs=4.39e-3 m/s` (≤1e-4 required); `normal_restitution=0.0707` vs 0.9 |
| `gate_wall` (2D, e=0) | PASS | 1 | `rel_penetration=0`, `rest_offset=0`, `normal_velocity_after=7.9e-10 m/s` |
| `gate_checkpoint` (2D) | PASS | 3 | `pos_roundtrip=0`, `vel_roundtrip=0`, `advance_before_save=1.2e-4 m` |
| `gate_decoupling` | PASS | — | `files_read=4` (`_contact/_core/_io/_neighbor`), `violations=0`, `bridge_refs=0` |
| `gate_packing` (`dem_2d_packing`, μ=0/0.25/0.5) | **FAIL** | 120 | `epsilon=[0.2617, 0.4348, 0.4368]`, `eps_high_minus_low=0.175` (≥0.005 ✓), `diff_0=0.173` ✓, `diff_1=0.002` ✓ — **`all_settled=2/3`**: the μ=0 leg is still creeping/compacting at 12000 steps (0.06 s), measured ratio 0.115 @13200 steps, 0.089 @15600, 0.089 @17600, `epsilon` 0.53 → 0.244 monotonically |
| `gate_null_coupler` | NOT MEASURED | — | needs `DEM_GATES=1` + a login-free `python -m LBM.DEM`; run pending |
| `gate_one_way` / `gate_coupling` / `gate_coupling_control` | NOT MEASURED | — | they compile `LBM2D` in-process; the isolated harness run was killed after >28 min without reaching them |
| `gate_packing` (`dem_3d_packing`) | NOT MEASURED | 400 | 3D leg not run (cost) |

## What these readings do and do not prove

- They prove the DEM integrator (velocity Verlet), the linear spring–dashpot contact
  with restitution-derived damping, the Coulomb cap, the projected wall with
  normal-velocity kill, the state round trip, and the import boundary (no LBM in
  the four core modules).
- They do **not** prove the fluid coupling: the momentum ledger gate
  (`gate_coupling`) and the control (`gate_coupling_control`) have not produced a
  reading yet. The LBM hooks (`LBM2D._flow.dem_force`, `LBM2D/_core.py`,
  `LBM3D/_core.py` `_has_dem`) are wired, but no green ledger reading exists.
- The two Coulomb gates are **red**, and their failure mode is shared: as soon as a
  tangential relative velocity exists, the measured *normal* restitution collapses
  from the exact 0.9 of the head-on gate to 0.144 (mu=0.5) / 0.071 (mu=0). Momentum
  is conserved to 2e-15 in the same runs, so this is a normal-direction impulse
  defect, not a bookkeeping one -- the tangential branch perturbs the normal solve.
  Reproduce with `gate_coulomb` / `gate_coulomb_frictionless`.
- `gate_coulomb`'s `cap_is_reachable` check is itself mis-specified:
  `Check("cap_is_reachable", 2*|v_n|*mu*(1+e)/2, |v_t|, 0, "m/s", "min")` demands
  `0.095 >= 0.5`, which can never hold. It must compare `|v_t|` against a cap (or be
  dropped); fixing the solver alone will not turn this leg green while it stands.
- `gate_packing` is **red**, not "mostly green": one of its three legs never
  reaches the settle window inside the case budget. Raise that leg's `maxSteps`
  (≈40000, ~400 s/leg) or re-decide whether the frictionless leg must settle.
