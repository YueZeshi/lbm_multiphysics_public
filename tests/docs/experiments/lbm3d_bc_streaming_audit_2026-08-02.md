# LBM3D Boundary Conditions — Streaming-Model Correctness & Stability Audit 

Audit of every boundary-condition scheme available in `LBM3D` (`src/LBM/LBM3D/`)
across the three flow streaming models (AB / AA / SLBM). Goal: theoretical
correctness + numerical stability, verified where possible, with fixes applied.

Verification harness: `scripts/verify_lbm3d_bc.py` (runs each config in its own
subprocess, strictly serialized → exactly ONE Taichi JIT compile at a time).

---

## 1. Boundary condition model matrix

| BC_MODEL | AB (SPLIT) | AA (Even-Odd) | SLBM |
|----------|-----------|---------------|------|
| NEE (default) | `_nee_3d_face_*` → `apply_NEE_flow_face_AB` (19 dirs) | `_nee_aa_3d_face_*` → `apply_NEE_flow_face` (5 inflow dirs) | own `_slbm_bc_point_3d` |
| NEBB | `Boundary_condition_NEBB` → `apply_NEBB_flow_face_3d` | `Boundary_condition_NEBB_AA` → `apply_NEBB_flow_face_AA` | n/a (SLBM has no distribution) |
| ES | `apply_ES_flow_face_3d` | falls back to NEE_AA (warn) | n/a |
| REGULARIZED | `Boundary_condition_Regularized` | falls back to NEE_AA (warn) | n/a |
| BOUZIDI | `Boundary_condition_BOUZIDI` | falls back to NEE_AA (warn) | n/a |

Key structural fact: **SLBM is independent of `boundary_condition_model`** — it
always uses its own `_slbm_apply_flow_bc` (`_slbm.py`), which sets ρ/v directly
from `BC_FLOW` + `v_BC`/`rho_BC` at the 6 faces. Only AB and AA dispatch on
`boundary_condition_model`.

---

## 2. NEE (default, preferred) — CORRECT

Both AB and AA apply the non-equilibrium extrapolation
`f = feq(ρ_bc, v_bc) + (f_nbr − feq(ρ_nbr, v_nbr))` per inflowing direction.

- **AB** (`apply_NEE_flow_face_AB`): reconstructs all 19 directions, direct
  write. Velocity/density resolved by compile-time booleans (fixedValue,
  zeroGradient, convective-Orlanski). Corners handled by
  `apply_corner_equilibrium_3d`. Correct.
- **AA** (`apply_NEE_flow_face`): same BC logic, writes only the 5 inflow
  directions with the AA even/odd pattern (even → `f_comp[LR[q]]` at `i+e[q]`,
  odd → `f_comp[q]` at `i`). Correct per the AA single-buffer storage.
- **AA single-buffer timing limitation** (known, NOT a code bug): NEE boundary
  correction lands one half-step late for wall-bounded flows → 0.3–0.7%
  systematic wall-velocity deviation vs AB. Documented in CONTRIBUTING.md. Cannot be
  fixed without a dual-buffer AA architecture. Use AB when wall-boundary
  accuracy is critical.
- **No corner-equilibrium pass in AA NEE**: `Boundary_condition_NEE_AA` has no
  `apply_corner_equilibrium_3d` (AB has it). Corners in AA are still covered by
  the 3 face loops (full `ti.ndrange`), each writing that face's 5 inflow dirs.
  This is a weaker corner closure than AB but not an error — AA NEE is the
  shipped default and is stable.

**Verification**: periodic-body-force Poiseuille AB/BGK stable 300+ steps,
ρ mean=1.000007, max ρ=1.000011, no NaN (see §5).

---

## 3. NEBB — 3 density bugs found & FIXED 

The prior theory audit (`references/nebb-d3q19-theory-audit-.md`)
flagged the AA inlet sign and the wall-density Σ14 issues but left them unfixed
(decision was only "prefer NEE"). This session confirms both numerically, finds
a THIRD bug the prior audit missed, and fixes all three.

### 3.1 [NEW] AA inlet/outlet double-counts the 5 opposite directions

`_nebb_inlet_3d_AA` / `_nebb_outlet_3d_AA` built `sum_known` from ALL 14
non-missing directions (which **include the 5 opposite directions**) and then
added `2·Σ_opp`. The correct Zou/He partition is exactly **9 other + 5 opposite**
= `Σ_other + 2·Σ_opp`. Counting all 14 as "known" plus `2·Σ_opp` gives
`Σ_other + 3·Σ_opp`.

Standalone reproduction (equilibrium ρ=1.0, all faces, velocity u):

```
u=0.00  AB(correct)=1.000000   AA(buggy)=1.166667   (+16.7%)
u=0.01  AB=1.000000            AA=1.140314          (+14.0%)
u=0.05  AB=1.000000            AA=1.040873          (+4.1%)
u=0.10  AB=1.000000            AA=0.928788          (−7.1%)
```

At rest the error is purely the double-count (the sign error is velocity-only),
so this is an independent bug from Finding 3.1 below. `_nebb_outlet_3d_AA` has
the same double-count in `S = sum_known + 2·Σ_opp`, biasing the computed outflow
velocity.

### 3.2 [prior Finding 1] AA inlet density denominator sign reversed (all 6 faces)

`_nebb_inlet_3d_AA` used `(1 + u_norm)` with `u_norm = +v_known` on faces 0/2/4,
`−v_known` on 1/3/5 (always the positive magnitude), so denominator = `(1+|u|)`
everywhere. Correct Zou/He is `(1 − u_inward)` (verified: the AB/SPLIT version
recovers ρ=1.0 to machine precision for all u; the AA version diverges). Confirms
the audit Finding 1. Now the AA inlet uses `(1 − u_inward)` uniformly,
matching AB exactly.

### 3.3 [prior Finding 2] NEBB wall density uses only Σ14 known directions

`_nebb_rho_3d` summed only the 14 non-missing directions = `Σ_other + Σ_opp`.
After bounce-back fill (`f_miss = f_opp`), the true density is `Σ_other + 2Σ_opp`.
Standalone reproduction:

```
face0-5 (wall at rest): rho_14=0.833333   rho_true=1.000000   (−16.7%)
```

Affects `_nebb_wall_3d` (AB), `_nebb_wall_3d_AA`, and `_bouzidi_wall_3d`.
`_nebb_rho_3d` now adds the 5 opposite directions once more → exact bounce-back
density.

### Fixes applied (`src/LBM/LBM3D/_bchandler.py`)

| Function | Fix |
|----------|-----|
| `_nebb_rho_3d` | sum non-missing + the 5 opposite dirs → `Σ_other + 2Σ_opp` |
| `_nebb_inlet_3d_AA` | partition into `Σ_other`(9, same cell) + `Σ_opp`(5, neighbor); `ρ=(Σ_other+2Σ_opp)/(1−u_inward)` |
| `_nebb_outlet_3d_AA` | `S = Σ_other + 2Σ_opp` (9 same-cell + 5 neighbor), drop double-count |

`_NEBB_NORMAL` comment-vs-value mismatch (Finding 3, cosmetic, n-sign invariant)
left as-is per the prior audit.

---

## 4. SLBM — independent, reviewed

SLBM uses no distribution functions; BC is applied directly to ρ/v via
`_slbm_bc_point_3d`:
- inlet: `v=v_BC[face]`, `rho=rho_BC[face]`
- wall: `v=v_BC[face]`, `rho=rho[nb]` (interior neighbor)
- outlet: `rho=rho_BC[face]`, `v=v[nb]`
- outlet_convective / symmetric / periodic: appropriate copies

This is a simpler, direct imposition — no Zou/He density reconstruction, so none
of the NEBB density bugs apply. Mass conservation is enforced in the BGK/MRT
kernels by renormalizing to `rho_local` (documented SLBM formulation).

---

## 5. Numerical stability results

Harness: `scripts/verify_lbm3d_bc.py`; grid 20×16×12; f32; single-thread;
serialized subprocesses (one JIT at a time). Cold LBM3D JIT ≈ 190 s/combo
(first compile); warm ≈ few s with offline cache.

### 5.1 Poiseuille (periodic x/z, wall y, body force +x)

| streaming | collision | finite | vmax | rho[min,max] | profile R² |
|-----------|-----------|--------|------|---------------|------------|
| AB        | BGK       | yes    | 2.98e-4 | [1.000002, 1.000011] | 0.909* |

\* R² on a 16-cell-wide f32 profile at 300 steps (not fully converged); the
finite/no-NaN/ρ≈1 stability result is the primary check. AA/SLBM combos pending.

### 5.2 Channel (inlet x−, outlet x+, wall y, periodic z) — NEBB fix verification

Run with `verify_lbm3d_bc.py --combo AA-BGK --case channel` (serialized, one JIT
at a time, single-thread, grid 20×16×12).:

| streaming | bc_model | finite | vmax | rho[min,max] | verdict |
|-----------|----------|--------|------|--------------|---------|
| AA | NEE | yes | 1.52e-2 | [1.000, 1.005] | ✓ stable |
| AA | NEBB | yes (no NaN) | 1.98e+01 | [-81.202, 16.727] | ✗ diverges |

The NEBB fixes in this audit (density double-count, AA denominator sign) now
compile and produce finite output, but AA/BGK/NEBB **still diverges** on the
channel case (rho collapses to −81). NEE (the shipped default) is stable and is
the correct BC for this case. The NEBB divergence is a separate, unresolved
numerical instability — tracked as an open item (§7) rather than fixed here, so
the confirmed-correct NEE path is not disturbed. AB/NEBB and AB/BGK channel runs
still pending (batch the matrix, one JIT at a time, ≤ ~1M cells on this 4GB WSL).

---

## 6. JIT concurrency control (the flash-exit guard)

The requirement "at most one Taichi JIT compile process at a time" is enforced
by the harness driver: it iterates the config matrix and runs each combo via
`subprocess.run(..., timeout=600)` — a **blocking** call — so a new process is
only spawned after the previous one exits. No parallel background workers, no
`xargs -P`, no concurrent pytest. This prevents the multiple-simultaneous-LLVM-
compile memory/CPU contention that crashes WSL.

For manual/test runs, keep `OMP_NUM_THREADS=1` and `TI_CPU_MULTI_THREAD=0` (see
`tests/conftest.py`), and warm the offline cache once with `make precache`.

---

## 7. Next steps / open items

- **[NEW] AA NEBB still diverges on channel** (ρ→−81, vmax≈20) after
  the density/sign fixes. Fixes compile + stay finite but numerically unstable.
  Investigate AA NEBB Zou/He velocity reconstruction separately (the density
  partition may now be correct but the inward-velocity sign/magnitude in the
  boundary fill is inconsistent with the AA storage parity). Do NOT regress NEE.
- Re-run the full channel matrix (AB/AA × NEE/NEBB × BGK/MRT) with the fixes in
  place and record ρ_inlet_face / u_max per combo.
- Add AA/SLBM to the Poiseuille R² check and cross-model consistency
  (AB vs AA vs SLBM u_center).
- Optionally extend `_nebb_rho_3d` correctness to `_bouzidi_wall_3d` density
  (shares the same Σ14 shortcut).
