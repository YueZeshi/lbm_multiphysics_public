# DESIGN.md — Architecture & Algorithm Design Decisions

> **说明**：本文记录架构与算法设计决策，不是现行规则清单。
> **开发 / 测试 / 合并的现行规则以 [`CONTRIBUTING.md`](CONTRIBUTING.md) 为准**。
> **文中 dated 读数按 `CONTRIBUTING.md` G1 处理**：历史读数只代表当时的树，不得当作现状引用。

## Core Design: `@ti.func` Composition over Mixin Inheritance

**Decision:** Replaced mixin inheritance (v0.1.x) with `@ti.func` composition (v0.2.0).
Each physics module is a collection of `@ti.func` building blocks called inside a single `@ti.kernel`.

**Why:** Mixin inheritance created deep MRO chains (~8 classes), made refactoring fragile.
`@ti.func` is a zero-cost inline macro — no function call overhead, no runtime dispatch.
Explicit `ti.template` parameter passing makes data flow visible.

## Algorithm: Streaming Modes

### AB (Dual-Buffer; formerly SPLIT, Stream-Pull, Lallemand & Luo)
4 kernel launches per step: collide → stream (F buffer) → macro → scalar.
**CPU-friendly**, easy to debug. 4× global memory round-trips.
**Throughput:** not a design constant — measure it on the machine and the case at hand
(see `PROJECT.md` §Performance). The buffer traffic above is why AA or SLBM usually
win on GPU.

### AA (Even-Odd / Swap; formerly EVENODD)
Single fused kernel. Even-Odd checkerboard pattern:
- Even step: read f[nb][q], collide, write f[in][opp_q]
- Odd step: read f[in][q], collide, write f[nb][opp_q]

**GPU-recommended.** No extra buffer: one fused kernel and no F buffer is what makes
it beat AB on large grids. Boundary-aware neighbor reads (`_aa_read_nb`) clamping to
interior for even step.

> **边界精度注记**：壁面边界精度敏感场景用 AB；单缓冲 AA 的 NEE 时序偏差是已知限制，见 `CONTRIBUTING.md` L01/L10。

### SLBM (Simplified; formerly SIMPLIFIED)
No distribution function storage. Only ρ, u (4 floats/cell).
Reconstructs f^eq from neighbor macro fields + relaxation.
**Bandwidth-oriented:** the small working set is why it wins when the run is
memory-bound; the speedup over AB depends on the machine and grid
(see `PROJECT.md` §Performance).
Stability: requires F_lu ≤ 1e-4 at ν=0.2, τ ≥ 1.05 safeguard.

## Collision Models

### BGK (Bhatnagar-Gross-Krook)
Single relaxation time τ, ω=1/τ, ω clamped to ≤1.8 (τ≥0.556).
Inline in `_flow.py` for D2Q9; `_collision.py` for D2Q5/D3Q19/D3Q7.
D2Q5 BGK: negative distribution redistribution (transfer to rest, not zero-clip).

### MRT (Multiple Relaxation Times)
Independent relaxation rates per moment.
Transform matrices (M, invM) are compile-time inlined constants — zero global memory reads.
- D2Q9: 59 nonzero / 81 entries, d'Humières convention — the matrix check is a
  test-lane assertion, not an import-time side effect
- D3Q19: 19-rate, inline matrices
- D2Q5: exact rational Gram-Schmidt matrix (fixed), s_mrt[3,4]=1.0 (critical damping)

## Boundary Conditions

**Decision:** Data-table driven BC handler + axis-helper orchestrator compression.

### Supported Models

| Model | AB | AA | Scalar | Description |
|-------|-----|-----|--------|-------------|
| **NEE** | ✅ | ✅ (compressed) | ✅ | Guo-Zheng-Shi non-equilibrium extrapolation. Default. |
| **NEBB** | ✅ (compressed) | ✅  | ✅ | Bounce-back non-equilibrium (Zou/He). |
| **ES** | ✅ (compressed) | — | ✅ | Equilibrium scheme. Lower accuracy. |
| **Regularized** | ✅ (compressed) | ✅ (compressed) | ✅ | Stress-based reconstruction, second-order. |
| **Bouzidi** | ✅ (compressed) | ✅  | — | Interpolated bounce-back for curved walls. |

### Mass Conservation Fix 

**Root cause:** Scalar BC at periodic faces overwrote non-flow directions with pure
equilibrium, discarding non-equilibrium information → scalar mass drifted away
without bound over a long run.

**Three-part fix:**
1. **Periodic wrap-around in streaming** — Out-of-bounds at periodic faces uses wrap-around
   instead of bounce-back. Applied to: 2D species (LBM2D/_evolution.py), 2D temperature,
   3D species+temperature (LBM3D/_evolution.py).
2. **Periodic BC skip** — `Boundary_condition_scalar` and `Boundary_condition_scalar_AA`
   skip periodic faces (no-op). The wrap-around in streaming is sufficient.
3. **NEE for non-flow directions** — Changed from pure equilibrium to Non-Equilibrium
   Extrapolation, preserving non-equilibrium information at walls.

**Result:** scalar mass loss drops from a run-invalidating drift to a residual inside
the conservation band the gate asserts (`CONTRIBUTING.md` R32). The measured band belongs to
the report that produced it, not to this design note.

### Orchestrator Compression

All 7 BC orchestrators in 3D and all 5 in 2D compressed using axis-helper pattern.
Per-file line counts from that refactor are a snapshot of the tree it ran on
(`CONTRIBUTING.md` G1); the structural result is what carries forward.

Each orchestrator now consists of 2-3 `_*_face_x/y/z` helpers (compile-time face dispatch)
+ a compact ~10 line body.

### 3D Scalar BC Consolidation 

**Before:** 12 per-face functions (6 AB + 6 AA), each nearly identical.
**After:** 2 consolidated template functions with compile-time face dispatch.
File: one module, two template functions instead of twelve near-copies.

## Field Allocation

`_allocate_fields` in `_core.py` manages all conditional fields.
`hasattr` guards prevent double-alloc. `delattr` frees GPU memory when a feature is disabled.

| Field | Allocated When | Description |
|-------|----------------|-------------|
| `f` / `f_comp` | AB or AA | D2Q9 distribution functions (SOA) |
| `F` / `F_comp` | AB only | AB stream buffer |
| `u_slbm` | SLBM | SLBM macro velocity |
| `s_mrt` | collision_model==MRT | Relaxation rates (9 for D2Q9, 19 for D3Q19) |
| `TF` / `TS` | TEMPERATURE | Dual temperature D2Q5/D3Q7 fields |
| Species fields | CHEMISTRY | FIX + non-FIX species with dS |
| `coefDarcy` etc. | PORO | Porous resistance |

## Heat Transfer: LTNE + Surface Convection

Local Thermal Non-Equilibrium model with volumetric heat exchange.
Distinguishes surface (external convection, h_sav ≈ 8100 W/m³K) from
interior (pore-scale equilibrium, h_sav ≈ 100000 W/m³K).

## Particle Transport (DPM + IBM)

The former sub-grid particle model (`src/LBM/particle/`, `ParticleBag`) has been
removed — see the devlog for the change. Current particle capabilities:
- **DPM** (`src/LBM/DPM/`, **2D wired to the runner, 3D Python-API only**) —
  Eulerian-Lagrangian discrete phase model: individual particles tracked in the
  LBM flow field (Stokes/transition/Newton drag, gravity/buoyancy, Brownian,
  DRW; walls: reflect/escape/trap; one-way/two-way coupling).
  Module layout: `src/LBM/DPM/` (`_base.py` shared Taichi kernel base plus the
  dim-specialized `_dpm2d.py` / `_dpm3d.py`).
  Runner wiring: YAML `dpmModel` section + `src/LBM/config/_dpm_loader.py`
  (production/verify, `start: after-steady` runs the DPM phase on the converged
  flow by default; checkpoint `.dpm.npz` sidecar), validated by the
  `tests/dpm/` gate. Template: start from a DPM case under `configs/`
  (`git ls-files configs`).
  Import `from LBM.DPM import DPM2D` / `DPM3D`. The former top-level
  ``DPM`` package was only a two-line backward-compat shim over this one and
  is deleted — do not reintroduce it (AGENTS R14: removed APIs keep a
  tombstone, not an alias).
  Status/details: docs/dev/dpm-experimental-decision.md (known open defect:
  DPM2D boundary kernel does not reliably reflect particles that tunnel past a
  domain face — use `wallBC: escape` or keep duration short until fixed).
- **IBM particle dynamics** (`src/LBM/common/_ibm.py`) — immersed boundary
  markers with Newton integration (hydro force via Guo correction):
  `s.ibm.enable_particle(mass=..., guo_f=...)`.

## Data Layout: SOA for GPU Coalescing

All distribution functions use **Structure of Arrays** (SOA) layout:
- `f_comp[k]` — independent `ti.field` per direction (compute path)
- `f` — `ti.Vector.field(9)` (VTK export path, AOS)

Flow: `f_comp[0..8]` (9 SOA fields for D2Q9, 19 for D3Q19).
Scalar: `g_comp[0..4]` (5 fields for D2Q5, 7 for D3Q7).

## Architecture: SimulationRunner

`SimulationRunner` in `src/LBM/run/runner.py` is THE entry point.  Do not add a
second YAML runner beside it (module-level `app.py` functions and
`run_yaml_test.py` were that second runner and are gone).

```
cli.py → SimulationRunner(config, logger).run(mode)
            ├── mode="production" → full FE (VTK, checkpoint)
            ├── mode="verify"     → lightweight diagnostics (--verify flag)
            └── mode="restart"    → checkpoint recovery
```

YAML schema covers: format settings (dimension/arch/streaming/collision),
geometry (STL + analytic circle zones), BC (flow/thermal/chemical per-face),
initial conditions (flow/thermal/chemical/solid).

## Theory and Reference Knowledge Base

[`docs/theory/README.md`](docs/theory/README.md) is the derivation-level layer:
physics derivations, measurement-based rejections and OPEN ITEMs. Implementation
audits, design notes and source materials live in:

- `docs/audit/` — theory, solver, and current-worktree audits;
- `docs/dev/` — architecture and numerical-method design notes;
- `docs/reference/` — reference notes (papers are local-only and not tracked);
- `tests/docs/experiments/` — reproducible validation and experiment reports.

Use [`docs/INDEX.md`](docs/INDEX.md) as the maintained navigation entry point.

## Refactoring Record (v0.1.x → v0.2.x)

- Mixin inheritance → `@ti.func` composition
- 8 duplicate BC functions → data-table driven + axis-helper compression
- 3D `step_aa_kernel` → 3 `@ti.func` sub-functions
- 2D `step_split_scalar_sources` → 2 `@ti.func` sub-functions
- Shared IO mixin: `_shared_io.py` removes the duplicated 2D/3D IO body
- Shared equilibrium: `_eq.py` consolidates 4 duplicated `@ti.func`
- **3D scalar BC:** 12 functions → 2 template functions
- **2D boundary:** all 5 orchestrators compressed onto the axis-helper pattern
- **3D boundary:** all 7 orchestrators compressed onto the axis-helper pattern
- **Mass conservation fix:** periodic wrap-around + NEE non-flow
- **AA periodic fix:** even-step periodic wrap-around for scalar transport
- **3D periodic fix:** out-of-bounds wrap-around for _css_fluid_streaming
- **SimulationRunner:** unified entry with production/verify/restart modes
- **YAML schema:** comprehensive with 4-step verification

## Next (Deferred)

- **Multi-rate time stepping:** flow at dt, chemistry at N·dt (5-10× speedup)
- **FP16 mixed precision:** 2× bandwidth on GPU
- **GPU default AA mode:** automatic selection
