# LBM Solver — Lattice Boltzmann Method for Multiphysics

> **开发规则**：以仓库根 [`CONTRIBUTING.md`](CONTRIBUTING.md) 为唯一权威；安装用 `make setup`。
> **分支**：见 [`docs/dev/branch-management.zh.md`](docs/dev/branch-management.zh.md)。

2D / axisymmetric / 3D LBM solver for biomass pyrolysis simulation. CLI accepts case files in YAML (`.yaml`/`.yml`) or JSON (`.json`); JSON input is normalized through the canonical JSON→YAML codec before reaching the existing solver pipeline. Use JSON when generating configurations programmatically or with an automation to avoid indentation errors.

```
src/LBM/
├── LBM2D/          # D2Q9 flow + D2Q5 scalar
├── LBM3D/          # D3Q19 flow + D3Q7 scalar
├── LBM_ax/         # Volumetric axisymmetric (strict Guo 2009)
├── app.py          # YAML CLI entry point
├── sampling.py     # Field / surface / ring-volume sampling helpers
├── aot.py          # Ahead-of-time compilation helper
├── common/         # Shared mixins & base classes (_eq, _ibm, _shared_io, ...)
├── config/         # Config loading/validation + case factory
├── run/            # SimulationRunner, thermal guard, checkpoints
├── GEO/            # STL geometry
├── util/           # Enums, constants, flags
├── transport/      # Transport helpers
├── DPM/            # Legacy experimental particle channel (2D, hard-coupled)
├── DEM/            # Taichi DEM particle subsystem (standalone or coupled)
│                   #   _couple.py is the ONLY bridge that imports LBM solvers
└── particle1d/     # Offline 1D intra-particle pyrolysis (NumPy, oracle only)
```

## Development Status & Stability 

- **Stable baseline:** `main` — 2D/3D solvers with thermal + chemistry + porous coupling, validated against canonical pyrolysis benchmarks (readings in `docs/audit/` and `tests/docs/experiments/`).
- **This branch is under active development** — branch names and the merge model live in [`docs/dev/branch-management.zh.md`](docs/dev/branch-management.zh.md), not in this README. The following features are NOT yet stable and may change or break between commits:
  - Strict axisymmetric LBM: axis spurious-flux fix, unified cylindrical scalar operator (`_cyl_laplacian_source_correction`), a single flow format (strict transformed Guo 2009) and a single scalar closure (per-link exchange); the `flowFormat` / `scalarStreamMode` config keys are removed and raise if present. Validated by dedicated test suites, but production pyrolysis migration is still in progress; the species cylindrical-CE correction is rejected by measurement and stays OFF (experimental hook).
  - Geometry roles: `materialRole` (impermeable wall vs porous), shared `wall_mask`/`porous_fraction` kernel paths, strict STL cut-cell metrics + PLIC, merged Darcy/Forchheimer coefficients. Old defaults are preserved, but these kernel paths are new.
  - Grid-independence and cross-format comparison tooling (thin-layer, porous-sphere ax-vs-3D). Conclusions are per-study and reported under `docs/audit/`; this README does not carry their readings.
  - `TI_ADV_OPT` Taichi advanced-optimization toggle: experimental perf knob (default ON; set `TI_ADV_OPT=0` to disable).
- Features become part of the stable contract only when promoted to `main`.

## Format matrix

```
2D_AB_BGK     2D_AB_MRT     2D_AA_BGK     2D_AA_MRT
2D_SLBM_BGK   2D_SLBM_MRT   AX_AB_BGK     AX_AB_MRT
3D_AB_BGK     3D_AB_MRT
```

The matrix lists the supported format combinations. Whether a combination is green is a
test-lane question — see `tests/` and `CONTRIBUTING.md` §7, not this README.

> Streaming model names: AB (dual-buffer, formerly SPLIT), AA (alternating even-odd, formerly EVENODD), SLBM (simplified, formerly SIMPLIFIED).

The matrix above covers the LBM flow formats only. Particle subsystems have their own
entry points and are **not** LBM formats:

| Subsystem | Entry point | LBM coupling |
|---|---|---|
| DEM (Taichi, 2D/3D) | `python -m DEM -c case.yaml` (pure DEM) or `lbm -c case.yaml` (with `demModel`) | `off` / `one-way` / `two-way` (momentum only) |
| DPM (legacy, 2D) | `dpmModel` in case YAML | Hard-coupled, experimental |
| particle1d (offline) | `LBM.particle1d.Particle1D` / `BatchedParticle1D` | None — offline oracle |

DEM currently exchanges **momentum only**: no particle temperature, species or pyrolysis
channel is wired yet. The full capability × format matrix, validation status and roadmap
are in [`docs/design/multiphysics-capability-matrix.md`](docs/design/multiphysics-capability-matrix.md).

```bash
lbm -c case.json --check-config   # .json 自动识别；也支持 .yaml / .yml
lbm -c case.json                  # JSON -> YAML codec -> solver
```

For a standalone, editable YAML file—without starting a simulation—run:

```bash
json2yaml case.json case.yaml
```

The source JSON is left untouched. Existing targets are protected; add `--force` only when intentionally replacing one. Alternatively, `lbm -c case.json --emit-yaml case.yaml` performs the conversion through the main CLI.


```python
from LBM.LBM2D import LBM2DSolver
s = LBM2DSolver(X=0.02, Y=0.005, Z=0.001, dx=1e-3, dt=1e-6,
                isThermal=True, isChemical=True)
s.TF.S.fill(s.TF.get_normalized_value(700.0))  # BEFORE init!
s.TS.S.fill(s.TS.get_normalized_value(700.0))
s.add_species("Wood", fixed=True, molar_mass=100)
s.add_species("N2", fixed=True, molar_mass=28)
s.set_inert_specie("N2")
s.add_reaction("Wood => 0.53 Tar + 0.38 Gas + 0.09 Char", A=1e6, Ea=80000, b=0)
s.init_simulation
for _ in range(1000): s.step
```

### Axisymmetric variant

```python
from LBM.LBM_ax import LBM2DAxialSolver
s = LBM2DAxialSolver(Lx=0.01, Ly=0.01, nz=20, dx=5e-4, dt=5e-4,
                      isThermal=True, isChemical=True)
s.set_viscosity(1.5e-5)
s.TF_S.fill((700.0 - s.TF_v_ref) / s.TF_v_scale)
s.TS_S.fill((700.0 - s.TS_v_ref) / s.TS_v_scale)
s.set_specie("Wood", FIX=True, molemass=100)
s.set_specie("N2", FIX=True, molemass=28)
s.set_inert_specie("N2")
s.reactions.add_reaction("Wood => 1.0 Interm", A=1e10, Ea=80e3, ...)
```

### Web Console (frontend)

Launch the backend API and the web UI (both from the repo root; Windows uses
`.venv\Scripts\python.exe`, Linux/macOS `.venv/bin/python`):

```bash
# 1) backend — FastAPI on http://127.0.0.1:8000
cd frontend
../.venv/Scripts/python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000

# 2) frontend — Vite dev server on http://localhost:5173
cd frontend/web
npm install   # first time only
npm run dev
```

Open http://localhost:5173 — the console talks to the solver through the
backend only (single seam: `frontend/server/services/bridge.py`); it never
imports Taichi itself.

Production build (static files served by the FastAPI backend):

```bash
cd frontend/web && npm run build   # output → frontend/web/dist
```

Health / diagnostics: `GET http://127.0.0.1:8000/api/health` ·
connectivity probe `python frontend/check_connectivity.py` (backend running)
· migration probe `python frontend/check_migration.py` (no server needed).
Workspace location can be redirected with `LBM_CONSOLE_WORKSPACE=<path>`;
the full developer guide lives in [`frontend/DEVELOPMENT.md`](frontend/DEVELOPMENT.md).

## Key API Differences: LBM_ax vs LBM2D/3D

| LBM2D/3D | LBM_ax |
|----------|--------|
| `s.TF.S`, `s.TS.S` | `s.TF_S`, `s.TS_S` |
| `s.add_species(n, fixed, mm)` | `s.set_specie(n, FIX, mm)` |
| `s.add_reaction(...)` | `s.reactions.add_reaction(...)` |
| `s.init_simulation` | Not needed |
| `s.visco[None] = val` | `s.set_viscosity(mu)` |
| `s.TF.set_BC(i, type)` | `s.set_TF_BC(i, type)` |
| `s.TF.set_s_BC_value(i, T)` | `s.set_TF_BC_value(i, T)` |

## Validation

| Script | Tests |
|--------|-------|
| `scripts/validate_physics.py` | Physics validation (`make validate`) |
| `tests/flow/test_lbm2d_poiseuille.py` | 2D Poiseuille flow validation |
| `scripts/probe/ax_poiseuille_profile_fit.py` / `ax_slbm_poiseuille_experiment.py` | Axisymmetric Poiseuille / SLBM analysis — **manual probes** (`__main__` scripts with no `def test_`, so no lane runs them) |
| `tests/flow/test_mrt_full.py` | Full-format MRT regression |
| `tests/scalar/test_lbm2d_chemistry.py` / `test_mrt_chemistry_regression.py` | Chemistry regression |
| `python -m tests.dem.run_benchmarks --isolate` | DEM 23 gates (all physics checks; `DEM_GATES=1 pytest tests/dem` for the pytest layer) |

## Immersed Boundary Method (IBM)

Direct-forcing IBM for flow-structure interaction, coupled via Guo force term in collision.

```python
from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL

s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
                streaming_model=STREAMING_MODEL.AB)
s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
s.ibm.set_markers(pos, vel)  # pos: (N,2), vel: (N,2)

# Stationary body — force injected via Guo term, no post-processing needed
s.step

# Moving particle — enable Newton dynamics.
# W is fixed by the streaming format + collision model (CONTRIBUTING.md R22);
# enable_particle reads it from the active kernel — never hardcode 1−ω/2.
s.ibm.enable_particle(mass=float(mp))
s.ibm.particle_ext_force[None] = ti.Vector([Fx, Fy, 0.0])
```

### Force path

1. Clear `f_ibm` field
2. Interpolate grid velocity → marker velocity `u_lag`
3. Compute pre-compensated penalty force: `F = penalty · ρ · (u_desired − u_lag) / dt · (1/W)`
4. Spread force to Eulerian grid via φ4 discrete delta
5. Collision picks up `f_ibm` via Guo term (no post-processing)
6. Particle dynamics: `F_on_body = −W · Σf_ibm` (`s.ibm.hydro_force` returns `+W · Σf_ibm`) → Newton integration

### Force weight W (not a universal `1−ω/2`)

The momentum weight the flow kernel applies to a body force is set by the
streaming format **and** the collision model: 2D/3D BGK shift `u*=u+F/2` with
source weight `1−ω/2`, so the net momentum weight is **W = 1.0**; 2D MRT uses
full weight, 3D MRT the moment-space per-mode trapezoid, and 2D/3D SLBM uses
force weight **W = 1.0** (ax SLBM keeps its `_force_full_weight` opt-in).
The former `guo_shift=False` escape hatch is gone — it raises instead of
returning the old trapezoid weight. IBM pre-compensates the
marker force by `1/W`; hydrodynamic recovery (Cd/Cl, particle force) must
multiply by W, read only from `s.ibm.guo_factor[None]` (after enable) or
`s.ibm._force_weight[None]` (mid-step). Hardcoding `1−ω/2` mis-scales the
recovered force by that factor and returns a wrong drag coefficient.
Drag coefficient: `CD_eff = W · Σf_ibm / (0.5·ρ·U²·D)`.
See `CONTRIBUTING.md` R22; AA limits are L01/L10.

### Validation

| Test | Result |
|------|--------|
| `tests/flow/test_ibm_cylinder_guard.py` | 2D gate: NaN canary + force-weight W agrees with the kernel convention; slow leg = Re=20 Cd physical band |
| `tests/flow/test_ibm_3d_guard.py` / `tests/axisym/test_ax_ibm_guard.py` | 3D + ax gates (rejection matrix, smoke, W=1, slow Haberman-Sayre band) |
| `scripts/probe/ibm_smoke_probe.py` | manual probe — no-slip enforced (u→0 at markers) |
| `scripts/probe/ibm_cylinder_probe.py` | manual probe — Re=20 cylinder drag, recovery factor read from `s.ibm.guo_factor[None]` |
| `scripts/probe/ibm_stokes_probe.py` | manual probe — Stokes settling, force balance |

The three probe scripts carry `if __name__ == "__main__"` bodies with zero
`def test_`, so **no test lane runs them** — a probe named `test_*.py` is not a
gate (`CONTRIBUTING.md` R59). The guards above are the ones that run.

Full details in `CONTRIBUTING.md`.

## Documentation

The maintained documentation map is [`docs/INDEX.md`](docs/INDEX.md). It groups
user guides, YAML configuration, Python API, development notes, current-worktree
and AX audits, experiment reports, reference papers, and historical archives.

Key entries:

| Path | Content |
|------|---------|
| `docs/INDEX.md` | Complete documentation navigation |
| `docs/README_zh.md` | Chinese overview, installation, and CLI |
| `docs/dev/lbm_ax_axisymmetric_guide.zh.md` | LBM_ax axisymmetric guide and API |
| `docs/audit/` | Solver, theory, and AX route audits |
| `tests/docs/experiments/` | Validation and experiment reports |
| `docs/reference/` | Reference notes (papers are local-only and not tracked) |
| `docs/archive/` | Historical snapshots; links may be stale |

## License

MIT - see [`LICENSE`](LICENSE). Copyright (c) 2025-2026, Zeshi Yue (岳泽世).

The licence text was originally scaffolded from the
[Lettuce](https://github.com/lettucecfd/lettuce) project's MIT licence. That copy
carried a 2019 third-party copyright notice, which was removed after confirming
that no source file in this repository is derived from Lettuce (independent
Taichi implementation and module layout). Provenance and the removal record:
[`docs/devlog/2026-10/2026-10-30.md`](docs/devlog/2026-10/2026-10-30.md).

## Citing

If you use this project in your research, please cite it. Machine-readable
citation metadata lives in [`CITATION.cff`](CITATION.cff) (rendered as
"Cite this repository" on GitHub and Gitee):

```bibtex
@software{LBM2026,
  author = {Yue, Zeshi},
  title = {LBM: Multi-Physics Lattice Boltzmann Framework for Biomass Pyrolysis},
  version = {0.2.0},
  year = {2026},
  url = {https://gitee.com/yuezeshi/lbm_multiphysics}
}
```

Primary repository: <https://gitee.com/yuezeshi/lbm_multiphysics>.
GitHub mirror: <https://github.com/YueZeshi/LBM_porousChem>.
