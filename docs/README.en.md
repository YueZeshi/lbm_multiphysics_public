# LBM — A Taichi-based multiphysics lattice Boltzmann simulation framework

LBM is a multiphysics simulation framework based on the [Taichi](https://www.taichi-lang.org/) lattice Boltzmann method (LBM), focused on **biomass pyrolysis simulation**. It supports coupled solving of fluid flow, heat conduction, multi-species chemical reactions, porous media and radiative heat transfer.

---

## Development status and stability

- **Integration branch**: `develop`. The 2D/3D solvers (thermal + chemistry + porous coupling) and the axisymmetric solver share one configuration loader, one initialisation order and one set of test lanes; publication readings live in `docs/audit/` and `tests/docs/experiments/`.
- **The current branch is under active development** (branch names and the merge model live in `docs/dev/branch-management.zh.md`, not in this README); the following features are not yet stable and may change or break between any two commits:
  - Strict axisymmetric LBM: axis pseudo-flux fix, unified cylindrical scalar operator (`_cyl_laplacian_source_correction`), a single flow format (strict transformed Guo 2009) and a single scalar closure (per-link exchange); the `flowFormat` / `scalarStreamMode` config keys are removed and raise if present. A dedicated test suite exists, but migrating the production pyrolysis path is still in progress; the species cylindrical CE correction was rejected by measurement and stays off (experimental hook).
  - Geometry role system: `materialRole` (impermeable wall vs porous), shared `wall_mask`/`porous_fraction` kernel paths, strict STL cut-cell metrics + PLIC, merged Darcy/Forchheimer coefficient semantics. The old default behaviour is unchanged, but the related kernel paths are entirely new code.
  - Mesh-independence checks and cross-format comparison tooling (thin-layer, porous-sphere ax-vs-3D). Conclusions are per-study and reported under `docs/audit/` and `tests/docs/experiments/`; this README does not carry their readings.
  - The `TI_ADV_OPT` Taichi advanced-optimization switch: an experimental performance option (on by default; set `TI_ADV_OPT=0` to disable).
- The stable contract is whatever the current test lanes (`make test-fast` / `make test-slow`) and the rules in `CONTRIBUTING.md` say it is; features are promoted by the release process.

---

## Core features

| Module | Description |
|--------|-------------|
| **Flow solver** | D2Q9 (2D) / D3Q19 (3D), BGK (single relaxation) and **MRT (multiple relaxation)** collision models, Sutherland variable viscosity, ideal-gas equation of state |
| **Thermal transport** | D2Q5/D3Q7 scalar transport models, dual fluid/solid temperature fields, constant / polynomial / NASA7 / mixture thermal properties |
| **Chemical reactions** | Multi-step finite-rate Arrhenius kinetics, mass-based and mole-based reactions, Cantera mechanism files |
| **Porous media** | Spherical packing (Spherical/Ergun), Darcy, Darcy-Forchheimer drag models |
| **Radiative heat transfer** | Uniform-surface-temperature radiation model |
| **Boundary conditions** | NEE (non-equilibrium extrapolation), NEBB (non-equilibrium bounce-back), periodic / inlet / outlet / wall / symmetry |
| **Visualization** | Built-in VTK/PVD output + ParaView launcher + built-in PyVista viewer |
| **AI acceleration** | surrogate-pyrolysis, a separate repository (PyTorch-based deep-learning surrogate model) |

---

## Technology stack

- **Python 3.12** (`requires-python` pinned to `==3.12.*`; no need to install it beforehand — `uv sync` fetches it automatically)
- **Taichi** — GPU-accelerated parallel compute backend (CUDA/Vulkan/CPU)
- **Cantera** — chemical thermodynamics database (NASA7 polynomials + mechanism files)
- **PyVista / VTK** — visualization and data export
- **cadquery** — STL geometry modelling (sphere/cylinder/box/cone + boolean operations)
- **meshio / rtree** — removed (zero imports across the project)
- **click** — CLI entry point
- **ruamel.yaml** — YAML configuration parsing

> PyTorch is not a dependency of this repository (the surrogate-pyrolysis deep-learning surrogate model lives in a separate repository).

---

## Installation

### Requirements

- Python 3.12 (`pyproject.toml` is pinned to `==3.12.*`; it does not matter if your machine only has 3.13/3.14, `uv` fetches the right one)
- [`uv`](https://docs.astral.sh/uv/) (the only dependency manager)

### Installing from source (run from the repository root; Windows and Linux alike):

```bash
make setup
```

A single command. `make setup` runs `uv sync` and then verifies the dependency environment: it creates `.venv`, installs the exact solver stack from `uv.lock` plus the web-console backend (the `frontend` group) and the development tools (the `dev` group), and installs this project in editable mode.

- Solver environment only (no web console / dev tools): `uv sync --no-default-groups`
- Post-install check: `make test-fast` (the default lane, i.e. `pytest -m "not slow"`).
- No need to run `uv venv` first, and no `pip install -e .` or activation script.

This registers the following CLI commands:

| Command | Purpose |
|---------|---------|
| `lbm` | Run a simulation |
| `paraLbm` | Open results with the system ParaView |
| `pvLbm` | View results with the built-in PyVista browser |
| `ck2yaml` | Convert Cantera CK format to YAML |
| `cti2yaml` | Convert Cantera CTI format to YAML |
| `ctml2yaml` | Convert Cantera CTML format to YAML |

### Dependency list

Three anchor libraries take priority — **taichi / cadquery / pyvista** — and all other versions are derived from them.
The full version matrix and constraint chain are in [`docs/dev/dependency-envelope.md`](dev/dependency-envelope.md).

```
Runtime: click, numpy, taichi, scipy, matplotlib, pyevtk, ruamel-yaml,
         ruamel-yaml-clib, cantera, pyvista, cadquery, vtk, pandas, typing-extensions
Dev:     pytest, pytest-timeout, ipykernel, ruff, mypy, radon, vulture, pre-commit
Console: see [dependency-groups] frontend (fastapi / uvicorn / pydantic /
         python-multipart, etc.)
```

> The project **does not depend on torch / torchvision** (removed from the dependencies).
> `meshio` / `rtree` / `pydantic-settings` have also been removed (a full import scan confirmed zero usage).

---

## Quick start

### 1. Write the configuration file `config.yaml`

A minimal 2D modified example (lid-driven cavity):

```yaml
basic:
  name: lid_driven
  dimension: 2
  arch: gpu
  collisionModel: BGK

module:
  flow: true
  porous_media: false
  temperature: false
  chemistry: false
  radiation: false

flowProperties:
  viscosity:
    type: constant
    value: 1e-5

spaceControl:
  geometry: [0.1, 0.1]
  DX: 0.001

timeControl:
  startTime: 0
  endTime: 10
  DT: 0.001

boundaryCondition:
  left:
    flow: { type: wall }
  right:
    flow: { type: wall }
  down:
    flow: { type: wall }
  up:
    flow: { type: wall, velocity: [0.01, 0] }

initialCondition:
  flow:
    rho: 1.0
    velocity: [0, 0]

outputControl:
  vtk: { interval: 1, path: vtk, clear: true }
  log: { interval: 1 }
  snapshot: { interval: 10, path: snapshot }
```

### 2. Run the simulation

```bash
lbm -c config.yaml -v 1
```

### 3. Inspect the results

```bash
# Built-in PyVista browser
pvLbm -d vtk

# Or the system ParaView
paraLbm -d vtk
```

### 4. Web console (frontend visualization)

Graphical case configuration, live monitoring, post-processing and sampling curves. From the repository root:

```bash
# 1) Start the backend API — http://127.0.0.1:8000
cd frontend
../.venv/Scripts/python.exe -m uvicorn server.main:app --host 127.0.0.1 --port 8000
# Linux/macOS: ../.venv/bin/python -m uvicorn ...

# 2) Start the frontend dev server — http://localhost:5173
cd frontend/web
npm install   # first time only
npm run dev
```

Open http://localhost:5173 in a browser. The frontend does not depend on Taichi directly:
every solver interaction goes through the backend. For production, run `npm run build` and let the
backend serve the static files. The workspace location can be redirected with the
`LBM_CONSOLE_WORKSPACE` environment variable; connectivity check:
`python frontend/check_connectivity.py` (requires a running backend); migration self-check:
`python frontend/check_migration.py` (no server needed).
Development details: [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md).

---

## CLI reference

### `lbm` — run a simulation

```
lbm -c config.yaml [-v 0|1|2] [--clear]
```

| Option | Description |
|--------|-------------|
| `-c, --config` | Path to the YAML configuration file (default `config.yaml`) |
| `-v, --verbose` | Log level: 0=warning, 1=info, 2=debug |
| `--clear` | Delete the historical simulation-result folders |

### `paraLbm` — ParaView visualization

```
paraLbm -d <data folder>
```

Locates the `.pvd` file in the folder automatically and opens it with the system-installed ParaView.

### `pvLbm` — built-in visualization

```
pvLbm -d <data folder>
```

Views the results directly with the built-in PyVista browser; no ParaView installation required.

---

## Directory structure

```
lbm/
├── src/
│   ├── cli.py                    # CLI entry point
│   ├── LBM/
│   │   ├── app.py                # Application orchestration (config load → solver run)
│   │   ├── common/               # Shared mixins and base classes (_eq/_ibm/_shared_io/_snode, …)
│   │   ├── config/               # Config loading/validation + case factory (_case_factory, config.yaml, …)
│   │   ├── LBM2D/                # 2D LBM solver
│   │   │   ├── _core.py          # Core base class (D2Q9 lattice)
│   │   │   ├── _evolution.py     # Collision / streaming
│   │   │   ├── _boundary.py      # Boundary conditions
│   │   │   ├── _thermal.py       # Thermal transport
│   │   │   ├── _chemical.py      # Chemical reactions
│   │   │   ├── _scalarField.py   # Scalar-field base class
│   │   │   ├── _io.py            # Input / output
│   │   │   ├── _info.py          # Info / logging
│   │   │   ├── _initialize.py    # Initialization
│   │   │   └── __init__.py       # LBM2DSolver composite class
│   │   ├── LBM3D/                # 3D LBM solver (D3Q19 + D3Q7)
│   │   ├── LBM_ax/               # Axisymmetric solver (D2Q9)
│   │   ├── run/                  # SimulationRunner
│   │   ├── util/
│   │   │   ├── flag.py           # Enum / flag definitions
│   │   │   ├── constant.py       # Physical constants + element molar masses
│   │   │   └── math.py           # Math utilities
│   │   └── GEO/
│   │       └── STL.py            # STL geometry generator
│   ├── cantera_tool/
│   └── visualization_tool/
│       ├── PVD.py                # PVD/VTK exporter
│       └── PvViewer.py           # Built-in PyVista browser
├── examples/
│   ├── benchmark/                # Benchmark cases (validation set)
│   │   └── BENCHMARK_REFERENCE.md# 📖 Benchmark configuration reference (incl. known pitfalls)
│   ├── 2D/                       # 2D simulation examples
│   ├── 3D/                       # 3D simulation examples (incl. a full pyrolysis case)
│   └── DPM/                      # Discrete particle method (DPM) examples
├── tests/                        # Unit tests
├── scripts/                      # Dev / validation / CI scripts (Makefile entry points)
├── frontend/                     # Web console (frontend and backend separated; not part of solver runtime)
│   ├── server/                   # FastAPI backend (thin routers / thick services)
│   ├── web/                      # React + Vite + TypeScript frontend (source under src/)
│   ├── workspace/                # Runtime state: cases / runs / stl (not committed)
│   ├── check_connectivity.py     # Connectivity check (requires a running backend)
│   ├── check_migration.py        # Migration self-healing check (no server needed)
│   └── DEVELOPMENT.md            # Console development guide (data contracts / pitfalls)
├── docs/                         # Documentation
│   ├── API.md                    # API reference → [`api/`](api/) (per module)
│   ├── CONFIG.md                 # Configuration → [`config/`](config/) (per section)
│   ├── audit/                    # Theory, solver and current-worktree audits
│   ├── archive/                  # Historical context and old plan snapshots
│   ├── reference/                # Reference notes (papers are local-only and not tracked)
│   ├── dev/                      # Architecture, deep dives and developer handover docs
│   └── INDEX.md                  # Documentation index
├── tests/docs/experiments/       # Reproducible validation and experiment reports
├── data/
│   └── reference/                # Reference data (Park 2010 pyrolysis yields)
├── Makefile                      # Solver-side command entry points (test / lint / typecheck)
├── pyproject.toml                # Project configuration
├── CONTRIBUTING.md                     # Developer guide and architecture conventions (Chinese primary version; .zh.md is a summary)
└── README.md                     # English project entry point
```

> For the console code map (which file owns what, and what a change ripples into), see
> [`frontend/DEVELOPMENT.md`](../frontend/DEVELOPMENT.md).

---

## Citation

If you use this project in your research, please cite it. Machine-readable
citation metadata lives in [`CITATION.cff`](../CITATION.cff) at the repository root
(rendered as "Cite this repository" on GitHub and Gitee):

```bibtex
@software{LBM2026,
  author = {Yue, Zeshi},
  title = {LBM: Multi-Physics Lattice Boltzmann Framework for Biomass Pyrolysis},
  version = {0.2.0},
  year = {2026},
  url = {https://gitee.com/yuezeshi/lbm_multiphysics}
}
```

**Author**: Zeshi Yue (岳泽世)
**Email**: 609190542@qq.com
**Licence**: MIT
