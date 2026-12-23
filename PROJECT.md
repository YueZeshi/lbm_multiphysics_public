# LBM — Multi-Physics Lattice Boltzmann Framework

> **说明**：本文是项目说明（定位、能力、架构与历史读数），不是规则书。
> **开发 / 测试 / 合并的现行规则以 [`CONTRIBUTING.md`](CONTRIBUTING.md) 为准**，本文不重复规则。
> **文中 dated 读数按 `CONTRIBUTING.md` G1 处理**：历史读数只代表当时的树，不得当作现状引用。

**Version**: 0.2.0 | **Author**: Zeshi Yue (岳泽世) | **License**: MIT

A [Taichi](https://www.taichi-lang.org/)-powered multi-physics LBM framework for **biomass pyrolysis** simulation.

---

## Project Overview

### Positioning

LBM is a Taichi-based multi-physics Lattice Boltzmann framework focused on coupled **biomass pyrolysis** simulation:

- Fluid flow (D2Q9 / D3Q19)
- Convective heat transfer + solid/liquid dual temperature (D2Q5 / D3Q7)
- Multi-component chemical reactions (Arrhenius, Park mechanism)
- Porous media flow (Darcy, Darcy-Forchheimer, Ergun)
- Thermal radiation

**Core design philosophy**: YAML-config-driven + Taichi GPU acceleration + modular mixin architecture.

### Key Capabilities

| Capability | 2D | 3D | Notes |
|:-----------|:---|:---|:------|
| BGK collision | ✅ | ✅ | ω ≥ 1.8 cap |
| MRT collision | ✅ | ✅ | Inlined matrices, s_magic stability |
| AB streaming | ✅ | ✅ | Dual-buffer f+F |
| AA streaming | ✅ | ✅ | Single-buffer in-place update |
| SLBM (simplified LBM) | ✅ | ✅ | No distribution functions, only ρ,u |
| Dual temperature model | ✅ | ✅ | D2Q5 TF + TS |
| Chemical reactions | ✅ | ✅ | Arrhenius mechanisms, configurable |
| Porous media | ✅ | ✅ | Darcy + Forchheimer |
| Radiation | ✅ | ✅ | Surface symmetric radiation |
| Particle DPM | 🧪 experimental | 🧪 experimental | Euler-Lagrange two-way coupling; Python API only, not wired into runner (docs/dev/dpm-experimental-decision.md) |
| Axisymmetric model | ✅ (ax) | ❌ | Volumetric axial D2Q5 advection-diffusion, LBM_ax solver |
| Sparse grid | ✅ | ✅ | `ti.root.pointer` block-sparse; memory scales with the empty fraction of the grid |
| Sparse result consistency | ✅ bitwise | ✅ bitwise | sparse and dense runs agree bitwise (gate) |

### Code Scale

Counts are deliberately not pinned here — read them from the current tree
(`git ls-files src/LBM` for the file list, `cloc src/LBM` for lines). Any number
in a dated report is a snapshot of that tree (`CONTRIBUTING.md` G1), not the current size.

```
tests/      core / flow / scalar / misc / axisym + benchmark
examples/   2D / 3D / benchmark case configurations
```

---

## Architecture

### Module Structure

```
src/LBM/
├── app.py               # YAML orchestration entry point
├── common/              # Shared mixins & base classes
│   ├── _eq.py           #   equilibrium functions
│   ├── _ibm.py          #   immersed boundary method (direct forcing)
│   ├── _reaction_base.py#   shared reaction/chemistry base
│   ├── _scalar_base.py  #   shared scalar field base
│   ├── _shared_io.py    #   2D/3D shared IO mixin
│   ├── _snode.py        #   sparse node allocation
│   ├── _specie_base.py  #   shared species thermodynamics
│   └── _thermal_base.py #   shared thermal functions
├── config/              # Config subsystem
│   ├── _case_factory.py #   case factory (config-driven runs)
│   ├── _config_loader.py#   YAML loading
│   └── _config_validator.py # config validation
├── GEO/                 # STL geometry tools
├── LBM2D/               # 2D solver (D2Q9 flow + D2Q5 scalar)
├── LBM3D/               # 3D solver (D3Q19 flow + D3Q7 scalar)
├── LBM_ax/              # Axisymmetric solver (volumetric axial)
├── run/                 # SimulationRunner
└── util/                # Enums, constants, utilities
```

### Mixin Hierarchy

```
LBM2DSolver
├── LBM2DEvolution        — step, AB/AA/SLBM dispatch
├── LBM2DBoundary         — BC application
├── LBM2DInput            — User configuration interface (setter surface)
├── LBM2DOutput           — VTK/PVD output
├── LBM2DInitialization   — Field initialization
├── LBM2DInfo             — Description/logging
├── LBM2DSampling         — Diagnostic sampling
└── LBM2DBase             — __init__, field allocation, physical properties
```

### Four Streaming Modes

| Mode | Enum value | Memory | Best for |
|:-----|:-----------|:-------|:---------|
| **AB** | `STREAMING_MODEL.AB` | 2× distribution buffers | CPU, debugging, default |
| **AA** | `STREAMING_MODEL.AA` | 1× distribution buffer | GPU-optimal |
| **ET** | `STREAMING_MODEL.ET` | 1× distribution buffer | LBM2D twisted-pull (Lehmann 2022); full BC support |
| **SLBM** | `STREAMING_MODEL.SLBM` | ρ,u only (4 values/cell) | GPU bandwidth-bound cases |

> Streaming names were unified in: SPLIT → AB, EVENODD → AA, SIMPLIFIED → SLBM.

### Collision Models

| Model | D2Q9 | D2Q5 | D3Q19 | D3Q7 |
|:------|:-----|:-----|:------|:-----|
| BGK | ✅ | ✅ | ✅ | ✅ |
| MRT | ✅ (inlined 9×9) | ✅ (inlined 5×5) | ✅ (inlined 19×19) | ✅ (inlined 7×7) |

---

## Validation & Results

### Standard Benchmarks

| Benchmark | Config | Gate |
|:----------|:-------|:-----|
| Poiseuille flow | 2D AB BGK | `tests/flow/test_lbm2d_poiseuille.py` |
| Lid-driven cavity | 2D/3D AB + AA | `tests/flow/test_lid_driven_cavity.py` |
| Bouzidi curved wall | 2D AB BGK | `tests/flow/test_lbm2d_bouzidi_aa.py` |

Numeric pass bands belong to the gates; this overview does not restate them.

### Pyrolysis cases

Case configurations are data, not code: each study is a YAML case file under
`configs/` (list them with `git ls-files configs`). This overview does not pin
case names, operating points or per-case readings — the case file owns the
operating point and the report owns the readings (`docs/audit/`,
`tests/docs/experiments/`).

### Reaction mechanism

The pyrolysis mechanism is Arrhenius kinetics supplied by the case file:
pre-exponential factor `A`, temperature exponent `b`, activation energy `Ea`,
stoichiometry, and the enthalpy of each reaction. Mechanism constants are
configuration data — read the case file for the values in force.

---

## Performance (MLUPS)

MLUPS = Mega Lattice Updates Per Second = (Nx × Ny × Nsteps_per_log) / (Δt_wall × 10^6)

Throughput is machine-, backend- and grid-dependent, so this overview carries no
readings. Probe the machine with `python scripts/detect_arch.py`, then measure MLUPS
on the target machine with the case you care about. CPU is the reference backend for
development and small grids; CUDA, Vulkan and Metal target production runs, with the
speedup depending on the hardware and on how large the grid is.

---

## Code Quality

### Test Coverage

```
tests/
├── core/       — config validation, enums, math, collision matrices, IO
├── flow/       — LBM2D/LBM3D flow, Poiseuille, lid-driven cavity, IBM, MRT full
├── scalar/     — thermal, chemistry, diffusion, radiation, BC cross-format
├── misc/       — end-to-end, config validation, case factory, preflight
├── axisym/     — axisymmetric solver verification
└── benchmark/  — benchmark harness
```

Run with `make test` (fast) / `make test-all` / `make test-all-serial` (memory-bounded).

### Code Audit Findings

Audit reports, and the item-by-item findings behind them, live under `docs/audit/`.
This overview does not restate those item lists or their counts.

**Deferred** (2 items, high-risk):
- f32/f64 MRT code unification (core collision logic)
- 2D↔3D code duplication extraction

### Optimization Ideas

See skill `reference/lbm-optimization-ideas` for the catalogue of directions.

---

## Case Gallery

Studies ship as YAML case files under `configs/`: mechanism calibration, isothermal
benchmarks, particle-resolved convection, high-temperature radiation, layered tube
furnaces, ideal-gas mode, and temperature scans. List the actual files with
`git ls-files configs` — each case file owns its geometry, mechanism and operating
point, so this overview does not enumerate them.

> Former `examples/2D/pyrolysis/runs/` cases were migrated to `configs/`.

---

## Quick Start

```bash
# Install (creates .venv, solver stack + frontend group + dev group)
uv sync
source .venv/bin/activate

# Run simulation
lbm -c configs/<case>.yaml -v 1

# Config validation (no run)
lbm -c config.yaml -k

# Verify mode (lightweight diagnostics)
lbm -c config.yaml --verify -v 1

# View results
pvLbm -d vtk
```

### CLI Options

| Option | Description |
|:-------|:------------|
| `-c, --config` | YAML config path |
| `-v, --verbose` | log level (0=warning, 1=info, 2=debug) |
| `--clear` | clear previous result directory |
| `--restart` | resume from checkpoint (auto=auto-detect) |
| `--slbm` | use SLBM simplified solver |
| `-k, --check-config` | validate config only, no run |
| `--verify` | verify mode (lightweight diagnostics, no VTK) |

---

## Citation

```bibtex
@software{LBM2026,
  author = {Yue, Zeshi},
  title = {LBM: Multi-Physics Lattice Boltzmann Framework for Biomass Pyrolysis},
  version = {0.2.0},
  year = {2026},
  url = {https://gitee.com/yuezeshi/lbm_multiphysics}
}
```

Primary repository: <https://gitee.com/yuezeshi/lbm_multiphysics> · GitHub mirror:
<https://github.com/YueZeshi/LBM_porousChem>. Machine-readable metadata:
[`CITATION.cff`](CITATION.cff).

---

*Document generated: | auto-maintained | see `CONTRIBUTING.md` for AI-assisted development context*
