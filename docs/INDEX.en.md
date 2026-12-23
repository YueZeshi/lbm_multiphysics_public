# LBM Documentation Index

> This index lists **general** documents only: rules, guides, configuration/API references, design
> contracts, conventions. Dated experiment reports, audits and the development log are evidence and are
> found through their directories and `docs/devlog/INDEX.md` (R72/R68); they are deliberately not
> enumerated here — an index that grows per case binds the cases into the core documentation.
> No "last updated" stamp on purpose: such stamps rot silently. Verify any path or count before quoting it.

---

## 1 Rules (authoritative)

| Document | Topic |
|---|---|
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Single list of current rules: `Rxx` hard constraints / `Lxx` adjudicated limits / §11 topical index |
| [../CONTRIBUTING.zh.md](../CONTRIBUTING.zh.md) | Chinese quick view; must not contain rules absent from the main file |
| [dev/branch-management.zh.md](dev/branch-management.zh.md) | Branch model, merge gates and commit flow |
| [dev/doc-conventions.md](dev/doc-conventions.md) | Documentation conventions: language, naming, length budget, tables |

## 2 Getting started

| Document | Topic |
|---|---|
| [../README.md](../README.md) | Repository overview: install, first run, layout, licence and citation |
| [README_zh.md](README_zh.md) ｜ [README.en.md](README.en.md) ｜ [README.fr.md](README.fr.md) | The same overview in Chinese / English / French |
| [CONFIG.md](CONFIG.md) | Minimal working configuration and key index |
| [API.md](API.md) | Python API entry points at a glance |
| [tutorials/README.md](tutorials/README.md) | Tutorial index; two notebooks (quick start, post-processing) |

## 3 Guides (`docs/dev/`)

| Document | Topic |
|---|---|
| [dev/units_guide.md](dev/units_guide.md) | Unit systems: SI ↔ lattice conversion, how `dx`/`dt` are used |
| [dev/dependency-envelope.md](dev/dependency-envelope.md) | Dependency envelope, `uv.lock` pinning, reproduction steps |
| [dev/boundary-condition-system.md](dev/boundary-condition-system.md) | Boundary conditions: types, config keys and implementation mapping |
| [dev/boundary-condition-theory.md](dev/boundary-condition-theory.md) | Boundary-condition theory: closures and distribution-function derivations |
| [dev/checkpoint_restart_guide.md](dev/checkpoint_restart_guide.md) | Checkpoint write/read, restart and cross-format compatibility tags |
| [dev/conservation_audit_method.md](dev/conservation_audit_method.md) | How to audit conservation: which invariant, how the tolerance floor is chosen |
| [dev/validation_guide.md](dev/validation_guide.md) | Validation: lane definitions, gate discipline, threshold provenance |
| [dev/sparse-macro-fields.md](dev/sparse-macro-fields.md) | Sparse macro fields: field layout and updates under a solid mask |
| [dev/lbm_ax_axisymmetric_guide.zh.md](dev/lbm_ax_axisymmetric_guide.zh.md) | Axisymmetric (ax) solver user guide |
| [dev/dpm-experimental-decision.md](dev/dpm-experimental-decision.md) | DPM channel: experimental disposition and its boundary |
| [dev/error_reference.md](dev/error_reference.md) | Error reference: what each message means and what to do |

## 4 Configuration reference (`docs/config/`)

| Document | Topic |
|---|---|
| [config/index.md](config/index.md) | Configuration overview and load order |
| [config/minimal.md](config/minimal.md) | Minimal configuration skeleton |
| [config/basic.md](config/basic.md) | `basic` section: dimension, format, precision, paths |
| [config/geometry.md](config/geometry.md) | `geometry` section: sizes, grids, solid zones and IBM bodies |
| [config/flow.md](config/flow.md) | `flowProperties`: viscosity, equation of state, property channels |
| [config/thermal.md](config/thermal.md) | Thermal section: conductivity, capacity, radiation, temperature normalisation |
| [config/chemical.md](config/chemical.md) | Chemistry section: reactions, species, diffusion form |
| [config/ic.md](config/ic.md) | `initialCondition` section |
| [config/bc.md](config/bc.md) | `boundaryConditions` section |
| [config/output.md](config/output.md) | Output: VTK cadence, checkpoint cadence |
| [config/velocity_profile.md](config/velocity_profile.md) | Inlet velocity profiles (non-uniform / jet) contract |
| [config/multiphysics.md](config/multiphysics.md) | Multi-physics coupling: key combinations when several are on |
| [config/YAML_best_practices.md](config/YAML_best_practices.md) | YAML conventions and common mistakes |

## 5 Python API (`docs/api/`)

| Document | Topic |
|---|---|
| [api/index.md](api/index.md) | API overview and public entry points |
| [api/app.md](api/app.md) | Application layer entry points and run orchestration |
| [api/cli.md](api/cli.md) | Command-line arguments and exit codes |
| [api/solver-2d.md](api/solver-2d.md) ｜ [api/solver-3d.md](api/solver-3d.md) ｜ [api/slbm.md](api/slbm.md) | Solver classes: construction and setters |
| [api/scalar.md](api/scalar.md) | Scalar (temperature/species) transport interface |
| [api/chemistry.md](api/chemistry.md) | Chemistry sources and kinetics interface |
| [api/sampling.md](api/sampling.md) | Sampling, volume and ring-volume conventions |
| [api/enums.md](api/enums.md) | Enums: streaming modes, collision models, boundary models, force models |

## 6 Design contracts (`docs/design/`)

| Document | Topic |
|---|---|
| [design/README.md](design/README.md) | Design-document index and reading order |
| [design/solver_naming_unification.md](design/solver_naming_unification.md) | Pipeline vocabulary: `ab_step_*` / `aa_step_*` / setter naming |
| [design/evolution_refresh_device_only.md](design/evolution_refresh_device_only.md) | Device-only evolution refresh: constraints and consequences |
| [design/ax_nonisothermal_variable_density.md](design/ax_nonisothermal_variable_density.md) | ax non-isothermal variable density: equations, variable conventions, boundaries |

Dated design notes (algorithm flowcharts, retrospectives, feasibility studies, guard-classification
snapshots, restructure records) are **historical snapshots** kept as evidence under R72; they are not
listed individually here.

## 7 Theory, external data and adjudications

| Document | Topic |
|---|---|
| [theory/README.md](theory/README.md) | Property/formula derivations moved out of the code |
| [reference/pyrolysis_kinetics_schemes.md](reference/pyrolysis_kinetics_schemes.md) | Pyrolysis kinetics schemes and parameter provenance |
| [TDW_retired.md](TDW_retired.md) | Retired-switch adjudications and their retirement conditions |

## 8 Conventions and environment

| Document | Topic |
|---|---|
| [CONVENTIONS/PATHS.md](CONVENTIONS/PATHS.md) | Path and file-management conventions |

## 9 Automation integration

| Document | Topic |
|---|---|
| [LBM_TOOLBOX_PLUGIN.en.md](LBM_TOOLBOX_PLUGIN.en.md) | Toolbox plugin interface |

## 10 Evidence and history (discover by directory)

| Location | Content |
|---|---|
| [audit/](audit/) | Audit snapshots (dated); readings are pinned to the commit they were taken on |
| [../tests/docs/experiments/](../tests/docs/experiments/) | Experiment reports and measurement ledgers (dated) |
| [devlog/INDEX.md](devlog/INDEX.md) | Development-log index (one file per day, append-only) |
| [archive/](archive/) | Archive: rule-file migration index, older context |
| [figures/](figures/) | Committed figures (script-generated, referenced by reports) |

The evidence ledger for the 2026-11-01 core-docs decoupling pass (original sentence -> handling -> where the evidence lives) is [audit/core_docs_case_decoupling_2026-11-01.md](audit/core_docs_case_decoupling_2026-11-01.md).

References: papers are **not** tracked here (`.gitignore` marks them local-only, AGENTS R77). Cite a
reference only at a checkable place in the repo — a quoted excerpt inside the relevant report, or a text
file under `tests/docs/experiments/` — never at an invented path.
