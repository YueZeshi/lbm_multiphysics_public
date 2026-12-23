# Contributing

Thanks for your interest in LBM (multiphysics lattice Boltzmann solver for biomass pyrolysis).
This repository is released under the MIT licence; contributions are welcome under the same terms.

## Development setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Taichi needs a working CPU backend
and, optionally, a GPU.

```bash
make setup        # uv sync + dependency environment check
make test         # fast test lane
```

## Tests and checks

| Command | What it runs |
|---|---|
| `make test` | fast lane (`-m "not slow"`) through the serialized runner |
| `make test-slow` | daily lane, including the slow axisymmetric/conservation gates |
| `make test-sweep` | multi-point ladders, convergence order and full-grid sweeps |
| `make test-affected REF=HEAD~3` | only the lanes touched by a change |
| `make lint` | syntax check, documentation path check, ruff |
| `make typecheck` | mypy on the configured modules |
| `make validate` | physics validation script |

Run at least `make test` and `make lint` before opening a pull request. Slow lanes matter when a
change touches kernels, boundary conditions or conservation bookkeeping.

## Branches and pull requests

The branch and merge model is described in [`docs/dev/branch-management.zh.md`](docs/dev/branch-management.zh.md).
In short: feature work happens on a topic branch, and `main` is the stable baseline. Keep pull
requests focused, and state what was measured rather than what is expected.

## Commit messages

Conventional-commit prefixes are used throughout the history, e.g.

```
fix(2d): make the zero-flux wall a population no-op in the NEE scalar BC
test(2d): pin the wall species-source leak for AA/ET/SLBM too
docs(ax): record the wall-position closure
```

Write the subject in the imperative mood and keep it under ~72 characters; put measurements,
commands and caveats in the body.

## Code style

- `ruff` for linting and formatting (line length 100, double quotes, LF endings).
- Public functions and classes carry docstrings; the documentation map is [`docs/INDEX.md`](docs/INDEX.md).
- Paths in documentation are repository-relative; no machine-specific absolute paths.

## Data and reproducibility

Case configurations live in `configs/` and `examples/`; reference data for the validation tests live
in `data/` and `tests/reference/`. A change that alters a reference number should say so explicitly in
the pull request and update the corresponding report under `tests/docs/experiments/`.

## Citation

If you use this code in academic work, cite it as described in [`CITATION.cff`](CITATION.cff).
