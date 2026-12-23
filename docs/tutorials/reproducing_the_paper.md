# Reproducing the paper results

This page maps the results reported in *An axisymmetric multiphysics lattice Boltzmann framework
for pyrolysis of thermally thick biomass particles* to the files shipped in this repository.
It was checked file by file on 2026-12-23; the campaign itself was not re-run while writing it.

## Environment

```bash
make setup            # uv sync + dependency check (Python 3.12)
```

## Six-temperature wood-sphere campaign (main text Figs. 3-5, Tables 1-3)

| Item | Where |
|---|---|
| Case configurations | `configs/park3_ax3r_2026-10-30/T{633,688,736,783,831,879}_p3.yaml` |
| Serial driver | `scripts/experiments/park3_ax3r_run_serial_2026-10-29.py [CFG ...]` |
| Comparison / landmark table | `scripts/experiments/park3_ax3r_compare.py --runs runs/<campaign> --out tests/docs/experiments/<report>` |
| Half-conversion times | `scripts/experiments/park3_all_temps_te50.py` |
| Grid-refinement legs | `scripts/experiments/park3_ax3r_dx05_2026-10-28.py` |
| Digitised measurements | `data/benchmark/ax_macro_tga_legs/`, `data/reference/park2010_yields.csv` |

The serial driver defaults to the `configs/park3_ax3r_2026-10-29/` set; pass configuration paths
explicitly to run a different set, e.g.

```bash
.venv/bin/python scripts/experiments/park3_ax3r_run_serial_2026-10-29.py \
    configs/park3_ax3r_2026-10-30/T736_p3.yaml
```

Legs write under `runs/<campaign>/` (ignored by git).  The six-temperature campaign is a long run:
one leg is millions of cells, so plan hours per temperature on CPU.

## Supplementary comparisons

| Supplement section | Configuration family |
|---|---|
| S5 finite-volume comparison | `data/reference/park_macro_tga_of8/` (`of_ax_level<K>.csv`, `of_3d_level<K>.csv`, `exp_level<K>.csv`, `summary.csv`; six furnace temperatures 633–879 K), `data/reference/of_case_macroTGA_879K/` (OpenFOAM-8 case dictionaries), `docs/audit/tools/build_dataset.py` and `build_3d_dataset.py` |
| S6 radiation deposition | `configs/cf_t09_2026-12-02/T736_p3_{norad,radon_current}.yaml`, `configs/park3_ax3r_2026-10-28/radprobe_dx{05,10,20}.yaml` |
| S7 grid, LTNE, reaction heat | `configs/cf_t08b_2026-12-03/T*_p3_{ltne,quasi_lte}.yaml`, `scripts/experiments/park3_ax3r_dx05_2026-10-28.py` |

## Figures

`scripts/experiments/paper_figures/make_figures.py` regenerates the result figures from run
outputs.  It reads the run directories through `LBM_REPO` and expects the archived output folders
named in its docstring (`output_zuk_ax_879/`, `output_zuk_ax_688_full/`, `output_ax3d_matched/`, ...):

```bash
LBM_REPO=<path to this checkout> python scripts/experiments/paper_figures/make_figures.py
```

Those output folders are run artefacts and are not tracked; they are produced by the campaign
above (or restored from the archived runs).

## Not reproducible from this repository alone

- **Finite-volume reference runs.**  The compiled OpenFOAM-8 solver itself is an
  external code base (`pjzuk/porousGasificationFoam` @ `a9da3e5`), so the CFD runs
  cannot be re-executed from this repository alone.  The resulting six-temperature
  axisymmetric and full-3D comparison tables *are* shipped under
  `data/reference/park_macro_tga_of8/` (see S5 above).  Do not use
  `docs/audit/data/of_3d_level*.csv` — those legacy exports have constant solid
  density and hide the mass loss.
- **Wall-clock timings.**  They depend on the machine and the GPU.

## Status and caveats

- The configurations, drivers, comparison scripts and digitised measurements listed above are
  present in this tree; the mapping was verified by path, not by re-running the cases.
- Reported readings (half-conversion times, residues, temperatures) live in `tests/docs/experiments/`.
  Treat this repository as the code, not as the record of the numbers.
