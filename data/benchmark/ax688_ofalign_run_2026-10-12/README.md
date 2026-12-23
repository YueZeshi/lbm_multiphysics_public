# ax 688 K biomass pyrolysis — production run of

Leg: `configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml`
(25.4 mm wood sphere, epsilon 0.4, 688 K furnace, inlet 0.01 m/s N2,
DX 1e-3 m / DT 5e-3 s, 300 mm tube). Nothing in that config was changed for this
run; the leg is the archive baseline the six-furnace sweep is built on.

Run: 240 000 LU steps = 1200 s, grid 54 x 300 = 16 200 cells, arch x64 CPU,
~900 MLUPS, 22.5 min wall, exit 0, finite throughout
(`tmax` 697.5 K against a 688 K furnace, `vmax` 0.086 LU against a 0.3 limiter).

## Files

| file | what it is |
|---|---|
| `anchors_688_ofalign.csv` | te90/te50/te10, terminal yields, peaks, outlet integrals, mass residual — every number the run produced, with the sampling file each came from |
| `of_compare_688_ofalign.csv` | head-to-head against OF full3d and the Park experiment, **one row per criterion** |
| `mass_balance_688_ofalign.md` | the closure check, written out term by term |

## Headline readings

| quantity | this run | OF full3d | ratio |
|---|---|---|---|
| te10 (wood ≤ 0.10 m0) | 402.25 s | 369.7 s | **1.088×** |
| char / m0 | 0.21592 | 0.23018 | **0.938×** |
| TS centre peak | 696.1 K | 965.8 K (OF's numerical overshoot) | — |

Two things to keep straight when citing these:

* **The 591 s te is a different criterion** (centre `Y_char = 1`) and the benchmark
  report marks it 作废 for te comparisons; B1 closes it as a numerical overshoot above
  the adiabatic bound `|Δh|/cp = 140 K`. The same-criterion OF number is 369.7 s.
* **OF's own char/m0 is 0.2302 against the experiment's 0.27** — a 15 % shortfall that
  is shared, not ours. Report B6 closes this as the benchmark and the experiment
  being on the same side of the gap by the same amount.

## Mechanism notes from this run

* **Intermediate is finished**: it peaks at 1.301e-3 kg at t = 405 s and ends at
  2.87e-6 kg, i.e. 0.22 % of its peak. So char is read off a completed second stage,
  and `char + intermediate = 0.2165` is the terminal solid yield.
* **Heat front outruns the reaction front**: at t = 240 s the solid is already at
  650–690 K across the particle while only the outer ~3 mm shell has converted. The
  char shell then grows inward (visible at t = 480 s), and char's conductivity is
  0.8× wood's (0.20 vs 0.25 W/m·K), which is the `solidK` mechanism the furnace-sweep
  report names as the one whose SHAPE matches the te50 gap.
* **Centre temperature tracks the experiment's centre curve closely** (see the figure
  in `scripts/experiments/ax688_prod_viz.py`), which is why the remaining te10 gap is
  not a bulk-heating problem.

## Reproducing the figures

```
$env:PYTHONPATH='src'
.venv/Scripts/python.exe scripts/experiments/ax688_prod_viz.py
```

Reads this run's `sampling_*` and `vtk_*` directories plus the in-repo reference
curves under `data/reference/park_macro_tga/`, and writes three PNGs into
`_viz_flow_attribution/`. The Park temperature curve is a real 20 s-interval series
from `data/reference/park_macro_tga/688K/experiment/temperature_park.csv`; OF
contributes anchors only, because its full `yields.csv` lives on a WSL path that is
not mounted on this machine — so no OF curve is drawn, only its measured points.

## One instrument lesson worth keeping

The ax VTK series stores the (nr, nz) grid **flattened in an order that is neither
of the two natural reshape orders** — `grid.dimensions` reads (54, 300, 1) while
the point coordinates put radial on x and axial on y. Three reshapes produced three
plausible-looking EMPTY panels before the layout was pinned by mapping each point
back through its own coordinates. `ax688_prod_viz.py::grid` therefore builds the
2-D array from the point coordinates rather than reshaping, and the docstring there
says why.