# Park3 OF-input alignment experiment

## Status and scope

The six-temperature serial rerun is complete. The aligned simulations used explicitly mapped OF inputs; this was an input-alignment study, not parameter fitting or a claim of full solver equivalence. No solver/kernel source was changed. Each leg was run serially from an isolated `git archive 28a670f3 src` tree, with 120 source-file hashes checked; each per-leg exit record reports return code 0. Retained trajectories are finite, mass/temperature-synchronized, and cover the required physical end times. See `manifest.json`, `pinned_source.json`, `T*_exit.json`, `progress.json`, and `trajectory_evidence.json` for hashes, solver provenance, completion state, and trajectory checks. A concurrent merge changed the shared checkout during the experiment, so five legs were restarted in the isolated `28a670f3` tree; the 879 K leg had already completed on that same source.

Reproduce configurations with `scripts/experiments/park3_of_alignment.py`; the retained `T*_original.yaml` snapshots avoid dependence on temporary source files. The solver was run by `scripts/experiments/park3_of_alignment_pinned_run.py`; do not substitute current shared `src` for pinned source. `scripts/experiments/park3_of_alignment_compare.py` reproduces metrics and plots from retained trajectories. `metrics.json`, `metrics.csv`, and `comparison.png` contain the comparison.

## Input changes

- Convert OF activation temperatures 17800/14000/19000 K with actual solver R=8.314441 J/(mol K), giving Ea=147997.0498/116402.174/157974.379 J/mol; retain Arrhenius prefactors, reaction heats, and yields.
- Gas reference pressure 101325 → 100000 Pa.
- N2/tar/syngas molar masses 28/100/100 → 28.0134 g/mol; inactive drying water remains 18 g/mol; solid pseudo-species unchanged.
- Regenerate gas NASA7 coefficients from original OF values without previous rounding, retaining the existing OF mass-basis convention.
- Replace old gas-conductivity polynomial with existing Eucken implementation and explicit species Sutherland viscosity records; retain derived thermal diffusivity and physical gas volumetric capacity.
- Enable existing pyrolysis birth-enthalpy companion (`pyroMassSourceEnthalpy`); this is source accounting, not fitting.
- Recompute frozen gas diffusivity at each furnace temperature using OF pressure/molar-mass mapping and Sc=1.

## Deliberately retained differences

This is **not** complete OF-model equivalence:

1. Continuous-band radiation (180 m^-1, 1.5 mm band), not OF P1.
2. Gas diffusivity remains a furnace-temperature constant, not local mu(T)/rho(T); the current configuration path cannot supply local diffusivity.
3. Solid conductivity remains bulk-mapped 0.6×OF skeleton K: 0.2046/0.0936 W/(m K), with apparent reference density 630 kg/m³. At initial porosity 0.4 this matches OF composedK=K(1−eps), rhoCp=rho Cp(1−eps). Raw K with the same LBM density would raise initial diffusivity 1.667×, which is not an unambiguous correction. Variable-porosity conservative OF energy evolution is not proved equivalent to frozen-reference local LBM diffusion.
4. Birth enthalpy is enabled, but full variable-mass energy accounting and OF `heatUpGas` phase routing are not proved identical.
5. Geometry, inlet, and pressure-evolution closure remain unchanged to isolate input changes.

Sources: `data/reference/of_case_macroTGA_879K/constant__chemistryProperties`, `data/reference/of_case_macroTGA_879K/constant__thermo.compressibleGas`, and source-bound equation excerpts in `tests/docs/experiments/of_v2606_macroTGA_parameter_map_2026-10-22.md`. An older raw-K recommendation conflicts with the initial effective-property mapping and is not treated as decisive proof.

## Six-temperature results

RMSE uses common digitized experimental windows and lower is better; centre-temperature RMSE excludes unverified constant OF tails. t50 is interpolated/descriptive; X200 is mass loss at 200 s. The 633 K temperature experiment is the digitized Fig.3 638 K curve; 688 K mass experiment is the 683 K column. Exact windows, observation counts, experiment/OF values, and peak temperatures are in `metrics.json`.

| Furnace K | t50 exp / previous / aligned / OF (s) | Mass RMSE previous → aligned (pp) | Centre-T RMSE previous → aligned (K) | Aligned X200 (%) |
|---:|---:|---:|---:|---:|
| 633 | 570.4 / 662.0 / 681.9 / 697.3 | 5.39 → 6.09 | 31.30 → 27.74 | 3.03 |
| 688* | 366.3 / 353.7 / 357.7 / 349.3 | 3.34 → 3.22 | 31.78 → 25.98 | 16.80 |
| 736 | 265.5 / 246.3 / 246.7 / 246.3 | 3.53 → 3.76 | 50.02 → 44.42 | 36.54 |
| 783 | 202.1 / 186.6 / 185.4 / 190.7 | 3.50 → 4.03 | 27.25 → 22.35 | 54.69 |
| 831 | 171.8 / 147.0 / 144.6 / 154.2 | 6.06 → 6.46 | 50.21 → 43.80 | 68.06 |
| 879 | 139.9 / 118.7 / 115.9 / 128.5 | 5.44 → 5.88 | 36.90 → 35.01 | 76.80 |

\* Mass reference for 688 K furnace is 683 K experimental curve, not same-temperature measurement.

### Interpretation

- OF-input alignment reduces centre-temperature RMSE in **all six** legs (about 1.89–5.81 K), while mass RMSE worsens in **five of six**; it improves only at 688 K (0.11 pp). Thus alignment is not a uniform overall improvement.
- At 633 K, aligned LBM mass loss is late (t50 681.9 s vs experiment 570.4 s); OF is also late (697.3 s). Alignment did not resolve this low-temperature discrepancy, which may reflect remaining model/closure differences; it does not justify unexamined kinetics fitting.
- Aligned t50 is earlier than experiment at 688–879 K and later at 633 K; there is no single global faster/slower shift.
- Lower centre-temperature RMSE does not guarantee a better peak. Peak metrics and complete curves should be consulted for peak behavior; RMSE summarizes only the shared digitized interval.
- This is not parameter optimization. Results are conditional on digitized data and the common comparison windows. No repository-wide fast/slow physics tests were run; per-leg completion and postprocessing checks are not a test-suite verdict.

## Validation and evidence

Generated configs passed the canonical codec; `input_reformat_audit.json` records original text hashes and semantic YAML equality. Synthetic postprocessing guard probes are in `comparison_guard_selftest.json`. All six legs have return code 0; source hashes, trajectory SHA256, sample count and end-time coverage are retained. Static checks are not physics tests: repository-wide Ruff failed on unrelated conduction/radiation test edits in the shared checkout, while experiment scripts passed Ruff (`lint_pinned.utf8.log`).

Comparison guards reject nonfinite, empty, nonmonotone solver data and mismatched mass/temperature sampling; digitization duplicate times are averaged; common windows must be reachable. OF constant temperature suffixes are unverified and excluded from temperature RMSE. Previous LBM, aligned LBM, OF axial results, and experiment remain separate references. The run does not establish mathematical equivalence between OF and LBM formulations.
