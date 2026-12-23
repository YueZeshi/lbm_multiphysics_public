# T03/T05 after the gas-mass bookkeeping fix: full p3 rerun (2026-12-02)

> Evidence report. Everything below comes from a full 0–650 s rerun of the
> T736 p3 arm on the repaired code (`0d1283457`, gas-phase mass bookkeeping:
> phi boundary seeding + frozen reference-state source conversion). This is a
> verification arm, **not** a replacement for the archived paper numbers and
> **not** a performance measurement. Machine-local paths are marked as such.

## 1. Question and setup

The earlier full-length rerun (`T736_p3_budget`, before the code repair) still
left a direct mass-book residual of **16.71 %** of the initial inventory at
t = 650 s, despite the reaction-source unit correction. The repair on
`origin/develop` addresses two independent bookkeeping defects (see
`tests/docs/experiments/mass_conservation_fix_2026-12-02.md`): D2Q5 scalar
boundary reseeding wrote `Y` instead of `phi = rho_lat*Y`, and the flow and
species source books used different physical↔lattice conversion factors.

New arm (machine-local paths under `D:/yzs/lbm_multiphysics`):

| Item | Value |
|---|---|
| Config | `configs/cf_t03_2026-12-02/T736_p3_mcons.yaml` |
| Derived from | `configs/cf_t03_2026-12-02/T736_p3_budget.yaml` + `gasState.sourceDensity: fixed`, `sourceTRef: 305.0` |
| Physics | 736 K, Park model-3, band deposition, 3 passes, DX = 1 mm, DT = 0.0025 s, endTime = 650 s, CUDA |
| Sampling | same global integrals as the pre-fix budget arm; checkpoints every 5 s |
| Results | `runs/cf_t03_2026-12-02/T736_p3_mcons/`, `runs/cf_t03_2026-12-02/checkpoint_T736_p3_mcons/`, `runs/cf_t03_2026-12-02/T736_p3_mcons_budget_run.log` |
| Validation | `--check-config`: PASSED; run: step_260000, t = 650.0025 s, vmax = 0.046984, tmax = 736.081 K, exit 0 |

## 2. Mass-book accounting

Flow/species mass on the lattice is `phi = rho_lat`; with `sourceDensity: fixed`
the physical-to-lattice factor is frozen at
`lam0 = P0/(R*T_ref) = 100000/(296.803052*305) = 1.1046680626 kg/m3`.
Solid global integrals are already physical kg/m3. Face flux uses the ring
measure `2*pi*r_i*DX^2/DT` and the trapezoidal time integral over the 5 s
checkpoints; no reconstructed face values are used.

Initial inventory: `M_s(0) = 5.4055555e-03 kg`, `M_g(0)_lat = 2.7482654e-03`,
so `M0_lat = 8.1538209e-03` and `M0_phys = M_s(0) + lam0*M_g(0)_lat =
8.4414765e-03 kg`.

| t (s) | residual (lattice units) | residual (physical, kg) | relative to M0_phys |
|---:|---:|---:|---:|
| 25 | -4.347e-05 | -4.802e-05 | 0.57 % |
| 125 | -8.011e-05 | -6.449e-05 | 0.76 % |
| 255 | -3.477e-04 | -8.880e-05 | 1.05 % |
| 400 | -4.904e-04 | -1.092e-04 | 1.29 % |
| 550 | -5.159e-04 | -1.291e-04 | 1.53 % |
| 650 | -5.270e-04 | -1.413e-04 | **1.67 %** |

For comparison, the same ledger on the pre-fix full-length arm gave a
**+16.71 %** residual at t = 650 s, and a naive temperature-dependent
`lam(T)` conversion gave -37.21 %. The repair therefore removes the bulk of
the direct mass-book residual; it does not make it exactly zero. The
remaining 1.67 % is consistent with the 2.27 % residual of the coarse 2 mm /
100 s diagnostic and with its stated causes: cell-centre face values without
reconstruction, 5 s checkpoint spacing, and the missing axisymmetric species
boundary ledger. The preregistered <1 % criterion is still missed, so this
arm is recorded as **near-closed / diagnostic**, not as a conservation proof.

The species-carrier check `sum_k phi_k` tracks the flow `rho` to within
~1.7e-05 lattice mass (~0.6 % of the gas inventory) over 25–650 s; using the
species sum instead of `rho` for the gas inventory makes the residual slightly
worse (1.9 % at 650 s), so the flow-based ledger is the one reported.

## 3. T05 pointwise closure after the repair

`Y_k = max(phi_k,0)/sum_j max(phi_j,0)` remains exactly normalised by
construction. The raw transport diagnostic `sum_k phi_k/rho_lat` improved in
the domain mean but is still not exact locally:

| t (s) | raw mean | raw min | raw max | max abs err | negative cells | Y_k > 1 cells |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | 0 |
| 60 | 0.99396 | 0.98224 | 1.00257 | 1.78 % | 0 | 0 |
| 120 | 0.99316 | 0.88899 | 1.00493 | 11.10 % | 0 | 0 |
| 400 | 0.99171 | 0.64487 | 1.00412 | 35.51 % | 0 | 0 |
| 650 | 0.99393 | 0.98247 | 1.00299 | 1.75 % | 0 | 0 |

Pre-repair means were 0.976–0.982 (max local error 9.77 % at t≈120 s). The
worst post-repair cell is the axis centre at z≈0.15 m during active pyrolysis
(rho_lat = 1.714, solid = 0.306, N2 = 0.327, tar = 0.170, syngas = 0.149);
local source terms still satisfy `lam0*sum(sp_dS) = drho` there, so the
deficit is a transport/closure issue, not a stoichiometry error. No negative
species and no `Y_k > 1` occur anywhere. The preregistered `<1e-6` criterion
applies to normalised fractions (still exact), not to this raw diagnostic;
reducing the raw error is a separate transport-format study.

## 4. Reproduce

```bash
# repo root; use the LBM venv python
.venv/Scripts/python.exe -X utf8 -m cli -c configs/cf_t03_2026-12-02/T736_p3_mcons.yaml --check-config
.venv/Scripts/python.exe -u -X utf8 src/cli.py -c configs/cf_t03_2026-12-02/T736_p3_mcons.yaml
.venv/Scripts/python.exe -X utf8 scripts/experiments/analyze_t03_mcons_budget.py
.venv/Scripts/python.exe -X utf8 scripts/experiments/verify_t03_single_ledger.py          # 修复前 T736_p3 单口径
.venv/Scripts/python.exe -X utf8 scripts/experiments/verify_t03_single_ledger.py _mcons   # 修复后 T736_p3_mcons 单口径
```

The analysis script writes `_tmp/t03_mcons_report_mcons.json` (gitignored).
Scratch helpers used during diagnosis (`_tmp/inspect_t05_min.py`,
`_tmp/compare_t05_sums.py`, `_tmp/t03_phi_vs_rho.py`, `_tmp/t03_m0.py`) are
not evidence and stay out of the repository.

## 5. Boundaries

- No number here may be copied into `data/facts.yaml`, the paper, figures or
  the response letter without a committed code tree and a new fact id.
- The repair changes bookkeeping only; kinetics, heat transfer and radiation
  are unchanged, and the archived p3 numbers remain from the pre-fix code.
- `scripts/experiments/verify_t03_single_ledger.py` is an independent attempt to reproduce the single-ledger closure reported in the documentation repo (`reviews/2026-12-02_T03_mass_closure_resolved.md`). It reproduces the reported `S_lat` and `ΔM_g_lat`, but its 5 s checkpoint face-flux integral gives `F_net = -5.518e-03` (the closure report uses `-5.649e-03`); the resulting gas residual is `-1.33e-04` (`4.82 %` of `M_g(0)`), not `0.71 %`. The original `_tmp/diag_drho_source.py` is not committed, so the closure's flux口径 is not yet independently traceable; this does **not** reinstate the 16.71 % mixed-unit result but leaves a provenance gap.
- The companion regression gate
  `tests/axisym/test_ax_pyro_mass_source.py::test_source_without_companion_leaves_the_gas_cold`
  was already red on `origin/develop` before this arm: it pinned the retired
  additive birth-enthalpy law `dT = T_s*drho/rho`, which is inert for the
  shipped mixing form `dT = (T_s - T_f)*drho/rho` when T_s = T_f. It has been
  updated here (fixture seeds the solid 100 K above the gas; ON must warm the
  pore gas, OFF must not) and now passes: the full file is
  `26 passed in 67.23 s`. This is a test-expectation correction, not a code or
  physics change.
