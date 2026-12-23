# R25 Axisymmetric Orifice — Historical Flux-Bias Audit

**Historical snapshot; not a current-tree validation.** The values below were measured on the historical f32 checkpoint (step 400000) and source tree recorded later in this report. Subsequent isolated-worktree checks found that checkpoint's solid mask cannot be reproduced from the archived geometry/configuration; the one-step budget therefore cannot be treated as a verified same-state closure result.

## Scope and method

The historical R25 orifice run reported an increase in axial flux downstream. Its long-run cell-centered macro integral was recorded as rising from 81.980286 to 82.392636 reference mL/min between z=5 and 115 mm (+0.503%). A separate script reported a one-step production AB population-link measurement. Subsequent checkpoint-geometry review found the checkpoint mask did not match the reconstructed configuration, so these remain historical readings, not reproducible same-state evidence.

The original script was `scripts/experiments/audit_ax_orifice_population_ledger.py`; its cited output was `tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/population_mass_ledger.json`. The report records one-step instantaneous face flux only; the collision/source, radial-link exchange, inventory change, and flux conversion were not closed.

## Historical readings

Reference-density normalized equivalent mL/min (not physically calibrated kg/s):

| z (mm) | flux |
|---:|---:|
| 5 | 81.983789 |
| 10 | 81.999571 |
| 20 | 82.027239 |
| 30 | 82.052861 |
| 45 | 82.118550 |
| 60 | 82.165032 |
| 75 | 82.219467 |
| 90 | 82.273422 |
| 105 | 82.346229 |
| 115 | 82.400908 |

The endpoint increase was recorded as about 0.41712 mL/min (0.509%), similar in scale and direction to the macro-integral difference. It is not proof of a long-term numerical mechanism because the state/configuration match and full budget were not established.

## Historical Poiseuille comparison

The report compared against `configs/ax_poi_comp.yaml` using the helper `scripts/experiments/axisym_production_poiseuille_flux_control.py`, an 8000-step f32 run sampling steps 7001–8000. A custom population-link probe reported 123.882980 to 123.884204 across j=6..28 (0.000987% span), with a stated rho-inventory range of 4.02e-8 in its ring-volume-normalized units. This is a probe-specific supporting result, not a validated conservation gate.

A separate historical slow gate, `tests/axisym/strict/test_guo2009_directed_z_bc.py::test_zh_open_face_mass_flux_budget`, was recorded as 1 passed in 63.72 s with `-m slow`. That result is bound to the historical report tree, not this current checkout. It used a macro ring-integral definition and an inlet-development region; it does not prove the R25 orifice case is correct or explain its reported readings.

## Interpretation and limitations

- Jet spreading alone does not create mass in a closed, source-free incompressible domain; a matching net mass-flow definition should be constant. A change requires inventory, boundary exchange, sources, or a numerical/measurement accounting issue.
- The historical readings were described as an unexplained case-specific difference, not a universal axisymmetric or LBM defect.
- The Poiseuille case is a different geometry and development state; it cannot rule out an R25-specific issue.
- The checkpoint mask was later found to be incompatible with the recorded reconstructed geometry. Do not pair its populations with the later recoverable YAML or claim the numbers are a verified same-state budget.
- The follow-up handoff is `ax_orifice_flux_investigation_handoff_2026-10-29.md`; it records that the checkpoint cannot be reproduced from the available metadata and calls for a new checkpoint containing configuration/mask hashes and solver commit.

## Historical version note

This report was continued after a 2026-10-29 sync on an older local tree. Its backup, stash, and validation notes describe that historical operation only; they are not evidence about current `develop`.

## Related records

- `tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/steady_state_report.md` (local historical output)
- `tests/docs/experiments/ax_orifice_r25_recoverable_2026-10-28/population_mass_ledger.json` (local historical output)
- `tests/docs/experiments/axisym_production_poiseuille_flux_control_2026-10-29/summary.json` (local historical output)
- `scripts/experiments/axisym_production_poiseuille_flux_control.py`
- `tests/axisym/strict/test_guo2009_directed_z_bc.py`
