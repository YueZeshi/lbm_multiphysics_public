# R25 Orifice Investigation Handoff — Historical Snapshot (2026-10-29)

> This is a historical investigation, not a validation of current `develop`. The old checkpoint and reconstructed geometry did not match. The findings below are bound to the investigation trees and files named here; a new hash-bearing checkpoint is required to resume a same-state budget.

## Historical setup and recorded readings

- The task was to determine whether the downstream mass-flux increase in an R25 axisymmetric orifice was fixable or an inherent discretization effect.
- The long-run checkpoint was an f32 `(122, 960)` G field from source tree `e6e692c3`; its run report was associated with `develop@36414b1d`. The checkpoint recorded 918 solid cells.
- The long-run cell-centered reference flux from z=5 to 115 mm was reported as 81.980286 to 82.392636 mL/min (+0.503%). The report itself cautioned that this steady-window screen does not prove axial conservation.
- A one-step population-link probe reported 81.983789 to 82.400908 (+0.509%). Its residual included collision/source and radial terms and was not closed.
- A production strict-AB Poiseuille comparison was a different geometry and could not rule out an R25-specific issue.

These are preserved as historical readings only. The original ledger/collision diagnostic did not establish a complete same-state budget.

## Geometry/checkpoint mismatch discovered later

On the investigation tree `develop@36414b1d`, `audit_ax_orifice_population_ledger_shells.py` and `audit_ax_orifice_collision_zero_mode.py` refused to run because of the geometry-mask guard. Checking out the older `e6e692c3` source tree did not fix this: the checkpoint still raised `ValueError: checkpoint geometry mismatch`.

The checkpoint mask was `(122, 960)` with 918 solid cells; solids occupied radial rows 20–121 and axial columns 0–8, while rows 0–19 were all fluid. The tracked configuration available then, after the recorded geometry adjustment, could not regenerate this mask. The checkpoint had no config hash, geometry metadata, or initialization snapshot from which to infer the original mask uniquely. Therefore the old G populations cannot safely be paired with the later reconstructed geometry.

Do not hand-edit the mask, bypass the guard, or claim a strict same-state budget from these data.

## Recoverable configuration is a new geometry, not a checkpoint reconstruction

`configs/ax_jet_R15mm_bore_r2_5mm_recoverable.yaml` was created as a new reusable geometry template using cylinder + annular box + global invert. The historical report recorded a 122×960 grid and 1,768 solid cells for that configuration. It does **not** match the old checkpoint mask (918 solid cells) and was not established as the source of the old run. Its geometry-loading check did not constitute a long-run stability or flux validation.

A separate short trial dated 2026-10-30 is also historical and its recorded configuration hash does not match the currently committed YAML; see `ax_orifice_r25_trial_2026-10-30/README.md`. Do not treat that trial's finite short run as current validation.

## Current conclusion and next steps

The old evidence does not establish an inherent axisymmetric error, a fix, or a fully explained 0.5% flux bias. To continue:

1. Recover the actual original initialization geometry or provide a reproducible old-run package if the old checkpoint is to be analyzed.
2. Otherwise, start a new run from the current config and immediately record config hash, solid-mask hash, and solver commit in its checkpoint/report.
3. Validate the new geometry and run a short smoke test before any long run.
4. For a matching checkpoint, close radial/axial link fluxes, collision/source zero moments, boundary exchange, and inventory change together.
5. Until that closure exists, do not alter the flow kernel, add mass projection compensation, or change the flux formula based on the historical readings.
