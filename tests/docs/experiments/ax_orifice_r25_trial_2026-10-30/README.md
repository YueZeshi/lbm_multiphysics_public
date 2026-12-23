# R25 axisymmetric orifice — short trial report

**Historical trial report; not a current-tree validation.** This run was recorded on tree `13d0f7be897533cb26d277a6eec4c04f696ec3da`; its recorded config hash does **not** match the YAML currently present in the repository. Treat all values below as historical only until the matching config or a new rerun is archived.

**Date:** 2026-10-30 (Asia/Shanghai)
**Config:** [`configs/ax_jet_R15mm_bore_r2_5mm_recoverable.yaml`](../../../../configs/ax_jet_R15mm_bore_r2_5mm_recoverable.yaml)

**Git tree:** `13d0f7be897533cb26d277a6eec4c04f696ec3da`
**Status:** 2,400 steps completed, finite through the final sample.

## Run setup and result

| Quantity | Measured value |
|---|---:|
| Axisymmetric grid | **122 × 960 = 117,120 cells** |
| Spacing / timestep | DX = 0.125 mm; DT = 1.0416667e-4 s |
| Model | BGK, AB, f32, CPU |
| Trial duration | 0.25 s = 2,400 steps |
| Wall-clock | 203.85 s (0.08494 s/step) |
| Density range at final sample | 0.99665–1.10194 (lattice density) |
| Max speed at final sample | 0.07192 LU = **0.08630 m/s** (using DX/DT = 1.2 m/s per LU) |
| Configured inlet speed | 0.0684 m/s |

No non-finite state occurred during the sampled interval. The maximum speed is modest and finite; this supports only a short-time smoke result, not long-term stability.

## Actual solid mask read back from the solver

![Actual solid mask](solid_mask.png)

The bitmap is the `lb.solid` field captured after loading/initialization, not a hand-drawn geometry. Dark cells are solid. Measured mask:

- 1,768 solid cells and 115,352 fluid cells.
- Inlet plane `z=0` has **20 radial fluid cells**, matching the intended 2.5 mm opening at this resolution; the annulus outside the bore is blocked upstream of the plate.
- The global inversion closes the outermost radial row at all **960/960** axial planes.
- The complement geometry gives solid cells outside the bore for the upstream inlet-plenum segment and the orifice plate; the 1 mm plate itself appears at the left of the plot, opening into the downstream annulus. The bitmap is shown with axial coordinate horizontally and radius vertically.
- Mask SHA-256: `b4eeddb80756269f733bf668b3221495d09c376f3ad9fd1785b7a505789cf4d7`.

## Velocity field

![Final velocity magnitude](velocity_final.png)

Final plotted field is velocity magnitude in LU, with solid cells masked. Convert with `u_SI = u_LU × DX/DT = 1.2 u_LU m/s`. Final section-wise **cell-centered macro volume flux** (mL/min) at axial grid columns `j=[8,16,32,64,128,240,480,720,900]`:

| j | z (mm) | first sample, 0.0104 s | final, 0.25 s |
|---:|---:|---:|---:|
| 8 | 1 | 72.695 | 68.464 |
| 16 | 2 | 78.856 | 68.432 |
| 32 | 4 | 90.183 | 68.362 |
| 64 | 8 | 8.255 | 68.256 |
| 128 | 16 | ~0.0001 | 68.177 |
| 240 | 30 | ~0.0001 | 67.682 |
| 480 | 60 | ~0.0001 | 66.848 |
| 720 | 90 | ~0.0001 | 121.667 |
| 900 | 112.5 | ~0.0008 | 124.295 |

The very early axial sections show a startup wave; by 0.25 s the near/mid-domain values are around 67–68 mL/min. The large 90–112.5 mm values at this one transient endpoint are inconsistent with the nearer sections and are **not** evidence of steady through-flow or a settled mass balance. This trial did not run to a steady state and should not be used to judge the previously observed ~0.5% steady axial flux growth.

## Deliverables and reproduction

- `trial_report.json` — full sampled JSON, config hash, mask hash, grid, wall time, density/speed and section fluxes.
- `trial_fields.npz` — sampled rho and axial velocity, final actual solid mask, and r/z coordinates.
- `solid_mask.png` — actual solid mask visualization.
- `velocity_final.png` — final speed magnitude visualization.
- Runner: [`scripts/experiments/run_ax_orifice_r25_trial.py`](../../../../scripts/experiments/run_ax_orifice_r25_trial.py).

The old step-400,000 checkpoint mask is **not claimed to match** this current config. The trial is a new-geometry short smoke run, not a conservation/format proof or a production-length validation. The section quantity is macro volume flux `Σ(2π r dx ρ u_z)`; it is not the exact destination-population link flux used by the previous conservation audit.
