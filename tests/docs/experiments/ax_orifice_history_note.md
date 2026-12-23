# R25 Orifice — Historical Evidence Index

This index is for historical investigation material from 2026-10-28 through 2026-10-30. It is not evidence of a current-tree rerun. The old checkpoint, reconstructed geometry, and current recoverable YAML are different states and must not be combined as one verified budget.

## Records and limitations

- `ax_orifice_flux_bias_audit_2026-10-29.md`: historical one-step population-link and Poiseuille comparison readings. The reported residual was not closed, and the checkpoint/config geometry mismatch means these readings are not a verified same-state conservation result.
- `ax_orifice_flux_investigation_handoff_2026-10-29.md`: historical follow-up showing the checkpoint geometry could not be reconstructed from available metadata, including on the old source tree.
- `configs/ax_jet_R15mm_bore_r2_5mm_recoverable.yaml`: a newly constructed geometry template, not the source geometry of the old checkpoint.
- `ax_orifice_r25_trial_2026-10-30/README.md`: historical short run on a new geometry. Its recorded config hash does not match the YAML now in the repository.

Binary checkpoint, field arrays, and image outputs remain in the local experiment archive and are intentionally not part of this commit.
