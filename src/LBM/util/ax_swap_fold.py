"""ax AB: optional fold of the flow D2Q9 rollover into the macro kernel.

Role:
    Performance flag (NOT a physics constant), DEFAULT ON. The per-cell
    ``G_buffer -> G_comp`` copy that ``swap_flow_and_scalar_G`` used to perform
    is folded into ``ab_macro_from_G`` (same cell, same G_buffer value, no
    cross-cell dependency), and the standalone swap kernel is skipped in pure
    flow. Saves one full-grid launch on the host-bound ax AB step (measured
    1.138x on 512x128 CUDA). Population state (G_comp/G_buffer) is bit-identical
    to the separate swap; the f64 rho/v readout can shift <=1 ulp via
    fp-contraction (R34 class), verified not to amplify over 600 steps.
    Set ``LBM_AX_SWAP_FOLD=0`` (or any non-"1" value) to restore the pre-change
    two-kernel path. CPU backend: the flag only removes a launch, arithmetic
    order unchanged.
Callers:
    src/LBM/LBM_ax/_flow.py::ab_macro_from_G and
    src/LBM/LBM_ax/_evolution.py (swap_flow_and_scalar_G / _step_ab), via ti.static.
"""

import os

_ENV_KEY = "LBM_AX_SWAP_FOLD"

# DEFAULT ON (was opt-in "0"): unset -> "1" -> fold enabled. Literal "1" still
# enables, "0" is the documented opt-out back to the pre-change two-kernel path
# (R85). One-character flip of the default keeps the "only literal '1' enables"
# contract intact, so every existing explicit "0"/"1" A/B arm is unchanged.
AX_SWAP_FOLD = os.environ.get(_ENV_KEY, "1").strip() == "1"
