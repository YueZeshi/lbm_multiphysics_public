"""lbm3d_porous_drag_channel_probe.py -- 3D porous drag: how many channels?

Question (CONTRIBUTING.md A23, re-opened): in LBM3D the porous drag is
injected TWICE on the AB path -- once as the collision-side Guo force
(``darcy_force``) and once as the implicit macro-recovery division in
``_ab_macro_flow_sparse``.  The two are not additive-safe: the division removes
exactly the F/2 contamination that ``sync_macro_from_f`` (NEE/REGULARIZED) also
removes, so for those two models the second channel is invisible, while for
NEBB / ES nothing removes it and the stationary velocity collapses to
``F / (beta * (1 + beta/2))``.

This probe measures the stationary bulk velocity on a fully periodic porous box
for every AB boundary model plus AA, against the single-channel Darcy closure
``u = F / beta`` with ``beta = eps * nu_lu * Kd``.

Pre-registration (written before the measurement):

  * pre-fix expectation: ab_nee ~= ab_reg ~= 1.00 x F/beta (the division is
    overwritten by sync_macro_from_f), ab_nebb ~= ab_es ~= 1/1.5 = 0.667 x,
    aa_nee ~= 0.667 x (AA has no sync; its division writes the stored v).
  * post-fix expectation: all five legs ~= 1.00 x.

The fixture uses ``beta = 1.0`` (Kd = beta / (eps * nu_lu) = 20.0) so the
double-count is a 33 % signal, not the 4.8 % that the shipped 3D amplitude gate
(``tests/flow/test_lbm3d_vv_ladder.py``, beta = 0.1, 5 % tolerance) hides.

One leg per process on purpose: ~9 Taichi solvers in one process crash on
kernel launch (CONTRIBUTING.md, IBM/scalar split notes).

ASCII-only console output (the repo runs a GBK console).

Usage::

    .venv/Scripts/python.exe scripts/experiments/lbm3d_porous_drag_channel_probe.py --leg ab_nebb
"""

from __future__ import annotations

import argparse
import hashlib
import sys

import numpy as np

NX, NY, NZ = 12, 8, 8
EPS = 0.5
NU_LU = 0.1
K_DARCY = 1.0 / (EPS * NU_LU)  # => beta = eps * nu_lu * Kd = 1.0
FX = 1.0e-4

LEGS = ("ab_nee", "ab_nebb", "ab_es", "ab_reg", "aa_nee")


def digest(*arrays: np.ndarray) -> str:
    """Stable cross-tree fingerprint of the state (hash the bits, not the repr)."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def run(leg: str, steps: int) -> tuple[np.ndarray, np.ndarray]:
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f32)

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, BC_MODEL, COLLISION_MODEL, STREAMING_MODEL

    leg_map = {
        "ab_nee": (STREAMING_MODEL.AB, BC_MODEL.NEE),
        "ab_nebb": (STREAMING_MODEL.AB, BC_MODEL.NEBB),
        "ab_es": (STREAMING_MODEL.AB, BC_MODEL.ES),
        "ab_reg": (STREAMING_MODEL.AB, BC_MODEL.REGULARIZED),
        "aa_nee": (STREAMING_MODEL.AA, BC_MODEL.NEE),
    }
    streaming, bc_model = leg_map[leg]

    s = LBM3DSolver(
        float(NX), float(NY), float(NZ), 1.0, 1.0, "poro_drag_probe",
        isThermal=False, isChemical=False, isPoro=True,
        streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
    )
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.boundary_condition_model = bc_model
    s.set_viscosity(NU_LU)

    # First argument = activation mask; the porosity itself is read from `solid`.
    mask = np.ones((NX, NY, NZ), dtype=np.float32)
    s.set_poro_Darcy(mask, K_DARCY)

    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(EPS)

    for _ in range(steps):
        s.step()

    return s.v.to_numpy(), s.rho.to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", choices=LEGS, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()

    beta = EPS * NU_LU * K_DARCY
    v, rho = run(a.leg, a.steps)

    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(rho)):
        print(f"LEG {a.leg}  NONFINITE  (NaN/Inf in v or rho)")
        return 1

    u = float(v[..., 0].mean())
    u_ana = FX / beta                      # single-channel Darcy closure
    u_doubled = FX / (beta * (1.0 + beta / 2.0))  # force + macro division

    print(f"LEG {a.leg}")
    print(f"  grid={NX}x{NY}x{NZ}  eps={EPS}  nu_lu={NU_LU}  Kd={K_DARCY}"
          f"  beta={beta:.6f}")
    print(f"  steps={a.steps}  u_mean={u:.6e}  |v|max={float(np.abs(v[..., 0]).max()):.6e}")
    print(f"  u_ana(single)={u_ana:.6e}  ratio_vs_single={u / u_ana:.6f}")
    print(f"  u_pred(doubled)={u_doubled:.6e}  ratio_vs_doubled={u / u_doubled:.6f}")
    print(f"  digest_v={digest(v)}  digest_rho={digest(rho)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
