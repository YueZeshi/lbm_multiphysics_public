"""probe_bdy_dump.py — dump AA/AB boundary-slot values to isolate the NEE
half-step delay mechanism.

Poiseuille (x-periodic, y-wall, body force). After an even number of steps:
- AA: f_comp is the even-substep-end state (post-kernel even NEE applied)
- AB: f_comp is the step-end state (post-kernel NEE applied)

Dumps (per process, one mode):
  bq : f_comp[q][B]  (boundary cell B=(x,0) q-slots, 9 dirs)
  nlr: f_comp[LR[q]][N] (N=(x,1) LR-slots, 9 dirs)
  v/rho columns for reference.

Compare outputs across modes to see which boundary inputs differ.
"""
import argparse

import numpy as np
import taichi as ti


def main(mode: str):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64,
            log_level=ti.ERROR, offline_cache=False)
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, DX, DT = 40, 20, 2e-4, 5e-5
    NU, FX, STEPS = 3e-5, 1e-4, 600
    sm = STREAMING_MODEL.AB if mode == "ab" else STREAMING_MODEL.AA
    s = LBM2DSolver(NX * DX, NY * DX, 1, DX, DT, "probe_bdy_dump",
                    False, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall); s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    f = np.stack([s.f_comp[q].to_numpy() for q in range(9)])  # (9, nx, ny[, 1])
    if f.ndim == 4:
        f = f[..., 0]
    v = s.v.to_numpy()[..., 0, :]  # (nx, ny, 3)
    rho = s.rho.to_numpy()[..., 0]  # (nx, ny)
    # boundary cell B=(x,0): q-slots
    bq = f[:, :, 0]          # (9, nx) f_comp[q][x, 0]
    LR = [0, 3, 4, 1, 2, 7, 8, 5, 6]
    # inner neighbor N=(x,1): its q-INPUT distribution
    #   AA: odd substep reads own LR[q] slot → f[LR[q]][N]
    #   AB: step reads q-slot → f[q][N]
    nlr = np.stack([f[LR[q], :, 1] for q in range(9)])  # AA q-input (9, nx)
    nq = np.stack([f[q, :, 1] for q in range(9)])       # AB q-input (9, nx)
    np.savez(f"bdy_dump_{mode}.npz", bq=bq, nlr=nlr, nq=nq, v=v, rho=rho)
    # quick print: x=20 column
    x = 20
    print(f"[{mode}] rho[x,0]={rho[x,0]:.6f} rho[x,1]={rho[x,1]:.6f} "
          f"vx[x,1]={v[x,1,0]:.6f}")
    print(f"[{mode}] B q-slots  = {np.round(bq[:, x], 5)}")
    print(f"[{mode}] N q-in (AA:LR / AB:q) = {np.round((nlr if mode=='aa' else nq)[:, x], 5)}")
    # wall momentum injection: B momentum density Σ_q f_comp[q][B]·e_q[x] and
    # the shear-carrying diagonal pair (q=5,6 vs 7,8 asymmetry)
    e = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                  [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
    mom_x = np.einsum('qx,q->x', bq, e[:, 0])
    mom_y = np.einsum('qx,q->x', bq, e[:, 1])
    print(f"[{mode}] B mom_x[x={x}]={mom_x[x]:.8f} mom_y={mom_y[x]:.8f}")
    shear = (bq[5, x] + bq[8, x]) - (bq[6, x] + bq[7, x])
    print(f"[{mode}] B shear diag asym (q5+8 − q6+7) = {shear:.8f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ab", "aa"], required=True)
    a = ap.parse_args()
    main(a.mode)
