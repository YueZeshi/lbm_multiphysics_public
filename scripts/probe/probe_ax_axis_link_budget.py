"""Per-link exchange budget for the ax scalar closure (post-zoo HEAD).

Ground-truth instrument, zero kernel intrusion: for a z-uniform,
source-free, no-flow TF column with ADIABATIC wall (no reseed anywhere),
the per-link net exchange telescopes out of cell inventories:

    dH_0 = E_1                      (axis: single radial link)
    dH_i = E_i - E_{i+1}            (interior)
    E_{nr-1} = dH_{nr-1}            (adiabatic wall: no link nr)

with H_i = sum_q sum_z g_comp[q] read at step boundaries (f64 sums).
The booked target is the right cell's F_des:

    F_des(i) = -d_lu*(i*dx)*(S_i - S_{i-1}),  d_lu = (tau-1/2)/3

from the PRE-step buffer macros (S = sum(H)/r), matching what the kernel
reads.  Claims under test:
  * stale probe note : axis faces deliver 1e-4..1e-2 of target
    -> live booking defect on the (0,1) link;
  * fresh algebra: every link, (0,1) included, realizes F_des exactly
    while the funds clamps are slack -> the note is stale.
"""
import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 16, 4
D_LU = 0.10
STEPS = 60


def build():
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    s.set_TF_BC(0, BC.zeroGradient)
    s.set_TF_BC(1, BC.zeroGradient)          # adiabatic wall -> no reseed
    s.set_TF_BC(2, BC.periodic)
    s.set_TF_BC(3, BC.periodic)
    s.set_fluid_thermal_diff(D_LU)           # dx=dt=1 -> d_lu = D_LU
    s.solid.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_initial_temperature(200.0)
    return s


def read_inv(s):
    tot = np.zeros(NR, dtype=np.float64)
    for q in range(5):
        tot += s.TF_g_comp[q].to_numpy().astype(np.float64).sum(axis=1)
    return tot


def read_macro(s):
    S = np.zeros(NR, dtype=np.float64)
    for q in range(5):
        S += s.TF_g_comp[q].to_numpy().astype(np.float64).sum(axis=1)
    r = s.r_field.to_numpy().astype(np.float64)
    return S / r


def main():
    ti.init(arch=ti.cpu)
    s = build()
    r = s.r_field.to_numpy().astype(np.float64)
    # smooth cold-start + hot blob at mid radius (mild gradients)
    blob = 200.0 + 120.0 * np.exp(-0.5 * ((r - 7.5) / 2.5) ** 2)
    prof = np.repeat(blob[:, None], NZ, axis=1).astype(np.float32)
    s.TF_S.from_numpy(prof)
    s.init_simulation()                      # seeds g_comp = r*w5*S

    inv_prev = read_inv(s)
    inv0 = inv_prev.copy()
    tau = 3.0 * D_LU + 0.5
    d_lu = (tau - 0.5) / 3.0
    face = np.arange(1, NR, dtype=np.float64)      # r_face = i*dx, dx=1

    worst = np.zeros(NR)
    cum_meas = np.zeros(NR)
    cum_tgt = np.zeros(NR)
    for step in range(STEPS):
        S_prev = read_macro(s)
        s.step()
        inv = read_inv(s)
        dH = inv - inv_prev
        inv_prev = inv
        E = np.zeros(NR)
        E[1] = dH[0]                       # axis: dH_0 = E_1 (leftward pos.)
        for i in range(2, NR):
            E[i] = E[i - 1] + dH[i - 1]    # dH_{i-1} = E_i - E_{i-1}
        tgt = np.zeros(NR)
        tgt[1:] = d_lu * face * (S_prev[1:] - S_prev[:-1])  # E = -F_des
        dev = np.abs(E - tgt)
        worst = np.maximum(worst, dev)
        cum_meas[1:] += E[1:]
        cum_tgt[1:] += tgt[1:]
        if step < 3 or step == STEPS - 1:
            print(f"step {step:3d} | E1 {E[1]:+.6e} vs {tgt[1]:+.6e} | "
                  f"E8 {E[8]:+.6e} vs {tgt[8]:+.6e} | "
                  f"closure {(dH.sum() / max(np.abs(dH).max(), 1e-30)):+.1e}")

    scale = np.abs(cum_tgt[1:]).max()
    print(f"\nd_lu={D_LU} nr={NR} steps={STEPS}  (per-step |E-tgt| worst)")
    print("link      axis-link scale        cumulative meas     cumulative tgt")
    for i in range(1, NR):
        tag = " <- (0,1)" if i == 1 else ""
        print(f"({i-1:2d},{i:2d}) {worst[i]:.3e}  {worst[i]/scale:9.2e}  "
              f"{cum_meas[i]:+.6e}  {cum_tgt[i]:+.6e}{tag}")
    print("\nring-mass drift:", float(inv.sum() / inv0.sum() - 1.0))
    print("closure check: sum(dH) max =", float(np.abs(inv - inv0).max()))


if __name__ == "__main__":
    main()
