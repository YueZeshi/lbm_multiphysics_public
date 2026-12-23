"""jet_bed_cost.py -- cost of the 1 mm-jet / 15 mm-tube packed-bed case.

The geometry as specified
-------------------------
    tube radius          15 mm      nozzle radius      1 mm
    z: 0 -> 300 mm   transport
       300 -> 330 mm  quartz fibre   30 mm
       330 -> 335 mm  biomass         5 mm
       335 -> 365 mm  quartz fibre   30 mm
       365 -> 665 mm  transport     300 mm
    total 665 mm, DX 0.25 mm requested, flow + porous only

Why this is not just a "how many cells" question
------------------------------------------------
The timestep is set by the FASTEST velocity in the domain and the run length by
the SLOWEST residence time.  With an area ratio of (15/1)^2 = 225, those differ
by two orders of magnitude, so the cost carries a factor the cell count alone
does not show.  This script makes that factor explicit.

Throughput anchor
-----------------
Measured on this machine this session: the ax Park 879 K leg ran nr=33 x nz=600
= 19 800 cells at 172.6 steps/s, i.e. **3.42e6 cell-steps/s** (independently
reported as 3.417 "MLUPS" once the runner's known nx*ny*nz inflation is
corrected).  Every cost below scales that number.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse

#: measured on this machine, this session (see module docstring)
CELL_STEPS_PER_S = 3.42e6


def cells(Lr: float, Lz: float, dx: float) -> tuple[int, int, int]:
    nr = int(Lr / dx) + 1
    nz = round(Lz / dx)
    return nr, nz, nr * nz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tube-mm", type=float, default=15.0)
    ap.add_argument("--nozzle-mm", type=float, default=1.0)
    ap.add_argument("--length-mm", type=float, default=665.0)
    ap.add_argument("--q-nlmin", type=float, default=5.0,
                    help="carrier-gas flow rate [NL/min] at the nozzle")
    ap.add_argument("--cfl", type=float, default=0.05,
                    help="target u*DT/DX at the FASTEST velocity")
    args = ap.parse_args()

    R = args.tube_mm * 1e-3
    r_n = args.nozzle_mm * 1e-3
    L = args.length_mm * 1e-3
    Q = args.q_nlmin * 1e-3 / 60.0                      # m^3/s

    a_noz = 3.141592653589793 * r_n**2
    a_tube = 3.141592653589793 * R**2
    u_jet = Q / a_noz
    u_tube = Q / a_tube
    area_ratio = a_tube / a_noz

    print(f"geometry : tube R={args.tube_mm} mm, nozzle r={args.nozzle_mm} mm,"
          f" L={args.length_mm} mm")
    print(f"flow     : {args.q_nlmin} NL/min = {Q:.4e} m^3/s")
    print(f"  area ratio (tube/nozzle) = {area_ratio:.1f}")
    print(f"  u_jet  (in the nozzle)   = {u_jet:8.2f} m/s")
    print(f"  u_tube (after expansion) = {u_tube:8.4f} m/s   "
          f"=> {u_jet / u_tube:.0f}x slower")
    print(f"  residence time L/u_tube  = {L / u_tube:8.2f} s")
    print()

    hdr = (f"{'DX[mm]':>7} {'nr':>5} {'nz':>6} {'cells':>9} {'DT[s]':>11} "
           f"{'steps':>12} {'wall':>12}")
    print(hdr)
    print("-" * len(hdr))
    for dx in (1e-3, 5e-4, 2.5e-4, 1.25e-4, 1e-4):
        nr, nz, n = cells(R, L, dx)
        dt = args.cfl * dx / u_jet
        # steps to flush the domain once, at the SLOW velocity
        steps = (L / u_tube) / dt
        wall = steps * n / CELL_STEPS_PER_S
        print(f"{dx*1e3:7.3f} {nr:5d} {nz:6d} {n:9d} {dt:11.4e} "
              f"{steps:12.0f} {wall/3600:10.2f} h")

    print()
    print("THE PROBLEM, in one line:")
    print(f"  DT is set by u_jet = {u_jet:.1f} m/s, the run length by")
    print(f"  u_tube = {u_tube:.4f} m/s, and they differ by {u_jet/u_tube:.0f}x.")
    print(f"  The cell count alone would say '{cells(R, L, 2.5e-4)[2]} cells, fine';")
    print("  the stiffness is what makes it unaffordable.")
    print()
    print("ROUTES THAT ACTUALLY CHANGE THE COST (each is a modelling decision):")
    print("  1. do not resolve the jet: distributed inlet over the full face at")
    print("     the mass-flow-equivalent velocity.  Removes the stiffness; gives")
    print("     up the jet structure entirely.")
    print("  2. split the problem: resolve the expansion at fine DX in a SHORT")
    print("     domain (20-40 mm), then impose its developed velocity on the")
    print("     full-length bed at coarse DX.  Standard two-scale route.")
    print("  3. ask whether 665 mm is needed: the two 300 mm transport sections")
    print("     are 90 % of the length.  If the case is about the BED, they can")
    print("     be shortened; if it is about the JET, the bed is not needed.")
    print("  4. drop the nozzle radius, i.e. change the rig.  The 1 mm bore is")
    print("     what sets u_jet, and u_jet is what sets DT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
