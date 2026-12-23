"""Hash solver fields after a few steps; called by parity_mirror_bitwise_ab.py.

Role:
    Emit one deterministic SHA-256 for a named streaming case on whatever
    source tree is selected through PYTHONPATH.  Used for the tree-to-tree
    A/B of the default-ON even-step / parity host mirror (5c5678bdc, ef7965ebd).

Callers:
    scripts/experiments/parity_mirror_bitwise_ab.py
"""
import hashlib
import sys

import numpy as np
import taichi as ti

CASES = ("2d-aa", "2d-slbm", "3d-aa", "ax-ab", "ax-aa", "ax-slbm")


def digest(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def run_2d(streaming: str) -> str:
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import STREAMING_MODEL
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    mode = {"aa": STREAMING_MODEL.AA, "slbm": STREAMING_MODEL.SLBM}[streaming]
    s = LBM2DSolver(48, 24, 1.0, 1.0, streaming_model=mode)
    s.set_BC(0, "inlet"); s.set_BC(1, "outlet")
    s.set_BC(2, "wall"); s.set_BC(3, "wall")
    s.set_v_BC_value(0, [0.01, 0.0, 0.0])
    s.set_v_BC_value(2, [0.0, 0.0, 0.0]); s.set_v_BC_value(3, [0.0, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0); s.set_rho_BC_value(1, 1.0)
    s.init_simulation()
    for _ in range(6):
        s.step()
    ti.sync()
    arrays = []
    if streaming == "aa":
        arrays.extend(s.f_comp[q].to_numpy() for q in range(9))
    arrays += [s.rho.to_numpy(), np.asarray(s.v.to_numpy(), dtype=np.float32)]
    return digest(arrays)


def run_3d() -> str:
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import STREAMING_MODEL
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    s = LBM3DSolver(8, 8, 8, 1.0, 1.0, streaming_model=STREAMING_MODEL.AA)
    for face, name in enumerate(["inlet", "outlet", "wall", "wall", "wall", "wall"]):
        s.set_BC(face, name)
    s.set_v_BC_value(0, [0.01, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0); s.set_rho_BC_value(1, 1.0)
    s.init_simulation()
    for _ in range(4):
        s.step()
    ti.sync()
    arrays = [s.f_comp[q].to_numpy() for q in range(19)]
    arrays += [s.rho.to_numpy(), np.asarray(s.v.to_numpy(), dtype=np.float32)]
    return digest(arrays)


def run_ax(streaming: str) -> str:
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    mode = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA,
            "slbm": STREAMING_MODEL.SLBM}[streaming]
    s = LBM2DAxialSolver(Lx=7.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                         streaming_model=mode, collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 0.25
    s.ext_f[None] = ti.Vector([0.0, 2.0e-6, 0.0])
    s.rho.fill(1.0); s.v_raw.fill(0.0); s.v.fill(0.0)
    s.flow.init_flow_strict()
    if hasattr(s, "set_time_lattice"):
        s.set_time_lattice(1.0)
    else:
        s.t[None] = 1.0
    for _ in range(3):
        s.step()
    ti.sync()
    arrays = [np.ascontiguousarray(getattr(s, n).to_numpy(), dtype=np.float64)
              for n in ("rho", "v")]
    if hasattr(s, "G_comp"):
        arrays.append(np.ascontiguousarray(s.G_comp.to_numpy(), dtype=np.float64))
    return digest(arrays)


def main() -> int:
    case = sys.argv[1]
    if case not in CASES:
        raise SystemExit(f"unknown case {case}; pick one of {CASES}")
    if case.startswith("2d-"):
        out = run_2d(case[3:])
    elif case == "3d-aa":
        out = run_3d()
    else:
        out = run_ax(case[3:])
    print(f"{case} {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
