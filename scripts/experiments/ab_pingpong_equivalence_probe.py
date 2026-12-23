"""ab_pingpong_equivalence_probe.py -- AB ping-pong equivalence probe (2D).

Role:
    Runs one AB arm on a periodic 2D box and dumps f_comp/rho/v, or compares two
    dumps bitwise. Used to prove that the opt-in ping-pong step
    (LBM_AB_PINGPONG=1) reproduces the copy-mode step when both arms run the same
    macro-sum kernel (see _ab_macro_sum_kernel / _ab_copy_back_kernel).
Callers:
    operator (scripts/experiments/ab_pingpong_equivalence_periodic_2026-12-06.json)

Usage:
    python scripts/experiments/ab_pingpong_equivalence_probe.py dump out.npz 20
    python scripts/experiments/ab_pingpong_equivalence_probe.py compare a.npz b.npz

The arm is selected by LBM_AB_PINGPONG (read at import, so set it per process).
"""

import sys

import numpy as np
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import BC_FLOW, STREAMING_MODEL

NX, NY = 40, 20
W9 = [4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4


def dump(out, steps):
    ti.init(arch=ti.cpu)
    s = LBM2DSolver(X=NX, Y=NY, streaming_model=STREAMING_MODEL.AB)
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.init_simulation()
    xx, yy = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    for q in range(9):
        arr = np.full((NX, NY), W9[q], dtype=np.float32)
        arr = arr * (1.0 + 0.05 * np.sin(2 * np.pi * xx / NX + 0.3 * q)
                     + 0.05 * np.cos(2 * np.pi * yy / NY + 0.7 * q))
        s.f_comp[q].from_numpy(arr.astype(np.float32))
    for _ in range(steps):
        s.step()
    # Ping-pong leaves f_comp stale by construction; normalise before dumping.
    s.flow.ab_normalize()
    data = {f"f{q}": np.asarray(s.f_comp[q].to_numpy(), dtype=np.float32) for q in range(9)}
    data["rho"] = np.asarray(s.rho.to_numpy(), dtype=np.float32)
    data["v"] = np.asarray(s.v.to_numpy(), dtype=np.float32)
    np.savez(out, **data)
    print(f"wrote {out}  pingpong_active={s.flow._ab_pingpong_active()}  steps={steps}")


def compare(a_path, b_path):
    a, b = np.load(a_path), np.load(b_path)
    bad = []
    for k in a.files:
        d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
        if not np.array_equal(a[k], b[k]):
            bad.append((k, float(d.max())))
    for k, d in bad:
        print(f"DIFF {k:4s} max|d|={d:.3e}")
    print(f"BITWISE_EQUAL={not bad}  fields={len(a.files)}")
    return 0 if not bad else 1


def main(argv):
    if len(argv) >= 2 and argv[0] == "dump":
        dump(argv[1], int(argv[2]) if len(argv) > 2 else 20)
        return 0
    if len(argv) == 3 and argv[0] == "compare":
        return compare(argv[1], argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
