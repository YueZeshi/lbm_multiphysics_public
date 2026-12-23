r"""Probe: is the ax scalar radial residual an OPERATOR error or a
CONSERVATION error?

``ax_ts_radial_operator_oracle.py`` reports RMS/amp = 0.0120 (vs the cylindrical
FV reference) at the production diffusivity, and the LBM profile sits a UNIFORM
+0.5 % above the reference while the r-weighted inventory drift is +5.89e-3 --
the same number.  If the whole residual is the drift, the operator is fine and
the bug is a conservation leak; if the shape is off after removing the drift,
the operator itself is wrong.

Three measurements, all on the same run as the oracle:
  1. inventory drift in the cylindrical measure (r) and the spherical (r^2)
  2. RMS vs the cylindrical reference, raw and drift-removed
  3. the implied diffusivity ratio: fit the LBM decay rate against the
     cylindrical one -- a pure conservation leak leaves this at 1.000, an
     operator error moves it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import taichi as ti

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ax_ts_effective_diffusivity_probe import build  # noqa: E402
from ax_ts_radial_operator_oracle import (  # noqa: E402
    DT,
    DX,
    J0_ROOT,
    NR,
    NZ,
    fv_reference,
    j0,
)


def main() -> int:
    ti.init(arch=ti.cpu)
    d_lu = 2.168e-7 * DT / DX**2
    fo = 0.12
    s, _ = build(NR, NZ, DX, DT, d_lu)
    nr, nz = s.nr, s.nz
    R = nr * DX
    rc = (np.arange(nr) + 0.5) * DX
    alpha = d_lu * DX * DX / DT
    t_end = fo * R * R / alpha
    n_steps = int(round(t_end / DT))
    init = 0.1 + 0.05 * j0(J0_ROOT * rc / R)
    grid = np.tile(init[:, None], (1, nz)).astype(np.float32)
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(grid)
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(grid)
    s.init_simulation()

    # inventory of the initial state in both measures
    inv0_r = float(np.dot(rc, init))
    inv0_r2 = float(np.dot(rc**2, init))

    snaps = {}
    for step in range(1, n_steps + 1):
        s.step()
        if step in (n_steps // 4, n_steps // 2, n_steps):
            snaps[step] = s.TS_S.to_numpy().mean(axis=1).astype(np.float64)

    ref = fv_reference(1, nr, DX, alpha, t_end, init)
    ref_sph = fv_reference(2, nr, DX, alpha, t_end, init)

    print(f"config: D_lu={d_lu:.4e} alpha={alpha:.4e} nr={nr} R={R*1e3:.2f}mm "
          f"Fo={fo} steps={n_steps}")
    print()
    for step in sorted(snaps):
        prof = snaps[step]
        t_now = step * DT
        ref_t = fv_reference(1, nr, DX, alpha, t_now, init)
        # 1. inventory drift, both measures
        d_r = float(np.dot(rc, prof) / inv0_r - 1.0)
        d_r2 = float(np.dot(rc**2, prof) / inv0_r2 - 1.0)
        # 2. RMS raw vs drift-removed
        rms_raw = float(np.sqrt(np.mean((prof - ref_t) ** 2)) / 0.05)
        prof_fix = prof / (1.0 + d_r)
        rms_fix = float(np.sqrt(np.mean((prof_fix - ref_t) ** 2)) / 0.05)
        # also against the spherical reference for context
        ref_sph_t = fv_reference(2, nr, DX, alpha, t_now, init)
        rms_sph = float(np.sqrt(np.mean((prof - ref_sph_t) ** 2)) / 0.05)
        # 3. centre-surface drop vs the cylindrical reference (shape metric,
        #    inventory-neutral)
        drop = float(prof[0] - prof[-1])
        drop_ref = float(ref_t[0] - ref_t[-1])
        print(f"step {step:6d}  t={t_now:7.2f}s")
        print(f"   inventory drift : cyl(r)  {d_r:+.3e}   sph(r^2) {d_r2:+.3e}")
        print(f"   RMS/amp vs 柱   : raw {rms_raw:.4f}   drift-removed {rms_fix:.4f}"
              f"   (vs 球 {rms_sph:.4f})")
        print(f"   drop(心-表)     : LBM {drop:.6f}  柱 {drop_ref:.6f}  "
              f"ratio {drop/drop_ref:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
