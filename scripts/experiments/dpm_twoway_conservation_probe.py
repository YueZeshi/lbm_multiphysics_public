"""Two-way coupling momentum-conservation probe (transient DPM).

Periodic box (dx=dt=1 LU so SI and LU coincide), no gravity: a particle
with +x slip velocity decelerates on the carrier fluid; the fluid must
gain EXACTLY the momentum the particle loses.

Measures the exchange ratio R = dM_fluid / (-dM_particle) per window.
R == 1 is the correct two-way behaviour; any other R quantifies the
coupling unit/conversion defect.

Usage:
    .venv/Scripts/python.exe scripts/experiments/dpm_twoway_conservation_probe.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402


def main():
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    from LBM.DPM import DPM2D
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    nx = ny = 40
    dx = dt = 1.0  # LU-native: SI and LU coincide
    s = LBM2DSolver(
        nx * dx, ny * dx, 1.0, dx, dt, name="dpm2way_probe",
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s._allocate_fields()
    s.init_python()

    dpm = DPM2D(s, max_particles=16)
    dpm.set_fluid_density(1.0)
    dpm.set_fluid_viscosity(0.01)
    dpm.set_gravity(0.0, 0.0)
    dpm.set_coupling(1)  # two-way
    s.dpm = dpm
    s._has_dpm = True  # compile-time force-term switch (flow reads momentum_src)
    # 3 particles, +x slip 0.05 LU; mass per unit depth = rho_p*pi*dp^2/4
    for x0, y0, dp, rp in ((20.0, 10.0, 0.5, 2.0),
                           (20.0, 20.0, 1.0, 2.0),
                           (20.0, 30.0, 2.0, 2.0)):
        dpm.inject_particles(
            np.array([[x0, y0]]), np.array([[0.05, 0.0]]),
            np.array([dp]), np.array([rp]))

    def particle_momentum():
        data = dpm.get_particle_data()
        m = data["density"] * np.pi * data["diameter"] ** 2 / 4.0  # per depth
        return float((data["velocity"][:, 0] * m).sum())

    def fluid_momentum():
        v = s.v.to_numpy()[:, :, 0, 0]
        return float(v.sum())  # rho = 1 LU

    mp0 = particle_momentum()
    mf0 = fluid_momentum()
    print(f"init: M_p={mp0:.6f}  M_f={mf0:.6f}  total={mp0+mf0:.6f}")

    records = []
    for k in range(1, 201):
        dpm.step()
        src_sum = float(dpm.momentum_src.to_numpy()[:, :, 0].sum())
        s.step()
        if k % 25 == 0:
            print(f"  k={k}: src_sum={src_sum:+.6f}")
        if k % 25 == 0:
            mp = particle_momentum()
            mf = fluid_momentum()
            records.append((k, mp, mf))
            print(f"k={k:4d}  M_p={mp:+.6f}  M_f={mf:+.6f}  "
                  f"total={mp+mf:.6f}")

    print("=== exchange ratio (fluid gain vs particle loss) ===")
    k0, mp_a, mf_a = records[0]
    for k, mp, mf in records[1:]:
        dmp = mp - mp_a
        dmf = mf - mf_a
        r = dmf / (-dmp) if abs(dmp) > 1e-12 else float("nan")
        print(f"steps {k0:>4d}->{k:<4d}: dM_p={dmp:+.5f}  dM_f={dmf:+.5f}  R={r:.4f}")
        k0, mp_a, mf_a = k, mp, mf


if __name__ == "__main__":
    main()
