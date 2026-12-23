"""Gate: the conservative face-flux operator keeps `sum(C*T)` across a capacity step.

AGENTS L23 / audit 5.45: the D3Q7 temperature form relaxes each cell with its own
`D_i = k_i/(cp*rhos)_i`, so on a capacity step heat runs uphill at equal temperature and
`sum(cp*rhos*T)` drifts with zero sources (measured: -4.00 J over 400 steps on a 10x step,
mirrored +4.00 J when the low-capacity half is swapped).  `SolidFvConduction` stores one
flux per face, so the watts one cell hands over are exactly the watts the other receives.
These legs are the operator-level P1/P2 evidence for the wiring in audit 5.53:

* a 10x capacity step with zero-gradient boundaries must conserve `sum(C*T)` (the exact
  situation that drifts by whole joules in the LBM form) while the profile still moves;
* a linear profile between two Dirichlet ends must be a fixed point, with one flux value
  on every interior face (harmonic face conductivity + boundary bookkeeping);
* `prepare()` floors only the cells below `floor_factor*max(C)` and leaves the others alone.
"""

import numpy as np
import pytest
import taichi as ti

from tests.harness import add_path

add_path("src")
from LBM.LBM3D._solid_fv import BC_FIXED_VALUE, SolidFvConduction  # noqa: E402

DX = 1.0e-3
DT = 2.5e-3
N = 12
K_SOLID = 0.2
CAP_HOT = 1.0e6
CAP_COLD = 1.0e5


@pytest.fixture(scope="module", autouse=True)
def _runtime():
    ti.init(arch=ti.cpu)
    yield


def _operator(temp, cap, k=K_SOLID, floor=3.0e-3):
    fv = SolidFvConduction(N, N, N, DX, DT, floor_factor=floor)
    fv.load(temp, cap, np.full((N, N, N), k))
    fv.prepare()
    return fv


def _energy(fv, cap, dx=DX):
    return float((cap * fv.temperature()).sum()) * dx ** 3


def test_a_capacity_step_conserves_enthalpy_with_zero_gradient_ends():
    cap = np.full((N, N, N), CAP_HOT)
    cap[:, :, : N // 2] = CAP_COLD          # cold half holds 10x less heat per kelvin
    temp = np.full((N, N, N), 400.0)
    temp[:, :, N // 2 :] = 600.0            # hot side is also the high-capacity side
    fv = _operator(temp, cap)
    e0 = _energy(fv, cap)
    for _ in range(400):
        fv.step()
    t1 = fv.temperature()
    drift = abs(_energy(fv, cap) - e0) / abs(e0)
    print(f"capacity step: E0={e0:.6e} J drift={drift:.3e} max|dT|={np.abs(t1 - temp).max():.3f} K")
    assert drift < 1.0e-6, f"operator lost {drift:.3e} of the enthalpy on a capacity step"
    assert np.abs(t1 - temp).max() > 1.0, "the field did not move -- the leg has no teeth"
    # the interface must not run uphill: cells at equal temperature do not heat the cold side
    assert t1[:, :, N // 2 - 1].mean() < t1[:, :, N // 2].mean()


def test_a_linear_profile_between_dirichlet_ends_is_a_fixed_point():
    temp = np.empty((N, N, N))
    for i in range(N):
        temp[:, :, i] = 300.0 + 25.0 * i
    cap = np.full((N, N, N), CAP_HOT)
    fv = _operator(temp, cap)
    fv.set_bc(4, BC_FIXED_VALUE, 300.0 - 25.0)   # the ghost value that makes i=0 sit on 300 K
    fv.set_bc(5, BC_FIXED_VALUE, 300.0 + 25.0 * N)
    for _ in range(50):
        fv.step()
    moved = float(np.abs(fv.temperature() - temp).max())
    flux = fv.flux[2].to_numpy()[:, :, : N - 1]
    spread = float(flux.max() - flux.min())
    print(f"linear fixed point: max|dT|={moved:.3e} K flux={flux.mean():.6e} W spread={spread:.3e}")
    assert moved < 5.0e-3, f"a linear profile is not a fixed point (moved {moved:.3e} K)"
    assert spread < abs(float(flux.mean())) * 1.0e-4, "interior faces carry different flux"


def test_the_floor_only_raises_the_cells_below_it():
    cap = np.full((N, N, N), CAP_HOT)
    cap[0, 0, 0] = 1.0
    cap[1, 1, 1] = 2000.0
    fv = _operator(np.full((N, N, N), 305.0), cap)
    floored = fv.cap.to_numpy()
    floor = 3.0e-3 * CAP_HOT
    assert fv.c_max[None] == pytest.approx(CAP_HOT, rel=1e-12)
    assert floored[0, 0, 0] == pytest.approx(floor, rel=1e-6)
    assert floored[1, 1, 1] == pytest.approx(floor, rel=1e-6)
    assert floored[5, 5, 5] == pytest.approx(CAP_HOT, rel=1e-6)
    print(f"floor={floor:.3e} raised(0,0,0)={floored[0, 0, 0]:.3e} untouched(5,5,5)={floored[5, 5, 5]:.3e}")
