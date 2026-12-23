"""Gates for two audit findings on the heat paths (2026-11-15 逐物理量审计).

1. ``analytic_exchange_heat`` divided two ~1 numbers when ``a`` was small: in f32
   ``(1-exp(-a))/a`` reads 0.954 at a=1e-6 (4.6 % low), 0.596 at 1e-7 (40 % low)
   and exactly 0 at 1e-8 — the gas-solid exchange was silently switched off.  The
   kernel now uses ``1 - a/2 + a²/6`` below a=1e-3 (truncation ~a³/24 = 4e-11) and
   keeps the closed form above it, so the park6 legs (a≈2.9) stay bit-identical.
2. ``set_solid_density`` never seeded ``rhos_ref``, so ``thermalDiff: derived`` on a
   non-porous solid divided by ``tol`` (1e-8) — alpha_s ~1e7 m²/s, omega -> 0, i.e.
   solid conduction frozen with every finiteness check green.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import analytic_exchange_heat

pytestmark = [pytest.mark.flow, pytest.mark.regression]


def _exchange(a_target: float, dT: float = 100.0) -> float:
    """Run the kernel for one cell with c_f chosen so that a == a_target."""
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    out = ti.field(float, shape=())
    cf = ti.field(float, shape=())
    cs = ti.field(float, shape=())
    # a = dt*h_sav*(1/c_f + 1/c_s); take c_s huge so 1/c_s is negligible.
    cf[None] = 1.0
    cs[None] = 1.0e30
    dt = 1.0
    h_sav = a_target  # a = 1*a*(1/1 + ~0)

    @ti.kernel
    def probe() -> float:
        return analytic_exchange_heat(dT, h_sav, dt, cf[None], cs[None])

    out[None] = probe()
    return float(out[None])


@pytest.mark.parametrize("a", [1e-8, 1e-7, 1e-6, 1e-5])
def test_small_a_keeps_the_explicit_limit(a):
    """q/(dT*h*dt) must be 1 (to 1e-3) as a -> 0, not 0.596 / 0.0."""
    q = _exchange(a)
    ratio = q / (100.0 * a * 1.0)
    assert ratio == pytest.approx(1.0, abs=1e-3), (
        f"a={a:g}: q/(dT*h*dt)={ratio:.6f}; f32 cancellation in "
        f"(1-exp(-a))/a would give {0.0 if a <= 1e-8 else float(np.float32(1 - np.exp(np.float32(-a))) / np.float32(a)):.6f}"
    )


def test_large_a_still_uses_the_closed_form():
    """a=2.856 (park6): the archived closed-form value must not move."""
    a = 2.856
    q = _exchange(a)
    ratio = q / (100.0 * a * 1.0)
    closed = (1.0 - np.exp(-a)) / a
    assert ratio == pytest.approx(closed, rel=1e-5)
    # explicit-form sanity: q = dT*c_f*(1-exp(-a)) with c_f = 1
    assert q == pytest.approx(100.0 * (1.0 - np.exp(-a)), rel=1e-4)


def test_set_solid_density_seeds_rhos_ref():
    """A non-porous solid must hand ``solid_diff_coefficient`` a real density."""
    from LBM.LBM2D import LBM2DSolver

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    s = LBM2DSolver(X=8e-3, Y=8e-3, Z=1e-3, dx=1e-3, dt=1e-3, isThermal=True)
    s.init_simulation()
    mask = np.zeros((8, 8, 1), dtype=np.float32)
    mask[2:6, 2:6, 0] = 1.0
    s.set_solid_density(mask, rhos=2400.0)
    rhos_ref = s.rhos_ref.to_numpy()
    assert rhos_ref.max() == pytest.approx(2400.0, rel=1e-6), (
        "set_solid_density left rhos_ref unseeded; derived solid diffusivity would "
        "divide by tol and freeze solid conduction"
    )
