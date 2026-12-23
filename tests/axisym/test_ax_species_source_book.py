"""ax species/rho source-book gate.

With ``flowProperties.gasState.sourceDensity: local`` the flow injector divides a
physical gas-mass source by ``rho_phys`` (kg/m3), while the species book used to
divide by ``lambda = rho_phys/rho_lat``.  The two books therefore disagreed by one
factor of ``rho_lat`` and the global species/mass ledger did not close.

``gasState.speciesSourceBook: flow`` makes the species divisor exactly the flow
divisor.  Legacy stays the default (bitwise unchanged), and the fixed/reference
arms already agreed, so they must not move.
"""
import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402

from LBM.LBM_ax._chemical import _ax_mass_lam  # noqa: E402

RHO_LAT = 0.8
RHO_PHYS = 1.0
RHO_REF = 1.2


@ti.data_oriented
class _FakeLBM:
    def __init__(self, fixed=False, ref=False, flow_book=False):
        self._gas_p0 = 1.0
        self._p_source_density_fixed = fixed
        self._p_source_density_ref = ref
        self._p_species_source_book_flow = flow_book
        self._p_rho_g_ref = RHO_REF
        self.rho = ti.field(float, shape=(1, 1))
        self.rho[0, 0] = RHO_LAT

    @ti.func
    def _rho_phys(self, i, j):
        return RHO_PHYS


@ti.kernel
def _lam(lbm: ti.template(), out: ti.template()):
    out[0] = _ax_mass_lam(lbm, 0, 0)


def _evaluate(**kw):
    # Taichi is initialised by the session fixture in tests/conftest.py.
    out = ti.field(float, shape=(1,))
    _lam(_FakeLBM(**kw), out)
    return float(out[0])


def test_local_flow_book_uses_the_same_divisor_as_the_flow_injector():
    """flow book divisor == rho_phys, legacy == rho_phys/rho_lat."""
    legacy = _evaluate()
    flow = _evaluate(flow_book=True)
    assert legacy == pytest.approx(RHO_PHYS / RHO_LAT, rel=1e-6)
    assert flow == pytest.approx(RHO_PHYS, rel=1e-6)
    # The flow injector's local arm is drho_phys / rho_phys, so closing the
    # species book requires lam == rho_phys, not rho_phys / rho_lat.
    assert flow != legacy


def test_fixed_and_reference_arms_are_unaffected_by_the_book():
    """Legacy and flow agree when sourceDensity is not local."""
    assert _evaluate(fixed=True) == pytest.approx(RHO_REF, rel=1e-6)
    assert _evaluate(fixed=True, flow_book=True) == pytest.approx(RHO_REF, rel=1e-6)
    assert _evaluate(ref=True) == pytest.approx(RHO_PHYS / RHO_LAT, rel=1e-6)
    assert _evaluate(ref=True, flow_book=True) == pytest.approx(RHO_PHYS / RHO_LAT, rel=1e-6)
