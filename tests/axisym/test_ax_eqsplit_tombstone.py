"""``flowProperties.eqSplit`` loader contract -- the tombstone, flipped.

History (```` B4/C): on the
pressure arm was deleted and this file became a tombstone that asserted the key
raises.  On the arm was re-implemented with ONE carrier book
(``_flow.py::_mom_rho`` / ``_mom_divisor``, the Guo 2002 source shape and a
``rho0``-scaled mass injection), so per R86 the same file now asserts the LIVE
contract instead of deleting the legs:

* the two arms are accepted and ``eqSplit: density`` writes nothing (the
  bit-identical default arm, R69);
* every illegal combination still fails LOUDLY and names the key + legal values
  (R16): bad spelling, stray ``eqRefDensity``, non-ax solver, MRT collision, AA
  streaming, and the forbidden global pyrolysis projection.

The physical derivations and the measured readings live in
````; the moment
identities of the two arms live in ``tests/axisym/test_ax_pressure_format.py``.
The file name is kept (dated audit documents link to it) but it is no longer a
tombstone.
"""
import logging

import pytest

from LBM.config._config_loader import _derive_pressure_carrier, _load_eq_split
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

LOG = logging.getLogger("test_eqsplit_contract")


def _ax():
    return LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0, dt=1.0, isPoro=False)


# ───────────────────────── 接受腿：两臂都活 ─────────────────────────
def test_the_pressure_arm_is_accepted_and_defers_the_carrier():
    """Flipped (R86): the carrier is no longer defaulted to 1.0.

    The pressure arm's zeroth moment is the ABSOLUTE lattice pressure
    ``Theta = p/cs^2``, so its momentum carrier can only be ``n = Theta_abs``
    (report 8.19 19)(f): with ``n = 1`` the momentum book reads
    ``0.5*at_static*Theta/n`` (1603 against a physical 6.3e-3) and the run clamps.
    The loader therefore leaves ``n`` UNSET and the gas state resolves it; a
    pressure arm without a gas state has to fail loudly instead of silently
    running the bad book.
    """
    s = _ax()
    assert s._p_eq_split_pressure is False and s._p_eq_rho0 == 1.0
    _load_eq_split({"eqSplit": "pressure"}, s, LOG)
    assert s._p_eq_split_pressure is True
    assert s._p_eq_rho0 is None          # deferred to the gas state
    with pytest.raises(ValueError, match=r"gasState"):
        _derive_pressure_carrier(s, LOG)


def test_the_pressure_arm_derives_the_carrier_from_the_gas_state():
    """n = R T_ref/(cs^2 u_ref^2) = Theta_abs(T_ref); 1 atm at 879 K -> 4.893982e6."""
    s = LBM2DAxialSolver(Lx=3.0, Ly=4.0, nz=4, dx=1.0e-3, dt=2.5e-3, isPoro=False)
    s.set_gas_state(101325.0, 296.9443, 879.0)
    _load_eq_split({"eqSplit": "pressure"}, s, LOG)
    _derive_pressure_carrier(s, LOG)
    u_ref = 1.0e-3 / 2.5e-3
    expected = 296.9443 * 879.0 / ((1.0 / 3.0) * u_ref ** 2)
    assert s._p_eq_rho0 == pytest.approx(expected, rel=1e-12)
    # magnitude band only: the H1 fixture hardcodes RHO_PHYS = 0.3882 (rounded),
    # so its THETA_ABS = 4.8939818e6 differs from this exact value by 6e-6.
    assert 4.89e6 < s._p_eq_rho0 < 4.90e6


def test_the_pressure_arm_honours_eqRefDensity():
    s = _ax()
    _load_eq_split({"eqSplit": "pressure", "eqRefDensity": 519.0}, s, LOG)
    assert s._p_eq_split_pressure is True
    assert s._p_eq_rho0 == 519.0


def test_the_density_spelling_is_a_no_op_on_the_default_arm():
    s = _ax()
    _load_eq_split({"eqSplit": "density"}, s, LOG)
    assert s._p_eq_split_pressure is False
    assert s._p_eq_rho0 == 1.0


def test_absence_of_the_keys_is_a_no_op():
    # The one live path for every archived leg: the keys are simply absent.
    _load_eq_split({}, None, LOG)
    _load_eq_split({"gasState": {"P0": 101325.0}}, None, LOG)


# ───────────────────────── 响亮失败腿（R16） ─────────────────────────
def test_an_unknown_arm_names_the_two_legal_values():
    with pytest.raises(ValueError, match=r"'density'.*'pressure'"):
        _load_eq_split({"eqSplit": "moments"}, _ax(), LOG)


def test_a_non_string_arm_raises():
    with pytest.raises(ValueError, match="must be a string"):
        _load_eq_split({"eqSplit": 1}, _ax(), LOG)


def test_a_stray_reference_density_raises_naming_the_arm():
    # On the density arm the carrier IS the local rho; the value would be
    # silently ignored -> R16 loud failure, not a warning.
    with pytest.raises(ValueError, match=r"eqRefDensity.*eqSplit"):
        _load_eq_split({"eqRefDensity": 1.0}, _ax(), LOG)


def test_a_non_ax_solver_raises_naming_the_knob():
    with pytest.raises(ValueError, match=r"LBM_ax knob"):
        _load_eq_split({"eqSplit": "pressure"}, None, LOG)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1e13])
def test_a_bad_reference_density_raises(bad):
    with pytest.raises(ValueError, match="finite positive"):
        _load_eq_split({"eqSplit": "pressure", "eqRefDensity": bad}, _ax(), LOG)


def test_the_pressure_arm_rejects_mrt_collision():
    # The MRT force source is a closed form in MOMENT space built on the local
    # rho (_mrt_source_moments); arming the split under it repeats the 10-23 bug.
    s = _ax()
    s.collision_model = COLLISION_MODEL.MRT
    with pytest.raises(ValueError, match=r"collision: bgk"):
        _load_eq_split({"eqSplit": "pressure"}, s, LOG)


def test_the_pressure_arm_rejects_aa_streaming():
    s = _ax()
    s.streaming_model = STREAMING_MODEL.AA
    with pytest.raises(ValueError, match=r"streaming: ab"):
        _load_eq_split({"eqSplit": "pressure"}, s, LOG)


def test_the_pressure_arm_rejects_the_global_pyro_projection():
    # User ruling: no global elliptic / iterative solve on this arm.
    s = _ax()
    s._pyro_projection = True
    with pytest.raises(ValueError, match=r"pyroVolumeProjection|global"):
        _load_eq_split({"eqSplit": "pressure"}, s, LOG)
