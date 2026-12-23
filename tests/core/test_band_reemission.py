"""bandReemission gate: ``off`` deletes the band's own T^4 emission term.

The shipped solid radiation source is ``eps*sigma*(S/V)*(Tamb^4 - T^4)``: the band
re-emits its own T^4, so the net input collapses as the surface approaches
``Tambient``.  The key ``radiationProperties.bandReemission: off`` selects a
pure-absorption sensitivity arm ``eps*sigma*(S/V)*Tamb^4``; it is NOT the OF8
``heterogeneousP1`` closure.  OF8 keeps border emission through
``(as + borderAs*surfF)*(G - 4*sigma*Ts^4)`` and its dict ``E 0.0`` only zeroes the
gas-phase extra source ``Ru = aG - E``.  The default ``on`` must stay bitwise
unchanged, which is what the ``ti.static`` branch buys (the on arm is arithmetically
identical to the historical code, no term is added).

Evidence: docs/audit/radiation_emission_parity_of8_2026-12-16.md and
docs/design/radiation_of8_parity_migration_2026-12-16.md.
"""
import logging

import pytest

pytest.importorskip("taichi")

import taichi as ti  # noqa: E402

from LBM.app import _resolve_radiation_deposition  # noqa: E402
from LBM.common._shared_io import SharedIOMixin  # noqa: E402
from LBM.common._thermal_base import SIGMA, solid_radiation  # noqa: E402
from LBM.util.flag import RADIATION_MODEL  # noqa: E402

LOG = logging.getLogger("band_reemission_gate")
DX = 1.0e-3
T_AMB = 783.0
T_HOT = 700.0


def _band_cfg(**kw):
    cfg = {"deposition": "band", "bandThickness": 1.5e-3, "bandAbsorption": 180.0}
    cfg.update(kw)
    return cfg


def test_default_is_on_bool_and_case_are_normalised_and_junk_raises():
    """The key resolves to a string, keeps ``on`` by default, and fails loudly (R16)."""
    cfg = _band_cfg()
    _resolve_radiation_deposition(cfg, LOG)
    assert cfg["bandReemission"] == "on"

    for raw, want in (("OFF", "off"), ("on", "on"), (False, "off"), (True, "on"),
                      (" Off ", "off")):
        cfg = _band_cfg(bandReemission=raw)
        _resolve_radiation_deposition(cfg, LOG)
        assert cfg["bandReemission"] == want, raw

    with pytest.raises(ValueError, match="bandReemission"):
        _resolve_radiation_deposition(_band_cfg(bandReemission="yes"), LOG)


def test_the_key_is_band_only_and_the_setter_is_loud_without_a_solid_source():
    """A stray key on ``deposition: surface`` raises by name; ax has no such field."""
    with pytest.raises(ValueError, match="bandReemission"):
        _resolve_radiation_deposition({"bandReemission": "off"}, LOG)

    class _AxLike:
        TS = None

    with pytest.raises(NotImplementedError, match="LBM2D / LBM3D"):
        SharedIOMixin.set_radiation_reemission(_AxLike(), False)


class _FakeLBM:
    dx = DX


@ti.data_oriented
class _FakeSolid:
    """Just the attributes ``solid_radiation`` reads (no solver, no compile cost)."""

    def __init__(self, reemission, temperature):
        self.radiation_model = RADIATION_MODEL.SURFACE_UNIFORM
        self.band_reemission = reemission
        self.Tambient = ti.field(float, shape=())
        self.S = ti.field(float, shape=(2,))
        self.emissivity = ti.field(float, shape=(2,))
        self.radiation_surface = ti.field(float, shape=(2,))
        self.v_ref = 250.0
        self.v_scale = 2050.0
        self.LBM = _FakeLBM()
        self.Tambient[None] = T_AMB
        # radiation_surface stores S/V * dx, so 1.0 means S/V = 1/dx [1/m].
        for i in range(2):
            self.S[i] = (temperature - self.v_ref) / self.v_scale
            self.emissivity[i] = 1.0
            self.radiation_surface[i] = 1.0

    @ti.func
    def physical_value(self, s):
        return self.v_ref + self.v_scale * s


@ti.kernel
def _q(ts: ti.template(), out: ti.template()):  # pragma: no cover - traced
    for i in range(2):
        out[i] = solid_radiation(ts, i)


def _evaluate(reemission, temperature):
    # Taichi is initialised by the session fixture in tests/conftest.py.
    ts = _FakeSolid(reemission, temperature)
    out = ti.field(float, shape=(2,))
    _q(ts, out)
    return out.to_numpy()


def test_off_absorbs_tamb4_and_on_still_subtracts_the_particles_own_t4():
    """``off`` gives eps*sigma*(S/V)*Tamb^4; ``on`` reproduces the historical formula."""
    on = _evaluate(True, T_HOT)
    off = _evaluate(False, T_HOT)
    want_on = SIGMA * (T_AMB ** 4 - T_HOT ** 4) / DX
    want_off = SIGMA * T_AMB ** 4 / DX
    assert on[0] == pytest.approx(want_on, rel=1e-5), (on, want_on)
    assert off[0] == pytest.approx(want_off, rel=1e-5), (off, want_off)
    # The discriminator: at T = Tamb the on arm is exactly zero, the off arm is not.
    at_amb_on = _evaluate(True, T_AMB)
    at_amb_off = _evaluate(False, T_AMB)
    assert abs(at_amb_on[0]) < 1e-6 * want_off, at_amb_on
    assert at_amb_off[0] == pytest.approx(want_off, rel=1e-5), at_amb_off
