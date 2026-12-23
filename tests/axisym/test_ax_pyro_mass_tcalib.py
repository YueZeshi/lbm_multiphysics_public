"""``pyroMassSourceTCalib`` is RETIRED  -- this module now gates the
retirement, not the knob.

What it used to test
--------------------
The knob armed a fitted multiplier so the lattice volume/propagation response
matched OF's hot-gas ``div u = m_dot / rho_g(T)``.  The module pinned four legs
against it: the T/T_ref injection ratio, OFF inertness, the negative-T clamp,
and the same ratio under two (dx, dt) parameterisations.

Why it is gone
--------------
The retirement was not a cleanup -- the knob was judged **physically wrong**:

    "it was a fitted multiplier whose sign is OPPOSITE to the ideal-gas volume
     response it claimed to implement, and it broke the species/continuity mass
     identity."

A module whose four legs all assert "the multiplier scales injection by T/T_ref"
is asserting the behaviour of a defect.  Left in place it would keep the wrong
physics load-bearing: all four legs failed on the loud retirement ValueError, so
the slow lane was red AND the "coverage" was nominal.

What replaced it
----------------
The derived form of the same physics is
``flowProperties.gasState.referencePressure``.  Its coverage lives in
``tests/axisym/test_ax_pyro_mass_source.py`` (injection exactness + species
conservation) and is NOT duplicated here.

What is kept
------------
The RETIREMENT stays pinned, in the same shape as
``test_ax_format_hygiene.py::test_plain_flow_is_gone_and_says_so``: the setter
and the config key must still refuse, and the refusal must name both the
removal date and the replacement -- a refusal that does not say what to do
instead is a dead end, and silently running without the multiplier while
reporting numbers under its label is the failure mode this exists to prevent.
"""
import logging

import pytest

from LBM.config._config_loader import load_axis_closures

pytestmark = pytest.mark.slow


def _bare_ax():
    from LBM.LBM_ax import LBM2DAxialSolver

    # Signature copied from the module's own former _solver() helper rather than
    # guessed -- an invented keyword here fails with TypeError and reads like a
    # product defect.
    return LBM2DAxialSolver(Lx=10.0, Ly=8.0, nz=8, dx=1.0, dt=1.0,
                             isThermal=True, isChemical=True)


class TestPyroMassSourceTCalibIsRetired:
    def test_the_setter_refuses_by_name(self):
        """The knob is gone: reaching for it raises ValueError, not AttributeError."""
        s = _bare_ax()
        with pytest.raises(ValueError) as exc:
            s.set_pyro_mass_tcalib(305.0)
        msg = " ".join(str(exc.value).split())
        assert "retired on 2026-10-02" in msg

    def test_the_message_names_the_replacement(self):
        """It must point at the replacement key.

        The two are not interchangeable in spelling only: the archived anchors
        are reproducible with the derived form, so a message that only says
        "removed" leaves the reader with no way back.
        """
        s = _bare_ax()
        with pytest.raises(ValueError) as exc:
            s.set_pyro_mass_tcalib(305.0)
        assert "referencePressure" in " ".join(str(exc.value).split()), (
            "the refusal must name the replacement key, not just the removal"
        )

    def test_the_config_key_is_refused_by_the_loader(self):
        """The YAML path must refuse the same way.

        A case that still carries `basic.pyroMassSourceTCalib` cannot quietly
        run without it -- that is precisely the "runs, but not as labelled"
        failure the retirement was meant to stop.
        """
        s = _bare_ax()
        cfg = {"basic": {"pyroMassSourceTCalib": 305.0}}
        with pytest.raises(ValueError) as exc:
            load_axis_closures(cfg, s, logging.getLogger("tcalib_retired"))
        assert "retired on 2026-10-02" in " ".join(str(exc.value).split())

    def test_the_refusal_is_specific_not_a_generic_unknown_key(self):
        """The key must still be RECOGNISED in order to be refused informatively.

        An unrecognised key is rejected by a generic "did you mean" path, which
        says nothing about why the knob died or what to declare instead.  The
        loader keeps the key listed for exactly this reason (its own comment
        says so).  This leg pins the OUTCOME -- a refusal that names the
        retirement -- without pinning where the key list is defined: it is a
        local inside load_basic_config, not a module global, so importing it
        would be testing the implementation's shape rather than the contract.
        """
        s = _bare_ax()
        cfg = {"basic": {"pyroMassSourceTCalib": 305.0}}
        with pytest.raises(ValueError) as exc:
            load_axis_closures(cfg, s, logging.getLogger("tcalib_retired"))
        msg = " ".join(str(exc.value).split())
        assert "pyroMassSourceTCalib" in msg
        assert "retired on 2026-10-02" in msg
