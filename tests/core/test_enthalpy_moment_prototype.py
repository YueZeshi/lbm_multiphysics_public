"""Role: Pin the three D3Q7 formulations of `enthalpy_moment_prototype.py` so the L23 design
record cannot drift: the shipped temperature moment loses enthalpy, a moment-carrying
formulation conserves it but distorts the profile, and a first-order capacity-gradient
correction is not enough at a sharp capacity step.

Callers: docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md section 5.49.

Why these numbers: before audit 5.49 the plan for AGENTS L23 was "carry C*T instead of T in
the 88 Taichi sites" (audit 5.48).  The prototype says that plan is wrong: at a 10x capacity
step the enthalpy moment deviates from the finite-volume face operator by 1393 K on a 50 K
bump, and the textbook `k*T*grad(ln C)` correction only halves that.  The gate keeps the*
negative result executable, so a later "fix" cannot quietly claim the moment swap was fine.
"""


from tests.harness import add_path

add_path("scripts", "experiments")

import enthalpy_moment_prototype as proto  # noqa: E402


def test_the_capacity_flux_terms_cancel_so_the_fix_cannot_create_enthalpy():
    """Each face contributes twice with opposite signs, so the correction is a redistribution."""
    c, t = proto.fixture(8, 10.0)
    rate = proto.capacity_flux(c * t, c, 0.2, 1.0e-3)
    assert abs(float(rate.sum())) <= 1.0e-9 * float(abs(rate).sum())


def test_temperature_moment_loses_enthalpy_on_a_capacity_step():
    """The shipped formulation: closed box, no sources, still loses 2.18 % of sum(C*T)."""
    e0, e1, rel, t_min, t_max, t_steady = proto.run(8, 400, 10.0, k=0.2, mode="temperature")
    assert rel < -0.018, "temperature moment no longer drifts (%.3e) -- re-measure" % rel
    assert rel > -0.026, "temperature moment drifted further than 2.6 %% (%.3e)" % rel
    assert 300.0 < t_min < 400.0 and 400.0 < t_max < 500.0, (t_min, t_max)


def test_enthalpy_moment_conserves_exactly_but_distorts_the_temperature():
    """Sum(C*T) is round-off clean, yet T_MAX doubles: the conserved field is the wrong one."""
    e0, e1, rel, t_min, t_max, t_steady = proto.run(8, 400, 10.0, k=0.2, mode="enthalpy")
    assert abs(rel) < 1.0e-12, "enthalpy moment should conserve to round-off, got %.3e" % rel
    assert t_max > 1000.0, "enthalpy moment stopped distorting (T_max %.1f K)" % t_max
    assert t_min < 300.0, "enthalpy moment stopped cooling cells (T_min %.1f K)" % t_min


def test_the_first_order_capacity_gradient_correction_is_not_enough_at_a_sharp_step():
    """Against the FV face operator: T moment 2.6 K off, enthalpy moment 1394 K, corrected 588 K."""
    res = proto.compare_fv(dt=2.0e-4, t_end=2.0, ratio=10.0)
    assert abs(res["fv_drift"]) < 1.0e-6, "the FV reference itself must conserve"
    modes = res["modes"]
    assert modes["temperature"]["max_dev"] < 5.0
    assert modes["enthalpy"]["max_dev"] > 1000.0
    assert modes["enthalpy_corrected"]["max_dev"] > 400.0
    assert modes["enthalpy"]["drift_pct"] < 1.0e-9, "the moment must still conserve exactly"


def test_the_distortion_scales_with_the_capacity_contrast():
    """2/5/10/20x contrast against FV: 221 / 748 / 1394 / 2339 K, monotone."""
    devs = [proto.compare_fv(dt=2.0e-4, t_end=2.0, ratio=r)["modes"]["enthalpy"]["max_dev"]
            for r in (2.0, 5.0, 10.0, 20.0)]
    assert 180.0 < devs[0] < 260.0, devs
    assert 650.0 < devs[1] < 850.0, devs
    assert 1200.0 < devs[2] < 1600.0, devs
    assert 2000.0 < devs[3] < 2700.0, devs
    assert devs == sorted(devs), devs
