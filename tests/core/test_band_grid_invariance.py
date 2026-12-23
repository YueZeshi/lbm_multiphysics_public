"""The analytic band book must not depend on the grid by more than its quadrature.

Role: gate for ``GEO.sdf.band_cell_integrals_3d`` as the 3-D radiation deposition book
(``radiationProperties.bandSdfMode: analytic``, default since 8112658d).  The park6
12.7 mm pellet is run at dx = 1.0, 0.8 and 0.66 mm and C7/C7-R compare those grids, so a
book whose absorbed total moves with dx turns a grid study into a bookkeeping study.

Why this exists: at the shipped default ``bandSdfSub = 4`` the 1.0 mm quadrature of the
band integrand misses 0.696 % of the exact shell integral while the 0.8 mm one misses
0.021 % (measured 2026-11-26, audit 5.153.33).  ``sub = 8`` brings every shipped grid to
<= 0.07 %.

What that does NOT mean: the consumer normalises the integral (``app.py: w = w_int /
w_int.sum()``, then ``sv = gain * area_eff * w / vol``), so the absorbed TOTAL is
``gain * area_eff`` by construction and the quadrature error only reaches the solver as a
SHAPE error -- 0.31 pp of the dose between sub = 4 and sub = 8 on the 1.0 mm grid.  The
gate therefore guards the integrand, not the power.

The second leg pins that measurement: it fails if the integrator is fixed, which is the
signal to re-measure and flip the default rather than leave a stale constant.

Callers: ``make test-slow`` / ``make test-all``.
"""

import numpy as np
import pytest

from LBM.GEO.sdf import band_cell_integrals_3d

RADIUS = 0.0127
A_S = 180.0
BAND = 1.5e-3
BOX = 0.053
CENTRE = 0.0265


def _exact_shell(radius, a_s, band):
    R, a, b = radius, a_s, band

    def antideriv(d):
        return (R * R * (1.0 - np.exp(-a * d)) / a
                - 2.0 * R * (1.0 - np.exp(-a * d) * (1.0 + a * d)) / a ** 2
                + (2.0 - np.exp(-a * d) * (a * a * d * d + 2.0 * a * d + 2.0)) / a ** 3)

    return 4.0 * np.pi * a * antideriv(b)


def _total(dx, sub):
    n = int(round(BOX / dx))
    integ, _fill = band_cell_integrals_3d((n, n, n), dx, (CENTRE, CENTRE, 0.5 * BOX),
                                         RADIUS, A_S, BAND, sub=sub)
    cells = int((integ > 0.0).sum())
    assert cells > 0, "book put no dose anywhere: the leg has NO TEETH"
    return float(integ.sum()), cells


@pytest.mark.slow
def test_band_book_totals_agree_with_the_exact_shell():
    """sub = 8: every shipped 3-D grid absorbs the shell integral to within 0.15 %."""
    ref = _exact_shell(RADIUS, A_S, BAND)
    got = {}
    for dx in (1.0e-3, 0.8e-3, 0.66e-3):
        tot, _cells = _total(dx, 8)
        got[dx] = tot
        err = (tot - ref) / ref
        assert abs(err) <= 1.5e-3, ("dx=%.3g mm absorbs %+.3f %% off the shell integral (sub=8)"
                                    % (dx * 1e3, err * 100))
    spread = (max(got.values()) - min(got.values())) / ref
    assert spread <= 1.5e-3, "grids disagree on the absorbed total by %.3f %%" % (spread * 100)


@pytest.mark.slow
def test_shipped_default_sub_4_is_where_the_grid_dependence_comes_from():
    """Liveness: today default (sub = 4) is what makes the 1.0 mm grid differ."""
    ref = _exact_shell(RADIUS, A_S, BAND)
    tot_1, cells_1 = _total(1.0e-3, 4)
    tot_08, cells_08 = _total(0.8e-3, 4)
    assert cells_1 > 3000 and cells_08 > 6000, "cells receiving dose look wrong: NO TEETH"
    err_1 = (tot_1 - ref) / ref
    err_08 = (tot_08 - ref) / ref
    assert abs(err_1 + 6.96e-3) <= 5.0e-4, (
        "1.0 mm sub=4 error moved to %+.3f %% (was -0.696 %%): re-measure audit 5.153.33 "
        "before trusting the recorded grid difference" % (err_1 * 100))
    assert abs(err_08 + 2.1e-4) <= 5.0e-4, (
        "0.8 mm sub=4 error moved to %+.3f %% (was -0.021 %%)" % (err_08 * 100))
    assert err_08 - err_1 > 5.0e-3, (
        "grids now agree at sub=4 (%+.3f %% vs %+.3f %%): the recorded 0.68 %% quadrature "
        "difference is gone - drop the constant and re-read audit 5.153.33" % (err_1 * 100, err_08 * 100))
