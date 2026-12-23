"""The sampled flux cumulative must integrate the flux between samples, not a right rectangle.

`_accumulate_flux_row` only ever sees the flux at write time, so the integral over the gap
between two samples is a quadrature choice.  The previous rule was a **right-endpoint
rectangle** (`cum += flux_new * dt`), which over-counts a rising flux: on
`runs/park6_six/T783_3d150` the trapezoidal value is 0.87x (tar) / 0.89x (syngas) of the
stored one, i.e. the sampled cumulative overstated venting by ~12 % across ignition.
The trapezoidal rule is used now; these legs pin the arithmetic and that a ramp is exact.
"""

from __future__ import annotations

import pytest

from LBM.sampling import _accumulate_flux_row


class _Writer:
    def __init__(self):
        self.rows = []


def _state(monkeypatch):
    rows = []

    def fake_write(s, t, *values):
        rows.append((t, *values))

    monkeypatch.setattr("LBM.sampling._sampling_write_row", fake_write)
    return rows


def test_linear_ramp_integrates_exactly(monkeypatch):
    """flux(t) = t on [0, 2] integrates to 2.0; the old right rectangle gave 3.0."""
    rows = _state(monkeypatch)
    s = {"_cumulative": 0.0, "_last_t": -1.0}
    for t in (0.0, 1.0, 2.0):
        _accumulate_flux_row(s, t, t)
    assert s["_cumulative"] == pytest.approx(2.0, rel=1e-12)
    assert [r[0] for r in rows] == [0.0, 1.0, 2.0]

    # teeth: the rule this replaced (`cum += flux_new * dt`) would have produced 3.0
    right_rectangle = 1.0 * 1.0 + 2.0 * 1.0
    assert abs(right_rectangle - s["_cumulative"]) > 0.5


def test_plateau_after_ramp_adds_the_tail(monkeypatch):
    """flux ramps 0 -> 2 over [0, 1] then holds 2 on [1, 3]: integral = 1 + 4 = 5."""
    _state(monkeypatch)
    s = {"_cumulative": 0.0, "_last_t": -1.0}
    _accumulate_flux_row(s, 0.0, 0.0)
    _accumulate_flux_row(s, 2.0, 1.0)
    _accumulate_flux_row(s, 2.0, 3.0)
    assert s["_cumulative"] == pytest.approx(5.0, rel=1e-12)


def test_first_sample_does_not_accumulate(monkeypatch):
    """No interval exists before the first sample, so nothing may be added."""
    _state(monkeypatch)
    s = {"_cumulative": 0.0, "_last_t": -1.0}
    _accumulate_flux_row(s, 7.5, 0.0)
    assert s["_cumulative"] == 0.0


def test_repeated_time_is_a_no_op(monkeypatch):
    """Two samples at the same instant must not add a zero-width, non-zero integral."""
    _state(monkeypatch)
    s = {"_cumulative": 0.0, "_last_t": -1.0}
    _accumulate_flux_row(s, 1.0, 0.0)
    _accumulate_flux_row(s, 3.0, 1.0)
    before = s["_cumulative"]
    _accumulate_flux_row(s, 9.0, 1.0)
    assert s["_cumulative"] == before
