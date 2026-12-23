"""Gate: the source-integral cumulative must integrate the rate with the trapezoid rule.

Why: ignition makes the integrated source grow ~1.4x per sampling interval. The old
right-endpoint rectangle rule (rate at the END of the interval times the whole interval)
over-counted the book by 20-30 %, and that phantom surplus was read as lost species mass
(closed-domain 879 K 26 s leg: rectangle 0.7525 vs trapezoid 0.9801 of the inventory change).
"""

from __future__ import annotations

import numpy as np

from LBM.sampling import _sample_source_integral


class _Writer:
    def __init__(self) -> None:
        self.rows: list[list[str]] = []

    def writerow(self, row) -> None:
        self.rows.append(list(row))


class _File:
    def flush(self) -> None:  # pragma: no cover - nothing to flush in the stub
        pass


def _lb(rate_holder: dict) -> object:
    """Minimal solver stand-in: cell volume 1, dt 1, sum_field returns the scripted rate."""
    return type(
        "LB",
        (),
        {
            "dt": 1.0,
            "sum_field": lambda self, field: rate_holder["rate"],
        },
    )()


def _sampler() -> tuple[dict, _Writer]:
    writer = _Writer()
    sampler = {
        "type": "source_integral",
        "field_expr": "tar.dS",
        "field": None,
        "path": "unused.csv",
        "file": _File(),
        "writer": writer,
        "location": None,
        "dx": 1.0,
        "nz": 1,
        "last_tick": -1,
        "interval": 0.5,
        "logger": None,
        "_dS_field": None,
        "_cumulative": 0.0,
        "_last_t": -1.0,
    }
    return sampler, writer


def test_cumulative_is_the_trapezoid_of_the_rate_not_the_right_rectangle() -> None:
    holder = {"rate": 1.0}
    sampler, writer = _sampler()
    lb = _lb(holder)
    times = np.arange(0.0, 2.01, 0.5)
    rates = 1.0 * 1.4 ** (times / 0.5)  # ~1.4x growth per sampling interval
    for t, r in zip(times, rates):
        holder["rate"] = float(r)
        _sample_source_integral(sampler, lb, float(t))

    got = float(writer.rows[-1][2])
    expected = float(np.trapezoid(rates, times))
    right_rectangle = float(np.sum(rates[1:] * np.diff(times)))
    assert abs(got - expected) <= 1e-12 * max(1.0, abs(expected)), (got, expected)
    # Teeth: with this growth the rectangle rule is 16 %+ high, so the assertion above can
    # only pass on the trapezoid branch.
    assert abs(right_rectangle - expected) > 0.15 * expected, (right_rectangle, expected)


def test_constant_rate_integrates_exactly() -> None:
    holder = {"rate": 2.5e-9}
    sampler, writer = _sampler()
    lb = _lb(holder)
    for t in np.arange(0.0, 3.01, 1.0):
        _sample_source_integral(sampler, lb, float(t))
    assert abs(float(writer.rows[-1][2]) - 7.5e-9) <= 1e-12 * 7.5e-9


def test_first_sample_contributes_nothing_but_seeds_the_rate() -> None:
    holder = {"rate": 4.0}
    sampler, writer = _sampler()
    lb = _lb(holder)
    _sample_source_integral(sampler, lb, 0.0)
    assert float(writer.rows[-1][2]) == 0.0
    assert sampler["_last_rate"] == 4.0
