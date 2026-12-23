"""Surface depth interpolation must land on the depth it claims (audit 5.180).

`bin_profile` keys bins by their lower edge; the pre-5.180 `interp_at` used that edge as
the abscissa, so every requested depth was answered one half-bin too deep.  With the
0.5 mm bins of `cb_judge` that read the 0.50-1.00 mm bin (physical centre 0.75 mm) as
"depth 0.50 mm", a 6.7 K cold bias on the GA-1 profile at t = 50 s.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import surface_depth_profile as sdp  # noqa: E402

BIN = 5.0e-4
EDGES = [0.0, 5.0e-4, 1.0e-3, 1.5e-3, 2.0e-3]


def _rows(func):
    """Bins [lo, hi) whose reported value is the physical mean over the bin."""
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        centre = 0.5 * (lo + hi)
        rows.append((lo, 10, float(func(centre)), 10.0))
    return rows


def test_reads_the_depth_it_claims_on_a_linear_profile():
    rows = _rows(lambda d: 700.0 - 20.0 * d / 1.0e-3)
    got = dict(sdp.interp_at(rows, [0.5e-3, 1.0e-3]))
    assert got[0.5e-3] == 700.0 - 20.0 * 0.5  # a linear profile is recovered exactly
    assert got[1.0e-3] == 700.0 - 20.0 * 1.0


def test_querying_a_bin_edge_does_not_return_the_deeper_bin():
    """Regression for the half-bin offset: the answer must not be the deeper bin mean."""
    rows = _rows(lambda d: 700.0 - 20.0 * d / 1.0e-3)
    got = dict(sdp.interp_at(rows, [0.5e-3]))[0.5e-3]
    deeper = rows[1][2]  # the 0.50-1.00 mm bin mean, centre 0.75 mm
    assert abs(got - deeper) > 1.0, "half-bin offset is back: depth 0.5 read the 0.75 mm bin"
    assert abs(got - 690.0) < 1e-9


def test_teeth_rows_carry_teeth():
    """A gate that cannot see its input must not pass (R62)."""
    rows = _rows(lambda d: 700.0 - 20.0 * d / 1.0e-3)
    assert len(rows) == 4 and all(n > 0 for _lo, n, _v, _w in rows)
    assert [v for _lo, _n, v, _w in rows] == sorted([v for _lo, _n, v, _w in rows], reverse=True)
    assert sdp.interp_at([], [0.5e-3]) == []
