"""Teeth for scripts/experiments/open_area_calipers.py (the numbers behind L19).

L19 asserts that a square duct and a round tube are not equivalent calipers.  Those percentages
used to live only in prose, so nothing would notice if someone edited them.  The legs below assert
the published set reproduces, that the tool refuses a degenerate domain, and that the 48 mm
"equal-flow-area" box really does break the wall-gap match (which is why it made the gap worse
instead of better).
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

from tests.harness import add_path

add_path("scripts", "experiments")

import open_area_calipers  # noqa: E402


def test_published_l19_numbers_reproduce() -> None:
    """The park6 calipers must still give +27.3 % perimeter, +27.3 % inlet, +35.5 % open area."""
    c = open_area_calipers.calipers(**open_area_calipers.PARK6)
    assert c["perimeter_pct"] == pytest.approx(27.3, abs=0.05)
    assert c["inlet_area_pct"] == pytest.approx(27.3, abs=0.05)
    assert c["open_area_pct"] == pytest.approx(35.5, abs=0.05)
    assert c["box_gap_mm"] == pytest.approx(13.8, abs=0.05)
    assert c["tube_gap_mm"] == pytest.approx(13.8, abs=0.05)
    assert open_area_calipers.main(["--check"]) == 0


def test_equal_flow_area_box_breaks_the_gap_match() -> None:
    """The 48 mm box equalises area (+4.4 %) but shrinks the gap to 11.3 mm — L19's counter-example."""
    c = open_area_calipers.calipers(**open_area_calipers.SHORT_BOX)
    assert c["inlet_area_pct"] == pytest.approx(4.4, abs=0.1)
    assert c["box_gap_mm"] == pytest.approx(11.3, abs=0.05)
    assert c["box_gap_mm"] < c["tube_gap_mm"] - 1.0


def test_degenerate_domains_are_refused() -> None:
    """A pellet that does not fit must raise, not return a negative gap."""
    with pytest.raises(ValueError):
        open_area_calipers.calipers(box=0.02, tube_r=0.0265, sphere_r=0.0127)
    with pytest.raises(ValueError):
        open_area_calipers.calipers(box=0.053, tube_r=0.0127, sphere_r=0.0127)
    with pytest.raises(ValueError):
        open_area_calipers.calipers(box=0.0, tube_r=0.0265, sphere_r=0.0127)
