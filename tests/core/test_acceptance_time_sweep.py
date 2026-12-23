"""The C3/C4 time sweep must be able to say both yes and no (R62)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import acceptance_time_sweep as sweep  # noqa: E402


def test_self_test_passes():
    """The module's own two-way self-test (flip detected / flip refused / floor / PASS+FAIL)."""
    assert sweep._self_test() == 0


def test_flip_needs_both_ends_above_the_floor():
    """A sub-floor pair of opposite signs is 'floor', not a flip."""
    quiet = [
        {"label": "3d:1.0mm", "dx_m": 1.0e-3, "d_ts": 0.02, "d_x": -0.002},
        {"label": "3d:0.66mm", "dx_m": 0.66e-3, "d_ts": -0.01, "d_x": 0.003},
    ]
    assert sweep._flips(quiet) == (None, None)


def test_flip_is_reported_when_both_ends_are_loud():
    loud = [
        {"label": "3d:1.0mm", "dx_m": 1.0e-3, "d_ts": 6.44, "d_x": 1.41},
        {"label": "3d:0.66mm", "dx_m": 0.66e-3, "d_ts": -5.19, "d_x": -0.28},
    ]
    assert sweep._flips(loud) == (True, True)


def test_table_marks_the_target_leg():
    """The 0.8 mm leg is the one C3/C4 judge; a 0.66 mm leg must not be silently judged."""
    offsets = [
        {"label": "3d:1.0mm", "dx_label": "1.0mm", "dx_m": 1.0e-3, "d_ts": 9.0, "d_x": 4.0},
        {"label": "3d:0.80mm", "dx_label": "0.80mm", "dx_m": 8.0e-4, "d_ts": 3.0, "d_x": 3.0},
        {"label": "3d:0.66mm", "dx_label": "0.66mm", "dx_m": 0.66e-3, "d_ts": -6.0, "d_x": -1.0},
    ]
    table = sweep._table([{"t": 150.0, "offsets": offsets, "flip_ts": True, "flip_x": True}])
    row = [ln for ln in table if ln.startswith("|  150.0")]
    assert len(row) == 1
    assert "FAIL (dTS 3.00 K, dX 3.00 pp)" in row[0]
