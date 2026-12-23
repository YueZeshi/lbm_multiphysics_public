"""Role: Freeze the verdicts of the archived park6 acceptance batteries (audit 4, C1-C4).

Callers: pytest fast lane; the acceptance criteria live in
docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md and the judge is
scripts/experiments/lbm3d_acceptance.py.

Why this exists: the archived leg tables (tests/docs/experiments/park6_3d_2026-11-01/
lbm3d_acceptance_legs*.csv) are the only place where the accepted battery is recorded with
numbers. A kernel change that silently moved a reading would be caught here without running a
leg: the tables are in git, the judge is deterministic, so the test reads the same rows the
audit quoted. The 879 K battery is asserted in its CURRENT failing state on purpose (R86):
the day the X column starts to flip, this test must be updated deliberately instead of the
gap quietly disappearing from the record.
"""

import csv
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TABLES = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
JUDGE = REPO / "scripts" / "experiments" / "lbm3d_acceptance.py"


def _judge():
    spec = importlib.util.spec_from_file_location("lbm3d_acceptance_gate", JUDGE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(name):
    path = TABLES / name
    if not path.exists():
        pytest.skip(f"{path} is not in this checkout")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_the_judge_reads_the_archived_table_as_four_legs():
    mod = _judge()
    rows = mod._load_check(TABLES / "lbm3d_acceptance_legs.csv")
    assert len(rows) == 4, rows
    assert [r["label"] for r in rows] == ["ax:1.0mm", "3d:1.0mm", "3d:0.66mm", "3d:0.80mm"]
    assert all(r["t_s"] == pytest.approx(150.0) for r in rows)


def test_t783_battery_is_accepted_and_pinned():
    mod = _judge()
    rows = mod._load_check(TABLES / "lbm3d_acceptance_legs.csv")
    out = mod._evaluate(rows, t_tol=1.0e-3)
    assert out["error"] is None, out["error"]
    failing = [(n, d) for n, v, d in out["verdicts"] if v != "PASS"]
    assert not failing, failing
    assert out["rc"] == 0
    ax = out["reference"]
    assert ax["TS_center"] == pytest.approx(452.423286)
    assert ax["X_pct"] == pytest.approx(4.571609)
    near = [l for l in out["legs"] if abs(l["dx_mm"] - 0.80) < 1e-9][0]
    # C3/C4 numbers the audit 4 verdicts rest on.
    assert near["dTS_center"] == pytest.approx(0.1334, abs=1.0e-3)
    assert near["dX_pct"] == pytest.approx(0.6494, abs=1.0e-3)
    flipped = [d for n, v, d in out["verdicts"] if n.startswith("C1 sign flip")]
    assert len(flipped) == 2, flipped


def test_t879_battery_still_fails_on_conversion_only():
    mod = _judge()
    rows = mod._load_check(TABLES / "lbm3d_acceptance_legs_T879.csv")
    out = mod._evaluate(rows, t_tol=1.0e-3)
    assert out["error"] is None, out["error"]
    verdict = {n: (v, d) for n, v, d in out["verdicts"]}
    # Temperature column still closes (sign flip inside the bracket); conversion does not.
    assert verdict["C1 sign flip TS_center"][0] == "PASS"
    assert verdict["C2 crossing inside bracket TS_center"][0] == "PASS"
    assert verdict["C1 sign flip X_pct"][0] == "FAIL"
    assert verdict["C2 crossing inside bracket X_pct"][0] == "FAIL"
    assert verdict["C4 |dX| <= 1.5 pp at target"][0] == "FAIL"
    assert verdict["C3 |dTS_center| <= 2.0 K at target"][0] == "PASS"
    assert out["rc"] == 1
    near = [l for l in out["legs"] if abs(l["dx_mm"] - 0.80) < 1e-9][0]
    assert near["dX_pct"] == pytest.approx(8.2131, abs=1.0e-3)
    lo = [l for l in out["legs"] if abs(l["dx_mm"] - 0.66) < 1e-9][0]
    assert lo["dX_pct"] == pytest.approx(5.0938, abs=1.0e-3)


def test_the_verdicts_move_when_a_reading_moves():
    """Teeth: shifting the 0.8 mm reading by 3 K must flip C3 to FAIL."""
    mod = _judge()
    rows = mod._load_check(TABLES / "lbm3d_acceptance_legs.csv")
    before = mod._evaluate(rows, t_tol=1.0e-3)
    assert before["rc"] == 0
    for row in rows:
        if row["label"] == "3d:0.80mm":
            row["TS_center"] += 3.0
    after = mod._evaluate(rows, t_tol=1.0e-3)
    assert after["rc"] == 1
    c3 = [v for n, v, d in after["verdicts"] if n.startswith("C3")][0]
    assert c3 == "FAIL"
