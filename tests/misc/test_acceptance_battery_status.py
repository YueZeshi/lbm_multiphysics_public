"""Gate the registered status of the archived acceptance batteries.

Role
    scripts/experiments/lbm3d_acceptance.py prints a verdict for every battery it can read.  Two
    of those batteries are historical: the audit header notes of
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md record the 2026-11-21 mask-book criteria
    C1/C2 as superseded-by-operator (the 3D default became the analytic deposition book in
    8112658d) and C3/C4 as retired/record-only.  The 879 K battery also lost its two finest legs
    (runs/_mesh_open is no longer on disk).  A tool that kept printing "NOT ACCEPTED: 2 criteria"
    for that battery would read as a live physics failure, and a tool that printed "ACCEPTED"
    because nothing failed would read as a pass; both are wrong, so the battery must report its
    numbers and exit 2 (NOT JUDGEABLE) instead.

Callers
    pytest (tests/misc).  Nothing imports this module.
"""

from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "lbm3d_acceptance.py"
TABLES = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
T783 = TABLES / "lbm3d_acceptance_legs.csv"
T879 = TABLES / "lbm3d_acceptance_legs_T879.csv"
T783A = TABLES / "lbm3d_acceptance_legs_analytic.csv"


def _module():
    spec = importlib.util.spec_from_file_location("lbm3d_acceptance_gate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_t879_is_not_judgeable_rather_than_failed(capsys):
    """The archived 879 K battery judges nothing: exit 2, never "NOT ACCEPTED"."""
    rc = _module().main(["check", "--table", str(T879)])
    out = capsys.readouterr().out
    assert rc == 2, out
    assert "NOT JUDGEABLE" in out
    assert "NOT ACCEPTED" not in out
    assert out.count("SUPERSEDED") >= 4
    assert "superseded, not judged" in out
    # The readings survive the status change (R86: the leg is flipped, not deleted).
    assert "+8.824 -> -5.554" in out
    assert "+8.213 pp at 0.80 mm vs ax:1.0mm (548% of tolerance)" in out


def test_t879_report_says_not_judgeable(capsys):
    assert _module().main(["report", "--table", str(T879)]) == 2
    out = capsys.readouterr().out
    assert "**NOT JUDGEABLE**" in out
    assert "**NOT ACCEPTED**" not in out
    assert "**ACCEPTED**" not in out
    assert "Superseded, not judged:" in out


def test_t783_keeps_its_registered_pass_labels(capsys):
    """Audit note 5: the 2026-11-21 battery's registered verdicts are not rewritten."""
    assert _module().main(["check", "--table", str(T783)]) == 0
    out = capsys.readouterr().out
    assert "ACCEPTED: every criterion passed" in out
    assert "SUPERSEDED" not in out
    assert "NOT JUDGEABLE" not in out


def test_t783a_is_still_accepted(capsys):
    assert _module().main(["check", "--table", str(T783A)]) == 0
    out = capsys.readouterr().out
    assert "ACCEPTED: every criterion passed" in out
    assert "C-A1 |dTS_center| <= 2.0 K at 0.80 mm" in out


def test_a_battery_with_nothing_judged_is_not_acceptance():
    """Teeth: zero judged criteria must not read as a pass (rc 2, not 0)."""
    mod = _module()
    rows = mod._load_check(T879)
    res = mod._evaluate(rows, 1.0e-3, record_only=("C3", "C4"), superseded=("C1", "C2"))
    assert res["error"] is None
    assert res["judged"] == 0, res["verdicts"]
    assert all(v in ("SUPERSEDED", "RECORDED") for _, v, _ in res["verdicts"])
    assert res["rc"] == 2


def test_the_registry_names_the_criteria_the_loop_emits():
    """Teeth: a registry entry that does not match a criterion name would be silently inert."""
    mod = _module()
    assert mod.SUPERSEDED_CRITERIA == {"t879": ("C1", "C2")}
    assert "t879" in mod.NOT_JUDGEABLE
    rows = mod._load_check(T879)
    inert = mod._evaluate(rows, 1.0e-3, superseded=("C9",))
    assert inert["rc"] == 1, "a misspelt criterion must not change anything"
    assert any(v == "FAIL" for _, v, _ in inert["verdicts"])


def test_a_handmade_table_is_judged_on_the_mask_book_as_before():
    """No registry entry, no status change: the default path is untouched."""
    mod = _module()
    assert mod.SUPERSEDED_CRITERIA.get(mod._battery_of("_tmp/handmade.csv")) is None
    rows = mod._load_check(T879)
    res = mod._evaluate(rows, 1.0e-3, record_only=("C3", "C4"))
    assert res["judged"] == 4  # the four C1/C2 legs; C3/C4 are record-only here
    assert [v for lab, v, _ in res["verdicts"] if lab.startswith("C1 sign flip")] == [
        "PASS", "FAIL"]
    assert res["rc"] == 1
