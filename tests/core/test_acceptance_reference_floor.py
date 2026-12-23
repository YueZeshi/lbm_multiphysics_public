"""The acceptance tool must carry the reference-side cross-format floor (audit 5.208).

Role:  Gate that scripts/experiments/lbm3d_acceptance.py prints the reference floor with every
       verdict, that its numbers agree with the reproducible evidence file and with audit 5.208,
       and that the evidence is not empty (no teeth otherwise).
Callers: make test-fast / tests selection for acceptance-instrument changes.
"""
from __future__ import annotations

import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "lbm3d_acceptance.py"
EVIDENCE = ROOT / "tests" / "docs" / "experiments" / "ref_cross_format_2026-11-27.txt"
AUDIT = ROOT / "docs" / "audit" / "lbm3d_pyrolysis_acceptance_2026-11-21.md"
FLOOR_NUMBERS = ("-117.32", "-146.40", "-145.39", "-5.887")


def _text(path):
    """Read UTF-8 and fold the typographic minus the docs use onto the ASCII one."""
    assert path.is_file(), f"missing {path}"
    raw = io.open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raise AssertionError(f"{path} is UTF-16; evidence must be committed as UTF-8")
    return raw.decode("utf-8").replace("\u2212", "-")


def test_tool_prints_the_floor_with_both_verdict_paths():
    src = _text(TOOL)
    assert "REFERENCE_FLOOR = (" in src, "the floor tuple must live in the acceptance tool"
    for token in FLOOR_NUMBERS + ("of3d-relative", "+0.72 K"):
        assert token in src, f"floor note lost {token}"
    # definition + check() + report(): three references, or one path is silently unannotated
    assert src.count("REFERENCE_FLOOR") >= 3, "the floor must be printed by check() AND report()"


def test_floor_numbers_are_the_ones_the_evidence_file_reports():
    ev = _text(EVIDENCE)
    assert len(ev.splitlines()) >= 40, "evidence file is too short to be a real run"
    for token in FLOOR_NUMBERS:
        assert token in ev, f"evidence file does not report {token}"
    assert "-10.621" in ev, "the 879 K X_mass spread must be in the evidence too"
    assert "NO TEETH" not in ev.splitlines()[-1], "evidence run ended in NO TEETH"


def test_audit_and_tool_quote_the_same_floor():
    audit = _text(AUDIT)
    assert "5.208" in audit, "audit 5.208 must exist for the floor to be citable"
    for token in FLOOR_NUMBERS:
        assert token in audit, f"audit 5.208 does not quote {token}"
    assert "of3d-relative" in audit, "the audit must name the surface criteria as of3d-relative"

EXTREMA_TOOL = ROOT / "scripts" / "experiments" / "ref_extrema_principle.py"
EXTREMA_EVIDENCE = ROOT / "tests" / "docs" / "experiments" / "ref_extrema_principle_2026-11-28.txt"


def test_extremum_tool_backs_the_879k_rim_claim():
    """The 8.77.6 rule (of3d rim unphysical at 879 K) must rest on a committed run."""
    assert EXTREMA_TOOL.is_file(), "the extremum audit must be a committed tool"
    ev = _text(EXTREMA_EVIDENCE)
    for token in ("890.69", "874.81", "947.64", "VIOLATES"):
        assert token in ev, f"extremum evidence does not report {token}"
    assert "frozen tail rows" in ev, "the freeze evidence must be in the same run"


def test_audit_quotes_the_extremum_numbers_it_uses():
    audit = _text(AUDIT)
    assert "5.209" in audit, "audit 5.209 must exist for the extremum rule to be citable"
    for token in ("890.69", "874.81", "947.64"):
        assert token in audit, f"audit 5.209 does not quote {token}"
