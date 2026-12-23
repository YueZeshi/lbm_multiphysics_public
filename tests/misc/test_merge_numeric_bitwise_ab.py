"""Gate for the 2026-12-07 develop-merge numeric bitwise A/B.

Role:
    Guard the stored merge-verification evidence: every 2D/3D/ax case must be
    bit-identical across the merge-base and merged trees, the case set must be
    complete, and the hashes must still match the devlog-recorded values from
    the original 2026-12-05 parity work (else the A/B is vacuous).  A teeth leg
    corrupts one hash and requires the verdict builder to return NO.

Callers:
    (standalone gate; run by scripts/run_tests_serialized.py)
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = (REPO / "tests" / "docs" / "experiments" /
            "merge_numeric_bitwise_ab_2026-12-07.json")
EXPECTED_CASES = {"2d-aa", "2d-slbm", "3d-aa", "ax-ab", "ax-aa", "ax-slbm"}
# 2D/3D full SHA-256, ax 16-char prefix (as recorded in devlog 2026-12-05).
RECORDED_PREFIX = {
    "2d-aa": "63d418907c2a5a2c4332fcd62d72a2bfb77a702d8e6b50b17da3c0172751d0ad",
    "2d-slbm": "9c22e6cab934d8a152e39c53a71e45dc0738ff67d261a2b72f9a508d82e9990a",
    "3d-aa": "a33b63c04317e547d476750c5db1f0193cda32c68285995765609c5388e9fc76",
    "ax-ab": "6c3d0f0ca7305410",
    "ax-aa": "326f04e573a1470a",
    "ax-slbm": "20e554d8a9f7e88b",
}


def _verdict_builder(before, after):
    """Import the pure verdict builder without triggering Taichi at module load."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "merge_numeric_bitwise_ab",
        REPO / "scripts" / "experiments" / "merge_numeric_bitwise_ab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_report(before, after)


def test_stored_evidence_is_truthful():
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert data["verdict"] == "BITWISE_IDENTICAL"
    assert set(data["cases"]) == EXPECTED_CASES
    per = data["per_case"]
    assert set(per) == EXPECTED_CASES
    for case in EXPECTED_CASES:
        arm = per[case]
        assert arm["bitwise_equal"] is True, case
        assert arm["before"] and arm["after"] and arm["before"] == arm["after"], case
        # hash must still match the original devlog-recorded value (non-vacuous)
        rec = RECORDED_PREFIX[case]
        assert arm["after"].startswith(rec), (case, arm["after"][:16], rec)


def test_verdict_builder_has_teeth_on_hash_mismatch():
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    per = data["per_case"]
    before = {c: per[c]["before"] for c in EXPECTED_CASES}
    after = {c: per[c]["after"] for c in EXPECTED_CASES}
    assert _verdict_builder(before, after)["verdict"] == "BITWISE_IDENTICAL"
    # corrupt one arm -> verdict must flip to NO
    after["3d-aa"] = "0" * 64
    assert _verdict_builder(before, after)["verdict"] == "NO"


def test_verdict_builder_has_teeth_on_partial_case_set():
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    per = data["per_case"]
    before = {c: per[c]["before"] for c in EXPECTED_CASES}
    after = {c: per[c]["after"] for c in EXPECTED_CASES}
    after.pop("ax-ab")  # incomplete A/B
    assert _verdict_builder(before, after)["verdict"] == "NO"
