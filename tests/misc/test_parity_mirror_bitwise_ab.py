"""Gate the default-ON parity/even-step mirror's durable bitwise A/B (R62/R68).

The AA/ET step parity (5c5678bdc) and ax clock/phase/counter (ef7965ebd) are
default-ON: a divergence would silently shift every run. Their proofs used to
live in gitignored _tmp probes. This gate checks the committed six-case A/B
(before/after/recorded hashes) and that the verdict builder has teeth.
"""
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "tests" / "docs" / "experiments" / "parity_mirror_bitwise_ab_2026-12-06.json"
SCRIPT = REPO / "scripts" / "experiments" / "parity_mirror_bitwise_ab.py"


def _load():
    spec = importlib.util.spec_from_file_location("parity_mirror_bitwise_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shipped_six_case_ab_is_bitwise_identical():
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert r["verdict"] == "BITWISE_IDENTICAL"
    assert set(r["per_case"]) == {"2d-aa", "2d-slbm", "3d-aa",
                                  "ax-ab", "ax-aa", "ax-slbm"}
    for entry in r["per_case"].values():
        assert entry["before"] == entry["after"]
        assert entry["bitwise_equal"] is True


def test_verdict_builder_rejects_a_diverged_arm():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    before = {k: v["before"] for k, v in r["per_case"].items()}
    after = {k: v["after"] for k, v in r["per_case"].items()}
    rec = {k: v["recorded"] for k, v in r["per_case"].items()}
    after["2d-aa"] = "0" * 64
    assert mod.build_report(before, after, rec)["verdict"] == "NO"


def test_verdict_builder_rejects_a_missing_case():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    before = {k: v["before"] for k, v in r["per_case"].items()}
    after = {k: v["after"] for k, v in r["per_case"].items()}
    rec = {k: v["recorded"] for k, v in r["per_case"].items()}
    del after["ax-slbm"]
    assert mod.build_report(before, after, rec)["verdict"] == "NO"
