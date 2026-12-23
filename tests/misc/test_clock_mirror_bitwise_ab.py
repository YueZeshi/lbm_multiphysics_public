"""Gate the shipped clock mirror's durable bitwise A/B (R62/R68).

The mirror is default-ON: unlike the opt-in SLBM/ax folds, a divergence here
would silently shift every case's clock.  Its proof used to live in a
gitignored _tmp probe.  This gate makes sure the committed evidence is real
(four arms, the two known hashes) and that the verdict builder has teeth.
"""
import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "tests" / "docs" / "experiments" / "clock_mirror_bitwise_ab_2026-12-06.json"
SCRIPT = REPO / "scripts" / "experiments" / "clock_mirror_bitwise_ab.py"


def _load():
    spec = importlib.util.spec_from_file_location("clock_mirror_bitwise_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shipped_evidence_is_bitwise_in_both_precisions():
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert r["verdict"] == "BITWISE_IDENTICAL"
    assert set(r["arms"]) == {"f32", "f64"}
    for fp in ("f32", "f64"):
        a, b = r["arms"][fp]["mirror"], r["arms"][fp]["legacy"]
        assert a["sha256"] == b["sha256"]
        assert a["clock"] == b["clock"] == r["arms"][fp]["legacy"]["clock"]


def test_verdict_builder_rejects_a_differing_field():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(r["arms"])
    mutated["f32"]["legacy"]["sha256"] = "0" * 64
    try:
        mod.build_report(mutated, 20)
    except AssertionError:
        return
    raise AssertionError("build_report accepted a diverged f32 arm")


def test_verdict_builder_rejects_a_differing_clock():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(r["arms"])
    mutated["f64"]["legacy"]["clock"] = 0.0
    try:
        mod.build_report(mutated, 20)
    except AssertionError:
        return
    raise AssertionError("build_report accepted a diverged f64 clock")
