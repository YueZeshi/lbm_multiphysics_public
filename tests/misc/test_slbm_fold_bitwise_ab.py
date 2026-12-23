"""Gate the SLBM fold A/B verdict builder (R62/R68/R70).

The fold's "bitwise-identical" claim used to live only in a _tmp probe that
restarts lose; the evidence is now in tests/docs/experiments. This gate proves
the ruling is derived from four real arms (BGK/MRT x before/after), not from a
vacuous empty A/B, and that a single differing field flips the verdict.
"""
import copy
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "tests" / "docs" / "experiments" / "slbm_fold_bitwise_ab_2026-12-06.json"
SCRIPT = REPO / "scripts" / "experiments" / "slbm_fold_bitwise_ab.py"


def _load():
    spec = importlib.util.spec_from_file_location("slbm_fold_bitwise_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_real_evidence_is_bitwise_over_four_arms():
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert r["verdict"] == "BITWISE_IDENTICAL", r
    assert len(r["arms"]) == 4, r["arms"]
    assert set(r["per_collision"]) == {"bgk", "mrt"}
    for fields in r["per_collision"].values():
        assert set(fields) == {"rho", "v", "u_slbm"}
        assert all(f["bitwise_equal"] and f["max_abs_diff"] == 0.0 for f in fields.values())


def test_verdict_flips_on_one_differing_field():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    mutated = copy.deepcopy(r["per_collision"])
    mutated["mrt"]["u_slbm"]["bitwise_equal"] = False
    report = mod.build_report(r["arms"], mutated, "test")
    assert report["verdict"] == "NO"


def test_verdict_flips_on_partial_ab():
    mod = _load()
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    partial = copy.deepcopy(r["per_collision"])
    partial.pop("mrt")
    assert mod.build_report(r["arms"], partial, "test")["verdict"] == "NO"
