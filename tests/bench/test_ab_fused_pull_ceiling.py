"""Gate for the fused-pull ceiling audit (scripts/bench/ab_fused_pull_prototype.py).

Two legs:
  1. The recorded evidence is the gradient-seed finding: schemes differ, the
     uniform-seed 1-ulp trap is documented, and the traffic ceiling is stated.
  2. The pure verdict builder classifies a large step-stable difference as
     SCHEMES_DIFFER_NOT_FUSABLE and a small stable one as equivalent -- the gate
     has teeth against flipping the verdict to claim equivalence.
"""
import importlib.util
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_EVIDENCE = _REPO / "tests" / "docs" / "experiments" / "ab_fused_pull_ceiling_2026-12-06.json"
_PROTO = _REPO / "scripts" / "bench" / "ab_fused_pull_prototype.py"


def _classify():
    spec = importlib.util.spec_from_file_location("ab_fused_pull_prototype", _PROTO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.classify


def test_evidence_records_negative_gradient_finding():
    assert _EVIDENCE.exists(), "fused-pull ceiling evidence is missing"
    data = json.loads(_EVIDENCE.read_text(encoding="utf-8"))
    assert data["verdict"] == "SCHEMES_DIFFER_NOT_FUSABLE"
    assert data["population_bytes_per_cell"] == {
        "two_pass": 144, "fused": 72, "ceiling": "2x",
    }
    # Gradient seed really was used: f differs by O(1e-2), not 1 ulp.
    assert data["fields"]["f"]["max_abs_diff"] > 1e-3
    assert "no-teeth" in data["note"]
    assert "NOT GPU evidence" in data["note"]


def test_verdict_builder_has_teeth():
    classify = _classify()
    ulp = 4.0 * 1.1920928955078125e-07  # spacing(1.0) for f32

    big = {"f": {"max_abs_diff": 0.1}, "rho": {"max_abs_diff": 0.2},
           "v": {"max_abs_diff": 0.05}}
    assert classify(big, big, ulp) == "SCHEMES_DIFFER_NOT_FUSABLE"

    small = {"f": {"max_abs_diff": ulp / 2}, "rho": {"max_abs_diff": ulp / 2},
             "v": {"max_abs_diff": ulp / 2}}
    assert classify(small, small, ulp) == "NUMERICALLY_EQUIVALENT_ULP"

    # A growing difference is never equivalent even when each frame is small.
    growing = {"f": {"max_abs_diff": ulp / 2}, "rho": {"max_abs_diff": ulp / 2},
               "v": {"max_abs_diff": ulp / 2}}
    grown = {"f": {"max_abs_diff": 10 * ulp}, "rho": {"max_abs_diff": 10 * ulp},
             "v": {"max_abs_diff": 10 * ulp}}
    assert classify(growing, grown, ulp) == "SCHEMES_DIFFER_NOT_FUSABLE"
