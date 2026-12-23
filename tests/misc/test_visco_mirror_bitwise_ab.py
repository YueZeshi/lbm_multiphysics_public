"""Gate: 3D SLBM visco host-mirror is bit-identical and its verdict has teeth.

Leg 1 reads the committed evidence (must be BITWISE_IDENTICAL, both fields
bitwise, liveness true). Legs 2-3 mutate the verdict in memory: a differing
field or a missing arm must flip the verdict to NO, so an empty/vacuous A/B
cannot be reported as a pass.
"""
import json
from pathlib import Path

from scripts.experiments.visco_mirror_bitwise_ab import build_report

EVIDENCE = (Path(__file__).resolve().parents[2] /
            "tests/docs/experiments/visco_mirror_bitwise_ab_2026-12-06.json")

_ARM = {
    "rho": [[1.0, 0.5], [0.25, 0.125]],
    "v": [[[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]],
          [[0.07, 0.08, 0.09], [0.10, 0.11, 0.12]]],
    "nu_used_lu": 1e-5, "nu_requested_lu": 1e-5,
}


def test_committed_evidence_is_bitwise_and_live():
    r = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert r["verdict"] == "BITWISE_IDENTICAL", r
    for fld in ("rho", "v"):
        assert r["fields"][fld]["bitwise_equal"] is True, r
        assert r["fields"][fld]["max_abs_diff"] == 0.0, r
    assert r["liveness"] is True, r
    assert r["nu_used_before"] == r["nu_used_after"] == 1e-5, r


def test_verdict_flips_on_a_differing_field():
    a = json.loads(json.dumps(_ARM))
    b = json.loads(json.dumps(_ARM))
    b["rho"][0][0] = 0.9  # one cell differs -> not bitwise
    assert build_report(a, b, "ref")["verdict"] == "NO"


def test_verdict_flips_on_a_missing_arm():
    a = json.loads(json.dumps(_ARM))
    b = json.loads(json.dumps(_ARM))
    del b["v"]  # missing arm -> NO, never a vacuous pass
    assert build_report(a, b, "ref")["verdict"] == "NO"
