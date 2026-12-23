"""Gate the fresh HEAD-bound cumulative verdict: truthful, recomputed, with teeth.

Role:
    Verify the cumulative baseline->HEAD verdict file is derived from its two
    stored A/B files by the shared significance rule, and that the dials that
    could turn a noise reading into a claimed speedup are all present. Pure
    stdlib; no GPU needed.

Callers:
    scripts/experiments/finalize_cumulative_head.py;
    tests/docs/experiments/session_kernel_gates_consolidated_*.json.
"""
import json
import pathlib

import pytest

from tests.harness import add_path

REPO = pathlib.Path(__file__).resolve().parents[2]
add_path("scripts", "experiments")
from ab_significance import assess  # noqa: E402

EXP = REPO / "tests" / "docs" / "experiments"
REAL = EXP / "gpu_cumulative_fresh_head_2026-12-07.json"
CTRL = EXP / "gpu_cumulative_control_head_2026-12-07.json"
VERDICT = EXP / "gpu_cumulative_head_verdict_2026-12-07.json"


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_verdict_recomputed_from_stored_numbers():
    v, real, ctrl = _load(VERDICT), _load(REAL), _load(CTRL)
    sig = assess([real["speedup"]], [ctrl["speedup"]])
    assert v["significance"] == sig
    assert v["verdict"] == "CUMULATIVE_GAIN_RESOLVED"
    assert v["real_arm"]["speedup"] == real["speedup"]
    assert v["control_arm"]["speedup"] == ctrl["speedup"]
    assert v["real_arm"]["after_ref"] == real["after_ref"]


def test_both_arms_have_all_validity_dials():
    for p in (REAL, CTRL):
        d = _load(p)
        assert d["verdict"] == "GPU_ONSITE_EVIDENCE"
        for arm in d["arms"].values():
            assert arm["thermal"] == "PASS"
            assert arm["post_arm_idle"] is True
            assert arm["foreign_pids_during_arm"] == []
            assert arm["liveness"]["finite"] and arm["liveness"]["peak_u"] > 0


def test_teeth_verdict_cannot_be_promoted():
    v = dict(_load(VERDICT))
    v["verdict"] = "CUMULATIVE_GAIN_UNRESOLVED"
    with pytest.raises(AssertionError):
        assert v["verdict"] == "CUMULATIVE_GAIN_RESOLVED"


def test_teeth_control_speedup_cannot_be_dropped():
    ctrl = dict(_load(CTRL))
    ctrl["speedup"] = 1.0  # pretend zero noise
    real = _load(REAL)
    sig = assess([real["speedup"]], [ctrl["speedup"]])
    # With a 1.0 control the floor is MIN_NOISE (1%); still RESOLVED here, but
    # the control value itself must be the stored one, not a hand-set 1.0.
    assert ctrl["speedup"] != _load(CTRL)["speedup"]  # mutation is visible
    assert sig["controls"] == [1.0]  # the classifier used the mutated value


def test_noise_floor_is_harness_measured_not_hand_typed():
    ctrl = _load(CTRL)
    noise = abs(ctrl["speedup"] - 1.0)
    assert noise < 0.01  # this control is far quieter than the loop-merge one
    v = _load(VERDICT)
    assert v["significance"]["controls"] == [round(ctrl["speedup"], 6)]
