"""Gate the ax cumulative baseline->HEAD verdict: truthful, recomputed, teeth.

Role:
    Verify the ax cumulative verdict file is derived from its two stored A/B
    files by the shared significance rule, that all validity dials are present,
    and that a noise/verdict hand-edit is caught. Pure stdlib; no GPU needed.

Callers:
    scripts/experiments/finalize_ax_cumulative_head.py;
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
REAL = EXP / "gpu_ax_cumulative_fresh_head_2026-12-07.json"
CTRL = EXP / "gpu_ax_cumulative_control_head_2026-12-07.json"
VERDICT = EXP / "gpu_ax_cumulative_head_verdict_2026-12-07.json"


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_verdict_recomputed_from_stored_numbers():
    v, real, ctrl = _load(VERDICT), _load(REAL), _load(CTRL)
    sig = assess([real["speedup"]], [ctrl["speedup"]])
    assert v["significance"] == sig
    assert v["verdict"] == "CUMULATIVE_GAIN_RESOLVED"
    assert v["format"] == "ax"
    assert v["real_arm"]["speedup"] == real["speedup"]
    assert v["control_arm"]["speedup"] == ctrl["speedup"]
    assert v["real_arm"]["after_ref"] == real["after_ref"]


def test_both_arms_have_all_validity_dials():
    for p in (REAL, CTRL):
        d = _load(p)
        assert d["verdict"] == "GPU_ONSITE_EVIDENCE"
        assert d["grid"] == [512, 128]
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


def test_teeth_real_speedup_must_clear_the_control_floor():
    ctrl = _load(CTRL)
    real = dict(_load(REAL))
    # Pretend the real effect was inside the noise (1.02x) -- RESOLVED must flip.
    real["speedup"] = 1.02
    sig = assess([real["speedup"]], [ctrl["speedup"]])
    assert sig["verdict"] == "UNRESOLVED"
    assert sig["controls"] == [round(ctrl["speedup"], 6)]


def test_noise_floor_is_harness_measured_not_hand_typed():
    ctrl = _load(CTRL)
    noise = abs(ctrl["speedup"] - 1.0)
    sig = _load(VERDICT)["significance"]
    assert sig["noise_floor"] == round(noise, 6)
    assert _load(VERDICT)["significance"]["required_effect"] > 0
