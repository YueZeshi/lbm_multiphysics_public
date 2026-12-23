"""Gate: the ax swap-fold's 1-ulp readout diff is intrinsic, not reshuffle-able.

Two legs:
  1. Stored evidence says two top-level struct-fors cost two launches on both
     CPU and CUDA, so a second-loop codegen-neutral fold cannot save a launch.
  2. Teeth: a verdict flipper that changes the evidence to claim a save must be
     rejected by the same judge used by the A/B script.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "tests" / "docs" / "experiments" / "taichi_structfor_launch_count_2026-12-07.json"


def _judge(report: dict) -> str:
    arms_ok = all(a["two_loops_launches"] == 2 and a["one_loop_launches"] == 1
                  and a["exit_code"] == 0 for a in report["arms"])
    return "NO_CODEGEN_NEUTRAL_FOLD" if arms_ok else "INCONCLUSIVE"


def test_stored_evidence_says_two_structfors_are_two_launches():
    data = json.loads(EV.read_text(encoding="utf-8"))
    assert data["verdict"] == "NO_CODEGEN_NEUTRAL_FOLD"
    assert {a["arch"] for a in data["arms"]} == {"cpu", "cuda"}
    assert _judge(data) == data["verdict"]


def test_judge_has_teeth_against_a_false_save_claim():
    data = json.loads(EV.read_text(encoding="utf-8"))
    mutated = json.loads(json.dumps(data))  # deep copy
    mutated["arms"][0]["two_loops_launches"] = 1  # claim two loops fused into one
    assert _judge(mutated) == "INCONCLUSIVE"
    assert _judge(mutated) != data["verdict"]
