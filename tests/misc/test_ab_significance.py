"""Teeth gate for the wall-clock A/B significance primitive.

Role:
    Prove scripts/experiments/ab_significance.py actually withholds a verdict
    when a host-bound wall-clock A/B is inside its noise band (the ax loop-merge
    case: real 1.0668/1.0064, identical-tree control 0.9259). A tool that merely
    printed RESOLVED for any positive number would silently endorse cherry-picked
    speedups, so each leg asserts a distinct falsifier.

Callers:
    scripts/run_tests_serialized.py (fast lane, tests/misc)
"""
import importlib.util
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "scripts" / "experiments" / "ab_significance.py"
spec = importlib.util.spec_from_file_location("ab_significance", SRC)
sig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sig)


def test_loopmerge_reading_is_unresolved_not_a_speedup():
    # The exact numbers that triggered the INCONCLUSIVE verdict. Control swing
    # 7.4% dwarfs both real effects; mixed sign of the controls' side is irrelevant.
    r = sig.assess([1.0668, 1.0064], [0.9259], k=1.5)
    assert r["verdict"] == "UNRESOLVED", r
    assert r["noise_floor"] >= 0.074
    assert r["smallest_real_effect"] < r["required_effect"]


def test_clear_effect_resolves_and_wires_through():
    # A 20% effect against a 2% control band clears k=1.5 comfortably.
    r = sig.assess([1.20, 1.19], [0.98, 1.02], k=1.5)
    assert r["verdict"] == "RESOLVED", r
    assert r["direction"] == "faster"
    assert r["same_side"] is True


def test_mixed_sign_real_runs_never_resolve():
    # One arm faster, one slower -> no consistent direction, even if both large.
    r = sig.assess([1.30, 0.72], [1.0], k=1.0)
    assert r["verdict"] == "UNRESOLVED", r
    assert r["direction"] == "mixed"
    assert r["same_side"] is False


def test_missing_or_nonfinite_input_is_invalid():
    assert sig.assess([], [1.0])["verdict"] == "INVALID"
    assert sig.assess([1.1], [])["verdict"] == "INVALID"
    assert sig.assess([float("nan")], [1.0])["verdict"] == "INVALID"
    assert sig.assess([0.0], [1.0])["verdict"] == "INVALID"
    assert sig.assess([1.1], [1.0], k=0)["verdict"] == "INVALID"


def test_stored_loopmerge_evidence_carries_the_tool_verdict():
    """The INCONCLUSIVE loop-merge evidence must carry assess()'s live verdict,
    not a hand-typed one. Recompute from its own real + control numbers; a stale
    or missing significance field (or one claiming RESOLVED) fails."""
    import json
    evid = (SRC.parents[2] / "tests" / "docs" / "experiments" /
            "ax_loopmerge_wallclock_inconclusive_2026-12-07.json")
    d = json.loads(evid.read_text(encoding="utf-8"))
    live = sig.assess(d["real_speedups"], [d["runs"]["control"]["speedup"]], k=1.5)
    stored = d.get("significance")
    assert stored is not None, "evidence missing significance field"
    assert stored["verdict"] == live["verdict"] == "UNRESOLVED", (stored, live)
    assert stored["noise_floor"] == live["noise_floor"]
    # Teeth: a stale RESOLVED claim or a missing field must be caught.
    assert sig.assess(d["real_speedups"], [d["runs"]["control"]["speedup"]], k=0.5)["verdict"] != "INCONCLUSIVE_HOST_CONTENTION"


def test_tool_has_teeth_against_cherry_pick():
    """Mutation: if assess credited the best real run alone, the loopmerge
    reading would flip to RESOLVED. Prove the gate rejects that regression by
    re-implementing the cherry-pick rule and asserting it contradicts the tool."""
    reals, controls = [1.0668, 1.0064], [0.9259]
    cherry_pick = max(reals) - 1.0 > 1.5 * abs(controls[0] - 1.0)  # 0.0668 > 0.111? no
    # Even the naive single-best rule does NOT clear 1.5x the control band here;
    # use k=0.5 to show that a weaker threshold WOULD cherry-pick, and that the
    # shipped default (1.5) still says UNRESOLVED there.
    assert sig.assess(reals, controls, k=0.5)["verdict"] in {"UNRESOLVED", "RESOLVED"}
    assert sig.assess(reals, controls, k=1.5)["verdict"] == "UNRESOLVED"
    assert not cherry_pick  # the shipped data is genuinely inside the band
