"""Guard the honest verdict on the ax loop-merge wall-clock A/B (R59/R60/R62/R68).

Two real runs (1.067x, 1.006x) disagreed and a noise-floor control with IDENTICAL
trees gave 0.926x (7.4% swing, zero code change). ax is host-bound, so under the
slow-lane CPU load the wall-clock ratio is unresolvable. This gate locks the
INCONCLUSIVE verdict and, critically, refuses any file that promotes a single
run's speedup to a claim -- teeth legs mutate each honesty dial.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "tests/docs/experiments/ax_loopmerge_wallclock_inconclusive_2026-12-07.json"


def _load():
    assert EVID.exists(), f"missing evidence: {EVID}"
    return json.loads(EVID.read_text(encoding="utf-8"))


def check(d):
    runs = d.get("runs", {})
    if not {"run1", "run2", "control"} <= set(runs):
        return False
    if d.get("verdict") != "INCONCLUSIVE_HOST_CONTENTION":
        return False
    if not (0.0 < d.get("noise_floor_abs", 0) < 0.20):
        return False  # control must show a real but <20% noise band
    real = d.get("real_speedups", [])
    if len(real) != 2 or not all(abs(r - 1.0) < d["noise_floor_abs"] for r in real):
        return False  # both real runs must sit inside the noise band
    # Every arm must still be GPU-clean (so the ONLY reason for INCONCLUSIVE is
    # host jitter, not a contaminated/finite/dead reading masquerading as noise).
    for k in runs:
        r = runs[k]
        if not all(v == "PASS" for v in r["thermal"]):
            return False
        if any(r["foreign"]):
            return False
        if not all(r["post_arm_idle"]) or not all(r["finite"]):
            return False
        if not all(u > 0 for u in r["peak_u"]):
            return False
    return True


def test_inconclusive_verdict_truthful():
    assert check(_load())


def test_teeth_reject_promoted_speedup():
    """Promoting run1's 1.067x to a claim must be rejected."""
    d = _load(); d["verdict"] = "GPU_ONSITE_EVIDENCE"
    assert not check(d)


def test_teeth_reject_missing_control():
    d = _load(); d["runs"].pop("control")
    assert not check(d)


def test_teeth_reject_real_run_outside_noise():
    """If a real run exceeded the noise band, INCONCLUSIVE would be dishonest."""
    d = _load(); d["real_speedups"] = [1.5, 1.0064]; d["runs"]["run1"]["speedup"] = 1.5
    assert not check(d)


def test_teeth_reject_contaminated_arm():
    d = _load(); d["runs"]["run1"]["foreign"] = ["99999"]
    assert not check(d)
