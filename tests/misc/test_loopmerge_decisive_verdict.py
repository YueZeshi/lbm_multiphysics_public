"""Gate the decisive free-host loop-merge verdict and its significance recomputation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.harness import add_path

REPO = Path(__file__).resolve().parents[2]
add_path("scripts", "experiments")
from ab_significance import assess  # noqa: E402

EVIDENCE = REPO / "tests/docs/experiments/ax_loopmerge_wallclock_decisive_verdict_2026-12-07.json"


def _load():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_decisive_verdict_is_no_resolvable_gain():
    d = _load()
    assert d["verdict"] == "NO_RESOLVABLE_WALLCLOCK_GAIN"
    assert d["real_arm"]["speedup"] == pytest.approx(0.9958, abs=0.005)
    assert d["control_arm"]["speedup"] == pytest.approx(0.9718, abs=0.005)


def test_verdict_is_recomputed_from_stored_numbers():
    d = _load()
    sig = assess([d["real_arm"]["speedup"]], [d["control_arm"]["speedup"]])
    assert sig["verdict"] == d["significance"]["verdict"] == "UNRESOLVED"
    assert sig["noise_floor"] == d["significance"]["noise_floor"]


def test_no_resolvable_gain_means_do_not_land():
    d = _load()
    assert "DO NOT land the flag" in d["conclusion"]
    assert "kernel-profile fact" in d["conclusion"]


def test_teeth_cherry_pick_real_arm_would_resolve():
    """If someone swaps in run1's 1.067x, the significance flips to RESOLVED -- gate must catch the stored verdict."""
    d = _load()
    cherry = assess([1.0668], [d["control_arm"]["speedup"]])
    assert cherry["verdict"] == "RESOLVED"  # the temptation is real
    # stored verdict must NOT be one that credits this
    assert d["verdict"] != "WALLCLOCK_GAIN_RESOLVED"


def test_teeth_promoting_verdict_is_detected():
    """Mutation: flip stored verdict -> test_decisive_verdict must fail."""
    original = EVIDENCE.read_bytes()
    try:
        d = json.loads(original.decode("utf-8"))
        d["verdict"] = "WALLCLOCK_GAIN_RESOLVED"
        EVIDENCE.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(AssertionError):
            test_decisive_verdict_is_no_resolvable_gain()
    finally:
        EVIDENCE.write_bytes(original)
    assert hashlib.sha256(EVIDENCE.read_bytes()).hexdigest() == hashlib.sha256(original).hexdigest()
