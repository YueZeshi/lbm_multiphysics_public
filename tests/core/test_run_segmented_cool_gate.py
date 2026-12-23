"""Gate: run_segmented's cooling gate must not deadlock on WDDM idle util."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "scripts" / "experiments" / "run_segmented.py"


def _load():
    assert SRC.is_file(), f"missing {SRC}"
    sys.path.insert(0, str(SRC.parent))
    spec = importlib.util.spec_from_file_location("run_segmented_under_test", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cooling_state_treats_low_power_as_idle():
    mod = _load()
    # A cool die drawing 3 W of idle desktop power is idle even though WDDM
    # reports 30 % utilization.gpu -- that is the defect this gate fixes.
    assert mod.cooling_state((50.0, 30.0, 3.0), 55.0, 5.0) == (True, True)


def test_cooling_state_still_blocks_a_busy_solver():
    mod = _load()
    assert mod.cooling_state((50.0, 95.0, 60.0), 55.0, 5.0) == (True, False)


def test_cooling_state_requires_a_cool_die():
    mod = _load()
    assert mod.cooling_state((80.0, 2.0, 20.0), 55.0, 5.0) == (False, True)


def test_missing_power_is_no_evidence():
    mod = _load()
    # An old driver that cannot report power must not open the idle gate.
    assert mod.cooling_state((50.0, 30.0, None), 55.0, 5.0) == (True, False)


def test_util_gate_failure_emits_one_named_warning():
    text = SRC.read_text(encoding="utf-8")
    assert "WARNING: die is cool" in text
    assert "--cool-util" in text
    # The warning must be emitted at most once per cooling wait.
    assert text.count("warned = True") == 1
    assert "power.draw" in text
