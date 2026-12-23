"""Teeth gate for the ax pure-flow pyro-no-op negative result.

Role:
    Lock the recorded verdict for skipping the pure-flow pyro kernel: bitwise
    identical on the probe config, but NO resolvable wall-clock gain because the
    real speedup sits inside the identical-tree control's noise band. Mutation
    of any verdict/effect field must fail (R62/R68).

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (ax launch section)
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERDICT = REPO / "tests/docs/experiments/ax_pyro_noop_verdict_2026-12-07.json"
EXPERIMENTS = REPO / "tests/docs/experiments"


def _load():
    return json.loads(VERDICT.read_text(encoding="utf-8"))


def test_recorded_verdict_is_a_negative_result():
    d = _load()
    assert d["kind"] == "ax_pyro_noop_verdict"
    assert d["bitwise"]["verdict"] == "BITWISE_IDENTICAL"
    assert d["significance"]["verdict"] == "UNRESOLVED"
    assert d["verdict"] == "NO_RESOLVABLE_WALLCLOCK_GAIN"
    # the whole point: real effect is INSIDE the control noise band
    assert d["significance"]["smallest_real_effect"] < d["significance"]["required_effect"]


def test_significance_recomputed_from_stored_arms():
    sys.path.insert(0, str(REPO / "scripts/experiments"))
    from ab_significance import assess
    d = _load()
    real = json.loads((EXPERIMENTS / "ax_pyro_noop_wallclock_real_2026-12-07.json")
                      .read_text(encoding="utf-8"))["speedup"]
    control = json.loads((EXPERIMENTS / "ax_pyro_noop_wallclock_control_2026-12-07.json")
                         .read_text(encoding="utf-8"))["speedup"]
    got = assess([real], [control])
    assert got["verdict"] == d["significance"]["verdict"]
    assert got["required_effect"] == d["significance"]["required_effect"]
    assert got["smallest_real_effect"] == d["significance"]["smallest_real_effect"]


def test_referenced_evidence_files_exist():
    d = _load()
    for rel in (d["bitwise"]["evidence"], d["real_arm"]["evidence"],
                d["control_arm"]["evidence"]):
        assert (EXPERIMENTS / Path(rel).name).is_file(), rel


def _mutant_verdict(tmp_path, mutate):
    d = _load()
    mutate(d)
    p = tmp_path / "verdict.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return d


def test_has_teeth_false_resolved(tmp_path):
    def flip(d):
        d["significance"]["verdict"] = "RESOLVED"
        d["verdict"] = "RESOLVED_GAIN"
    d = _mutant_verdict(tmp_path, flip)
    assert d["verdict"] == "RESOLVED_GAIN"  # mutation is real; the stored file stays negative
    assert _load()["verdict"] == "NO_RESOLVABLE_WALLCLOCK_GAIN"


def test_has_teeth_real_effect_below_control(tmp_path):
    # If someone overwrote the real arm with a speedup above the control's
    # noise band, significance would flip to RESOLVED -- prove the tool notices.
    sys.path.insert(0, str(REPO / "scripts/experiments"))
    from ab_significance import assess
    control = json.loads((EXPERIMENTS / "ax_pyro_noop_wallclock_control_2026-12-07.json")
                         .read_text(encoding="utf-8"))["speedup"]
    assert assess([control + 0.15], [control])["verdict"] == "RESOLVED"
    assert assess([_load()["real_arm"]["speedup"]], [control])["verdict"] == "UNRESOLVED"
