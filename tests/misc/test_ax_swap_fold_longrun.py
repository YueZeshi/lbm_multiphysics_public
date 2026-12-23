"""Gate for the long-run ax swap-fold R34 boundedness evidence.

Two legs:
  1. The stored evidence must exist, carry the right verdict, and every
     checkpoint's population must be bitwise-identical with bounded readout.
  2. TEETH: judge() must reject an amplifying readout diff (R34 amplification)
     and a population divergence -- so the verdict is not a vacuous constant.
"""
import json

from tests.harness import REPO, add_path

add_path()
from scripts.experiments import ax_swap_fold_longrun_ab as abmod  # noqa: E402

EVIDENCE = (REPO / "tests" / "docs" / "experiments"
            / "ax_swap_fold_longrun_ab_2026-12-07.json")


def _synthetic(checkpoints, live=True):
    return abmod.judge(checkpoints, live)


def _cp(pop_bw, rho_diff):
    fields = {}
    for n in abmod.POP_FIELDS:
        fields[n] = {"bitwise_equal": pop_bw, "max_abs_diff": 0.0}
    for n in abmod.READOUT_FIELDS:
        fields[n] = {"bitwise_equal": False, "max_abs_diff": rho_diff}
    return {"step": 0, "fields": fields}


def test_stored_evidence_bounded_and_bitwise():
    assert EVIDENCE.exists(), "missing long-run ax swap-fold evidence (R68)"
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert data["verdict"] == "R34_READOUT_BOUNDED_POPULATION_BITWISE"
    assert data["population_bitwise_all_checkpoints"] is True
    assert data["readout_bounded"] is True
    assert data["live_gradient"] is True
    cps = data["checkpoints"]
    assert len(cps) >= 5, "NO TEETH: too few checkpoints to test growth"
    # re-judge the stored checkpoints: must reproduce the verdict
    verdict, pop_ok, bounded, growth = abmod.judge(cps, data["live_gradient"])
    assert verdict == data["verdict"]
    assert pop_ok and bounded
    for name in abmod.READOUT_FIELDS:
        assert growth[name]["ratio"] <= abmod.GROWTH_TOL


def test_judge_has_teeth_against_amplification():
    # bounded: 1 ulp flat -> pass
    flat = [_cp(True, 3e-16) for _ in range(6)]
    assert _synthetic(flat)[0] == "R34_READOUT_BOUNDED_POPULATION_BITWISE"
    # amplifying readout: grows past the tolerance -> NO
    growing = [_cp(True, 1e-16 * (10 ** i)) for i in range(6)]
    v, _, bounded, growth = _synthetic(growing)
    assert v == "NO" and not bounded
    assert growth["rho"]["ratio"] > abmod.GROWTH_TOL
    # population divergence -> NO even if readout stays bounded
    diverge = [_cp(False, 3e-16) for _ in range(6)]
    v, pop_ok, _, _ = _synthetic(diverge)
    assert v == "NO" and not pop_ok
    # dead field -> NO (R70)
    assert _synthetic(flat, live=False)[0] == "NO"
