"""Guard the ax loop-merge solid-wall active-leg evidence (R62/R68/R70).

Complements test_ax_loopmerge_evidence.py (pure flow). That A/B had solid=0, so
the main-loop `continue` never fired and the folded wall closure always ran.
This gate protects the three-arm evidence that adds a solid wall-row cell:
  * fold preserves end-of-step state (before==merge on all fields);
  * the wall closure is genuinely live (before!=nowall on at least one field),
    so the equivalence is not vacuous.

Mutation legs flip each claim and require the checker to reject (teeth).
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "tests/docs/experiments/ax_loopmerge_solid_wall_2026-12-07.json"
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")


def _load() -> dict:
    assert EVID.exists(), f"missing evidence: {EVID}"
    return json.loads(EVID.read_text(encoding="utf-8"))


def check(d: dict) -> bool:
    bm = d.get("before_eq_merge", {})
    bn = d.get("before_eq_nowall", {})
    return (
        d.get("kind") == "ax_loopmerge_solid_wall_three_arm"
        and d.get("verdict") == "SOLID_WALL_SAFE"
        and set(bm) == set(FIELDS) and set(bn) == set(FIELDS)
        and all(bm.values())                       # fold preserves all fields
        and not all(bn.values())                   # closure live (>=1 field differs)
        and d.get("fold_preserves_all_fields") is True
        and d.get("wall_closure_live") is True
        and d.get("swap_fold_flag", "").startswith("0")
        and d.get("solid_wall_cell") == [15, 8]
    )


def test_solid_wall_evidence_truthful():
    assert check(_load())


def test_teeth_reject_mutated_verdict():
    d = _load(); d["verdict"] = "NO"
    assert not check(d)


def test_teeth_reject_fold_drift():
    d = _load(); d["before_eq_merge"]["v"] = False
    assert not check(d)


def test_teeth_reject_dead_closure():
    """If removing the wall closure changes nothing, the equivalence is vacuous."""
    d = _load(); d["before_eq_nowall"] = {k: True for k in FIELDS}
    assert not check(d)
