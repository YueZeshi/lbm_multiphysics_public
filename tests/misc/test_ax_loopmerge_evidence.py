"""Guard the ax ab_step_fluid two-loop->one-loop feasibility evidence (R62/R68).

Two durable artifacts must stay truthful:
  * ax_loopmerge_bitwise_2026-12-07.json: CPU six-field bitwise A/B;
  * ax_loopmerge_launch_count_2026-12-07.json: instrumented GPU launch count.

This gate checks the claims are present and self-consistent.  Mutation legs
flip a verdict / a launch count and require the check to reject (teeth).
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BITWISE = REPO / "tests/docs/experiments/ax_loopmerge_bitwise_2026-12-07.json"
LAUNCH = REPO / "tests/docs/experiments/ax_loopmerge_launch_count_2026-12-07.json"
FLOW = REPO / "src/LBM/LBM_ax/_flow.py"
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")

# The transform in scripts/experiments/ax_loopmerge_bitwise_ab.py only works if
# the shipped source still has the exact two top-level struct-fors it folds.
# Anchor lines mirror that script verbatim; if ab_step_fluid is refactored, the
# stored evidence goes stale and this gate must go red until the A/B is rerun.
MAIN_FOR = "        for i, j in self.LBM.rho:"
WALL_FOR = "        for j in range(self.LBM.nz):"
IW_LINE = "        iw = self.LBM.nr - 1"


def _load(p: Path) -> dict:
    assert p.exists(), f"missing evidence: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def check_bitwise(d: dict) -> bool:
    return (
        d.get("kind") == "ax_loopmerge_cpu_bitwise_ab"
        and d.get("verdict") == "BITWISE_IDENTICAL"
        and d.get("all_fields_bitwise_equal") is True
        and d.get("live_gradient") is True
        and set(d.get("per_field", {})) == set(FIELDS)
        and all(v["bitwise_equal"] and v["max_abs_diff"] == 0.0
                for v in d["per_field"].values())
        and d.get("swap_fold_flag", "").startswith("0")   # isolated from swap-fold
    )


def check_launch(d: dict) -> bool:
    return (
        d.get("kind") == "ax_loopmerge_gpu_launch_count"
        and d.get("verdict") == "LAUNCH_REDUCED_3_TO_1"
        and d.get("before_ab_step_fluid_launches") == 3
        and d.get("after_ab_step_fluid_launches") == 1
        and d.get("total_kernels", {}).get("before", d.get("before_total_kernels")) == 9
        and "instrumented" in d.get("note", "")
        and "NOT an absolute speedup" in d.get("note", "")
    )


def test_bitwise_evidence_truthful():
    assert check_bitwise(_load(BITWISE))


def test_launch_evidence_truthful():
    assert check_launch(_load(LAUNCH))


def test_teeth_reject_mutated_verdict():
    d = json.loads(BITWISE.read_text(encoding="utf-8"))
    d["verdict"] = "NO"
    assert not check_bitwise(d)


def test_teeth_reject_mutated_launch_count():
    d = json.loads(LAUNCH.read_text(encoding="utf-8"))
    d["after_ab_step_fluid_launches"] = 3   # claim no reduction
    assert not check_launch(d)


def test_teeth_reject_dead_field():
    d = json.loads(BITWISE.read_text(encoding="utf-8"))
    d["live_gradient"] = False
    assert not check_bitwise(d)


def source_matches_transform(text: str) -> bool:
    """True iff the shipped ab_step_fluid still has the two loops the transform folds."""
    lines = text.split("\n")
    try:
        start = next(i for i, l in enumerate(lines)
                     if l.strip() == "def ab_step_fluid(self):")
        main_for = next(i for i in range(start, len(lines)) if lines[i] == MAIN_FOR)
        wall_for = next(i for i in range(main_for, len(lines)) if lines[i] == WALL_FOR)
        iw_line = next(i for i in range(wall_for - 10, wall_for) if lines[i] == IW_LINE)
        end = next(i for i in range(wall_for, len(lines)) if lines[i].strip() == "@ti.kernel")
    except StopIteration:
        return False
    return start < main_for < iw_line < wall_for < end


def test_shipped_source_still_matches_transform():
    """The A/B evidence is only valid while the folded source keeps both loops (R65)."""
    assert FLOW.exists(), f"missing source: {FLOW}"
    assert source_matches_transform(FLOW.read_text(encoding="utf-8")), (
        "ab_step_fluid no longer has the two struct-fors the loop-merge transform "
        "assumes -- rerun scripts/experiments/ax_loopmerge_bitwise_ab.py before "
        "trusting the stored evidence")


def test_teeth_source_refactor_is_caught():
    """A refactor that removes the second loop must make the freshness leg fail."""
    text = FLOW.read_text(encoding="utf-8")
    mutated = text.replace(WALL_FOR, "        for j in range(self.LBM.nz):  # refactored")
    assert not source_matches_transform(mutated)
