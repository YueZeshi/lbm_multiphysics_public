"""Gate: authoritative slow-lane evidence covers the latest kernel edit (R65/R62).

No GPU is touched. Pure git + JSON, with a mutation leg that proves the gate
has teeth when the slow evidence tree is stale relative to a kernel commit.
"""

from scripts.experiments import slow_evidence_coverage as cov


def test_slow_evidence_covers_last_kernel_commit():
    r = cov.check()
    assert r["points_to_slow_evidence"], r
    assert r["slow_tree"], r
    assert r["covers_last_kernel"], r
    assert r["covered"] is True, r
    assert r["slow_modules"] == 4, r


def test_slow_evidence_has_a_verdict():
    r = cov.check()
    assert "PASS" in r["slow_verdict"] and "PRE_EXISTING_RED" in r["slow_verdict"], r


def test_tree_commit_parses_real_sha():
    assert cov.tree_commit("HEAD at 666b71851 (develop)") == "666b71851"
    assert cov.tree_commit("no sha here") is None


def test_gate_has_teeth_on_stale_slow_tree(monkeypatch):
    """A slow tree that predates the kernel commit must break coverage."""
    # 48899053e predates the last kernel commit 691aa04ee -> is_ancestor False.
    monkeypatch.setattr(cov, "SLOW_EVIDENCE", cov.REPO / "tests/docs/experiments/session_kernel_gates_consolidated_2026-12-06.json")
    # The consolidated file's own tree is e130074d0-era; its top-level 'tree' string
    # still names dac431542, which does NOT contain 691aa04ee as ancestor check target,
    # but the decisive leg is pointing slow_tree at a commit before the kernel edit.
    monkeypatch.setattr(cov, "tree_commit", lambda text: "48899053e")
    r = cov.check()
    assert r["covers_last_kernel"] is False, r
    assert r["covered"] is False, r
