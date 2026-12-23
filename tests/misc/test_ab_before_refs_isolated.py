"""Gate: the queued GPU A/B before-refs still isolate their folds.

The two collectors hard-code before-refs (``29237b229^`` for the NEE/sync fold,
``364e47dd7`` for the SLBM fold). If a later edit makes a before-ref stale, the
72 h queued job would measure the wrong delta and report a misleading speedup.
This gate touches no GPU: pure git queries (R62/R68).
"""
from tests.harness import add_path

add_path("scripts", "experiments")

import ab_before_ref_audit as audit  # noqa: E402, N812
from chain_pending_gpu_abs import SLBM_BEFORE  # noqa: E402

# The three commits that touch the measured 2D AB path between aba088116 and HEAD.
# Only the NEE fold is on the AB+NEE-box path; the other two are SLBM- and
# AA/ET-only, so the NEE A/B still isolates the sync fold.
NEE_BEFORE = "29237b229^"
NEE_FOLD = "29237b229"


def test_nee_before_is_fold_parent():
    r = audit.check(NEE_BEFORE, NEE_FOLD, "refresh the boundary macros")
    assert r["before_is_fold_parent"], r
    assert r["subject_matches_fold"], r
    assert r["isolated"], r


def test_slbm_before_is_fold_parent():
    r = audit.check(SLBM_BEFORE, "dd9d87b85", "fold the SLBM")
    assert r["before_is_fold_parent"], r
    assert r["subject_matches_fold"], r
    assert r["isolated"], r


def test_nee_intervening_commits_do_not_touch_ab_path():
    """Commits between the NEE fold and HEAD must not change the AB+NEE path."""
    between = audit.git("log", "--format=%s", f"{NEE_FOLD}..HEAD",
                        "--", "src/LBM/LBM2D/_flow.py", "src/LBM/LBM2D/_boundary.py")
    subjects = [s for s in between.splitlines() if s.strip()]
    ab_path = [s for s in subjects if "SLBM" not in s and "AA/ET" not in s]
    assert ab_path == [], f"unexpected AB-path commit between fold and HEAD: {ab_path}"


def test_audit_has_teeth_on_stale_before():
    """Pointing before-ref at HEAD (not the fold parent) must break isolation."""
    r = audit.check("HEAD", "dd9d87b85", "fold the SLBM")
    assert not r["isolated"] and not r["before_is_fold_parent"], r
    r2 = audit.check(SLBM_BEFORE, "dd9d87b85", "unrelated subject marker")
    assert not r2["isolated"] and not r2["subject_matches_fold"], r2
