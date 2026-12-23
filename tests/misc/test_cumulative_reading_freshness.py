"""Gate: cumulative GPU speedups stay fresh w.r.t. their format's kernel tree.

Lives on the real repository: all three readings must be FRESH, and each
stored after_ref must actually be read from the evidence file. Teeth legs
prove the detector fires on a stale / ax-only-noise / ghost case.
"""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODPATH = REPO / "scripts/experiments/cumulative_reading_freshness.py"
spec = importlib.util.spec_from_file_location("cumulative_reading_freshness", MODPATH)
crf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crf)


def test_all_three_cumulative_readings_fresh():
    r = crf.check()
    assert r["verdict"] == "FRESH", r
    assert set(r["items"]) == {"2d", "3d", "ax"}, r
    for fmt, it in r["items"].items():
        assert it["ancestor_of_head"], (fmt, it)
        assert it["relevant_src_changes"] == [], (fmt, it)
        assert it["fresh"], (fmt, it)


def test_after_ref_is_read_from_evidence_not_hardcoded():
    """The detector compares after_ref to HEAD git ancestry, not a literal."""
    r = crf.check()
    # The 3d reading's after_ref predates the ax default commit; a hardcoded
    # "any src change" rule would mark it stale. The format-aware filter must
    # keep it fresh while still reading the real ref from the JSON.
    assert r["items"]["3d"]["after_ref"] == "dadf79c9c"
    assert r["items"]["3d"]["fresh"]


def test_teeth_on_stale_after_ref():
    """Point 2d at an ancestor with real 2d kernel changes -> STALE."""
    stale = dict(crf.READINGS)
    stale["2d"] = "tests/docs/experiments/gpu_onsite_2d_1024x512_ab_clock_mirror_2026-12-05.json"
    r = crf.check(readings=stale)
    assert r["items"]["2d"]["fresh"] is False, r
    assert r["verdict"] == "STALE_KERNEL_TREE", r


def test_teeth_on_ax_only_relevance_filter():
    """An ax-only file must be ignored for 2d/3d but counted for ax."""
    files = ["src/LBM/LBM_ax/_evolution.py", "src/LBM/util/ax_swap_fold.py",
             "src/LBM/LBM2D/_flow.py"]
    assert crf.relevant_changes(files, "2d") == ["src/LBM/LBM2D/_flow.py"]
    assert crf.relevant_changes(files, "3d") == ["src/LBM/LBM2D/_flow.py"]
    # for ax, every src file is relevant (incl. its own + the 2d file, shared risk)
    assert set(crf.relevant_changes(files, "ax")) == set(files)


def test_teeth_on_non_ancestor():
    """An after_ref outside HEAD's history is not fresh even with no src diff."""
    saved = crf.is_ancestor
    try:
        crf.is_ancestor = lambda *a, **k: False
        r = crf.check()
        assert r["verdict"] == "STALE_KERNEL_TREE", r
        assert all(not it["fresh"] for it in r["items"].values()), r
    finally:
        crf.is_ancestor = saved
