"""Gate the consolidated GPU speedup readout on synthetic evidence.

Role:
    Prove gpu_speedup_readout.assess refuses to credit a reading when any
    dial that can make it meaningless is missing: a contended verdict, a
    non-positive/non-finite speedup, or a vacuous git-ref A/B. No GPU needed.

Callers:
    make test-fast (misc suite); scripts/experiments/gpu_speedup_readout.py.
"""
import importlib.util
import pathlib

import pytest

_MOD = pathlib.Path(__file__).resolve().parents[2] / "scripts/experiments/gpu_speedup_readout.py"
_SPEC = importlib.util.spec_from_file_location("gpu_speedup_readout", _MOD)
readout = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(readout)


def _good():
    return {k: {"verdict": "GPU_ONSITE_EVIDENCE", "speedup": 1.2}
            for k in readout.ITEMS}


def _good_paths():
    return {k: "ARMS_DISTINGUABLE" for k in readout.ITEMS}


def test_all_good_readings_are_credited():
    report = readout.assess(_good(), _good_paths())
    assert report["overall"] == "ALL_TRUSTED"
    assert all(v["status"] == "TRUSTED" for v in report["items"].values())


@pytest.mark.parametrize("dial", ["verdict", "speedup", "path"])
def test_each_dial_has_teeth(dial):
    records, paths = _good(), _good_paths()
    if dial == "verdict":
        records["nee_sync_merge"]["verdict"] = "CONTENDED_OR_INVALID"
        key = "nee_sync_merge"
    elif dial == "speedup":
        records["nee_sync_merge"]["speedup"] = None
        key = "nee_sync_merge"
    else:
        paths["nee_sync_merge"] = "VACUOUS_AB"
        key = "nee_sync_merge"
    report = readout.assess(records, paths)
    assert report["overall"] == "REJECTED"
    assert "REJECTED" in report["items"][key]["reason"] or \
           report["items"][key]["status"] == "REJECTED"


def test_missing_evidence_is_pending_not_credited():
    records, paths = _good(), _good_paths()
    records["slbm_sync_fold"] = None
    report = readout.assess(records, paths)
    assert report["overall"] == "PENDING"
    assert report["items"]["slbm_sync_fold"]["status"] == "PENDING"


def test_path_dial_ignored_for_flag_kind():
    # ax_swap_fold toggles an import-time flag in one tree; the two arms are
    # distinct by construction, so a missing path verdict must not reject it.
    records, paths = _good(), _good_paths()
    paths["ax_swap_fold"] = None
    report = readout.assess(records, paths)
    assert report["items"]["ax_swap_fold"]["status"] == "TRUSTED"


def test_significance_separates_effect_from_validity():
    """A clean ~1% reading is TRUSTED (valid) but WITHIN_NOISE (not a gain).

    Uses the session's identity-tree control noise (|0.97178 - 1| = 0.0282)
    on the real stored speedups: nee/slbm land in the band, the three large
    effects clear it. significance must never change the TRUSTED status.
    """
    control_noise = 0.0282
    records = readout.load_records()
    report = readout.assess(records, _good_paths(), control_noise=control_noise)
    assert report["overall"] == "ALL_TRUSTED"
    assert report["items"]["nee_sync_merge"]["significance"] == "WITHIN_NOISE"
    assert report["items"]["slbm_sync_fold"]["significance"] == "WITHIN_NOISE"
    assert report["items"]["ax_swap_fold"]["significance"] == "RESOLVED"
    assert report["items"]["cumulative_base_to_head"]["significance"] == "RESOLVED"
    assert report["items"]["cumulative_3d_base_to_head"]["significance"] == "RESOLVED"
    assert report["items"]["cumulative_ax_base_to_head"]["significance"] == "RESOLVED"
    assert report["overall_significance"] == "MIXED"


def test_control_floor_uses_noisiest_arm():
    """The global floor must be the max across all control evidence files, so
    the host-bound ax control (~5%) cannot be hidden by a quieter 2D one."""
    noise = readout.load_control_noise()
    assert noise is not None
    # ax identity-tree control is 0.9490 -> 0.0510 noise; that must dominate.
    assert abs(noise - 0.051) < 1e-3


def test_no_control_never_promotes():
    """Without a control arm every effect is NO_CONTROL, none RESOLVED."""
    report = readout.assess(_good(), _good_paths(), control_noise=None)
    assert all(v["significance"] == "NO_CONTROL" for v in report["items"].values())
    assert report["overall_significance"] == "NO_CONTROL"


def test_significance_has_teeth_on_control_noise():
    """Inflating the noise floor must push a RESOLVED effect into WITHIN_NOISE."""
    small = readout.assess(_good(), _good_paths(), control_noise=0.02)
    huge = readout.assess(_good(), _good_paths(), control_noise=0.5)
    assert small["items"]["nee_sync_merge"]["significance"] == "RESOLVED"
    assert huge["items"]["nee_sync_merge"]["significance"] == "WITHIN_NOISE"


def test_items_point_at_existing_clean_evidence():
    """The four readout paths must exist on disk and be the clean 2026-12-07
    files, not the stale CONTENDED readings they replaced (R68/R87)."""
    import json
    for key, (rel, _kind) in readout.ITEMS.items():
        p = pathlib.Path(__file__).resolve().parents[2] / rel
        assert p.exists(), f"{key}: evidence file missing: {rel}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert rec.get("verdict") == "GPU_ONSITE_EVIDENCE", \
            f"{key}: stale/contended evidence at {rel}"
    assert "cumulative_base_to_head" in readout.ITEMS
    assert readout.ITEMS["cumulative_base_to_head"][1] == "merge"
