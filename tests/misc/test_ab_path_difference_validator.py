"""Gate for the A/B path-difference validator (R62/R68/R70).

The validator must prove a merge A/B's two refs differ on a function the probe
actually executes. It must catch the session's real bug: a periodic fixture
measuring the NEE boundary fold was vacuous, and only caught by hand.
"""

import copy
import json
import pathlib
import subprocess
import sys

from tests.harness import REPO, add_path

add_path("scripts", "experiments")

import ab_path_difference_validator as validator  # noqa: E402, N812

EVIDENCE = REPO / "tests/docs/experiments/launch_merge_nee_sync_gpu_ab_2d_1024x512_v2_2026-12-06.json"


def _evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_real_nee_box_evidence_is_distinguishable():
    """The real v2 A/B (nee-box) must be distinguishable, not vacuous."""
    report = validator.validate_evidence(EVIDENCE)
    assert report["verdict"] == "ARMS_DISTINGUABLE", report
    on_path = {f"{p}::{n}" for p, n in validator.on_path_functions("ab", "nee-box")}
    changed = set(report["changed_functions"])
    assert "src/LBM/LBM2D/_flow.py::apply_boundary_model" in changed
    assert on_path & changed, "no on-path function changed"


def test_periodic_fixture_cannot_measure_nee_fold():
    """Historical bug: a periodic box never enters apply_boundary_model's NEE branch."""
    d = _evidence()
    d["bc"] = "periodic"
    tmp = pathlib.Path(__import__("tempfile").mkdtemp()) / "e.json"
    tmp.write_text(json.dumps(d), encoding="utf-8")
    report = validator.validate_evidence(tmp)
    assert report["verdict"] == "VACUOUS_AB", report
    assert "apply_boundary_model" not in json.dumps(report["on_path"])


def test_classify_has_teeth_on_empty_onpath_and_flip():
    """NO TEETH on an empty dial set; mutation of a real diff flips to VACUOUS."""
    assert validator.classify({"a::f": True}, "unknown-stream", "periodic") == "NO_TEETH"
    real = validator.validate_evidence(EVIDENCE)
    changed = {k: (k in real["changed_functions"]) for k in real["changed_functions"]}
    assert validator.classify(changed, "ab", "nee-box") == "ARMS_DISTINGUABLE"
    flipped = copy.deepcopy(changed)
    for k in flipped:
        flipped[k] = False
    assert validator.classify(flipped, "ab", "nee-box") == "VACUOUS_AB"


def test_extraction_is_live_and_cli_agrees():
    """Extractor must find real functions in both trees; CLI verdict == API."""
    before = validator.extract_functions("29237b229^")
    after = validator.extract_functions("3a82d199a")
    assert "src/LBM/LBM2D/_flow.py::apply_boundary_model" in before
    assert "src/LBM/LBM2D/_boundary.py::boundary_condition_nee" in after
    out = pathlib.Path(__import__("tempfile").mkdtemp()) / "out.json"
    rc = subprocess.run(
        [sys.executable, str(REPO / "scripts/experiments/ab_path_difference_validator.py"),
         "--evidence", str(EVIDENCE), "--out", str(out)],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert rc.returncode == 0, rc.stdout + rc.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "ARMS_DISTINGUABLE"


EVIDENCE_3D = REPO / "tests/docs/experiments/gpu_3d_cumulative_base_to_head_2026-12-07.json"


def test_real_3d_evidence_is_distinguishable():
    """The 3D cumulative A/B's two trees differ on the step/clock path the
    3D probe executes (format field routes the validator to LBM3D functions)."""
    report = validator.validate_evidence(EVIDENCE_3D)
    assert report["format"] == "3d"
    assert report["verdict"] == "ARMS_DISTINGUABLE", report
    on_path = {f"{p}::{n}" for p, n in
               validator.on_path_functions("ab", "periodic", "3d")}
    changed = set(report["changed_functions"])
    assert "src/LBM/LBM3D/_evolution.py::step" in changed
    assert on_path & changed, "no 3D on-path function changed"


def test_3d_classify_has_teeth_and_is_format_scoped():
    """3D dial names real functions; flipping all diffs -> VACUOUS; and the
    2D-only dial must not accidentally validate a 3D path (format scoping)."""
    report = validator.validate_evidence(EVIDENCE_3D)
    changed = {k: (k in report["changed_functions"])
               for k in report["changed_functions"]}
    assert validator.classify(changed, "ab", "periodic", "3d") == "ARMS_DISTINGUABLE"
    flipped = {k: False for k in changed}
    assert validator.classify(flipped, "ab", "periodic", "3d") == "VACUOUS_AB"
    # The 3D on-path set references the 3D file, never the 2D flow file.
    on_path_3d = [p for p, _n in validator.on_path_functions("ab", "periodic", "3d")]
    assert on_path_3d and all(p == "src/LBM/LBM3D/_evolution.py" for p in on_path_3d)
