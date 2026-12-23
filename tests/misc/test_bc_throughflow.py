"""tests/misc/test_bc_throughflow.py

Role: gate the 3-D inlet "normal through-flow" judgement (`src/LBM/config/_bc_throughflow.py`).

Callers: `make lint` / `pytest tests/misc`, corpus gate after the README §7.22 audit.

Why: the archived 3-D twins put `boundaryCondition.down` = inlet with velocity `[0, 0, 0.01]`;
`down` is the y-normal face, so the normal inflow is exactly zero and the furnace has no through-flow
while ax has a 0.01 m/s axial inflow.  The defect was silent.  This gate keeps new configs from
repeating it: any 3-D config whose inlet sits on a face with a zero normal component must be listed
in `scripts/experiments/legacy_tangential_inlet_baseline.txt`, `--check-config` rejects it, and the
runtime logs it at ERROR level.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest
import yaml

from LBM.config._bc_throughflow import (
    FACE_NORMAL_AXIS_3D,
    baseline_key,
    baseline_path,
    inlet_sign_advice,
    inlet_throughflow_advice,
    load_baseline,
)

REPO = pathlib.Path(__file__).resolve().parents[2]


def _tracked_configs() -> list[pathlib.Path]:
    out = subprocess.run(
        ["git", "ls-files", "configs"], cwd=REPO, capture_output=True, text=True, encoding="utf-8"
    )
    if out.returncode != 0:
        pytest.skip("git is not available; the corpus gate needs `git ls-files configs`")
    paths = [REPO / line for line in out.stdout.splitlines() if line.endswith((".yaml", ".yml"))]
    assert len(paths) >= 100, f"corpus has NO TEETH: only {len(paths)} configs"
    return paths


def _is_3d(cfg: dict) -> bool:
    geom = (cfg.get("spaceControl") or {}).get("geometry")
    return isinstance(geom, (list, tuple)) and len(geom) == 3


def _offending_faces(cfg: dict) -> list[str]:
    """Return the inlet faces of a 3-D config that carry no normal velocity."""
    bad = []
    bc = cfg.get("boundaryCondition") or {}
    for face, spec in bc.items():
        flow = (spec or {}).get("flow") or {}
        if flow.get("type") != "inlet":
            continue
        if inlet_throughflow_advice(face, flow.get("velocity")) is not None:
            bad.append(face)
    return bad


def test_corpus_has_no_new_tangential_inlets():
    """Every 3-D config with a zero-normal inlet must be in the frozen legacy baseline."""
    baseline = load_baseline()
    scanned = 0
    offenders: dict[str, list[str]] = {}
    for path in _tracked_configs():
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - unparseable configs are other gates' business
            continue
        if not isinstance(cfg, dict) or not _is_3d(cfg):
            continue
        scanned += 1
        faces = _offending_faces(cfg)
        if faces:
            offenders[baseline_key(path)] = faces
    assert scanned >= 50, f"NO TEETH: only {scanned} 3-D configs read"
    assert len(offenders) >= 10, f"NO TEETH: only {len(offenders)} offenders found"
    unexpected = sorted(set(offenders) - baseline)
    assert not unexpected, (
        "3-D configs with a zero-normal inlet that are NOT in "
        f"{baseline_path().name}: {unexpected}. Move the inlet to the face whose normal follows the "
        "flow (forward/back for a z-axis tube) or give it a non-zero normal component."
    )
    stale = sorted(baseline - set(offenders))
    assert not stale, (
        f"{baseline_path().name} lists configs that are no longer offending (stale entries): {stale}"
    )


def test_baseline_entries_exist_and_are_tracked():
    baseline = load_baseline()
    missing = [key for key in baseline if not (REPO / key).is_file()]
    assert not missing, f"baseline lists files that do not exist: {missing}"


def test_advice_accepts_normal_inflow_and_rejects_tangential():
    assert inlet_throughflow_advice("down", [0.0, 0.01, 0.0]) is None
    assert inlet_throughflow_advice("forward", [0.0, 0.0, 0.01]) is None
    assert inlet_throughflow_advice("back", [0.0, 0.0, -0.02]) is None
    assert inlet_throughflow_advice("down", [0.0, 0.0, 0.01]) is not None
    assert inlet_throughflow_advice("left", [0.0, 0.01, 0.0]) is not None


def test_advice_text_names_face_axis_velocity_and_the_fix():
    msg = inlet_throughflow_advice("down", [0.0, 0.0, 0.01])
    assert msg is not None
    for token in (
        "boundaryCondition.down.flow.type",
        "down",
        "normal is y",
        "[0.0, 0.0, 0.01]",
        "ZERO y component",
        "closed furnace",
        "forward/back",
        "legacy_tangential_inlet_baseline.txt",
    ):
        assert token in msg, token


def test_2d_faces_are_not_judged():
    """2D has no z faces; the guard must not fire on the 2D/ax face names it does not know."""
    assert FACE_NORMAL_AXIS_3D.keys() == {"left", "right", "down", "up", "forward", "back"}
    for face in ("x-", "x+", "ax_inlet", "top"):
        assert inlet_throughflow_advice(face, [0.0, 0.0, 0.0]) is None


def test_detector_teeth_with_planted_config(tmp_path):
    """A planted 3-D config with a tangential inlet must be reported by the same helper."""
    cfg = {
        "spaceControl": {"geometry": [0.1, 0.1, 0.3]},
        "boundaryCondition": {
            "down": {"flow": {"type": "inlet", "velocity": [0.0, 0.0, 0.01]}},
            "forward": {"flow": {"type": "inlet", "velocity": [0.0, 0.0, 0.01]}},
        },
    }
    assert _is_3d(cfg)
    assert _offending_faces(cfg) == ["down"]
    assert baseline_key(tmp_path / "planted.yaml") not in load_baseline()


def _outward_faces(cfg: dict) -> list[str]:
    """Return the inlet faces of a 3-D config whose normal velocity points out of the domain."""
    bad = []
    bc = cfg.get("boundaryCondition") or {}
    for face, spec in bc.items():
        flow = (spec or {}).get("flow") or {}
        if flow.get("type") != "inlet":
            continue
        if inlet_sign_advice(face, flow.get("velocity")) is not None:
            bad.append(face)
    return bad


def test_corpus_has_no_outward_inlets():
    """No shipped 3-D config may prescribe an inlet that pushes out of the domain.

    No baseline exemption: an outward inlet is never a legitimate configuration (it stamps the
    inflow populations with the sign of an outflow and NaNs within a few thousand steps).
    """
    scanned = 0
    offenders: dict[str, list[str]] = {}
    for path in _tracked_configs():
        try:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(cfg, dict) or not _is_3d(cfg):
            continue
        scanned += 1
        faces = _outward_faces(cfg)
        if faces:
            offenders[baseline_key(path)] = faces
    assert scanned >= 50, f"NO TEETH: only {scanned} 3-D configs read"
    assert not offenders, f"3-D configs with an OUTWARD inlet (no baseline exempts these): {offenders}"


def test_sign_advice_accepts_inward_and_rejects_outward():
    # inward: left/down/forward need a POSITIVE normal component; right/up/back NEGATIVE.
    assert inlet_sign_advice("forward", [0.0, 0.0, 0.01]) is None
    assert inlet_sign_advice("back", [0.0, 0.0, -0.01]) is None
    assert inlet_sign_advice("left", [0.01, 0.0, 0.0]) is None
    assert inlet_sign_advice("right", [-0.01, 0.0, 0.0]) is None
    assert inlet_sign_advice("down", [0.0, 0.01, 0.0]) is None
    assert inlet_sign_advice("up", [0.0, -0.01, 0.0]) is None
    # outward: the exact 2026-11-14 defect (inlet on back carrying +z).
    msg = inlet_sign_advice("back", [0.0, 0.0, 0.01])
    assert msg is not None
    for token in ("boundaryCondition.back.flow.velocity", "OUT of the domain", "-z", "NaN"):
        assert token in msg, token
    assert inlet_sign_advice("forward", [0.0, 0.0, -0.01]) is not None
    # a zero normal component belongs to the through-flow check, not to this one
    assert inlet_sign_advice("down", [0.0, 0.0, 0.01]) is None
    # unknown / 2-D face names are not judged
    assert inlet_sign_advice("x-", [0.0, 0.0, 0.01]) is None


def test_validator_rejects_an_outward_inlet(tmp_path):
    """`--check-config` must exit non-zero for an outward inlet (end-to-end, not just the helper)."""
    src = REPO / "configs/park6_3d_2026-11-01/variants/T879_park6_3d_end20_dar1e07_axial20.yaml"
    assert src.is_file(), f"fixture missing: {src}"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["boundaryCondition"]["forward"]["flow"]["velocity"] = [0.0, 0.0, -0.01]
    planted = tmp_path / "outward_inlet.yaml"
    planted.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    out = subprocess.run(
        [sys.executable, str(REPO / "src/cli.py"), "-c", str(planted), "-k"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    blob = (out.stdout or "") + (out.stderr or "")
    assert out.returncode != 0, f"outward inlet was accepted (rc={out.returncode})\n{blob[-2000:]}"
    assert "OUT of the domain" in blob, blob[-2000:]
