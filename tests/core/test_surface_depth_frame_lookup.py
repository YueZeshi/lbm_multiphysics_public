"""Gate: surface_depth_profile finds frames in the run dir or its ckpt sub dir.

Role: the depth-profile tool is used to convert a surface reading to a fixed depth, and
audit 5.230 leaned on it for the 150 s equal-depth table. Its frame lookup used to glob only
the directory it was handed, so passing `runs/<leg>` (the natural argument) failed with
`no checkpoint under runs/<leg>` while the frames sat in `runs/<leg>/ckpt`. That failure text
reads like "the leg has no frame", which is exactly the confusion R16 forbids.
Callers: scripts/experiments/surface_depth_profile.py (imported here), audit 5.230.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.harness import add_path

add_path("scripts", "experiments")

import surface_depth_profile as sdp  # noqa: E402


def _write_frame(path: Path, t_lattice: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tLattice=np.array([t_lattice], dtype=np.float64))


def test_finds_frame_in_ckpt_subdir_from_run_dir(tmp_path):
    _write_frame(tmp_path / "ckpt" / "step_0060000.npz", 60000.0)
    path, stamp = sdp.find_frame(tmp_path, 150.0, 2.5e-3, 0.5)
    assert path.name == "step_0060000.npz"
    assert stamp == pytest.approx(150.0)


def test_finds_frame_when_handed_the_ckpt_dir(tmp_path):
    _write_frame(tmp_path / "ckpt" / "step_0060000.npz", 60000.0)
    path, stamp = sdp.find_frame(tmp_path / "ckpt", 150.0, 2.5e-3, 0.5)
    assert path.name == "step_0060000.npz"
    assert stamp == pytest.approx(150.0)


def test_picks_the_nearest_frame(tmp_path):
    _write_frame(tmp_path / "ckpt" / "step_0040000.npz", 40000.0)  # 100 s
    _write_frame(tmp_path / "ckpt" / "step_0060000.npz", 60000.0)  # 150 s
    path, stamp = sdp.find_frame(tmp_path, 148.0, 2.5e-3, 5.0)
    assert path.name == "step_0060000.npz"
    assert stamp == pytest.approx(150.0)


def test_missing_frames_names_both_paths(tmp_path):
    with pytest.raises(SystemExit) as exc:
        sdp.find_frame(tmp_path, 150.0, 2.5e-3, 0.5)
    msg = str(exc.value)
    assert "ckpt" in msg and str(tmp_path) in msg


def test_frames_without_tlattice_are_counted_not_silent(tmp_path):
    (tmp_path / "ckpt").mkdir(parents=True)
    np.savez(tmp_path / "ckpt" / "step_0060000.npz", TS_S=np.zeros((2, 2)))
    with pytest.raises(SystemExit) as exc:
        sdp.find_frame(tmp_path, 150.0, 2.5e-3, 0.5)
    msg = str(exc.value)
    assert "1 frame(s), 0 with tLattice" in msg
