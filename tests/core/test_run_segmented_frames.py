"""Gate: the segmented driver must not resume from a half-written checkpoint.

Why this gate exists
--------------------
2026-11-24: the 0.66 mm leg filled the D: drive.  Each frame is 645 MB and the
exporter writes `step_0002000.npz.tmp.npz` before renaming it, so a stop landed
mid-write left that temp file behind.  Two things then went wrong together:

* `glob("step_*.npz")` matches the temp file, and it sorts AFTER the real frame
  (`step_0002000.npz.tmp.npz` > `step_0002000.npz`), so it was picked as newest;
* the post-segment cleanup kept `sorted(...)[-1]` -- the temp file -- and deleted
  the good frame as "old".

The leg then "resumed" from a truncated archive and advanced no physical time
(`segment 2 rc=1 advanced nothing (step 2000 -> 2000.0); stall 1/2`).  This gate
pins the two rules that stop it: only `step_<digits>.npz` counts as a frame, and
only archives whose payload fits inside the file count as readable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.harness import add_path

add_path("scripts", "experiments")

import run_segmented as rs  # noqa: E402


def _frame(directory: Path, step: int, payload: int = 8) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step_{step:07d}.npz"
    np.savez(path, tLattice=np.float64(step), rho=np.zeros(payload, dtype=np.float32))
    return path


def test_a_complete_frame_is_accepted(tmp_path: Path):
    frame = _frame(tmp_path, 2000)
    assert rs.latest_ckpt(tmp_path) == frame


def test_a_temp_sibling_is_ignored_even_though_glob_sorts_it_newest(tmp_path: Path):
    frame = _frame(tmp_path, 2000)
    tmp = tmp_path / "step_0002000.npz.tmp.npz"
    np.savez(tmp, tLattice=np.float64(2000), rho=np.zeros(4, dtype=np.float32))

    raw = sorted(tmp_path.glob("step_*.npz"), reverse=True)
    assert raw[0] == tmp, "the temp file must sort first, else this leg has no teeth"
    assert rs.latest_ckpt(tmp_path) == frame


def test_a_torn_archive_is_rejected_and_purged(tmp_path: Path):
    good = _frame(tmp_path, 2000)
    torn = tmp_path / "step_0004000.npz"
    np.savez(torn, tLattice=np.float64(4000), rho=np.zeros(64, dtype=np.float32))
    data = torn.read_bytes()
    torn.write_bytes(data[: len(data) // 2])

    assert not rs.archive_is_complete(torn)
    assert rs.archive_is_complete(good)
    assert rs.latest_ckpt(tmp_path) == good

    partial = tmp_path / "step_0006000.npz.tmp.npz"
    partial.write_bytes(b"not a zip at all")
    assert rs.purge_partial_frames(tmp_path) == 1
    assert not partial.exists()
    assert rs.latest_ckpt(tmp_path) == good


def test_an_archive_without_tlattice_is_not_a_frame(tmp_path: Path):
    path = tmp_path / "step_0008000.npz"
    np.savez(path, rho=np.zeros(4, dtype=np.float32))
    assert rs.archive_is_complete(path)
    assert rs.latest_ckpt(tmp_path) is None
