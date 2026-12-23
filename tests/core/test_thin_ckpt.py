"""Role: gate for scripts/experiments/thin_ckpt.py (never thin a leg into emptiness).

Callers: make test-fast. The 2026-11-28 incident (a 3 h leg lost to an unconditional thin)
is the reason these legs exist.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
TOOL = SRC / "scripts" / "experiments" / "thin_ckpt.py"


def _leg(root, steps):
    ckpt = Path(root) / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    for step in steps:
        np.savez(ckpt / ("step_%07d.npz" % step), TS_S=np.zeros(2, dtype=np.float32))
    return ckpt


def _run(ckpt, keep="0,20,50,150", extra=()):
    return subprocess.run(
        [sys.executable, str(TOOL), "--ckpt", str(ckpt), "--dt", "2.5e-3",
         "--keep", keep] + list(extra),
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)


def test_keeps_the_requested_frames_and_the_newest(tmp_path):
    steps = [0, 2000, 4000, 8000, 12000, 20000, 40000, 60000]
    ckpt = _leg(tmp_path, steps)
    cp = _run(ckpt)
    assert cp.returncode == 0, cp.stdout + cp.stderr
    left = sorted(os.path.basename(p) for p in ckpt.glob("step_*.npz"))
    assert left == ["step_0000000.npz", "step_0008000.npz", "step_0020000.npz", "step_0060000.npz"], cp.stdout
    assert "THINNED" in cp.stdout


def test_missing_target_deletes_nothing(tmp_path):
    steps = [4000, 6000, 8000, 12000]
    ckpt = _leg(tmp_path, steps)
    before = sorted(p.name for p in ckpt.glob("step_*.npz"))
    cp = _run(ckpt)
    assert cp.returncode == 2, cp.stdout + cp.stderr
    assert "NO TEETH" in cp.stdout and "nothing was deleted" in cp.stdout
    assert sorted(p.name for p in ckpt.glob("step_*.npz")) == before


def test_dry_run_deletes_nothing(tmp_path):
    steps = [0, 2000, 8000, 20000, 60000]
    ckpt = _leg(tmp_path, steps)
    cp = _run(ckpt, extra=["--dry-run"])
    assert cp.returncode == 0, cp.stdout + cp.stderr
    assert "DRY RUN" in cp.stdout
    assert len(list(ckpt.glob("step_*.npz"))) == len(steps)


def test_contract_is_declared():
    text = TOOL.read_text(encoding="utf-8")
    for token in ("Role:", "Callers:", "NO TEETH", "never delete the newest frame"):
        assert token in text, "thin_ckpt.py lost %r" % token

