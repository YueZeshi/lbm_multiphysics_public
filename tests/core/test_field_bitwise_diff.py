"""Role: gate for scripts/experiments/field_bitwise_diff.py (DH-P0 / KDH-P0).

Callers: make test-fast; the arm designs 8.74.3 and 8.78.3 rely on this exit code.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
TOOL = SRC / "scripts" / "experiments" / "field_bitwise_diff.py"


def _frame(root, name, value):
    ckpt = Path(root) / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    np.savez(ckpt / name, TS_S=np.full((4, 4, 4), value, dtype=np.float32))


def _run(tmp_path, arm, base):
    return subprocess.run(
        [sys.executable, str(TOOL), "--arm", "ARM=%s" % arm, "--base", "BASE=%s" % base,
         "--t", "20", "--dt", "2.5e-3"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)


def test_identical_frames_pass(tmp_path):
    arm = tmp_path / "arm"
    base = tmp_path / "base"
    _frame(arm, "step_0008000.npz", 0.25)
    _frame(base, "step_0008000.npz", 0.25)
    cp = _run(tmp_path, arm, base)
    assert cp.returncode == 0, cp.stdout + cp.stderr
    assert "BITWISE PASS" in cp.stdout


def test_one_ulp_fails(tmp_path):
    arm = tmp_path / "arm"
    base = tmp_path / "base"
    _frame(arm, "step_0008000.npz", 0.25)
    _frame(base, "step_0008000.npz", np.nextafter(np.float32(0.25), np.float32(1.0)))
    cp = _run(tmp_path, arm, base)
    assert cp.returncode == 1, cp.stdout + cp.stderr
    assert "BITWISE FAIL" in cp.stdout
    assert "nonzero cells = 64 / 64" in cp.stdout


def test_missing_frame_is_no_teeth(tmp_path):
    arm = tmp_path / "arm"
    base = tmp_path / "base"
    _frame(arm, "step_0008000.npz", 0.25)
    base.mkdir()
    cp = _run(tmp_path, arm, base)
    assert cp.returncode == 2, cp.stdout + cp.stderr
    assert "NO TEETH" in cp.stdout


def test_tool_declares_its_contract():
    text = TOOL.read_text(encoding="utf-8")
    for token in ("Role:", "Callers:", "NO TEETH", "BITWISE"):
        assert token in text, "field_bitwise_diff.py lost %r" % token
