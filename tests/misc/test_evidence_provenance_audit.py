"""Gate: `evidence_provenance_audit.py` must catch mixed/ impossible probe headers.

The audit exists because a published table once contained legs from another caliper.
These three legs pin its behaviour on synthetic trees (the real `runs/` tree is
gitignored, so a gate that needs it would be silently skipped in CI).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "evidence_provenance_audit.py"
HEADER_AX = (
    '#,"LBM simulation: park3_T783_ax150_judge, dx=0.001, dt=0.0025, '
    "nx=27, ny=300, nz=300\"\n"
)
HEADER_3D = (
    '#,"LBM simulation: park6_T783_3d150_judge, dx=0.001, dt=0.0025, '
    "nx=53, ny=53, nz=300\"\n"
)


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root)],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT,
    )


def _leg(root: Path, caliper: str, tag: str, headers: list[str]) -> None:
    leg = root / "trees" / caliper / tag
    leg.mkdir(parents=True)
    for i, header in enumerate(headers):
        # The audit discovers legs through TS_surface_point.csv, so the first file must
        # carry that name; the rest are ordinary probes.
        name = "TS_surface_point.csv" if i == 0 else f"probe_{i}.csv"
        (leg / name).write_text(header + "0.0,1.0\n", encoding="utf-8")


def test_consistent_leg_passes(tmp_path: Path) -> None:
    _leg(tmp_path, "T783_ax150", "T783", [HEADER_AX, HEADER_AX])
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "failures: 0" in proc.stdout


def test_mixed_provenance_fails(tmp_path: Path) -> None:
    _leg(tmp_path, "T783_ax150", "T783", [HEADER_AX, HEADER_3D])
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert "mixed provenance" in proc.stdout


def test_wrong_geometry_fails(tmp_path: Path) -> None:
    # A 3D caliper must report 53x53x300; an ax header inside it is a swapped tree.
    _leg(tmp_path, "T783_3d150", "T783", [HEADER_AX])
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert "expected (53, 53, 300)" in proc.stdout


def test_empty_tree_has_no_teeth(tmp_path: Path) -> None:
    proc = _run(tmp_path)
    assert proc.returncode == 2
    assert "NO TEETH" in proc.stdout


@pytest.mark.parametrize("name", ["T783", "T879"])
def test_tag_must_carry_its_temperature(tmp_path: Path, name: str) -> None:
    header = HEADER_3D.replace("T783", "T999")
    _leg(tmp_path, f"{name}_3d150", name, [header])
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert "does not carry" in proc.stdout
