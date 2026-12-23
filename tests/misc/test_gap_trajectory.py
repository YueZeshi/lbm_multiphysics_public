"""Role: gates for scripts/experiments/gap_trajectory.py (no teeth without data).

Callers: pytest (default lane).  Synthetic trees only — the real ones are machine state.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "gap_trajectory", _REPO / "scripts" / "experiments" / "gap_trajectory.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_mod = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("gap_trajectory", _mod)
_SPEC.loader.exec_module(_mod)


def _leg(tree: Path, surf: list[tuple[float, float]], cent: list[tuple[float, float]]) -> None:
    tree.mkdir(parents=True, exist_ok=True)
    for name, rows in (("TS_surface_point", surf), ("TS_center_point", cent)):
        body = "\n".join(f"{t:.6e},{v:.10e}" for t, v in rows)
        (tree / f"{name}.csv").write_text(body + "\n", encoding="utf-8")


def test_gap_is_printed_in_order(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _leg(root / "T633_ax150" / "T633", [(5.0, 300.0), (30.0, 400.0)], [(5.0, 300.0), (30.0, 305.0)])
    _leg(root / "T633_3d150" / "T633", [(5.0, 301.0), (30.0, 402.0)], [(5.0, 300.0), (30.0, 305.5)])
    assert _mod.main(["--root", str(root), "--tags", "T633"]) == 0
    out = _mod.__dict__  # noqa: F841 - keep the module alive for readers
    # the printed series must contain both deltas, in ascending time order
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        _mod.main(["--root", str(root), "--tags", "T633"])
    text = buf.getvalue()
    assert "5s +1.00" in text
    assert "30s +2.00" in text
    assert "30s +0.50" in text
    assert text.index("5s +1.00") < text.index("30s +2.00")


def test_single_incomplete_pair_has_no_teeth(tmp_path: Path) -> None:
    """Nothing could be compared at all -> exit 2, not a silent success."""

    root = tmp_path / "runs"
    _leg(root / "T633_ax150" / "T633", [(30.0, 400.0)], [(30.0, 305.0)])
    assert _mod.main(["--root", str(root), "--tags", "T633"]) == 2


def test_one_complete_and_one_missing_exits_one(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _leg(root / "T633_ax150" / "T633", [(30.0, 400.0)], [(30.0, 305.0)])
    _leg(root / "T633_3d150" / "T633", [(30.0, 402.0)], [(30.0, 305.5)])
    assert _mod.main(["--root", str(root), "--tags", "T633", "T688"]) == 1


def test_missing_root_has_no_teeth(tmp_path: Path) -> None:
    assert _mod.main(["--root", str(tmp_path / "nope"), "--tags", "T633"]) == 2


def test_no_pairs_at_all_has_no_teeth(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    assert _mod.main(["--root", str(root), "--tags", "T879"]) == 2
