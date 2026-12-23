"""Gate: the segmented-leg seam detector must catch a restart break and stay quiet otherwise.

Why this gate exists
--------------------
A 150 s 3D pyrolysis leg cannot finish in one shot on this laptop (thermal watchdog blocks
at 83 C every ~18 s of physical time), so the acceptance numbers come from a leg driven by
``scripts/experiments/run_segmented.py``.  That makes "the seams did not break the state" a
precondition for citing any number from the leg -- and the 2026-11-20 corruption (a +39.5 K
one-sample jump at t = 17 s followed by NaN) is exactly what a broken seam looks like.

``scripts/experiments/segmented_seam_check.py`` implements the detector; this gate proves it
(a) fires on that step, (b) fires on a rewound timestamp and on a NaN tail, (c) *stays quiet*
on a smooth transient whose first samples carry the initial-condition spike (~57 K/s on
``TF_surface`` at t = 1 s), and (d) reports NO TEETH on an empty directory.  Without leg (c)
the detector would be unusable on real legs; without (a) it would be a no-op.
"""

from __future__ import annotations

from pathlib import Path

from tests.harness import add_path

add_path("scripts", "experiments")

import segmented_seam_check as sc  # noqa: E402


def _write(directory: Path, name: str, rows: list[tuple[float, float]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    lines = ['#,"LBM simulation: gate, dx=0.001, dt=0.0025"', f"t (s),{name}"]
    lines += [f"{t:.6e},{v:.10e}" for t, v in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _smooth(n: int = 60) -> list[tuple[float, float]]:
    """Accelerating transient of the shape the real 0.8 mm leg produced."""
    return [(float(i), 305.0 + 0.02 * i * i) for i in range(n)]


def test_detector_fires_on_a_restart_seam(tmp_path: Path) -> None:
    rows = [(t, v + (39.5 if i >= 20 else 0.0)) for i, (t, v) in enumerate(_smooth())]
    _write(tmp_path, "TS_center_point", rows)
    hits = sc.spikes(sc.read_series(tmp_path / "TS_center_point.csv"), "TS_center_point")
    assert hits, "a +39.5 K one-sample step must be flagged"
    assert any(abs(r) > 20.0 for _, _, r, _ in hits), f"residuals too small: {hits}"
    assert sc.check_dir(tmp_path) == 1


def test_detector_stays_quiet_on_a_startup_transient(tmp_path: Path) -> None:
    """The head of every real leg is an initial-condition transient, not a seam."""
    rows = [(float(i), 305.0 + 60.0 * i * i if i < 3 else 305.0 + 60.0 * 9 + 2.0 * (i - 3)) for i in range(40)]
    _write(tmp_path, "TF_surface_point", rows)
    assert sc.spikes(sc.read_series(tmp_path / "TF_surface_point.csv"), "TF_surface_point") == []
    assert sc.check_dir(tmp_path) == 0


def test_detector_fires_on_a_rewound_timestamp(tmp_path: Path) -> None:
    smooth = _smooth(40)
    _write(tmp_path, "TS_center_point", smooth[:20] + [smooth[19]] + smooth[20:])
    assert sc.check_dir(tmp_path) == 1


def test_detector_fires_on_a_nan_tail(tmp_path: Path) -> None:
    rows = _smooth(40)[:30] + [(float(i), float("nan")) for i in range(30, 40)]
    _write(tmp_path, "TS_center_point", rows)
    assert sc.check_dir(tmp_path) == 1


def test_empty_directory_is_no_teeth(tmp_path: Path) -> None:
    assert sc.check_dir(tmp_path) == 2


def test_self_test_entry_point_is_green() -> None:
    """The script own --self-test must be green (R62: the probing gate must probe)."""
    assert sc.self_test() == 0


def _ignition_pulse(n: int = 151) -> list[tuple[float, float]]:
    """Shape of the 879 K 3D leg: ~2 K/s ramp plus a 16 K/s pulse that turns over at t~139 s.

    That archival leg (``runs/park6_long/T879_3d300``) finished in one segment with zero
    restarts, so its 1.8-2.6 K/s curvature residuals are physics, not a seam.
    """
    import math

    return [(float(i), 305.0 + 2.0 * i + 45.0 * math.exp(-(((i - 139.0) / 4.0) ** 2))) for i in range(n)]


def test_detector_stays_quiet_on_a_fast_ignition_pulse(tmp_path: Path) -> None:
    _write(tmp_path, "TS_surface_point", _ignition_pulse())
    rows = sc.read_series(tmp_path / "TS_surface_point.csv")
    assert sc.spikes(rows, "TS_surface_point", skip_head=9) == [], "a 16 K/s physical pulse is not a seam"
    assert sc.check_dir(tmp_path, skip_head=9) == 0


def test_detector_still_fires_on_a_seam_riding_a_ramp(tmp_path: Path) -> None:
    """The scale-aware limit must not swallow a +39.5 K step just because rates are large."""
    rows = [(t, v + (39.5 if i >= 60 else 0.0)) for i, (t, v) in enumerate(_ignition_pulse())]
    _write(tmp_path, "TS_surface_point", rows)
    assert sc.check_dir(tmp_path, skip_head=9) == 1

