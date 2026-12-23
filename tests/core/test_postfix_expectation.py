"""Gate for the post-fix projection (audit 5.54).

The projection decides whether the face-flux rewrite is worth a 20-hour leg campaign, so its
arithmetic and its verdict wording are pinned: a ratio near 1 must read as "worth it", a
ratio that crosses 1 must read as "the fix overshoots, re-derive the criteria".
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "postfix_expectation.py"
AX_1MM = REPO / "runs" / "_axprobe" / "T783_ax150_eqdepth" / "ckpt"
TD_1MM = REPO / "runs" / "park6_six" / "T783_3d150" / "ckpt"


@pytest.fixture(scope="module")
def fx():
    spec = importlib.util.spec_from_file_location("postfix_expectation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _leg(d_e, booked, gap, span=150.0, t0=0.0, t1=150.0):
    """One synthetic leg in the shape totals() returns (rates derived from the span)."""
    return dict(dE=d_e, booked=booked, gap=gap, span=span, t0=t0, t1=t1,
                dE_rate=d_e / span, booked_rate=booked / span, gap_rate=gap / span,
                share=100.0 * gap / max(abs(d_e), 1e-30), frames=7)


def test_ratios_use_rates_not_sums(fx):
    """Two legs with different spans must compare per second, not per leg."""
    ax = _leg(2567.90, 1393.97, 1173.93, span=150.1)
    td = _leg(2685.83, 1235.86, 1449.96, span=150.1)
    r = fx.ratios(ax, td)
    assert abs(r["dE"] - 2685.83 / 2567.90) < 1e-9
    assert abs(r["postfix"] - 1235.86 / 1393.97) < 1e-9
    assert r["postfix"] < 1.0 < r["dE"]      # the overshoot signature


def test_the_overshoot_verdict_is_named(fx):
    """3D warmer now, cooler after the fix: the wording must say the criteria need re-deriving."""
    ax = _leg(2567.90, 1393.97, 1173.93, span=150.1)
    td = _leg(2685.83, 1235.86, 1449.96, span=150.1)
    text = chr(10).join(fx.format_report(ax, td, fx.ratios(ax, td), 1.0e-3))
    assert "OVERSHOOTS" in text
    assert "re-derived, not just re-run" in text
    assert "0.887" in text


def test_no_sign_change_reads_as_not_closing(fx):
    """Both sides warmer/cooler together: the leak is not the carrier, say so."""
    ax = _leg(100.0, 40.0, 60.0)
    td = _leg(90.0, 24.0, 66.0)   # 3D already the cooler side: no sign change to report
    text = chr(10).join(fx.format_report(ax, td, fx.ratios(ax, td), 1.0e-3))
    assert "does not close the gap" in text
    assert "OVERSHOOTS" not in text


def test_mismatched_windows_are_downgraded(fx):
    """A 25 s window against a 6 s window is not a ratio; the report must say so."""
    ax = _leg(291.07, 208.96, 82.11, span=25.0, t0=125.0, t1=150.1)
    td = _leg(60.11, 31.31, 28.80, span=6.0, t0=144.1, t1=150.1)
    text = chr(10).join(fx.format_report(ax, td, fx.ratios(ax, td), 8.0e-4))
    assert "WARNING: windows differ" in text
    assert "indicative only -- align the windows" in text


def test_missing_arguments_are_no_teeth(fx, capsys):
    assert fx.main([]) == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_a_mesh_mismatch_is_refused(fx, capsys):
    rc = fx.main(["--ax", str(AX_1MM) + ":0.001", "--td", str(TD_1MM) + ":0.0008"])
    assert rc == 2
    assert "different meshes" in capsys.readouterr().out


@pytest.mark.skipif(not (AX_1MM.is_dir() and TD_1MM.is_dir()), reason="archived 1.0 mm legs absent")
def test_the_real_pair_reproduces_the_audit_numbers(fx, capsys):
    """The archived 1.0 mm pair must still read 1.002 / 0.887 / OVERSHOOTS (5.57)."""
    assert fx.main(["--ax", str(AX_1MM) + ":0.001", "--td", str(TD_1MM) + ":0.001"]) == 0
    out = capsys.readouterr().out
    assert "dE 1.002" in out and "booked 0.887" in out and "gap 1.152" in out, out
    assert "OVERSHOOTS" in out
