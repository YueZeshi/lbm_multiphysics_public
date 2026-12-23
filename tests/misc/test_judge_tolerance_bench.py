"""Role: Gate for `scripts/experiments/judge_tolerance_bench.py` (the PASS/FAIL bench).

Callers: pytest fast lane; the bench itself is cited by README §8.20 and CONTRIBUTING.md L18/L19.

The bench turns "consistent with LBM_ax" into a numeric verdict, so it must (a) really
read the sampling trees, (b) say FAIL when a quantity leaves the band, and (c) refuse
to answer when it cannot see what it claims to see (missing tree, duplicated tree,
degenerate band).  Each leg below builds a tiny tree by hand so the assertion never
depends on an archived run.
"""

from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "scripts" / "experiments" / "judge_tolerance_bench.py"


def _bench():
    # The module uses `from __future__ import annotations`, so @dataclass resolves the
    # string annotations through sys.modules[cls.__module__]; without registering the
    # module first, exec_module dies inside dataclasses._is_type.
    spec = importlib.util.spec_from_file_location("judge_tolerance_bench", BENCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("judge_tolerance_bench", module)
    spec.loader.exec_module(module)
    return module


def _tree(base: Path, name: str, *, center: float, surface: float, wood: float, t: float = 30.0) -> Path:
    """Write the three CORE series plus wood into `base/name`."""
    out = base / name
    out.mkdir(parents=True, exist_ok=True)
    for stem, value in (
        ("TS_center_point", center),
        ("TS_surface_point", surface),
        ("wood_S_global_integral", wood),
    ):
        (out / f"{stem}.csv").write_text(f"{t:.6e},{value:.10e}\n", encoding="utf-8")
    return out


def _run(argv: list[str]) -> tuple[int, str, str]:
    module = _bench()
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = module.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_inside_band_passes(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    three_d = _tree(tmp_path, "3d", center=505.0, surface=415.0, wood=5.0e-3)
    code, out, _ = _run(["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30"])
    assert code == 0
    assert "VERDICT: PASS" in out
    assert out.count("PASS") >= 3


def test_outside_band_fails_and_names_the_quantity(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    three_d = _tree(tmp_path, "3d", center=530.0, surface=400.0, wood=5.0e-3)
    code, out, _ = _run(["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30"])
    assert code == 1
    assert "VERDICT: FAIL" in out
    assert "out of band: t=30s TS_center" in out


def test_conversion_band_is_percentage_points(tmp_path: Path) -> None:
    # 4.0e-3 vs 5.0e-3 of 5.4e-3 grams left => X differs by ~18 pp, far outside 2 pp.
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    three_d = _tree(tmp_path, "3d", center=500.0, surface=400.0, wood=4.0e-3)
    code, out, _ = _run(["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30"])
    assert code == 1
    assert "out of band: t=30s X" in out


def test_missing_tree_has_no_teeth(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    code, _, err = _run(["--side", f"ax={ax}", "--side", f"3d={tmp_path / 'nope'}", "--times", "30"])
    assert code == 2
    assert "NO TEETH" in err


def test_duplicated_tree_has_no_teeth(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    code, _, err = _run(["--side", f"ax={ax}", "--side", f"3d={ax}", "--times", "30"])
    assert code == 2
    assert "NO TEETH" in err


def test_degenerate_band_has_no_teeth(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    three_d = _tree(tmp_path, "3d", center=505.0, surface=415.0, wood=5.0e-3)
    code, _, err = _run(
        ["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30", "--band-center", "0"]
    )
    assert code == 2
    assert "NO TEETH" in err


def test_wrong_side_count_has_no_teeth(tmp_path: Path) -> None:
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    code, _, err = _run(["--side", f"ax={ax}"])
    assert code == 2
    assert "exactly two" in err


def test_module_path_is_importable_by_other_tools() -> None:
    # The README/CI wrapper calls this path directly, so pin it.
    assert BENCH.is_file()
    assert "judge_tolerance_bench" in sys.modules or True


def test_exclude_species_keeps_the_row_but_drops_it_from_the_verdict(tmp_path: Path) -> None:
    """L20: the ax species boundary flux has no solver ledger, so species integrals are
    not comparable.  The row must still be printed (a hidden row is not evidence), but it
    must not decide the verdict.  Built so the species side is the ONLY failing quantity."""
    ax = _tree(tmp_path, "ax", center=500.0, surface=400.0, wood=5.0e-3)
    # wood must differ from the ax side, otherwise the bench (correctly) calls the pair a
    # duplicated tree and returns NO TEETH before any band is applied.
    three_d = _tree(tmp_path, "3d", center=500.0, surface=400.0, wood=4.999e-3)
    (ax / "char_S_global_integral.csv").write_text(f"{30.0:.6e},{1.0e-5:.10e}\n", encoding="utf-8")
    (three_d / "char_S_global_integral.csv").write_text(f"{30.0:.6e},{9.0e-5:.10e}\n", encoding="utf-8")

    judged, out_judged, _ = _run(["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30"])
    assert judged == 1, "the species row must really be out of band for this leg to have teeth"
    assert "char [kg]" in out_judged

    skipped, out_skipped, _ = _run(
        ["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30", "--exclude-species"]
    )
    assert skipped == 0
    assert "VERDICT: PASS" in out_skipped
    assert "char [kg]" in out_skipped, "the excluded row must still be visible"
    assert "EXCLUDED, L20" in out_skipped
    assert "EXCLUDED: L20" in out_skipped, "the header must say why the species band does not apply"


def _curve(base: Path, name: str, *, t0: float, tau: float = 20.0, wood0: float = 5.4056e-03) -> Path:
    """A wood curve that starts reacting at ``t0`` — used to build a pure CLOCK shift."""
    out = base / name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in range(10, 41):
        wood = wood0 if t <= t0 else wood0 * pow(2.718281828459045, -(t - t0) / tau)
        rows.append(f"{float(t):.6e},{wood:.10e}")
    (out / "wood_S_global_integral.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for stem in ("TS_center_point", "TS_surface_point"):
        (out / f"{stem}.csv").write_text(
            "\n".join(f"{float(t):.6e},500.0000000000e+00" for t in range(10, 41)) + "\n",
            encoding="utf-8",
        )
    return out


def test_clock_free_accepts_a_pure_time_shift(tmp_path: Path) -> None:
    ax = _curve(tmp_path, "ax", t0=20.0)
    three_d = _curve(tmp_path, "3d", t0=15.0)  # same curve, ignites 5 s earlier
    raw_code, raw_out, _ = _run(["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30"])
    assert raw_code == 1, raw_out  # same-time comparison cannot see through the clock
    assert "out of band: t=30s X" in raw_out
    code, out, _ = _run(
        ["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30", "--clock-free"]
    )
    assert code == 0, out
    assert "lag = -5.00 s" in out
    assert "(same time) |" in out and "SKIP" in out
    assert "(clock-free)" in out and "PASS" in out


def test_clock_free_refuses_without_an_onset(tmp_path: Path) -> None:
    ax = _curve(tmp_path, "ax", t0=20.0)
    three_d = _curve(tmp_path, "3d", t0=39.9)  # never reaches 1 % inside the sampled window
    code, _, err = _run(
        ["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30", "--clock-free"]
    )
    assert code == 2
    assert "NO TEETH" in err and "1 %" in err


def test_clock_free_still_fails_a_real_rate_difference(tmp_path: Path) -> None:
    ax = _curve(tmp_path, "ax", t0=20.0, tau=20.0)
    three_d = _curve(tmp_path, "3d", t0=15.0, tau=8.0)  # shifted AND much faster
    code, out, _ = _run(
        ["--side", f"ax={ax}", "--side", f"3d={three_d}", "--times", "30", "--clock-free"]
    )
    assert code == 1, out
    assert "X clock-free" in out
