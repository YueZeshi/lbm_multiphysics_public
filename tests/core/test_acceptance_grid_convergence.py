"""Gates for the grid-error-versus-tolerance view (acceptance_grid_convergence.py).

Role
    That view decides whether the battery's comparison mesh sits inside each format's own
    discretisation error. Its slopes, orders and limits come from park6_dx_convergence.py
    (gated separately); what is gated here is the grouping by format, the tolerance ratio and
    the NO TEETH paths -- the parts that would otherwise turn "two large errors cancelled" into
    a printed claim of agreement.

Callers
    make test-fast (default lane); no solver code depends on it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "acceptance_grid_convergence.py"

SERIES_FILES = (
    ("TS_center", "TS_center_point.csv"),
    ("TF_center", "TF_center_point.csv"),
    ("TS_surface", "TS_surface_point.csv"),
    ("TF_surface", "TF_surface_point.csv"),
    ("wood_S", "wood_S_global_integral.csv"),
)


def _module():
    spec = importlib.util.spec_from_file_location("acceptance_grid_convergence_gate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_leg(root, dx_m, series, tag, t_max=150.0, m0=5.4055550136e-03):
    """Write the five sampler CSVs of one synthetic leg, two header lines each."""
    run_dir = Path(root) / tag / ("dx%g" % (dx_m * 1e3))
    run_dir.mkdir(parents=True, exist_ok=True)
    banner = '#,"LBM simulation: synthetic, dx=%.10g"' % dx_m
    for name, fname in SERIES_FILES:
        if name == "wood_S":
            rows = [(0.0, m0), (t_max, m0 * (1.0 - series["X_pct"] / 100.0))]
        else:
            rows = [(0.0, 305.0), (t_max, series[name])]
        text = [banner, "t (s)," + name] + ["%.10e,%.10e" % r for r in rows]
        (run_dir / fname).write_text("\n".join(text) + "\n", encoding="utf-8")
    return str(run_dir)


def _legs(tmp_path, t0=400.0, c=47.0, meshes=(("3d", (1.0, 0.8, 0.66)), ("ax", (1.0, 0.8))),
          t_max=None):
    legs = []
    for fmt, dxs in meshes:
        for dx in dxs:
            series = {n: t0 + c * dx for n, _ in SERIES_FILES if n != "wood_S"}
            series["X_pct"] = 10.0 * dx
            cut = (t_max or {}).get((fmt, dx), 150.0)
            legs.append(("%s:%gmm" % (fmt, dx), fmt, dx,
                         _write_leg(tmp_path, dx / 1000.0, series, fmt, t_max=cut)))
    return legs


def test_self_test_arithmetic_passes():
    assert _module()._self_test() == 0


def test_analyse_recovers_a_known_grid_error(tmp_path, capsys):
    """v = 400 + 47 h: at 0.8 mm the reading is 37.6 K above the O(h) limit and 18.5 above O(h^2)."""
    module = _module()
    assert module.analyse(_legs(tmp_path), 150.0, (1.0, 2.0), out=sys.stdout) == 0
    text = capsys.readouterr().out
    assert "RESULT" in text
    line = [ln for ln in text.splitlines() if ln.strip().startswith("3d") and "meshes:" in ln][0]
    assert "0.66mm=431.0200" in line and "1mm=447.0000" in line, line
    ge = [ln for ln in text.splitlines() if "grid error @0.8mm" in ln][0]
    lo, hi = [float(x) for x in ge.split("=")[-1].strip().split("..")]
    assert abs(hi - 37.6) < 0.05, ge
    assert 15.0 < lo < 25.0, ge


def test_analyse_reports_the_grid_error_in_tolerances(tmp_path, capsys):
    """A 37.6 K grid error against a 2 K tolerance must be printed as ~19x, not as a pass."""
    module = _module()
    assert module.analyse(_legs(tmp_path), 150.0, (1.0,), out=sys.stdout) == 0
    text = capsys.readouterr().out
    assert "9.2..18.8x tol" in text or "18.8..18.8x tol" in text, text
    assert "not a convergence statement" in text
    assert "Smallest grid error over all series/format pairs" in text


def test_analyse_refuses_an_unfinished_leg(tmp_path, capsys):
    module = _module()
    legs = _legs(tmp_path, t_max={("3d", 0.8): 100.0})
    assert module.analyse(legs, 150.0, (1.0,), out=sys.stdout) == 2
    text = capsys.readouterr().out
    assert "NO TEETH" in text
    assert "the leg is not finished" in text


def test_analyse_refuses_one_mesh_per_format(tmp_path, capsys):
    module = _module()
    legs = _legs(tmp_path, meshes=(("3d", (0.8,)), ("ax", (0.8,))))
    assert module.analyse(legs, 150.0, (1.0,), out=sys.stdout) == 2
    assert "a grid error needs two meshes per format" in capsys.readouterr().out


def test_analyse_refuses_a_missing_run_directory(tmp_path, capsys):
    module = _module()
    legs = _legs(tmp_path)
    legs[0] = (legs[0][0], legs[0][1], legs[0][2], str(tmp_path / "does_not_exist"))
    assert module.analyse(legs, 150.0, (1.0,), out=sys.stdout) == 2
    assert "NO TEETH" in capsys.readouterr().out

def test_analyse_suppresses_a_format_that_reverses_along_dx(tmp_path, capsys):
    """ax at 0.9 mm above both neighbours: no T0, no bracket, and the verdict must say why.

    The 3D format is still judged, so a reversal in one format cannot silence the report
    (audit 5.22).
    """
    module = _module()
    legs = []
    for dx in (1.0, 0.8, 0.66):
        series = {n: 400.0 + 47.0 * dx for n, _ in SERIES_FILES if n != "wood_S"}
        series["X_pct"] = 10.0 * dx
        legs.append(("3d:%gmm" % dx, "3d", dx, _write_leg(tmp_path, dx / 1000.0, series, "3d")))
    for dx, value in ((0.8, 437.6), (0.9, 460.0), (1.0, 447.0)):
        series = {n: value for n, _ in SERIES_FILES if n != "wood_S"}
        series["X_pct"] = 10.0 * dx
        legs.append(("ax:%gmm" % dx, "ax", dx, _write_leg(tmp_path, dx / 1000.0, series, "ax")))
    assert module.analyse(legs, 150.0, (1.0,), out=sys.stdout) == 0
    text = capsys.readouterr().out
    assert "T0 suppressed" in text
    assert "ax: non-monotonic in dx, not judged" in text
    assert "3d: " in text and "x tol" in text
