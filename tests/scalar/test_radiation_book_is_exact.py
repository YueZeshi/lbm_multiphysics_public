"""Is the radiation the solver writes the term its own formula promises?

Role:
    Gate for audit 5.58. Round 48 read the 879 K TS_dS shortfall as "the solver books
    12.8 % less radiation"; the discriminator says otherwise on both sides:
    (a) the 3D radiation source equals eps*sigma*(S/V)*(Tamb^4 - T^4) to f32 precision,
    (b) TS_dS also carries reaction heat, so a two-channel book always leaves a
    "rest" that grows with pyrolysis and must never be read as a radiation deficit.
    The slow legs re-run the one-step fixture; the fast legs pin the third channel and
    the S/V algebra the fixture compares against.
Callers:
    pytest. `make test-slow` runs the fixture legs (each compiles a 10^3 cell solver);
    the default lane runs only the source scans.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "radiation_book_probe.py"
TOL = 5.0e-4


def _run_arm(arm):
    got = subprocess.run(
        [sys.executable, str(PROBE), "--arm", arm],
        cwd=str(REPO), capture_output=True, text=True, encoding="utf-8",
    )
    assert got.returncode == 0, got.stderr[-1200:]
    return got.stdout


def _rel(stdout):
    hits = re.findall(r"rel\s+([+-][0-9.]+e[+-][0-9]+)", stdout)
    assert len(hits) == 1, "the probe did not print one rel line:\n%s" % stdout
    return float(hits[0])


def _method_source(path, name):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node) or ""
    raise AssertionError("%s not found in %s" % (name, path))


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["305.0:1200.0", "1200.0:305.0"])
def test_kernel_radiation_matches_its_closed_form(arm):
    """One step from a known temperature, exchange off: dS must be q*dt/(cp*rhos)."""
    out = _run_arm(arm)
    assert abs(_rel(out)) < TOL, out


def test_reaction_heat_is_the_third_writer_of_the_solid_source():
    """The "rest" column of sources() is reaction heat, not unbooked radiation.

    If this leg fails, some other writer owns TS_dS and the audit 5.58 retraction has to
    be re-derived before anyone quotes a two-channel book again.
    """
    chem = REPO / "src" / "LBM" / "LBM_ax" / "_chemical.py"
    body = _method_source(chem, "_route_reaction_heat")
    assert "TS_dS" in body, "reaction heat no longer writes TS_dS -- re-derive 5.58"
    assert "TS_v_scale" in body, body[:400]


def test_the_solid_radiation_algebra_is_the_one_the_fixture_reproduces():
    """solid_radiation = emis*SIGMA*(S/V)*quartic, S/V = radiation_surface/dx."""
    base = REPO / "src" / "LBM" / "common" / "_thermal_base.py"
    body = _method_source(base, "solid_radiation")
    assert "radiation_surface[i]" in body, body[:400]
    assert "/ ts.LBM.dx" in body, body[:400]
    assert "quartic_exchange" in body, body[:400]
    evolution = REPO / "src" / "LBM" / "LBM3D" / "_evolution.py"
    text = evolution.read_text(encoding="utf-8")
    assert "self.TS.dS[i] +=" in text
    assert "self.TS.radiation(i)" in text
