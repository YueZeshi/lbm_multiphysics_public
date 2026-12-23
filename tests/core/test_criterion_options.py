"""Gates for scripts/experiments/criterion_options.py (audit 5.211, design 8.79)."""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "scripts" / "experiments"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import criterion_options  # noqa: E402

TABLE = ROOT / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "cb_arms_xexcluded.csv"


def run(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = criterion_options.main(argv)
    return rc, buf.getvalue()


def test_criterion_options_census_matches_the_documented_numbers():
    rc, out = run(["--table", str(TABLE)])
    assert rc == 0
    assert "option A: surface-only 4/18 pass; full 1/18 pass (ga2)" in out
    assert "option C: surface-only 5/18 pass; full 0/18 pass (none)" in out
    assert "passes negative controls: shallow, deep, cl1, cl3" in out
    assert "option D: surface-only 2/18 pass; full 0/18 pass (none)" in out
    assert "passes negative controls: cl1, cl3" in out
    assert out.count("VERDICT DISCRIMINATING") == 1
    assert out.count("VERDICT NON-DISCRIMINATING") == 2


def test_criterion_options_names_the_reason_it_reads_anything():
    rc, out = run(["--table", str(TABLE)])
    assert rc == 0
    assert "117-146 K spread" in out
    assert "centre/X/gradient legs are unchanged" in out
    assert "ofax surface 338.49 / 427.79 / 611.17 K" in out


def test_criterion_options_has_no_teeth_on_a_short_table(tmp_path):
    short = tmp_path / "short.csv"
    short.write_text(
        "arm,gain,exchangeCoef,surf20,surf50,surf150,centre150,x_mass,gradient,C_B1,C_B2,C_B3\n"
        "g1,1.0,2.0,488.672,613.876,742.323,531.238,41.6761,211.085,True,False,True\n",
        encoding="utf-8",
    )
    rc, out = run(["--table", str(short)])
    assert rc == 2
    assert "NO TEETH" in out
    assert "need >= 10" in out


def test_design_879_quotes_the_census():
    design = (ROOT / "docs" / "design" / "acceptance_rescoping_2026-11-23.md").read_text(encoding="utf-8")
    section = design.split("### 8.79", 1)
    assert len(section) == 2, "design must carry a section 8.79"
    body = section[1].split("### 8.8", 1)[0]
    for needle in ("criterion_options.py", "4/18", "1/18", "NON-DISCRIMINATING", "cl1", "GA-2"):
        assert needle in body, needle
