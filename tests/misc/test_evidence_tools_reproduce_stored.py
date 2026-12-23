"""Gate: every source-derived evidence tool still reproduces its stored JSON.

Role:
    A census tool can silently drift from its committed evidence (as happened in
    deb7d0a5b: the 2D pass count changed 2->3 while the stored 204 B / 79.5 GB/s
    stayed put). This gate re-runs each tool on the CURRENT tree with the args
    recorded in its own evidence JSON and asserts the derived numbers match.
    A tool that drifts, or a stale evidence file, turns the gate red.

Callers:
    make test-fast (misc suite).
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
EV = REPO / "tests" / "docs" / "experiments"


def _run(script, args, out):
    subprocess.run([PY, str(REPO / "scripts/experiments" / script),
                    *args, "--out", str(out)],
                   check=True, capture_output=True, text=True)
    return json.loads(out.read_text(encoding="utf-8"))


def _stored(name):
    return json.loads((EV / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,fmt,which", [
    ("ab_traffic_census_2026-12-06.json", "2d", "kernels"),
    # The 2026-12-06 3D file records the pre-fusion three-pass structure; it is
    # kept as history (R72) and superseded here by the post-fusion census.
    ("ab3d_traffic_census_fused_2026-12-08.json", "3d", "funcs"),
])
def test_traffic_census_reproduces_stored_number(tmp_path, name, fmt, which):
    stored = _stored(name)
    args = ["--format", fmt, "--mlups", str(stored["mlups"]),
            "--roofline", str(REPO / stored["roofline_source"].replace("\\", "/"))]
    fresh = _run("ab_traffic_census.py", args, tmp_path / "out.json")
    assert fresh["population_passes_per_step"] == stored["population_passes_per_step"]
    assert fresh["population_bytes_per_cell"] == stored["population_bytes_per_cell"]
    assert fresh["total_bytes_per_cell"] == stored["total_bytes_per_cell"]
    assert fresh["achieved_bandwidth_gbs"] == stored["achieved_bandwidth_gbs"]
    assert fresh["fused_traffic_reduction_vs_current"] == stored["fused_traffic_reduction_vs_current"]
    assert len(fresh["census"][which]) == len(stored["census"][which])


@pytest.mark.parametrize("name,script", [
    ("format_pass_census_2026-12-06.json", "format_pass_census.py"),
    ("format_macro_bytes_2026-12-06.json", "format_macro_bytes.py"),
])
def test_format_census_reproduces_stored_payload(tmp_path, name, script):
    stored = _stored(name)
    fresh = _run(script, [], tmp_path / "out.json")
    # These tools derive their whole report from source; compare the census payload.
    assert fresh["census"] == stored["census"], f"{script} drifted from stored evidence"
