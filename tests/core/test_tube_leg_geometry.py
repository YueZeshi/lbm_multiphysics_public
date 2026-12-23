"""Gates for the promoted 3D tube legs (configs/park6_3d_2026-11-01/parity/T783_park6_3d_tube*.yaml).

Role: the "3D tube vs ax cylinder" comparison is only a same-geometry test if the 3D leg's FLUID region is
the inscribed circle of the box. The committed STL has r_in = 27.2 mm while the box half-width is 26.5 mm,
so the fluid region is r <= 26.5 mm and the wall is clipped by the four side faces -- a claim that has to be
pinned, because otherwise the two legs differ by (a) a shell the voxeliser could push inward and (b) an STL
nobody can regenerate.
Callers: pytest, fast lane (stdlib + numpy, no Taichi, no solver).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import make_tube_stl  # noqa: E402

STL = REPO / "data" / "stl" / "tube_r27p2_l300.stl"
PARITY = REPO / "configs" / "park6_3d_2026-11-01" / "parity"
TUBE30 = PARITY / "T783_park6_3d_tube30.yaml"
TUBE150 = PARITY / "T783_park6_3d_tube150.yaml"
R_IN, R_OUT, LENGTH, CX, CY, SEGMENTS = 0.0272, 0.038, 0.3, 0.0265, 0.0265, 180
HALF_WIDTH = 0.0265


def _vertices(path):
    text = path.read_text(encoding="utf-8")
    hits = re.findall(r"vertex\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", text)
    return [(float(a), float(b), float(c)) for a, b, c in hits]


def test_the_committed_stl_is_regenerated_byte_for_byte():
    """`scripts/experiments/make_tube_stl.py` must reproduce the committed file exactly.

    Without this the tube leg is an artefact nobody can rebuild: the STL used to live in the
    gitignored `configs/_tube/`, so the 2026-11-19/20 readings could not be reproduced from the repo.
    """
    assert STL.exists(), f"{STL} is missing -- the tube legs would be unreproducible"
    rebuilt = make_tube_stl.build_stl(R_IN, R_OUT, LENGTH, CX, CY, SEGMENTS)
    assert rebuilt == STL.read_text(encoding="utf-8")


def test_the_inner_radius_lies_beyond_the_box_half_width():
    """The shell must be clipped by the side faces, not sit inside the box.

    r_in > half-width is what turns the 53 x 53 mm box into a cylinder of radius 26.5 mm; if it were
    smaller the leg would keep a ring of fluid outside r_in and stop being the ax geometry.
    """
    rad = [math.hypot(x - CX, y - CY) for x, y, _ in _vertices(STL)]
    assert min(rad) == pytest.approx(R_IN, abs=1e-9)
    assert max(rad) == pytest.approx(R_OUT, abs=1e-9)
    assert min(rad) > HALF_WIDTH, "shell would not clip the box -- fluid region would be an annulus"


def test_the_fluid_cross_section_is_the_inscribed_circle():
    """Cell count of {r <= 26.5 mm} on the 53 x 53 mm / 1 mm grid, and the radius it implies.

    The archived legs report a measured hole radius of 26.565 mm; this leg is where that number comes
    from, so pin both the count and the equivalent radius.
    """
    n = 53
    count = 0
    for i in range(n):
        for j in range(n):
            x, y = (i + 0.5) * 1e-3, (j + 0.5) * 1e-3
            if math.hypot(x - CX, y - CY) <= HALF_WIDTH + 1e-12:
                count += 1
    assert count == 2217, count
    r_eq = math.sqrt(count / math.pi) * 1e-3
    assert 0.0264 < r_eq < 0.0267, r_eq


def _flat(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: node}


def test_both_tube_configs_pin_the_same_physics():
    """Only the run length, the label and the output cadence may differ between the two legs."""
    a = yaml.safe_load(TUBE30.read_text(encoding="utf-8"))
    b = yaml.safe_load(TUBE150.read_text(encoding="utf-8"))
    assert a["timeControl"]["endTime"] == 30.0
    assert b["timeControl"]["endTime"] == 150.0
    for cfg in (a, b):
        assert cfg["spaceControl"]["geometry"] == [0.053, 0.053, 0.3]
        assert cfg["spaceControl"]["DX"] == 1e-3
        assert cfg["timeControl"]["DT"] == 0.0025
        assert cfg["geometry"]["tube"]["fixedWall"] == 783.0
        rel = cfg["geometry"]["tube"]["path"]
        assert not Path(rel).is_absolute(), rel
        assert (REPO / rel).exists(), rel
    fa, fb = _flat(a), _flat(b)
    same = {"basic.name", "timeControl.endTime", "outputControl.checkpoint.interval"}
    diff = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    leftover = set()
    for k in diff - same:
        if k.startswith(("outputControl.vtk.", "outputControl.snap.",
                         "outputControl.snapshot.", "outputControl.checkpoint.")):
            continue
        if k.startswith("sampling."):
            continue
        leftover.add(k)
    assert leftover == set(), leftover

