"""Gate: the contact-area probe counts faces once, per format, from the right field.

Role: the number this script produces is used as a mechanism argument (3D resolves
19 % more gas/solid contact than ax at the same dx, while the modelled exchanger is
identical), so a counting bug would read as physics.  These legs pin the counting on
shapes whose area is known by hand, pin the ax face areas on the ring geometry, and
pin the CLI refusal paths.
Callers: pytest, fast lane (numpy only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import park6_interface_area as area  # noqa: E402

DX = 1.0e-3


def test_a_single_gate_cube_exposes_six_faces():
    solid = np.zeros((5, 5, 5))
    solid[2, 2, 2] = 0.5
    assert area.contact_area(solid, DX, "3d") == pytest.approx(6.0 * DX * DX, rel=1e-12)
    assert area.solid_volume(solid, DX, "3d") == pytest.approx(0.5 * DX ** 3, rel=1e-12)


def test_the_pair_test_does_not_depend_on_which_side_is_the_gate():
    a = np.zeros((4, 4, 4))
    a[1:3, 1:3, 1] = 0.4
    flipped = np.where(a > 0.0, 0.0, 0.4)
    assert area.contact_area(a, DX, "3d") > 0.0
    assert area.contact_area(a, DX, "3d") == area.contact_area(flipped, DX, "3d")


def test_a_full_solid_cell_is_not_a_gate():
    solid = np.zeros((5, 5, 5))
    solid[2, 2, 2] = 1.0
    assert area.contact_area(solid, DX, "3d") == 0.0


def test_ax_face_areas_are_the_ring_geometry():
    solid = np.zeros((6, 4))
    solid[3, 2] = 0.5
    r_face_lo = 3.0 * DX
    r_face_hi = 4.0 * DX
    r_c = 3.5 * DX
    expect = (2.0 * np.pi * r_face_lo * DX + 2.0 * np.pi * r_face_hi * DX
              + 2.0 * np.pi * r_c * DX + 2.0 * np.pi * r_c * DX)
    assert area.contact_area(solid, DX, "ax") == pytest.approx(expect, rel=1e-12)


def test_the_axis_row_leaks_no_face_through_r_zero():
    solid = np.zeros((3, 3))
    solid[0, 1] = 0.5
    got = area.contact_area(solid, DX, "ax")
    r_hi, r_c = 1.0 * DX, 0.5 * DX
    expect = 2.0 * np.pi * r_hi * DX + 2.0 * np.pi * r_c * DX + 2.0 * np.pi * r_c * DX
    assert got == pytest.approx(expect, rel=1e-12)


def test_the_cli_refuses_an_empty_or_malformed_leg_list(capsys):
    argv = sys.argv
    try:
        sys.argv = ["probe"]
        assert area.main() == 2
        assert "NO TEETH" in capsys.readouterr().out
        sys.argv = ["probe", "--leg", "ax=x:0.001:bogus"]
        assert area.main() == 2
        assert "unknown format" in capsys.readouterr().out
    finally:
        sys.argv = argv


LEGS = (
    ("ax1.0", "runs/_axprobe/T783_ax150_eqdepth/ckpt", 1.0e-3, "ax"),
    ("3d1.0", "runs/park6_six/T783_3d150/ckpt", 1.0e-3, "3d"),
)


@pytest.mark.skipif(not (REPO / LEGS[0][1]).is_dir() or not (REPO / LEGS[1][1]).is_dir(),
                    reason="park6 1.0 mm twin frames are local-only (runs/ is gitignored)")
def test_the_1mm_twins_resolve_19_percent_apart():
    rows = [area.leg_row(str(REPO / path), label, dx, fmt, 0.0) for label, path, dx, fmt in LEGS]
    assert all(row is not None for row in rows)
    ratio = rows[1]["area"] / rows[0]["area"]
    assert ratio == pytest.approx(1.194, abs=0.02), ratio
    assert rows[0]["vsolid"] == pytest.approx(rows[1]["vsolid"], rel=1e-3)

# The ax ladder is local-only too: the 0.9 mm leg is runs/_axprobe/T783_ax150_eqdepth_dx0p90c, the
# 0.8 mm one is ..._dx0p80_ck (the plain 0.8 dir keeps only its t=0 frame).
AX_LADDER = (
    ("ax1.0", "runs/_axprobe/T783_ax150_eqdepth/ckpt", 1.0e-3),
    ("ax0.9", "runs/_axprobe/T783_ax150_eqdepth_dx0p90c/ckpt", 0.9e-3),
    ("ax0.8", "runs/_axprobe/T783_ax150_eqdepth_dx0p80_ck/ckpt", 0.8e-3),
)


@pytest.mark.skipif(any((REPO / p).is_dir() is False for _, p, _ in AX_LADDER),
                    reason="park6 ax mesh-ladder frames are local-only (runs/ is gitignored)")
def test_the_ax_area_per_volume_wobbles_with_the_voxel_phase():
    """A/V is not monotonic in dx: 0.9 mm lands on the sphere differently and reads 3 % more."""
    rows = [area.leg_row(str(REPO / p), label, dx, "ax", 0.0) for label, p, dx in AX_LADDER]
    assert all(row is not None for row in rows)
    ref = rows[0]["area"] / rows[0]["vsolid"]
    av = [row["area"] / row["vsolid"] for row in rows]
    assert av[1] / ref == pytest.approx(1.0293, abs=5e-3)
    assert av[2] / ref == pytest.approx(0.9736, abs=5e-3)
    assert av[1] > av[0] > av[2]
    for row in rows:
        assert row["vsolid"] == pytest.approx(rows[0]["vsolid"], rel=1e-5)


TD_08 = "runs/_mesh_open/T783_3d150_dx0p80c/ckpt"


@pytest.mark.skipif(not (REPO / TD_08).is_dir() or not (REPO / AX_LADDER[2][1]).is_dir(),
                    reason="park6 0.8 mm twin frames are local-only (runs/ is gitignored)")
def test_the_area_ratio_survives_refinement_to_0p8mm():
    """P1 of audit 5.28.3: the format-to-format area ratio is a geometry fact, not a dx effect."""
    ax_row = area.leg_row(str(REPO / AX_LADDER[2][1]), "ax0.8", 0.8e-3, "ax", 0.0)
    td_row = area.leg_row(str(REPO / TD_08), "3d0.8", 0.8e-3, "3d", 0.0)
    assert ax_row is not None and td_row is not None
    ratio = td_row["area"] / ax_row["area"]
    assert ratio == pytest.approx(1.194, abs=0.03), ratio
    # The 3D 0.8 leg only keeps a late frame, so its solid has already shrunk a little.
    assert td_row["vsolid"] < ax_row["vsolid"]
