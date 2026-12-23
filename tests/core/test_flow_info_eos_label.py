"""The 2D and 3D `description_flow()` banners must name the EOS canonically.

WHY
---
Both formats print the same role line, but they used different sources: 2D held
a literal ``"weakly_compressible"`` while 3D printed the enum member name.  After
the rename (``ideal_gas`` -> ``compressible``, paired with
``incompressible``) the 2D literal was the last user-visible copy of a spelling
the loader now flags as legacy -- two formats described one flag by two names,
and the 2D copy was the stale one.  This gate pins both to the enum, so the next
rename cannot leave a banner behind.

The gate reads the *actual* banner text (not the source), so a format that stops
printing an EOS line fails instead of passing vacuously.
"""
import re

import pytest

pytest.importorskip("taichi")

from LBM.util.flag import (  # noqa: E402
    COLLISION_MODEL,
    FLUID_STATE_EQUATION,
    STREAMING_MODEL,
)

_NX, _NY, _NZ, _DX, _DT = 8, 8, 8, 1.0, 1.0

_EOS_LINE = re.compile(r"EOS\s*:\s*([A-Za-z_]+)")


def _solver2d():
    from LBM.LBM2D import LBM2DSolver

    return LBM2DSolver(
        _NX * _DX, _NY * _DX, _DX, _DX, _DT, "info2d", False, False, True, False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )


def _solver3d():
    from LBM.LBM3D import LBM3DSolver

    return LBM3DSolver(
        _NX * _DX, _NY * _DX, _NZ * _DX, _DX, _DT, "info3d", False, False, True, False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )


@pytest.mark.parametrize(
    "flag,label",
    [
        (FLUID_STATE_EQUATION.COMPRESSIBLE, "compressible"),
        (FLUID_STATE_EQUATION.INCOMPRESSIBLE, "incompressible"),
        (FLUID_STATE_EQUATION.VANDERWAALS, "vanderwaals"),
    ],
)
def test_2d_and_3d_name_the_eos_the_same_way(flag, label):
    banners = {}
    for tag, build in (("2d", _solver2d), ("3d", _solver3d)):
        s = build()
        s.eos = flag
        text = s.description_flow()
        found = _EOS_LINE.findall(text)
        assert len(found) == 1, (
            f"{tag} banner has {len(found)} EOS value(s), expected exactly one "
            f"(the gate must not pass on a banner that prints nothing): {text!r}"
        )
        banners[tag] = found[0].lower()

    assert banners["2d"] == label, banners
    assert banners["3d"] == label, banners
    for stale in ("weakly_compressible", "ideal_gas", "unknown"):
        assert stale not in banners["2d"] and stale not in banners["3d"], banners
