"""The D3Q19 NEBB per-face tables must be true mirror pairs -- checked without JIT.

FOUND by a static mirror-symmetry audit, and it is the 3D form of "the solver is
not left-right/up-down/front-back symmetric":

`_D3Q19_NEBB_OPPOSITE` row 3 (the ``y-hi`` face) listed ``[3, 7, 8, 17, 15]`` and row 5
(the ``z-hi`` face) ``[5, 11, 12, 15, 16]``, while those rows are consumed ZIPped against
`_D3Q19_NEBB_MISSING`, which lists the populations that stream in from outside:

    f[missing[k]] = f[opposite[k]] + tangential correction      (_nebb_wall_3d, _nebb_inlet_3d,
                                                                 _nebb_outlet_3d and AA twins)

so an entry that is not the true negation bounces the wrong population back.  Row 3 must be
``[3, 8, 7, 17, 15]`` and row 5 ``[5, 12, 11, 16, 15]``: the SETS were right on all six faces
(which is why the density was unaffected) and only the ORDER was wrong, on exactly the two
faces whose normals are +y and +z -- the x pair was correct, which is presumably why nothing
noticed.

The invariant is the same one 2D already gates (`tests/flow/test_lbm2d_wall_bc_regression.py`,
the ``_D2Q9_E[m] == -_D2Q9_E[o]`` zip assertion).  It needs no solver and no Taichi, so it
belongs in the default lane, next to the data it guards.
"""
from __future__ import annotations

import pytest

from LBM.LBM3D._bchandler import (  # noqa: E402
    _D3Q19_E,
    _D3Q19_NEBB_MISSING,
    _D3Q19_NEBB_OPPOSITE,
)

FACE_NAMES = ("x-lo", "x-hi", "y-lo", "y-hi", "z-lo", "z-hi")
FACE_NORMALS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


def _check_tables(missing, opposite):
    """Every way the pair can be wrong, for all six faces at once."""
    problems = []
    neg = {q: next(p for p, e in enumerate(_D3Q19_E)
                   if tuple(-c for c in _D3Q19_E[q]) == tuple(e)) for q in range(19)}
    for f in range(6):
        n = FACE_NORMALS[f]
        want_set = {q for q, e in enumerate(_D3Q19_E)
                    if sum(a * b for a, b in zip(e, n)) < 0 and q != 0}
        if set(missing[f]) != want_set:
            problems.append(f"{FACE_NAMES[f]}: missing set {sorted(missing[f])} != "
                            f"inflow hemisphere {sorted(want_set)}")
        for k, q in enumerate(missing[f]):
            if opposite[f][k] != neg[q]:
                problems.append(
                    f"{FACE_NAMES[f]}: missing[{k}]={q} pairs with opposite "
                    f"{opposite[f][k]}, but the true antipode of {q} is {neg[q]}")
    return problems


def test_d3q19_nebb_tables_are_true_mirror_pairs():
    problems = _check_tables(_D3Q19_NEBB_MISSING, _D3Q19_NEBB_OPPOSITE)
    assert not problems, (
        "the D3Q19 NEBB face tables are not mirror pairs:\n  "
        + "\n  ".join(problems)
        + "\nAn entry that is not the true negation makes the closure bounce the wrong "
          "population, which breaks up-down/front-back symmetry at O(u) on those faces "
          "while leaving the density (it reads the SET) untouched."
    )


def test_the_gate_has_teeth():
    """The historical rows must be reported -- otherwise this is a decoration.

    The two rows below are the literal pre- content of
    `_D3Q19_NEBB_OPPOSITE`, so the self-test is the real defect rather than a synthetic
    one.  (A first version of this leg only swapped entries [1] and [2] of each row and
    expected four problems; the live defect also had [3]<->[4] swapped on ``z-hi``, and the
    leg failed -- correctly, because the reconstruction was incomplete, not the checker.)
    """
    broken = [list(row) for row in _D3Q19_NEBB_OPPOSITE]
    broken[3] = [3, 7, 8, 17, 15]
    broken[5] = [5, 11, 12, 15, 16]
    problems = _check_tables(_D3Q19_NEBB_MISSING, broken)
    assert len(problems) == 6, (
        f"the checker reported {len(problems)} problem(s) for the historical table; the "
        f"live defect produced 6 (2 on y-hi, 4 on z-hi):\n  " + "\n  ".join(problems))
    assert sum("y-hi" in p for p in problems) == 2
    assert sum("z-hi" in p for p in problems) == 4
    assert not any("x-lo" in p or "x-hi" in p for p in problems), (
        "the x pair was correct in the historical defect and must stay reported as correct")


@pytest.mark.parametrize("face", range(6))
def test_each_face_row_has_five_distinct_inflow_directions(face):
    """Shape sanity, per face: five entries, all inflow, all distinct."""
    row = _D3Q19_NEBB_MISSING[face]
    assert len(row) == 5 and len(set(row)) == 5
    n = FACE_NORMALS[face]
    for q in row:
        assert sum(a * b for a, b in zip(_D3Q19_E[q], n)) < 0, (
            f"{FACE_NAMES[face]}: direction {q} is not an inflow direction for this face")
