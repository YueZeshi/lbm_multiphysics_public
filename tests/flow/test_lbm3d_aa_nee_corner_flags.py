"""Each AA corner must test the periodicity of ITS OWN faces (AST, no JIT, default lane).

FOUND by the static mirror audit, and it is the same one-sidedness the ax flow side
had: the AA corner orchestrator passed `bc[0], bc[2], bc[4]` -- the LOW face of each axis -- as
the three periodicity flags of EVERY corner, while the `active` argument in the same call
correctly named that corner's own faces.  Only `(0,0,0)` was self-consistent; for
`(nx-1, 0, 0)` the x flag tested `bc[0]` instead of `bc[1]`, and so on for the other six.

Consequence: in a mixed-periodicity pair (`bc[0]` periodic while `bc[1]` is not, which the 3D
loader accepts) a corner decided whether to wrap using the FAR face's flag.  Bounded -- with
both faces of every pair non-periodic all three flags are False either way -- but it is exactly
the class of defect a mirror test cannot see (see
``), so it gets a source-level
gate rather than a numerical one.  The AB twin never had it: `_nee_ab_corner_3d(fx, fy, fz, ...)`
is called with each corner's own triple.

WHY THE EXISTING GUARD COULD NOT SEE IT
`tests/flow/test_3d_ab_nee_corner_guard.py` asserts `aa.count("BC_FLOW.periodic") >= 6` -- a
COUNT of the flag mentions.  All eight calls mention the same three faces, so the count is 24
whether they are the right faces or not.  This file checks the MAPPING.

WHY AST AND NOT A RUN
A behavioural leg needs strict AA + 3D + a mixed-periodicity pair, i.e. minutes of JIT, to
observe a corner that is already law-abiding in every configuration the suite runs.  The defect
is a property of the source, so the gate is a property of the source.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

BOUNDARY = Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM3D" / "_boundary.py"
CALLEE = "apply_corner_equilibrium_aa"
AXES = (("nx", 0), ("ny", 2), ("nz", 4))          # (index variable, the LOW face number)


def _expected_faces(coords: list[str]) -> list[int]:
    """The three face numbers a corner at these coordinates must consult."""
    faces = []
    for text, (var, lo) in zip(coords, AXES):
        hi = f"self.{var} - 1"
        if text.strip() == "0":
            faces.append(lo)
        elif text.replace(" ", "") == hi.replace(" ", ""):
            faces.append(lo + 1)
        else:
            faces.append(-1)                      # unparsable coordinate: report it
    return faces


def _check(source: str) -> list:
    """Every corner call's flags against its own coordinates.  Pure text in, problems out."""
    problems = []
    tree = ast.parse(source)
    corners = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if CALLEE not in ast.unparse(node.func):
            continue
        corners += 1
        texts = [ast.unparse(a) for a in node.args]
        coords = [t.strip() for t in texts[:3]]
        want = _expected_faces(coords)
        flags = []
        for t in texts:
            m = re.search(r"self\.bc\[(\d+)\]\s*==\s*BC_FLOW\.periodic", t)
            if m:
                flags.append(int(m.group(1)))
        if len(flags) != 3:
            problems.append(f"corner {coords}: {len(flags)} periodicity flag(s), expected 3")
            continue
        if flags != want:
            problems.append(
                f"corner {coords}: flags test faces {flags}, its own faces are {want}")
    if corners != 8:
        problems.append(f"found {corners} corner call(s) to {CALLEE}, expected 8")
    return problems


def _live_source() -> str:
    return BOUNDARY.read_text(encoding="utf-8")


def test_each_corner_tests_its_own_faces():
    problems = _check(_live_source())
    assert not problems, (
        "the AA corner orchestrator is testing the wrong faces' periodicity:\n  "
        + "\n  ".join(problems)
        + "\nA corner must ask about the three faces that meet at it; asking about the far "
          "face makes a mixed-periodicity pair behave differently at the two ends."
    )


def test_the_checker_has_teeth():
    """The historical pattern must be reported, and `(0,0,0)` must stay clean.

    The planted source below is the pre- code verbatim in the part that matters:
    all eight corners passing `bc[0], bc[2], bc[4]`.
    """
    planted = _live_source()
    planted = re.sub(r"self\.bc\[1\] == BC_FLOW\.periodic",
                     "self.bc[0] == BC_FLOW.periodic", planted)
    planted = re.sub(r"self\.bc\[3\] == BC_FLOW\.periodic",
                     "self.bc[2] == BC_FLOW.periodic", planted)
    planted = re.sub(r"self\.bc\[5\] == BC_FLOW\.periodic",
                     "self.bc[4] == BC_FLOW.periodic", planted)
    problems = _check(planted)
    assert len(problems) == 7, (
        f"the checker reported {len(problems)} problem(s) for the historical pattern; seven "
        f"corners were wrong and (0,0,0) was right:\n  " + "\n  ".join(problems))
    assert not any("['0', '0', '0']" in p for p in problems), (
        "(0,0,0) was self-consistent in the defect and must stay reported as correct")
    assert all(any(c in p for c in ("'self.nx - 1'", "'self.ny - 1'", "'self.nz - 1'"))
               for p in problems), "a flagged corner has no high-face coordinate"
