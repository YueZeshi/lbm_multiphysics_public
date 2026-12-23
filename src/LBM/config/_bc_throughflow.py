"""Role: 3D 入口面的「法向通流」判据 —— 入口速度在面法向上的分量为 0 时必须响亮暴露。

Callers: `src/LBM/app.py`（加载期 ERROR 日志）、`src/LBM/config/_config_validator.py`（`-k` 拒绝）、
`tests/misc/test_bc_throughflow.py`（语料门 + 提示语义腿）。

Why: 3D 的面法向由面名决定（`src/LBM/LBM3D/_bchandler.py:70-81` `_face_axis_3d`：left/right = x、
down/up = y、forward/back = z）。入口速度只在该面的法向分量上有意义，法向分量为 0 时这个面**不携带
通流**，整个域退化成「封闭炉」——六温度 3D 孪生就是这样：ax 有 0.01 m/s 的轴向入流，3D 的入口挂在
y 法向的 `down` 面上却给了 `[0, 0, 0.01]`，于是法向入流恒为 0，而日志一声不响（README §7.22）。
"""

from __future__ import annotations

import pathlib

#: 3D 面名 → 法向轴（`src/LBM/LBM3D/_bchandler.py` `_face_axis_3d` 的同一张表）。
FACE_NORMAL_AXIS_3D: dict[str, int] = {
    "left": 0,
    "right": 0,
    "down": 1,
    "up": 1,
    "forward": 2,
    "back": 2,
}

_AXIS_NAME = {0: "x", 1: "y", 2: "z"}

#: 3D 面名 → 该面上「指向域内」的法向符号（`_bchandler._neighbor_3d`：face 4/forward 在 k=0、
#: face 5/back 在 k=nz−1；left 在 i=0、right 在 i=nx−1；down 在 j=0、up 在 j=ny−1）。
FACE_INWARD_SIGN_3D: dict[str, int] = {
    "left": 1,
    "right": -1,
    "down": 1,
    "up": -1,
    "forward": 1,
    "back": -1,
}

#: 已被归档战役占用、不得再新增的旧路径（语料门与 `-k` 都读它）。
BASELINE_NAME = "legacy_tangential_inlet_baseline.txt"
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def baseline_path() -> pathlib.Path:
    """Path of the legacy baseline file (repo-relative `configs/...` keys)."""
    return _REPO_ROOT / "scripts" / "experiments" / BASELINE_NAME


def load_baseline() -> set[str]:
    """Read the legacy baseline; a missing/empty file is a loud failure (NO TEETH)."""
    path = baseline_path()
    if not path.is_file():
        raise RuntimeError(f"{path} is missing: the legacy-inlet baseline must exist (README §7.22)")
    entries = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not entries:
        raise RuntimeError(f"{path} lists 0 configs: the baseline has NO TEETH (README §7.22)")
    return entries


def baseline_key(source_path) -> str | None:
    """Normalise a config path to the baseline's repo-relative posix form."""
    if source_path is None:
        return None
    p = pathlib.Path(str(source_path))
    try:
        rel = p.resolve().relative_to(_REPO_ROOT)
    except (ValueError, OSError):
        rel = p
    return rel.as_posix()


def inlet_throughflow_advice(face: str, velocity) -> str | None:
    """Return an actionable message when a 3D inlet face carries no normal velocity.

    None means either the face is not a 3D face name, the velocity cannot be parsed, or the
    normal component is non-zero (the legal case).  `abs(normal) > 0` rather than a tolerance:
    a run with a 1e-12 m/s normal inflow is still a closed furnace in practice, but the config
    layer must not invent thresholds (R16) — the zero test is the only exact judgement.
    """
    axis = FACE_NORMAL_AXIS_3D.get(face)
    if axis is None:
        return None
    try:
        comps = [float(v) for v in list(velocity or [])]
    except (TypeError, ValueError):
        return None
    comps += [0.0] * (3 - len(comps))
    if abs(comps[axis]) > 0.0:
        return None
    tangent = [comps[a] for a in range(3) if a != axis]
    return (
        f"boundaryCondition.{face}.flow.type: inlet is on the {face} face, whose normal is "
        f"{_AXIS_NAME[axis]}; the prescribed velocity {comps} has a ZERO {_AXIS_NAME[axis]} component "
        f"(tangential part {tangent}), so this face carries NO through-flow and the domain becomes a "
        f"closed furnace. Put the inlet on the face whose normal follows the flow direction "
        f"(forward/back for a z-axis tube) or give it a non-zero {_AXIS_NAME[axis]} component. "
        f"Legacy 3-D twins are listed in scripts/experiments/{BASELINE_NAME} (README §7.22)."
    )


def inlet_sign_advice(face: str, velocity) -> str | None:
    """Return an actionable message when a 3D inlet velocity points OUT of the domain.

    None means the face is not a 3D face name, the velocity cannot be parsed, the normal
    component is zero (that case belongs to :func:`inlet_throughflow_advice`), or the sign is
    the legal inward one.

    Why (measured 2026-11-14): an inlet on `back` (z+, inward = −z) carrying `[0, 0, +0.01]`
    passed every existing check — the normal component is non-zero — and then produced
    `RHO: NaN/Inf` at `(0, 0, 1)` after ~5400 steps, because the inflow populations were
    stamped with the sign of an outflow.  The sign is knowable from the face name alone, so
    it must be a load-time error rather than a runtime NaN (R16).
    """
    axis = FACE_NORMAL_AXIS_3D.get(face)
    if axis is None:
        return None
    try:
        comps = [float(v) for v in list(velocity or [])]
    except (TypeError, ValueError):
        return None
    comps += [0.0] * (3 - len(comps))
    if comps[axis] == 0.0:
        return None
    inward = FACE_INWARD_SIGN_3D[face]
    if comps[axis] * inward > 0:
        return None
    want = "+" if inward > 0 else "-"
    return (
        f"boundaryCondition.{face}.flow.velocity={comps} points OUT of the domain: on the {face} face "
        f"the inward {_AXIS_NAME[axis]} direction is {want}{_AXIS_NAME[axis]}, so an inlet there needs a "
        f"{want} {_AXIS_NAME[axis]} component. As written the inflow populations are stamped with the sign "
        f"of an outflow and the first steps go NaN (measured 2026-11-14). Either flip the sign or move the "
        f"inlet to the opposite face."
    )

