"""求解器脱机时的本地装配器。

不 import 任何求解器符号 —— 求解器缺席时 Console 仍能建算例、存 YAML。
"""
from __future__ import annotations

from typing import Any

# ── Fallback builder (solver-offline path) ───────────────────────
_FACES_2D = ("left", "right", "down", "up")
_FACES_3D = _FACES_2D + ("forward", "back")
_DEFAULT_BC = {
    "left": "inlet",
    "right": "outlet",
    "down": "wall",
    "up": "wall",
    "forward": "wall",
    "back": "wall",
}


def _v3(seq: list[float] | None) -> list[float]:
    s = list(seq or [])
    return (s + [0.0] * 3)[:3]


def _fallback_build(**kw: Any) -> dict[str, Any]:
    dim = int(kw.get("dim", 2))
    nx, ny, nz = int(kw.get("nx", 200)), int(kw.get("ny", 50)), int(kw.get("nz", 1))
    dx, dt = float(kw.get("dx", 1e-3)), float(kw.get("dt", 1e-5))
    steps = int(kw.get("steps", 1000))
    geom = [nx * dx, ny * dx] if dim == 2 else [nx * dx, ny * dx, nz * dx]

    faces = _FACES_2D if dim == 2 else _FACES_3D
    bc_overrides: dict[str, str] = kw.get("bc") or {}
    boundary: dict[str, Any] = {}
    for face in faces:
        btype = bc_overrides.get(face, _DEFAULT_BC[face])
        entry: dict[str, Any] = {"flow": {"type": btype}}
        if btype == "inlet":
            entry["flow"]["velocity"] = _v3(kw.get("inlet_velocity"))
        if btype == "outlet":
            entry["flow"]["rho"] = 1.0
        boundary[face] = entry

    basic: dict[str, Any] = {
        "name": kw.get("name", "case"),
        "dimension": dim,
        "arch": kw.get("arch", "cpu"),
        "collisionModel": str(kw.get("collision", "bgk")).upper(),
        "solver_type": "slbm" if str(kw.get("streaming")) == "slbm" else "lbm",
    }
    if kw.get("axisym") and dim == 2:
        basic["axisym"] = True
    cfg: dict[str, Any] = {
        "basic": basic,
        "module": {
            "flow": True,
            "temperature": bool(kw.get("temperature")),
            "chemistry": bool(kw.get("chemistry")),
            "porous_media": bool(kw.get("porous_media")),
            "radiation": bool(kw.get("radiation")),
        },
        "spaceControl": {"geometry": geom, "DX": dx},
        "timeControl": {"DT": dt, "endTime": steps * dt},
        "flowProperties": {
            "viscosity": kw.get("viscosity", 1e-5),
            "streaming": kw.get("streaming", "ab"),
        },
        "boundaryCondition": boundary,
    }
    if kw.get("body_force"):
        cfg["flowProperties"]["bodyForce"] = _v3(kw.get("body_force"))
    if kw.get("initial_velocity"):
        cfg["initialCondition"] = {"velocity": _v3(kw.get("initial_velocity"))}
    if kw.get("geometry"):
        cfg["geometry"] = kw["geometry"]
    return cfg
