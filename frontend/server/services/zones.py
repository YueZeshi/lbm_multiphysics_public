"""几何分区语义 —— STL 路径自愈 + zone role -> solid 装配序列。

与 YAML 序列化无关，只回答「哪些格点是固体、按什么顺序施加」。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .. import settings
from .units import _as_float

log = logging.getLogger("lbm_console.bridge")

def _heal_stl_paths(geometry: dict[str, Any]) -> dict[str, Any]:
    """STL zone 的 ``path`` 是建算例那台机器的绝对路径；换机/换工作区后按
    文件名在当前工作区 STL_DIR 找回（STL 由控制台上传，文件名即身份）。
    找不回时保留原值——求解器报错指向真实缺失，比静默替换更可诊断。
    """
    out: dict[str, Any] = {}
    for name, zone in geometry.items():
        if (isinstance(zone, dict) and str(zone.get("type")) == "stl"
                and zone.get("path") and not Path(str(zone["path"])).exists()):
            cand = settings.STL_DIR / Path(str(zone["path"])).name
            if cand.exists():
                zone = {**zone, "path": str(cand)}
                log.info("healed STL path for zone %s -> %s", name, cand)
        out[name] = zone
    return out


def _apply_zone_roles(cfg: dict[str, Any], porous_media: bool, assembly: list[dict[str, Any]] | None = None) -> None:
    """Per-zone material roles -> ordered initialCondition.solid entries.

    Zones may carry ``role``: "concrete" (impermeable wall), "poro" (porous
    solid, with optional ``porosity``/``darcy``) or "substract" (cavity —
    e.g. a tube bore or a square hole cut out of a block). Entries keep the
    zone order, which is the order the solver applies them in, so
    outer-shell first + substract after yields tubes/holes.
    Zones without a role default to concrete (poro when the porous module is
    on and no zone declares a role at all — the previous all-zones default).

    ``assembly`` (when non-empty) is the ordered step list from the Setup
    view and overrides plain zone order: ``{"kind": "zone", "key": ...}``
    steps emit that zone's entry, ``{"kind": "invert"}`` steps emit a global
    solid<->fluid flip at that position — so "draw bore -> invert -> add
    more solids inside the bore" is expressible.
    """
    geom = cfg.get("geometry") or {}
    if not geom:
        return
    if assembly:
        entries: dict[str, dict[str, Any]] = {}
        inv = 0
        for step in assembly:
            if not isinstance(step, dict):
                continue
            if str(step.get("kind")) == "invert":
                inv += 1
                entries[f"invert{inv}"] = {"zone": "ALL", "type": "invert"}
                continue
            name = str(step.get("key") or "")
            zone = geom.get(name)
            if not isinstance(zone, dict):
                continue  # zone deleted after the assembly was built
            role = str(zone.get("role") or "concrete").lower()
            entries[f"{role}_{name}"] = _zone_entry(name, zone, role)
        if entries:
            cfg.setdefault("initialCondition", {})["solid"] = entries
            return
    if not any(isinstance(z, dict) and z.get("role") for z in geom.values()):
        default_role = "poro" if porous_media else "concrete"
        entries = {
            "solid1": {"zone": "ALL", "type": default_role,
                       **({"porosity": 0.4, "porousModel": "darcy", "darcy": 2.5e6}
                          if default_role == "poro" else {})}
        }
    else:
        entries = {}
        for name, zone in geom.items():
            role = str(zone.get("role") or "concrete").lower()
            entries[f"{role}_{name}"] = _zone_entry(name, zone, role)
    cfg.setdefault("initialCondition", {})["solid"] = entries


def _zone_entry(name: str, zone: dict[str, Any], role: str) -> dict[str, Any]:
    """One ordered solid entry for a geometry zone, per its material role."""
    if role == "poro":
        return {
            "zone": name,
            "type": "poro",
            "porosity": _as_float(zone.get("porosity", 0.4), f"geometry.{name}.porosity"),
            "porousModel": "darcy",
            "darcy": _as_float(zone.get("darcy", 2.5e6), f"geometry.{name}.darcy"),
        }
    if role == "substract":
        return {"zone": name, "type": "substract"}
    return {"zone": name, "type": "concrete"}
