# -*- coding: utf-8 -*-
"""Role: Add the missing ``face:`` key to 3D ``outlet_flux``/``inlet_flux`` samplers.

Callers: one-off maintenance (this round's flux-face audit); ``--check`` is also usable as a
         quick census. The permanent guard lives in ``tests/misc/test_flux_sampler_face.py``.

Why: ``src/LBM/sampling.py::_parse_flux_face`` defaults a face-less ``outlet_flux`` to ``x+``
and an ``inlet_flux`` to ``x-``. That default is right for 2D x-streamwise cases and for ax
(axial ``z+``), but in the 3D twins the flow outlet is the ``up`` face (y-normal, face index 3)
and ``x+/x-`` are walls: the sampler then reports the wall's zero advective flux and the
"mass leaving the domain" channel reads ~1e-13 kg no matter what actually leaves. 39 shipped
3D configs had this (Michel: every 3D config with a flux sampler).

The tool only rewrites configs whose default face is a wall AND whose declared outlet/inlet
face is not a wall -- otherwise a human must look. Text surgery per R50 (no YAML round-trip),
UTF-8 in / UTF-8 out, LF preserved.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

_TYPE_RE = re.compile(r"^(\s*)-\s*type:\s*(outlet_flux|inlet_flux)\s*$")
_FACE_RE = re.compile(r"^\s*face:\s*(\S+)\s*$")
_BC_HEAD_RE = re.compile(r"^(\s*)(left|right|down|up|forward|back):\s*$")
_FLOW_RE = re.compile(r"^\s*flow:\s*$")
_FLOW_TYPE_RE = re.compile(r"^\s*type:\s*(\S+)\s*$")

# 3D boundaryCondition.<face>.flow.type -> (axis index, outward sign) as the solver sees it
# (src/LBM/LBM3D/_bchandler.py::_face_axis_3d: faces 0-1 x-normal, 2-3 y-normal, 4-5 z-normal;
#  boundaryName order = left,right,down,up,forward,back).
FACE_INFO = {
    "left": ("x", -1), "right": ("x", +1),
    "down": ("y", -1), "up": ("y", +1),
    "forward": ("z", -1), "back": ("z", +1),
}
DEFAULT_OUTLET = ("x", +1)
DEFAULT_INLET = ("x", -1)
WALL_FLOW_TYPES = {"wall"}


def tracked_configs() -> list[Path]:
    """Every git-tracked config (R51 corpus discipline), or raise loudly."""
    out = subprocess.run(
        ["git", "ls-files", "configs"], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"git ls-files configs failed: {out.stderr.strip()}")
    files = [ROOT / line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not files:
        raise RuntimeError("git ls-files configs returned no files: NO TEETH")
    return files


def flow_types(lines: list[str]) -> dict[str, str]:
    """Map boundaryCondition.<face>.flow.type for the six Cartesian faces."""
    types: dict[str, str] = {}
    face = None
    in_flow = False
    for line in lines:
        m = _BC_HEAD_RE.match(line)
        if m:
            face = m.group(2)
            in_flow = False
            continue
        if face is None:
            continue
        if _FLOW_RE.match(line):
            in_flow = True
            continue
        if in_flow:
            m2 = _FLOW_TYPE_RE.match(line)
            if m2:
                types[face] = m2.group(1)
                in_flow = False
    return types


def is_3d(lines: list[str]) -> bool:
    """3D configs declare the forward/back face pair (2D/ax never do)."""
    return any(_BC_HEAD_RE.match(line) and _BC_HEAD_RE.match(line).group(2) == "forward"
               for line in lines)


def face_key(axis_sign: tuple[str, int]) -> str:
    axis, sign = axis_sign
    return f"{axis}{'+' if sign > 0 else '-'}"


def desired_face(kind: str, types: dict[str, str], name: str) -> str:
    """The face whose flow BC is the actual outlet/inlet, as an ``x+/y-/z+`` key."""
    wanted = {"outlet_flux": ("outlet", "outlet_pressure"),
              "inlet_flux": ("inlet",)}[kind]
    matches = [(f, t) for f, t in types.items() if t in wanted]
    if len(matches) != 1:
        raise SystemExit(
            f"sampling item {name!r}: expected exactly one {kind} face, found "
            f"{[(f, t) for f, t in matches] or 'none'} in boundaryCondition; fix the config by hand."
        )
    return face_key(FACE_INFO[matches[0][0]])


def fix_config(path: Path, write: bool) -> tuple[int, int]:
    """Return (items_seen, items_fixed). Raises when a face-less item's default is not a wall."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.split("\n")
    if not is_3d(lines):
        return 0, 0
    types = flow_types(lines)
    if not types:
        return 0, 0
    out: list[str] = []
    seen = fixed = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _TYPE_RE.match(line)
        if not m:
            out.append(line)
            i += 1
            continue
        indent, kind = m.group(1), m.group(2)
        seen += 1
        # Look ahead over the item body (until the next '- ' or a dedent) for an explicit face.
        j = i + 1
        has_face = False
        while j < len(lines):
            nxt = lines[j]
            if not nxt.strip():
                j += 1
                continue
            if nxt.lstrip().startswith("- ") or not nxt.startswith(indent):
                break
            if _FACE_RE.match(nxt):
                has_face = True
                break
            j += 1
        out.append(line)
        i += 1
        if has_face:
            continue
        default = DEFAULT_OUTLET if kind == "outlet_flux" else DEFAULT_INLET
        default_label = next(f for f, s in FACE_INFO.items()
                             if FACE_INFO[f] == default)
        default_flow = types.get(default_label, "wall")
        if default_flow not in WALL_FLOW_TYPES:
            # The historical default already lands on a flow boundary: leave it alone.
            continue
        name = f"{path.name}:{i}"
        target = desired_face(kind, types, name)
        if target == face_key(default):
            continue
        out.append(f"{indent}  face: {target}")
        fixed += 1
    if write and fixed:
        new = "\n".join(out)
        if new != raw:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(new)
    return seen, fixed


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report only, do not write")
    ap.add_argument("--paths", nargs="*", default=None, help="restrict to these files")
    args = ap.parse_args(argv)

    files = [Path(p) if Path(p).is_absolute() else ROOT / p for p in args.paths] if args.paths \
        else tracked_configs()
    total_seen = total_fixed = touched = 0
    for path in files:
        if not path.is_file():
            continue
        seen, fixed = fix_config(path, write=not args.check)
        total_seen += seen
        total_fixed += fixed
        if fixed:
            touched += 1
            print(f"{'would fix' if args.check else 'fixed'}: {path.relative_to(ROOT)} ({fixed})")
    print(f"configs scanned={len(files)} flux_items={total_seen} "
          f"items_{'to_fix' if args.check else 'fixed'}={total_fixed} configs={touched}")
    if total_seen == 0:
        print("NO TEETH: no flux sampler found in the scanned corpus", file=sys.stderr)
        return 2
    return 1 if (args.check and total_fixed) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
