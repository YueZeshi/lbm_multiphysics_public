# -*- coding: utf-8 -*-
"""Role: Guard that no shipped 3D config samples an advective boundary flux on a WALL face.

Callers: ``make test-fast`` (tests/misc), R62 gate.

Why: ``src/LBM/sampling.py::_parse_flux_face`` defaults a face-less ``outlet_flux`` to ``x+``
and an ``inlet_flux`` to ``x-``. That is the right streamwise default for 2D-x cases and for ax
(where ``z+`` is the axial outlet), but every 3D twin puts its flow outlet on the ``up`` face
(y-normal) and keeps ``x+/x-`` as walls. A wall-face flux sampler reports exactly zero advective
flux, so the "mass leaving the domain" channel reads ~1e-13 kg while the ledger is short by tens
of percent of the initial charge -- a silent measurement defect, not a solver one.

The gate reads the git-tracked corpus (R51), parses each config's own ``boundaryCondition``
block, and asserts:
  * a 3D flux sampler either declares ``face`` or its historical default face is not a wall;
  * a declared ``face`` whose flow BC is a wall is rejected too (same dead channel, now explicit).

Teeth: ``_offenders`` is driven by a text-level parser that is tested against a planted good and
a planted bad config, and the corpus denominator must be non-empty.

Census exemption (R62): a config that samples the flux on ALL SIX faces is a deliberate face
census -- the ledger-investigation legs need the per-face readings to prove which face carries the
flow, and the wall-face rows are then the *negative control*, not a silent default. Such a config is
exempt, but only wholesale: a census must cover every face, so a config that samples two wall faces
and stops is still red.
"""
from __future__ import annotations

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

FACE_INFO = {
    "left": ("x", -1), "right": ("x", +1),
    "down": ("y", -1), "up": ("y", +1),
    "forward": ("z", -1), "back": ("z", +1),
}
FACE_LABEL = {v: k for k, v in FACE_INFO.items()}
DEFAULT_OUTLET = ("x", +1)
DEFAULT_INLET = ("x", -1)
WALL_TYPES = {"wall"}


def _tracked_configs() -> list[Path]:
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


def _flow_types(lines: list[str]) -> dict[str, str]:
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


def _is_3d(lines: list[str]) -> bool:
    """3D configs declare the forward/back face pair; 2D and ax never do."""
    return any(m and m.group(2) == "forward"
               for m in (_BC_HEAD_RE.match(line) for line in lines))


def _flux_items(lines: list[str]) -> list[tuple[str, str, str | None]]:
    """Return (kind, label, declared_face_key or None) for every flux sampler."""
    items: list[tuple[str, str, str | None]] = []
    i = 0
    while i < len(lines):
        m = _TYPE_RE.match(lines[i])
        if not m:
            i += 1
            continue
        indent, kind = m.group(1), m.group(2)
        label = f"{kind}@{i + 1}"
        face = None
        j = i + 1
        while j < len(lines):
            nxt = lines[j]
            if not nxt.strip():
                j += 1
                continue
            if nxt.lstrip().startswith("- ") or not nxt.startswith(indent):
                break
            fm = _FACE_RE.match(nxt)
            if fm:
                face = fm.group(1)
                break
            j += 1
        items.append((kind, label, face))
        i += 1
    return items


def _offenders(text: str) -> list[str]:
    """Problems in one config's text (empty list = clean, or not a 3D flux config)."""
    lines = text.split("\n")
    if not _is_3d(lines):
        return []
    types = _flow_types(lines)
    if not types:
        return []
    items = _flux_items(lines)
    declared = {_parse_face_key(face) for _, _, face in items if face}
    if declared >= set(FACE_INFO.values()):
        return []  # deliberate six-face census: wall rows are the negative control
    problems: list[str] = []
    for kind, label, face in items:
        default = DEFAULT_OUTLET if kind == "outlet_flux" else DEFAULT_INLET
        target = default if face is None else _parse_face_key(face)
        if target is None:
            problems.append(f"{label}: unsupported face={face!r}")
            continue
        bc_face = FACE_LABEL[target]
        flow = types.get(bc_face, "wall")
        if flow in WALL_TYPES:
            problems.append(
                f"{label}: samples {bc_face} (flow.type={flow}) "
                f"-- a wall face carries no advective flux"
                + ("" if face else "; add `face: <x|y|z><+|->` to the sampler")
            )
    return problems


def _parse_face_key(raw: str) -> tuple[str, int] | None:
    label = str(raw).strip().lower()
    if len(label) != 2 or label[0] not in ("x", "y", "z") or label[1] not in ("+", "-"):
        return None
    return (label[0], +1 if label[1] == "+" else -1)


def test_no_shipped_3d_config_samples_a_wall_face() -> None:
    files = _tracked_configs()
    scanned = flux_configs = 0
    failures: list[str] = []
    for path in files:
        if not path.is_file():
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8")
        if "outlet_flux" not in text and "inlet_flux" not in text:
            continue
        flux_configs += 1
        problems = _offenders(text)
        if problems:
            failures.append(f"{path.relative_to(ROOT)}: " + "; ".join(problems))
    # teeth: the denominator must be real
    assert scanned > 100, f"scanned only {scanned} configs"
    assert flux_configs > 10, f"only {flux_configs} configs carry a flux sampler"
    assert not failures, "wall-face flux samplers in 3D configs:\n" + "\n".join(failures)


def test_detector_flags_a_wall_face_and_accepts_the_outlet_face() -> None:
    bad = """
boundaryCondition:
  left:
    flow:
      type: wall
  right:
    flow:
      type: wall
  down:
    flow:
      type: inlet
  up:
    flow:
      type: outlet_pressure
  forward:
    flow:
      type: wall
  back:
    flow:
      type: wall
sampling:
  - type: outlet_flux
    field: tar.S
"""
    good = """
boundaryCondition:
  left:
    flow:
      type: wall
  up:
    flow:
      type: outlet_pressure
  forward:
    flow:
      type: wall
  back:
    flow:
      type: wall
  down:
    flow:
      type: inlet
  right:
    flow:
      type: wall
sampling:
  - type: outlet_flux
    face: y+
    field: tar.S
"""
    assert _offenders(bad), "the detector must flag a face-less outlet_flux on a wall x+ face"
    assert not _offenders(good), "an outlet_flux on the actual outlet face must pass"
    assert _offenders(good).__class__ is list


def test_declared_wall_face_is_rejected() -> None:
    text = """
boundaryCondition:
  left:
    flow:
      type: wall
  right:
    flow:
      type: wall
  down:
    flow:
      type: inlet
  up:
    flow:
      type: outlet_pressure
  forward:
    flow:
      type: wall
  back:
    flow:
      type: wall
sampling:
  - type: outlet_flux
    face: x+
    field: syngas.S
"""
    problems = _offenders(text)
    assert problems and "right" in problems[0], problems


def test_six_face_census_is_exempt_but_a_partial_census_is_not() -> None:
    """A census must cover every face; two wall faces alone are still a dead channel."""
    header = """
boundaryCondition:
  left:
    flow:
      type: wall
  right:
    flow:
      type: wall
  down:
    flow:
      type: inlet
  up:
    flow:
      type: outlet_pressure
  forward:
    flow:
      type: wall
  back:
    flow:
      type: wall
sampling:
"""
    census = header + "".join(
        f"  - type: outlet_flux\n    face: {f}\n    field: tar.S\n"
        for f in ("x-", "x+", "y-", "y+", "z-", "z+")
    )
    partial = header + "".join(
        f"  - type: outlet_flux\n    face: {f}\n    field: tar.S\n" for f in ("x-", "x+")
    )
    assert not _offenders(census), "a six-face census is a deliberate negative-control set"
    assert _offenders(partial), "two wall faces without the other four is still a dead channel"


def test_2d_configs_keep_the_historical_x_default() -> None:
    """The 2D/ax default (x+ / z+) is streamwise and must not be flagged."""
    two_d = """
boundaryCondition:
  left:
    flow:
      type: inlet
  right:
    flow:
      type: outlet
  down:
    flow:
      type: wall
  up:
    flow:
      type: wall
sampling:
  - type: outlet_flux
    field: tar.S
"""
    assert not _offenders(two_d)


if __name__ == "__main__":  # pragma: no cover - manual census
    total = 0
    for path in _tracked_configs():
        if not path.is_file():
            continue
        problems = _offenders(path.read_text(encoding="utf-8"))
        if problems:
            total += 1
            print(f"{path.relative_to(ROOT)}: " + "; ".join(problems))
    print(f"configs with wall-face flux samplers: {total}")
    sys.exit(1 if total else 0)
