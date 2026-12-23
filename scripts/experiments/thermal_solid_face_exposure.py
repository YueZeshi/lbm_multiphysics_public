r"""Exposure census: `thermalSolid` face BCs that the solid transport may never see.

Trigger (this session).  The new 3D analytic conduction gate could
not be calibrated: with the z flow faces on `wall`, a `fixedValue` TS face left
the whole slab at its initial temperature (`sum(S)` exactly 0.0 after 4608
steps), while with the z flow faces `periodic` the stamped cell read exactly the
boundary value but the far face ran cold below the initial temperature at
unchanged total enthalpy.  Those are the two books-of-account signatures this
repository has catalogued before -- the ax conduction gate carries the same
finding in its own comment ("an S-only stamp never enters the transport", which
is why it re-writes `TS_g_comp` AND `TS_G_comp` every step).

Before deciding whether that is a live problem or only a fixture problem, the
question is who asks for it.  A declared `thermalSolid` fixedValue/ramp face
sitting on a NON-periodic flow face is the configuration that would depend on the
scalar closure writing the solid transport.  This script counts those, per format,
over the tracked corpus (git-tracked + recursive + parsed values -- the single
corpus definition this repo settled on after three separate glob-orbit failures).

It reports; it does not judge.  A count of 0 means the pattern is not in
production use, which is exactly what made the ax `conductivity: mixture` and
`Schmidt` rejections cheap to land.

Usage:
    .venv/Scripts/python.exe scripts/experiments/thermal_solid_face_exposure.py
    .venv/Scripts/python.exe scripts/experiments/thermal_solid_face_exposure.py --check
"""
from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Face-name -> the flow-BC types whose scalar closure is the only writer on that
# face (a periodic face wraps by streaming and is documented as "skipped").
NON_PERIODIC_FLOW = {"wall", "inlet", "inlet_flow", "outlet", "outlet_pressure",
                     "outlet_convective", "pressure_inlet", "symmetric", None}
TS_MATTERS = {"fixedValue", "ramp", "constantRate", "periodicRamp"}


def tracked_configs() -> list[Path]:
    """git-tracked configs, recursively.  Never a plain glob (AGENTS: an
    untracked local file is not a shipped configuration, and `configs/*.yaml`
    silently misses `configs/studies/**`)."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "configs"], cwd=ROOT, capture_output=True,
        check=True, encoding="utf-8",
    ).stdout
    return [ROOT / p for p in out.split("\0") if p.endswith((".yaml", ".yml"))]


def fmt_of(cfg: dict) -> str:
    basic = cfg.get("basic") or {}
    if basic.get("axisym"):
        return "ax"
    return {2: "2d", 3: "3d"}.get(int(basic.get("dimension", 2) or 2), "?")


def main(argv=None) -> int:
    import argparse

    from ruamel.yaml import YAML

    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="exit 1 if any non-ax config depends on the closure")
    args = ap.parse_args(argv)

    yaml = YAML()
    per_format: Counter[str] = Counter()
    exposed: list[tuple[str, str, str]] = []
    scanned = 0
    unreadable: list[str] = []

    for path in tracked_configs():
        try:
            cfg = yaml.load(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            unreadable.append(f"{path.name}: {type(exc).__name__}")
            continue
        if not isinstance(cfg, dict):
            continue
        scanned += 1
        fmt = fmt_of(cfg)
        bc = cfg.get("boundaryCondition") or {}
        for face, spec in bc.items():
            if not isinstance(spec, dict):
                continue
            flow = (spec.get("flow") or {}).get("type")
            ts = (spec.get("thermalSolid") or {}).get("type")
            if ts in TS_MATTERS and (flow in NON_PERIODIC_FLOW or flow is None):
                per_format[fmt] += 1
                exposed.append((str(path.relative_to(ROOT)), str(face),
                                f"flow={flow} ts={ts}"))

    print(f"scanned {scanned} tracked configs "
          f"({len(unreadable)} unreadable: {unreadable[:3]})")
    print("declared solid-temperature face BCs on a non-periodic flow face, "
          "by format:")
    for fmt, n in sorted(per_format.items()):
        print(f"  {fmt:4s} {n}")
    if not per_format:
        print("  (none)")

    print("\nfirst 20 sites:")
    for f, face, how in exposed[:20]:
        print(f"  {f}  {face:6s}  {how}")
    if len(exposed) > 20:
        print(f"  ... {len(exposed) - 20} more")

    print(f"\ntotal sites: {len(exposed)};  "
          f"cartesian (2D/3D) sites: {sum(v for k, v in per_format.items() if k != 'ax')}")
    if args.check and per_format.get("3d", 0) + per_format.get("2d", 0) > 0:
        print("--check: FAIL, in-production 2D/3D configs depend on the closure")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
