"""Audit the provenance of the parity evidence: does every CSV describe the leg it sits in?

Each probe CSV starts with a header line like

    #,"LBM simulation: park6_T783_3d150_judge, dx=0.001, dt=0.0025, nx=53, ny=53, nz=300"

so the file carries its own geometry.  A tree assembled from several runs (or a leg that
was silently rebuilt with another config) shows up as mixed or impossible headers — the
failure mode that once put pre-fix ax legs into a published table.

Checks per leg directory (one directory per leg, holding several *.csv):
  1. every CSV in the directory reports the SAME header (mixed provenance -> FAIL);
  2. `dx`/`dt` are positive and match the leg's suffix (ax legs: nx=27, ny=300; 3D: 53×53×300);
  3. the case name in the header contains the leg's tag (T633 … T879).

Usage: python scripts/experiments/evidence_provenance_audit.py --root runs/park6_six
Exit: 0 all legs consistent, 1 any leg inconsistent or empty, 2 no legs found (NO TEETH).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HEADER = re.compile(
    r"LBM simulation: (?P<name>[^,]+), dx=(?P<dx>[0-9.eE+-]+), dt=(?P<dt>[0-9.eE+-]+), "
    r"nx=(?P<nx>\d+), ny=(?P<ny>\d+)(?:, nz=(?P<nz>\d+))?"
)
GEOMETRY = {"ax": (27, 300, 300), "3d": (53, 53, 300)}
BARE_TAG = re.compile(r"^T\d{3}$")


def parse_header(path: Path) -> tuple[str, float, float, tuple[int, int, int | None]] | None:
    with path.open(encoding="utf-8", errors="replace") as fh:
        first = fh.readline().strip()
    m = HEADER.search(first)
    if not m:
        return None
    return (
        m.group("name"),
        float(m.group("dx")),
        float(m.group("dt")),
        (int(m.group("nx")), int(m.group("ny")),
         int(m.group("nz")) if m.group("nz") else None),
    )


def leg_kind(name: str) -> str | None:
    low = name.lower()
    if "_ax" in low:
        return "ax"
    if "_3d" in low:
        return "3d"
    return None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/park6_six")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"NO TEETH: {root} is not a directory")
        return 2
    legs = sorted({p.parent for p in root.rglob("TS_surface_point.csv")})
    if not legs:
        print(f"NO TEETH: no probe CSVs under {root}")
        return 2

    failures = 0
    for leg in legs:
        tag = leg.name
        # Probe CSVs usually live one level down (runs/<root>/<leg>/<T###>/*.csv), so the
        # caliper name is the parent when the directory itself is just "T783".
        caliper = leg.parent.name if BARE_TAG.match(tag) else tag
        kind = leg_kind(caliper)
        csvs = sorted(leg.glob("*.csv"))
        headers = {}
        for c in csvs:
            h = parse_header(c)
            if h is None:
                print(f"FAIL {leg}: {c.name} has no parseable header")
                failures += 1
                continue
            headers.setdefault(h, []).append(c.name)
        if len(headers) > 1:
            print(f"FAIL {leg}: {len(headers)} distinct headers -> mixed provenance")
            for h, names in headers.items():
                print(f"      {h[0]} dx={h[1]} dt={h[2]} shape={h[3]} <- {', '.join(names)}")
            failures += 1
            continue
        if not headers:
            continue
        (name, dx, dt, shape), names = next(iter(headers.items()))
        problems = []
        if dx <= 0.0 or dt <= 0.0:
            problems.append(f"non-positive dx/dt ({dx}, {dt})")
        if kind and shape != GEOMETRY[kind]:
            problems.append(f"{kind} leg reports shape {shape}, expected {GEOMETRY[kind]}")
        t_match = re.search(r"T(\d{3})", tag)
        if t_match and t_match.group(1) not in name:
            problems.append(f"header name {name!r} does not carry T{t_match.group(1)}")
        if problems:
            print(f"FAIL {leg}: " + "; ".join(problems))
            failures += 1
        else:
            print(f"ok   {leg}: {name} dx={dx} dt={dt} shape={shape} ({len(names)} files)")

    print(f"\nlegs audited: {len(legs)}, failures: {failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
