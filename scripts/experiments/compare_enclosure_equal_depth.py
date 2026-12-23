"""Role: equal-depth, geometry-matched comparison of the 3D box arms against the ax
axisymmetric arms for the park6 T879 leg (defect attribution: enclosure vs radiation).

Callers: manual (evidence tool for
    tests/docs/experiments/park6_3d_2026-11-01/README.md sections 7.11/7.13/8.4,
    regeneration command is quoted there).

Why this exists: the surface samplers named ``TS_surface`` are legacy point probes
that snap to ``int(round(z/dx))`` cells, so 3D and ax can report different physical
depths under the same name, and the ax legs come in two enclosures (narrow tube
nx=27 for the 53 mm box, wide tube nx=54 for the 106 mm box).  Comparing the wrong
pair silently turns "geometry mismatch" into "solver disagreement".  This tool reads
only the *equal-depth* probes (``TS_d10p5``/``TS_d11p5``/``TS_d12p5`` and the finer
grid variants) and prints/records the matched pairs.

Arms are read from ``runs/park6_depth`` (gitignored) and the resulting table plus a
copy of the raw probe CSVs are archived under the evidence directory (R68).

Exit codes: 0 = table built, 2 = NO TEETH (an expected arm or probe is missing).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPTH_ROOT = ROOT / "runs/park6_depth"
EVID = ROOT / "tests/docs/experiments/park6_3d_2026-11-01"

# arm -> (probe basenames in reporting order, archive subdir or None)
ARMS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "3d_1mm": (("TS_d10p5", "TS_d11p5", "TS_d12p5"), "3d_box53_1mm_depth"),
    "3d_box106": (("TS_d10p5", "TS_d11p5", "TS_d12p5"), "3d_box106_1mm_depth"),
    "ax_1mm": (("TS_d10p5", "TS_d11p5", "TS_d12p5"), "ax_narrow_1mm_depth"),
    "ax_wide_1mm": (("TS_d10p5", "TS_d11p5", "TS_d12p5"), "ax_wide_1mm_depth"),
    "ax_1mm_bandwsolid": (("TS_d10p5", "TS_d11p5", "TS_d12p5"),
                                 "ax_narrow_1mm_bandwsolid_depth"),
}

# matched pairs: (3D arm, ax arm) -- both geometry-matched, same dx
PAIRS = (
    ("3d_1mm", "ax_1mm"),
    ("3d_box106", "ax_wide_1mm"),
    ("3d_1mm", "ax_1mm_bandwsolid"),
)


def read_last(path: Path) -> tuple[float, float] | None:
    if not path.exists():
        return None
    rows = [
        r
        for r in csv.reader(path.open(encoding="utf-8", newline=""))
        if r and r[0].strip() and not r[0].startswith("#")
    ]
    if not rows:
        return None
    return float(rows[-1][0]), float(rows[-1][1])


def probe_file(arm_dir: Path, base: str) -> Path | None:
    hits = sorted(arm_dir.rglob(f"{base}_point.csv"))
    return hits[0] if hits else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--depth", type=float, nargs="*", default=None,
                    help="depths (mm) to report; default = the probes present")
    ap.add_argument("--time", type=float, default=10.0, help="target sample time (s)")
    ap.add_argument("--csv", default=str(EVID / "enclosure_equal_depth_T879.csv"))
    ap.add_argument("--no-archive", action="store_true", help="skip raw CSV archiving")
    args = ap.parse_args(argv)

    table: dict[tuple[str, str], tuple[float, float] | None] = {}
    missing: list[str] = []
    for arm, (bases, _) in ARMS.items():
        arm_dir = DEPTH_ROOT / arm
        if not arm_dir.exists():
            missing.append(f"arm dir {arm_dir.relative_to(ROOT)}")
            continue
        for base in bases:
            f = probe_file(arm_dir, base)
            val = read_last(f) if f else None
            if val is None:
                missing.append(f"probe {arm}/{base}")
                continue
            table[(arm, base)] = val

    if missing:
        print("NO TEETH: cannot build the equal-depth table, missing:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 2

    depths = [b.replace("TS_d", "").replace("p", ".") for b in ARMS["3d_1mm"][0]]
    print(f"equal-depth probe temperatures at t~{args.time:g} s (K)")
    hdr = f"{'arm':28}" + "".join(f"{('d' + d + 'mm'):>12}" for d in depths)
    print(hdr)
    for arm in ARMS:
        cells = "".join(f"{table[(arm, b)][1]:12.2f}" for b in ARMS[arm][0])
        print(f"{arm:28}{cells}")

    print("\nmatched pairs (3D - ax, K)")
    print(f"{'pair':52}" + "".join(f"{('d' + d):>12}" for d in depths))
    rows = []
    for a3d, aax in PAIRS:
        diffs = []
        for b in ARMS[a3d][0]:
            d = table[(a3d, b)][1] - table[(aax, b)][1]
            diffs.append(d)
        label = f"{a3d} - {aax}"
        print(f"{label:52}" + "".join(f"{d:+12.2f}" for d in diffs))
        rows.append((label, *diffs))

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", *[f"delta_d{d}mm_K" for d in depths]])
        for row in rows:
            w.writerow([row[0], *[f"{v:.4f}" for v in row[1:]]])
    print(f"\nwrote {out.relative_to(ROOT)}")

    if not args.no_archive:
        for arm, (bases, sub) in ARMS.items():
            if not sub:
                continue
            dst = EVID / "raw_sampling" / sub / arm.replace(" ", "_")
            dst.mkdir(parents=True, exist_ok=True)
            for base in bases:
                f = probe_file(DEPTH_ROOT / arm, base)
                if f:
                    shutil.copy2(f, dst / f.name)
            print(f"archived {arm} -> {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

