"""Role: build depth-profile sampling configs so every mesh samples the same physical depth.

Callers: throwaway analysis for the park6 3D-vs-ax surface comparison; the produced configs live
under `configs/park6_{3d,ax}*/…/depth/`.

Why this exists: the point sampler maps a location to a cell with `int(round(z / dx))`
(`src/LBM/sampling.py:422-424`), so a location `z = 0.1615 m` lands in a DIFFERENT cell centre for
every `dx` (1.0 mm -> 12.5 mm depth, 0.6625 mm -> 12.04 mm, 2.0 mm -> 13.0 mm). Comparing those
values across meshes therefore compares different physical points, which is not a mesh-convergence
test. This script picks, per arm and per requested depth, the cell whose centre is nearest that
depth and samples at `z = index * dx` (so the round() maps back to exactly that cell), then lets
the analysis interpolate every arm to one common depth.

R50 only: read-modify-write text surgery, every substitution counted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cell_index(z_center: float, depth_mm: float, dx: float) -> int:
    """Index of the cell whose CENTRE is nearest the requested depth.

    The point sampler stores ``int(round(z / dx))`` (``src/LBM/sampling.py:422-424``), so the cell
    centre of index ``k`` sits at ``(k + 0.5) * dx``; pick ``k`` for that centre, not for the raw
    depth, otherwise ``round()`` snaps several depths onto one cell.
    """
    return int(round((z_center + depth_mm / 1000.0) / dx - 0.5))


def depth_tag(depth_mm: float) -> str:
    if abs(depth_mm - round(depth_mm)) < 1e-9:
        return f"d{int(round(depth_mm))}"
    return "d" + f"{depth_mm:.2f}".rstrip("0").replace(".", "p")


def sub_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    assert count == 1, f"anchor {old!r} matched {count} times"
    return text.replace(old, new)


def build(src: Path, out: Path, kind: str, dx: float, z_center: float,
          depths: list[float], end: float, name: str, run_root: str,
          xy: float = 0.0265) -> dict:
    text = src.read_text(encoding="utf-8")

    items: list[str] = []
    mapping: dict[str, float] = {}
    for depth in depths:
        idx = cell_index(z_center, depth, dx)
        z = idx * dx
        tag = depth_tag(depth)
        actual = ((idx + 0.5) * dx - z_center) * 1000.0
        mapping[tag] = actual
        for field in ("TS.S", "TF.S"):
            if kind == "3d":
                items.append(
                    "  - type: point\n"
                    f"    field: {field}\n"
                    f"    name: {'TS' if field == 'TS.S' else 'TF'}_{tag}\n"
                    "    location:\n"
                    f"    - {xy}\n"
                    f"    - {xy}\n"
                    f"    - {z:.7f}\n"
                )
            else:
                items.append(
                    "  - type: point\n"
                    f"    field: {field}\n"
                    f"    name: {'TS' if field == 'TS.S' else 'TF'}_{tag}\n"
                    "    location:\n"
                    "    - 0.0\n"
                    f"    - {z:.7f}\n"
                )

    anchor = "radiationProperties:\n"
    text = sub_once(text, anchor, "".join(items) + anchor)

    # run control / naming / output
    lines = text.splitlines(keepends=True)
    out_lines = []
    for line in lines:
        if line.startswith("  name: "):
            out_lines.append(f"  name: {name}\n")
        elif line.startswith("  endTime: "):
            out_lines.append(f"  endTime: {end}\n")
        elif line.strip().startswith("output_dir: "):
            indent = line[: len(line) - len(line.lstrip())]
            out_lines.append(f"{indent}output_dir: {run_root}/T879\n")
        else:
            out_lines.append(line)
    text = "".join(out_lines)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return mapping


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=("3d", "ax"), required=True)
    ap.add_argument("--dx", type=float, required=True)
    ap.add_argument("--z-center", type=float, default=0.15)
    ap.add_argument("--depths", default="10.5,11.0,11.5,12.0,12.5")
    ap.add_argument("--end", type=float, default=10.0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--xy", type=float, default=0.0265)
    args = ap.parse_args(argv)

    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    mapping = build(Path(args.src), Path(args.out), args.kind, args.dx,
                    args.z_center, depths, args.end, args.name, args.run_root, args.xy)
    print(args.out)
    for tag, depth in mapping.items():
        print(f"  {tag}: sampled cell centre at {depth:.3f} mm depth")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
