"""Is the hot spot at the axis, or off-centre?  Compare the radial TS probes.

The campaign's "centre hot spot" is read from `TS_center_point.csv`, whose location is
`[0.0, 0.15]`.  On ax the first CELL sits at r = dx/2 (the axis is a face, not a cell
centre), so that probe samples row 0 at r = 0.5 mm, not r = 0.  If the real hot spot were
an off-axis shell, the centre probe would understate it.

Each leg also samples the equator (z = 0.15 m) at two further radii -- `TS_ofm` at
r = 6.25 mm and `TS_ofs` at 12.20 mm -- plus `TS_surface` on the axis at the sphere top.
This instrument reports, per level and scheme, the peak `TS - bath` and its time at every
available radius, so the radial position of the hot spot is measured rather than assumed.

Usage
    .venv/Scripts/python.exe scripts/experiments/ax_radial_hotspot_probe.py
    .venv/Scripts/python.exe scripts/experiments/ax_radial_hotspot_probe.py --levels 633,688

ASCII output for the GBK console.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from park5_overheat_shape import leg_dir as _shared_leg_dir  # noqa: E402

LEVELS = (633, 688, 736, 783, 831, 879)
FAMILIES = (("park5", "_park5"), ("m3", "_paperprop"))
# probe name -> (radius label, is the campaign's centre probe)
PROBES = (
    ("center", "r=0.5mm(cell0)"),
    ("ofm", "r=6.25mm"),
    ("ofs", "r=12.20mm"),
    ("surface", "axis,surf z"),
)


def leg_dir(level: int, stem: str) -> Path | None:
    """Delegated: the prefix-collision guard lives in exactly one place.

    `_park6` is a prefix of `_park6comsol`, so the obvious
    `glob(f"sampling_ofcp_T{level}{stem}*")` matches both families; the shared
    implementation in `park5_overheat_shape.py` prefers the exact name and skips
    sibling stems that merely start with ours (report §8's collision class).
    Delegating also inherits its `LBM_SAMPLING_ROOT` support.
    """
    return _shared_leg_dir(level, stem)


def series(path: Path) -> tuple[list[float], list[float]]:
    t: list[float] = []
    temp: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 2:
            continue
        try:
            t.append(float(parts[0]))
            temp.append(float(parts[1]))
        except ValueError:
            continue
    return t, temp


def peak(path: Path, bath: float) -> tuple[float, float] | None:
    if not path.is_file():
        return None
    t, temp = series(path)
    if not temp:
        return None
    i = max(range(len(temp)), key=lambda k: temp[k])
    return temp[i] - bath, t[i]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", default="", help="comma-separated, e.g. 633,688")
    args = ap.parse_args()
    want = [int(x) for x in args.levels.split(",") if x.strip()] or list(LEVELS)

    for scheme, stem in FAMILIES:
        print(f"\n=== {scheme} ===   peak (TS - bath) [K] @ its own time [s]")
        head = " T[K] " + "".join(f"| {lab:>17} " for _, lab in PROBES) + "| argmax      spread"
        print(head)
        print("-" * len(head))
        for level in want:
            d = leg_dir(level, stem)
            if d is None:
                print(f"{level:>5}  (leg not found)")
                continue
            cells, peaks = [], []
            for name, _ in PROBES:
                r = peak(d / f"TS_{name}_point.csv", float(level))
                if r is None:
                    cells.append(f"{'--':>17} ")
                else:
                    cells.append(f"{r[0]:+8.3f}@{r[1]:6.0f}s")
                    peaks.append((r[0], name))
            if peaks:
                best = max(peaks)
                spread = max(p[0] for p in peaks) - min(p[0] for p in peaks)
                tail = f"| {best[1]:<10} {spread:6.3f}"
            else:
                tail = "| --"
            print(f"{level:>5}  " + "| ".join(cells) + tail)
    print("\nIf the campaign's `center` probe were missing the hot spot, some other column")
    print("would carry the larger overshoot.  'spread' is max-min across the four probes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
