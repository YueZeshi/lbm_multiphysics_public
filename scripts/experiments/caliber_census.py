"""Audit one ax/3D judging pair for caliper (「同口径」) differences.

Role:
    Read two park6-style configs, flatten them, and print every key that exists on only one
    side or holds a different value.  Differences that are inherent to the geometry or to the
    solver's own keys are filtered by an explicit ALLOW list; anything left over is an
    *unexpected* caliper difference and makes the tool exit 1.
Callers:
    scripts/experiments/make_park6_short_pair.py output, tests/misc/test_park6_caliber_census.py,
    manual audit before any cross-format comparison.

Why:
    Twice this campaign compared two configs that looked like twins and were not: a missing
    `bandVolumeWeighting: solid` on the ax side (worth 3 K / 0.8 pp) and `darcy: 6e10` vs 1e7
    (which NaN'd the 3D leg).  Comparing keys by eye does not scale to 300 keys, so the check
    is a program.

Exit codes: 0 = no unexpected difference, 1 = unexpected differences, 2 = NO TEETH (fewer
than MIN_KEYS keys read, or the two files are the same path).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

MIN_KEYS = 150   # keys READ per side (not differences)
MIN_DIFFS = 10  # a pair with fewer structural diffs is suspicious, not clean

# Keys that legitimately differ between an axisymmetric tube and a 3D box.
ALLOW_PREFIXES = (
    "/basic/arch",
    "/basic/dimension",
    "/basic/axisym",
    "/basic/pyroMassSource",          # the ax-only master switch for the porous source
    "/spaceControl/geometry",
    "/geometry/",
    "/initialCondition/solid/",       # particle split/refresh keys are format specific
    "/boundaryCondition/",            # face NAMES differ (left/right/down/up vs box sides)
    "/chemicalProperties/species/",   # ax carries per-species viscosity; 3D uses flowProperties
)

IGNORE_PREFIXES = ("/sampling", "/outputControl", "/vtk", "/name", "/basic/name")

# Logged, not hidden: ax has a second-order outlet scalar closure that 2D/3D do not
# implement (CONTRIBUTING.md R45).  It is a real remaining caliper difference, kept here so the
# tool stays usable; the effect on the pellet is unpriced (see the devlog entry).
KNOWN_CALIPER = ("/flowProperties/openZScalarBC",)

# Keys whose DEFAULT differs by format, so a pair that declares neither is only
# "clean" because each side silently took its own default.  Listed here so the census
# cannot report `caliber OK` on a default-driven mismatch.
DEFAULT_DEPENDENT = {
    "/basic/fluidCapacityVolumetric": "ax default True (pore volume) vs 2D/3D default False",
    # Same failure class as the 107 K canonical gap: ax books the volatile birth
    # enthalpy by default (`src/LBM/LBM_ax/_core.py:452` True) while 2D/3D leave it
    # OFF (`src/LBM/LBM2D/_core.py:513`, `src/LBM/LBM3D/_core.py:138`), so a pair
    # that declares neither runs two different energy books in silence.
    "/basic/pyroMassSourceEnthalpy": "ax default True (birth enthalpy in the solid book) vs 2D/3D default False",
    # Not a per-format default but the same failure class: leaving it unset picks the
    # cell-volume split, whose shell normalisation depends on the caliper (measured
    # 1.11x on the ax annulus vs 1.57x in the 3D box at lambda/dx = 1.5 for the same
    # sphere -- a 41 % dose bias).  See probe_band_shell_volume.py.
    "/radiationProperties/bandVolumeWeighting": "unset (default cell) normalises the band dose by a caliper-dependent V_shell; 'solid' cancels it",
}



def flatten(node, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(node, dict):
        for key, value in node.items():
            if prefix == "" and str(key) in ("sampling", "outputControl", "vtk", "name", "basic"):
                if str(key) != "basic":
                    continue
            out.update(flatten(value, f"{prefix}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            out.update(flatten(value, f"{prefix}[{index}]"))
    else:
        out[prefix] = node
    return out


def census(ax_path: Path, td_path: Path) -> tuple[list, list, list]:
    ax = flatten(yaml.safe_load(ax_path.read_text(encoding="utf-8")))
    td = flatten(yaml.safe_load(td_path.read_text(encoding="utf-8")))
    keys = sorted(set(ax) | set(td))
    cosmetic = IGNORE_PREFIXES
    only_ax = [k for k in keys if k in ax and k not in td and not k.startswith(cosmetic)]
    only_td = [k for k in keys if k in td and k not in ax and not k.startswith(cosmetic)]
    differing = [(k, ax[k], td[k]) for k in keys
                 if k in ax and k in td and ax[k] != td[k] and not k.startswith(cosmetic)]
    return only_ax, only_td, differing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ax", required=True)
    ap.add_argument("--3d", dest="td", required=True)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    ax_path, td_path = Path(args.ax), Path(args.td)
    if not ax_path.is_file() or not td_path.is_file():
        print(f"NO TEETH: missing config ({ax_path} / {td_path})", file=sys.stderr)
        return 2
    if ax_path.resolve() == td_path.resolve():
        print("NO TEETH: both sides point at the same file", file=sys.stderr)
        return 2

    ax_flat = flatten(yaml.safe_load(ax_path.read_text(encoding="utf-8")))
    td_flat = flatten(yaml.safe_load(td_path.read_text(encoding="utf-8")))
    if min(len(ax_flat), len(td_flat)) < MIN_KEYS:
        print(f"NO TEETH: read {len(ax_flat)}/{len(td_flat)} keys per side (floor {MIN_KEYS})",
              file=sys.stderr)
        return 2

    only_ax, only_td, differing = census(ax_path, td_path)
    total = len(only_ax) + len(only_td) + len(differing)
    if total < MIN_DIFFS:
        print(f"NO TEETH: only {total} differing keys (floor {MIN_DIFFS}) -- wrong pair?",
              file=sys.stderr)
        return 2

    unexpected: list[str] = []
    for key in only_ax:
        if not key.startswith(ALLOW_PREFIXES) and not key.startswith(KNOWN_CALIPER):
            unexpected.append(f"only ax  {key} = {flatten(yaml.safe_load(ax_path.read_text(encoding='utf-8'))).get(key)!r}")
    for key in only_td:
        if not key.startswith(ALLOW_PREFIXES):
            unexpected.append(f"only 3d  {key}")
    for key, a_value, t_value in differing:
        if not key.startswith(ALLOW_PREFIXES):
            unexpected.append(f"differs  {key}: ax={a_value!r} 3d={t_value!r}")

    # Default-dependent keys: when NEITHER leg declares a key whose default differs by
    # format, the pair looks "clean" only because both sides silently took their own
    # default.  `fluidCapacityVolumetric` is the priced example: ax defaults True (pore
    # volume) and 2D/3D default False (whole cell), worth 125 K on the canonical 3 mm
    # pellet centre at 20 s (devlog e-2026-11-15-37).
    undeclared: list[str] = []
    for key, why in DEFAULT_DEPENDENT.items():
        if key not in ax_flat and key not in td_flat:
            undeclared.append(f"neither leg declares {key} ({why})")
    if undeclared:
        for line in undeclared:
            print(f"    ! {line}", file=sys.stderr)

    if not args.quiet:
        print(f"{ax_path.name}  vs  {td_path.name}")
        print(f"  differing keys read: {total}  (only-ax {len(only_ax)}, only-3d {len(only_td)}, "
              f"value-diff {len(differing)})")
        allowed = total - len(unexpected)
        print(f"  structural (allowed): {allowed}   unexpected: {len(unexpected)}")
        for line in unexpected:
            print(f"    ! {line}")
    known = sum(1 for key in only_ax if key.startswith(KNOWN_CALIPER))
    if known and not args.quiet:
        print(f"  known caliper (not hidden): {known} ax-only outlet-closure key(s)")
    if undeclared:
        print(f"caliber mismatch: {len(undeclared)} default-dependent key(s) not declared by "
              "either leg -- pin them on BOTH sides", file=sys.stderr)
        return 1
    if unexpected:
        print(f"caliber mismatch: {len(unexpected)} unexpected key difference(s)", file=sys.stderr)
        return 1
    print("caliber OK: every difference is structural")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
