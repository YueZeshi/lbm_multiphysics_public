"""Guard: a sweep config must not write into another config's output paths.

The failure this prevents happened twice today, and both times it was silent:

  1. a path rewrite used the pattern `vtk_<config name>` while the real path was
     `vtk_axT783_ofgeom_h300_kt` -- the `_kt` is INLINE, so nothing matched and
     the leg wrote into the archived sampling directory, overwriting it;
  2. a six-temperature sweep rewrote only part of its paths, so three legs
     landed in archive directories and three in new ones.

In both cases the run looked fine and produced plausible numbers. Nothing raised.
The damage is only visible afterwards, by comparing headers.

So the check is structural, not a reminder: for every candidate config, collect
the four output paths it declares, and report any path claimed by TWO configs.
A collision is an error, and it is an error even when the second config is about
to overwrite its own copy, because "I intended that" is not something this script
can verify.

Usage:
    python scripts/experiments/sweep_output_guard.py <config> [<config> ...]

Exit 0 = no path is claimed twice. Exit 1 = a collision, listing the owners.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# the four keys that name an output location
PATH_KEYS = ("path", "output_dir", "checkpoint_dir", "vtk_path", "snapshot")


def declared_paths(cfg: Path) -> dict[str, str]:
    """Every output location this config declares, as {path: the line that said it}."""
    out: dict[str, str] = {}
    try:
        text = cfg.read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"cannot read {cfg}: {e}")
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#"):
            continue
        m = re.match(rf"({'|'.join(PATH_KEYS)})\s*:\s*(\S+)", s)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip("'\"")
        # a path pointing outside the repo (or absolute) is not a collision risk
        # in the same way, and absolute Windows paths confuse the comparison
        val = val.replace("\\", "/").rstrip("/")
        if val.startswith("/") or re.match(r"^[A-Za-z]:/", val):
            continue
        out[val] = f"line {n}: {m.group(0)}"
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        print("error: pass at least one config path")
        return 2

    cfgs = []
    for a in argv[1:]:
        p = Path(a)
        if not p.is_absolute():
            p = ROOT / a
        if not p.exists():
            print(f"error: no such config: {a}")
            return 2
        cfgs.append(p)

    owners: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for c in cfgs:
        for path, line in declared_paths(c).items():
            owners[path].append((c.name, line))

    collisions = {k: v for k, v in owners.items() if len(v) > 1}
    print(f"checked {len(cfgs)} config(s), "
          f"{len(owners)} distinct output path(s) declared")

    if not collisions:
        print("OK: no output path is claimed by two configs")
        return 0

    print()
    print(f"COLLISION: {len(collisions)} path(s) claimed by more than one config")
    for path, who in sorted(collisions.items()):
        print(f"  {path}")
        for name, line in who:
            print(f"      {name}   ({line})")
    print()
    print("Each leg would overwrite the other's output. Fix by giving every config")
    print("its own output paths -- rewriting one leg's paths is not enough, the")
    print("rewrite must cover all four and must match the strings the source")
    print("config actually contains (they may be inline, e.g. '_kt' inside the")
    print("name rather than appended to it).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))