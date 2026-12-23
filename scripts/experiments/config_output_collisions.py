"""Do two configs claim the same run name or the same output directory?

Why this exists
---------------
On two different six-reaction parameterisations both called themselves
`ax_ofcp_T736_park6`, so the earlier one's completed leg kept sitting at the
repository root under the name the new family expected.  Nothing in the tool
chain objected:

* `run_park5_tscan.py` decides "run or skip" from leg **coverage**, and the
  stale leg was complete, so the driver would have silently skipped 736 K;
* `tscan_data.scan_state("park6")` read the old parameterisation's numbers as
  Table 10's results.

Both failures come from the same missing check: nobody asked whether an output
path was already claimed.  This is that check, run before a sweep rather than
after.  It is deliberately a *text* reader (no config loader, no validation
machinery) so it can be pointed at a config that does not currently load.

What it reads, per config
-------------------------
* `basic.name`                  -- the run name written into every sampling header
* `outputControl.*.path`        -- vtk / ckpt / snapshot outputs (all `path:` keys
                                   inside the `outputControl` section)
* `sampling.output_dir`         -- the sampling directory the drivers poll

Sections are tracked by the column-0 `key:` lines, so nested `name:` keys (boundary
conditions all carry one) are not mistaken for the run name.

Verdicts
--------
* `COLLISION: run name`   -- two configs write the same `basic.name`
* `COLLISION: output path` -- two configs declare the same vtk/ckpt/snap/sampling path
* exit 0 = no collision, 1 = collision reported, 2 = nothing to read (no teeth)

Usage
    .venv/Scripts/python.exe scripts/experiments/config_output_collisions.py configs/ax_ofcp_T*_park*.yaml

Output is ASCII on purpose: this console is GBK and the verdict is meant to be
readable without PYTHONIOENCODING.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Top-level sections that own the keys this instrument adjudicates.
_NAME_SECTION = "basic"
_OUT_SECTION = "outputControl"
_SAMPLING_SECTION = "sampling"


def parse(path: str) -> dict[str, object]:
    """Pull the run name and the declared output paths out of one config.

    Two shapes this reader has to survive, both of which a first version missed
    and both of which produce a SILENTLY SHORT path list (and therefore a
    collision count that is too low):

    * CRLF.  This repository stores configs with CRLF line endings, so a line
      stripped with only `"\\n"` ends in `"\\r"` and the column-0 section header
      never satisfies `endswith(":")` -- the whole file then reads as "no
      section", which zeroes every `outputControl` path.
    * Flow-style mappings declaring their keys on one line, e.g.
      `  vtk: {interval: 1e9, path: vtk_dpm}`.  The `path:` there is not on a
      line of its own, so a line-oriented reader never sees it.
    """
    name: str | None = None
    paths: list[str] = []
    section = ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if not line[0].isspace() and line.rstrip().endswith(":"):
                section = line.strip().rstrip(":")
                continue
            body = line.split("#", 1)[0].strip()
            if not body or ":" not in body:
                continue
            key, _, value = body.partition(":")
            key, value = key.strip(), value.strip()
            if not value:
                continue
            if section == _NAME_SECTION and key == "name":
                name = value
            # Flow style: `vtk: {interval: 1e9, path: vtk_dpm}` -- split the
            # inline mapping apart so its `path:` is still adjudicated.
            if value.startswith("{") and value.endswith("}"):
                for part in value[1:-1].split(","):
                    pk, _, pv = part.partition(":")
                    pk, pv = pk.strip(), pv.strip()
                    if not pv:
                        continue
                    if section == _OUT_SECTION and pk == "path":
                        paths.append(pv)
                    elif section == _SAMPLING_SECTION and pk == "output_dir":
                        paths.append(pv)
                continue
            if section == _OUT_SECTION and key == "path":
                paths.append(value)
            elif section == _SAMPLING_SECTION and key == "output_dir":
                paths.append(value)
    return {"name": name, "paths": paths}


def norm(p: str) -> str:
    """Compare output paths the way the filesystem does on this host."""
    return os.path.normcase(os.path.normpath(p))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "configs",
        nargs="*",
        help="config files and/or globs, e.g. 'configs/ax_ofcp_T*_park*.yaml'",
    )
    args = ap.parse_args()

    files: list[str] = []
    for pattern in args.configs or ["configs/ax_ofcp_T*_park*.yaml"]:
        hit = sorted(glob.glob(pattern)) or ([pattern] if os.path.isfile(pattern) else [])
        if not hit:
            print(f"NO TEETH: pattern matched nothing: {pattern}")
            return 2
        for f in hit:
            if f not in files:
                files.append(f)
    if not files:
        print("NO TEETH: no config files to read")
        return 2

    print(f"== run identities declared by {len(files)} config(s) ==")
    print("")
    print(f"{'config':<44} {'run name':<34} paths")
    print("-" * 104)
    parsed: dict[str, dict[str, object]] = {}
    thin: list[str] = []
    for f in files:
        info = parse(f)
        parsed[f] = info
        name = info["name"] or "(no basic.name read)"
        paths = info["paths"]
        # The gate is "did this config yield anything to adjudicate", not
        # "did it yield 4 paths": 167 configs legitimately declare only 3
        # (vtk + snapshot + sampling, no checkpoint) and one declares none.
        # A >=4 gate flagged 188/332 as "no teeth" and aborted on an artefact
        # of the counter rather than of the configs.
        if info["name"] is None or len(paths) == 0:
            thin.append(os.path.basename(f))
        print(f"{os.path.basename(f):<44} {str(name):<34} {len(paths)}")

    if thin:
        print("")
        print(
            "NO TEETH: these configs did not yield a run name and >=1 output path "
            "-- the reader is not seeing what it claims to adjudicate:"
        )
        for f in thin:
            print(f"  {f}")
        return 2

    bad = 0

    by_name: dict[str, list[str]] = {}
    for f, info in parsed.items():
        if info["name"]:
            by_name.setdefault(str(info["name"]), []).append(f)
    dup_names = {k: v for k, v in by_name.items() if len(v) > 1}
    print("")
    print(f"== run names: {len(by_name)} distinct, {len(dup_names)} claimed more than once ==")
    for name, fs in sorted(dup_names.items()):
        bad += 1
        print(f"  COLLISION: run name {name!r} claimed by {len(fs)} configs:")
        for f in fs:
            print(f"      {os.path.relpath(f, ROOT)}")

    by_path: dict[str, list[tuple[str, str]]] = {}
    for f, info in parsed.items():
        for p in info["paths"]:  # type: ignore[union-attr]
            by_path.setdefault(norm(str(p)), []).append((f, str(p)))
    dup_paths = {k: v for k, v in by_path.items() if len(v) > 1}
    print("")
    print(
        f"== output paths: {len(by_path)} distinct, {len(dup_paths)} "
        "claimed by more than one config =="
    )
    for _, entries in sorted(dup_paths.items()):
        bad += 1
        print(f"  COLLISION: output path {entries[0][1]!r} claimed by {len(entries)} configs:")
        for f, _ in entries:
            print(f"      {os.path.relpath(f, ROOT)}")

    print("")
    if bad:
        print(f"VERDICT: {bad} collision(s) -- two runs would share an identity or a directory.")
        return 1
    print("VERDICT: no run name and no output path is claimed twice.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
