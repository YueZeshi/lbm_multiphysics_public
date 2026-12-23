"""Audit all six temperature pairs for keys present on one side and absent on the other.

`caliber_census.py` knows a hand-maintained list of default-dependent keys. This script
attacks the same question from the other end: for every twin pair, list the keys that
exist in exactly one config. Any such key whose default is "on" is a silent caliper
difference, and the census list is the place to declare it.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path("D:/yzs/lbm_multiphysics")
AX = ROOT / "configs/park6_ax_dar1e7_2026-11-02"
TD = ROOT / "configs/park6_3d_2026-11-01/parity"

PAIRS = {
    "T633": ("T633_park6_dar1e7_probe150s_judge.yaml",
             "T633_park6_3d_probe150s_judge.yaml"),
    "T688": ("T688_park6_dar1e7_probe150s_judge.yaml",
             "T688_park6_3d_probe150s_judge.yaml"),
    "T736": ("T736_park6_dar1e7_probe150s_judge.yaml",
             "T736_park6_3d_probe150s_judge.yaml"),
    "T783": ("T783_park6_dar1e7_probe150s_judge.yaml",
             "T783_park6_3d_probe150s_judge.yaml"),
    "T831": ("T831_park6_dar1e7_probe150s_judge.yaml",
             "T831_park6_3d_probe150s_judge.yaml"),
    "T879": ("T879_park6_dar1e7_probe150s_judge.yaml",
             "T879_park6_3d_probe150s_judge.yaml"),
}


def flatten(obj, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        # list index identity is not a caliper question here (probe lists are per-case);
        # record the length so a count mismatch still shows up.
        out[prefix] = f"<list len {len(obj)}>"
    else:
        out[prefix] = obj
    return out


def strip_sinks(flat: dict[str, object]) -> dict[str, object]:
    keep = {}
    for k, v in flat.items():
        if k.startswith(("outputControl.", "sampling.output_dir", "timeControl.endTime",
                         "basic.name")):
            continue
        keep[k] = v
    return keep


def main() -> int:
    distinct: dict[str, list[str]] = {}
    pairs_seen = 0
    for tag, (ax_file, td_file) in PAIRS.items():
        a_path, t_path = AX / ax_file, TD / td_file
        if not (a_path.exists() and t_path.exists()):
            print(f"{tag}: SKIP (missing config)")
            continue
        pairs_seen += 1
        a = strip_sinks(flatten(yaml.safe_load(a_path.read_text(encoding="utf-8"))))
        t = strip_sinks(flatten(yaml.safe_load(t_path.read_text(encoding="utf-8"))))
        only_a = sorted(set(a) - set(t))
        only_t = sorted(set(t) - set(a))
        for k in only_a:
            distinct.setdefault(k, []).append(f"{tag}:ax")
        for k in only_t:
            distinct.setdefault(k, []).append(f"{tag}:3d")
        print(f"{tag}: ax-only {len(only_a)}, 3d-only {len(only_t)}, both {len(set(a) & set(t))}")

    if pairs_seen == 0:
        print("NO TEETH: no pair compared")
        return 2

    print("\n## keys present on exactly one side (union over pairs)")
    print("| key | #pairs | side |")
    print("|---|---|---|")
    for k, where in sorted(distinct.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        sides = {"ax" if w.endswith(":ax") else "3d" for w in where}
        print(f"| `{k}` | {len(where)} | {'/'.join(sorted(sides))} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
