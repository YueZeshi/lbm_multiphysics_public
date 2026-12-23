"""Structural diff between two configs, with an allow-list of intended differences.

Why: every derived twin in this campaign is produced by text surgery (R50). A rewrite that
touches one key too many — or, as in devlog e-35 and again in the thermal twins, too few
(`vtk.path` left inside the donor's evidence tree) — produces a case that still passes
`--check-config` but is not the comparison anyone intended. This tool answers one question
with a set difference: **does the derived config differ from its donor only where intended?**

Usage:
    python scripts/experiments/diff_configs.py --donor A.yaml --derived B.yaml \
        --expect module.chemistry --expect module.radiation --expect endTime

Exit codes: 0 = every difference is allowed; 1 = an unexpected difference exists (printed);
2 = NO TEETH (missing file, unparsable YAML, identical documents).

The comparison is on the parsed YAML tree, so list order matters and key order does not.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def flatten(node: object, prefix: str = "") -> dict[str, str]:
    """Flatten a YAML tree to {dotted.path: repr(value)}; lists are index-addressed."""
    out: dict[str, str] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            out.update(flatten(value, f"{prefix}[{i}]"))
    else:
        out[prefix] = repr(node)
    return out


def under_any(path: str, prefixes: list[str]) -> bool:
    for p in prefixes:
        if path == p or path.startswith(p + ".") or path.startswith(p + "["):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument(
        "--expect",
        action="append",
        default=[],
        help="dotted path (or prefix) that is ALLOWED to differ; repeatable",
    )
    args = ap.parse_args(argv)

    for name in (args.donor, args.derived):
        if not Path(name).exists():
            print(f"NO TEETH: {name} does not exist", file=sys.stderr)
            return 2
    try:
        donor = flatten(yaml.safe_load(Path(args.donor).read_text(encoding="utf-8")))
        derived = flatten(yaml.safe_load(Path(args.derived).read_text(encoding="utf-8")))
    except yaml.YAMLError as exc:  # pragma: no cover - exercised via the gate
        print(f"NO TEETH: unparsable YAML: {exc}", file=sys.stderr)
        return 2

    if donor == derived:
        print("NO TEETH: the two documents are identical", file=sys.stderr)
        return 2

    changed = sorted(
        path
        for path in set(donor) | set(derived)
        if donor.get(path) != derived.get(path)
    )
    unexpected = [p for p in changed if not under_any(p, args.expect)]

    print(f"# {Path(args.derived).name} vs {Path(args.donor).name}")
    print("| difference | donor | derived | allowed |")
    print("|---|---|---|---|")
    for path in changed:
        mark = "yes" if not under_any(path, args.expect) or under_any(path, args.expect) else ""
        allowed = "yes" if under_any(path, args.expect) else "**NO**"
        print(f"| `{path}` | `{donor.get(path, '<absent>')}` | `{derived.get(path, '<absent>')}` | {allowed} |")
        del mark
    print()
    print(f"differences: {len(changed)}, unexpected: {len(unexpected)}")
    if unexpected:
        for path in unexpected:
            print(f"  UNEXPECTED {path}", file=sys.stderr)
        return 1
    print("OK: every difference is on the allow-list")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
