"""Role: Compare two LBM case configs key-by-key (flattened, dot paths).
Callers: scripts/experiments/ reports; ad-hoc "which parameter did not carry over" audits.
Usage:
    python scripts/experiments/ax_config_param_diff.py A.yaml B.yaml
    python scripts/experiments/ax_config_param_diff.py A.yaml B.yaml --only-diff
    python scripts/experiments/ax_config_param_diff.py A.yaml B.yaml --prefix chemicalProperties
Prints a table: PATH | A | B, with markers for keys only present on one side.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into dot paths; lists/scalars are leaves."""
    out: dict[str, Any] = {}
    if isinstance(node, dict):
        if not node:
            out[prefix] = {}
            return out
        for key, val in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(flatten(val, path))
    elif isinstance(node, list):
        if not node:
            out[prefix] = []
            return out
        out[prefix] = node
    else:
        out[prefix] = node
    return out


def brief(value: Any, width: int = 88) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}" for k in value.keys()) + "}"
    if isinstance(value, list):
        if len(value) == 0:
            return "[]"
        items = []
        for item in value:
            if isinstance(item, (dict, list)):
                items.append(brief(item, 40))
            else:
                items.append(str(item))
        text = "[" + ", ".join(items) + "]"
        return text if len(text) <= width else text[: width - 3] + "..."
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="config A (left column)")
    parser.add_argument("b", help="config B (right column)")
    parser.add_argument("--only-diff", action="store_true", help="skip identical keys")
    parser.add_argument("--prefix", default="", help="only show paths starting with this prefix")
    args = parser.parse_args(argv)

    pa, pb = Path(args.a), Path(args.b)
    for path in (pa, pb):
        if not path.is_file():
            print(f"!! not a file: {path}", file=sys.stderr)
            return 2

    with open(pa, "r", encoding="utf-8") as fh:
        data_a = yaml.safe_load(fh) or {}
    with open(pb, "r", encoding="utf-8") as fh:
        data_b = yaml.safe_load(fh) or {}

    flat_a = flatten(data_a)
    flat_b = flatten(data_b)
    keys = sorted(set(flat_a) | set(flat_b))

    n_same = n_diff = n_only_a = n_only_b = 0
    rows: list[tuple[str, str, str, str]] = []
    for key in keys:
        if args.prefix and not key.startswith(args.prefix):
            continue
        in_a, in_b = key in flat_a, key in flat_b
        va = brief(flat_a[key]) if in_a else ""
        vb = brief(flat_b[key]) if in_b else ""
        if in_a and in_b:
            if flat_a[key] == flat_b[key]:
                n_same += 1
                if args.only_diff:
                    continue
                mark = "="
            else:
                n_diff += 1
                mark = "~"
        elif in_a:
            n_only_a += 1
            mark = "A"
        else:
            n_only_b += 1
            mark = "B"
        rows.append((mark, key, va, vb))

    print(f"# A = {pa.as_posix()}")
    print(f"# B = {pb.as_posix()}")
    print(
        f"# compared paths: {len(rows)}  same: {n_same}  different: {n_diff}  "
        f"only-A: {n_only_a}  only-B: {n_only_b}"
    )
    print()
    width = max((len(r[1]) for r in rows), default=10)
    width = min(width, 64)
    print(f"{'':<2} {'PATH':<{width}} | {'A':<44} | B")
    print("-" * (width + 100))
    for mark, key, va, vb in rows:
        print(f"{mark:<2} {key:<{width}} | {va:<44} | {vb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
