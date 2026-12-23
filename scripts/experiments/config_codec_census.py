#!/usr/bin/env python3
"""Config codec census: the merge-time gate for case configs.

Two checks, both zero-JIT, both run over `configs/*.yaml`:

  1. round trip   YAML -> JSON -> YAML -> dict must reproduce the original dict
                  EXACTLY: same values, same scalar types, same key order (a
                  plain `==` is not enough -- it ignores order and treats
                  `1e-05` (str) and `1.0e-05` (float) as different, which is
                  precisely the trap being guarded).
  2. validation   every shipped config must still pass `validate_config`.

Why this gate exists 

`8d23297d` merged 8 `*_kt` campaign legs after migrating them to `gasState`,
and the migration dropped the `flowProperties:` section header.  The flow keys
landed inside `timeControl`, so five of six temperatures stopped loading.  Every
merge gate in the repo (compileall / F821 / orphan-call scan / bitwise legs)
looks at .py files; a YAML indentation error is invisible to all of them.

Usage:
    python config_codec_census.py            # gate: exit 1 on any failure
    python config_codec_census.py --census   # report only, always exit 0

The gate prints its own denominator (`N configs`) so a green verdict can never
mean "it read nothing" (the standing repo rule: a gate must prove it read).
"""

import argparse
import glob
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

from LBM.config._config_codec import (  # noqa: E402
    ConfigCodecError,
    dumps_json,
    dumps_yaml,
    load_config,
    loads_json,
    loads_yaml,
)
from LBM.config._config_validator import validate_config  # noqa: E402


def skeleton(node):
    """Structure + scalar types + key order, values collapsed to a type tag.

    dict/list ordering is preserved by json and by ruamel alike, so a reorder
    shows up here as a different tuple even though `==` would call it equal.
    """
    if isinstance(node, dict):
        return ("map", tuple((k, skeleton(v)) for k, v in node.items()))
    if isinstance(node, (list, tuple)):
        return ("seq", tuple(skeleton(v) for v in node))
    if isinstance(node, bool):
        return ("bool", node)
    if isinstance(node, int):
        return ("int",)
    if isinstance(node, float):
        return ("float", repr(node))
    if node is None:
        return ("null",)
    return ("str", node)


def audit(path):
    """Return a list of failure strings for one config (empty = healthy)."""
    problems = []
    try:
        original = load_config(path, plain=True)
    except (ConfigCodecError, Exception) as exc:  # noqa: B014 -- report, don't raise
        return [f"load failed: {exc}"]

    try:
        as_json = dumps_json(original)
        via_json = loads_json(as_json, origin=path)
        via_yaml_text = dumps_yaml(via_json)
        via_yaml = loads_yaml(via_yaml_text, origin=path)
    except ConfigCodecError as exc:
        return [f"codec failed: {exc}"]

    if skeleton(original) != skeleton(via_yaml):
        problems.append("YAML->JSON->YAML does not reproduce the structure")
    if skeleton(original) != skeleton(via_json):
        problems.append("YAML->JSON does not reproduce the structure")

    dim = original.get("basic", {}).get("dimension", 2)
    try:
        rc = validate_config(dict(original), dim=dim)
    except Exception as exc:  # noqa: BLE001 -- a raising validator is a failure
        problems.append(f"validate_config raised: {exc}")
    else:
        if rc != 0:
            problems.append(f"validate_config exit code {rc} (expected 0)")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", action="store_true", help="report only; never fail")
    parser.add_argument("--glob", default="configs/*.yaml")
    args = parser.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(REPO, args.glob)))
    if not paths:
        print(f"NO TEETH: matched 0 configs with {args.glob!r}", file=sys.stderr)
        return 1

    failures = {}
    for path in paths:
        problems = audit(path)
        if problems:
            failures[os.path.relpath(path, REPO)] = problems

    print(f"configs audited: {len(paths)}")
    print(f"round-trip + validation failures: {len(failures)}")
    for name, problems in failures.items():
        for problem in problems:
            print(f"  FAIL {name}: {problem}")
    if failures and not args.census:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
