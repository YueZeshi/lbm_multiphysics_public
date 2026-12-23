"""Complexity gate — block growth of high-complexity functions .

Scans ``src/LBM`` with radon and collects every function/method whose
cyclomatic complexity is >= THRESHOLD (default 30, i.e. radon grade F).
Each offender is keyed as ``<relpath>::<Class.name>`` (``Class.`` omitted
for module-level functions) and compared against a checked-in baseline.

PASS iff the current offender set is a subset of the baseline — i.e. no
*new* function may cross the threshold.  Removing offenders (refactoring)
is always allowed; run with ``--update`` afterwards to shrink the baseline.

Usage:
    python scripts/ci/check_complexity.py            # check against baseline
    python scripts/ci/check_complexity.py --update   # regenerate baseline

Exit codes: 0 = pass, 1 = fail (new offenders), 2 = environment error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

THRESHOLD = 30
REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR = REPO_ROOT / "src" / "LBM"
DEFAULT_BASELINE = Path(__file__).resolve().parent / "complexity_baseline.txt"


def collect_offenders() -> dict[str, int]:
    """Return {key: complexity} for all functions/methods >= THRESHOLD."""
    try:
        from radon.complexity import cc_visit
    except ImportError:
        print("ERROR: radon is not installed (uv sync --group dev)", file=sys.stderr)
        sys.exit(2)

    offenders: dict[str, int] = {}
    for path in sorted(SCAN_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        relpath = path.relative_to(REPO_ROOT).as_posix()
        try:
            blocks = cc_visit(source)
        except SyntaxError as exc:
            print(f"ERROR: syntax error in {relpath}: {exc}", file=sys.stderr)
            sys.exit(2)
        for block in blocks:
            # letter: 'F' = function, 'M' = method ('C' = class, ignored)
            if block.letter in ("F", "M") and block.complexity >= THRESHOLD:
                name = (
                    f"{block.classname}.{block.name}"
                    if block.classname
                    else block.name
                )
                offenders[f"{relpath}::{name}"] = block.complexity
    return offenders


def read_baseline(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()  # drop comments / header lines
        if line:
            keys.add(line)
    return keys


def write_baseline(path: Path, offenders: dict[str, int]) -> None:
    header = (
        f"# Complexity baseline — functions/methods with CC >= {THRESHOLD}.\n"
        "# Regenerate with: python scripts/ci/check_complexity.py --update\n"
        "# Entries must only shrink over time (see audit item R7 / R12).\n"
    )
    lines = [header]
    for key in sorted(offenders):
        lines.append(f"{key}  # CC={offenders[key]}\n")
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--update", action="store_true", help="regenerate the baseline file"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help=f"baseline file (default: {DEFAULT_BASELINE.relative_to(REPO_ROOT)})",
    )
    args = parser.parse_args()

    offenders = collect_offenders()

    if args.update:
        write_baseline(args.baseline, offenders)
        print(f"Baseline updated: {len(offenders)} offenders -> {args.baseline}")
        return 0

    baseline = read_baseline(args.baseline)
    new = sorted(set(offenders) - baseline)
    removed = sorted(baseline - set(offenders))

    print(f"Complexity gate: {len(offenders)} functions/methods with CC >= {THRESHOLD}")
    for key in sorted(offenders):
        marker = "  (NEW)" if key in new else ""
        print(f"  CC={offenders[key]:>3}  {key}{marker}")

    if removed:
        print("\nRefactored away (run --update to shrink the baseline):")
        for key in removed:
            print(f"  - {key}")

    if new:
        print(f"\nFAIL: {len(new)} new function(s) crossed CC >= {THRESHOLD}:")
        for key in new:
            print(f"  + {key}")
        print("Refactor them below the threshold; do NOT enlarge the baseline.")
        return 1

    print("\nPASS: no new high-complexity functions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
