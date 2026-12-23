#!/usr/bin/env python3
"""Gate: ``from __future__ import annotations`` in Taichi modules (CONTRIBUTING.md R17).

Role: scan Python files and report every file that both imports future
      annotations and uses a Taichi decorator. Pure-Python modules are allowed
      to use the future import, so the rule only bites on Taichi modules.
Callers: ``.githooks/pre-commit``, ``make annotations``, CI static job.

The repository already contains legacy files that violate the rule. They are
listed one path per line in ``scripts/no_future_annotations_baseline.txt`` and
are reported as ``EXEMPT`` instead of failing the gate: the rule is not
retroactive (R17). A violation in any file *not* on the baseline fails. Refresh
the baseline after a deliberate cleanup with ``--update-baseline``.

Exit codes: 0 clean (all hits are baseline-exempt), 1 a new violation,
2 nothing was scanned / baseline unusable (NO TEETH: the gate cannot prove it
read anything, so it must not be quoted as green).
"""

import argparse
import re
import sys
from pathlib import Path

DEFAULT_PATHS = ("src", "tests", "scripts")
DEFAULT_BASELINE = "scripts/no_future_annotations_baseline.txt"
FUTURE = re.compile(r"^\s*from\s+__future__\s+import\s+.*\bannotations\b")
TAICHI = re.compile(r"^\s*@ti\.(?:kernel|func|data_oriented)\b")


def collect_files(targets):
    """Return .py files named by targets (files kept, dirs walked recursively)."""
    files = []
    seen = set()
    for raw in targets:
        path = Path(raw)
        if path.is_file():
            candidates = [path] if path.suffix == ".py" else []
        elif path.is_dir():
            candidates = sorted(
                item for item in path.rglob("*.py") if "__pycache__" not in item.parts
            )
        else:
            print("ERROR: path does not exist: %s" % raw, file=sys.stderr)
            raise SystemExit(1)
        for item in candidates:
            key = item.resolve()
            if key not in seen:
                seen.add(key)
                files.append(item)
    return files


def inspect(path):
    """Return (line number of the future import or 0, has Taichi decorator)."""
    future_line = 0
    has_taichi = False
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for lineno, line in enumerate(handle, 1):
            if not future_line and FUTURE.match(line):
                future_line = lineno
            if not has_taichi and TAICHI.match(line):
                has_taichi = True
    return future_line, has_taichi


def load_baseline(path):
    """Return the exempt relative paths (posix form); empty when absent."""
    if not path.is_file():
        return set()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print("NO TEETH: cannot read baseline %s: %s" % (path, exc))
        raise SystemExit(2)
    entries = set()
    for line in text.splitlines():
        entry = line.strip().replace("\\", "/")
        if entry and not entry.startswith("#"):
            entries.add(entry)
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Reject 'from __future__ import annotations' in files that use Taichi "
            "decorators (CONTRIBUTING.md R17). Legacy hits listed in the baseline are "
            "reported as EXEMPT; only new hits fail."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=list(DEFAULT_PATHS),
        metavar="PATH",
        help="file or directory to scan (default: src tests scripts)",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        metavar="PATH",
        help="legacy-exemption list, one repo-relative path per line (default: %s)"
        % DEFAULT_BASELINE,
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the baseline with every current hit and exit 0",
    )
    args = parser.parse_args(argv)

    files = collect_files(args.paths)
    if not files:
        print("NO TEETH: 0 Python files scanned")
        return 2

    hits = []
    taichi_files = 0
    for path in files:
        future_line, has_taichi = inspect(path)
        if has_taichi:
            taichi_files += 1
        if future_line and has_taichi:
            hits.append((path, future_line))

    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = Path.cwd() / baseline_path

    if args.update_baseline:
        lines = sorted({path.as_posix() for path, _ in hits})
        baseline_path.write_text(
            "".join(entry + "\n" for entry in lines), encoding="utf-8", newline="\n"
        )
        print(
            "baseline written: %d token(s) -> %s" % (len(lines), baseline_path.as_posix())
        )
        return 0

    known = load_baseline(baseline_path)
    new_hits = []
    exempt = 0
    for path, line in hits:
        rel = path.as_posix()
        if rel in known:
            exempt += 1
            print("EXEMPT %s:%d" % (rel, line))
        else:
            new_hits.append((rel, line))

    if new_hits:
        for rel, line in new_hits:
            print("%s:%d" % (rel, line))
        print(
            "FAILED: %d new hit(s), %d baseline-exempt, %d files scanned"
            % (len(new_hits), exempt, len(files))
        )
        return 1

    print(
        "OK: %d files scanned (%d with taichi), %d baseline-exempt"
        % (len(files), taichi_files, exempt)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
