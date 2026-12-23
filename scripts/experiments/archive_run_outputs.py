#!/usr/bin/env python3
"""Archive the minimal outputs of one LBM run leg into data/archive/.

The public repository keeps the code and the case configuration, not the run
outputs.  When a result must stay available for figure generation, this script
copies only the named files (never the whole run directory) and records their
checksums.

Usage:
    python scripts/experiments/archive_run_outputs.py \
        --source runs/park3_ax3r_2026-10-30/T736_p3 \
        --dest data/archive/park3_ax3r_2026-10-30/T736_p3

    # preview, copy nothing
    python scripts/experiments/archive_run_outputs.py --source ... --dest ... --dry-run

    # add a field snapshot and raise the size guard
    python scripts/experiments/archive_run_outputs.py --source ... --dest ... \
        --include ax_timeseries.csv metrics.json "fields_t*.npz" --max-mb 60

Rules:
    * Only file *names* are matched (``fnmatch`` against the glob), so a glob
      never pulls in an unrelated directory tree by accident.
    * Directories named ``.git``, ``__pycache__``, ``.venv`` and anything
      ignored-looking (``tmp``, ``vtk``, ``ckpt``) are skipped.
    * The total size is capped by ``--max-mb`` (default 25) unless
      ``--allow-large`` is given.
    * ``MANIFEST.sha256`` is written next to the copied files, in
      ``sha256sum`` format, so an archive can be verified with
      ``sha256sum -c MANIFEST.sha256``.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import shutil
import sys
from pathlib import Path

DEFAULT_INCLUDE = ("ax_timeseries.csv", "metrics.json")
SKIP_DIRS = {".git", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache",
             "vtk", "ckpt", "tmp", ".ipynb_checkpoints"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(source: Path, patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(source).parts[:-1]):
            continue
        name = path.name
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            found.append(path)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, type=Path, help="run leg directory")
    parser.add_argument("--dest", required=True, type=Path, help="archive directory")
    parser.add_argument("--include", nargs="+", default=list(DEFAULT_INCLUDE),
                        help="file-name globs to archive (default: %(default)s)")
    parser.add_argument("--max-mb", type=float, default=25.0,
                        help="refuse to copy more than this many MB (default: %(default)s)")
    parser.add_argument("--allow-large", action="store_true",
                        help="ignore the size guard")
    parser.add_argument("--force", action="store_true",
                        help="write into a non-empty destination")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would be copied, copy nothing")
    args = parser.parse_args(argv)

    source: Path = args.source.resolve()
    dest: Path = args.dest.resolve()
    if not source.is_dir():
        print(f"source is not a directory: {source}", file=sys.stderr)
        return 2
    if dest.exists() and any(dest.iterdir()) and not args.force and not args.dry_run:
        print(f"destination is not empty: {dest} (use --force)", file=sys.stderr)
        return 2

    files = collect(source, args.include)
    if not files:
        print(f"nothing matched {args.include} under {source}", file=sys.stderr)
        return 1

    total = sum(path.stat().st_size for path in files)
    print(f"{len(files)} file(s), {total / 1e6:.2f} MB")
    for path in files:
        print(f"  {path.stat().st_size / 1e6:8.3f} MB  {path.relative_to(source)}")
    if total > args.max_mb * 1e6 and not args.allow_large:
        print(f"refusing: {total / 1e6:.1f} MB > --max-mb {args.max_mb}", file=sys.stderr)
        return 2
    if args.dry_run:
        print("dry run: nothing copied")
        return 0

    manifest: list[str] = []
    for path in files:
        relative = path.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest.append(f"{sha256_file(target)}  {relative.as_posix()}")
    (dest / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8", newline="\n")
    print(f"archived into {dest} (MANIFEST.sha256 with {len(manifest)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
