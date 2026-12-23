#!/usr/bin/env python3
"""Report where a git repository keeps its weight (read-only).

Role: measures the weight distribution of the current clone: .git size and
      pack/loose accounting, tracked-tree bytes per top-level directory, the
      bytes each path family carries across all blob versions in history, the
      subset that is dead (present in history, absent from the live tree), and
      the largest single blobs.
Callers: run by hand when asking "why does the server say 1410 MB when the
         local clone is 175 MB?" ( docs/devlog//.md
         e--9); re-run after a history rewrite to prove the delta.

Why: every claim about repository weight must come from a reproducible command,
not from memory (CONTRIBUTING.md G1/R68). The report separates three quantities that
are routinely confused -- packed bytes on disk, uncompressed blob bytes summed
over every version, and the bytes the server bills (which include unreachable
objects until the server runs GC) -- so a "small locally, huge remotely"
mismatch can be attributed instead of guessed.

Usage::

    python scripts/maintenance/repo_weight_report.py
    python scripts/maintenance/repo_weight_report.py --top 15 --depth 3
    python scripts/maintenance/repo_weight_report.py --rev HEAD~20

Exit codes: 0 ok, 1 NO TEETH (git unusable / zero reachable objects), 2 usage.
"""

import argparse
import subprocess
import sys
from collections import defaultdict

MIB = 1024.0 * 1024.0
TAB = chr(9)


def git(*args):
    """Run git and return stdout (utf-8 decoded)."""
    proc = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git %s failed (exit %d): %s"
            % (" ".join(args), proc.returncode, (proc.stderr or "").strip())
        )
    return proc.stdout


def batch_check(lines):
    """Annotate '<sha> <path>' lines with (type, sha, size, path) via cat-file."""
    if not lines:
        return []
    proc = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"],
        input="".join(lines),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError("git cat-file --batch-check failed: %s" % (proc.stderr or "").strip())
    out = []
    for line in proc.stdout.splitlines():
        parts = line.split(" ", 3)
        if len(parts) < 3:
            continue
        size = int(parts[2]) if parts[2].isdigit() else 0
        path = parts[3] if len(parts) > 3 else ""
        out.append((parts[0], parts[1], size, path))
    return out


def group_by(path, depth):
    parts = [p for p in path.split("/") if p]
    if not parts:
        return "(root)"
    return "/".join(parts[:depth])


def count_objects():
    stats = {}
    for line in git("count-objects", "-v").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            stats[key.strip()] = value.strip()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Report where a git repository keeps its weight.")
    parser.add_argument("--top", type=int, default=12, help="rows per table (default 12)")
    parser.add_argument("--depth", type=int, default=3, help="path grouping depth (default 3)")
    parser.add_argument("--rev", default="HEAD", help="tree treated as live (default HEAD)")
    args = parser.parse_args()
    if args.top < 1 or args.depth < 1:
        parser.error("--top and --depth must be positive")

    try:
        git_dir = git("rev-parse", "--git-dir").strip()
        live_lines = git("ls-tree", "-r", "-l", args.rev).splitlines()
        hist_lines = git("rev-list", "--objects", "--all").splitlines(keepends=True)
    except RuntimeError as exc:
        print("NO TEETH: %s" % exc)
        return 1

    live = {}
    live_total = 0
    for line in live_lines:
        meta, _, path = line.partition(TAB)
        fields = meta.split()
        if len(fields) < 4:
            continue
        size = int(fields[3])
        live[path] = size
        live_total += size

    annotated = batch_check(hist_lines)
    if not annotated:
        print("NO TEETH: git rev-list --objects --all produced no objects")
        return 1

    hist_total = 0
    hist_versions = 0
    by_group = defaultdict(int)
    by_group_count = defaultdict(int)
    dead = defaultdict(int)
    dead_count = defaultdict(int)
    biggest = []
    for obj_type, _sha, size, path in annotated:
        if obj_type != "blob":
            continue
        hist_total += size
        hist_versions += 1
        group = group_by(path, args.depth)
        by_group[group] += size
        by_group_count[group] += 1
        if path not in live:
            dead[group] += size
            dead_count[group] += 1
        biggest.append((size, path))

    stats = count_objects()
    pack_mb = int(stats.get("size-pack", "0")) / 1024.0
    branches = len(git("for-each-ref", "--format=%(refname)", "refs/heads").splitlines())
    print("== repository ==")
    print("git_dir                  : %s" % git_dir)
    print("local_branches           : %d" % branches)
    print("pack_size_MB             : %.1f" % pack_mb)
    print("in_pack_objects          : %s" % stats.get("in-pack", "?"))
    print("loose_objects            : %s" % stats.get("count", "?"))
    print("commits_all_refs         : %s" % git("rev-list", "--all", "--count").strip())
    print("tags                     : %d" % len(git("tag").splitlines()))
    print("reachable_objects        : %d" % len(annotated))
    print("history_blob_bytes_MB    : %.1f (uncompressed, every version)" % (hist_total / MIB))
    print("history_blob_versions    : %d" % hist_versions)
    print("live_tree_bytes_MB       : %.1f over %d files (%s)" % (live_total / MIB, len(live), args.rev))

    print()
    print("== heaviest path families in history (uncompressed, every version) ==")
    print("%10s %9s  %s" % ("MB", "versions", "path (first %d components)" % args.depth))
    for group, size in sorted(by_group.items(), key=lambda kv: -kv[1])[: args.top]:
        print("%10.1f %9d  %s" % (size / MIB, by_group_count[group], group))

    print()
    print("== dead history (in history, absent from %s) ==" % args.rev)
    print("total: %.1f MB over %d blob-versions" % (sum(dead.values()) / MIB, sum(dead_count.values())))
    for group, size in sorted(dead.items(), key=lambda kv: -kv[1])[: args.top]:
        print("%10.1f %9d  %s" % (size / MIB, dead_count[group], group))

    print()
    print("== largest single blobs ==")
    for size, blob_path in sorted(biggest, reverse=True)[: args.top]:
        print("%10.1f  %s" % (size / MIB, blob_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
