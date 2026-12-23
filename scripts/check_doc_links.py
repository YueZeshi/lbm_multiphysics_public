#!/usr/bin/env python3
"""Gate: repository-path tokens in backticks must exist (CONTRIBUTING.md R73).

Role: scan the root rule docs and docs/**/*.md for inline single-backtick
      tokens that look like repo paths, and fail on *new* missing ones.
Callers: ``make doc-links`` (tail of ``make lint``), CI static job.

``docs/archive/`` and ``docs/devlog/`` are exempt (dated documents are never
rewritten) together with ``_tmp/`` and ``.venv/``. Missing tokens recorded in
``--baseline`` are reported as ``known`` and do not turn the gate red; only
tokens that are missing on top of the baseline fail it. Refresh the baseline
with ``--update-baseline`` (one token per line, UTF-8, sorted).

Exit codes: 0 all tokens resolve or every missing token is known, 1 new
missing tokens, 2 nothing was scanned (no document or no path token: the gate
cannot prove it read anything) or the baseline cannot be read.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT_DOCS = ("CONTRIBUTING.md", "README.md", "PROJECT.md", "DESIGN.md", "CONTRIBUTING.zh.md")
DOC_GLOB = "docs/**/*.md"
PREFIXES = (
    "docs/",
    "tests/",
    "scripts/",
    "src/",
    "configs/",
    "benchmarks/",
    "data/",
    "examples/",
    "frontend/",
    ".githooks/",
    ".github/",
)
EXACT = ("Makefile", "pyproject.toml", ".pre-commit-config.yaml")
SKIP_EXACT = ("configs/my_case.yaml",)
SKIP_PREFIXES = ("docs/archive/", "docs/devlog/", "_tmp/", ".venv/")
BAD_CHARS = set("<>*`{}|= ")
DEFAULT_BASELINE = "scripts/doc_links_baseline.txt"

INLINE_CODE = re.compile(r"`([^`\n]+)`")
FENCE = re.compile(r"^\s*(```|~~~)")


def normalize(token):
    """Drop annotations that are not part of the path itself.

    Handles the conventions used in this repo: trailing parenthetical notes,
    ``#L12`` anchors, ``path::symbol`` / ``path::Class::test`` references and
    ``path:12-34,56`` line lists (including the ``:12/:34/`` shorthand).
    """
    token = token.strip()
    token = re.sub("\\s*[(\\uFF08][^()\\uFF08\\uFF09]*[)\\uFF09]$", "", token)
    token = re.sub(r"#L\d+(?:-L\d+)?$", "", token)
    token = token.split("::", 1)[0]
    token = re.sub(r":\d.*$", "", token)
    return token.rstrip(":").strip()


def is_path_token(token):
    """True only for tokens that name something inside the repository."""
    if not token or any(ch in BAD_CHARS for ch in token) or "..." in token:
        return False
    if token in SKIP_EXACT or token.startswith(SKIP_PREFIXES):
        return False
    return token in EXACT or token.startswith(PREFIXES)


def scan_file(path, root):
    """Yield (line, token, exists) for every path-like inline code span."""
    in_fence = False
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1
    ):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in INLINE_CODE.finditer(line):
            token = normalize(match.group(1))
            if is_path_token(token):
                yield lineno, token, (root / token).exists()


def collect_docs(root):
    """Root docs plus docs/**/*.md, minus the exempt trees."""
    docs = [root / name for name in ROOT_DOCS if (root / name).is_file()]
    for doc in sorted(root.glob(DOC_GLOB)):
        rel = doc.relative_to(root).as_posix()
        if not rel.startswith(SKIP_PREFIXES):
            docs.append(doc)
    return docs


def load_baseline(path):
    """Return the known-missing token set; empty when the file is absent."""
    if not path.is_file():
        return set()
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        print("NO TEETH: cannot read baseline %s: %s" % (path, exc))
        raise SystemExit(2)
    known = set()
    for line in text.splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            known.add(entry)
    return known


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Check that repo-path tokens written in backticks exist. Exits 0 "
            "when every token resolves or all missing tokens are in the "
            "baseline, 1 on new missing paths, 2 when no document or no path "
            "token was read."
        )
    )
    parser.add_argument(
        "--root",
        default=".",
        metavar="DIR",
        help="repository root to resolve paths against (default: current directory)",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        metavar="PATH",
        help="known-missing baseline, one token per line (default: %s)" % DEFAULT_BASELINE,
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the baseline with the current missing tokens and exit 0",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()

    docs = collect_docs(root)
    if not docs:
        print("NO TEETH: 0 markdown files scanned under %s" % root)
        return 2

    total = 0
    unique = set()
    missing = []
    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        for lineno, token, exists in scan_file(doc, root):
            total += 1
            unique.add(token)
            if not exists:
                missing.append((rel, lineno, token))

    print("scanned %d files, %d path tokens, %d unique" % (len(docs), total, len(unique)))
    if total == 0:
        print("NO TEETH: no repository-path token found")
        return 2

    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = root / baseline_path
    known = load_baseline(baseline_path)

    missing_tokens = set(token for _, _, token in missing)
    known_missing = missing_tokens & known
    new_missing = [item for item in missing if item[2] not in known]

    if args.update_baseline:
        lines = sorted(missing_tokens)
        text = "".join(token + "\n" for token in lines)
        baseline_path.write_text(text, encoding="utf-8", newline="\n")
        print("baseline written: %d token(s) -> %s" % (len(lines), baseline_path))
        return 0

    print("known %d" % len(known_missing))
    if new_missing:
        for rel, lineno, token in new_missing:
            print("%s:%d %s" % (rel, lineno, token))
        print(
            "NEW MISSING: %d occurrence(s), %d unique"
            % (len(new_missing), len(set(item[2] for item in new_missing)))
        )
        return 1
    print("OK: all tokens resolve or are known; %d known missing" % len(known_missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
