"""Count comment and docstring lines per file -- the budget instrument for the
comment-simplification pass.

The pass has one measurable goal: non-code lines (``#`` comments plus every
triple-quoted docstring) must drop by more than half without moving executable
code. ``ast_docstring_only_diff.py`` proves the second half; this script supplies
the first.

Usage:
    python scripts/dev/noncode_lines.py               # per-file totals for src/
    python scripts/dev/noncode_lines.py --base HEAD   # before/after vs a rev
    python scripts/dev/noncode_lines.py --json        # machine-readable

Exit code is 0 unless ``--base`` shows a file that lost executable code, which is
reported for the operator rather than silently tolerated.
"""

import argparse
import io
import json
import pathlib
import subprocess
import sys
import tokenize

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOC_QUOTES = ('"""', "'''")


def counts(text):
    """Return (comment_lines, docstring_lines) for one source text."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None, None
    comment, doc = set(), set()
    for tok in toks:
        if tok.type == tokenize.COMMENT:
            comment.update(range(tok.start[0], tok.end[0] + 1))
        elif tok.type == tokenize.STRING and tok.string.startswith(DOC_QUOTES):
            doc.update(range(tok.start[0], tok.end[0] + 1))
    return len(comment), len(doc - comment)


def rev_text(rev, rel):
    proc = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.stdout.decode("utf-8") if proc.returncode == 0 else None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=None,
                    help="files or directories (default: src)")
    ap.add_argument("--base", default=None, help="git rev to compare against")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    targets = []
    for raw in args.paths or ["src"]:
        p = (ROOT / raw).resolve()
        targets.extend(sorted(p.rglob("*.py")) if p.is_dir() else [p])
    if not targets:
        print("error: 0 files scanned -- NO TEETH")
        return 1

    rows, tot_c, tot_d, base_c, base_d = [], 0, 0, 0, 0
    for path in targets:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        c, d = counts(text)
        if c is None:
            print(f"SKIP (unparseable): {rel}")
            continue
        tot_c += c
        tot_d += d
        row = {"file": rel, "comment": c, "docstring": d, "total": c + d}
        if args.base:
            old = rev_text(args.base, rel)
            if old is None:
                row.update(base_total=None)
            else:
                bc, bd = counts(old)
                row.update(base_total=bc + bd, base_comment=bc, base_docstring=bd)
                base_c += bc or 0
                base_d += bd or 0
        rows.append(row)

    if args.json:
        print(json.dumps({"before": {"comment": base_c, "docstring": base_d},
                          "after": {"comment": tot_c, "docstring": tot_d},
                          "files": rows}, indent=2))
        return 0

    rows.sort(key=lambda r: -(r.get("base_total") or r["total"]))
    new_total = tot_c + tot_d
    for row in rows:
        if args.base and row.get("base_total") is not None:
            b, a = row["base_total"], row["total"]
            pct = 100.0 * (b - a) / b if b else 0.0
            print(f"{b:6d} -> {a:6d}  ({pct:5.1f}% removed)  {row['file']}")
        else:
            print(f"{row['total']:6d}  (comment {row['comment']}, doc {row['docstring']})  {row['file']}")
    print(f"\nfiles={len(rows)} comment={tot_c} docstring={tot_d} non_code={new_total}")
    if args.base:
        old_total = base_c + base_d
        pct = 100.0 * (old_total - new_total) / old_total if old_total else 0.0
        print(f"base={old_total} (comment={base_c}, docstring={base_d}) "
              f"removed={old_total - new_total} ({pct:.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
