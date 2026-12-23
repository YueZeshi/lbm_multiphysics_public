#!/usr/bin/env python
"""Comment-stripped diff of two LBM configs: proves a family swap is single-variable.

Role:
    Compare two config files line by line after stripping comments, so a statement
    such as "``park6comsol`` differs from ``park6`` in only the reaction block plus
    identity and output paths" is a measured reading rather than an eyeball claim.
    This is the evidence instrument for the single-variable discipline used by every
    generated T-scan family in ``scripts/experiments/build_*_tscan.py``: a swapped
    scheme may change the reactions, ``name:``, the author line and the four output
    paths, and nothing else -- no grid, no time step, no boundary condition, no
    ``endTime``, no thermal property, no sampling probe.

Callers:
    Run by hand when a report needs the changed-line inventory of a config pair; the
    readings are quoted in  §3.
    Sibling instruments: build_park6_tscan.py / build_park6comsol_tscan.py (which
    emit the pairs and check their own output byte-for-byte), and
    ast_docstring_only_diff.py (the same idea for Python source).

Output is deliberately ASCII-only: the native Windows console is GBK and several
configs carry non-ASCII in comments and the ``author:`` line, which would otherwise
raise UnicodeEncodeError after all the work is done.
"""

from __future__ import annotations

import argparse
import difflib
import pathlib
import sys


def ascii_safe(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def non_comment_lines(path: pathlib.Path) -> list[tuple[int, str]]:
    """(1-based line number, line) for every line with content left of any '#'."""
    out: list[tuple[int, str]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        body = line.split("#", 1)[0].rstrip()
        if body.strip():
            out.append((i, body))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Comment-stripped diff of two configs (single-variable check).")
    ap.add_argument("a", help="the base config, e.g. configs/ax_ofcp_T879_park6.yaml")
    ap.add_argument("b", help="the variant config, e.g. ..._park6comsol.yaml")
    ap.add_argument("--max-lines", type=int, default=0,
                    help="cap the number of differing lines printed (0 = all)")
    args = ap.parse_args(argv)

    pa, pb = pathlib.Path(args.a), pathlib.Path(args.b)
    for p in (pa, pb):
        if not p.is_file():
            print(f"ERROR: not a file: {p}")
            return 2

    la = non_comment_lines(pa)
    lb = non_comment_lines(pb)
    sa = [text for _, text in la]
    sb = [text for _, text in lb]

    print(f"A = {pa}")
    print(f"B = {pb}")
    print(f"non-comment lines: A {len(sa)}  B {len(sb)}")
    if sa == sb:
        print("READING: identical after comment stripping (zero changed lines)")
        return 0

    diff = difflib.unified_diff(sa, sb, lineterm="", n=0)
    body = [ln for ln in diff
            if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
    n_changed = len(body) // 2 if len(body) % 2 == 0 else -1
    print(f"differing lines: {len(body)}"
          + (f"  => {n_changed} changed lines" if n_changed >= 0 else ""))
    shown = body if args.max_lines <= 0 else body[: args.max_lines]
    for ln in shown:
        print("   " + ascii_safe(ln))
    if len(shown) < len(body):
        print(f"   ... {len(body) - len(shown)} more line(s) suppressed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
