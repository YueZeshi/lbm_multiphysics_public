"""Independent proof that a batch of source/config edits changed COMMENT text only.

Why a second instrument for this: an applier's own convergence check is the thing
under test. This one compares the PARSED value of HEAD's blob against the working
tree for every modified YAML (so a value edit cannot pass even if the diff line
"looks like" a comment), and separately classifies every +/- line as comment or
code. It also guards the repo's own trap: capturing a child's UTF-8 output with
`text=True` and no encoding decodes through the GBK locale and dies mid-run
(documented twice in this repository, hit again while writing this file).

Usage:
    python scripts/experiments/prove_comment_only_diff.py            # configs
    python scripts/experiments/prove_comment_only_diff.py --python   # .py files

Exit 0 = every modified file's parsed tree is identical and no non-comment line
moved. Exit 1 = list the offenders.
"""
from __future__ import annotations

import ast
import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_git(args: list[str]) -> str:
    """git output decoded as UTF-8 -- never through the locale codec."""
    res = subprocess.run(["git", *args], capture_output=True, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: "
                         f"{res.stderr.decode('utf-8', 'replace')[:200]}")
    return res.stdout.decode("utf-8", "replace")


def head_blob(rel: str) -> str:
    return run_git(["show", f"HEAD:{rel}"])


def modified(prefix: str, suffix: str) -> list[str]:
    out = run_git(["status", "--porcelain", "-z"])
    mods = []
    for rec in out.split("\0"):
        if not rec.strip():
            continue
        code, path = rec[:2], rec[3:]
        if code == " M" and path.endswith(suffix) and path.startswith(prefix):
            mods.append(path)
    return sorted(mods)


def yaml_identical(rel: str, work: str) -> tuple[bool, str]:
    from ruamel.yaml import YAML

    def parse(text: str):
        return YAML(typ="safe").load(io.StringIO(text))

    head = head_blob(rel)
    try:
        a, b = parse(head), parse(work)
    except Exception as exc:  # noqa: BLE001
        return False, f"unparsable: {type(exc).__name__}: {exc}"
    return (a == b), ("tree identical" if a == b else "PARSED VALUES DIFFER")


def stripped_ast(text: str) -> str:
    """Executable AST with docstrings removed -- comments are invisible by design."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                             ast.Module)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
    return ast.dump(ast.Module(body=tree.body, type_ignores=[])) \
        if isinstance(tree, ast.Module) else ""


def diff_pairs(rel: str) -> tuple[list[str], list[str]]:
    raw = run_git(["diff", "--unified=0", "--", rel])
    minus, plus = [], []
    for line in raw.splitlines():
        if line.startswith("-") and not line.startswith("---"):
            minus.append(line[1:])
        elif line.startswith("+") and not line.startswith("+++"):
            plus.append(line[1:])
    return minus, plus


def code_part(line: str) -> str:
    """The line with its comment tail removed (quote-aware enough for YAML/configs).

    Pairwise comparison of code parts is what makes an INLINE comment edit pass
    while a value edit still fails -- a blanket "every changed line must start
    with #" would false-positive on `velocity: 0.01  # ...`.
    """
    out, in_q = [], None
    for ch in line:
        if in_q:
            out.append(ch)
            if ch == in_q:
                in_q = None
            continue
        if ch in "\"'":
            in_q = ch
            out.append(ch)
            continue
        if ch == "#":
            break
        out.append(ch)
    return "".join(out).rstrip()


def main(argv: list[str]) -> int:
    want_python = "--python" in argv
    prefix, suffix = ("", ".py") if want_python else ("configs/", ".yaml")
    mods = modified(prefix, suffix)
    print(f"modified {suffix} files: {len(mods)}")
    if not mods:
        print("NO TEETH: nothing modified to prove")
        return 1
    problems: list[str] = []
    total = 0
    for rel in mods:
        head = head_blob(rel)
        work = (ROOT / rel).read_text(encoding="utf-8")
        if want_python:
            if stripped_ast(work) != stripped_ast(head):
                problems.append(f"{rel}: executable AST differs from HEAD")
        else:
            ok, msg = yaml_identical(rel, work)
            if not ok:
                problems.append(f"{rel}: {msg}")
        if work.count("\n") != head.count("\n"):
            problems.append(f"{rel}: line count changed")
        minus, plus = diff_pairs(rel)
        total += len(minus) + len(plus)
        if len(minus) != len(plus):
            problems.append(f"{rel}: {len(minus)} removed vs {len(plus)} added "
                            f"(a rewrite, not a 1-for-1 comment swap)")
            continue
        for old, new in zip(minus, plus):
            if code_part(old) != code_part(new):
                problems.append(f"{rel}: code part moved: "
                                f"{code_part(old).strip()[:60]!r} -> "
                                f"{code_part(new).strip()[:60]!r}")
    print(f"changed +/- lines inspected: {total}; problems: {len(problems)}")
    for p in problems[:15]:
        print("  " + p)
    if problems:
        print("VERDICT: NOT comment-only")
        return 1
    print(f"VERDICT: comment/value-inert across all {len(mods)} files "
          "(parsed tree identical, every changed line's code part unchanged)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
