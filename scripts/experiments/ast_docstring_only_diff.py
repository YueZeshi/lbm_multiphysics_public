"""Prove a working tree differs from a git rev ONLY in docstrings and comments.

Doc batches (naming-unification A2 and its successors) must not touch executable
code. compileall proves syntax, the test suite proves behaviour on the paths it
covers -- neither proves "no other statement moved". This instrument compares,
per file, the AST dump of every statement AFTER the docstrings, between a rev
and the working tree. Comments are invisible to the AST by construction, so the
comparison is exactly "executable statements unchanged". Any moved, added or
edited statement -- including one hidden inside an otherwise untouched function,
since the function node itself is compared recursively -- is reported.

Docstrings are excluded wherever they live (module, class, function), because
each is the leading string Expr inside its own node body: stripping only the
module's would report a documented function as CODE CHANGED.

Usage:
    python scripts/experiments/ast_docstring_only_diff.py REV [path ...]
    python scripts/experiments/ast_docstring_only_diff.py --self-test

Paths default to the three solver packages. Exit 0 = every file is docstring-only.
"""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GLOBS = ("src/LBM/LBM_ax/*.py", "src/LBM/LBM2D/*.py", "src/LBM/LBM3D/*.py")


def git_show(rev, rel):
    """Return the rev's text for `rel`, or None if the file does not exist there."""
    proc = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="strict")


DOC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def drop_leading_docstring(node):
    """Remove node.body's leading string statement -- i.e. node's docstring."""
    body = node.body
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        node.body = body[1:]


def module_code(text):
    """ast.dump of every statement except docstrings (module, class, function)."""
    tree = ast.parse(text)
    drop_leading_docstring(tree)
    for node in [n for n in ast.walk(tree) if isinstance(n, DOC_NODES)]:
        drop_leading_docstring(node)
    return "\n".join(ast.dump(node) for node in tree.body)


def docstrings(text):
    """Every docstring in the file, in source order (module, class, function)."""
    tree = ast.parse(text)
    found = [ast.get_docstring(tree) or ""]
    found += [ast.get_docstring(n) or ""
              for n in ast.walk(tree) if isinstance(n, DOC_NODES)]
    return "\n".join(found)


def git_rev_exists(rev):
    """True if `rev` names a commit object. An unresolvable rev makes every file
    read as NEW, which is not a problem verdict -- so the gate would print a green
    "executable code identical" line against a baseline it cannot read. The caller
    must refuse that."""
    proc = subprocess.run(["git", "rev-parse", "--verify", "--quiet", rev + "^{commit}"],
                          cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.returncode == 0


def compare(rev, rel):
    """Return (verdict, detail) for one repo-relative path."""
    old = git_show(rev, rel)
    path = ROOT / rel
    if old is None:
        return "NEW", "not present in " + rev
    if not path.exists():
        return "DELETED", "absent from the working tree"
    new = path.read_text(encoding="utf-8")
    if module_code(old) == module_code(new):
        if docstrings(old) == docstrings(new):
            return "UNCHANGED", "neither code nor docstring moved"
        return "OK", "docstring changed, executable code identical"
    return "CODE CHANGED", "executable statements differ"


def self_test():
    """A mutation must be caught, and a docstring edit must not be."""
    base = '"""Doc."""\n\nimport os\n\n\ndef f():\n    return 1\n'
    doc_edit = '"""Doc -- retitled."""\n\nimport os\n\n\ndef f():\n    return 1\n'
    stmt_add = '"""Doc."""\n\nimport os\n\n\ndef f():\n    return 1\n\n\ndef g():\n    return 2\n'
    inside = '"""Doc."""\n\nimport os\n\n\ndef f():\n    return 3\n'
    nested = ('"""Doc."""\n\nimport os\n\n\nclass C:\n    """C doc."""\n\n'
              '    def f(self):\n        """f doc."""\n        return 1\n')
    fdoc_edit = nested.replace('"""f doc."""', '"""f doc -- retitled."""')
    cdoc_edit = nested.replace('"""C doc."""', '"""C doc -- retitled."""')
    fdoc_added = nested.replace('        """f doc."""\n', '')
    ref = module_code(base)
    nested_ref = module_code(nested)
    checks = [
        ("module docstring edit is invisible", module_code(doc_edit) == ref, True),
        ("function docstring edit is invisible", module_code(fdoc_edit) == nested_ref, True),
        ("class docstring edit is invisible", module_code(cdoc_edit) == nested_ref, True),
        ("added function docstring is invisible", module_code(fdoc_added) == nested_ref, True),
        ("docstring edit still counts as a change", docstrings(fdoc_edit) == docstrings(nested), False),
        ("added statement is caught", module_code(stmt_add) == ref, False),
        ("edited function body is caught", module_code(inside) == ref, False),
    ]
    failed = [name for name, got, want in checks if got is not want]
    for name, got, want in checks:
        print(f"  [{'PASS' if got is want else 'FAIL'}] {name}")
    return 1 if failed else 0


def main(argv):
    if "--self-test" in argv:
        return self_test()
    if not argv:
        print(__doc__.strip())
        print("error: REV is required (or --self-test)")
        return 2
    rev = argv[0]
    if not git_rev_exists(rev):
        print("error: REV %r does not name a commit -- refusing to compare "
              "against an unreadable baseline" % rev)
        return 2
    if len(argv) > 1:
        rels = [a.replace("\\", "/") for a in argv[1:]]
    else:
        rels = sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                      for pat in DEFAULT_GLOBS for p in ROOT.glob(pat))
    if not rels:
        print("error: gate scanned 0 files -- NO TEETH")
        return 1
    tally, problems = {}, []
    for rel in rels:
        verdict, detail = compare(rev, rel)
        tally[verdict] = tally.get(verdict, 0) + 1
        if verdict in ("CODE CHANGED", "DELETED"):
            problems.append(f"  {verdict}: {rel} ({detail})")
    print("compared against " + rev + ": "
          + ", ".join(f"{k}={v}" for k, v in sorted(tally.items())))
    for line in problems:
        print(line)
    if problems:
        print("FAIL: files above change executable code, not only docstrings")
        return 1
    if tally.get("NEW", 0) == len(rels):
        print("FAIL: every file is NEW in %s -- the baseline does not contain the "
              "scanned tree, so 'identical' would be vacuous (NO TEETH)" % rev)
        return 1
    print(f"OK: {len(rels)} files, executable code identical to {rev}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
