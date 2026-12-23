"""Role: static arity guard for Taichi ``@ti.func`` / ``@ti.kernel`` call sites.

Callers: CI-adjacent local gates and manual audits of fused-kernel refactors; see
``docs/devlog`` for the ebdb5083 incident it was written after.

Why this exists: a dropped TRAILING argument is invisible to ``compileall``, ``ruff``
and ``pyflakes`` (the call is still syntactically valid), and Taichi only reports it at
kernel-compile time as ``TaichiSyntaxError: Parameter '<name>' missing.`` -- after the
fusion commit ebdb5083 three fused copies had silently lost their last argument
(``_wall_mrt`` x2, ``_collide_mrt`` x1 in ``src/LBM/LBM_ax/_flow.py``).  This scan
compares every decorated-function call's argument count against the def's
required..optional bounds and exits non-zero on a mismatch.

Teeth (R62): prints the file and function counts it actually read (0 -> exit 2,
``NO TEETH``), and ``--self-test`` plants a mismatch in an in-memory AST plus controls
(legit call, keyword call, classmethod, template reference) and fails if the scanner
does not separate them.
"""

import argparse
import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "src"

DECORATORS_OF_INTEREST = {"ti.func", "ti.kernel", "staticmethod", "classmethod"}
BOUND_RECEIVER_NAMES = {"self", "cls"}

# Known false positives: cross-module name collisions the name-global scan cannot
# resolve statically.  Keep this list SHORT and justified -- every entry is a hole.
ALLOWLIST = {
    ("src/cli.py", "find_latest_checkpoint"):
        "cli.py calls a 2-arg helper; the 1-arg defs are nested helpers in "
        "src/LBM/LBM2D/_io_output.py and src/LBM/LBM3D/_io_output.py",
}


def _decorator_names(node):
    names = set()
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute):
            names.add(ast.unparse(dec))
        elif isinstance(dec, ast.Name):
            names.add(dec.id)
        elif isinstance(dec, ast.Call):
            names.add(ast.unparse(dec.func))
    return names


def _is_decorated(node):
    return bool(_decorator_names(node) & DECORATORS_OF_INTEREST)


def _arity(fn):
    """Return (minimum, maximum) number of call arguments the def accepts."""
    args = fn.args
    positional = args.posonlyargs + args.args
    count = len(positional)
    if positional and positional[0].arg in BOUND_RECEIVER_NAMES:
        count -= 1
    required = count - len(args.defaults)
    kw_required = sum(1 for default in args.kw_defaults if default is None)
    return required + kw_required, count + len(args.kwonlyargs)


def _collect_defs(trees):
    defs = {}
    count = 0
    for tree in trees:
        for node in ast.walk(tree):
            candidates = []
            if isinstance(node, ast.ClassDef):
                candidates = [sub for sub in node.body
                              if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                candidates = [node]
            for fn in candidates:
                if not _is_decorated(fn):
                    continue
                count += 1
                defs.setdefault(fn.name, set()).add(_arity(fn))
    return defs, count


def _call_name(node):
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _scan_trees(trees, defs, path_of=None):
    findings = []
    for index, tree in enumerate(trees):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if not name or name not in defs:
                continue
            if any(isinstance(a, ast.Starred) for a in node.args):
                continue
            passed = len(node.args) + len(node.keywords)
            lo = min(bound[0] for bound in defs[name])
            hi = max(bound[1] for bound in defs[name])
            if passed < lo or passed > hi:
                where = path_of[index] if path_of else "<mem:%d>" % index
                findings.append((where, node.lineno, name, passed, sorted(defs[name])))
    return findings


def _parse_dir(root):
    paths, trees, skipped = [], [], []
    for path in sorted(Path(root).rglob("*.py")):
        try:
            trees.append(ast.parse(path.read_text(encoding="utf-8")))
        except SyntaxError as exc:
            skipped.append("%s: %s" % (path, exc))
            continue
        paths.append(str(path))
    return paths, trees, skipped


def _report(findings, n_files, n_defs):
    print("scanned %d files, %d decorated ti functions" % (n_files, n_defs))
    if n_files == 0 or n_defs == 0:
        print("NO TEETH: read no python files or found no decorated functions")
        return 2
    allowed = 0
    for path, line, name, passed, bounds in sorted(findings):
        rel = Path(path)
        try:
            rel = rel.relative_to(REPO_ROOT)
        except ValueError:
            pass
        key = (str(rel).replace("\\", "/"), name)
        if key in ALLOWLIST:
            allowed += 1
            continue
        print("MISMATCH %s:%d  %s(...) call args=%d def bounds=%s"
              % (key[0], line, name, passed, bounds))
    real = len(findings) - allowed
    print("allowlisted: %d, TOTAL mismatches: %d" % (allowed, real))
    return 0 if real == 0 else 1


SELF_TEST_SOURCE = '''
class Demo:
    @ti.func
    def f(self, a, b, c):
        return a + b + c

    @ti.func
    def with_default(self, a, b, c=0.0):
        return a + b

    @classmethod
    def g(cls, x):
        return x

    def callers(self):
        legit = self.f(1.0, 2.0, 3.0)
        LEGIT_KEYWORDS = self.f(a=1.0, b=2.0, c=3.0)
        LEGIT_DEFAULT = self.with_default(1.0, 2.0)
        LEGIT_CLS = self.g(1.0)
        LEGIT_TEMPLATE = ti.static(self.f)
        PLANTED = self.f(1.0, 2.0)
        return legit, LEGIT_KEYWORDS, LEGIT_DEFAULT, LEGIT_CLS, LEGIT_TEMPLATE
'''


def _self_test():
    trees = [ast.parse(SELF_TEST_SOURCE)]
    defs, count = _collect_defs(trees)
    findings = _scan_trees(trees, defs)
    probes = []

    flagged = [(line, name) for _where, line, name, _passed, _bounds in findings]
    probes.append(("planted-missing-arg-is-flagged", any(n == "f" for _l, n in flagged)))
    probes.append(("defs-are-counted", count >= 4))
    probes.append(("legit-arity-not-flagged",
                   not any(n == "with_default" for _l, n in flagged)))
    probes.append(("keyword-call-not-flagged",
                   len([1 for _l, n in flagged if n == "f"]) == 1))
    probes.append(("classmethod-not-flagged", not any(n == "g" for _l, n in flagged)))
    # teeth of the teeth: a scanner that reads nothing must not read as clean
    empty_defs, empty_count = _collect_defs([])
    probes.append(("empty-input-detected", empty_count == 0 and not empty_defs))
    probes.append(("report-is-red-on-empty-input",
                   _report([], 0, 0) == 2))

    ok = True
    for name, passed in probes:
        print(("PASS " if passed else "FAIL ") + name)
        ok = ok and passed
    print("SELF-TEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=str(DEFAULT_ROOT),
                        help="directory to scan (default: src/)")
    parser.add_argument("--self-test", action="store_true",
                        help="run the planted-mismatch + control probes and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    paths, trees, skipped = _parse_dir(args.root)
    for line in skipped:
        print("SKIP (syntax): %s" % line)
    defs, _count = _collect_defs(trees)
    return _report(_scan_trees(trees, defs, paths), len(paths), len(defs))


if __name__ == "__main__":
    sys.exit(main())
