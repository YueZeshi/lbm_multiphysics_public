"""Shadowed definitions are invisible to compileall, ruff F821 and the bit-exact legs.

Two ``def`` with the same name in one class body are legal Python and the later
binding wins.  When the earlier one is an ``@ti.kernel`` and the later one a
plain orchestration wrapper, the wrapper's own call to that name becomes
self-recursion -- and nothing but this scan sees it: the module still imports,
still lints, and its bitwise legs still pass because the shadowed path is never
executed by them.  Recorded in CONTRIBUTING.md ("A1 已落地"): stripping the ``_kernel``
suffix from ``_slbm_source_step_kernel`` collided with the same-named Python
wrapper in the same class body.

The rule that accident produced: *with a same-named Python orchestration entry
point, do not strip the ``_kernel`` suffix*.  This gate is the mechanical half.
"""

import ast
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM"


def _bindings(body):
    """Callable names bound by *direct* children of a scope -> [lineno, ...].

    ``def``/``async def`` bind their own name; a one-target assignment binds the
    target name only when the value is itself a callable definition
    (``def``-shaped nodes or a ``lambda``), so ``f = Solver.step`` (a re-export)
    and ``g: int = 0`` are not shadowing events.
    """
    seen: dict[str, list[int]] = {}

    def add(name, lineno):
        seen.setdefault(name, []).append(lineno)

    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(stmt.name, stmt.lineno)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(
                    stmt.value, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
                add(tgt.id, stmt.value.lineno)
    return seen


def _scopes(tree):
    yield "module", tree.body
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node.body


def scan_text(text: str, label: str = "<text>"):
    hits = []
    tree = ast.parse(text)
    for scope, body in _scopes(tree):
        for name, lines in _bindings(body).items():
            if len(lines) > 1:
                hits.append(f"{label}: '{scope}' rebinds '{name}' at lines {lines}")
    return hits


def test_no_shadowed_definitions_in_the_solver_package():
    files = sorted(SRC.rglob("*.py"))
    assert files, f"nothing to scan under {SRC}"
    hits = [h for path in files
            for h in scan_text(path.read_text(encoding="utf-8"),
                               str(path.relative_to(SRC.parent)))]
    assert not hits, "\n".join(hits)


def test_the_scan_has_teeth():
    """A duplicate binds and reports; a re-export and an annotation do not."""
    text = """
class Solver:
    @staticmethod
    def step(): ...
    def step(): ...

f = Solver.step
g: int = 0
"""
    hits = scan_text(text)
    assert len(hits) == 1 and "rebinds 'step'" in hits[0], hits

    body = ast.parse("def k(): ...\nk = lambda: 0\n").body
    assert _bindings(body)["k"] == [1, 2]
