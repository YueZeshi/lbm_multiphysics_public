"""Role: wiring gate for the 3D restart repairs -- the cheap, default-lane half of the pair.

Callers: `make test-fast` / `pytest tests/core/test_restart_wiring_3d.py`; the physics half is
`tests/core/test_restart_continuity_3d.py::test_restart_rebuilds_bc_profiles_and_rhos_ref`
(slow lane, ~12 min, two fresh 3D solver instances).

Why split: the through-flow leg proves the trajectory is reproduced bit-for-bit, but it costs ~12
minutes of Taichi JIT per run, so it cannot guard the default lane. This leg asserts the same two
repairs at the *wiring* level -- one call site each -- for ~0.1 s. Its teeth are the call sites:
delete `lb.resume_python_init()` from the runner, or `self.refresh_boundary_profiles()` from
`resume_python_init`, or the `rhos_ref` key from the checkpoint codec, and one assertion below
turns red. Evidence that those call sites are load-bearing (A/B on the real 150 s leg,
`runs/_rt/`, 2026-11-21): without the profile rebuild 52 of 204 checkpoint keys diverge one step
after the restart (outlet plane f -> 0, rho -> 0, |v| pinned at 0.3); without `rhos_ref` in the
archive the solid temperature diverges by 1.557e-03 after 200 steps (README 8.92 / OI-12).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INIT = REPO / "src" / "LBM" / "LBM3D" / "_initialize.py"
RUNNER = REPO / "src" / "LBM" / "run" / "runner.py"
IO = REPO / "src" / "LBM" / "LBM3D" / "_io_output.py"


def _tree(path: Path) -> ast.Module:
    assert path.is_file(), f"NO TEETH: {path} does not exist -- the gate would assert nothing"
    return ast.parse(path.read_text(encoding="utf-8-sig"))


def _method(tree: ast.Module, cls: str | None, name: str) -> ast.AST:
    """Return the named function/method node, or fail loudly (NO TEETH, R62)."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != name:
            continue
        if cls is None:
            return node
        for outer in ast.walk(tree):
            if isinstance(outer, ast.ClassDef) and outer.name == cls and node in ast.walk(outer):
                return node
    where = f"{cls}.{name}" if cls else name
    raise AssertionError(f"NO TEETH: {where} not found -- the restarted path it guards is gone")


def _calls(node: ast.AST, attr: str) -> list[ast.Call]:
    """Calls of `<anything>.attr(...)` inside `node`."""
    out = []
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if isinstance(func, ast.Attribute) and func.attr == attr:
            out.append(sub)
    return out


def test_resume_sequence_rebuilds_the_bc_profiles():
    """`resume_python_init` must replay BOTH python init and the BC-profile rebuild.

    `init_boundary()` (which fills v_bc_profile / rho_bc_profile) is reached only through
    `init_kernel()` <- `init_simulation()`; the restart path runs neither, so the rebuild has to be
    an explicit second call.
    """
    tree = _tree(INIT)
    # The 3D solver is an assembly of mixins (the class holding `resume_python_init` lives in
    # `_initialize.py` as `LBM3DInitialization`); the method name is unique in the repository.
    resume = _method(tree, None, "resume_python_init")
    assert _calls(resume, "init_python"), (
        "resume_python_init no longer calls init_python: MRT matrices, reaction fields and the "
        "outlet-drop flags would keep constructor defaults on every restart"
    )
    assert _calls(resume, "refresh_boundary_profiles"), (
        "resume_python_init no longer rebuilds the BC profiles: the first step_ab_bc_tail stamps "
        "v=0 on a fixedValue inlet and rho=0 on an outlet_pressure outlet (README 8.92)"
    )
    # The rebuild kernel itself must exist, be a Taichi kernel, and delegate to init_boundary.
    kernel = _method(tree, None, "refresh_boundary_profiles")
    decorators = [ast.unparse(d) for d in kernel.decorator_list]
    assert any("ti.kernel" in d for d in decorators), (
        f"refresh_boundary_profiles lost its @ti.kernel decorator ({decorators}): a @ti.func "
        "cannot be launched from python scope (TaichiSyntaxError), so the restart would crash"
    )
    assert _calls(kernel, "init_boundary"), (
        "refresh_boundary_profiles no longer calls init_boundary(): it would publish stale zeros "
        "instead of the restored v_BC / rho_BC"
    )


def test_runner_restart_takes_the_full_sequence():
    """The production restart path must call the one method that carries both repairs."""
    tree = _tree(RUNNER)
    for entry in ("_run_production", "_run_verify"):
        method = _method(tree, "SimulationRunner", entry)
        assert _calls(method, "resume_python_init"), (
            f"SimulationRunner.{entry} no longer calls resume_python_init: that restart path would "
            "run a half-initialised solver and collapse the through-flow faces (README 8.92)"
        )


def test_checkpoint_codec_carries_rhos_ref():
    """`rhos_ref` is the denominator of `thermalDiff: derived` -- it must survive the archive."""
    tree = _tree(IO)
    export = _method(tree, "LBM3DOutput", "export_checkpoint")
    written = [
        node for node in ast.walk(export)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "rhos_ref"
    ]
    assert written, "export_checkpoint no longer writes rhos_ref: derived solid conduction freezes"
    load = _method(tree, "LBM3DOutput", "import_checkpoint")
    # `if "rhos_ref" in ckpt:` -- the key sits on the LEFT of an `in` comparison, not among the
    # comparators (the right-hand side is the archive itself).
    guards = [
        node for node in ast.walk(load)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Constant) and node.left.value == "rhos_ref"
    ]
    assert guards, (
        "import_checkpoint no longer tests for the rhos_ref key: a pre-2026-11-21 archive would "
        "leave the field at 0 and max(0, tol) switches the solid conduction off silently"
    )
    source = ast.unparse(load)
    assert "logger.warning" in source, (
        "import_checkpoint restored rhos_ref without the legacy-archive warning: a silent "
        "fallback is exactly what R16 forbids"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
