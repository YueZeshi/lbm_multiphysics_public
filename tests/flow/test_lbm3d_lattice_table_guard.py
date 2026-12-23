"""The 3D lattice-table invariant has to actually execute .

On the D3Q19 velocity table was found corrupted by one element
(``e19[18][2]``: -1 -> 0), which loads every seeded cell with a phantom +z
momentum of 1/36 LU -- enough to pin ``|v|`` at VELOCITY_LIMIT, churn rho over
0.3..12.7 and invert the solid temperature profile.  That was the whole 180 K
ax-vs-3D centre-temperature gap
(````).

The repair added two things: an idempotent ``static_init_kernel()`` replay, and
``assert_lattice_tables_consistent()`` -- a kernel that sets a sticky flag when
``sum_q e_q w_q != 0``.  The comment above the replay still reads "the invariant
gate below is what stops this class from hiding again".

It did not stop anything.  The kernel was never called anywhere in the repo and
``_lattice_table_error`` was never read, so the flag could only ever hold its
initial 0.  A check that is written but not run is the same failure mode this
repository has repeatedly paid for ("门出了绿判据之前，先问它是否读到了东西"
and the A8/A9 "key written, nobody reads it" family).

So the gate is wired: ``_require_lattice_tables_consistent(where)`` clears the
flag, launches the kernel, reads it back and raises a named RuntimeError; it is
called at the end of ``init_python()`` (after the replay) and at the end of
``init_simulation()`` (after seeding -- the overrun needs an already-compiled
kernel to have replaced the global root, so a restart re-init can corrupt again).
The kernel now checks D3Q7 as well, since ``e7``/``w7`` are rebuilt by the same
``_LiveSNode.place()`` path.

The default-lane legs below are pure AST and pin the *wiring*, because that is
the part that rotted: a kernel that no one calls looks exactly like a passing
test.  The live-field legs sabotage the tables for real and must raise.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

INIT_PY = (
    Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM3D" / "_initialize.py"
)

CHECK_KERNEL = "assert_lattice_tables_consistent"
CHECK_DRIVER = "_require_lattice_tables_consistent"
ERROR_FLAG = "_lattice_table_error"


def _methods(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    out: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            out[node.name] = node
    return out


def _called_names(scope: ast.AST) -> set[str]:
    """Attribute-call targets inside ``scope`` (e.g. ``self.foo(...)`` -> foo)."""
    out: set[str] = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            out.add(node.func.attr)
    return out


def _flag_is_read(tree: ast.AST) -> bool:
    """True when the flag is read, not only assigned.

    The flag is a Taichi scalar accessed as ``self._lattice_table_error[None]``,
    so the ``self._lattice_table_error`` Attribute is in Load context even in
    ``self._lattice_table_error[None] = 1``: the Store sits on the enclosing
    Subscript.  Judging the Attribute therefore reports every write as a read
    (the first version of this helper did, and the sabotage leg caught it).
    """
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == ERROR_FLAG
            and isinstance(node.ctx, ast.Load)
        ):
            return True
    return False


class TestGateIsWired:
    """Default lane, zero JIT: the check must be defined, called and read."""

    def test_scanner_reads_the_file(self):
        """A green wiring verdict is worthless if nothing was parsed."""
        src = INIT_PY.read_text(encoding="utf-8")
        methods = _methods(ast.parse(src))
        assert len(methods) >= 20, f"only {len(methods)} functions parsed — blind"
        assert CHECK_KERNEL in methods and CHECK_DRIVER in methods

    def test_kernel_is_launched_from_the_driver(self):
        """The check kernel must be called; a defined-but-never-run kernel is
        precisely how this gate hid for eight days."""
        methods = _methods(ast.parse(INIT_PY.read_text(encoding="utf-8")))
        assert CHECK_KERNEL in _called_names(methods[CHECK_DRIVER]), (
            f"{CHECK_KERNEL} is never launched from {CHECK_DRIVER}"
        )

    def test_driver_runs_on_both_init_paths(self):
        """init_python (after the replay) and init_simulation (after seeding)."""
        methods = _methods(ast.parse(INIT_PY.read_text(encoding="utf-8")))
        for host_fn in ("init_python", "init_simulation"):
            assert CHECK_DRIVER in _called_names(methods[host_fn]), (
                f"{host_fn} does not enforce the lattice-table invariant"
            )

    def test_flag_is_read_not_only_written(self):
        tree = ast.parse(INIT_PY.read_text(encoding="utf-8"))
        assert _flag_is_read(tree), f"{ERROR_FLAG} is written but never read"

    def test_scanner_has_teeth(self):
        """Un-wire the gate in a copy; the detector must report each half gone."""
        src = INIT_PY.read_text(encoding="utf-8")
        assert f"self.{CHECK_DRIVER}(" in src

        # 1. drop the call sites -> both init-path legs must go red
        no_calls = "\n".join(
            line
            for line in src.splitlines()
            if f"self.{CHECK_DRIVER}(" not in line
        )
        methods = _methods(ast.parse(no_calls))
        for host_fn in ("init_python", "init_simulation"):
            assert CHECK_DRIVER not in _called_names(methods[host_fn])

        # 2. drop the launch inside the driver -> the kernel goes dead again
        no_launch = src.replace(
            f"        self.{CHECK_KERNEL}()\n",
            "        pass  # sabotage\n",
            1,
        )
        assert no_launch != src, "launch site not found — nothing was sabotaged"
        methods = _methods(ast.parse(no_launch))
        assert CHECK_KERNEL not in _called_names(methods[CHECK_DRIVER])

        # 3. make the flag write-only -> the read check must go red
        no_read = src.replace(
            f"if int(self.{ERROR_FLAG}[None]) == 0:",
            "if False:",
            1,
        )
        assert no_read != src, "flag read site not found — nothing was sabotaged"
        assert not _flag_is_read(ast.parse(no_read))


def _build_solver(name):
    import taichi as ti

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    n = 8.0
    solver = LBM3DSolver(n, n, n, 1.0, 1.0, name, isThermal=True, isChemical=True)
    for face in range(6):
        solver.set_BC(face, BC_FLOW.periodic)
    return solver


@pytest.mark.slow
class TestGateHasTeethOnLiveFields:
    """Slow lane: the driver must stay quiet on a good tree and raise on a
    corrupted one (the exact overrun, and the D3Q7 twin)."""

    def test_clean_init_does_not_raise(self):
        solver = _build_solver("latticeguard_clean")
        solver.init_simulation()
        assert int(solver._lattice_table_error[None]) == 0

    def test_corrupted_e19_raises(self):
        solver = _build_solver("latticeguard_e19")
        solver.init_python()
        solver.e19[18] = [0, -1, 0]  # the historical overrun, verbatim
        with pytest.raises(RuntimeError, match="Lattice velocity table corrupted"):
            solver._require_lattice_tables_consistent("test sabotage")

    def test_corrupted_e7_raises(self):
        solver = _build_solver("latticeguard_e7")
        solver.init_python()
        solver.e7[6] = [0, 0, 0]  # drops the -z direction from the D3Q7 set
        with pytest.raises(RuntimeError, match="Lattice velocity table corrupted"):
            solver._require_lattice_tables_consistent("test sabotage")

    def test_message_names_the_phantom_momentum_consequence(self):
        """Attribution, not just a red light: the operator must be told why."""
        solver = _build_solver("latticeguard_msg")
        solver.init_python()
        solver.e19[18] = [0, -1, 0]
        with pytest.raises(RuntimeError) as excinfo:
            solver._require_lattice_tables_consistent("test sabotage")
        msg = str(excinfo.value)
        assert "phantom" in msg and "1/36" in msg
        assert "test sabotage" in msg
