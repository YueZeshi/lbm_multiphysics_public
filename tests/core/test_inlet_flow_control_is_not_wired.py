"""test_inlet_flow_control_is_not_wired.py — `inlet_flowrate` PI family: declared, carried, never driven.

User ruling (audit §七 action #1): **only build the gate and mark the
family unimplemented** -- do not wire it up, do not retire the fields yet.

What is actually there (static exhaust + runtime proof, audit §3.1):

* Both formats declare ``flow_kp`` / ``flow_ki`` / ``flow_measure_plane``
  (2D: 4 faces in ``LBM2D/_core.py``; 3D: 6 faces in ``LBM3D/_core.py``) and
  both checkpoint formats round-trip them.
* 3D READS them inside ``LBM3D/_boundary.py::update_bc_kernel`` -- per face
  ``delta_u = flow_kp[face]*error + flow_ki[face]*flow_error_int[face]``, added
  into ``v_bc_profile`` -- but **nothing in ``src/LBM`` ever assigns them**, so
  the gains stay 0.0 and ``delta_u`` is identically zero.  Measured:
  ``flow_error_int`` reached 1.110971e-02 after three steps while
  ``v_bc_profile[0]`` stayed bit-identical, and the measure plane read 0 so the
  "measurement" sat on the boundary row itself (probe ``_tmp/probe3d_kp.py``).
* 2D SEEDS them (0.5 / 0.05 / 3.0 in ``LBM2D/_initialize.py``) but **no
  kernel reads them**, so the seed drives nothing; the 2D inflow control that
  does run is the proportional relaxation in ``LBM2D/_boundary.py``
  (``a = 0.01``), which does not use this family.
* ``configs/`` declares no ``inlet_flowrate`` face, so the ``ti.static`` branch
  that would run the 3D controller is not even compiled in for any shipped case.

These legs pin the DEADNESS on purpose.  A half-wiring -- a config key, a read,
or a single assignment appearing on one side only -- fails them loudly instead
of shipping a knob that looks live and controls nothing.  If you genuinely wire
the family up, delete the ``INLET_FLOW_CONTROL_NOT_IMPLEMENTED`` markers in both
``_core.py``, delete this module, and update audit §3.1.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"
MARKER = "INLET_FLOW_CONTROL_NOT_IMPLEMENTED"
FAMILY = ("flow_kp", "flow_ki", "flow_measure_plane")
# The controller that *does* run on the 2D `inlet_flow` face: a first-order
# proportional relaxation of the boundary velocity, not the PI family above.
GAIN = "INLET_RELAX_GAIN"


# ─────────────────────────────────────────────────────────────── scanners ──
def _names_in(node: ast.AST) -> set[str]:
    """Every attribute/name identifier reachable inside an expression."""
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.Name):
            out.add(sub.id)
    return out


def _is_field_declaration(node: ast.AST) -> bool:
    """``self.flow_kp = ti.field(...)`` declares the field, it does not drive it."""
    value = getattr(node, "value", None)
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "field"
    )


def _assignment_sites(path: pathlib.Path) -> list[int]:
    """Lines where a FAMILY name is a Store target (``self.flow_kp[i] = ...``).

    Two things are deliberately NOT counted, because neither drives anything:
    ``self.flow_kp = ti.field(...)`` (the declaration itself, excluded by
    ``_is_field_declaration``) and ``self.flow_kp.from_numpy(ckpt[...])`` (a
    checkpoint restore is a Call, never an Assign).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        if _is_field_declaration(node):
            continue
        for target in targets:
            if _names_in(target) & set(FAMILY):
                hits.append(node.lineno)
    return sorted(hits)


def _assignment_sites_with_values(path: pathlib.Path) -> list[tuple[int, object]]:
    """``(line, literal value)`` for each FAMILY Store target.

    Same scan as :func:`_assignment_sites`, but carries the assigned constant so
    a leg can pin what the seed *is* instead of where it happens to sit.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[tuple[int, object]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        if _is_field_declaration(node):
            continue
        if not any(_names_in(target) & set(FAMILY) for target in targets):
            continue
        value = node.value
        hits.append(
            (node.lineno, value.value if isinstance(value, ast.Constant) else None)
        )
    return sorted(hits)


def _store_target_values(fn: ast.AST) -> set[int]:
    """``id()`` of every expression that is the target of a Store-ctx subscript.

    Load-bearing: in ``self.flow_kp[i] = 0.5`` only the *outer* ``Subscript``
    carries ``Store`` -- the inner ``Attribute(flow_kp)`` is ``Load``.  Without
    this exclusion an assignment counts as a read (found the hard way: the 2D
    seed in ``LBM2D/_initialize.py`` made the read scanner report three phantom
    loads and turned the 2D leg red).
    """
    return {
        id(node.value)
        for node in ast.walk(fn)
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
    }


def _kernel_read_sites(path: pathlib.Path) -> list[int]:
    """Lines where a ``@ti.kernel``/``@ti.func`` body LOADS a FAMILY name."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorated = any(
            isinstance(d, ast.Attribute) and d.attr in ("kernel", "func")
            for d in fn.decorator_list
        )
        if not decorated:
            continue
        stored = _store_target_values(fn)
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Attribute)
                and sub.attr in FAMILY
                and isinstance(sub.ctx, ast.Load)
                and id(sub) not in stored
            ):
                hits.append(sub.lineno)
    return sorted(hits)


def _declaration_sites(path: pathlib.Path) -> list[int]:
    """Lines declaring one of the FAMILY fields (``self.flow_kp = ti.field(...)``)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        i
        for i, line in enumerate(lines, 1)
        if "ti.field" in line and any(f"{name} =" in line for name in FAMILY)
    ]


def _configs_declaring_inlet_flowrate(root: pathlib.Path) -> list[str]:
    """Active (comment-stripped) ``inlet_flowrate`` hits under ``root/configs``."""
    hits = []
    for path in sorted((root / "configs").rglob("*.yaml")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "inlet_flowrate" in line.split("#", 1)[0]:
                hits.append(f"{path.relative_to(root).as_posix()}:{lineno}")
    return hits


def _comment_block_above(lines: list[str], start_line: int) -> list[str]:
    """The contiguous block of ``#`` comment lines ending just above a line.

    A fixed line window is the wrong anchor for "the note is attached to the
    declaration": the note grows when it has more to say (it gained five lines
    on when the dead clamp sites were named) and a tight window then
    fails the very edit that improved it.
    """
    out: list[str] = []
    i = start_line - 2  # 0-based index of the line above `start_line`
    while i >= 0 and lines[i].lstrip().startswith("#"):
        out.append(lines[i])
        i -= 1
    return list(reversed(out))


# ────────────────────────────────────────────────────────────────── legs ──
@pytest.mark.parametrize(
    "fmt,rel",
    [("2D", "LBM2D/_core.py"), ("3D", "LBM3D/_core.py")],
)
def test_the_marker_sits_next_to_the_declaration(fmt, rel):
    """The "not implemented" note must be attached to the code it describes.

    A marker floating anywhere in the file would let a reader move the
    declarations and leave the note behind -- so the anchor is the AST-visible
    ``ti.field`` line, not the file, and the note must sit in the comment block
    *directly above* it rather than merely somewhere within N lines of it.
    """
    path = SRC / rel
    declarations = _declaration_sites(path)
    assert declarations, f"{fmt}: no {FAMILY} field declaration found in {rel}"
    lines = path.read_text(encoding="utf-8").splitlines()
    marked = [
        decl
        for decl in declarations
        if any(MARKER in line for line in _comment_block_above(lines, decl))
    ]
    assert marked, (
        f"{fmt}: {rel} declares {FAMILY} at line(s) {declarations} but the "
        f"comment block directly above carries no {MARKER} note -- the family "
        f"is still unimplemented, so say so where a reader of the declaration "
        f"will see it (audit §3.1)"
    )


def test_3d_is_read_by_a_kernel_but_never_assigned():
    """3D's shape: the controller runs, the gains are never set ⇒ delta_u ≡ 0."""
    boundary = SRC / "LBM3D" / "_boundary.py"
    reads = _kernel_read_sites(boundary)
    assert reads, (
        "LBM3D/_boundary.py no longer reads the PI family inside a kernel: "
        "either the controller was removed (then retire the fields and this "
        "module together) or the scanner is blind"
    )
    offenders = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((SRC / "LBM3D").rglob("*.py"))
        for line in _assignment_sites(path)
    ]
    assert not offenders, (
        f"the 3D PI gains are now assigned at {offenders}, but the shipped "
        f"code still carries the {MARKER} marker: if the family is genuinely "
        f"wired now, delete the marker in LBM3D/_core.py, delete "
        f"tests/core/test_inlet_flow_control_is_not_wired.py and update audit "
        f"§3.1; do not leave a half-wired controller"
    )


def test_2d_seeds_the_gains_but_no_kernel_reads_them():
    """2D's shape is the mirror image: the seed exists, nothing consumes it."""
    offenders = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((SRC / "LBM2D").glob("*.py"))
        for line in _kernel_read_sites(path)
    ]
    assert not offenders, (
        f"a 2D kernel now reads the PI family at {offenders} while the "
        f"{MARKER} marker still claims 2D inflow control runs through the "
        f"proportional relaxation in LBM2D/_boundary.py: pick one story and "
        f"update the marker + this module + audit §3.1"
    )
    seeds = [
        (path.relative_to(ROOT).as_posix(), line, value)
        for path in sorted((SRC / "LBM2D").glob("*.py"))
        for line, value in _assignment_sites_with_values(path)
    ]
    # Anchor on the seed's CONTENT, not on its line numbers (AGENTS R72: a line
    # number in a gate must be bound to a commit; the seed moved 250-252 ->
    # 192-194 when LBM2D/_initialize.py shrank and the pin had nothing to say).
    assert [p for p, _, _ in seeds] == ["src/LBM/LBM2D/_initialize.py"] * 3, (
        f"the 2D seed moved or disappeared (now {seeds}): the marker text in "
        f"LBM2D/_core.py names the file that seeds the PI family, so keep the "
        f"two in step"
    )
    assert [v for _, _, v in seeds] == [0.5, 0.05, 3.0], (
        f"the 2D seed values changed (now {seeds}): the marker text in "
        f"LBM2D/_core.py quotes kp=0.5 / ki=0.05 / measure_plane=3.0, so keep "
        f"the two in step"
    )
    core = SRC / "LBM2D" / "_core.py"
    core_lines = core.read_text(encoding="utf-8").splitlines()
    marker_blocks = [
        block
        for block in (
            _comment_block_above(core_lines, decl) for decl in _declaration_sites(core)
        )
        if any(MARKER in line for line in block)
    ]
    assert marker_blocks, f"LBM2D/_core.py lost its {MARKER} note"
    marker_text = "\n".join(marker_blocks[0])
    assert "_initialize.py" in marker_text, (
        f"the 2D marker no longer names the file that seeds the gains: {marker_text!r}"
    )
    for (name, value) in zip(FAMILY, (0.5, 0.05, 3.0)):
        assert f"{name}={value}" in marker_text, (
            f"the 2D marker no longer quotes {name}={value}: {marker_text!r}"
        )


def test_no_case_file_declares_the_unwired_boundary_key():
    """A config key that looks live is worse than no key at all."""
    yaml_files = sorted((ROOT / "configs").rglob("*.yaml"))
    assert len(yaml_files) > 20, (
        f"only {len(yaml_files)} case file(s) found under configs/ -- a scan "
        f"that read nothing must not report green"
    )
    hits = _configs_declaring_inlet_flowrate(ROOT)
    assert not hits, (
        f"config(s) declare an inlet_flowrate face at {hits}, but the PI gains "
        f"that face needs are never assigned ({MARKER}): the run would report "
        f"a flow-controlled inlet while controlling nothing.  Wire the family "
        f"up first, or drop the key"
    )


def test_the_scanners_have_teeth(tmp_path):
    """Both scanners must find what they claim to look for, on a known input.

    Without this leg a typo in the walkers turns every assertion above into a
    vacuous green -- the repo has paid for that lesson more than once.
    """
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import taichi as ti\n"
        "\n"
        "@ti.kernel\n"
        "def k():\n"
        "    x = 1.0\n"
        "    y = self.flow_ki[0]\n"
        "\n"
        "def plain():\n"
        "    self.flow_kp[0] = 2.0\n",
        encoding="utf-8",
    )
    assert _kernel_read_sites(probe) == [6], (
        "the kernel-read scanner missed a load inside @ti.kernel (or flagged "
        "the assignment outside it)"
    )
    assert _assignment_sites(probe) == [9], (
        "the assignment scanner missed a store in a plain function (or flagged "
        "the load inside the kernel)"
    )

    fake_root = tmp_path / "cfg"
    (fake_root / "configs").mkdir(parents=True)
    (fake_root / "configs" / "case.yaml").write_text(
        "boundaryCondition:\n"
        "  inlet:\n"
        "    # type: inlet_flowrate\n"
        "    flow:\n"
        "      flowrate: 0.01\n"
        "  top:\n"
        "    type: inlet_flowrate\n",
        encoding="utf-8",
    )
    assert _configs_declaring_inlet_flowrate(fake_root) == ["configs/case.yaml:7"], (
        "the config scanner must see the active key and ignore the commented "
        "one (a commented hint is documentation, not a shipped face)"
    )

    grown = ["# " + MARKER, *["# filler"] * 30, "deco = ti.field(float)"]
    assert _comment_block_above(grown, len(grown)), (
        "a note that grew must still read as attached to the declaration"
    )
    detached = ["# " + MARKER, "# more note", "", "deco = ti.field(float)"]
    assert not _comment_block_above(detached, len(detached)), (
        "a blank line between the note and the declaration detaches it"
    )


def _function_node(path: pathlib.Path, name: str) -> ast.AST:
    """The single ``def <name>`` (kernel or plain) in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{path.name} has no function named {name!r}")


def _constant_imports(path: pathlib.Path) -> set[str]:
    """Names imported from ``..util.constant`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "util.constant":
            out.update(alias.name for alias in node.names)
    return out


def test_the_live_2d_inflow_control_is_the_proportional_relaxation():
    """The PI family is dead in 2D *because a different controller runs there*.

    ``LBM2D/_boundary.py::update_bc_kernel`` drives the face with a first-order
    proportional relaxation, ``v_bc = (a * coef + 1 - a) * v`` where
    ``a = INLET_RELAX_GAIN``.  So the honest statement is not "the 2D
    ``inlet_flow`` face does nothing" but "a different controller does the
    work", and that gain -- a hand-tuned 0.01 with no derivation (audit section
    4, X class) -- must stay single-sourced in ``util.constant`` rather than
    being re-typed inside the kernel.
    """
    constant = SRC / "util" / "constant.py"
    tree = ast.parse(constant.read_text(encoding="utf-8"))
    definitions = [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == GAIN for t in node.targets)
        and isinstance(node.value, ast.Constant)
    ]
    assert definitions == [0.01], (
        f"{GAIN} must be defined exactly once, as the literal 0.01, in "
        f"src/LBM/util/constant.py; found {definitions}"
    )

    boundary_path = SRC / "LBM2D" / "_boundary.py"
    assert GAIN in _constant_imports(boundary_path), (
        f"LBM2D/_boundary.py must import {GAIN} from ..util.constant"
    )

    kernel = _function_node(boundary_path, "update_bc_kernel")
    reads = [
        node.lineno
        for node in ast.walk(kernel)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "a" for t in node.targets)
        and isinstance(node.value, ast.Name)
        and node.value.id == GAIN
    ]
    assert len(reads) == 1, (
        f"update_bc_kernel must read the gain exactly once, as `a = {GAIN}` "
        f"(found {len(reads)} such assignment(s))"
    )
    bare = [
        node.lineno
        for node in ast.walk(kernel)
        if isinstance(node, ast.Constant) and node.value == 0.01
    ]
    assert not bare, (
        f"the relaxation gain is typed into update_bc_kernel again as a bare "
        f"0.01 (line(s) {bare}) -- that is how a single-sourced constant forks"
    )
