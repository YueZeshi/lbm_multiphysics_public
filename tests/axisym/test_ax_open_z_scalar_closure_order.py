"""Permanent gate: the ax open z-face scalar closure has ONE form, on the standard path.

Scope -- the *absence* of three retired switches plus the one invariant that keeps
the surviving closure honest.  Zero solver, zero JIT kernel, default lane.

Retired 2026-11-15 (user ruling: "把这些补丁都收到标准流程里面，不作为单独函数出现")
--------------------------------------------------------------------------------
``openZScalarBC`` / ``openZScalarSecondOrder`` / ``scalarOutflowIncomingOnly`` are
gone.  They were three switches around a single physical fact: streaming is a
pull, so at a directed z face the population that would arrive from OUTSIDE has
no writer.  The honest statement is a closure, not a choice -- and the tree agreed
with that: of the 279 configs that declared ``openZScalarBC``, every single one
said ``true``; ``openZScalarSecondOrder`` had one ``true``; and
``scalarOutflowIncomingOnly`` was a species-only forerunner of the same idea (it
took phi from the NEIGHBOUR column instead of the boundary cell's own state, and
TF never had that branch at all, so one face ran two closures depending on the
array).

What survives, and what this module pins
----------------------------------------
``AxialScalarSolver._open_z_face_factor`` -- called by ``_open_z_scalar_missing``
-- writes the ONE D2Q5 population that cannot arrive from inside the domain, as
the equilibrium at the face state with the FULL second-order part
``(1 + 3*e_z*u_z + 4.5*(e_z*u_z)^2 - 1.5*u.u)``.  That is the same equilibrium
``bgk_collide_D2Q5_axial`` relaxes toward; the first-order truncation left an
O(Ma^2) per-step scalar source living AT the face (measured face deficit
-8.55 -> -2.73 K at 15 s, -10.56 -> -5.26 K at 60 s).  The parity leg below is
the invariant; the coefficient set must be ONE set, not two that agree today.

The predicate is per-scalar, and that is a fix rather than a refactor: the switch
was global, so an armed run applied the transparent rebuild at EVERY directed z
face -- including a ``fixedValue`` inlet, where it replaced the Dirichlet column
re-seed with a one-slot patch (``sync_scalar_g_at_boundary`` runs AFTER
``apply_scalar_BC``, which is what re-seeds g from the pinned S).  qz350's cold
300 K carrier inlet sits on exactly that face.  ``test_the_predicate_is_per_scalar``
is what stops that check from being dropped again.

What this module deliberately does NOT claim
--------------------------------------------
1. It does not claim the closure is exact.  An equilibrium reconstruction, at any
   order, does not supply the boundary NON-EQUILIBRIUM (gradient) part, so the
   realised drain/flux ratio is still 1.35 at the investigated Ma.  That is a
   property of the closure, not a switch that was removed.
2. It cannot measure the flush behaviour -- that needs a solved duct and lives in
   ``tests/axisym/test_ax_scalar_open_outflow.py``.
"""
from __future__ import annotations

import ast
import logging
import pathlib

import pytest

from LBM.LBM_ax._io import AxialInput

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORE_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_core.py"
AX_IO_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_io.py"
STEP_SOURCES_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_step_sources.py"
COLLISION_PY = ROOT / "src" / "LBM" / "LBM_ax" / "_collision.py"
LOADER_PY = ROOT / "src" / "LBM" / "config" / "_config_loader.py"
SRC = ROOT / "src" / "LBM"
CONFIGS = ROOT / "configs"

#: The three retired attribute names, the three retired config keys, and the three
#: retired setters -- kept together so a resurrected one fails in one place.
FLAGS = ("_open_z_scalar_bc", "_open_z_scalar_second_order",
         "_scalar_outflow_incoming_only")
KEYS = ("openZScalarBC", "openZScalarSecondOrder", "scalarOutflowIncomingOnly")
SETTERS = ("set_open_z_scalar_bc", "set_open_z_scalar_second_order",
           "set_scalar_outflow_incoming_only")

# The two arms of the D2Q5 invariant, as coefficient sets.
FIRST_ORDER = frozenset({3.0})
SECOND_ORDER = frozenset({4.5, 1.5})
# `_open_z_scalar_missing` may hold the polynomial itself or delegate to the
# `_open_z_face_factor` helper; both shapes satisfy parity, so both are scanned.
FACE_FUNCS = ("_open_z_scalar_missing", "_open_z_face_factor")
COLLISION_FUNCS = ("bgk_collide_D2Q5_axial",)

#: The config key each retired setter used to drive (message assertion only).
SETTER_KEY = {
    "set_open_z_scalar_bc": "openZScalarBC",
    "set_open_z_scalar_second_order": "openZScalarSecondOrder",
    "set_scalar_outflow_incoming_only": "_reseed_scalar_face_outflow",
}


# ── AST helpers ─────────────────────────────────────────────────────────────
def _parse(path: pathlib.Path) -> ast.Module:
    src = path.read_text(encoding="utf-8")
    assert src.strip(), f"NO TEETH: {path} read as empty"
    return ast.parse(src)


def _funcs(tree: ast.Module, names: tuple[str, ...]) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name in names}


def _invar_coefficients(tree: ast.Module, names: tuple[str, ...],
                        label: str) -> frozenset[float]:
    """Float coefficients on the right of every assignment to a local ``invar``.

    Int literals are ignored deliberately: in ``u[0]*u[0] + u[1]*u[1]`` the 0/1
    are subscripts, not polynomial coefficients.  The 1.0 constant term IS kept --
    a drift there matters just as much.
    """
    found = _funcs(tree, names)
    assert found, f"NO TEETH: none of {list(names)} exists in {label}"
    coeffs: set[float] = set()
    for fn in found.values():
        for node in ast.walk(fn):
            if not isinstance(node, (ast.Assign, ast.AugAssign)):
                continue
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if not (isinstance(tgt, ast.Name) and tgt.id == "invar"):
                continue
            coeffs |= {c.value for c in ast.walk(node.value)
                       if isinstance(c, ast.Constant) and isinstance(c.value, float)}
    return frozenset(coeffs)


def _flag_attrs(tree: ast.Module) -> list[tuple[str, int]]:
    return [(n.attr, n.lineno) for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr in FLAGS]


def _static_calls(tree: ast.Module, names: tuple[str, ...]) -> list[ast.AST]:
    """Every `ti.static(...)` call inside the named functions."""
    out: list[ast.AST] = []
    for fn in _funcs(tree, names).values():
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "static"):
                out.append(node)
    return out


# ── the switches are gone, and the failures name themselves ─────────────────
class TestTheSwitchesAreGone:
    def test_no_source_module_reads_or_declares_a_flag(self):
        """A resurrected attribute would be a switch again -- and a silent one,
        because nothing would refuse it.  Scan the whole package, not just the
        three files we edited: the fold is only real if every other module is
        unable to reach for it either.
        """
        offenders: list[str] = []
        for path in sorted(SRC.rglob("*.py")):
            for attr, lineno in _flag_attrs(_parse(path)):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno} {attr}")
        assert not offenders, (
            "the retired open-z switches came back: " + "; ".join(offenders)
            + ". The closure is the standard path -- there is nothing to arm.")

    def test_the_constructor_no_longer_initialises_them(self):
        """`_core.py` is where a default would be born; assert it by name."""
        src = CORE_PY.read_text(encoding="utf-8")
        for flag in FLAGS:
            assert f"self.{flag} =" not in src, (
                f"{flag} is initialised in _core.py again -- that is a switch "
                "with a default, i.e. the patch this fold removed")

    @pytest.mark.parametrize("setter", SETTERS)
    def test_the_setters_refuse_by_name(self, setter):
        """Old scripts must fail LOUDLY and say why, not pass silently.

        The body raises before touching `self`, so a bare object is enough -- and
        that is also the proof that no state is written on the way out.
        """
        fn = getattr(AxialInput, setter)
        with pytest.raises(ValueError) as exc:
            fn(object(), True)
        msg = str(exc.value)
        assert "retir" in msg or "removed" in msg, msg
        assert SETTER_KEY[setter] in msg, (
            f"{setter} must name what it replaced, got: {msg[:200]}")

    @pytest.mark.parametrize("key", KEYS)
    def test_the_loader_refuses_the_keys(self, key):
        """Every shipped config was migrated, so a surviving key can only be a
        stale copy of one (or a leg the user has not re-loaded yet).  Accepting it
        silently would run the standard path under a label that claims a choice.
        """
        from LBM.config._config_loader import load_flow_properties

        class _Stub:
            streaming_model = 0

            def set_viscosity(self, value):
                self.visco = value

        logger = logging.getLogger("test_ax_open_z_scalar_closure_order")
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
        props = {"viscosity": {"type": "constant", "value": 1.5e-5}, key: True}
        with pytest.raises(ValueError) as exc:
            load_flow_properties({"flowProperties": props}, _Stub(), logger)
        msg = str(exc.value)
        assert key in msg, f"the refusal must name {key}, got: {msg[:200]}"
        assert "retir" in msg, msg

    def test_the_basic_alias_is_refused_too(self):
        """`basic.scalarOutflowIncomingOnly` was a second spelling of the key.

        It used to reach a deprecated-alias branch that called the (now deleted)
        setter; on 2D/3D it only warned and ignored.  Both are silent fallbacks
        now, so the loader must raise on this spelling as well -- and before the
        axis-only early return, otherwise a 2D config would slip through.
        """
        from LBM.config._config_loader import load_axis_closures

        logger = logging.getLogger("test_ax_open_z_scalar_closure_order")
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
        with pytest.raises(ValueError) as exc:
            load_axis_closures({"basic": {"scalarOutflowIncomingOnly": True}},
                               object(), logger)
        msg = str(exc.value)
        assert "basic.scalarOutflowIncomingOnly" in msg, msg[:200]
        assert "retir" in msg, msg

    def test_no_shipped_config_declares_them(self):
        """279 + 1 + 6 non-commented declarations were migrated away."""
        hits: list[str] = []
        for path in CONFIGS.rglob("*.y*ml"):
            for lineno, line in enumerate(
                    path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if any(f"{k}:" in code for k in KEYS):
                    hits.append(f"{path.relative_to(ROOT)}:{lineno}")
        assert not hits, (
            "configs still declare a retired key (they would now raise): "
            + "; ".join(hits[:10]))


# ── the surviving closure is second order, unconditionally ──────────────────
class TestTheClosureIsTheStandardPath:
    def test_face_rebuild_and_collision_share_the_same_coefficients(self):
        """The closure and the collision are two books of the SAME invariant.

        A second copy of a polynomial is how this repo keeps paying for drift
        (A38: a criterion's second transcription was left unfixed while its twin
        was repaired).  {3, 4.5, 1.5} must be one set, not two that happen to
        agree today.
        """
        coll = _invar_coefficients(_parse(COLLISION_PY), COLLISION_FUNCS,
                                   COLLISION_PY.name)
        face = _invar_coefficients(_parse(STEP_SOURCES_PY), FACE_FUNCS,
                                   STEP_SOURCES_PY.name)
        assert FIRST_ORDER <= coll and SECOND_ORDER <= coll, coll
        assert SECOND_ORDER <= face, (
            f"NOT LANDED: the open z-face rebuild carries only {sorted(face)} "
            f"while bgk_collide_D2Q5_axial relaxes toward {sorted(coll)}. The "
            "first-order form leaves an O(Ma^2) per-step source at the face "
            "(measured face deficit -8.55 -> -2.73 K at 15 s).")
        assert face == coll, (
            f"coefficient drift: face {sorted(face)} vs collision {sorted(coll)}. "
            "One of the two equilibria was re-derived -- fix the wrong one, do "
            "not widen this assert")

    def test_the_second_order_arm_is_not_gated_on_anything(self):
        """Parity must be UNCONDITIONAL -- this is the fold's own tooth.

        Until 2026-11-15 the 4.5 / 1.5 terms sat inside
        ``ti.static(... _open_z_scalar_second_order)``.  If someone reintroduces a
        guard here, the archived first-order lane comes back and this leg goes
        red: it is the difference between "the standard path" and "a switch with
        a new default".
        """
        tree = _parse(STEP_SOURCES_PY)
        for call in _static_calls(tree, FACE_FUNCS):
            consts = {c.value for c in ast.walk(call)
                      if isinstance(c, ast.Constant) and isinstance(c.value, float)}
            assert not (SECOND_ORDER & consts), (
                f"line {call.lineno}: the second-order coefficients "
                f"{sorted(SECOND_ORDER & consts)} are inside ti.static(...) again "
                "-- that is a re-introduced order switch, not the standard path")

    def test_the_parity_leg_has_teeth(self):
        """Delete the second-order line from a COPY of the source: parity must
        fail.  The real file is not touched -- that edit belongs to the consumer,
        not to the gate."""
        src = STEP_SOURCES_PY.read_text(encoding="utf-8")
        needle = ("        invar += 4.5 * eu * eu "
                  "- 1.5 * (u[0] * u[0] + u[1] * u[1])\n")
        stripped = src.replace(needle, "        pass\n")
        assert stripped != src, (
            "the second-order line's text moved -- this leg is now decorative; "
            "update the pattern, do not delete the leg")
        face = _invar_coefficients(ast.parse(stripped), FACE_FUNCS, "<stripped>")
        assert not (SECOND_ORDER <= face), (
            f"stripping the term still reports {sorted(face)} -- the scan is not "
            "looking at the code it claims to measure")

    def test_the_aa_layout_gets_the_same_write(self):
        """AA's in-place substep reads the reversed (LR) slot, so a rebuild that
        writes only ``q_miss`` is invisible half the time.

        The old answer was to REFUSE the closure on AA (the setter raised).  With
        the closure unconditional, refusing is not available -- so the write has to
        cover both layouts, exactly like ``_reseed_scalar_face`` does for the
        whole-column re-seed.  This leg is what keeps that pairing from being
        dropped: no shipped config runs AA today, which is precisely why the
        breakage would be silent.
        """
        tree = _parse(STEP_SOURCES_PY)
        fn = _funcs(tree, ("_open_z_scalar_missing",)).get("_open_z_scalar_missing")
        assert fn is not None, "NO TEETH: _open_z_scalar_missing is gone"
        src = ast.unparse(fn)
        assert "_D2Q5_LR" in src, (
            "_open_z_scalar_missing writes q_miss only -- AA reads the reversed "
            "slot, so half the substeps would not see the rebuilt population. "
            "Mirror it the way _reseed_scalar_face does.")

    def test_the_predicate_is_per_scalar(self):
        """The closure must key off the SCALAR's BC on that face, not the flow
        face alone.  A ``fixedValue`` face is a real reservoir and must keep its
        full-column re-seed; the global switch could not tell them apart, so an
        armed run patched qz350's 300 K carrier inlet with a single slot.
        """
        tree = _parse(STEP_SOURCES_PY)
        for fn_name in ("sync_scalar_g_at_boundary", "step_ab_macro_scalar"):
            fn = _funcs(tree, (fn_name,)).get(fn_name)
            assert fn is not None, f"NO TEETH: {fn_name} is gone"
            attrs = {n.attr for n in ast.walk(fn)
                     if isinstance(n, ast.Attribute)}
            assert attrs & {"bc_TF", "_sp_BC_map"}, (
                f"{fn_name} never mentions bc_TF/_sp_BC_map -- the open-face "
                "predicate lost its per-scalar BC test")
            src = ast.unparse(fn)
            assert "zeroGradient" in src, (
                f"{fn_name} no longer compares the scalar BC against "
                "zeroGradient")
