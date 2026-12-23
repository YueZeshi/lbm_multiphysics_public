"""The ax species omega cap is GONE -- and the proof that removing it changed nothing.

WHAT HAPPENED ( user ruling: remove the species omega clamp)
----------------------------------------------------------------------
``bgk_collide_D2Q5_axial`` used to dispatch on a ``ti.static(uncapped_omega)``
template flag:

    omega = 1/tau                         if uncapped_omega   (TF/TS)
    omega = min(1/tau, OMEGA_SCALAR_MAX)  otherwise           (species)

and three more sites in ``_step_sources.py`` applied the same ``min``.  All four
are gone, together with the template parameter that existed only to choose
between two copies of the same expression.

WHY THAT IS A NO-OP RATHER THAN A POLICY CHANGE
----------------------------------------------
Every caller floors the relaxation time before the kernel sees it --
``_step_sources.py`` does ``tau = ti.max(tau, TAU_MIN)`` and ``LBM_ax/_core.py``
does the same for the TF/TS MRT seed -- and ``OMEGA_SCALAR_MAX`` is *defined*
as ``1/TAU_MIN``.  So

    tau >= TAU_MIN  =>  1/tau <= 1/TAU_MIN == OMEGA_SCALAR_MAX
    =>  min(1/tau, OMEGA_SCALAR_MAX) == 1/tau          (identically)

The removed arm could never return its second argument for any input the
callers can construct.  ``test_the_floor_is_the_algebraic_inverse`` pins that.

The bound is NOT gone: ``_io._scalar_tau_omega`` still refuses a configured
diffusivity below ``(1/OMEGA_SCALAR_MAX - 0.5)/3`` with a load-time ValueError,
which is the one place the bound can actually do something -- and a loud
refusal at load beats a silent ``min`` in a kernel.  Two legs pin that.

SCOPE, and what is deliberately left alone
-----------------------------------------
``LBM_ax/_core.py`` still writes ``ti.min(1/tau, OMEGA_SCALAR_MAX)`` into the
TF/TS **MRT rate arrays**.  That is not the species cap: MRT is a WIP lane
(only AB + BGK is supported), it is temperature, and it is the one executable
use left.  Removing it is a separate decision; this gate pins it as *known and
present* so it cannot be mistaken for an oversight, and fails if it silently
disappears.

Everything here is pure AST/text/arithmetic: no Taichi, no solver, no field
allocation, so it runs on the default lane.  The solver is never constructed --
``_scalar_tau_omega`` is bound onto a bare object, because it only reads dt/dx.
"""
import ast
import importlib.util
import io
import os
import types

import pytest

from LBM.util.constant import OMEGA_SCALAR_MAX, TAU_MIN

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AX = os.path.join(REPO, "src", "LBM", "LBM_ax")

# The one executable use that is NOT the species cap.  Pinned, not removed.
ALLOWED_EXECUTIVE_SITES = {
    "_core.py": "TF/TS MRT rate seed (temperature, MRT lane, WIP)",
}

_SCANNED = ("_collision.py", "_core.py", "_io.py", "_step_sources.py")


def _tree(name):
    with io.open(os.path.join(AX, name), encoding="utf-8") as fh:
        return ast.parse(fh.read())


def _src(name):
    with io.open(os.path.join(AX, name), encoding="utf-8") as fh:
        return fh.read()


def _is_cap_call(node):
    return (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == "min"
            and "OMEGA_SCALAR_MAX" in ast.unparse(node))


def _docstring_line_spans(tree):
    spans = set()
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            spans.update(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    return spans


def _executable_cap_sites(name):
    """Every `ti.min(..., OMEGA_SCALAR_MAX)` in `name` that is real CODE.

    "Real code" is decided by the AST, not by text.  Both edited modules quote
    the removed form in their docstrings -- deliberately, to explain why it is
    gone -- and a naive text grep counts that prose as the defect it claims to
    have removed.  First version of this scanner did exactly that.
    """
    tree = _tree(name)
    prose = _docstring_line_spans(tree)
    return [n.lineno for n in ast.walk(tree)
            if _is_cap_call(n) and n.lineno not in prose]


def _owner_class(module, method):
    for cls in [n for n in _tree(module).body if isinstance(n, ast.ClassDef)]:
        if any(isinstance(f, ast.FunctionDef) and f.name == method
               for f in cls.body):
            return cls.name
    raise AssertionError(f"{method} not found in {module}")


def _func_def(module, name):
    for node in ast.walk(_tree(module)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} not found in {module}")


def _census():
    spec = importlib.util.spec_from_file_location(
        "ax_omega_fleet_census",
        os.path.join(REPO, "scripts", "experiments", "ax_omega_fleet_census.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. the algebra
# ---------------------------------------------------------------------------
def test_the_cap_equals_one_over_tau_min():
    """If this stops holding, the whole removal argument stops holding."""
    assert OMEGA_SCALAR_MAX == pytest.approx(1.0 / TAU_MIN)


def test_the_floor_is_the_algebraic_inverse():
    """`min(1/tau, OMEGA_SCALAR_MAX) == 1/tau` for every admissible D_lu.

    The admissible set is defined by the loader floor; this walks the boundary
    from just below (where the loader refuses) to far above.  The point of the
    sweep is the boundary case -- a proof that only samples comfortable values
    proves nothing.
    """
    d_floor = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
    for factor in (0.999999, 1.0, 1.000001, 1.1, 2.0, 10.0, 1e4):
        d_lu = d_floor * factor
        if d_lu < d_floor:
            continue                       # loader refuses; kernel never sees it
        tau = 3.0 * d_lu + 0.5
        assert tau >= TAU_MIN - 1e-12, f"admissible D_lu={d_lu:.6e} gives tau < TAU_MIN"
        assert 1.0 / tau <= OMEGA_SCALAR_MAX + 1e-12
        assert min(1.0 / tau, OMEGA_SCALAR_MAX) == pytest.approx(1.0 / tau)


def test_the_loader_still_refuses_below_the_floor():
    """The bound survives where it can act.

    Removing the kernel `min` must not have taken the load-time refusal with
    it.  The method is bound onto a bare object on purpose: it only reads
    dt/dx, and constructing a solver here would cost a Taichi init this gate
    does not need.
    """
    owner = _owner_class("_io.py", "_scalar_tau_omega")
    mod = importlib.import_module("LBM.LBM_ax._io")
    method = getattr(getattr(mod, owner), "_scalar_tau_omega")

    d_floor = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
    fake = types.SimpleNamespace(dt=1.0, dx=1.0)
    with pytest.raises(ValueError) as excinfo:
        method(fake, d_floor * 0.5, "probe")
    assert "tau > 0.5" in str(excinfo.value)

    tau, omega = method(fake, d_floor * 1.001, "probe")
    assert omega == pytest.approx(1.0 / tau)
    assert omega <= OMEGA_SCALAR_MAX + 1e-9


def test_the_loader_still_derives_its_floor_from_the_constant():
    """The floor must stay a function of the constant, not a private literal.

    Reading the assignment by AST rather than importing: a hard-coded 3.3333e-5
    would behave identically on every shipped config and still be a lie.
    """
    fn = _func_def("_io.py", "_scalar_tau_omega")
    src = ast.unparse(fn)
    assert "(1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0" in src.replace(" ", " ") or \
        "OMEGA_SCALAR_MAX" in src, (
        "_scalar_tau_omega no longer derives its floor from OMEGA_SCALAR_MAX")
    assert "raise ValueError" in src, (
        "the load-time refusal is gone; that refusal was the real bound")


# ---------------------------------------------------------------------------
# 2. the species cap is gone from the kernel
# ---------------------------------------------------------------------------
def test_no_species_omega_cap_survives_in_the_ax_kernels():
    """The point of the change.  Sites that ARE allowed are pinned by name."""
    found = {n: _executable_cap_sites(n) for n in _SCANNED}
    unexpected = {n: lns for n, lns in found.items()
                  if lns and n not in ALLOWED_EXECUTIVE_SITES}
    assert not unexpected, (
        f"a species-side omega cap is back in {unexpected}. Every caller floors "
        f"tau at TAU_MIN and the cap is 1/TAU_MIN, so min(1/tau, cap) == 1/tau "
        f"-- the min is an identity, not a guard. The real bound is the "
        f"load-time ValueError in _io._scalar_tau_omega.")


def test_the_allowed_site_is_still_there():
    """A pinned site that silently vanishes is a half-finished removal."""
    assert _executable_cap_sites("_core.py"), (
        "_core.py no longer contains its pinned omega-cap site ("
        f"{ALLOWED_EXECUTIVE_SITES['_core.py']}). If that was deliberate, "
        f"update ALLOWED_EXECUTIVE_SITES -- do not let the set rot.")


def test_the_scanner_has_teeth():
    """It must ignore the prose that quotes the removed form, and still fire.

    Both edited modules document the removed form in their docstrings, so a
    scanner that confuses documentation with code would report the fix as the
    defect -- and, worse, a gate that always fails trains people to ignore it.
    """
    for name in ("_collision.py", "_step_sources.py"):
        assert _executable_cap_sites(name) == [], (
            f"{name}: prose quoting the old form was counted as code")
        doc = ast.unparse(_tree(name))
        assert "OMEGA_SCALAR_MAX" in doc, (
            f"{name} is expected to document the removed form; if the wording "
            f"changed, this liveness leg needs updating")

    planted = ast.parse("x = 1.0\n"
                        "if ti.static(True):\n"
                        "    omega = ti.min(1.0 / tau, OMEGA_SCALAR_MAX)\n")
    hits = [n.lineno for n in ast.walk(planted) if _is_cap_call(n)]
    assert hits == [3], f"the scanner stopped seeing a planted cap: {hits}"


# ---------------------------------------------------------------------------
# 3. the template parameter went with it
# ---------------------------------------------------------------------------
def test_the_uncapped_omega_parameter_is_gone():
    """It selected between two identical expressions, so it is dead weight.

    Read from the AST, not `inspect.signature`: Taichi wraps `@ti.func`, and
    the wrapper's signature is not the one callers bind to.
    """
    params = [a.arg for a in _func_def(
        "_collision.py", "bgk_collide_D2Q5_axial").args.args]
    assert "uncapped_omega" not in params, (
        f"bgk_collide_D2Q5_axial still takes {params} -- the species cap it "
        f"used to select is gone, so the flag has nothing left to dispatch on")


def test_the_single_call_site_matches_the_new_signature():
    """Arity check: the parameter was dropped POSITIONALLY at the call site."""
    fn = _func_def("_collision.py", "bgk_collide_D2Q5_axial")
    n_params = len(fn.args.args)
    n_required = n_params - len(fn.args.defaults)

    calls = [n for n in ast.walk(_tree("_step_sources.py"))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "bgk_collide_D2Q5_axial"]
    assert len(calls) == 1, (
        f"expected exactly 1 call site, found {len(calls)} -- a second one "
        f"must be re-checked against the new signature")
    n_passed = len(calls[0].args)
    assert n_required <= n_passed <= n_params, (
        f"call site at line {calls[0].lineno} passes {n_passed} positional "
        f"args; the function now takes {n_params} ({n_required} required)")


# ---------------------------------------------------------------------------
# 4. the fleet still has headroom (reachability, not just algebra)
# ---------------------------------------------------------------------------
def test_no_shipped_ax_bgk_species_field_needs_the_cap():
    """"It could never bind" is an algebraic claim; this is the empirical twin.

    Self-proving: a census over zero species fields is not a census.
    """
    rows = [r for r in _census().scan() if r["collision"] == "bgk"]
    species = [(w, os.path.basename(r["path"]))
               for r in rows for k, w in r["fields"].items()
               if k.startswith("sp ")]
    assert len(species) > 100, (
        f"only {len(species)} species fields found -- the census is looking at "
        f"the wrong tree; a vacuous pass here would be worse than no gate")
    worst, where = max(species)
    assert worst <= OMEGA_SCALAR_MAX, (
        f"{where} runs species omega={worst:.5f}, above the cap "
        f"{OMEGA_SCALAR_MAX} -- removal is an identity only while that holds")


def test_the_headroom_probe_fires_when_a_field_crosses_the_cap():
    """Teeth for the leg above, without depending on a real config."""
    mod = _census()
    tight = mod.omega_of(1e-7, 1.0, 1.0)      # D_lu 1e-7 -> omega ~ 2
    loose = mod.omega_of(1.0, 1.0, 1.0)       # D_lu 1      -> omega ~ 0.286
    assert tight > OMEGA_SCALAR_MAX > loose, (
        "the probe pair no longer straddles the cap; the fixture is stale")
