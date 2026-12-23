"""Gate: `thermalPropertiesSolid.diffusivityDensity` is one key across 2D/3D/ax (R13/R16).

Role: the DERIVED solid diffusivity divides by a density book. Before 2026-11-22 only
LBM_ax exposed the choice (frozen `rhos_ref` vs the instantaneous `rhos` the solid heat
sources use) and the loader raised on 2D/3D claiming they "have no rhos_ref" -- a claim
that stopped being true when both formats gained the field and its checkpoint slot. This
gate pins the three parts that make the key real everywhere: the flag on every solver,
the shared kernel branch that consumes it, and the loader that no longer refuses 2D/3D.
Callers: `make test-fast` (this file is pure AST/algebra, no solver build).
"""

import ast
import pathlib

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import THERMAL_DIFF_MODEL, solid_diff_coefficient
from LBM.LBM2D import LBM2DSolver

ROOT = pathlib.Path(__file__).resolve().parents[2]
FLAG = "_solid_diffusivity_density_instantaneous"
CORES = {
    "2d": ROOT / "src" / "LBM" / "LBM2D" / "_core.py",
    "3d": ROOT / "src" / "LBM" / "LBM3D" / "_core.py",
    "ax": ROOT / "src" / "LBM" / "LBM_ax" / "_core.py",
}
THERMAL = ROOT / "src" / "LBM" / "common" / "_thermal_base.py"
LOADER = ROOT / "src" / "LBM" / "config" / "_config_loader.py"


def _tree(path: pathlib.Path) -> ast.AST:
    assert path.is_file(), f"missing {path}"
    return ast.parse(path.read_text(encoding="utf-8"))


def _default_false(tree: ast.AST) -> bool:
    """True iff some `self.<FLAG> = False` assignment exists in the module."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            if (
                isinstance(tgt, ast.Attribute)
                and tgt.attr == FLAG
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
                and isinstance(node.value, ast.Constant)
                and node.value.value is False
            ):
                return True
    return False


def test_all_three_cores_own_the_density_book_flag():
    """Every solver must carry the compile-time switch, defaulting to the archived book."""
    missing = [fmt for fmt, path in CORES.items() if not _default_false(_tree(path))]
    assert not missing, (
        f"solver(s) {missing} do not assign `self.{FLAG} = False`; a format that leaves "
        "the attribute out cannot compile the shared DERIVED branch, and the loader "
        "would accept a key that does nothing"
    )


def _func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"no function {name}")


def test_the_shared_kernel_branches_on_the_flag_and_keeps_both_denominators():
    body = ast.unparse(_func(_tree(THERMAL), "solid_diff_coefficient"))
    assert "ti.static(ts.LBM." + FLAG + ")" in body, (
        "solid_diff_coefficient no longer dispatches on the density book: " + body[:400]
    )
    assert "ts.LBM.rhos_ref[i]" in body, "the frozen-book denominator disappeared"
    assert "ts.LBM.rhos[i]" in body, "the instantaneous-book denominator disappeared"
    # the dispatch must sit inside the DERIVED arm, not in the CONSTANT one
    derived = body.index("THERMAL_DIFF_MODEL.DERIVED")
    assert body.index(FLAG) > derived, "the branch leaked into the CONSTANT arm"


def test_the_loader_no_longer_calls_the_key_ax_only():
    src = LOADER.read_text(encoding="utf-8")
    assert "diffusivityDensity is an LBM_ax knob" not in src, (
        "the loader still tells 2D/3D users this is an ax-only key"
    )
    assert "2D/3D have no rhos_ref" not in src, (
        "the loader still claims 2D/3D have no rhos_ref; both formats seed the field "
        "(LBM3D/_initialize.py::_seed_rhos_ref) and archive it in checkpoints"
    )
    assert "instantaneous rhos field" in src, (
        "the instantaneous arm has no loud guard for a simulation without a rhos field"
    )
    assert FLAG in src, "the loader stopped setting the switch"


def test_the_book_ratio_is_the_inverse_density_ratio():
    """D = k/(rho*cp): the instantaneous book scales D by rhos_ref/rhos."""

    def d(k: float, rho: float, cp: float) -> float:
        return k / rho / cp

    k, cp, rho_ref, rho_now = 0.25, 1800.0, 630.0, 129.0
    ratio = d(k, rho_now, cp) / d(k, rho_ref, cp)
    assert abs(ratio - rho_ref / rho_now) < 1e-12
    assert abs(ratio - 4.883720930232558) < 1e-9


RHO_NOW = 129.0
RHO_REF = 630.0


def _build_2d(name: str, instantaneous: bool):
    """Smallest 2D solver whose solid conduction is DERIVED (the branch under test)."""
    s = LBM2DSolver(
        X=0.05, Y=0.05, Z=0.001, dx=0.01, dt=0.001, name=name, isThermal=True
    )
    s.init_simulation()
    s.init_kernel()
    s.TS.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    s.TS.cond = 0.25
    s.TS.cm = 1800.0
    s.rhos.from_numpy(np.full(tuple(s.rhos.shape), RHO_NOW, dtype=np.float32))
    s.rhos_ref.from_numpy(np.full(tuple(s.rhos_ref.shape), RHO_REF, dtype=np.float32))
    s._solid_diffusivity_density_instantaneous = instantaneous
    return s


@pytest.mark.parametrize("instantaneous,rho", [(False, RHO_REF), (True, RHO_NOW)])
def test_the_kernel_compiles_and_reads_the_book_it_was_built_with(instantaneous, rho):
    """Compile the DERIVED arm on a real solver for both books.

    The AST legs above cannot see a Taichi scoping error: the first version assigned a
    `dens` temp inside the two `ti.static` branches and read it after the block, which
    compiled to `TaichiNameError: Name "dens" is not defined` only when a 3D leg ran
    (README 8.134). A leg that compiles the kernel is the only one that can catch it.
    """
    s = _build_2d(f"ddb_{int(instantaneous)}", instantaneous)

    @ti.kernel
    def probe(ts: ti.template(), out: ti.template()):
        out[None] = solid_diff_coefficient(ts, ti.Vector([0, 0, 0]))

    out = ti.field(float, shape=())
    probe(s.TS, out)
    expect = s.TS.cond / (rho * s.TS.cm) * s.dt / s.dx ** 2
    assert float(out[None]) == pytest.approx(expect, rel=1e-6), (
        f"instantaneous={instantaneous} read D={float(out[None])}, expected {expect}; "
        "the kernel did not use the book it was compiled with"
    )
