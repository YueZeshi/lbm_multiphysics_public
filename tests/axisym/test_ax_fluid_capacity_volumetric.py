"""The gas capacity volume book: ONE shared definition, OFF is inert, ON moves.

`set_fluid_capacity_volumetric` multiplies the fluid side's per-cell heat
capacity by ``eps = 1 - solid``. It exists because the SOLID side of the same
LTNE term has carried a volume correction since
(``rhos_matrix = rhos / solid``) while the gas side read ``cp_f * rho_lattice`` --
a whole porous cell treated as gas. OF (porousGasificationFoam) weights both
sides by volume.

Four gas-side consumers exist and they must move together: the LTNE exchange gas
side, the gas reaction heat, the birth-enthalpy companion, and the DERIVED fluid
diffusivity's denominator. TWO of them call the MODULE-level
``fluid_capacity(lbm, T, i, j)`` -- a ``ti.func``, not a method, because
``ReactionsAxial`` needs it and holds the LBM rather than the scalar solver. The
fourth builds it inline (it needs cp and rho separately for ``alpha = k/(cp*rho)``)
and the source-text leg below allows and pins exactly that one extra occurrence.

The birth-enthalpy companion is the third consumer and it deliberately does NOT
route through the shared capacity: its credit is in temperature units, so ``cp``
CANCELS -- the newborn mass arrives at the solid's temperature and the capacity
appears on both sides of the mixing increment. ``880a2f16`` routed it through
``fluid_capacity`` (= ``cp_f * rho``) anyway, which is short by exactly ``cp_f``
(1/1000 at the production ``cp_f = 1000`` J/(kg K)); ``d1e51976`` restored the
pre-regression law, and the leg
``test_the_birth_enthalpy_companion_does_not_route_through_the_capacity`` pins
that contract so the regression cannot come back through this helper. Its divisor
is ``rho``, times ``(1 - solid)`` when this book is armed -- the pore-volume
factor is legitimate there, only ``cp`` must not appear.

What is checked, and which of it is physics rather than code hygiene:

1. **Coherence** -- all four consumers carry the factor. The defect was invisible
   precisely because four copies of the capacity existed and none had the pore
   fraction, so a fifth copy would restore it.
2. **Inertness when OFF** -- OFF must reproduce ``cp_f * rho_lattice`` exactly.
   That is what makes arming the switch a measurement rather than a silent change
   of the archived benchmark.
3. **Direction** -- armed, a porous cell loses capacity by exactly eps and a
   free-fluid cell does not move at all (eps = 1 there).
4. **Liveness** -- an armed run must move the real source accumulator.

ONE module-scoped solver is built and shared: re-running ``ti.init`` per leg
leaves previously created fields pointing at a dead runtime (the repository
already records access violations from accumulating Taichi solvers in one
process), which is why the earlier draft of this file failed with
``ti.field shape () does not match`` on a fixture whose fields were perfectly
well shaped.
"""
import numpy as np
import pytest

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 8
ROOT_REL = "src/LBM/LBM_ax"
_SOLVER = None


def solver():
    """One process-wide solver; `ti.init` must not be called per leg."""
    global _SOLVER
    if _SOLVER is not None:
        return _SOLVER
    import taichi as ti

    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_specie("wood", True, 18.0, is_solid=True)
    s.set_specie("N2", False, 28.0)
    s.set_inert_specie("N2")
    for f in range(4):
        s.set_specie_BC("N2", f, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(1.0)
    s.init_simulation()
    _SOLVER = s
    return s


def set_solid(value, cells=None):
    """Stamp `solid` on the whole grid, or on `cells` (value 0 elsewhere)."""
    import taichi as ti

    s = solver()
    m = np.zeros((s.nr, s.nz), dtype=np.float32)
    if cells is None:
        m[:] = value
    else:
        for (i, j) in cells:
            m[i, j] = value
    s.solid.from_numpy(m)
    s.rho.fill(1.0)
    ti.sync()


def capacity(i, j, T_phys=400.0):
    """Read the capacity Taichi computes, from inside a kernel.

    A Python-level call would bypass the `ti.static` dispatch and would not be
    testing the wired path.
    """
    import taichi as ti

    from LBM.LBM_ax._step_sources import fluid_capacity

    s = solver()
    out = ti.field(float, shape=())

    @ti.kernel
    def probe(out: ti.template(), i: ti.i32, j: ti.i32):
        out[None] = fluid_capacity(s, T_phys, i, j)

    probe(out, i, j)
    ti.sync()
    v = float(out[None])
    return v


# ── 1. coherence ──────────────────────────────────────────────────────────

def test_the_live_shared_callers_route_through_the_module_function():
    """LTNE exchange and gas reaction heat must both call the shared helper.

    It is TWO and not three since ``d1e51976`` : the birth-enthalpy
    companion deliberately does not route through it -- see the module docstring
    and the leg below, which pins that decision instead of counting it. The
    failure this leg still prevents is one of the two LIVE sites going back to
    spelling ``cp_f * rho`` out, which is how the pore fraction became invisible
    in the first place.
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    total = 0
    for rel in (f"{ROOT_REL}/_step_sources.py", f"{ROOT_REL}/_chemical.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name == "fluid_capacity":
                total += 1
    assert total >= 2, (
        f"expected >= 2 consumers of the shared fluid_capacity (LTNE exchange, "
        f"gas reaction heat), found {total}"
    )


def test_the_birth_enthalpy_companion_is_the_mixing_increment():
    """``cp`` must CANCEL at the birth-enthalpy site -- pinned, because it is a fix.

    Two things this leg protects, both of them measured regressions:

    1. ``880a2f16`` routed the site through ``fluid_capacity`` (``cp_f * rho``),
       which is short by ``cp_f``; ``d1e51976`` restored the pre-regression
       expression.  Nothing here needs a judgement about which convention is
       right: the comment, the pre-regression code and the physics agree, and
       the expression between them did not.
    2. The increment is the MIXING form ``(T_s - T_f) * drho / rho`` (OpenFOAM's
       ``heatUpGas = cp (T_s - T_f) mdot``), not the historical ``T_s * drho /
       rho``.  The old form assumed the newborn gas arrived at 0 K: on the 736 K
       Park leg it credited 27.9 K of fictitious pore-gas heating over the run
       (physical value <= 1.1 K) and, once the divisor had also been moved to the
       real density, overshot the wall temperature and went NaN at t=78 s
       (bisect: first failing commit ``b340dc07``).

    The divisor and ``drho_final`` share ONE kg/m3 book: ``_rho_phys`` was
    unified to ``rho_lattice * P0/(R T)`` on (audit D3), so the ratio
    is book-free and ``cp`` still cancels.
    """
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2]
           / f"{ROOT_REL}/_chemical.py").read_text(encoding="utf-8")
    i_site = src.find("(T_ts - T_tf) * drho_final")
    assert i_site > 0, (
        "the birth-enthalpy increment is not the mixing form any more: it must be "
        "(T_s - T_f) * drho / rho; the historical T_s * drho/rho credits the "
        "newborn gas from 0 K and does not vanish at equilibrium (736 K leg: "
        "27.9 K fictitious heating, NaN at t=78 s)"
    )
    assert "(T_ts * drho_final" not in src, (
        "the full-enthalpy form T_s * drho is back at the birth site"
    )
    i_denom = src.find("denom = ti.max(self.LBM._rho_phys(i, j), EPS)")
    assert 0 < i_denom < i_site, (
        "the birth-enthalpy divisor is no longer the unified physical density: "
        "drho is kg/m3 from the species book, so the divisor must be the same "
        "kg/m3 book (audit D3)"
    )
    window = src[i_denom:i_site]
    assert "cap_f" not in window and "fluid_capacity(" not in window, (
        "the birth-enthalpy site is routing through the shared capacity again: "
        "that is the 2026-10-13 regression, where cp must cancel"
    )


def test_the_pore_factor_lives_in_exactly_two_places():
    """One shared site, plus the one branch that cannot call it.

    `alpha = k/(cp*rho)` needs cp and rho separately, so the DERIVED-diffusivity
    branch builds the same capacity inline. That is the ONLY other occurrence,
    and the next leg pins that it carries the factor.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / ROOT_REL
    hits = []
    for p in sorted(root.glob("*.py")):
        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "1.0 - " in line and "solid" in line and "_fluid_capacity_volumetric" not in line:
                # the helper body and the diffusivity branch both guard on the flag
                if "cap = cap * ti.max(1.0 - " in line or "D = k /" in line \
                        or "* ti.max(1.0 - lbm.solid" in line:
                    hits.append(f"{p.name}:{ln}")
    assert len(hits) == 2, (
        f"expected exactly 2 pore-volume expressions (the shared helper and the "
        f"diffusivity branch that shares it), found {len(hits)}: {hits}"
    )


def test_the_diffusivity_branch_carries_the_factor():
    """alpha must pick the volume book up too.

    Otherwise the fluid's diffusion changes volume book while its heat capacity
    does not -- the same split brain this change exists to close.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = (root / f"{ROOT_REL}/_step_sources.py").read_text(encoding="utf-8")
    # TWO branches exist, and `src.find` returns the FIRST -- which is the
    # env-gated keeps_eps one. The original version therefore asserted about a
    # branch that is OFF by default and passed whatever the live default branch
    # did. Both are checked separately and by name.
    # The site is a TRIPTYCH and all three arms must be present and distinct.
    # A search for the assignment alone finds whichever branch happens to come
    # first; the original version did exactly that and asserted about the
    # env-gated branch while the live default branch went unchecked.
    i_cap = src.find("if ti.static(lbm._fluid_capacity_volumetric):")
    assert i_cap > 0, (
        "the OUTER gate is gone. Without it the pore factor applies to every "
        "leg, including fluidCapacityVolumetric: false -- which is every "
        "archived leg. That regression has already happened once."
    )
    i_keep = src.find("if ti.static(lbm._capvol_diffusivity_keeps_eps):", i_cap)
    assert i_keep > i_cap, "the keeps_eps sub-branch is gone or is not nested"
    i_inner_else = src.find("else:", i_keep)
    assert i_inner_else > i_keep, "the keeps_eps sub-branch has no else"
    # `find`'s start index is INCLUSIVE, so searching from i_inner_else
    # returns i_inner_else itself -- the outer else was never located and the
    # distinctness assertion below failed for that reason alone.
    i_outer_else = src.find("else:", i_inner_else + 1)
    assert i_outer_else > i_inner_else, "the outer gate has no else"
    i_ret = src.find("return ti.max(D, 1e-12)", i_outer_else)
    assert i_ret > i_outer_else, "the diffusivity site has no return"

    window_archived = src[i_keep:i_inner_else]
    assert "ti.max(1.0 - lbm.solid" in window_archived, (
        "the ARCHIVED arm must keep the pore factor: ax688_gascapvol_on was "
        "produced with it and its checkpoints are on disk"
    )
    window_derived = src[i_inner_else:i_outer_else]
    assert "ti.max(1.0 - lbm.solid" not in window_derived, (
        "the DERIVED arm must NOT carry the pore factor: eps multiplies both the "
        "pore area fraction and the pore volume fraction, so it cancels. If this "
        "fires, someone has re-coupled them."
    )
    window_off = src[i_outer_else:i_ret]
    assert "ti.max(1.0 - lbm.solid" not in window_off, (
        "the FLAG-OFF arm must not carry the pore factor -- this is the path "
        "every archived leg takes"
    )


# ── 2. inertness when OFF ─────────────────────────────────────────────────

def test_on_is_the_constructor_default():
    """The pore-volume book is the DEFAULT since.

    Flipped by R86 discipline: the old default counted the whole cell as gas, so
    the gas-side thermal inertia inside a pellet was high by 1/eps (2.5x at
    eps = 0.4).  That is a parameter error, not a modelling choice -- see
     section 4 item (a).  Legs
    archived before stay reproducible through the explicit
    `basic.fluidCapacityVolumetric: false` escape hatch, which the other legs in
    this file exercise.
    """
    s = solver()
    assert s._fluid_capacity_volumetric is True, (
        "the pore-volume book must default to True: the whole-cell book "
        "overestimates the gas capacity by 1/eps"
    )


def test_off_reproduces_the_archived_expression_exactly():
    """OFF must equal `cp_f * rho_lattice`, cell for cell.

    This is the bit-level promise that makes the sweep arms comparable, so it is
    checked against the archived expression rather than against another run.
    """
    import taichi as ti

    from LBM.LBM_ax._collision import fluid_capacity_model
    from LBM.LBM_ax._step_sources import fluid_capacity

    s = solver()
    # Archived book = whole cell; the constructor default is now the pore-volume
    # book, so pin the escape hatch explicitly (this is the bit-level promise).
    s.set_fluid_capacity_volumetric(False)
    set_solid(0.6)
    got = ti.field(float, shape=())
    want = ti.field(float, shape=())

    @ti.kernel
    def probe(got: ti.template(), want: ti.template(), i: ti.i32, j: ti.i32):
        got[None] = fluid_capacity(s, 400.0, i, j)
        want[None] = fluid_capacity_model(s, 400.0) * 1.0    # rho_lattice = 1

    probe(got, want, 4, 4)
    ti.sync()
    assert float(got[None]) == pytest.approx(float(want[None]), rel=1e-6), (
        f"OFF must equal cp_f * rho_lattice ({float(want[None])}); "
        f"got {float(got[None])}"
    )


# ── 3. direction when ON ─────────────────────────────────────────────────
#
# These two need a FRESH compilation per arm for the same reason the liveness leg
# does: `_fluid_capacity_volumetric` is read under `ti.static`. The single
# process-wide solver has already compiled `fluid_capacity` with the flag False,
# so flipping it here and re-reading would compare the same number with itself.
# Hence one subprocess per arm, each compiling for the first time.

_PROBE_SRC = '''
import sys
import numpy as np
sys.path.insert(0, r"{root}")
sys.path.insert(0, r"{tests_dir}")
import importlib.util as u
spec = u.spec_from_file_location("gate", r"{this}")
m = u.module_from_spec(spec)
spec.loader.exec_module(m)
import taichi as ti
from LBM.LBM_ax._step_sources import fluid_capacity

s = m.solver()
s.set_fluid_capacity_volumetric(sys.argv[1] == "on")
m.set_solid({solid_value}, cells=[({ci}, {cj})])
out = ti.field(float, shape=())


@ti.kernel
def probe(out: ti.template(), i: ti.i32, j: ti.i32):
    out[None] = fluid_capacity(s, 400.0, i, j)


probe(out, {ci}, {cj})
ti.sync()
print("CAP", float(out[None]))

# the real macro kernel, with the solid-side fields the exchange gate needs.
# NB it recovers Tf/Ts from the DISTRIBUTION layers (`TF_G_comp` / `TS_G_comp`),
# not from the S fields, so filling `TF_S` alone leaves the exchange at zero --
# which is exactly the shape of a false green this leg has to avoid.
s.rhos.fill(630.0)
# Tf must DIFFER from Ts or the exchange is exactly zero and the armed/off
# comparison is vacuous again. (Symmetric fill was the previous draft's bug.)
for c in range(5):
    s.TF_G_comp[c].fill(0.5)
    s.TS_G_comp[c].fill(0.1)
s.TS_exchangeCoef.fill(2.0)
s.TS_exchangeSurface.fill(1.0)
ti.sync()
s.scalar.step_ab_macro_scalar()
ti.sync()
print("MAXABS", float(np.abs(s.TF_dS.to_numpy()).max()))
print("TSMAX", float(np.abs(s.TS_dS.to_numpy()).max()))
'''


def _run_arm(script_text, mode, tag):
    """Run `script_text` in a fresh process with `mode` as argv[1].

    Written to a REAL FILE rather than `python -c`: Taichi AST-transforms
    `@ti.kernel` bodies through `inspect.getsourcelines`, which has nothing to
    read for `-c` code and raises "Cannot find source code". That is a property of
    this instrument, not of the solver.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    import tests.workspace_tmp as wst

    here = Path(__file__).resolve()
    d = wst.scratch_dir(f"axcap_{tag}")
    path = d / "probe.py"
    path.write_text(script_text, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(here.parents[2] / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    out = subprocess.run([sys.executable, str(path), mode],
                         capture_output=True, text=True, env=env,
                         encoding="utf-8", errors="replace", timeout=900)
    vals = {}
    for ln in out.stdout.splitlines():
        if ln.startswith("CAP "):
            vals["cap"] = float(ln.split()[1])
        elif ln.startswith("MAXABS "):
            vals["maxabs"] = float(ln.split()[1])
    if not vals:
        raise AssertionError(
            f"arm {mode} produced no reading (returncode={out.returncode})\n"
            f"STDOUT:\n{out.stdout}\nSTDERR:\n{out.stderr}"
        )
    return vals


def _arm(solid_value, cell, mode):
    from pathlib import Path

    here = Path(__file__).resolve()
    code = _PROBE_SRC.format(
        root=here.parents[2], tests_dir=here.parent, this=here,
        solid_value=float(solid_value), ci=int(cell[0]), cj=int(cell[1]))
    return _run_arm(code, mode, f"{solid_value}_{cell[0]}_{cell[1]}".replace(".", ""))


def test_armed_leaves_a_free_fluid_cell_unchanged():
    """solid = 0 => eps = 1, so the two books must agree there."""
    off = _arm(0.0, (5, 5), "off")["cap"]
    on = _arm(0.0, (5, 5), "on")["cap"]
    assert off == pytest.approx(on, rel=1e-6), (
        f"the switch must be inert in a free-fluid cell ({off} vs {on})"
    )


def test_armed_shrinks_a_porous_cell_by_exactly_eps():
    """solid = 0.6 => eps = 0.4, and the capacity must fall by that factor."""
    off = _arm(0.6, (3, 3), "off")["cap"]
    on = _arm(0.6, (3, 3), "on")["cap"]
    assert on == pytest.approx(off * 0.4, rel=1e-5), (
        f"expected exactly eps = 0.4 of the archived capacity: "
        f"{off} -> {on} (ratio {on / off:.5f})"
    )


# ── 4. liveness ──────────────────────────────────────────────────────────

def test_armed_moves_the_real_scalar_source():
    """An armed run must change TF's source accumulator through the real kernel.

    Fresh compilation per arm for the reason stated above: the flag is read under
    `ti.static`, so flipping it on a compiled solver leaves the kernel identical
    and this leg would read zero no matter how well wired the code is.
    """
    off = _arm(0.6, (3, 3), "off")
    on = _arm(0.6, (3, 3), "on")
    # 0 == 0 would satisfy "changed" vacuously, so require the kernel to have
    # produced something in the first place.
    assert off["maxabs"] > 0.0, (
        f"the macro kernel produced no gas-side source at all "
        f"(max|TF_dS| = {off['maxabs']:.6g}); the fixture is not reaching the "
        f"exchange, so an armed/off comparison here would be vacuous"
    )
    assert on["maxabs"] != off["maxabs"], (
        f"arming the switch changed nothing on the gas side "
        f"(off {off['maxabs']:.6g}, on {on['maxabs']:.6g}), so the four sites "
        f"are not wired to the shared capacity"
    )
