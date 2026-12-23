"""LBM3D: Trange is a linear map, not a floor/ceiling .

The 3D macro recovery used to rectify the recovered state field::

    TS.S[i] = ti.min(ti.max(0.0, sum_q G_comp[q]), 1.0)      # 12 sites

while LBM2D  and LBM_ax  had already retired that
clamp.  With a clamp ``Trange`` is *both* an affine map and a hard
floor/ceiling for the whole time line: a case that leaves the band is not
running at those temperatures, it is silently pinned at the rail.  Measured
cost on the 2D side: 43 % of an injected heat sink vanished, a cold lobe
pinned at the floor and decayed at 64 % of the analytic rate.

Retiring it was blocked on 3D by a defect *outside* the clamp: the solid
volumetric sources were gated on ``solid > 0`` only, so a geometry-smoothing
denormal (``solid = 1.66e-29``) passed the gate and the source was then
divided by ``cp * rhos`` with ``rhos ~ 1e-26`` -> ``TS.dS = 6678`` -> T^4
overflow -> NaN (````).
Both are fixed here; this gate pins the *first* half and the accompanying
AST gate (``test_scalar_zeroth_moment_is_never_rectified``) pins the
"no format may re-introduce the clamp" half across all three formats.

Legs (each fails on a clamped build):
  L1  the state field equals the distribution's zeroth moment, cell for cell
      (the pair the clamp used to split);
  L2  a temperature BELOW the band floor is representable and S goes negative
      instead of pinning at 0;
  L3  a temperature ABOVE the band ceiling is representable and S exceeds 1
      instead of freezing there (the leg that cannot survive the upper rail:
      an exothermic overshoot above the declared band is physical);
  L4  the common in-band case is untouched -- a no-op leg;
  L5  the same two properties under AA and SLBM streaming, which carried
      their own clamps (``_aa_tf_point`` / ``_aa_ts_point`` /
      ``_slbm_macro_temperature`` / ``_slbm_macro_ts_solid``).
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.scalar

N = 8
BAND_LO, BAND_HI = 300.0, 400.0     # deliberately narrow: the seeds below sit outside
_T_REF, _T_SCALE = BAND_LO, BAND_HI - BAND_LO


def _make(name: str, streaming=STREAMING_MODEL.AB) -> LBM3DSolver:
    """Half-solid domain so TS really conducts (pure-fluid TS is recovered
    but not transported, which would make the legs weaker than they look)."""
    s = LBM3DSolver(
        float(N), 4.0, float(N), 1.0, 1.0, name,
        isThermal=True, isChemical=False,
        streaming_model=streaming,
        collision_model=COLLISION_MODEL.BGK,
    )
    # Trange is a compile-time constant: set it BEFORE init_kernel / first step.
    s.set_fluid_Trange([BAND_LO, BAND_HI])
    s.set_solid_Trange([BAND_LO, BAND_HI])
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_thermal_diff(0.01)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    solid = np.zeros((N, 4, N), dtype=np.float32)
    solid[:, :, :4] = 1.0                       # z < 4 solid, z >= 4 fluid
    s.solid.from_numpy(solid)
    s.rhos.fill(400.0)
    return s


def _S_of(field, T_kelvin: float) -> float:
    """Affine map done in plain Python (``normalized_value`` is a @ti.func)."""
    return (T_kelvin - float(field.v_ref)) / float(field.v_scale)


def _seed_and_run(s: LBM3DSolver, T_kelvin: float, steps: int):
    """Seed the whole domain at ``T_kelvin`` (OUTSIDE [300,400] on purpose)."""
    s.TF.S.fill(_S_of(s.TF, T_kelvin))
    s.TS.S.fill(_S_of(s.TS, T_kelvin))
    s.init_kernel()
    for _ in range(steps):
        s.step()
    return s.TS.S.to_numpy().astype(np.float64)


@pytest.fixture(scope="module")
def solver():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    return _make("trange3d_ab")


def test_L1_state_field_equals_distribution_zeroth_moment(solver):
    """S and sum_q g_comp are ONE quantity (the clamp used to split them)."""
    g_sum = sum(
        solver.TS.g_comp[q].to_numpy().astype(np.float64) for q in range(7)
    )
    S = solver.TS.S.to_numpy().astype(np.float64)
    scale = max(float(np.abs(g_sum).max()), 1e-12)
    assert np.max(np.abs(g_sum - S)) / scale < 1e-5, (
        "the macro recovery still rectifies the state field away from the "
        "D3Q7 distribution"
    )


def test_L2_below_floor_is_representable(solver):
    """200 K is 100 K below the band floor; S must go negative, not pin at 0."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange3d_below")
    S = _seed_and_run(s, 200.0, 3)
    assert np.all(np.isfinite(S))
    assert S.min() < -1e-3, (
        f"S never left the floor (min={S.min():.6g}); the macro recovery is "
        "still clamping -- Trange is supposed to be a linear map"
    )


def test_L3_above_ceiling_is_representable(solver):
    """500 K is 100 K above the band ceiling; S must exceed 1, not freeze there."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange3d_above")
    S = _seed_and_run(s, 500.0, 3)
    assert np.all(np.isfinite(S))
    assert S.max() > 1.0 + 1e-3, (
        f"S never left the ceiling (max={S.max():.6g}); the macro recovery is "
        "still clamping -- an exothermic overshoot above the band is physical"
    )


def test_L4_in_band_case_is_unchanged(solver):
    """The common case (in band) must be untouched -- this is a no-op leg."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make("trange3d_in_band")
    S = _seed_and_run(s, 350.0, 3)
    assert np.all(np.isfinite(S))
    assert 0.4 < S.mean() < 0.6, S.mean()


@pytest.mark.parametrize(
    "streaming", [STREAMING_MODEL.AA, STREAMING_MODEL.SLBM],
    ids=["aa", "slbm"],
)
def test_L5_other_streaming_modes_are_unclamped(streaming):
    """AA and SLBM carried their own clamps; they must be gone too."""
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make(f"trange3d_{streaming.name.lower()}", streaming)
    hot = _seed_and_run(s, 500.0, 6)
    assert np.all(np.isfinite(hot)), "AA/SLBM thermal path went non-finite"
    assert hot.max() > 1.0 + 1e-3, (
        f"{streaming.name}: S never left the ceiling (max={hot.max():.6g})"
    )
    s2 = _make(f"trange3d_{streaming.name.lower()}_cold", streaming)
    cold = _seed_and_run(s2, 200.0, 6)
    assert np.all(np.isfinite(cold)), "AA/SLBM thermal path went non-finite"
    assert cold.min() < -1e-3, (
        f"{streaming.name}: S never left the floor (min={cold.min():.6g})"
    )


# ═══════════════════════════════════════════════════════════════════
# Zero-JIT companion gate: no format may re-introduce the [0,1] rail on a
# scalar zeroth moment.  Behavioural legs above cannot see a clamp that is
# only compiled into a mode/configuration nobody exercises.
# ═══════════════════════════════════════════════════════════════════

_SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
_FORMATS = ("LBM2D", "LBM3D", "LBM_ax")


def _clamped_zeroth_moment_sites() -> list[tuple[str, int]]:
    """AST scan for ``ti.min(ti.max(0.0, X), 1.0)`` (and its 1.0/0.0 mirror).

    These two shapes are exactly the retired temperature rail.  Other clamps
    legitimately exist (reaction-rate scarcity scaling, the FIX-species
    inventory cap `max(rho, RHO_INVENTORY_FLOOR)` -- named in
    `util/constant.py` and gated by
    `tests/core/test_species_inventory_cap_single_source.py` since,
    the 100-cu legacy concentration stabilisation), so the gate is scoped to
    this idiom rather than to "any min/max on an S field".
    """
    hits: list[tuple[str, int]] = []
    for fmt in _FORMATS:
        for path in sorted((_SRC / fmt).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and len(node.args) == 2):
                    continue
                outer, inner = node.func, node.args[0]
                if not (isinstance(outer, ast.Attribute) and outer.attr == "min"):
                    continue
                if not (isinstance(inner, ast.Call) and len(inner.args) == 2):
                    continue
                if not (isinstance(inner.func, ast.Attribute) and inner.func.attr == "max"):
                    continue
                # The two rails live on DIFFERENT levels of the nested call:
                # the lower bound inside min's first argument (the max call),
                # the upper bound in min's second argument.
                cand = (inner.args[0], node.args[1])
                rails = [
                    v.value
                    for v in cand
                    if isinstance(v, ast.Constant) and isinstance(v.value, float)
                ]
                if sorted(rails) == [0.0, 1.0]:
                    hits.append((f"{fmt}/{path.name}", node.lineno))
    return hits


def test_scalar_zeroth_moment_is_never_rectified():
    """No 2D/3D/ax module may clamp a scalar zeroth moment to [0, 1]."""
    hits = _clamped_zeroth_moment_sites()
    assert not hits, (
        "the retired Trange rail is back: "
        + ", ".join(f"{f}:{ln}" for f, ln in hits)
    )


def test_rail_scanner_has_teeth():
    """Self-check: the scanner must recognise BOTH rail orientations.

    Teeth lesson : the first version of this gate read the rails
    off ``min``'s own two arguments, where only one of them is a literal, so
    it reported green against a tree carrying four planted clamps.  A gate
    that cannot fail is worse than no gate -- hence this leg, and hence the
    planted-clamp run that caught it.
    """
    for src in (
        "import taichi as ti\n"
        "def f(x):\n"
        "    return ti.min(ti.max(0.0, x), 1.0)\n",
        "import taichi as ti\n"
        "def f(x):\n"
        "    return ti.min(ti.max(1.0, x), 0.0)\n",
    ):
        planted = ast.parse(src)
        found = any(
            isinstance(n, ast.Call)
            and len(n.args) == 2
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "min"
            and isinstance(n.args[0], ast.Call)
            and len(n.args[0].args) == 2
            and isinstance(n.args[0].func, ast.Attribute)
            and n.args[0].func.attr == "max"
            and sorted(
                v.value
                for v in (n.args[0].args[0], n.args[1])
                if isinstance(v, ast.Constant) and isinstance(v.value, float)
            )
            == [0.0, 1.0]
            for n in ast.walk(planted)
        )
        assert found, f"the AST rail scanner misses: {src!r}"


def test_rail_scanner_does_not_fire_on_the_rate_limiter():
    """Negative leg: the gate must stay narrow, not become "any min/max".

    ``LBM_ax/_evolution.py:349`` clamps a *reaction progress ratio* to [0, 1]
    (scarcity scaling).  It is written ``ti.min(ti.max(<expr>, 0.0), 1.0)`` --
    the rail literals sit on different argument slots than in the retired
    temperature rail, and the quantity being clamped is not a scalar zeroth
    moment.  A scanner that matched it would make this gate a nuisance and
    get switched off; a scanner that is too loose is worse than none.
    """
    src = (
        "import taichi as ti\n"
        "def f(s, s0):\n"
        "    X = ti.min(ti.max(1.0 - s / ti.max(s0, 1e-12), 0.0), 1.0)\n"
        "    return X\n"
    )
    planted = ast.parse(src)
    fired = any(
        isinstance(n, ast.Call)
        and len(n.args) == 2
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "min"
        and isinstance(n.args[0], ast.Call)
        and len(n.args[0].args) == 2
        and isinstance(n.args[0].func, ast.Attribute)
        and n.args[0].func.attr == "max"
        and sorted(
            v.value
            for v in (n.args[0].args[0], n.args[1])
            if isinstance(v, ast.Constant) and isinstance(v.value, float)
        )
        == [0.0, 1.0]
        for n in ast.walk(planted)
    )
    assert not fired, (
        "the rail scanner now also matches the ax reaction-rate limiter "
        "(LBM_ax/_evolution.py:349) -- it has become too loose to be trusted"
    )
