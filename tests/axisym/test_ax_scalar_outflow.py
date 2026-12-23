"""Scalar outflow at non-periodic z faces (benchmark report §17.4).

Root cause fixed: ``_ab_scalar_stream`` decided the axial periodic
wrap with an assignment INSIDE ``if ti.static(...)``.  Taichi 1.7.4 does not
propagate Python-local assignments out of a static-if block, so the runtime
value stayed the pre-declared ``True`` — every zeroGradient/fixedValue species
z face wrapped periodically, outstreaming populations returned from the
opposite side, and the net outflow was identically 0 (report §17/§14.g:
in-domain gas = 100 % of solid loss).  The fix uses single expressions.

These tests pin the behaviour the old bug hid: a DRIVEN open (zeroGradient
species) outlet must actually carry scalar mass out, while a resting one must
not drain at all and a closed box must stay conserved.  Before the wrap fix all
three legs were indistinguishable (wrap conserves mass), which is why nothing
ever went red.

2026-11-15: the resting leg was inverted, not relaxed.  It used to demand a 25 %
loss in 30 steps from a NO-FLOW fixture and it got one -- from the full-column
u=0 re-seed throwing away the populations that had just streamed out.  A
resting zeroGradient face has neither advective nor diffusive flux, so the
closure (rebuild only the incoming slot) must conserve.  The driven leg below
is the one that has to show export, and it is xfailed on the registered strict
axis/inlet-corner NaN family (see its reason string).
"""
import numpy as np
import pytest

pytest.importorskip("taichi")

from LBM.util.flag import BC, BC_FLOW  # noqa: E402

pytestmark = pytest.mark.slow

_NR, _NZ = 8, 20


def _build(inlet_bc, blob_slice, diff=0.02, outlet_bc=BC_FLOW.outlet_pressure):
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver

    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
                         isChemical=True)
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("A", False, 100.0)
    s.set_specie_diff("A", diff)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, inlet_bc, outlet_bc]
    s.set_BCs(s.bc)
    if inlet_bc == BC_FLOW.inlet_flow:
        s.bc_v[2] = (0.0, 0.04, 0.0)
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("A", 0.0)
    blob = np.zeros((s.nr, s.nz), dtype=np.float32)
    blob[:, blob_slice] = 1.0
    s.init_specie("A", blob)
    s.init_simulation()
    return s


def _species_total(s):
    k = s._nonfix_sp_idx[[i for i, sp in enumerate(s.species_objs)
                          if not sp.FIX and sp.name == "A"][0]]
    return sum(float(s.sp_g_comp[k][q].to_numpy().sum()) for q in range(5))


def test_resting_zero_gradient_outlet_does_not_drain_a_blob():
    """No flow, blob against a zeroGradient outlet: mass must NOT leave.

    ⚠ This leg used to assert the OPPOSITE (m/m0 < 0.75 in 30 steps) and passed.
    That assertion was not measuring drainage -- it was registering the replay
    defect: the full-column u=0 re-seed at the outlet threw away the populations
    that had just streamed out of the column (the ones carrying the blob's
    gradient) and rebuilt all five slots from a depleted phi, so a resting
    scalar "left" through a boundary it cannot physically cross.

    Physically, `zeroGradient` means no diffusive flux and u = 0 means no
    advective flux, so the correct expectation is conservation: the transparent
    closure rebuilds only the incoming slot from the cell's own state, which
    makes the resting face a no-flux fixed point (measured 0.9968 after 30
    steps; the residual is the first-step re-isotropisation of the blob's
    footprint).  Advective export is covered by
    `test_ax_scalar_open_outflow.py` (flow-driven, measured flush) and -- at
    production resolution -- by `tests/axisym/strict/test_guo2009_directed_z_bc.py`.
    """
    s = _build(BC_FLOW.wall, slice(_NZ - 3, _NZ))
    m0 = _species_total(s)
    for _ in range(30):
        s.step()
    m1 = _species_total(s)
    assert m1 > 0.98 * m0, (
        f"a resting zeroGradient outlet drained the blob: m/m0 = {m1 / m0:.4f} "
        "after 30 steps -- that is the replay defect (it destroys the streamed "
        "outgoing populations), not drainage"
    )
    assert m1 <= m0 * (1.0 + 1e-6), (
        f"the closure is SOURCING mass at a resting face: m/m0 = {m1 / m0:.6f}"
    )


def test_closed_box_species_stays_conserved():
    """The conservation property must survive the wrap fix: with all-solid
    walls (BC.wall, never periodic) a closed box keeps its mass."""
    s = _build(BC_FLOW.wall, slice(0, _NZ),
               outlet_bc=BC_FLOW.wall)
    m0 = _species_total(s)
    for _ in range(40):
        s.step()
    m1 = _species_total(s)
    assert abs(m1 / m0 - 1.0) < 2e-3, f"closed box leaked: m/m0 = {m1 / m0:.4f}"


@pytest.mark.xfail(reason="strict-default drift: this fixture was calibrated on the "
                   "legacy flow format (develop's constructor default), whose numerical "
                   "damping kept the nr=8 driven duct alive.  Under the strict default "
                   "(this branch) the ZH inlet-wall corner + omega~1.79 high-tau tiny "
                   "fixture diverges to NaN at t~400 — the registered strict robustness "
                   "boundary (AGENTS: strict 轴线/入口角 NaN 家族, park_micro_tga "
                   "DIVERGED@500); a clean-tree A/B reproduces the same NaN on the "
                   "pre-merge HEAD, so this is pre-existing, not merge damage.  "
                   "Strict advective export is covered at production resolution by "
                   "tests/axisym/strict/test_guo2009_directed_z_bc.py and benchmark §21-R.b.",
                   strict=True)
def test_through_flow_carries_the_blob_out():
    """inlet_flow -> outlet_pressure: an advected blob must exit, not bounce.

    The bug showed a perfectly elastic round trip (centroid 33 -> 17 -> 29)
    with constant inventory; fixed, the inventory drains monotonically once
    the blob reaches the outlet."""
    s = _build(BC_FLOW.inlet_flow, slice(_NZ // 3, 2 * _NZ // 3))
    m0 = _species_total(s)
    for _ in range(400):
        s.step()
    m_early = _species_total(s)
    for _ in range(400):
        s.step()
    m_late = _species_total(s)
    assert m_early < 0.98 * m0, (
        f"blob did not start leaving by t=400: m/m0 = {m_early / m0:.4f}")
    assert m_late < m_early, (
        f"outflow not sustained: m/m0 {m_early / m0:.4f} -> {m_late / m0:.4f}")


# ── §17.3 → 2026-11-15: incoming_only 已退役，只剩透明闭合；本段保留 ──
# 「闭合在封闭流面上不得生效」这条守恒性质（见 `_Z_FACE_DIRECTED` 判据）。

def _build_uniform(inlet_bc):
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver

    ti.init(arch=ti.cpu, offline_cache=False)
    s = LBM2DAxialSolver(Lx=float(_NR), Ly=float(_NZ), nz=_NZ, dx=1.0, dt=1.0,
                         isChemical=True)
    s.eos = 0
    s.set_viscosity(0.02)
    s.set_specie("A", False, 100.0)
    s.set_specie_diff("A", 0.02)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, inlet_bc, BC_FLOW.outlet_pressure]
    s.set_BCs(s.bc)
    for face in range(4):
        s.set_species_BC(face, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill((0.0, 0.0, 0.0))
    s.init_specie("A", 1.0)
    s.init_simulation()
    return s


def test_a_closed_flow_face_keeps_a_uniform_field_exact():
    """Conservation property: a species face whose FLOW face is a wall must not
    be treated as open — there is no outside to feed q4 back, so the box stays
    conserved exactly.

    This pins the flow-face half of the predicate (``_Z_FACE_DIRECTED``): the
    closure is keyed on the flow BC, and a sealed face has no missing population
    to rebuild.  Until 2026-11-15 it pinned "arming the flag must not touch
    sealed faces"; the flag is gone, the gate is the same.
    """
    s = _build_uniform(BC_FLOW.wall)
    s.bc[3] = BC_FLOW.wall  # closed flow outlet; species BC stays zeroGradient
    s.init_simulation()
    m0 = _species_total(s)
    for _ in range(40):
        s.step()
    m1 = _species_total(s)
    assert abs(m1 / m0 - 1.0) < 2e-3, (
        f"closed uniform field drifted: m/m0 = {m1 / m0:.4f}")


