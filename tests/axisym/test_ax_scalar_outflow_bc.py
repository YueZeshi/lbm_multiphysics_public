"""Open species outlet BC: the transparent rebuild, measured on a resting box.

Benchmark report #17/#18: the historical full-column u=0 replay at zeroGradient
species outlets zeroed the net export — the face NET sampler claimed tar was
leaving while the same array's domain integral grew (a ~1e3 contradiction).  The
standard path keeps the streamed outgoing populations and rebuilds only the
incoming q4 slot from the face state.

2026-11-15: this file used to arbitrate ``scalarOutflowIncomingOnly`` against that
replay.  Both lanes are gone — the closure is unconditional and keys off the
species BC being zeroGradient on a directed-open flow face — so the legs below
state the surviving contract without an arm.

Acceptance legs:

1. uniform field: the rebuild restores the isotropic state exactly (1e-5),
   because at rest the rebuilt q4 equals the r*w*S it would have streamed in, so
   the net face flux is exactly zero and the inventory cannot move;
2. no flow, sourced band: the outlet column is neither a sink nor a source
   (±30 % of the injection rate).  The axis-outlet corner exclusion bug used to
   drift −6e-2 anchored at (0, nz-1) and leaked ~5 %/100 steps;
3. (retired) the replay lane's "sinks without flow" leg — the lane no longer
   exists, and re-running it would just re-measure the defect.

Injection goes through g_comp (the transported state): with chemistry on,
sp_S is recovered from g_comp every step, so host-side S bumps would be erased.
"""

import pytest

pytest.importorskip("taichi")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402


def _box(nz=24, nr=9):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isChemical=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.outlet]
    s.set_rho_BC_value(3, 1.0)
    s.visco = 0.03
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    # one transported species with finite diffusivity; open outlet face.
    # Nothing is armed: face + zeroGradient IS the closure.
    s.set_specie("tar", False, 1.0)
    s.set_specie_diff("tar", 0.1)          # D_lu = 0.1 (dx = dt = 1)
    s.set_specie_BC("tar", 3, BC.zeroGradient)
    # zmin must be an explicit no-flux face matching the flow wall.  The
    # species BC default is BC.periodic; under the pre-§17.4 wrap bug the
    # outlet's outgoing populations silently recirculated through it, which
    # is what this fixture's uniform-field exactness used to ride on.
    s.set_specie_BC("tar", 2, BC.zeroGradient)
    s.sp_S[0].fill(0.0)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _rw(s):
    """(nr,1) r_field and (5,) w5 as float64 arrays."""
    r = s.r_field.to_numpy().astype(np.float64)[:int(s.nr)].reshape(-1, 1)
    w = s.w5.to_numpy().astype(np.float64)
    return r, w


def _g_total(s):
    """r-weighted species inventory = Σ_cells r·S (from g_comp)."""
    tot = 0.0
    for q in range(5):
        tot += float(s.sp_g_comp[0][q].to_numpy().astype(np.float64).sum())
    return tot


def _g_add(s, patch):
    """Add patch (nr,nz) to S in every slot: g[q] += r·w5[q]·patch."""
    r, w = _rw(s)
    base = r * patch
    for q in range(5):
        arr = s.sp_g_comp[0][q].to_numpy()
        arr += base * w[q]
        s.sp_g_comp[0][q].from_numpy(arr)


def test_uniform_field_preserved_exactly():
    """At rest the rebuilt q4 equals what the column would have received from
    outside, so the face flux is exactly zero and a uniform field is a fixed
    point.  If this drifts, the rebuild is injecting or erasing at the face.

    The host-side poke must write BOTH books: ``sp_S`` as well as ``g_comp``.
    The closure reads the boundary cell's own ``sp_S``, and the step order is
    macro recovery (writes sp_S from g) -> apply_scalar_BC -> sync (rebuilds g
    from sp_S).  A poke that only touches g is corrected by that recovery, but
    only AFTER the first sync has already rebuilt q4 from the STALE (zero) sp_S
    -- measured: 2.6e-3 of a 0.5 field destroyed in one step, then frozen by the
    fixed point.  That is a fixture artefact, not a solver defect.
    """
    s = _box()
    s.step()  # consume the tLattice==0 seeding pass
    r, w = _rw(s)
    for q in range(5):
        s.sp_g_comp[0][q].from_numpy((r * w[q] * 0.5) * np.ones((1, int(s.nz))))
    s.sp_S[0].fill(0.5)
    m0 = _g_total(s)
    for _ in range(50):
        s.step()
    sp = s.sp_S[0].to_numpy()
    rel = float(np.abs(sp - 0.5).max())
    assert rel < 1e-5, f"uniform field drifted by {rel:.3e} (rebuild not exact)"
    assert abs(_g_total(s) / m0 - 1.0) < 1e-5


def test_open_outlet_is_not_a_sink():
    """No flow, sourced band: the inventory must grow at ~the injection rate.

    The advective-export contract (does the face actually deliver phi*u_z) is
    arbitrated by the flow-driven cleangas leg (report §21-R.b) and by
    ``test_ax_scalar_open_outflow.py``; this fixture only says the resting face
    neither sinks nor sources.
    """
    s = _box()
    nz = int(s.nz)
    patch = np.zeros((int(s.nr), nz))
    patch[:, nz - 6:nz - 1] = 1e-3
    m_hist = [_g_total(s)]
    for _ in range(600):
        _g_add(s, patch)
        s.step()
        m_hist.append(_g_total(s))
    r, _ = _rw(s)
    injected = float((r * patch).sum())   # r-weighted per-step injection, S-units
    growth = (m_hist[-1] - m_hist[-200]) / 200.0
    assert 0.7 * injected < growth < 1.3 * injected, (
        f"inventory grew {growth:.3e}/step vs injection {injected:.3e}/step — "
        "the open outlet is sinking or sourcing mass at the column"
    )
