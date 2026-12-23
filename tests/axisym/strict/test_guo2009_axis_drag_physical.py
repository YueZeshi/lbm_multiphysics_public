"""Regression: axis-row physical drag (research hook, default OFF).

The porous drag acts on |u|; at the axis row the discrete velocity is
seed-polarized (raw radial moment ~ -0.2 balancing the momentum
reconstruction's 1/(6 r_lu) seed, while physical ur(0) = 0), inflating
the drag by ~beta*0.2.  ``set_axis_drag_physical`` computes the i=0 row's
drag from the axial component only.

Measured (dc-channel, eps=0.75, nu=0.2, a=2e-5, 8000 steps, wall
projection ON for dc>0): rho_ax 0.7863 -> 0.8236 (dc=1.0) and
0.9359 -> 0.9471 (dc=0.3) — about half the axis-vs-first-ring gap;
dc=0 bit-identical (1.0000, uz 4.811e-3 unchanged); every state an
exact fixed point (one-step dH0 = 0); sumH conserved to ~1e-6.
The remaining deficit is the geometric source term's ur dependence
((1/3)/r_lu * (1 - 2*tau*ur/r_lu)) — the full axis-row seed closure
(radial-momentum steady state) is still open,
 section 7.: the fixture pins ``set_drag_exact_integrator(False)`` for every
leg.  ``axisDragPhysical`` has no exact-integrator leg (mutually exclusive by
ValueError), so the archived floors below are only reachable on the algebraic
map.  The integrator was promoted to the production default on that date and
**reverted the same day** (pre-registered gate G2 red -- see
 §11),
which makes this pin redundant today; keep it anyway: it is what makes these
floors independent of whichever direction the default sits in, and dropping it
would turn the pin into a silent dependency on the default.
"""
import pytest

pytest.importorskip("taichi")

import numpy as np  # noqa: E402
import taichi as ti  # noqa: E402

from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

pytestmark = pytest.mark.slow

_EPS, _NU, _A = 0.75, 0.2, 2e-5


def _channel(dc, drag_physical):
    s = LBM2DAxialSolver(Lx=float(15), Ly=float(16), nz=16, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = _NU
    s.ext_f[None] = ti.Vector([0.0, _A, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.solid.fill(1.0 - _EPS)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    # 本模块整支显式钉在**代数隐式解**上（当前缺省也是它，但钉位使本模块对
    # 「将来把时间积分腿翻默认」免疫）：`axisDragPhysical` 与
    # `darcyExactIntegrator` 互斥（它是 derived 形式 `dragSeedCompensation` 的
    # f=1 前身，没有精确积分腿 ⇒ 同开 setter 级 ValueError），且下面三条
    # floor/比值全部在代数映射 A_pade(β) 上测得。
    # 精确指数腿上的等价验收 = `dragSeedCompensation ⊕ expint`（见
    # test_guo2009_porous_darcy_range 的 P6/P7 腿 + 组合接受腿）。
    s.set_drag_exact_integrator(False)
    if dc > 0.0:
        s.set_wall_mass_projection(True)
    if drag_physical:
        s.set_axis_drag_physical(True)
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    return s


def _rho_radial(s):
    G = s.G_comp.to_numpy()
    r = np.arange(G.shape[0]) + 0.5
    return G.sum(axis=2) / r[:, None]


def test_axis_drag_physical_lifts_dc1_axis_density():
    """dc=1.0, projection ON: the hook closes ~half the axis-local gap."""
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(1.0, drag_physical=True)
    for _ in range(4000):
        s.step()
    rho = _rho_radial(s)
    rho_ax = float(rho[0].mean())
    rho_1 = float(rho[1].mean())
    # Baseline without the hook: 0.7863 / 0.8613 (gap 0.075); with the
    # hook the axis must recover at least half that gap.
    assert rho_ax > 0.81, f"axis density {rho_ax:.4f} below the hooked floor"
    assert rho_ax / rho_1 > 0.94, (
        f"axis/first-ring {rho_ax:.4f}/{rho_1:.4f} — expected ~0.956"
    )


def test_axis_drag_physical_conserves_dc1_sumH():
    ti.init(arch=ti.cpu, offline_cache=True)
    s = _channel(1.0, drag_physical=True)
    base = None
    for k in range(1, 2001):
        s.step()
        if k == 1:
            base = float(s.G_comp.to_numpy().sum())
    drift = float(s.G_comp.to_numpy().sum()) / base - 1.0
    assert abs(drift) < 1.0e-4, f"H drift {drift:+.3e} over 2000 steps"


def test_axis_drag_physical_dc0_rest_unchanged():
    """dc=0 rest is unchanged by the hook.

    OFF vs ON compile DIFFERENT kernel binaries and the known LLVM
    fp-contraction shift (CONTRIBUTING.md, wall-pair MEM lesson) moves results
    by ~1 ulp of f32 (observed max 2.4e-7 on rho after 500 steps), so the
    gate is a tight A/B tolerance, not exact bit equality.  The hook's
    real effect at dc>0 is ~5e-2 — five orders above this gate.
    """
    ti.init(arch=ti.cpu, offline_cache=True)
    s_off = _channel(0.0, drag_physical=False)
    s_on = _channel(0.0, drag_physical=True)
    for _ in range(500):
        s_off.step()
        s_on.step()
    np.testing.assert_allclose(s_on.rho.to_numpy(), s_off.rho.to_numpy(),
                               rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(s_on.v_raw.to_numpy(), s_off.v_raw.to_numpy(),
                               rtol=0, atol=1.0e-6)
    rho = s_on.rho.to_numpy()
    assert abs(rho.mean() - 1.0) < 1.0e-4
    assert abs(rho[0, s_on.nz // 2] - 1.0) < 1.0e-3
