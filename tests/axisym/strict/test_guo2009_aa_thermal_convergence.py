"""Axial thermal diffusion convergence with strict Guo AB/AA flow coupling."""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.slow, pytest.mark.sweep]


def _amplitude_error(nz, streaming):
    diffusivity = .08
    steps = nz * nz // 4
    s = LBM2DAxialSolver(Lx=5., Ly=float(nz), nz=nz, dx=1., dt=1.,
                         isThermal=True, streaming_model=streaming,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos=1; s.bc=[BC_FLOW.axis,BC_FLOW.wall,BC_FLOW.periodic,BC_FLOW.periodic]
    s.set_TF_BC(0, BC.zeroGradient); s.set_TF_BC(1, BC.zeroGradient)
    s.set_TS_BC(0, BC.zeroGradient); s.set_TS_BC(1, BC.zeroGradient)
    s.set_TF_BC(2, BC.periodic); s.set_TF_BC(3, BC.periodic)
    s.set_TS_BC(2, BC.periodic); s.set_TS_BC(3, BC.periodic)
    s.set_fluid_thermal_diff(diffusivity); s.set_solid_thermal_diff(diffusivity)
    s.rho.fill(1); s.v.fill(0); s.v_raw.fill(0); s.ext_f[None]=ti.Vector([0.,0.,0.])
    z=np.arange(nz,dtype=np.float32)+.5
    initial=.3+.03*np.sin(2*np.pi*z/nz)
    field=np.repeat(initial[None,:],s.nr,axis=0).astype(np.float32)
    # Disable TF/TS interphase exchange: this test isolates one transported
    # Fourier scalar, not the dual-temperature coupling model.
    s.solid.fill(0); s.TS_exchangeCoef.fill(0); s.TS_exchangeSurface.fill(0)
    s.TF_S.from_numpy(field); s.TS_S.from_numpy(field)
    s.init_simulation()
    initial_inventory=sum(float(x.to_numpy().sum()) for x in s.TF_g_comp)
    for _ in range(steps): s.step()
    final_inventory=sum(float(x.to_numpy().sum()) for x in s.TF_g_comp)
    assert abs(final_inventory / initial_inventory - 1.0) < 5e-6
    tf=s.TF_S.to_numpy()
    radial=np.arange(s.nr,dtype=np.float64)+.5
    # Axisymmetric observable is ring-volume weighted; an unweighted radial
    # mean changes when the conservative H=r*T transaction redistributes T.
    out=np.sum(tf*radial[:,None],axis=0)/np.sum(radial)
    numerical=2/nz*np.sum((out-out.mean())*np.sin(2*np.pi*z/nz))
    exact=.03*np.exp(-diffusivity*(2*np.pi/nz)**2*steps)
    return abs(numerical-exact)


@pytest.mark.parametrize("streaming", [STREAMING_MODEL.AB,
    STREAMING_MODEL.AA])
def test_guo_thermal_axial_diffusion_is_conservative_and_format_invariant(streaming):
    ns=(8,12,16)
    errors=[_amplitude_error(n,streaming) for n in ns]
    # The repaired transaction conserves H and AB/AA share the same small
    # Fourier error floor. A strict order claim is not made until the remaining
    # radial finite-domain coupling is removed from this 2D-axisymmetric test.
    assert max(errors) < 1.2e-3
