"""Contract of the shared porous-transport guards in LBM.common._porous_transport.

LBM2D and LBM3D both route set_porous_transport_fields through these
helpers; the message text is what users see when q or eps is out of contract.
"""

import numpy as np
import pytest

from LBM.common._porous_transport import (
    require_porous_diffusion_basis,
    require_static_porous_flux,
    resolve_porous_transport_fields,
)


def _fields(shape=(4, 4), dims=2):
    solid = np.zeros(shape)
    active = solid < 1
    return shape, solid, active, dims


def test_defaults_are_unit_eps_and_zero_q():
    shape, solid, active, dims = _fields()
    eps, rho_g, q, R, u = resolve_porous_transport_fields(
        shape=shape, solid=solid, eps=None, rho_g=None, q=None, active=active,
        dims=dims, speed_bound=1.0 / 3.0, bound_text="1/3", boundary="D2Q5",
    )
    assert eps.shape == shape and q.shape == shape + (dims,)
    assert np.allclose(eps, 1.0) and np.allclose(rho_g, 1.0)
    assert np.allclose(u, 0.0) and np.allclose(R, 1.0)


def test_2d_rejects_nonzero_qz_and_names_the_format():
    shape, solid, active, _ = _fields()
    q = np.zeros(shape + (3,))
    q[0, 0, 2] = 1e-3
    with pytest.raises(ValueError, match="nonzero q_z is outside the D2Q5"):
        resolve_porous_transport_fields(
            shape=shape, solid=solid, eps=None, rho_g=None, q=q, active=active,
            dims=2, speed_bound=1.0 / 3.0, bound_text="1/3", boundary="D2Q5",
        )


def test_low_mach_bound_is_named_per_format():
    shape, solid, active, _ = _fields()
    q = np.zeros(shape + (2,))
    q[..., 0] = 0.4
    with pytest.raises(ValueError, match=r"u=q/eps exceeds the D2Q5 low-Mach bound \(<1/3\)"):
        resolve_porous_transport_fields(
            shape=shape, solid=solid, eps=None, rho_g=None, q=q, active=active,
            dims=2, speed_bound=1.0 / 3.0, bound_text="1/3", boundary="D2Q5",
        )
    q3 = np.zeros(shape + (3,))
    q3[..., 0] = 0.6
    with pytest.raises(ValueError, match=r"exceeds the D3Q7 low-Mach bound \(<1/2\)"):
        resolve_porous_transport_fields(
            shape=shape, solid=solid, eps=None, rho_g=None, q=q3, active=active,
            dims=3, speed_bound=0.5, bound_text="1/2", boundary="D3Q7",
        )


def test_active_cell_guards_exempt_solid_cells():
    shape, solid, active, _ = _fields()
    solid[0, 0] = 1.0
    active = solid < 1
    rho_g = np.ones(shape)
    rho_g[0, 0] = 0.0  # solid cell: zero inventory is allowed
    resolve_porous_transport_fields(
        shape=shape, solid=solid, eps=None, rho_g=rho_g, q=None, active=active,
        dims=2, speed_bound=1.0 / 3.0, bound_text="1/3", boundary="D2Q5",
    )
    rho_g[1, 1] = 0.0
    with pytest.raises(ValueError, match="rho_g must be finite and positive"):
        resolve_porous_transport_fields(
            shape=shape, solid=solid, eps=None, rho_g=rho_g, q=None, active=active,
            dims=2, speed_bound=1.0 / 3.0, bound_text="1/3", boundary="D2Q5",
        )


def test_static_flux_gate_sees_divergence_and_nyquist_modes():
    mass_flux = np.zeros((4, 4, 2))
    require_static_porous_flux(mass_flux, np.zeros((4, 4)), 0.0)
    with pytest.raises(ValueError, match=r"discrete div\(rho_g\*q\)=0"):
        require_static_porous_flux(mass_flux, np.full((4, 4), 1e-6), 0.0)
    with pytest.raises(ValueError, match=r"checkerboard \(Nyquist\) mode"):
        require_static_porous_flux(mass_flux, np.zeros((4, 4)), 0.95)


def test_diffusion_basis_is_checked_and_frozen():
    require_porous_diffusion_basis("pore")
    require_porous_diffusion_basis("bulk")
    with pytest.raises(ValueError, match="must explicitly be pore or bulk"):
        require_porous_diffusion_basis("mass_fraction")
    with pytest.raises(ValueError, match="compile-time static"):
        require_porous_diffusion_basis("bulk", ready=True, previous="pore")
