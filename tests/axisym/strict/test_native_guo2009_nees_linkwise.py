"""Tests for Eq. (48)-(50) link-wise NEES and convergence scaffolding."""

import numpy as np
from native_guo2009_axisym import _wall_neq_from_hats, equilibrium_local_g
from native_guo2009_nees import nees_ghost


def test_nees_ghost_uses_distinct_second_layer_density():
    common = dict(rho1=1.0, u1=np.zeros(2), u2=np.zeros(2), rho_w=1.0,
                  u_w=np.zeros(2), source=np.zeros(9), omega=0.8, delta=0.5,
                  r_wall=2.5, r1=1.5, r2=0.5)
    same = nees_ghost(np.zeros(9), np.zeros(9), **common, rho2=1.0)
    distinct = nees_ghost(np.zeros(9), np.zeros(9), **common, rho2=2.0)
    assert not np.allclose(same, distinct)


    r1, r2, rw = 2.5, 3.5, 4.5
    rho = 1.0
    u = np.zeros(2)
    e1 = equilibrium_local_g(rho, u, r1)
    e2 = equilibrium_local_g(rho, u, r2)
    a = np.linspace(0.01, 0.09, 9)
    b = np.linspace(0.02, 0.18, 9)
    got = _wall_neq_from_hats(e1 + r1*a, e2 + r2*b, rho, rho, u, u,
                               r1, r2, 0.5, 1.0/3.0, transport="f", rw=rw)
    np.testing.assert_allclose(got, rw * 0.5 * (a + b))



def test_collided_diagnostic_preserves_source_contribution():
    from native_guo2009_axisym import nees_wall_post_from_collided
    args = (np.zeros(9), np.zeros(9), 1.0, 1.0, np.zeros(2), np.zeros(2),
            1.0, np.zeros(2), 0.5, 2.5, 1.5, 3.5, 4.5)
    base = nees_wall_post_from_collided(*args, source=np.ones(9) * 1e-3)
    zero = nees_wall_post_from_collided(*args)
    np.testing.assert_allclose(base - zero, 1e-3)


    post1 = np.ones(9) * 0.1
    post2 = np.ones(9) * 0.2
    source = np.ones(9) * 1e-3
    got = nees_ghost(post1, post2, 1.0, np.zeros(2), np.zeros(2), 1.0,
                     np.zeros(2), source, 0.8, 0.5, r_wall=4.0, r1=2.5, r2=3.5)
    assert np.isfinite(got).all()
    assert got.shape == (9,)


def test_nees_link_fraction_endpoint_is_finite():
    source = np.zeros(9)
    for delta in (0.1, 0.75, 1.0):
        out = nees_ghost(np.ones(9), np.ones(9), 1.0, np.zeros(2),
                         np.zeros(2), 1.0, np.zeros(2), source, 0.8, delta,
                         r_wall=4.0, r1=2.5, r2=3.5)
        assert np.isfinite(out).all()
