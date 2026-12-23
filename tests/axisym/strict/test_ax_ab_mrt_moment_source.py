"""AB-MRT exact moment-source gate (derivation §7 gate #1).

The non-porous strict MRT branch projects the population source,
Phi = M @ S, with S_k = 3((e_kr-u_r)A_r + (e_kz-u_z)A_z) * geq_k — the
Guo2009 Eq.(9) source.  Symbolic simplification (sympy) of
the 9-mode content proves the projection IS the exact NS-order moment
source (derivation doc ax_ab_mrt_moment_source_derivation_
§4.2, sympy-corrected): the closed forms are u-dependent polynomials
RICHER than Rong Eq.(24)'s eps=1 specialization — the earlier "simple
table" (6 r rho uF / +-r rho A twins) was falsified by this very gate.

This test pins the exact content with a sympy-generated golden table
(embedded — no runtime sympy dependency) against an independent numpy
finite-sum evaluation, in float64.  Pure numpy: no JIT.

History: the first version of this gate  falsified the
hand-derived table it was written for — kept as the demonstration that
population-source projection must not be replaced by hand-simplified
moment tables without passing this gate.
"""
import numpy as np
import pytest

_M = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [-4, -1, -1, -1, -1, 2, 2, 2, 2],
    [4, -2, -2, -2, -2, 1, 1, 1, 1],
    [0, 1, 0, -1, 0, 1, -1, -1, 1],
    [0, -2, 0, 2, 0, 1, -1, -1, 1],
    [0, 0, 1, 0, -1, 1, 1, -1, -1],
    [0, 0, -2, 0, 2, 1, 1, -1, -1],
    [0, 1, -1, 1, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, -1, 1, -1],
], dtype=np.float64)

_E = np.array([
    [0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
    [1, 1], [-1, 1], [-1, -1], [1, -1],
], dtype=np.float64)

_W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36], dtype=np.float64)

# (u_r, u_z, a_r, a_z, r_lu, tau, golden[9]) — golden = sympy simplify(M @ S)
_GOLDEN = [
    (0.0, 0.0, 0.0001, 0.0, 5.0, 0.57,
     [0.0, 0.0, 0.0, 0.00033383333333333333, -0.00033383333333333333, 0.0, 0.0, 0.0, 0.0]),
    (0.03, 0.11, 0.0001, -2e-05, 5.0, 0.57,
     [0.0, 5.809815480000001e-05, -5.809815480000001e-05, 0.0003295533333333333,
      -0.0003175925273333333, -1.0000000000000001e-07, 6.624885999999999e-06,
      2.0127020159999997e-05, 3.6150098226666666e-05]),
    (0.05, 0.2, 0.0, 0.001, 0.5, 0.75,
     [0.0, 0.0007078050000000002, -0.0007078050000000002, 0.0024999999999999996,
      -0.0021996999999999997, 5e-06, 0.00014503750000000002,
      0.00026217499999999996, 0.0004964699999999999]),
    (-0.08, 0.15, 0.0005, 0.0005, 1.5, 1.25,
     [0.0, -0.0006044486730555556, 0.0006044486730555556, 0.0013210185185185185,
      -0.0012320297685185185, 2.5e-06, -9.756533333333333e-05,
      -0.0002171992660185185, 0.00019416174444444444]),
    (0.12, -0.07, -0.0003, 0.0008, 12.0, 1.0,
     [0.0, 9.1511752e-05, -9.1511752e-05, 0.0001332222222222222,
      -0.0001314654555555555, 4.000000000000001e-06, -1.0541600000000001e-05,
      3.2085693333333334e-05, -8.449747555555556e-06]),
]


def _finite_sum(u_r, u_z, a_r, a_z, r_lu, tau):
    r, rho = 5e-3, 1.0
    u = np.array([u_r, u_z])
    sf = tau + 0.5
    A_r = a_r + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u_r / r_lu)
    A_z = a_z
    xi_u = _E @ u
    uu = u @ u
    geq = r * rho * _W * (1.0 + 3.0 * xi_u + 4.5 * xi_u**2 - 1.5 * uu)
    K = 3.0 * ((_E - u[None, :]) * np.array([A_r, A_z])[None, :]).sum(axis=1)
    return _M @ (K * geq)


@pytest.mark.parametrize("u_r,u_z,a_r,a_z,r_lu,tau,golden", _GOLDEN)
def test_projection_matches_sympy_golden(u_r, u_z, a_r, a_z, r_lu, tau, golden):
    phi_sum = _finite_sum(u_r, u_z, a_r, a_z, r_lu, tau)
    assert np.allclose(phi_sum, np.array(golden), rtol=1e-12, atol=1e-15), (
        f"projection {phi_sum} != sympy closed form {golden}")


@pytest.mark.parametrize("u_r,u_z,a_r,a_z,r_lu,tau,golden", _GOLDEN)
def test_structural_identities(u_r, u_z, a_r, a_z, r_lu, tau, golden):
    assert golden[0] == 0.0, "mass channel must be exactly neutral"
    assert golden[2] == -golden[1], "e/eps channels are exact twins"
    # NOTE (derivation §4.2 correction): phi_4/phi_6 are NOT ± twins of
    # phi_3/phi_5 in general — they carry u_z^2/u_r*u_z drive-work and
    # geometric cross terms.  Guarded here against regression to the
    # simple (wrong) table:
    if u_r != 0.0 or u_z != 0.0:
        assert not (golden[4] == -golden[3] and golden[6] == -golden[5]), (
            "stress/q channels degenerated to twin form — algebra regression")
