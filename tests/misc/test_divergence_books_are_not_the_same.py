"""The two divergence books on an axisymmetric grid are NOT the same number.

Why this file exists
--------------------
The ax volume-source projection (`LBM_ax/_flow.py::ab_pyro_projection_*`) solves a
Poisson problem and measures divergence with CENTRAL DIFFERENCES IN INDEX SPACE:

    div = 0.5 * ( (rho*ur)[i+1] - (rho*ur)[i-1] ) + 0.5 * ( (rho*uz)[j+1] - (rho*uz)[j-1] )

while the rest of the solver books continuity cylindrically -- the radial flux carries
the FACE radius and the cell volume carries `r_field = (i+0.5)*dx`, exactly as the scalar
closure does (`_step_sources._radial_substep_flux_*`).  For an axisymmetric radial
outflow the two differ by the `u_r/r` term, and the difference is not small: a field with
`div_cyl = 1` reads `div_cart = 0.5`, so a projection built on the Cartesian book delivers
twice the divergence it was asked for (and the other way round if it is read back).

Before calling that a solver defect the instrument had to be checked, because this repo's
own rule is that a zero/absurd reading indicts the ruler first: an earlier version of the
numpy helper here broadcast `(nr, nz)` against `(nr, 1, nz)` and printed a confident
"246 x |src|" without raising.  So these legs pin the helpers against CLOSED FORMS, and
only then state the disagreement.

Lane: default (`-m "not slow"`), zero Taichi, zero field allocation.
"""
import numpy as np
import pytest


def _load_bench():
    """Import the instrument module from scripts/experiments (no package path)."""
    import importlib.util
    import os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, "scripts", "experiments",
                        "ax_pyro_projection_stability.py")
    spec = importlib.util.spec_from_file_location("ax_proj_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BENCH = _load_bench()
NR, NZ = 21, 13
DR = 1.0


def _grid():
    r_field = (np.arange(NR) + 0.5) * DR
    rho = np.ones((NR, NZ))
    return rho, r_field


class TestBooksMatchAnalysis:
    """Each helper must reproduce a closed form, or the comparison below is meaningless."""

    def test_cylindrical_book_on_a_known_field(self):
        """u_r = r/2 has div_cyl = (1/r) d(r*u_r)/dr = 1 exactly; z-invariant."""
        rho, r_field = _grid()
        ur = 0.5 * r_field[:, None] * np.ones((1, NZ))
        uz = np.zeros((NR, NZ))
        out = BENCH.divergence_cyl(rho, ur, uz, r_field, NR, NZ, dr=DR)
        assert out.shape == (NR, NZ), (
            f"helper returned {out.shape}, expected {(NR, NZ)} -- a broadcasting "
            "bug here silently produced a nonsense reading once"
        )
        # interior rows follow the closed form; the two clamped boundary rows are the
        # discretisation's own business (the axis face has r = 0, the wall face is the
        # outer boundary), so check the rows the identity actually covers.
        assert np.allclose(out[2:-2], 1.0, atol=1e-12), (
            f"cylindrical book on u_r=r/2 read {out[2:-2]}, expected exactly 1.0"
        )

    def test_cartesian_book_on_the_same_field(self):
        """The same field under the index-space book reads d(r/2)/dr = 0.5, not 1."""
        rho, r_field = _grid()
        ur = 0.5 * r_field[:, None] * np.ones((1, NZ))
        uz = np.zeros((NR, NZ))
        out = BENCH.discrete_divergence(rho, ur, uz, NR, NZ)
        assert out.shape == (NR, NZ)
        assert np.allclose(out[2:-2], 0.5, atol=1e-12), (
            f"Cartesian book on u_r=r/2 read {out[2:-2]}, expected 0.5"
        )

    def test_a_z_invariant_field_must_not_read_divergent_in_z(self):
        """Negative control: the axial term of both books must vanish on a flat profile.

        Without this leg a helper that summed the wrong axis would still pass the two
        closed-form checks above by accident.
        """
        rho, r_field = _grid()
        ur = np.zeros((NR, NZ))
        uz = np.ones((NR, NZ))                      # uniform through-flow
        assert np.allclose(BENCH.discrete_divergence(rho, ur, uz, NR, NZ), 0.0,
                           atol=1e-12)
        # cylindrical: the axial part is the same central difference, radial part zero
        assert np.allclose(BENCH.divergence_cyl(rho, ur, uz, r_field, NR, NZ, dr=DR),
                           0.0, atol=1e-12)


class TestTheTwoBooksDisagree:
    """The claim itself, stated as a number rather than as an opinion."""

    def test_radial_expulsion_differs_by_exactly_the_cylindrical_term(self):
        rho, r_field = _grid()
        ur = 0.5 * r_field[:, None] * np.ones((1, NZ))
        uz = np.zeros((NR, NZ))
        cart = BENCH.discrete_divergence(rho, ur, uz, NR, NZ)[2:-2]
        cyl = BENCH.divergence_cyl(rho, ur, uz, r_field, NR, NZ, dr=DR)[2:-2]
        ratio = np.mean(cyl) / np.mean(cart)
        assert abs(ratio - 2.0) < 1e-12, (
            f"expected the cylindrical book to read exactly 2x the index-space book on "
            f"a radial outflow (the missing u_r/r term), got {ratio}"
        )

    def test_the_disagreement_is_not_a_boundary_effect(self):
        """The factor survives away from the axis and the wall, so it is the operator.

        A reading that only disagreed in the clamped rows would be a boundary-condition
        question; this pins that it is the radial term itself.
        """
        rho, r_field = _grid()
        ur = 0.5 * r_field[:, None] * np.ones((1, NZ))
        uz = np.zeros((NR, NZ))
        mid_r = slice(NR // 2 - 1, NR // 2 + 1)
        cart = BENCH.discrete_divergence(rho, ur, uz, NR, NZ)[mid_r]
        cyl = BENCH.divergence_cyl(rho, ur, uz, r_field, NR, NZ, dr=DR)[mid_r]
        assert np.all(cyl > 1.9 * cart), (
            f"mid-domain rows should show the full factor-2 gap, got cart={cart} "
            f"cyl={cyl}"
        )


class TestBenchHasTeethOnItself:
    """A helper that cannot fail must not be used as evidence (repo rule)."""

    def test_helpers_reject_a_transposed_grid(self):
        """Feeding (nz, nr) instead of (nr, nz) has to raise, not silently report.

        This is the exact shape of the mistake that produced the first bogus reading.
        """
        rho = np.ones((NZ, NR))                 # deliberately transposed
        r_field = (np.arange(NR) + 0.5) * DR
        with pytest.raises((AssertionError, IndexError, ValueError)):
            BENCH.divergence_cyl(rho, np.zeros((NZ, NR)), np.zeros((NZ, NR)),
                                 r_field, NR, NZ, dr=DR)

    def test_cylindrical_book_is_zero_on_a_rest_field(self):
        """The floor: nothing moving => both books read nothing, to machine precision."""
        rho, r_field = _grid()
        zero = np.zeros((NR, NZ))
        assert np.abs(BENCH.divergence_cyl(rho, zero, zero, r_field, NR, NZ,
                                           dr=DR)).max() == 0.0
        assert np.abs(BENCH.discrete_divergence(rho, zero, zero, NR, NZ)).max() == 0.0
