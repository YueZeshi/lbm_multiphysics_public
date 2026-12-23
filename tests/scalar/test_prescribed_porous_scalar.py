"""Tiny serial CPU tests for the independent prescribed-field porous operator."""
import numpy as np
import pytest

from LBM.transport.porous_scalar import PrescribedPorousScalarD2Q5 as Solver

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


def build(n=24, ny=1, eps=0.6, rho=1.2, q=(0, 0), y=0.2, dp=0.05, **kw):
    return Solver(np.broadcast_to(eps, (n, ny)), rho, q, y, dp, **kw)


def test_variable_eps_uniform_y_convergence():
    errors = []
    for n in (16, 32, 64):
        x = np.arange(n)[:, None] / n
        s = build(n=n, eps=0.6 + 0.12 * np.cos(2*np.pi*x))
        r, m = s.R, s.inventories().sum()
        s.step(n*n//4)
        errors.append(np.sqrt(np.mean((s.mass_fractions()-0.2)**2)))
        np.testing.assert_array_equal(s.R, r)
        np.testing.assert_allclose(s.inventories().sum(), m, rtol=2e-12)
    print("UNIFORM_Y_ERRORS", errors)
    assert errors[-1] < 1e-4
    assert all(b < 0.4*a for a, b in zip(errors, errors[1:]))


def test_constant_eps_reduces_to_nonporous_inventory_transport():
    x = np.arange(24)[:, None] / 24
    y = 0.2 + 0.03*np.sin(2*np.pi*x)
    a = build(y=y, q=(0.018, 0))
    b = build(eps=1, rho=0.72, y=y, q=(0.03, 0))
    a.step(70)
    b.step(70)
    np.testing.assert_allclose(a.inventories(), b.inventories(), atol=2e-15, rtol=2e-14)


@pytest.mark.parametrize("boundary", [("periodic", "periodic"), ("wall", "wall"), ("periodic", "wall")])
def test_closed_2d_inventory_conservation(boundary):
    x, y = np.meshgrid(np.arange(12)/12, np.arange(8)/8, indexing="ij")
    eps = 0.65 + 0.08*np.cos(2*np.pi*x)*np.cos(2*np.pi*y)
    initial = np.stack((0.2+0.02*np.cos(2*np.pi*x), 0.12+0.01*np.sin(2*np.pi*y)))
    s = build(n=12, ny=8, eps=eps, y=initial, species_count=2, boundary=boundary)
    before, n2 = s.inventories().sum(axis=(1, 2)), s.dependent_n2().sum()
    s.step(80)
    np.testing.assert_allclose(s.inventories().sum(axis=(1, 2)), before, rtol=3e-13)
    np.testing.assert_allclose(s.dependent_n2().sum(), n2, rtol=3e-13)
    assert s.dependent_n2().min() > 0


def test_q_over_eps_analytic_translation_and_diffusion():
    n, steps, u, dp = 64, 160, 0.04, 0.04
    x = np.arange(n)[:, None]
    k = 2*np.pi/n
    s = build(n=n, eps=0.4, q=(0.4*u, 0), dp=dp, y=0.2+0.03*np.sin(k*x))
    s.step(steps)
    exact = 0.2 + 0.03*np.exp(-dp*k*k*steps)*np.sin(k*(x-u*steps))
    err = np.sqrt(np.mean((s.mass_fractions()[0]-exact)**2))
    wrong = 0.2 + 0.03*np.exp(-dp*k*k*steps)*np.sin(k*(x-0.4*u*steps))
    print("TRANSLATION_L2", err)
    assert err < 8e-5
    assert err < 0.05*np.sqrt(np.mean((s.mass_fractions()[0]-wrong)**2))


def test_pore_bulk_conversion():
    x = np.arange(24)[:, None]/24
    eps = 0.6+0.1*np.cos(2*np.pi*x)
    y = 0.2+0.02*np.sin(2*np.pi*x)
    a = build(eps=eps, y=y, dp=0.05)
    b = build(eps=eps, y=y, dp=eps*0.05, diffusion_basis="bulk")
    a.step(60)
    b.step(60)
    np.testing.assert_allclose(a.inventories(), b.inventories(), atol=3e-15)
    np.testing.assert_allclose(b.pore_diffusivity, 0.05, atol=1e-17)


@pytest.mark.parametrize("kw", [
    {"eps": 0}, {"eps": -0.1}, {"eps": 1.1}, {"eps": np.nan},
    {"rho": np.inf}, {"rho": -1}, {"q": (0, 0, 0.01)},
    {"q": (0.07, 0)}, {"q": (np.nan, 0)}, {"y": -0.1},
    {"y": 1.01}, {"dp": -1}, {"dp": np.nan}, {"dp": 0},
    {"q": (0.01, 0), "boundary": ("wall", "wall")},
])
def test_invalid_inputs_fail_before_evolution(kw):
    with pytest.raises(ValueError):
        build(**kw)


def test_sources_explicitly_unsupported_and_do_not_mutate():
    s = build()
    before = s.inventories()
    for kw in ({"bulk_mass_source": 0.01}, {"species_sources": 0.01},
               {"bulk_mass_source": 0.01, "species_sources": 0.01}):
        with pytest.raises(NotImplementedError, match="coupled R/C"):
            s.step(**kw)
        np.testing.assert_array_equal(s.inventories(), before)
    with pytest.raises(ValueError):
        s.step(bulk_mass_source=np.nan)
    assert s.steps == 0


def test_smooth_variable_eps_against_independent_fv():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "reference" / "porous_fv.py"
    spec = importlib.util.spec_from_file_location("porous_fv_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    errors = []
    for n in (32, 64):
        x = np.arange(n)/n
        eps = 0.6+0.1*np.cos(2*np.pi*x)
        y = 0.2+0.03*np.sin(2*np.pi*x)
        lb = build(n=n, eps=eps[:, None], y=y[:, None])
        fv = module.PorousFV1D(eps, np.full(n, 1.2), 0.05, 1/n)
        c = (fv.r*y)[None, :]
        steps = n*n//8
        lb.step(steps)
        for _ in range(steps):
            c = fv.step(c, 1/n**2)
        errors.append(np.sqrt(np.mean((lb.mass_fractions()[0, :, 0]-c[0]/fv.r)**2)))
    print("INDEPENDENT_FV_L2", errors)
    assert errors[-1] < 4e-5
    assert errors[-1] < 0.4*errors[0]


def test_incompatible_prescribed_flux_fails():
    x = np.arange(24)[:, None]/24
    q = np.zeros((24, 1, 2))
    q[..., 0] = 0.01*np.sin(2*np.pi*x)
    with pytest.raises(ValueError, match="div"):
        build(q=q)


def test_same_R_with_different_eps_rho_gradient_split():
    x = np.arange(24)[:, None]/24
    eps = 0.6+0.08*np.cos(2*np.pi*x)
    r = 0.72+0.07*np.sin(2*np.pi*x)
    a = build(eps=eps, rho=r/eps)
    b = build(eps=1, rho=r)
    a.step(40)
    b.step(40)
    np.testing.assert_allclose(a.inventories(), b.inventories(), atol=3e-15)


def test_negative_candidate_does_not_commit(monkeypatch):
    s = build(n=4)
    before = s.inventories()
    def invalid_advance(src, dst):
        candidate = src.to_numpy()
        candidate[0, 0, 0, :] = -1
        dst.from_numpy(candidate)
    monkeypatch.setattr(s, "_advance", invalid_advance)
    with pytest.raises(ValueError, match="inventory"):
        s.step()
    assert s.steps == 0
    np.testing.assert_array_equal(s.inventories(), before)


def test_prescribed_snapshot_does_not_alias_inputs():
    eps = np.full((8, 1), 0.6)
    q = np.zeros((8, 1, 2))
    s = Solver(eps, 1.2, q, 0.2, 0.05)
    eps.fill(0)
    q.fill(100)
    r = s.R
    r.fill(-1)
    s.step(2)
    np.testing.assert_allclose(s.R, 0.72)
    np.testing.assert_allclose(s.mass_fractions(), 0.2)
