"""Real CPU 2D AB BGK mass_fraction_porous default-path acceptance tests.

Mirrors  acceptance legs on the MAIN
LBM2D solver: variable-eps uniform-Y convergence, q/eps translation, R
conservation with inert closure, pore/bulk basis equivalence, and the
mass_fraction default assertions. Flow rho is never the capacity; only the
scalar kernels evolve the prescribed porous fields (no flow step). No
import-time JIT; run this module serially.

Precision tier: the main solver runs f32 fields, so these thresholds
(uniform-Y 5e-3, translation 8e-3) are f32 format-level acceptance gates,
roughly two orders looser than the independent f64 operator evidence
(porous_scalar_acceptance.md: uniform-Y L2 6e-4/1.5e-4/3.8e-5, translation
~1e-5). They certify same-format regression on the main path and must NOT be
compared numerically against the f64 standalone results.
"""

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.config._species_diffusion import species_diffusion_form

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


@pytest.fixture(autouse=True)
def _serial_cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        # Full runtime reset before every test: a prior test's Taichi runtime
        # (fields, JIT cache, dtypes) must not leak into this one — run_case
        # rebuilds solvers in the same pytest process, and stale runtime state
        # showed up as cross-test field aliasing in full-suite runs.
        ti.reset()
        kwargs["arch"] = ti.cpu
        kwargs["cpu_max_num_threads"] = 1
        return original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


def _porous_solver(n=16, ny=1, diffusion=0.05, basis="pore", eps=0.6,
                   rho_g=1.2, q=None, second_species=False):
    """Config-driven solver with the porous form and explicitly injected fields."""
    cfg = build_case(
        dim=2, nx=n, ny=ny, dx=1.0 / n, dt=1.0 / n**2,
        name="ab_bgk_porous_default", chemistry=True, temperature=False,
        porous_media=True, viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up"), "periodic"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": diffusion}
    names = ("N2", "A", "B") if second_species else ("N2", "A")
    chemical["species"] = {name: deepcopy(template) for name in names}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = "mass_fraction_porous"
    # The porous block is the config-level marker that prescribed porous
    # fields exist; actual fields are injected below for exact test control.
    chemical["porous"] = {"rho_g": rho_g, "diffusionBasis": basis}
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == "mass_fraction_porous"
    assert lb._porous_field_ready  # auto-built at init (eps=1 default)
    shape = (n, ny)
    eps_arr = np.array(np.broadcast_to(eps, shape), dtype=np.float64)
    rho_arr = np.array(np.broadcast_to(rho_g, shape), dtype=np.float64)
    q_arr = np.zeros((n, ny, 2)) if q is None else np.broadcast_to(
        np.asarray(q, dtype=np.float64), (n, ny, 2))
    lb.set_porous_transport_fields(eps=eps_arr, rho_g=rho_arr, q=q_arr,
                                   diffusion_basis=basis)
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def _initialize(lb, species, y_fields):
    """Set Y fields (per species) and close the mixture with the inert."""
    shape = lb.rho.shape  # (nx, ny, 1)

    def full(value):
        value = np.asarray(value, dtype=np.float32)
        while value.ndim < len(shape):
            value = value[..., None]
        return np.array(np.broadcast_to(value, shape), dtype=np.float32)

    lb.rho.from_numpy(full(1.3))
    lb.v.fill(0)
    lb.solid.fill(0)
    total = np.zeros(shape, dtype=np.float32)
    for name, y in y_fields.items():
        value = full(y)
        species[name].S.from_numpy(value)
        total += value
    lb.inertSpecie.S.from_numpy(1.0 - total)
    lb.init_kernel()
    lb.drho.fill(0)
    for sp in lb.species:
        sp.dS.fill(0)
    lb._chem_active[None] = 1
    lb._species_transport_error[None] = 0


def _scalar_steps(lb, steps):
    for _ in range(steps):
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()
        lb._check_species_transport_error()


def _R(lb):
    return lb.porous_R.to_numpy().astype(np.float64)[..., 0]


def _inventories(lb, species):
    return {name: np.sum(_R(lb) * sp.S.to_numpy()[..., 0].astype(np.float64),
                         dtype=np.float64)
            for name, sp in species.items()}


def _inert_inventory(lb):
    R = _R(lb)
    active = sum(sp.S.to_numpy()[..., 0].astype(np.float64) for sp in lb.species
                 if not sp.fix and not sp.isInert)
    return np.sum((R - active) * R, dtype=np.float64)


def test_variable_eps_uniform_y_convergence():
    """Uniform Y is the steady state on a static variable-eps domain."""
    errors = []
    for n in (16, 32, 64):
        x = np.arange(n)[:, None] / n
        eps = 0.6 + 0.12 * np.cos(2 * np.pi * x)
        lb, species = _porous_solver(n=n, eps=eps)
        R_before = _R(lb)
        _initialize(lb, species, {"A": 0.2})
        mass_before = sum(_inventories(lb, species).values())
        _scalar_steps(lb, n * n // 4)
        np.testing.assert_array_equal(_R(lb), R_before)
        mass_after = sum(_inventories(lb, species).values())
        np.testing.assert_allclose(mass_after, mass_before, rtol=2e-6)
        errors.append(np.sqrt(np.mean((species["A"].S.to_numpy()[..., 0] - 0.2) ** 2)))
    print("POROUS_UNIFORM_Y_ERRORS", errors)
    assert errors[-1] < 5e-3
    assert all(b < 0.6 * a for a, b in zip(errors, errors[1:]))


def test_q_over_eps_analytic_translation_and_diffusion():
    """Superficial q must advect at u=q/eps, not at q."""
    n, steps, u, dp = 64, 160, 0.04, 0.05
    x = np.arange(n)[:, None]
    k = 2 * np.pi / n
    lb, species = _porous_solver(n=n, eps=0.4, diffusion=dp,
                                 q=np.full((n, 1, 2), [0.4 * u, 0.0]))
    u_pore = lb.porous_u.to_numpy().astype(np.float64)[..., :2]
    np.testing.assert_allclose(u_pore[..., 0], u, rtol=1e-6)
    _initialize(lb, species, {"A": 0.2 + 0.03 * np.sin(k * x)})
    _scalar_steps(lb, steps)
    exact = 0.2 + 0.03 * np.exp(-dp * k * k * steps) * np.sin(k * (x - u * steps))
    # ravel: (n,1) minus (n,) would broadcast to an (n,n) difference matrix.
    y = species["A"].S.to_numpy()[..., 0].ravel()
    err = np.sqrt(np.mean((y - exact[:, 0]) ** 2))
    wrong = 0.2 + 0.03 * np.exp(-dp * k * k * steps) * np.sin(k * (x - 0.4 * u * steps))
    print("POROUS_TRANSLATION_L2", err)
    assert err < 8e-3
    assert err < 0.3 * np.sqrt(np.mean((y - wrong[:, 0]) ** 2))


def test_R_conservation_and_inert_closure_2d():
    """Static R: every active inventory and the dependent carrier stay closed."""
    x, y = np.meshgrid(np.arange(12) / 12, np.arange(8) / 8, indexing="ij")
    eps = 0.65 + 0.08 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    lb, species = _porous_solver(n=12, ny=8, eps=eps, second_species=True)
    R_before = _R(lb)
    _initialize(lb, species, {
        "A": 0.2 + 0.02 * np.cos(2 * np.pi * x),
        "B": 0.12 + 0.01 * np.sin(2 * np.pi * y)})
    before = _inventories(lb, species)
    inert_before = _inert_inventory(lb)
    _scalar_steps(lb, 80)
    np.testing.assert_array_equal(_R(lb), R_before)
    after = _inventories(lb, species)
    for name in before:
        np.testing.assert_allclose(after[name], before[name], rtol=2e-6)
    np.testing.assert_allclose(_inert_inventory(lb), inert_before, rtol=2e-6)
    total_y = (species["A"].S.to_numpy()[..., 0] + species["B"].S.to_numpy()[..., 0]
               + lb.inertSpecie.S.to_numpy()[..., 0])
    np.testing.assert_allclose(total_y, 1.0, rtol=0, atol=2e-6)
    assert lb.inertSpecie.S.to_numpy().min() >= 0.0


def test_pore_bulk_basis_equivalence():
    """Deff=eps*Dp (bulk) and Dp (pore) must produce identical transport.

    With uniform eps the scalar config can carry either parameterization:
    pore Dp=0.05 equals bulk Deff=0.6*0.05 at eps=0.6. The two solvers run
    sequentially (each run_case resets Taichi) and are compared through
    numpy snapshots.
    """
    n = 24
    y0 = 0.2 + 0.02 * np.sin(2 * np.pi * np.arange(n)[:, None] / n)
    lb_p, sp_p = _porous_solver(n=n, eps=0.6, diffusion=0.05, basis="pore")
    _initialize(lb_p, sp_p, {"A": y0})
    _scalar_steps(lb_p, 60)
    y_pore = sp_p["A"].S.to_numpy().copy()
    R_pore = lb_p.porous_R.to_numpy().copy()
    lb_b, sp_b = _porous_solver(n=n, eps=0.6, diffusion=0.6 * 0.05, basis="bulk")
    _initialize(lb_b, sp_b, {"A": y0})
    _scalar_steps(lb_b, 60)
    np.testing.assert_allclose(R_pore, lb_b.porous_R.to_numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(y_pore, sp_b["A"].S.to_numpy(), rtol=2e-6, atol=2e-7)


def test_eps_exported_from_solid_matches_explicit_eps():
    """eps=1-solid auto-build equals the explicit eps injection."""
    n = 12
    solid_frac = np.full((n, 1, 1), 0.4, dtype=np.float32)
    lb, species = _porous_solver(n=n, eps=1.0)  # placeholder injection first
    lb._porous_field_ready = False
    lb.solid.from_numpy(solid_frac)
    lb.init_kernel()
    assert lb._porous_field_ready
    R = _R(lb)
    # eps=1-solid=0.6, rho_g=1.2 from the staged chemicalProperties.porous request.
    np.testing.assert_allclose(R, 0.6 * 1.2, rtol=1e-6)
    np.testing.assert_allclose(lb.porous_eps.to_numpy()[..., 0], 0.6, rtol=1e-6)


def test_reaction_source_inventory_accounting_is_R_consistent():
    """Reaction dS moves inventory between species; R and inert closure hold.

    A<->B conversion through the existing reaction pipeline keeps
    sum(C_active)+inert == R per cell, and the flow-side drho ledger still
    matches sum(dS) (flag 4). A nonzero inert source would break the closure
    and must be flagged, never silently accepted.
    """
    lb, species = _porous_solver(n=8, eps=0.7, second_species=True)
    _initialize(lb, species, {"A": 0.3, "B": 0.1})
    delta = 1e-3
    for _ in range(10):
        for sp in lb.species:
            sp.dS.fill(0)
        species["A"].dS.from_numpy(-np.full((8, 1, 1), delta, dtype=np.float32))
        species["B"].dS.from_numpy(np.full((8, 1, 1), delta, dtype=np.float32))
        lb._chem_active[None] = 1
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()
        lb._check_species_transport_error()
    R = _R(lb)
    active = (species["A"].S.to_numpy()[..., 0].astype(np.float64)
              + species["B"].S.to_numpy()[..., 0].astype(np.float64))
    inert = lb.inertSpecie.S.to_numpy()[..., 0].astype(np.float64)
    np.testing.assert_allclose(active + inert, 1.0, rtol=0, atol=2e-6)
    # A lost exactly what B gained (per bulk inventory): the R capacity never moves.
    np.testing.assert_allclose(active * R + inert * R, R, rtol=1e-6, atol=1e-9)
    assert species["A"].S.to_numpy().min() >= 0.0
    assert species["B"].S.to_numpy().min() >= 0.0


def test_nonzero_inert_source_is_flagged_not_silently_accepted():
    """An inert-carrier source cannot be represented with static R: flag 4."""
    lb, species = _porous_solver(n=8, eps=0.7)
    _initialize(lb, species, {"A": 0.3})
    lb.inertSpecie.dS.from_numpy(np.full((8, 1, 1), 1e-3, dtype=np.float32))
    lb._chem_active[None] = 1
    lb.step_ab_scalar_sources()
    lb._validate_species_transport_state()
    with pytest.raises(RuntimeError, match="flag"):
        lb._check_species_transport_error()


def test_config_default_is_mass_fraction_and_porous_is_opt_in():
    """The user-mandated default decision, asserted at both config layers."""
    cfg = build_case(chemistry=True)
    assert cfg["chemicalProperties"]["diffusionForm"] == "mass_fraction"
    del cfg["chemicalProperties"]["diffusionForm"]
    cfg["module"]["chemistry"] = True
    assert species_diffusion_form(cfg) == "mass_fraction"
    cfg["chemicalProperties"]["diffusionForm"] = "mass_fraction_porous"
    cfg["module"]["porous_media"] = True
    cfg["initialCondition"]["solid"] = {
        "solid1": {"zone": "ALL", "type": "poro", "porosity": 0.4}}
    assert species_diffusion_form(cfg) == "mass_fraction_porous"


def test_checkerboard_q_is_rejected_not_silently_accepted():
    """A Nyquist-mode q has identically zero centered divergence: the
    injection gate must catch it via the Nyquist energy ratio instead."""
    n = 8
    q = np.zeros((n, 1, 2))
    q[:, 0, 0] = 0.01 * (-1.0) ** np.arange(n)
    with pytest.raises(ValueError, match="checkerboard"):
        _porous_solver(n=n, eps=0.6, q=q)


def test_smooth_q_passes_checkerboard_gate():
    """A smooth divergence-free prescribed field stays far from the gate."""
    n = 16
    q = np.zeros((n, 1, 2))
    q[:, 0, 0] = 0.01  # constant: div=0 under periodic BC, Nyquist ratio 0
    lb, species = _porous_solver(n=n, eps=0.6, q=q)
    assert lb._porous_field_ready


def test_eps_update_conserves_mass_and_rescales_y():
    """Prescribed dynamic eps: C=R*Y invariant, Y rescales, inert normalizes."""
    n = 8
    lb, species = _porous_solver(n=n, eps=0.6, rho_g=1.2)
    _initialize(lb, species, {"A": 0.3})
    R_old = 0.6 * 1.2
    c_before = R_old * 0.3  # gas inventory of A (per active cell)
    lb.update_porous_eps(np.full((n, 1), 0.3))
    R_new = 0.3 * 1.2
    y_a = float(species["A"].S.to_numpy()[0, 0, 0])
    y_n2 = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
    assert y_a == pytest.approx(0.3 * R_old / R_new, rel=1e-6)
    assert y_n2 == pytest.approx(1.0 - y_a, rel=1e-6)  # mixture normalization
    assert R_new * y_a == pytest.approx(c_before, rel=1e-6)  # C invariant
    assert float(lb.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(R_new, rel=1e-6)


def test_eps_update_rejects_low_mach_violation():
    """Shrinking eps can push u=q/eps past 1/3: the update must refuse."""
    n = 8
    q = np.zeros((n, 1, 2))
    q[:, 0, 0] = 0.18  # u=0.3 at eps=0.6; u=0.36 at eps=0.5
    lb, species = _porous_solver(n=n, eps=0.6, q=q)
    _initialize(lb, species, {"A": 0.3})
    with pytest.raises(ValueError, match="low-Mach"):
        lb.update_porous_eps(np.full((n, 1), 0.5))


def test_eps_update_requires_fields_ready():
    """The update path only exists after the explicit field injection."""
    cfg_solver = _porous_solver(n=8, eps=0.6)
    lb = cfg_solver[0]
    assert lb._porous_field_ready  # sanity: injection happened in the helper
    lb._porous_field_ready = False
    with pytest.raises(ValueError, match="set_porous_transport_fields"):
        lb.update_porous_eps(np.full((8, 1), 0.5))


def test_gas_production_grows_R_and_redistributes_y():
    """Route-A coupling: dR = sum(dS_active) each step, Y follows S=phi/R.

    With q=0 on a uniform field the closed form is phi_N = R0*Y0 + N*dS and
    R_N = R0 + N*dS, so Y_A = phi_N/R_N while the inert inventory R-phi
    stays exactly R0*(1-Y0).
    """
    n, dS_val, steps = 8, 1e-3, 5
    lb, species = _porous_solver(n=n, eps=0.6, rho_g=1.2)
    _initialize(lb, species, {"A": 0.3})
    lb.set_porous_dynamic_density(True)
    R0, C0 = 0.6 * 1.2, 0.6 * 1.2 * 0.3
    for _ in range(steps):
        # Prescribed constant production rate: update_dS overwrites dS every
        # step (empty reaction list → zero), so refill it before each step.
        species["A"].dS.from_numpy(np.full((n, 1, 1), dS_val, dtype=np.float32))
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()
        lb._check_species_transport_error()
    R_n = float(lb.porous_R.to_numpy()[0, 0, 0])
    rho_g_n = float(lb.porous_rho_g.to_numpy()[0, 0, 0])
    y_a = float(species["A"].S.to_numpy()[0, 0, 0])
    y_inert = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
    assert R_n == pytest.approx(R0 + steps * dS_val, rel=2e-6)
    assert rho_g_n == pytest.approx(R_n / 0.6, rel=2e-6)  # rho_g = R/eps follows
    assert y_a == pytest.approx((C0 + steps * dS_val) / (R0 + steps * dS_val), rel=2e-6)
    assert y_a + y_inert == pytest.approx(1.0, abs=2e-6)  # mixture normalization
    inert_inventory = R_n * y_inert
    assert inert_inventory == pytest.approx(R0 * 0.7, rel=2e-6)  # inert C invariant


def test_long_run_dynamic_density_precision():
    """500-step f32 drift audit against the closed form (route-A acceptance).

    Measured ( n=8, dS=1e-3, Y0=0.3, per-step sampling): R drift
    ~3e-6 absolute over 500 steps (f32 addition, relative <5e-6), phi drift
    ~3e-6, sum(Y)-1 <= 1e-7, and the inert inventory R-phi wanders within
    ~1.3e-5 of R0*(1-Y0) (relative 2.5e-5) — a weak f32 random-walk from
    the catastrophic cancellation in R - Y*R, not a ledger leak: the same
    quantity measured on the phi side stays at ~5e-7.
    """
    n, dS_val, steps = 8, 1e-3, 500
    lb, species = _porous_solver(n=n, eps=0.6, rho_g=1.2)
    _initialize(lb, species, {"A": 0.3})
    lb.set_porous_dynamic_density(True)
    R0, C0 = 0.72, 0.216
    max_sum_y_err, max_inert_err = 0.0, 0.0
    for s in range(steps):
        species["A"].dS.from_numpy(np.full((n, 1, 1), dS_val, dtype=np.float32))
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()
        lb._check_species_transport_error()
        R = float(lb.porous_R.to_numpy()[0, 0, 0])
        y_a = float(species["A"].S.to_numpy()[0, 0, 0])
        y_i = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
        max_sum_y_err = max(max_sum_y_err, abs(y_a + y_i - 1.0))
        max_inert_err = max(max_inert_err, abs((R - y_a * R) - R0 * 0.7))
    R_exact = R0 + steps * dS_val
    R_final = float(lb.porous_R.to_numpy()[0, 0, 0])
    assert R_final == pytest.approx(R_exact, rel=1e-5)
    assert max_sum_y_err < 1e-6
    assert max_inert_err < 2e-5
    y_a_final = float(species["A"].S.to_numpy()[0, 0, 0])
    phi_exact = C0 + steps * dS_val
    assert y_a_final * R_final == pytest.approx(phi_exact, rel=1e-5)


def test_dynamic_density_is_gated_off_by_default():
    """Without the opt-in flag the capacity stays static (regression guard)."""
    n, dS_val, steps = 8, 1e-3, 3
    lb, species = _porous_solver(n=n, eps=0.6, rho_g=1.2)
    _initialize(lb, species, {"A": 0.3})
    for _ in range(steps):
        species["A"].dS.from_numpy(np.full((n, 1, 1), dS_val, dtype=np.float32))
        lb.step_ab_scalar_sources()
        lb.step_ab_macro_scalar()
        lb._check_species_transport_error()
    assert float(lb.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(0.6 * 1.2, rel=1e-6)
    assert lb._porous_dynamic_density is False


# ── porous fixedValue faces (registered, NOT yet closed) ──


def _porous_face_solver(name, y_face=0.5, y_int=0.3, n=16, ny=4):
    """Wall box with the +x face declaring a composition, porous form, eps=0.6.

    The face value comes through the config `chemical` block (the route a yaml
    user takes). `ny >= 2` is required: the loader's thickness gate refuses
    non-periodic wall pairs on a 1-cell-thick domain (silent mass destruction)."""
    cfg = build_case(
        dim=2, nx=n, ny=ny, dx=1.0 / n, dt=1.0 / n**2,
        name=name, chemistry=True, temperature=False, porous_media=True,
        viscosity=0.05, bc=dict.fromkeys(("left", "right", "down", "up"), "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {k: deepcopy(template) for k in ("N2", "A")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = "mass_fraction_porous"
    chemical["porous"] = {"rho_g": 1.2, "diffusionBasis": "pore"}
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = ({"type": "fixedValue", "A": y_face, "N2": 1.0 - y_face}
                             if face == "right" else {"type": "zeroGradient"})
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    planar = (n, ny)
    shape = (n, ny, 1)
    lb.rho.from_numpy(np.array(np.broadcast_to(np.float32(1.0), shape)))
    lb.v.fill(0)
    lb.set_porous_transport_fields(
        eps=np.array(np.broadcast_to(0.6, planar), dtype=np.float64),
        rho_g=np.array(np.broadcast_to(1.2, planar), dtype=np.float64),
        q=np.zeros((*planar, 2)), diffusion_basis="pore")
    sp_a = [s for s in lb.species if not s.fix and not s.isInert][0]
    sp_a.S.from_numpy(np.array(np.broadcast_to(np.float32(y_int), shape)))
    lb.inertSpecie.S.from_numpy(
        np.array(np.broadcast_to(np.float32(1.0 - y_int), shape)))
    lb.init_kernel()
    lb.drho.fill(0)
    for sp in lb.species:
        sp.dS.fill(0)
    lb._species_transport_error[None] = 0
    return lb, sp_a, n


def test_porous_2d_fixed_value_face_delivers_the_declared_composition():
    """Porous fixedValue faces book their inventory on the form's OWN capacity:
    sum(g) at the face = R*Y_declared, not rho*Y.

    This is the repo's first leg putting a fixedValue face on a porous species
    (2D or 3D) — the LBM3D dispatch and the 3D xfail pin both reference these
    numbers as the port target.  The face value arrives through the config
    `chemical` block, the run goes through the real `lb.step()` (the stamp lives
    in `_step_ab`, so the frozen-flow helper pair would never execute it).

    Measured: face Y = 0.500000 (declared), sum(g) = 0.3600 = 0.72 * 0.5,
    closure 1.035e-08, flags 0 over 40 steps."""
    lb, sp_a, n = _porous_face_solver("porous2d_face_declares")
    for _ in range(40):
        lb.step()
    y_face = float(sp_a.S.to_numpy().astype(np.float64)[n - 1].mean())
    sum_g = 0.0
    for q in range(5):
        sum_g += float(sp_a.G_comp[q].to_numpy().astype(np.float64)[n - 1].mean())
    r_face = float(lb.porous_R.to_numpy().astype(np.float64)[n - 1].mean())
    closure = abs(r_face * y_face - sum_g) / max(abs(r_face * y_face), 1e-30)
    print("POROUS_FACE_2D", y_face, sum_g, r_face, closure,
          int(lb._species_transport_error[None]))
    assert abs(y_face - 0.5) < 1e-5, y_face
    assert closure < 1e-6, closure
    lb._check_species_transport_error()


@pytest.mark.xfail(reason=(
    "registered 2026-09-29: the porous fixedValue face is CORRECT on capacity "
    "but POSITIVITY-LIMITED in the face/interior contrast. At 0.3 -> 0.5 the leg "
    "above runs 40 steps clean (closure 1.035e-08, flags 0); at 0.1 -> 0.5 "
    "(declared Y 5x the interior) the run fail-stops with flags=32 at step 3, "
    "and the flag is raised inside the COLLISION — `LBM2D/_step_sources.py:288` "
    "checks the transient post-collision populations, which is why probing "
    "`g_comp`/`G_comp` afterwards finds no negative value (that read-back gap is "
    "itself worth closing: a fail-stop whose evidence is not in any stored field "
    "cannot be localised from outside). Same-contrast 3D also fails, but for a "
    "different reason (its face books sum(g) on rho: closure 3.889e-01), so the "
    "two must not be conflated. Un-xfail when the collision-level positivity of "
    "a sharp porous Dirichlet face is derived and closed."), strict=False)
def test_porous_2d_fixed_value_face_survives_a_sharp_contrast():
    """A clean-carrier-like step (interior Y_A = 0.1 against a declared 0.5)
    must stay inside the transport net's positivity."""
    lb, sp_a, n = _porous_face_solver("porous2d_face_sharp", y_int=0.1)
    for _ in range(20):
        lb.step()
    y_face = float(sp_a.S.to_numpy().astype(np.float64)[n - 1].mean())
    sum_g = 0.0
    for q in range(5):
        sum_g += float(sp_a.G_comp[q].to_numpy().astype(np.float64)[n - 1].mean())
    r_face = float(lb.porous_R.to_numpy().astype(np.float64)[n - 1].mean())
    closure = abs(r_face * y_face - sum_g) / max(abs(r_face * y_face), 1e-30)
    print("POROUS_FACE_2D_SHARP", y_face, sum_g, r_face, closure,
          int(lb._species_transport_error[None]))
    assert closure < 1e-6, closure
    lb._check_species_transport_error()
