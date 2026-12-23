"""3D AB BGK mass-fraction species transport (D3Q7 port of the 2D contract).

The plain ``mass_fraction`` form books the species inventory on the flow
capacity: ``g`` stores ``C = rho*Y`` and the collision adds the zeroth-moment-
neutral ``Y*grad(rho)`` counter-term, so the diffusive flux is ``rho*D*grad(Y)``
with NO density-gradient flux (the constitutive law the concentration form
gets wrong: its flux is ``D*grad(rho*Y)``).

Difference from the 2D module (``test_ab_bgk_mass_fraction.py``): LBM3D fuses
the D3Q7 species collide+stream INTO the flow kernel (``_ab_fluid_point``), so
there is no scalar-only sub-step to freeze rho/u.  Every leg here therefore runs
the real ``step()`` and either (a) keeps rho uniform so the flow stays at rest,
or (b) compares against a control run of the other form — the species do not
feed back into the flow (no reactions, drho = 0), so both runs see the *same*
rho/u and any difference in Y is the constitutive law alone.

Serial CPU only; marked slow (JIT). No import-time Taichi work.
"""

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.util.constant import OMEGA_BGK_MAX
from LBM.util.flag import BC, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]

FACES_3D = ("left", "right", "down", "up", "forward", "back")
# D3Q7: D_lu = (tau - 1/2) * cs^2 with cs^2 = 1/4, and the species omega is
# capped at OMEGA_BGK_MAX -> a floor on the reachable diffusivity.
D_FLOOR_LU = (1.0 / OMEGA_BGK_MAX - 0.5) / 4.0


@pytest.fixture(autouse=True)
def _serial_cpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["arch"] = ti.cpu
        kwargs["cpu_max_num_threads"] = 1
        return original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


def _solver(n=16, ny=4, nz=4, diffusion=0.05, diffusion_other=None,
            form="mass_fraction", bc_type="periodic",
            fixed_composition=None, fixed_face="left", reactions=None):
    """Config-driven 3D AB BGK solver with a declared diffusion form.

    ``dx = 1/n``, ``dt = dx**2`` makes the lattice diffusivity equal the physical
    one and keeps refinement diffusive (same convention as the 2D module).
    ``diffusion_other`` overrides B and the inert, so the run carries a real
    diffusivity SPREAD (see `test_uniform_y_is_not_driven_by_a_density_gradient`
    for why a spread is the only honest control).
    """
    cfg = build_case(
        dim=3, nx=n, ny=ny, nz=nz, dx=1.0 / n, dt=1.0 / n**2,
        name="mass_fraction_3d", chemistry=True, temperature=True,
        viscosity=0.05, bc=dict.fromkeys(FACES_3D, bc_type),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": diffusion}
    chemical["species"] = {name: deepcopy(template) for name in ("N2", "A", "B")}
    if diffusion_other is not None:
        for name in ("B", "N2"):
            chemical["species"][name]["diffusitivity"]["value"] = diffusion_other
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = [] if reactions is None else reactions
    chemical["diffusionForm"] = form
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = ({"type": "periodic"} if bc_type == "periodic"
                             else {"type": "zeroGradient"})
        if fixed_composition is not None and face == fixed_face:
            entry["chemical"] = {"type": "fixedValue", **fixed_composition}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == form
    assert lb.streaming_model == STREAMING_MODEL.AB
    assert lb.collision_model == COLLISION_MODEL.BGK
    assert lb.temperature
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def _initialize(lb, species, rho=1.3, a=0.2, b=0.1, velocity=None, inert=None):
    """Write the macro IC, re-seed the distributions, and clear pending sources.

    ``S`` is the mass fraction Y in the mass_fraction form (the shared
    ``init_kernel`` then seeds ``g`` with ``C = rho*Y`` because the config
    declared the form before the first JIT); in the concentration form ``S`` IS
    the stored concentration, so the same physical state must be written as
    ``C = rho*Y`` there — see ``_y_in_storage_convention``."""
    shape = (int(lb.nx), int(lb.ny), int(lb.nz))

    def full(value):
        return np.array(np.broadcast_to(np.asarray(value), shape), dtype=np.float32)

    lb.rho.from_numpy(full(rho))
    lb.v.fill(0)
    if velocity is not None:
        lb.v.from_numpy(np.asarray(velocity, dtype=np.float32))
    lb.solid.fill(0)
    species["A"].S.from_numpy(full(a))
    species["B"].S.from_numpy(full(b))
    if inert is None:
        inert = 1.0 - np.asarray(a) - np.asarray(b)
    lb.inertSpecie.S.from_numpy(full(inert))
    lb.init_kernel()
    lb._reset_pending_species_sources()
    lb._species_transport_error[None] = 0


def _steps(lb, steps, freeze=False):
    """Advance `lb.step()`, optionally re-imposing the prescribed macro fields.

    LBM3D fuses the D3Q7 species collide+stream into the flow kernel, so unlike
    the 2D module there is no scalar-only sub-step to run on a frozen rho/u.
    ``freeze=True`` re-writes the macro fields at the START of every step —
    before the capacity-gradient pre-pass and before the collision reads them —
    which is exactly the 2D fixture (prescribed rho, u = 0) while still stepping
    through the supported entry point."""
    if freeze:
        rho0 = lb._logical_arr(lb.rho).copy()
        v0 = lb._logical_arr(lb.v).copy()
    for _ in range(steps):
        if freeze:
            lb.rho.from_numpy(rho0)
            lb.v.from_numpy(v0)
        lb.step()


def _y(lb, species, name):
    return lb._logical_arr(species[name].S).astype(np.float64)


def _inventory(lb, sp):
    """Mass of one species in lattice units: sum(rho * Y)."""
    return float(np.sum(lb._logical_arr(lb.rho).astype(np.float64)
                        * lb._logical_arr(sp.S).astype(np.float64)))


def _assert_closure(lb, species, atol=2e-5):
    """sum(Y) == 1 with the inert closure, and g's zeroth moment == rho*Y."""
    rho = lb._logical_arr(lb.rho).astype(np.float64)
    total = np.zeros_like(rho)
    for sp in species.values():
        y = lb._logical_arr(sp.S).astype(np.float64)
        assert np.isfinite(y).all()
        assert y.min() > -1e-9
        phi = np.zeros_like(rho)
        for q in range(7):
            phi += lb._logical_arr(sp.g_comp[q]).astype(np.float64)
        np.testing.assert_allclose(rho * y, phi, rtol=3e-5, atol=3e-7)
        total += y
    inert = lb._logical_arr(lb.inertSpecie.S).astype(np.float64)
    np.testing.assert_allclose(total + inert, 1.0, rtol=0, atol=atol)


# ── 1. constitutive-law discriminator ─────────────────────────────────


def test_uniform_y_is_not_driven_by_a_density_gradient():
    """Uniform Y on a frozen nonuniform rho with a diffusivity SPREAD: the target
    law keeps Y uniform, the concentration form smears it.

    rho/u are re-imposed every step (see `_steps`) so this measures the collision
    correction alone, exactly like the 2D module's scalar-only fixture (and per
    : a free-evolving flow lets
    pressure smoothing mask the error).

    The spread is load-bearing, and that was measured, not assumed: with ONE
    shared D the concentration control keeps Y uniform too — its flux
    D*grad(C_k) smooths every C_k = Y_k*rho at the same rate and the macro
    normalization Y_k = C_k/sum(C) cancels that common factor identically. The
    first version of this leg read control = 1.52e-7 against the port's
    2.18e-4, i.e. a control with no teeth at all (and a flat C field in the old
    form is worse still: 2.98e-9 — that IC simply carries no gradient there).
    Different D per species breaks the common-mode cancellation, and the
    uncorrected drift is ~(D_k - <D>)·t·grad²rho·Y. The mass-fraction flux is
    rho·D_k·grad(Y_k) = 0 for EVERY species whatever its D, which is what the
    same-omega use in main term and correction buys."""
    n = 24
    x = np.arange(n)[:, None, None] / n
    rho = 1.3 + 0.2 * np.cos(2 * np.pi * x)
    deviations = {}
    for form in ("mass_fraction", "concentration"):
        lb, species = _solver(n=n, diffusion=0.05, diffusion_other=0.015, form=form)
        if form == "mass_fraction":
            _initialize(lb, species, rho=rho, a=0.2, b=0.1)
        else:
            # the same physical state written in the control's own storage
            # convention: this form stores the inventory C, so uniform Y means
            # C = rho*Y (sum(C) = rho -> its normalization starts at Y exactly).
            _initialize(lb, species, rho=rho, a=rho * 0.2, b=rho * 0.1,
                        inert=rho * 0.7)
        _steps(lb, n * n // 4, freeze=True)   # same physical time t = 1/4
        deviations[form] = float(np.abs(_y(lb, species, "A") - 0.2).max())
        print("UNIFORM_Y_DEV", form, deviations[form])
    assert deviations["mass_fraction"] < 5e-4, deviations
    assert deviations["mass_fraction"] < 0.1 * deviations["concentration"], deviations


def test_uniform_y_variable_density_is_second_order_in_dx():
    """L2(Y-Y0) must fall ~dx**2 under refinement at fixed physical time
    (asymptotic cancellation, not a step-exact invariant).

    Measured on this tree: n=16 -> 3.267e-4, n=32 -> 8.188e-5 (ratio 3.99);
    the 2D reference module gets 4.566e-4 -> 1.140e-4 on the same fixture, so
    the magnitudes agree across formats."""
    errors = []
    for n in (16, 32):
        lb, species = _solver(n=n, diffusion=0.05)
        x = np.arange(n)[:, None, None] / n
        rho = 1.3 + 0.2 * np.cos(2 * np.pi * x)
        _initialize(lb, species, rho=rho)
        _steps(lb, n * n // 4, freeze=True)
        error = float(np.sqrt(np.mean((_y(lb, species, "A") - 0.2) ** 2)))
        errors.append(error)
        print("REFINE_L2", n, error)
    assert errors[-1] < 2e-4, errors
    for coarse, fine in zip(errors, errors[1:]):
        assert fine <= 0.4 * coarse, errors


# ── 2. the diffusion operator itself ──────────────────────────────────


@pytest.mark.parametrize("diffusion", [0.05, 0.001], ids=["uncapped", "capped"])
def test_sine_decay_measures_the_d3q7_effective_diffusivity(diffusion):
    """Uniform rho, sinusoidal Y, periodic box: the k-mode decays as
    exp(-D_eff k^2 t) with D_eff = max(D_lu, floor from the omega cap)."""
    n = 32
    lb, species = _solver(n=n, diffusion=diffusion)
    x = np.arange(n)
    k = 2 * np.pi / n
    # Uniform rho -> the flow stays at rest, so this leg isolates the D3Q7
    # diffusion operator from any advection.
    y_a = 0.2 + 0.04 * np.cos(k * x)[:, None, None]
    _initialize(lb, species, rho=1.0, a=y_a, b=0.1)

    def mode():
        profile = _y(lb, species, "A").mean(axis=(1, 2))
        return np.mean((profile - profile.mean()) * np.exp(-1j * k * x))

    mass_a = _inventory(lb, species["A"])
    _steps(lb, 200)
    c0 = mode()
    duration = 400
    _steps(lb, duration)
    c1 = mode()
    d_eff = max(diffusion, D_FLOOR_LU)
    measured_d = -np.log(abs(c1 / c0)) / (k * k * duration)
    print("SINE_D", diffusion, d_eff, measured_d)
    assert abs(measured_d / d_eff - 1.0) < 0.02
    # Uniform rho + periodic -> the inventory is exactly conserved.
    assert abs(_inventory(lb, species["A"]) / mass_a - 1.0) < 1e-4
    _assert_closure(lb, species)


def test_constant_rho_agrees_with_the_concentration_form():
    """With grad(rho) = 0 the two laws are the SAME operator, so the 3D port's
    sign/factor bookkeeping must reproduce the archived concentration path."""
    n = 24
    snapshots = []
    for form in ("concentration", "mass_fraction"):
        lb, species = _solver(n=n, diffusion=0.05, form=form)
        x = np.arange(n)[:, None, None]
        y_a = 0.2 + 0.04 * np.cos(2 * np.pi * x / n)
        y_b = 0.1 + 0.02 * np.sin(4 * np.pi * x / n)
        _initialize(lb, species, rho=1.0, a=y_a, b=y_b)
        _steps(lb, 150)
        snapshots.append({name: lb._logical_arr(sp.S).astype(np.float64).copy()
                          for name, sp in species.items()})
    for name in snapshots[0]:
        diff = np.abs(snapshots[0][name] - snapshots[1][name]).max()
        print("FORM_AGREEMENT", name, diff)
        np.testing.assert_allclose(snapshots[0][name], snapshots[1][name],
                                   rtol=2e-4, atol=2e-6)


# ── 2b. capacity-gradient stencil (`_capacity_gradient` sampling) ─────


def _capacity_grad_column(lb, rho_1d, solid_1d=None):
    """Impose a 1-D capacity profile, run the step-opening pre-pass, return
    grad.x of the y=z=0 row.

    The gradient is derived per-step state (never stepped, never checkpointed),
    so reading `_species_capacity_grad` isolates the STENCIL from the collision,
    the face reconstruction and the flow evolution — the same fixture as
    scripts/experiments/lbm3d_capacity_gradient_stencil.py.  Activity self-check
    included: a dead pre-pass would leave the field at zero and every "exact"
    reading below would be an artifact of an untouched buffer.
    """
    nx, ny, nz = int(lb.nx), int(lb.ny), int(lb.nz)
    rho = np.broadcast_to(rho_1d[:, None, None], (nx, ny, nz)).astype(np.float32)
    lb.rho.from_numpy(rho)
    lb.v.fill(0)
    solid = np.zeros((nx, ny, nz), dtype=np.float32)
    if solid_1d is not None:
        solid[:, 0, 0] = solid_1d
    lb.solid.from_numpy(solid)
    lb.init_kernel()
    lb._prepare_species_transport_step()
    grad = lb._species_capacity_grad.to_numpy()[:nx, :ny, :nz]
    column = grad[:, 0, 0, 0].astype(np.float64)
    assert float(np.abs(column).max()) > 1e-12, "capacity gradient never moved"
    return column


def test_capacity_gradient_closed_channel_is_exact_not_phantom_periodic():
    """The discriminating leg: a closed channel with a quadratic capacity must
    read the ANALYTIC derivative at every cell — centered inside, second-order
    three-point one-sided at the two faces (both exact for a quadratic).

    The pre-fix stencil wrapped out-of-range indices UNCONDITIONALLY, so the
    face cells read the OPPOSITE face: a phantom periodic flux worth ~amp/2 =
    5e-2 here, against the f32-floor exactness this leg demands (measured, scripts/experiments/lbm3d_capacity_gradient_stencil.py).
    Periodicity is a boundary fact, not an index fact."""
    n = 16
    lb, species = _solver(n=n, bc_type="wall", diffusion=0.05)
    i = np.arange(n, dtype=np.float64)
    rho = 1.3 + 0.1 * (i / (n - 1)) ** 2
    exact = 0.2 * i / (n - 1) ** 2
    grad = _capacity_grad_column(lb, rho)
    np.testing.assert_allclose(grad, exact, atol=1e-6, rtol=0)
    # Explicit phantom reference: what the unconditional wrap used to produce.
    phantom_lo = 0.5 * (rho[1] - rho[n - 1])
    phantom_hi = 0.5 * (rho[0] - rho[n - 2])
    assert abs(grad[0] - phantom_lo) > 1e-3, "face cell must not read the opposite face"
    assert abs(grad[-1] - phantom_hi) > 1e-3, "face cell must not read the opposite face"


def test_capacity_gradient_blocked_far_degrades_without_crossing_solids():
    """A solid neighbour removes stencil samples: the face cell falls back to the
    two-point one-sided difference (the far point is OUT of reach, never read
    across the solid), while a cell whose far sample is fluid still gets the
    second-order three-point form."""
    n = 16
    lb, species = _solver(n=n, bc_type="wall", diffusion=0.05)
    i = np.arange(n, dtype=np.float64)
    rho = 1.3 + 0.1 * (i / (n - 1)) ** 2
    solid = np.zeros(n)
    solid[2] = 1.0
    grad = _capacity_grad_column(lb, rho, solid_1d=solid)
    two_point_0 = float(rho[1] - rho[0])
    three_point_0 = float(0.5 * (-3 * rho[0] + 4 * rho[1] - rho[2]))
    np.testing.assert_allclose(grad[0], two_point_0, atol=1e-6, rtol=0)
    assert abs(grad[0] - three_point_0) > 1e-6, "i=0 must NOT reach across the solid"
    # i=3: left neighbour is the solid, right and far are fluid -> forward
    # three-point, exactly the analytic derivative.
    three_point_3 = float(0.5 * (-3 * rho[3] + 4 * rho[4] - rho[5]))
    np.testing.assert_allclose(grad[3], three_point_3, atol=1e-6, rtol=0)


def test_capacity_gradient_periodic_interior_baseline():
    """Periodic box: the centered difference stays exact on the interior.  The
    quadratic is NOT a periodic field, so the two seam cells legitimately wrap a
    discontinuity and carry no target (same adjudication as the probe)."""
    n = 16
    lb, species = _solver(n=n, bc_type="periodic", diffusion=0.05)
    i = np.arange(n, dtype=np.float64)
    rho = 1.3 + 0.1 * (i / (n - 1)) ** 2
    exact = 0.2 * i / (n - 1) ** 2
    grad = _capacity_grad_column(lb, rho)
    np.testing.assert_allclose(grad[1:-1], exact[1:-1], atol=1e-6, rtol=0)


# ── 3. boundaries ─────────────────────────────────────────────────────


def test_closed_walls_keep_every_inventory():
    """zeroGradient species faces on a wall box = conservative link bounce-back:
    no species may leave, and a uniform Y must stay uniform."""
    n = 12
    lb, species = _solver(n=n, bc_type="wall", diffusion=0.05)
    _initialize(lb, species, rho=1.0, a=0.2, b=0.1)
    assert all(sp.BC[face] == BC.zeroGradient
               for sp in species.values() for face in range(6))
    masses = {name: _inventory(lb, sp) for name, sp in species.items()}
    masses["N2"] = _inventory(lb, lb.inertSpecie)
    _steps(lb, 100)
    for name, sp in {**species, "N2": lb.inertSpecie}.items():
        drift = abs(_inventory(lb, sp) / masses[name] - 1.0)
        print("WALL_INVENTORY", name, drift)
        assert drift < 2e-4, (name, drift)
    assert float(np.abs(_y(lb, species, "A") - 0.2).max()) < 2e-4
    _assert_closure(lb, species)


def test_fixed_value_face_delivers_its_declared_composition():
    """The dedicated post-flow kernel must reconstruct rho*Y at the face from the
    CURRENT capacity, and sum(Y) = 1 must hold there (the inert is closure)."""
    composition = {"A": 0.25, "B": 0.15, "N2": 0.6}
    n = 12
    lb, species = _solver(n=n, bc_type="wall", diffusion=0.05,
                          fixed_composition=composition, fixed_face="left")
    _initialize(lb, species, rho=1.0, a=0.05, b=0.05)
    assert species["A"].BC[0] == BC.fixedValue
    _steps(lb, 40)
    face_y = {name: float(lb._logical_arr(sp.S)[0, :, :].astype(np.float64).mean())
              for name, sp in species.items()}
    face_y["N2"] = float(lb._logical_arr(lb.inertSpecie.S)[0, :, :]
                         .astype(np.float64).mean())
    print("FIXED_FACE_Y", face_y)
    for name, declared in composition.items():
        assert abs(face_y[name] - declared) < 5e-4, (name, face_y)
    # Interior, far from the face, is untouched by the stamp.
    assert abs(float(_y(lb, species, "A")[n // 2, 0, 0]) - 0.05) < 0.05
    _assert_closure(lb, species, atol=1e-4)


# ── 4. compiled-form gate (host-side, 2D parity) ──────────────────────


def test_direct_mode_mutation_cannot_desync_the_host_gates():
    """3D port of the 2D hardening (`test_direct_mode_mutation_cannot_desync_
    the_host_gates`): writing `species_diffusion_form` by hand must not
    silently turn off the gates the compiled kernels still need.

    The 3D hole (registered, status doc): the step gates used to
    read `_species_transport_net_active` — a plain attribute recomputed from
    the DECLARED form by `_refresh_species_mode_flags` — so a direct write
    plus any recompute path (porous injection, re-init) silently dropped the
    corruption net and the fixedValue reconstruction while the traced kernels
    kept mass_fraction semantics.  The fix = `_compiled_species_diffusion_form`
    latched at init_python/init_kernel; the step gates read it.
    """
    lb, species = _solver(n=6)
    _initialize(lb, species)
    assert lb._compiled_species_diffusion_form == "mass_fraction"
    assert lb.compiled_species_diffusion_form == "mass_fraction"
    lb.species_diffusion_form = "concentration"
    # the attribute lies; the property must not
    assert lb.compiled_species_diffusion_form == "mass_fraction"
    with pytest.raises(ValueError, match="before init_simulation"):
        lb.init_kernel()
    # Any recompute path flips the DECLARED-derived flags — ...
    lb._refresh_species_mode_flags()
    assert lb._species_transport_net_active is False
    # ... but step() keeps the COMPILED gates, so an open ledger still raises
    # (dS without its matching drho -> flag 4).
    species["A"].dS.fill(0.01)
    lb._species_transport_error[None] = 0
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()


def test_compiled_form_latch_covers_the_pure_flow_restart():
    """The latch is set for EVERY solver (not only transport ones) and the
    setter lock is the latch — not tLattice — so a checkpoint restart that
    restores tLattice>0 before init_simulation still passes init_python."""
    cfg = build_case(dim=3, nx=6, ny=4, nz=4, dx=1 / 6, dt=1 / 36,
                     name="mf3d_pure_flow_latch", chemistry=False,
                     temperature=False, viscosity=0.05,
                     bc=dict.fromkeys(FACES_3D, "periodic"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    lb = run_case(cfg, steps=0)
    lb.init_simulation()
    assert lb._compiled_species_diffusion_form == "concentration"
    assert lb.compiled_species_diffusion_form == "concentration"
    lb.tLattice = 37  # as a checkpoint restore would set it
    lb.init_python()  # must NOT raise on the re-entry
    lb.init_kernel()
    assert lb._compiled_species_diffusion_form == "concentration"


# ── 5. declared-contract rejections (raise before any stepping) ───────


def _open_outlet_cfg(name, driven=False, n=12, form="mass_fraction",
                     u_in=0.05, y_face=(0.0, 0.1, 0.9), fixed_face="left"):
    """Box with a flow OUTLET on the right face; species zeroGradient there
    (the open convective outflow).

    ``driven=True`` makes the left face a flow INLET carrying a `fixedValue`
    chemical composition — the sustained-throughflow channel (the all-wall box
    cannot hold a current: wall friction kills it on h²/ν ≈ 20 steps).  That
    channel used to fail-stop at step 3 with flags=32 (the inlet-face
    self-reference defect, fixed; see
    `test_open_inlet_fixed_value_keeps_populations_nonnegative`).
    """
    cfg = build_case(
        dim=3, nx=n, ny=4, nz=4, dx=1.0 / n, dt=1.0 / n**2,
        name=name, chemistry=True, temperature=True, viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"),
                         "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    # build_case declares no `units`, so the loader keeps the historical
    # lattice semantics — stated explicitly because `u_in` below is a LU value.
    cfg["basic"]["units"] = "lattice"
    cfg["boundaryCondition"]["right"] = dict(cfg["boundaryCondition"]["right"])
    cfg["boundaryCondition"]["right"]["flow"] = {"type": "outlet", "rho": 1.0}
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = form
    for face, entry in cfg["boundaryCondition"].items():
        entry.setdefault("chemical", {"type": "zeroGradient"})
    if driven:
        cfg["boundaryCondition"][fixed_face] = dict(
            cfg["boundaryCondition"][fixed_face])
        cfg["boundaryCondition"][fixed_face]["flow"] = {
            "type": "inlet", "velocity": [u_in, 0.0, 0.0], "rho": 1.0}
        cfg["boundaryCondition"][fixed_face]["chemical"] = {
            "type": "fixedValue", "A": y_face[0], "B": y_face[1],
            "N2": y_face[2]}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == form
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def test_open_outlet_zero_gradient_rest_uniform_is_a_fixed_point():
    """The open convective outlet must be TRANSPARENT at rest: a uniform Y on
    quiescent flow keeps every inventory and composition.  The ax lesson this
    leg pins: bare open faces at rest act as false sinks (tracer I/I0 drifted
    to 0.94 within 400 steps in the ax probe) — the D3Q7 rebuild returns the
    exact missing w_miss share (rest-exact: arrived = C·(1−w_miss) → capacity
    = C → rebuilt slot = w_miss·C)."""
    n = 12
    lb, species = _open_outlet_cfg("mf3d_open_rest", n=n)
    _initialize(lb, species, rho=1.0, a=0.2, b=0.1)
    masses = {name: _inventory(lb, sp) for name, sp in species.items()}
    masses["N2"] = _inventory(lb, lb.inertSpecie)
    _steps(lb, 200)
    for name, sp in {**species, "N2": lb.inertSpecie}.items():
        drift = abs(_inventory(lb, sp) / masses[name] - 1.0)
        print("OPEN_REST_INVENTORY", name, drift)
        assert drift < 2e-4, (name, drift)
    deviation = float(np.abs(_y(lb, species, "A") - 0.2).max())
    print("OPEN_REST_Y_DRIFT", deviation)
    assert deviation < 2e-4, deviation
    _assert_closure(lb, species)


def test_open_outlet_flushes_tracer_at_the_claimed_advective_rate():
    """Sustained throughflow (inlet u=0.05 with a clean carrier) carrying a
    uniform tracer A out of the open outlet, judged by INVENTORY against the
    residence time the measured face velocity implies.

    Un-xfailed (interior-upwind rebuild); re-adjudicated the same
    day to the ANTI-SYMMETRIC NEE rebuild — the mirror of this cell's own
    outgoing population, which keeps the interior diffusive flux flowing out
    (the extrapolated-ghost oracle contract) WITHOUT the neighbour-fneq
    upstream import that made the first NEE variant concentrate the tracer at
    the outlet (I/I0 0.735 vs ~0.43 advective).  The ax
    discipline is what makes this an acceptance leg rather than a description:
    a face reading can claim an export that never happened, so the arbiter is
    the inventory, compared against a *time scale* — never against a
    difference of two large flux terms (the measurement floors that make that
    identity unusable here are recorded in the retired xfail reason and in the
    round notes)."""
    n = 12
    u_in = 0.05
    lb, species = _open_outlet_cfg("mf3d_open_flush", driven=True, n=n,
                                   u_in=u_in, y_face=(0.0, 0.1, 0.9))
    _initialize(lb, species, rho=1.0, a=0.4, b=0.1)
    # Pre-develop the current: from rest the viscous startup takes ~H^2/nu =
    # 320 steps on this box, which would dominate the 199-step window and make
    # the effective advection far below the measured u (: starting
    # from rest retained 0.638 against a 0.145 advective-diffusive reference).
    lb.v.from_numpy(np.broadcast_to(
        np.array([u_in, 0.0, 0.0], dtype=np.float32), (n, 4, 4, 3)).copy())
    a = species["A"]
    i0 = _inventory(lb, a)
    steps = int(0.83 * n / u_in)          # 0.83 residence times at the inlet u

    # Oracle: 2-D (x, y) advection-diffusion in lattice units driven by the
    # MEASURED per-row velocities.  A 1-D plug reference is WRONG on this
    # fixture: the 4x4 cross-section has a 2x2 fast core (u = u_in) with
    # no-slip wall lanes at ~0, and the row-mixing time H^2/D = 320 steps far
    # exceeds the 199-step window — the slow lanes legitimately keep their
    # tracer (measured: a plug-flow reference under-predicts
    # retention by ~4x and made a CORRECT outlet look defective).  D_lu equals
    # the configured 0.05 (dt = dx^2); clean inlet (Dirichlet), and the
    # outflow is the finite-volume flux with a LINEARLY EXTRAPOLATED ghost —
    # i.e. the interior diffusive flux passes through the open face, which is
    # exactly the contract of the anti-symmetric NEE rebuild .
    # z assumed symmetric (row means).
    ny = 4
    c = np.full((n, ny), 0.4)
    u_rows = np.full(ny, u_in)            # replaced by the sampled profile
    u_samples = []
    D_lu = 0.05

    def oracle_reference():
        cc = c.copy()
        for _ in range(steps):
            # per-row FV fluxes: upwind advection + central diffusion
            flux = np.zeros((n + 1, ny))
            flux[1:n] = u_rows[None, :] * cc[:-1] + D_lu * (cc[:-1] - cc[1:])
            flux[0] = D_lu * (0.0 - cc[0])           # clean-gas reservoir
            flux[n] = u_rows * cc[-1] + D_lu * (cc[-1] - cc[-2])
            cc = cc - (flux[1:] - flux[:-1])
            # row mixing (y diffusion), then the Dirichlet inlet
            cc = cc + D_lu * (np.roll(cc, 1, axis=1) - 2 * cc
                              + np.roll(cc, -1, axis=1))
            cc[0, :] = 0.0
        return float(cc.sum() / (0.4 * n * ny))

    for step in range(1, steps + 1):
        lb.step()
        assert int(lb._species_transport_error[None]) == 0, step
        if step % 10 == 0:
            v = lb._logical_arr(lb.v)
            u_rows += (v[2:-2, :, :, 0].mean(axis=(0, 2)) - u_rows) / (step / 10)
            u_samples.append(v[2:-2, :, :, 0].mean(axis=(0, 2)).copy())
    reference = oracle_reference()

    ratio = _inventory(lb, a) / i0
    front = _y(lb, species, "A")[:, 1:-1, 1:-1].mean(axis=(1, 2))
    negatives = sum(int((lb._logical_arr(a.g_comp[q]) < 0.0).sum())
                    for q in range(7))
    v = lb._logical_arr(lb.v)
    print("OPEN_FLUSH ratio", ratio, "reference", reference, "steps", steps,
          "negative_A_slots", negatives)
    print("OPEN_FLUSH u_rows", np.array2string(u_rows, precision=4))
    print("OPEN_FLUSH front", np.array2string(front, precision=4),
          "u_inlet", float(v[0, 1:-1, 1:-1, 0].mean()),
          "u_outlet", float(v[-1, 1:-1, 1:-1, 0].mean()))
    # The band covers the z-averaging of the oracle and the sampled-profile
    # lag; it is NOT tight enough to pass a re-importing outlet (the NEE
    # extrapolation measured 0.735 against this same reference class).
    assert abs(ratio - reference) < 0.15, (ratio, reference)
    assert front[-1] <= 0.45, front[-1]   # an open outlet must not concentrate
    # Composition closure WITHOUT the per-cell g<->S identity at the driven
    # inlet column: the prescribed-characteristic stamp (0bfc759d) runs AFTER
    # the macro, so inlet cells carry the stamped inflow slot in g that the
    # recovered S does not know about until the next macro (documented
    # ordering; the identity holds at macro time — verified by the inlet-fix
    # leg's own checks).
    for sp in species.values():
        s = lb._logical_arr(sp.S).astype(np.float64)
        assert np.isfinite(s).all() and s.min() > -1e-9
    total = sum(lb._logical_arr(sp.S).astype(np.float64)
                for sp in species.values())
    total = total + lb._logical_arr(lb.inertSpecie.S).astype(np.float64)
    np.testing.assert_allclose(total[1:], 1.0, rtol=0, atol=1e-4)


def test_open_inlet_fixed_value_uses_the_prescribed_characteristic():
    """DEFECT GATE (registered, fixed the same day).

    `fixedValue` on a flow INLET face used to fail-stop at step 3 with
    flags=32 (a negative single population).  Mechanism: the all-7 NEE stamp
    reads `snapshot[neighbour]`, and one step after the first stamp that
    neighbour's incoming slot IS the population this very face wrote — so with
    a clean inlet (declared Y_A = 0) against an interior at Y_A = 0.4 the
    reconstruction degenerates to `0 + snapshot_nb[q] − geq(q, phi_nb, u_nb)`
    ≈ −w·phi_nb, i.e. −4.68e-02 measured at the face cell, slot q=1.  It is
    also physically wrong: at an inflow face the incoming population is
    PRESCRIBED (the entering fluid carries the declared composition), it is
    not extrapolated from the interior.

    The fix rebuilds ONLY `D3Q7_SCALAR_INFLOW[face]` at the declared
    composition and leaves the six arrived slots as streamed.  These legs pin
    both halves: positivity/no-fail-stop, the exact prescribed-characteristic
    value against an independently computed equilibrium, the survived
    outflow information in the arrived slots, and the physical consequence
    (a clean inlet dilutes the tracer)."""
    n = 12
    lb, species = _open_outlet_cfg("mf3d_inlet_fix", driven=True, n=n,
                                   u_in=0.05, y_face=(0.0, 0.1, 0.9))
    _initialize(lb, species, rho=1.0, a=0.4, b=0.1)
    # the declared face value must actually be the clean-carrier one
    assert abs(float(lb._logical_arr(species["A"].s_BC)[0])) < 1e-12

    a = species["A"]
    i0 = _inventory(lb, a)
    for step in range(1, 201):
        lb.step()                      # raises RuntimeError on any flag
        assert int(lb._species_transport_error[None]) == 0, step
        for sp in species.values():
            for q in range(7):
                arr = lb._logical_arr(sp.g_comp[q])
                assert float(arr.min()) >= -1e-9, (step, sp.name, q,
                                                   float(arr.min()))

    # ── the prescribed characteristic, exactly ──
    # geq(q, C, u) = w_q·C·(1 + 4eu + 8eu² − 2u²) vanishes IDENTICALLY when the
    # declared capacity C = rho·Y_face is zero, whatever the face velocity is —
    # so a clean inlet is checkable without knowing which rho/v instant the
    # stamp read (the registered pre-NEE ordering).  The point: the inflow
    # carries NO A, however much A sits one cell inside.
    g_in = np.asarray(lb._logical_arr(a.G_comp[1])[0], dtype=np.float64)
    np.testing.assert_allclose(g_in, np.zeros_like(g_in), rtol=0, atol=1e-12)

    # ── the arrived slots keep the outflow information (not snapped) ──
    # If the face were re-equilibrated to the declared state (the old all-7
    # semantics), every slot at x=0 would read the declared composition.
    y_face = float(_y(lb, species, "A")[0].mean())
    assert y_face > 1e-3, (
        "the interior's arriving populations were overwritten by the face "
        "value — the open inlet would then be a wall, not an inflow", y_face)

    # ── physics: a clean inlet dilutes the tracer ──
    ratio = _inventory(lb, a) / i0
    print("INLET_FIX_DILUTION", ratio, "face Y_A", y_face)
    assert ratio < 0.95, ratio

    # ── closure, split by ρ vintage ──
    # `_ab_macro_scalar_dense` recovers S with the PRE-NEE rho, while the readable
    # rho is the one `sync_macro_from_f` left at the end of the step (the
    # registered 3D ordering difference from 2D, which stamps after the flow
    # NEE).  On a quiescent or closed box that gap is under the f32 floor and
    # `_assert_closure` passes as-is; a DRIVEN open channel is the first
    # fixture where it is measurable — so the invariant is asserted where it
    # must hold exactly (interior cells, no BC writer touched them) and
    # reported where the two vintages legitimately differ (the two open planes).
    rho = lb._logical_arr(lb.rho).astype(np.float64)
    total = np.zeros_like(rho)
    interior = np.ones_like(rho, dtype=bool)
    interior[0] = False
    interior[-1] = False
    worst_interior = 0.0
    worst_face = 0.0
    for sp in species.values():
        y = lb._logical_arr(sp.S).astype(np.float64)
        phi = sum(lb._logical_arr(sp.g_comp[q]).astype(np.float64)
                  for q in range(7))
        total += y
        rel = np.abs(rho * y - phi) / np.maximum(np.abs(phi), 1e-12)
        worst_interior = max(worst_interior, float(rel[interior].max()))
        worst_face = max(worst_face, float(rel[~interior].max()))
    np.testing.assert_allclose(
        total + lb._logical_arr(lb.inertSpecie.S).astype(np.float64), 1.0,
        rtol=0, atol=2e-5)
    # The "interior" bound is NOT a BC-free region here: with ny = nz = 4 every
    # cell sits within one lattice spacing of a no-slip wall, and the step-tail
    # flow NEE + `sync_macro_from_f` re-derives rho over the whole domain, so
    # the recovery rho and the readable rho differ everywhere the wall
    # correction reached.  Measured: 2.51e-03 interior vs 4.99e-02 on the two
    # open planes (the gap is ~0 on a quiescent/closed box — which is why the
    # closed legs assert 3e-5 exactly).
    print("RHO_VINTAGE_GAP interior", worst_interior, "open planes", worst_face)
    assert worst_interior < 5e-3, worst_interior
    assert worst_face < 0.10, worst_face


def test_open_outlet_contract_no_slip_still_rejected():
    """Contract re-adjudication : zeroGradient on a flow OUTLET is
    the implemented open convective outflow (accept leg); noSlip on an open
    face stays rejected (a population reflect is meaningless there)."""
    from LBM.util.flag import BC_FLOW

    lb, _ = _open_outlet_cfg("mf3d_open_accept")
    assert any(sp.BC[1] == BC.zeroGradient for sp in lb.species if not sp.fix)
    lb.init_python()  # must NOT raise
    lb.init_kernel()

    cfg = build_case(dim=3, nx=6, ny=4, nz=4, dx=1 / 6, dt=1 / 36,
                     name="mf3d_open_noslip", chemistry=True, temperature=True,
                     viscosity=0.05, bc=dict.fromkeys(FACES_3D, "wall"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["chemicalProperties"]["diffusionForm"] = "mass_fraction"
    cfg["chemicalProperties"]["inertSpecie"] = "N2"
    cfg["chemicalProperties"]["reactions"] = []
    lb2 = run_case(cfg, steps=0)
    lb2.bc[1] = BC_FLOW.outlet
    for sp in lb2.species:
        if not sp.fix:
            sp.BC[1] = BC.noSlip
    with pytest.raises(ValueError, match="closed wall"):
        lb2.init_python()


# ── 6. declared-contract rejections (raise before any stepping) ───────


def test_species_periodic_must_match_flow_periodic():
    """A periodic species face against a non-periodic flow face is a silent
    mass sink in this form -> rejected at init, not quietly reconciled."""
    from LBM.util.flag import BC_FLOW

    cfg = build_case(dim=3, nx=6, ny=4, nz=4, dx=1 / 6, dt=1 / 36,
                     name="mf3d_contract", chemistry=True, temperature=True,
                     viscosity=0.05,
                     bc=dict.fromkeys(FACES_3D, "periodic"))
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["chemicalProperties"]["diffusionForm"] = "mass_fraction"
    cfg["chemicalProperties"]["inertSpecie"] = "N2"
    cfg["chemicalProperties"]["reactions"] = []
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == "mass_fraction"
    lb.bc[1] = BC_FLOW.wall  # species faces stay periodic (right face)
    with pytest.raises(ValueError, match="periodic faces must match"):
        lb.init_python()


# `test_open_zero_gradient_face_is_rejected` (outlet+zeroGradient raise) was
# re-adjudicated: the combination is now the implemented open
# convective outflow — see section 5's accept/noSlip legs.
