"""Real CPU 2D AB BGK mass-fraction transport; run this module serially.

Only scalar kernels evolve prescribed rho/u: a full fluid step would turn a
nonuniform resting density into a pressure-driven flow. All errors below are
against continuum solutions or an independent spectral PDE reference, not a
second implementation of the proposed collision correction. No import-time JIT.
"""

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.util.constant import OMEGA_SCALAR_MAX
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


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


def _solver(n=16, ny=4, diffusion=0.05, form="mass_fraction", periodic=True, diffusion_b=None,
            fixed_composition=None):
    # dx=1/n, dt=dx^2: physical D equals lattice D and refinement is diffusive.
    cfg = build_case(
        dim=2, nx=n, ny=ny, dx=1.0 / n, dt=1.0 / n**2,
        name="ab_bgk_mass_fraction", chemistry=True, temperature=False,
        viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up"),
                         "periodic" if periodic else "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": diffusion}
    chemical["species"] = {name: deepcopy(template) for name in ("N2", "A", "B")}
    if diffusion_b is not None:
        chemical["species"]["B"]["diffusitivity"]["value"] = diffusion_b
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = form
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic" if periodic else "zeroGradient"}
        if fixed_composition is not None:
            face["chemical"] = {"type": "fixedValue", **fixed_composition}
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == form
    assert lb.streaming_model == STREAMING_MODEL.AB
    assert lb.collision_model == COLLISION_MODEL.BGK
    assert not lb.temperature
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def _initialize(lb, species, rho=1.3, a=0.2, b=0.1, velocity=None):
    shape = lb.rho.to_numpy().shape

    def full(value):
        return np.array(np.broadcast_to(value, shape), dtype=np.float32)

    lb.rho.from_numpy(full(rho))
    lb.v.fill(0)
    if velocity is not None:
        lb.v.from_numpy(np.asarray(velocity, dtype=np.float32))
    lb.solid.fill(0)
    species["A"].S.from_numpy(full(a))
    species["B"].S.from_numpy(full(b))
    lb.inertSpecie.S.from_numpy(full(1.0 - full(a) - full(b)))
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


def _mass(lb, sp):
    return np.sum(lb.rho.to_numpy().astype(np.float64) * sp.S.to_numpy(), dtype=np.float64)


def _assert_closure(lb, species, masses):
    rho = lb.rho.to_numpy().astype(np.float64)
    total = np.zeros_like(rho)
    for name, sp in species.items():
        scalar = sp.S.to_numpy()
        assert np.isfinite(scalar).all() and scalar.min() >= 0
        phi = sum(f.to_numpy().astype(np.float64) for f in sp.g_comp)
        np.testing.assert_allclose(rho[..., 0] * scalar[..., 0], phi,
                                   rtol=3e-6, atol=3e-7)
        np.testing.assert_allclose(_mass(lb, sp), masses[name], rtol=2e-5, atol=2e-6)
        total += scalar
    inert = lb.inertSpecie.S.to_numpy()
    assert np.isfinite(inert).all() and inert.min() >= 0
    if lb.compiled_species_diffusion_form == "concentration":
        # The concentration form transports every species on its own book, so
        # the mixture no longer partitions rho exactly: the residue is the
        # missing diffusive correction velocity (audit F4), bounded here while
        # the per-species mass checks above/below stay strict.
        assert np.max(np.abs(inert + total - 1)) < 1e-4
    else:
        np.testing.assert_allclose(inert + total, 1, rtol=0, atol=4e-7)
    np.testing.assert_allclose(_mass(lb, lb.inertSpecie), masses["N2"],
                               rtol=2e-5, atol=2e-6)


def _masses(lb, species):
    return {name: _mass(lb, sp) for name, sp in
            {**species, "N2": lb.inertSpecie}.items()}


def test_resting_uniform_y_variable_density_grid_convergence():
    """Same physical time t=1/4; L2(Y-Y0) must vanish under 16/32/64 refinement."""
    errors = []
    for n in (16, 32, 64):
        lb, species = _solver(n=n)
        x = np.arange(n)[:, None, None] / n
        rho = 1.3 + 0.2 * np.cos(2 * np.pi * x)
        _initialize(lb, species, rho=rho)
        frozen_rho = lb.rho.to_numpy().copy()
        masses = _masses(lb, species)
        _scalar_steps(lb, n * n // 4)
        error = float(np.sqrt(np.mean((species["A"].S.to_numpy() - 0.2)**2)))
        print("REST_GRID", n, "L2", error, "MASS_REL", _mass(lb, species["A"]) / masses["A"] - 1)
        np.testing.assert_array_equal(lb.rho.to_numpy(), frozen_rho)
        np.testing.assert_array_equal(lb.v.to_numpy(), 0)
        _assert_closure(lb, species, masses)
        error = float(np.sqrt(np.mean((species["A"].S.to_numpy() - 0.2)**2)))
        errors.append(error)
    # An exactly well-balanced future scheme is allowed; ignore float32 floor.
    orders = [np.log2(max(a, 2e-7) / max(b, 2e-7))
              for a, b in zip(errors, errors[1:])]
    print("REST_UNIFORM_Y_L2", errors, "ORDERS", orders)
    assert errors[-1] < 1e-4, errors
    for coarse, fine in zip(errors, errors[1:]):
        assert fine <= max(0.45 * coarse, 2e-7), errors


def test_constant_density_concentration_and_mass_fraction_agree():
    """Separate runtimes prevent ti.static mode changes after compilation."""
    snapshots = []
    for form in ("concentration", "mass_fraction"):
        lb, species = _solver(n=24, form=form)
        x = np.arange(24)[:, None, None] / 24
        velocity = np.zeros(lb.v.to_numpy().shape, dtype=np.float32)
        velocity[..., 0] = 0.035
        _initialize(lb, species, a=0.2 + 0.04 * np.cos(2 * np.pi * x),
                    b=0.12 + 0.02 * np.sin(4 * np.pi * x), velocity=velocity)
        masses = _masses(lb, species)
        _scalar_steps(lb, 80)
        _assert_closure(lb, species, masses)
        snapshots.append({name: sp.S.to_numpy().copy() for name, sp in species.items()})
    for name in snapshots[0]:
        np.testing.assert_allclose(snapshots[0][name], snapshots[1][name],
                                   rtol=3e-6, atol=4e-7)


@pytest.mark.parametrize("diffusion", [0.05, 0.001], ids=["uncapped", "capped"])
@pytest.mark.parametrize("speed", [0.0, 0.03], ids=["diffusion", "advection"])
def test_sine_decay_and_constant_velocity_phase(diffusion, speed):
    """Measure D and phase between two times, excluding equilibrium startup."""
    n = 32
    lb, species = _solver(n=n, diffusion=diffusion)
    x = np.arange(n)[:, None, None]
    velocity = np.zeros(lb.v.to_numpy().shape, dtype=np.float32)
    velocity[..., 0] = speed
    _initialize(lb, species, a=0.2 + 0.04 * np.cos(2 * np.pi * x / n),
                velocity=velocity)
    masses = _masses(lb, species)
    k = 2 * np.pi / n

    def mode():
        profile = species["A"].S.to_numpy().mean(axis=(1, 2))
        return np.mean((profile - profile.mean()) * np.exp(-1j * k * np.arange(n)))

    _scalar_steps(lb, 64)
    c0 = mode()
    duration = 256
    _scalar_steps(lb, duration)
    c1 = mode()
    effective_d = max(diffusion, (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0)
    measured_d = -np.log(abs(c1 / c0)) / (k * k * duration)
    phase_error = np.angle(c1 / c0 * np.exp(1j * k * speed * duration))
    print("SINE_METRICS", diffusion, speed, effective_d, measured_d, phase_error)
    assert abs(measured_d / effective_d - 1) < 0.01
    assert abs(phase_error) < 0.025
    _assert_closure(lb, species, masses)


def _spectral_shear_reference(initial, velocity_x, diffusion, duration, dt=0.25):
    """Independent RK4 for dY/dt=-u(y)*dY/dx+D*laplacian(Y), lattice units."""
    nx, ny = initial.shape
    kx = 2 * np.pi * np.fft.fftfreq(nx)[:, None]
    ky = 2 * np.pi * np.fft.fftfreq(ny)[None, :]

    def rhs(y):
        spectrum = np.fft.fft2(y)
        dx = np.fft.ifft2(1j * kx * spectrum).real
        laplace = np.fft.ifft2(-(kx * kx + ky * ky) * spectrum).real
        return -velocity_x * dx + diffusion * laplace

    y = initial.astype(np.float64).copy()
    for _ in range(round(duration / dt)):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


def test_variable_velocity_shear_has_bounded_continuum_error():
    """Divergence-free variable u avoids an inconsistent frozen-density fixture."""
    n, duration, diffusion = 32, 96, 0.05
    lb, species = _solver(n=n, ny=n, diffusion=diffusion)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    initial = 0.2 + 0.04 * np.cos(2 * np.pi * x / n)
    ux = 0.04 * np.sin(2 * np.pi * y / n)
    velocity = np.zeros(lb.v.to_numpy().shape, dtype=np.float32)
    velocity[:, :, 0, 0] = ux
    _initialize(lb, species, a=initial[..., None], velocity=velocity)
    masses = _masses(lb, species)
    _scalar_steps(lb, duration)
    reference = _spectral_shear_reference(initial, ux, diffusion, duration)
    refined = _spectral_shear_reference(initial, ux, diffusion, duration, dt=0.125)
    np.testing.assert_allclose(reference, refined, rtol=0, atol=1e-9)
    actual = species["A"].S.to_numpy()[..., 0]
    relative_l2 = np.linalg.norm(actual - refined) / np.linalg.norm(refined - refined.mean())
    print("SHEAR_RELATIVE_L2", relative_l2)
    assert relative_l2 < 0.04
    assert np.linalg.norm(actual - initial) > 0.05
    np.testing.assert_array_equal(lb.v.to_numpy(), velocity)
    _assert_closure(lb, species, masses)


@ti.kernel
def _read_density_gradient(lb: ti.template(), output: ti.template()):
    for i in ti.grouped(lb.rho):
        output[i] = lb._species_density_gradient(i)


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "one-sided"])
def test_density_gradient_faces_and_solid_neighbors(periodic):
    lb, species = _solver(n=8, ny=6, periodic=periodic)
    x, y = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
    if periodic:
        rho = 1.3 + 0.1 * np.sin(2 * np.pi * x / 8) + 0.05 * np.cos(2 * np.pi * y / 6)
    else:
        rho = 1.3 + 0.02 * x + 0.03 * y
    _initialize(lb, species, rho=rho[..., None])
    output = ti.Vector.field(3, ti.f32, shape=lb.rho.shape)
    # Evaluate reference using the f32 samples that the real kernel reads.
    rho = lb.rho.to_numpy()[..., 0].astype(np.float64)
    for with_solids in (False, True):
        solid = np.zeros((8, 6, 1), dtype=np.float32)
        if with_solids:
            solid[2, 2, 0] = solid[4, 2, 0] = 1  # isolated x at (3,2)
            solid[7, 1, 0] = 1  # wrapped solid at left face
            solid[1, 4, 0] = 1  # one valid neighbor
        lb.solid.from_numpy(solid)
        _read_density_gradient(lb, output)
        expected = np.zeros((8, 6, 1, 3))
        for ix in range(8):
            for iy in range(6):
                for axis, size in enumerate((8, 6)):
                    neighbors = []
                    for direction in (-1, 1):
                        pos = [ix, iy]
                        pos[axis] += direction
                        valid = 0 <= pos[axis] < size
                        if periodic:
                            pos[axis] %= size
                            valid = True
                        neighbors.append(rho[tuple(pos)] if valid and solid[tuple(pos) + (0,)] < 1 else None)
                    left, right = neighbors
                    if left is not None and right is not None:
                        value = (right - left) / 2
                    elif right is not None:
                        value = right - rho[ix, iy]
                    elif left is not None:
                        value = rho[ix, iy] - left
                    else:
                        value = 0
                    if (left is None) != (right is None):
                        direction = 1 if right is not None else -1
                        far = [ix, iy]
                        far[axis] += 2 * direction
                        valid = 0 <= far[axis] < size
                        if periodic:
                            far[axis] %= size
                            valid = True
                        if valid and solid[tuple(far) + (0,)] < 1 and far[axis] != (ix, iy)[axis]:
                            near = right if direction == 1 else left
                            value = direction * (-3 * rho[ix, iy] + 4 * near - rho[tuple(far)]) / 2
                    expected[ix, iy, 0, axis] = value
        fluid = solid[..., 0] < 1
        np.testing.assert_allclose(output.to_numpy()[fluid], expected[fluid], rtol=0, atol=2e-7)


def test_one_sided_quadratic_density_and_short_stencil_fallback():
    errors = []
    for n in (8, 16):
        lb, species = _solver(n=n, ny=4, periodic=False)
        x = np.arange(n)[:, None, None] / (n - 1)
        _initialize(lb, species, rho=1.3 + 0.1 * x**2)
        output = ti.Vector.field(3, ti.f32, shape=lb.rho.shape)
        _read_density_gradient(lb, output)
        derivative = output.to_numpy()[:, 1, 0, 0] * (n - 1)
        exact = 0.2 * x[:, 0, 0]
        np.testing.assert_allclose(derivative, exact, atol=6e-6, rtol=0)
        errors.append(float(np.max(np.abs(derivative - exact))))
        lb.solid[2, 1, 0] = 1.0  # No second fluid neighbor: first-order fallback.
        _read_density_gradient(lb, output)
        boundary = output.to_numpy()[0, 1, 0, 0] * (n - 1)
        np.testing.assert_allclose(boundary, 0.1 / (n - 1), atol=3e-6, rtol=0)
    print("SECOND_ORDER_QUADRATIC_ERRORS", errors)


@pytest.mark.parametrize("periodic", [True, False])
def test_impermeable_solid_and_outer_faces_preserve_inventory(periodic):
    lb, species = _solver(n=8, ny=6, periodic=periodic)
    x = np.arange(8)[:, None, None]
    _initialize(lb, species, rho=1.3 + 0.03 * x,
                a=0.2 + 0.01 * np.cos(2 * np.pi * x / 8))
    solid = np.zeros(lb.rho.shape, dtype=np.float32)
    solid[7, 1:5, 0] = 1  # Includes a solid across the periodic x face.
    solid[3, 2:4, 0] = 1
    lb.solid.from_numpy(solid)
    mask = solid[..., 0] < 1
    initial = {}
    for name, sp in species.items():
        for field in sp.g_comp:
            values = field.to_numpy()
            values[~mask] = 0
            field.from_numpy(values)
        initial[name] = sum(np.sum(f.to_numpy()[mask], dtype=np.float64) for f in sp.g_comp)
    _scalar_steps(lb, 40)
    for name, sp in species.items():
        mass = sum(np.sum(f.to_numpy()[mask], dtype=np.float64) for f in sp.g_comp)
        np.testing.assert_allclose(mass, initial[name], rtol=1e-5, atol=2e-6)
    assert np.min(lb.inertSpecie.S.to_numpy()[..., 0][mask]) >= 0


def test_inlet_face_fixed_value_prescribes_the_incoming_characteristic():
    """DEFECT GATE, 2D twin of the LBM3D leg of the same name .

    `fixedValue` on a flow INLET face used to poison the populations from the
    very first step: the all-N NEE stamp reads the neighbour's non-equilibrium,
    and one step after the first stamp that neighbour's incoming slot IS the
    population this face wrote — with a clean carrier at the inlet (declared
    Y_A = 0 against an interior at Y_A = 0.4) the reconstruction collapses to
    −w·phi_neighbour.  Measured on the pre-fix tree (isolation @39be68de,
    `scripts/experiments/lbm3d_inlet_fixed_face_probe.py mf2d`): flags=32 at
    **step 1**, −1.58e-04 at cell (0,1).

    It must run through the real `step()` — the stamp lives in `_step_ab`
    (LBM2D/_evolution.py:377), so this module's frozen-flow helper pair
    (`step_ab_scalar_sources` + `step_ab_macro_scalar`) skips it entirely: the
    first version of this leg "passed" its positivity loop while never
    exercising the closure at all.

    Fixed by writing only `D2Q5_INFLOW[face]` at the declared capacity and
    leaving the arrived slots as streamed.  Registered as still open (NOT
    caused by this closure, reproduced on the baseline tree): the 2D
    inlet+outlet channel with `fixedValue` faces destabilises later —
    flags=32 at step 34 on the pre-fix tree with ZERO face contrast, at step
    36 here — see the handover ledger.
    """
    n, ny = 12, 6
    lb, species = _solver(n=n, ny=ny, periodic=False)
    a = species["A"]
    lb.bc[0] = BC_FLOW.inlet
    for name, y in (("A", 0.0), ("B", 0.1), ("N2", 0.9)):
        lb.set_specie_BC(name, 0, BC.fixedValue)
        lb.set_specie_BC_value(name, 0, y)
    lb.init_python()          # re-validates the completed face configuration
    lb.init_kernel()
    velocity = np.zeros(lb.v.to_numpy().shape, dtype=np.float32)
    velocity[:, :, 0, 0] = 0.05
    _initialize(lb, species, rho=1.0, a=0.4, b=0.1, velocity=velocity)
    i0 = _mass(lb, a)

    for step in range(1, 11):
        lb.step()                      # raises RuntimeError on any flag
        assert int(lb._species_transport_error[None]) == 0, step
        for sp in species.values():
            for q in range(5):
                arr = sp.g_comp[q].to_numpy().astype(np.float64)
                assert float(arr.min()) >= -1e-9, (step, sp.name, q,
                                                   float(arr.min()))

    # the incoming slot of the inlet column carries NO A: geq(1, rho*0, u) = 0
    # identically, whatever the face velocity is.
    g_in = np.asarray(lb._logical_arr(a.G_comp[1])[0, :], dtype=np.float64)
    np.testing.assert_allclose(g_in, np.zeros_like(g_in), rtol=0, atol=1e-12)

    # the arrived slots keep the interior information (not snapped to the
    # declared state, which would make the inlet a wall)
    y_face = float(a.S.to_numpy()[0, :].mean())
    print("2D_INLET_FACE_Y", y_face, "DILUTION", _mass(lb, a) / i0)
    assert y_face > 1e-3, y_face
    assert _mass(lb, a) / i0 < 0.995, _mass(lb, a) / i0


def test_open_zero_gradient_face_is_rejected_at_the_seeding_entry():
    """An open zeroGradient/noSlip face needs the conservative link bounce-back,
    which only exists against a closed wall — so the face contract is refused
    before any distribution is (re)seeded.

    Re-adjudicated: this leg used to assert the raise from `step`.
    LBM2D deliberately keeps the form/contract validation in `init_python` /
    `init_kernel` and NOT in `step()` ("re-running it every step costs Python
    loops plus a device scalar read with no added safety — the config cannot
    change after kernels compile", `_evolution.py` step NOTE), and the same
    expectation fails identically on the HEAD tree (2 failed / 31 passed,
    "DID NOT RAISE") ⇒ a stale test, not a solver regression.  The gate being
    pinned here is the real one: `init_kernel` re-validates and refuses, and it
    refuses BEFORE `_init_distribution_kernel` touches any population."""
    lb, species = _solver(n=6, periodic=False)
    _initialize(lb, species)
    lb.bc[1] = BC_FLOW.outlet
    for sp in lb.species:
        sp.BC[1] = BC.zeroGradient
    before = species["A"].g_comp[0].to_numpy().copy()
    with pytest.raises(ValueError, match="closed wall"):
        lb.init_kernel()
    np.testing.assert_array_equal(species["A"].g_comp[0].to_numpy(), before)


def test_public_reinitialization_recovers_sticky_source_failure():
    lb, species = _solver(n=6)
    _initialize(lb, species)
    species["A"].dS.fill(0.01)
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()
    lb.init_simulation()
    assert int(lb._species_transport_error[None]) == 0
    lb.step()
    assert int(lb._species_transport_error[None]) == 0


def test_public_wall_step_preserves_inventory():
    lb, species = _solver(n=8, ny=6, periodic=False)
    x = np.arange(8)[:, None, None]
    _initialize(lb, species, rho=1.0, a=0.2 + 0.03 * np.cos(2 * np.pi * x / 8))
    masses = _masses(lb, species)
    for _ in range(16):
        lb.step()
    _assert_closure(lb, species, masses)


def test_config_fixed_composition_public_step():
    values = {"A": 0.25, "B": 0.15, "N2": 0.6}
    lb, species = _solver(n=6, ny=6, periodic=False, fixed_composition=values)
    _initialize(lb, species, rho=1.3)
    for name, sp in species.items():
        np.testing.assert_allclose(sp.s_BC.to_numpy(), values[name])
    for _ in range(3):
        lb.step()
    for name, sp in species.items():
        y = sp.S.to_numpy()[..., 0]
        np.testing.assert_allclose(y[[0, -1], :], values[name], atol=4e-7)
        np.testing.assert_allclose(y[:, [0, -1]], values[name], atol=4e-7)
        phi = sum(f.to_numpy() for f in sp.g_comp)
        np.testing.assert_allclose(phi, lb.rho.to_numpy()[..., 0] * y, atol=4e-7)


def test_fixed_composition_invalid_sum_fails_during_app_loading():
    with pytest.raises(ValueError, match="summing to one"):
        _solver(n=6, periodic=False, fixed_composition={"A": 0.2, "N2": 0.9})


def test_public_init_specie_synchronizes_rhoy_buffers():
    lb, species = _solver(n=6)
    _initialize(lb, species, rho=1.7)
    lb.init_specie("A", 0.23)
    sp = species["A"]
    for g, big_g in zip(sp.g_comp, sp.G_comp):
        np.testing.assert_array_equal(g.to_numpy(), big_g.to_numpy())
    np.testing.assert_allclose(sum(f.to_numpy() for f in sp.g_comp), 1.7 * 0.23, atol=2e-7)


def test_direct_mode_mutation_cannot_desync_the_host_gates():
    """Writing `species_diffusion_form` by hand must not silently turn off the
    gates the compiled kernels still need.

    Two halves, both real: (a) re-seeding (`init_kernel`) refuses the change —
    the historical lock; (b) `step()` keeps running the gates of the COMPILED
    form (`compiled_species_diffusion_form`), so an open ledger still raises
    instead of passing under a silently concentration-shaped gate. Half (b) is
    a hardening: the old leg asserted that `step` raises
    "before init_simulation", which LBM2D deliberately does not do (form/contract
    validation lives in `init_python`/`init_kernel`, see the step NOTE) — it
    failed "DID NOT RAISE" on the HEAD tree too, so the test was stale, but the
    desync it was groping at is real: the flags are set by kernels compiled for
    mass_fraction while the gates were keyed off a mutable Python attribute."""
    lb, species = _solver(n=6)
    _initialize(lb, species)
    assert lb._compiled_species_diffusion_form == "mass_fraction"
    lb.species_diffusion_form = "concentration"
    with pytest.raises(ValueError, match="before init_simulation"):
        lb.init_kernel()
    # (b) the attribute lies; the compiled transport still says mass_fraction,
    # so the ledger check must still fire (dS without its matching drho).
    species["A"].dS.fill(0.01)
    lb._species_transport_error[None] = 0
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()


def test_source_cancellation_uses_component_scale():
    lb, species = _solver(n=6)
    _initialize(lb, species)
    species["A"].dS.fill(-0.1)
    species["B"].dS.fill(np.float32(0.1) + np.float32(1e-8))
    lb.drho.fill(1e-8)
    lb.step()
    assert int(lb._species_transport_error[None]) == 0


def test_regular_init_validates_final_distribution():
    lb, species = _solver(n=6)
    species["A"].S.fill(1.1)
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.init_simulation()


def test_mode_change_after_initialization_is_rejected():
    lb, species = _solver(n=6, form="concentration")
    with pytest.raises(ValueError, match="before init_simulation"):
        lb.set_species_diffusion_form("mass_fraction")


def test_negative_inert_is_an_explicit_transport_error():
    lb, species = _solver(n=6)
    _initialize(lb, species)
    # Incoming raw mass exceeds rho; test the macro guard without preflight.
    for sp in species.values():
        for field in sp.G_comp:
            field.fill(0.2)  # two active masses of 1.0 each, rho=1.3
    lb.step_ab_macro_scalar()
    assert int(lb._species_transport_error[None]) & 2
    np.testing.assert_allclose(lb.inertSpecie.S.to_numpy(), 1.0 - 2.0 / 1.3,
                               rtol=3e-6, atol=3e-7)
    assert np.max(lb.inertSpecie.S.to_numpy()) < 0
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb._check_species_transport_error()


@pytest.mark.parametrize("bad_source", ["gas_sum", "inert_source"])
def test_pending_source_contract_sets_bit4_and_raises(bad_source):
    lb, species = _solver(n=6)
    _initialize(lb, species)
    if bad_source == "gas_sum":
        species["A"].dS.fill(0.01)
    else:
        lb.inertSpecie.dS.fill(0.01)
    # Public step must check before flow clears drho or macro replaces dS.
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()
    assert int(lb._species_transport_error[None]) & 4
    # Correct the input, but never clear a latched transport failure implicitly.
    for sp in lb.species:
        sp.dS.fill(0)
    lb.drho.fill(0)
    time_before = float(lb.t[None])
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()
    assert float(lb.t[None]) == time_before
    assert int(lb._species_transport_error[None]) & 4


def test_drho_only_injection_is_legal_and_consumed_by_flow():
    """Pure flow-ledger injection (drho!=0, zero species/inert dS) is legal.

    The external-injection exemption covers both mass_fraction forms (the
    delayed-chemistry gate keeps drho pending across inactive steps); see
    porous_species_volume_contract.md, flag-4 scope. The step must NOT raise,
    the flow ledger consumes the injection exactly once, and species dS stay
    untouched.
    """
    lb, species = _solver(n=6)
    _initialize(lb, species)
    lb.drho.fill(0.01)
    lb.step()
    assert int(lb._species_transport_error[None]) == 0
    np.testing.assert_allclose(lb.rho.to_numpy(), 1.3 + 0.01, atol=1e-6)
    np.testing.assert_allclose(lb.drho.to_numpy(), 0.0, atol=0)
    for sp in lb.species:
        np.testing.assert_allclose(sp.dS.to_numpy(), 0.0, atol=0)


def test_tiny_pending_source_mismatch_is_not_hidden_by_unit_absolute_tolerance():
    lb, species = _solver(n=6)
    _initialize(lb, species)
    species["A"].dS.fill(1e-10)
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()
    assert int(lb._species_transport_error[None]) & 4


@pytest.mark.parametrize("kind", ["time-dependent", "diagonal"])
def test_accelerating_and_diagonal_transport_error(kind):
    n, duration = 32, 160
    lb, species = _solver(n=n, ny=n, diffusion_b=0.08)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    phase = 2 * np.pi * (x + y) / n
    _initialize(lb, species, a=(0.2 + 0.03 * np.cos(phase))[..., None],
                b=(0.1 + 0.02 * np.cos(phase))[..., None])
    masses = _masses(lb, species)
    k = 2 * np.pi / n
    displacement = 0.0
    for step in range(duration):
        ux, uy = 0.03, 0.02
        if kind == "time-dependent":
            ux = 0.03 * np.sin(2 * np.pi * (step + 0.5) / duration)
            uy = 0.01 * np.cos(2 * np.pi * (step + 0.5) / duration)
        lb.v.fill([ux, uy, 0.0])
        displacement += ux + uy
        _scalar_steps(lb, 1)
    for name, diffusion, amplitude, mean in (("A", 0.05, 0.03, 0.2), ("B", 0.08, 0.02, 0.1)):
        reference = mean + amplitude * np.exp(-2 * diffusion * k * k * duration) * np.cos(phase - k * displacement)
        actual = species[name].S.to_numpy()[..., 0]
        relative = np.linalg.norm(actual - reference) / np.linalg.norm(reference - mean)
        measured = np.mean((actual - actual.mean()) * np.exp(-1j * phase))
        phase_error = np.angle(measured * np.exp(1j * k * displacement))
        print("DYNAMIC_METRICS", kind, name, "REL_L2", relative, "PHASE", phase_error)
        assert relative < 0.04
        assert abs(phase_error) < 0.03
    _assert_closure(lb, species, masses)


@pytest.mark.parametrize("case,flag", [("uz", 8), ("population", 32), ("solid_source", 16)])
def test_public_step_rejects_unsupported_states(case, flag):
    lb, species = _solver(n=6)
    _initialize(lb, species)
    if case == "uz":
        lb.v.fill([0.0, 0.0, 0.01])
    elif case == "population":
        species["A"].g_comp[1].fill(-0.001)
    else:
        lb.solid[2, 2, 0] = 1.0
        species["A"].dS[2, 2, 0] = 0.01
    with pytest.raises(RuntimeError, match="mass_fraction"):
        lb.step()
    assert int(lb._species_transport_error[None]) & flag


def test_balanced_pending_sources_are_consumed_once():
    lb, species = _solver(n=6)
    _initialize(lb, species)
    species["A"].dS.fill(-0.01)
    species["B"].dS.fill(0.03)
    lb.drho.fill(0.02)
    initial = {name: (lb.rho.to_numpy() * sp.S.to_numpy()).copy()
               for name, sp in {**species, "N2": lb.inertSpecie}.items()}
    lb.step()
    assert int(lb._species_transport_error[None]) == 0
    np.testing.assert_allclose(lb.rho.to_numpy(), 1.32, atol=8e-7)
    for name, source in (("A", -0.01), ("B", 0.03), ("N2", 0.0)):
        sp = lb.inertSpecie if name == "N2" else species[name]
        np.testing.assert_allclose(lb.rho.to_numpy() * sp.S.to_numpy(),
                                   initial[name] + source, rtol=4e-6, atol=5e-7)
        np.testing.assert_allclose(sp.dS.to_numpy(), 0, atol=0)
    lb.step()
    np.testing.assert_allclose(lb.rho.to_numpy(), 1.32, atol=1e-6)
    for name, source in (("A", -0.01), ("B", 0.03), ("N2", 0.0)):
        sp = lb.inertSpecie if name == "N2" else species[name]
        np.testing.assert_allclose(lb.rho.to_numpy() * sp.S.to_numpy(),
                                   initial[name] + source, rtol=5e-6, atol=7e-7)
