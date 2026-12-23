"""3D mass_fraction_porous species transport tests (P2 port acceptance).

3D port of the LBM2D porous contract, exercised on a small periodic box:
field injection + gates, uniform-periodic conservation, and the route-A
dynamic-density closed form (R linear growth, Y redistribution, inert
inventory invariance). Config-driven solvers with field-level injection,
mirroring tests/scalar/test_ab_bgk_porous_default.py.
"""

from copy import deepcopy

import numpy as np
import pytest

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]


@pytest.fixture(autouse=True)
def _serial_cpu(tmp_path_factory, monkeypatch):
    """Serial environment only — NO ti.reset() between tests.

    Resetting the runtime between tests makes the interpreter abort during
    garbage collection of the old 3D JIT context (large fused kernels;
    2D-sized resets are safe, this one is not). run_case rebuilds every
    solver and its fields from scratch anyway, so no state leaks.
    """
    monkeypatch.chdir(tmp_path_factory.mktemp("porous3d"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")


def _porous_solver_3d(n=8, ny=4, nz=4, diffusion=0.05, eps=0.6, rho_g=1.2):
    """Config-driven 3D solver with the porous species mode and injected fields.

    The FORM is declared on the config path (diffusionForm + porous block) —
    the loader setter runs pre-latch, matching production; the fields are then
    injected through the public API (auto-build from the all-fluid box gives
    eps=1 at init; the injection below is the authoritative override and is
    what these legs test)."""
    cfg = build_case(
        dim=3, nx=n, ny=ny, nz=nz, dx=1.0 / n, dt=1.0 / n**2,
        name="ab_bgk_porous_3d", chemistry=True, temperature=False,
        porous_media=True, viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "periodic"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": diffusion}
    chemical["species"] = {name: deepcopy(template) for name in ("N2", "A")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = "mass_fraction_porous"
    chemical["porous"] = {"rho_g": rho_g, "diffusionBasis": "pore"}
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == "mass_fraction_porous"
    shape = (n, ny, nz)
    lb.set_porous_transport_fields(
        eps=np.full(shape, eps), rho_g=np.full(shape, rho_g),
        q=np.zeros((n, ny, nz, 3)), diffusion_basis="pore")
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def _initialize_3d(lb, species, y_fields):
    """Set Y fields and close the mixture with the inert (3D layout)."""
    shape = (lb.nx, lb.ny, lb.nz)
    total = np.zeros(shape, dtype=np.float32)
    for name, y in y_fields.items():
        value = np.full(shape, y, dtype=np.float32)
        species[name].S.from_numpy(value)
        total += value
    lb.inertSpecie.S.from_numpy(1.0 - total)
    lb.init_kernel()
    # Re-seed the species distributions with the porous capacity semantics
    # (g stores C=R*Y at u=q/eps).  The init_kernel seeding already traced the
    # porous branch on the config path; this explicit rebuild keeps the
    # field-level injection (which ran after run_case's init) authoritative.
    lb.reinit_porous_species()
    lb._reset_pending_species_sources()
    lb._species_transport_error[None] = 0


def test_porous_3d_field_injection_and_gates():
    """Injection builds the capacity fields; the update gate requires readiness."""
    lb, species = _porous_solver_3d()
    assert lb._porous_field_ready
    assert float(lb.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(0.6 * 1.2, rel=1e-6)
    lb._porous_field_ready = False
    with pytest.raises(ValueError, match="set_porous_transport_fields"):
        lb.update_porous_eps(np.full((8, 4, 4), 0.5))


def test_porous_3d_declare_then_inject_keeps_every_gate_agreeing():
    """Compile-time gates must be recomputed by BOTH writers.

    The porous mode is declared before its R/u fields exist, so
    `set_porous_transport_fields` has to refresh every gate, not just the porous
    one.  When the plain mass_fraction port introduced the shared
    `_mass_fraction_species_active` gate (read by the species collision and by
    macro recovery) while the injection path still refreshed only
    `_porous_species_mode_active`, declare-then-inject left the solver seeded
    and advected as porous but colliding and recovering as concentration —
    `porous_R` never grew and the gradR correction was compiled away.  A
    half-applied constitutive law is the silent downgrade this repo forbids, so
    the gates now come from one function."""
    lb, _ = _porous_solver_3d()
    assert lb.species_diffusion_form == "mass_fraction_porous"
    assert lb._porous_field_ready
    assert lb._porous_species_mode_active, "porous gate lost after injection"
    assert lb._mass_fraction_species_active, "shared transport gate lost after injection"
    assert lb._species_transport_net_active
    # Both mass-fraction forms own the dedicated post-flow fixedValue stamp
    # (porous port: the kernel dispatches porous_R/porous_u here).
    assert lb._species_fixed_face_reconstruction


def test_porous_3d_mode_rejects_non_ab_or_mrt():
    """The 3D porous species mode is AB+BGK+chemistry-only.

    Two layers, both exercised pre-latch through the raw constructor (the
    compiled-form latch locks the form after init_python, so a post-run_case
    declaration raises the latch error before the capability checks — the
    config loader pre-rejects illegal combinations for the config path, and
    these legs pin the setter layer for direct-constructor scripts)."""
    from LBM.LBM3D import LBM3DSolver

    def make(name, **kw):
        s = LBM3DSolver(
            X=0.008, Y=0.004, Z=0.004, dx=0.001, dt=1e-4,
            name=name, isThermal=False, isChemical=True, isPoro=False,
            **kw)
        s.add_species("N2")
        s.add_species("A")
        s.set_inert_specie("N2")
        return s

    with pytest.raises(ValueError, match="BGK-only"):
        make("porous3d_mrt", collision_model=COLLISION_MODEL.MRT,
             streaming_model=STREAMING_MODEL.AB
             ).set_species_diffusion_form("mass_fraction_porous")
    with pytest.raises(ValueError, match="AB streaming"):
        make("porous3d_aa", collision_model=COLLISION_MODEL.BGK,
             streaming_model=STREAMING_MODEL.AA
             ).set_species_diffusion_form("mass_fraction_porous")


def _source_step(lb, species, value=None):
    """One supported public step, optionally booking a prescribed gas source.

    ``lb.step()`` is the only entry that runs the whole pipeline: the old
    fixtures called ``lb.ab_step_fluid()`` — flow collide+stream + flow macro —
    which never reaches ``_ab_macro_scalar_dense``, i.e. never recomputes S=phi/R and
    never applies Route-A's ``R += sum(dS)``. Two of the three legs then passed
    on fields that had not moved at all, and the dynamic-density leg failed
    honestly (measured on both trees: HEAD @42fae096 shows the same
    0.7200000286102295 vs the expected 0.725).

    A booked source must be a *pair*: the flow ledger requires
    ``drho == sum(dS_active)`` (the corruption net's flag 4), which is exactly
    what ``update_dS`` writes in production.
    """
    if value is not None:
        shape = (int(lb.nx), int(lb.ny), int(lb.nz))
        patch = np.full(shape, value, dtype=np.float32)
        species["A"].dS.from_numpy(patch)
        lb.drho.from_numpy(patch)
    lb.step()


def test_porous_3d_uniform_periodic_conservation():
    """No source, uniform Y, periodic box: S stays put and sum(Y)=1."""
    n, ny, nz, steps = 8, 4, 4, 20
    lb, species = _porous_solver_3d(n=n, ny=ny, nz=nz)
    _initialize_3d(lb, species, {"A": 0.3})
    y0 = float(species["A"].S.to_numpy()[0, 0, 0])
    for _ in range(steps):
        _source_step(lb, species)
    y_a = float(species["A"].S.to_numpy()[0, 0, 0])
    y_i = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
    assert y_a == pytest.approx(y0, abs=1e-5)
    assert y_a + y_i == pytest.approx(1.0, abs=1e-6)
    assert float(lb.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(0.72, rel=1e-6)


def test_porous_3d_gas_production_grows_R_and_redistributes_y():
    """Route-A coupling in 3D: dR=sum(dS_active), Y follows S=phi/R, inert C invariant."""
    n, ny, nz, dS_val, steps = 8, 4, 4, 1e-3, 5
    lb, species = _porous_solver_3d(n=n, ny=ny, nz=nz)
    _initialize_3d(lb, species, {"A": 0.3})
    lb.set_porous_dynamic_density(True)
    R0, C0 = 0.72, 0.216
    for _ in range(steps):
        # Prescribed constant production rate: update_dS overwrites dS every
        # step (empty reaction list -> zero), so refill before each step.
        _source_step(lb, species, dS_val)
    R_n = float(lb.porous_R.to_numpy()[0, 0, 0])
    rho_g_n = float(lb.porous_rho_g.to_numpy()[0, 0, 0])
    y_a = float(species["A"].S.to_numpy()[0, 0, 0])
    y_i = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
    assert R_n == pytest.approx(R0 + steps * dS_val, rel=2e-6)
    assert rho_g_n == pytest.approx(R_n / 0.6, rel=2e-6)
    assert y_a == pytest.approx((C0 + steps * dS_val) / (R0 + steps * dS_val), rel=2e-6)
    assert y_a + y_i == pytest.approx(1.0, abs=2e-6)
    assert R_n * y_i == pytest.approx(R0 * 0.7, rel=2e-6)  # inert C invariant
    assert float(lb.porous_R.to_numpy()[-1, -1, -1]) == pytest.approx(R0 + steps * dS_val, rel=2e-6)


def test_porous_3d_dynamic_density_gated_off_by_default():
    """Without the opt-in the capacity stays static (regression guard)."""
    n, ny, nz, dS_val, steps = 8, 4, 4, 1e-3, 3
    lb, species = _porous_solver_3d(n=n, ny=ny, nz=nz)
    _initialize_3d(lb, species, {"A": 0.3})
    for _ in range(steps):
        _source_step(lb, species, dS_val)
    assert float(lb.porous_R.to_numpy()[0, 0, 0]) == pytest.approx(0.72, rel=1e-6)
    assert lb._porous_dynamic_density is False


# ── boundary contract (: the contract covers porous too, 2D parity) ──


def _porous_contract_cfg(name, form="mass_fraction_porous"):
    """All-periodic 3D porous config the legs mutate into a violating state.

    `form` also builds the plain `mass_fraction` twin (same grid, species,
    diffusivity, faces) so a rejection leg for the porous form can carry its
    accept leg on the identical fixture — the pair then differs ONLY in the
    constitutive form, which is what the contract keys on."""
    from LBM.util.flag import BC

    porous = form == "mass_fraction_porous"
    cfg = build_case(
        dim=3, nx=6, ny=4, nz=4, dx=1 / 6, dt=1 / 36,
        name=name, chemistry=True, temperature=False,
        porous_media=porous, viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "periodic"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {k: deepcopy(template) for k in ("N2", "A")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = form
    if porous:
        chemical["porous"] = {"rho_g": 1.2, "diffusionBasis": "pore"}
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    return lb, BC


def test_porous_3d_periodic_must_match_flow_periodic():
    """A periodic species face against a non-periodic flow face is a silent
    mass sink in the porous form too — the face contract used to gate only the
    plain mass_fraction form in 3D (2D has always checked both)."""
    from LBM.util.flag import BC_FLOW

    lb, _ = _porous_contract_cfg("porous3d_contract_periodic")
    lb.bc[1] = BC_FLOW.wall  # species faces stay periodic (right face)
    with pytest.raises(ValueError, match="periodic faces must match"):
        lb.init_python()


def test_porous_3d_open_zero_gradient_face_rejected():
    """Contract re-adjudication ( wording): the WP5
    relaxation that lets `zeroGradient` sit on a flow OUTLET is for the PLAIN
    form only — that face is closed by the transparent open-face rebuild
    (`_boundary._apply_mass_fraction_boundary`), a branch that stays
    plain-only even after the porous fixedValue stamp port: the porous form
    has no open-face rebuild, so the F01 outlet drop would delete the
    outgoing population and leave the incoming slot without a writer under
    throughflow — the combination is rejected by name instead.  `noSlip`
    on an open face is rejected in both forms.

    Formerly this leg asserted the pre-WP5 blanket rejection while the code had
    been relaxed for both forms (the relaxation commit added the accept leg
    below without editing this one) — a stale contract, not a regression."""
    from LBM.util.flag import BC_FLOW

    lb, BC = _porous_contract_cfg("porous3d_contract_open")
    lb.bc[1] = BC_FLOW.outlet
    for sp in lb.species:
        if not sp.fix:
            sp.BC[1] = BC.zeroGradient
    with pytest.raises(ValueError, match="closed wall"):
        lb.init_python()

    lb2, BC = _porous_contract_cfg("porous3d_contract_noslip")
    lb2.bc[1] = BC_FLOW.outlet
    for sp in lb2.species:
        if not sp.fix:
            sp.BC[1] = BC.noSlip
    with pytest.raises(ValueError, match="closed wall"):
        lb2.init_python()


def test_porous_3d_contract_accepts_walled_zero_gradient_box():
    """Accept leg for the rejection pair (raise legs must come with accept
    legs): a closed wall box with zeroGradient species faces passes the porous
    contract — the rules gate face/flow MISMATCH, not the BC types themselves."""
    from LBM.util.flag import BC_FLOW

    lb, BC = _porous_contract_cfg("porous3d_contract_accept")
    for face in range(6):
        lb.bc[face] = BC_FLOW.wall
        for sp in lb.species:
            if not sp.fix:
                sp.BC[face] = BC.zeroGradient
    lb.init_python()  # must NOT raise


def test_plain_form_open_outlet_is_accepted_and_the_rebuild_is_armed():
    """Accept leg + mechanism pair for the porous rejection above, on the
    identical fixture with only the constitutive form changed: the plain
    `mass_fraction` form passes the contract with `zeroGradient` on a flow
    OUTLET, because the transparent rebuild really is armed there
    (`_species_fixed_face_reconstruction`, set by `_refresh_species_mode_flags`).
    The porous form arms the same kernel since the fixedValue port
    (its fixedValue faces are stamped against porous_R/porous_u), but its open
    OUTLET is still rejected BY NAME in `_validate_species_boundary_contract` —
    the open-face rebuild branch stays plain-only, so the porous combination
    never reaches a step.  The stepping half of that claim — a uniform
    field at rest is an exact fixed point through the open face, and the tracer
    flush rate — is judged in `tests/scalar/test_mass_fraction_3d.py`
    (`test_open_outlet_zero_gradient_rest_uniform_is_a_fixed_point`,
    `test_open_outlet_flushes_tracer_at_the_claimed_advective_rate`).

    Retired here: the porous counterpart of that fixed-point leg (120 steps,
    2e-3).  It passed, but only because at rest the never-written incoming slot
    still holds the seed value the rebuild would have produced; it was evidence
    for a claim the porous closure cannot keep under throughflow, and the
    configuration is now rejected outright."""
    from LBM.util.flag import BC, BC_FLOW

    lb, _BC = _porous_contract_cfg("mf3d_contract_plain_open", form="mass_fraction")
    assert lb.species_diffusion_form == "mass_fraction"
    lb.bc[1] = BC_FLOW.outlet
    for sp in lb.species:
        if not sp.fix:
            sp.BC[1] = BC.zeroGradient
    lb.init_python()  # must NOT raise
    assert lb._species_fixed_face_reconstruction, (
        "the plain form's transparent open-outlet rebuild must be armed — "
        "otherwise the accepted face has no closure at all")

    porous, _ = _porous_contract_cfg("porous3d_contract_pair")
    assert porous._species_fixed_face_reconstruction, (
        "the porous form arms the dedicated kernel for its fixedValue faces "
        "(2026-10-01 port); its open OUTLET is rejected by the contract, not "
        "by a missing arm")
    porous.bc[1] = BC_FLOW.outlet
    for sp in porous.species:
        if not sp.fix:
            sp.BC[1] = BC.zeroGradient
    with pytest.raises(ValueError, match="closed wall"):
        porous.init_python()


# ── porous fixedValue faces (registered, NOT yet closed) ──


def _porous_face_solver(name, y_face=0.5, y_int=0.1, n=6, cross=4):
    """Wall box whose +x face declares a composition, porous form, eps=0.6.

    The face value is declared through the config `chemical` block (the same
    route a yaml user takes), so the leg exercises the loader→sBC→stamp chain
    rather than poking `s_BC` behind the loader's back."""
    cfg = build_case(
        dim=3, nx=n, ny=cross, nz=cross, dx=1.0 / n, dt=1.0 / n**2,
        name=name, chemistry=True, temperature=False, porous_media=True,
        viscosity=0.05,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "wall"),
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
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    shape = (n, cross, cross)
    lb.rho.from_numpy(np.broadcast_to(np.float32(1.0), shape).copy())
    lb.v.fill(0)
    eps = np.array(np.broadcast_to(0.6, shape), dtype=np.float64)
    rho_g = np.array(np.broadcast_to(1.2, shape), dtype=np.float64)
    lb.set_porous_transport_fields(eps=eps, rho_g=rho_g,
                                   q=np.zeros((*shape, 3)),
                                   diffusion_basis="pore")
    sp_a = [s for s in lb.species if not s.fix and not s.isInert][0]
    sp_a.S.from_numpy(np.broadcast_to(np.float32(y_int), shape).copy())
    lb.inertSpecie.S.from_numpy(np.broadcast_to(np.float32(1.0 - y_int), shape).copy())
    lb.init_kernel()
    lb._reset_pending_species_sources()
    lb.drho.fill(0)
    for sp in lb.species:
        sp.dS.fill(0)
    lb._species_transport_error[None] = 0
    return lb, sp_a, n


def test_porous_3d_fixed_value_face_delivers_the_declared_composition():
    """A fixedValue face delivers the declared mass fraction on the porous
    form's OWN capacity scale (sum(g) = R*Y) and the transport net stays
    clean.

    Promoted from xfail (ported 2D's `_apply_mass_fraction_boundary`
    dispatch: the kernel now receives porous_R/porous_u, the in-step NEE stamp
    is form-exempted for both mass_fraction forms, and
    `_species_fixed_face_present`/`_species_fixed_face_reconstruction` arm the
    porous form).  Pre-port readings (kept for the ledger): face sum(g) =
    0.5000 against R*Y = 0.3600 — exactly rho/R = 1.3889, closure 3.889e-01,
    silent (soft contrast ran 40 steps with flags=0).  Post-port: face Y =
    0.5, sum(g) = 0.36000002, closure 2.07e-08, flags 0 — same family as the
    2D port source (1.035e-08) and the 3D plain control (7.451e-09); all
    readings are f32-quantization-floor level, and the plain/porous interior
    Y evolutions coincide to 6 decimals on the probe fixtures (same Y-field
    PDE, two capacity scales).  The pre-port sharp-contrast fail-stop was a
    SYMPTOM of the mis-scaled amplitude (1.3889x overscale feeding the
    collision): post-port the 3D sharp contrast runs 40 steps clean
    (closure 3.104e-08, flags 0).  The sharp-contrast positivity fail-stop
    that survives is 2D-ONLY (its capacity scale was always correct — see
    the 2D module's sharp-contrast xfail)."""
    lb, sp_a, n = _porous_face_solver("porous3d_face_declares", y_int=0.3)
    for _ in range(40):
        lb.step()
    y_face = float(sp_a.S.to_numpy().astype(np.float64)[n - 1].mean())
    sum_g = 0.0
    for q in range(7):
        sum_g += float(sp_a.g_comp[q].to_numpy().astype(np.float64)[n - 1].mean())
    r_face = float(lb.porous_R.to_numpy().astype(np.float64)[n - 1].mean())
    closure = abs(r_face * y_face - sum_g) / max(abs(r_face * y_face), 1e-30)
    print("POROUS_FACE_3D", y_face, sum_g, r_face, closure,
          int(lb._species_transport_error[None]))
    assert abs(y_face - 0.5) < 1e-5, y_face
    assert closure < 1e-6, closure
    lb._check_species_transport_error()


# ── config-path acceptance (port of _auto_build_porous_fields) ──


def _porous_config_case_3d(n=8, ny=4, nz=4, rho_g=1.2, porosity=0.6):
    """Full config-path 3D porous case: no manual field injection at all.

    The yaml declares diffusionForm=mass_fraction_porous + module.porous_media
    + a poro solid IC over a real geometry zone; the loader stages
    chemicalProperties.porous and the solver auto-builds eps/rho_g/R/q at
    init (eps=1-solid reflects whatever the poro zone stamped, so the
    assertions read eps back instead of assuming the zone geometry)."""
    cfg = build_case(
        dim=3, nx=n, ny=ny, nz=nz, dx=1.0 / n, dt=1.0 / n**2,
        name="ab_bgk_porous_3d_config", chemistry=True, temperature=False,
        porous_media=True, viscosity=0.05,
        geometry={"bed": {"type": "box", "size": [1.0, 0.5, 0.5],
                          "center": [0.5, 0.25, 0.25]}},
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "periodic"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {name: deepcopy(template) for name in ("N2", "A")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = "mass_fraction_porous"
    chemical["porous"] = {"rho_g": rho_g}
    solid = cfg["initialCondition"]["solid"]["solid1"]
    solid["porousModel"] = "ergun"  # drag model is irrelevant here; the key is mandatory
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "periodic"}
    assert validate_config(cfg, dim=3) == 0
    return cfg


def test_porous_3d_config_path_auto_builds_fields():
    """A 3D yaml asking for the porous form runs without any manual injection.

    Formerly rejected on the config path ("field-level API"): the R fields
    would never have been injected and the gates would have silently fallen
    back to the concentration kernels.  The auto-build closes exactly that
    hole — mode declared, fields ready, R=eps*rho_g everywhere, and the three
    compile-time gates agree."""
    lb = run_case(_porous_config_case_3d(), steps=0)
    assert lb.species_diffusion_form == "mass_fraction_porous"
    assert lb._porous_field_ready
    assert lb._porous_species_mode_active
    assert lb._mass_fraction_species_active
    assert lb._species_transport_net_active
    R = lb.porous_R.to_numpy().astype(np.float64)
    eps = lb.porous_eps.to_numpy().astype(np.float64)
    solid = lb.solid.to_numpy().astype(np.float64)
    assert np.isfinite(R).all() and (R > 0).all()
    np.testing.assert_allclose(R, eps * 1.2, rtol=1e-5)
    # eps=1-solid reflects the poro zone actually stamped by the config
    # (the geometry box covers the whole periodic domain here).
    np.testing.assert_allclose(eps, 1.0 - solid, rtol=1e-6, atol=1e-7)
    assert (solid < 1).all(), "poro zone did not stamp any cell — fixture is vacuous"


def test_porous_3d_config_path_conserves_and_grows_R():
    """End-to-end on the config path: uniform-periodic conservation, then the
    Route-A R growth through the same public step() as the field-level legs.

    `_porous_dynamic_density` is a COMPILE-TIME static input (read inside the
    fused macro kernel with ti.static), so it must be enabled BEFORE the first
    step JIT — this is the same static-dispatch discipline the 2D porous
    module documents."""
    lb = run_case(_porous_config_case_3d(), steps=0)
    species = {sp.name: sp for sp in lb.species if not sp.isInert}
    _initialize_3d(lb, species, {"A": 0.3})
    lb.set_porous_dynamic_density(True)
    y0 = float(species["A"].S.to_numpy()[0, 0, 0])
    R0 = float(lb.porous_R.to_numpy()[0, 0, 0])
    for _ in range(5):
        _source_step(lb, species)
    y_a = float(species["A"].S.to_numpy()[0, 0, 0])
    y_i = float(lb.inertSpecie.S.to_numpy()[0, 0, 0])
    # Booked sources: Y follows S=phi/R with R grown by exactly sum(dS).
    assert y_a == pytest.approx(y0, abs=1e-5)
    assert y_a + y_i == pytest.approx(1.0, abs=1e-6)
    dS_val = 1e-3
    for _ in range(3):
        _source_step(lb, species, dS_val)
    R_n = float(lb.porous_R.to_numpy()[0, 0, 0])
    # Only the 3 booked steps produce sources (empty reaction list overwrites
    # dS with zeros on the 5 unbooked ones): R grows by exactly 3*dS.
    assert R_n == pytest.approx(R0 + 3 * dS_val, rel=2e-6)
    assert float(lb.porous_rho_g.to_numpy()[0, 0, 0]) == pytest.approx(
        R_n / float(lb.porous_eps.to_numpy()[0, 0, 0]), rel=2e-6)
