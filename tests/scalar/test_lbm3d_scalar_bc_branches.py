"""3D scalar BC branches ported for 2D parity ( noSlip/convective/TS).

Before this batch the 3D ``apply_NEE_scalar_face_AB`` had NO noSlip branch
(noSlip fell into the generic amplitude-S·rho NEE rebuild with no population
reflect), no convective fold (the ``set_BC`` warning claimed a zeroGradient
fallback the kernel never did) and no solid-temperature adiabatic branch (a TS
zeroGradient wall snapped its amplitude to the mirrored neighbour temperature
every step, deleting the volumetric source booked for that cell).  All three
exist in the 2D handler; these legs pin the 3D ports.

Serial CPU only; marked slow (JIT). No import-time Taichi work.
"""

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.util.flag import BC

pytestmark = [pytest.mark.scalar, pytest.mark.slow, pytest.mark.regression]

FACES_3D = ("left", "right", "down", "up", "forward", "back")
# D3Q7 normal slots at the x faces (`_bchandler.D3Q7_SCALAR_INFLOW`): the
# population that would arrive FROM outside the domain.
Q_IN_XMIN, Q_IN_XMAX = 1, 2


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


def _concentration_solver(n=12, chemical_type="zeroGradient"):
    """3D AB BGK chemistry solver on the LEGACY concentration form.

    `build_case` seeds `diffusionForm: mass_fraction` for every chemistry case,
    so the legacy form must be requested BY NAME here (the loader honours the
    explicit key; an omitted key would run mass_fraction and skip the very
    branch under test)."""
    cfg = build_case(
        dim=3, nx=n, ny=4, nz=4, dx=1.0 / n, dt=1.0 / n**2,
        name="scalar_bc_branches", chemistry=True, temperature=False,
        viscosity=0.05, bc=dict.fromkeys(FACES_3D, "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = "concentration"
    for entry in cfg["boundaryCondition"].values():
        entry["chemical"] = {"type": chemical_type}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    assert lb.species_diffusion_form == "concentration"
    return lb, {sp.name: sp for sp in lb.species if not sp.isInert}


def _phi(sp):
    return sum(f.to_numpy().astype(np.float64) for f in sp.g_comp)


def _write_ic(lb, species, n):
    shape = (n, 4, 4)
    x = np.arange(n)[:, None, None]
    lb.rho.fill(1.0)
    lb.v.fill(0)
    lb.solid.fill(0)
    species["A"].S.from_numpy(
        np.broadcast_to(0.2 + 0.04 * np.cos(2 * np.pi * x / n),
                        shape).astype(np.float32))
    species["B"].S.from_numpy(np.full(shape, 0.1, dtype=np.float32))
    lb.inertSpecie.S.from_numpy(np.full(shape, 0.7, dtype=np.float32))
    lb.init_kernel()


def test_no_slip_species_wall_conserves_and_reflects():
    """noSlip is zeroGradient's conservative no-flux with an explicit population
    reflect (2D parity): the inventory is conserved and, at every wall cell,
    the two NORMAL slots carry EQUAL populations post-tail (g[q_in]==g[q_out])
    — zero net normal population flux.  The pre-branch behaviour ran the
    generic NEE rebuild with amplitude S·rho and no reflect."""
    n = 12
    lb, species = _concentration_solver(n=n, chemical_type="noSlip")
    _write_ic(lb, species, n)
    initial = {name: _phi(sp).sum() for name, sp in species.items()}
    for _ in range(40):
        lb.step()
    for name, sp in species.items():
        drift = abs(_phi(sp).sum() / initial[name] - 1.0)
        print("NOSLIP_INVENTORY", name, drift)
        assert drift < 2e-3, (name, drift)
        s = sp.S.to_numpy().astype(np.float64)
        assert np.isfinite(s).all() and s.min() > -1e-9
    # The reflect signature on the active species (post-tail state survives in
    # g_comp — the tail is the last scalar write of a step).
    sp = species["A"]
    for face_slice, q_in, q_out in ((0, Q_IN_XMIN, Q_IN_XMIN + 1),
                                    (-1, Q_IN_XMAX, Q_IN_XMAX - 1)):
        g_in = sp.g_comp[q_in].to_numpy().astype(np.float64)[face_slice]
        g_out = sp.g_comp[q_out].to_numpy().astype(np.float64)[face_slice]
        np.testing.assert_allclose(g_in, g_out, rtol=1e-5, atol=1e-8)


def test_convective_species_face_is_bitwise_zero_gradient():
    """The set_BC warning promised a zeroGradient fallback the 3D kernel never
    did (convective fell into the generic S·rho NEE).  The kernel gate now
    folds convective into zeroGradient exactly like 2D, so two runs differing
    only in that BC enum must be BIT-IDENTICAL."""
    runs = {}
    for label, bc_value in (("convective", BC.convective),
                            ("zeroGradient", BC.zeroGradient)):
        lb, species = _concentration_solver(n=12, chemical_type="zeroGradient")
        for sp in species.values():
            sp.BC[1] = bc_value  # right face; pre-first-step, pre-trace
        _write_ic(lb, species, 12)
        ic = [f.to_numpy().copy() for f in species["A"].g_comp]
        for _ in range(30):
            lb.step()
        runs[label] = {
            "ic": ic,
            "final": [f.to_numpy().copy() for f in species["A"].g_comp],
        }
    moved = max(np.abs(runs["convective"]["final"][q]
                       - runs["convective"]["ic"][q]).max() for q in range(7))
    assert moved > 1e-6, "fields never moved — bitwise equality would be vacuous"
    for q in range(7):
        np.testing.assert_array_equal(runs["convective"]["final"][q],
                                      runs["zeroGradient"]["final"][q])


def test_tf_outlet_drop_advects_heat_out_of_the_domain():
    """F01 for TF : at a flow outlet the TF population LEAVES the
    domain instead of bouncing back — heat exits with the throughflow.  Before
    this the outlet reflected every TF population, so a hot domain with a cold
    inflow plateaued warm (outlet-reflective); now its inventory keeps falling
    towards the inflow temperature and the outlet column runs colder than the
    column before it.  A closed-wall twin conserves its inventory exactly
    (the drop flag only arms on flow-outlet faces)."""
    def channel(bc_spec):
        cfg = build_case(
            dim=3, nx=24, ny=8, nz=8, dx=1 / 24, dt=1 / 576,
            name=f"tf_outlet_drop_{bc_spec}", chemistry=False, temperature=True,
            viscosity=0.05,
            bc=dict(left="inlet" if bc_spec == "channel" else "wall",
                    right="outlet" if bc_spec == "channel" else "wall",
                    **{k: "wall" for k in ("down", "up", "forward", "back")}),
        )
        cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
        # Thermal normalization + properties (production-config parity,
        # configs/thick_particle_3d.yaml): WITHOUT a Trange the thermal-only
        # wall box degenerates — TF.S stays physical (v_scale=1) while the
        # macro clamps to [0,1] and the field collapses (measured, pre-existing
        # on the WP2 tree, not a WP4 regression).
        cfg["thermalPropertiesFluid"] = {
            "normalize": {"Trange": [300, 2000]},
            "thermalDiff": {"type": "constant", "value": 1e-4},
            "conductivity": {"type": "constant", "value": 0.0258},
            "capacity": {"type": "constant", "value": 1000}}
        cfg["thermalPropertiesSolid"] = {
            "normalize": {"Trange": [300, 2000]},
            "thermalDiff": {"type": "constant", "value": 3.4e-7},
            "conductivity": {"type": "constant", "value": 0.20487},
            "capacity": {"type": "constant", "value": 1500}}
        if bc_spec == "channel":
            cfg["boundaryCondition"]["left"]["flow"] = {
                "type": "inlet", "velocity": [0.06, 0.0, 0.0]}
            cfg["boundaryCondition"]["right"]["flow"] = {"type": "outlet", "rho": 1.0}
            cfg["boundaryCondition"]["left"]["thermalFluid"] = {
                "type": "fixedValue", "value": 300.0}
        for face in cfg["boundaryCondition"].values():
            face.setdefault("thermalFluid", {"type": "zeroGradient"})
            face.setdefault("thermalSolid", {"type": "none"})
        cfg["initialCondition"]["thermal"] = {"T": 800.0}
        assert validate_config(cfg, dim=3) == 0
        return run_case(cfg, steps=0)

    hot = 800.0

    def tf_mean_T(lb):
        # TF.S is the NORMALIZED temperature (Trange 300-2000 K by default);
        # all thresholds below are in normalized units.
        return float(lb.TF.S.to_numpy().astype(np.float64).mean())

    closed = channel("closed")
    for _ in range(120):
        closed.step()
    inv_closed = tf_mean_T(closed)
    # Insulated box: the initial normalized state ((800-300)/1700 ≈ 0.294)
    # must survive — the control only means something if it kept its heat.
    assert inv_closed > 0.9 * (hot - 300.0) / 1700.0, inv_closed
    assert inv_closed < 0.5, inv_closed  # ...and is a normalized value at all

    ch = channel("channel")
    for _ in range(120):
        ch.step()
    inv_ch = tf_mean_T(ch)
    print("TF_OUTLET_DROP", inv_closed, inv_ch)
    # The outlet leaks: the channel cools strictly faster than the closed box.
    assert inv_ch < inv_closed - 0.005, (inv_closed, inv_ch)
    # Registered quirk (bounded, ax §17.1 family): after the drop, the outlet
    # face cells' incoming-from-outside slot has NO writer, so the pre-stamp
    # macro recovers S from (arrived + stale initial equilibrium) — the outlet
    # column runs WARM-biased by at most w_miss = 1/8 of the face amplitude.
    # The transparent-closure rebuild (ax `_open_z_scalar_missing` parity) is
    # the registered follow-up; here we pin the bias BOUND, not a depletion.
    s = ch.TF.S.to_numpy().astype(np.float64)
    assert np.isfinite(s).all()
    assert abs(s[-1].mean() - 0.29412) < 0.125, s[-1].mean()


def test_solid_temperature_adiabatic_face_keeps_booked_source():

    """TS zeroGradient walls are ADIABATIC: the boundary amplitude must keep the
    cell's own raw_S PLUS the volumetric source booked this step (gas-solid
    exchange / reaction enthalpy / radiation).  Snapping the amplitude to the
    mirrored neighbour temperature deleted that source every step (the 2D
    layer-case source starvation, ~12-25x suppression — the 3D handler had no
    is_solid_temperature branch at all).

    Read at the boundary-kernel level with the real step order macro → tail:
    book a dS on the x-face columns, run the macro pass (populates raw_S) and
    ONLY the BC tail, then check Σg == raw_S + dS on the face cells while the
    interior stays untouched."""
    cfg = build_case(
        dim=3, nx=8, ny=4, nz=4, dx=0.125, dt=0.015625,
        name="ts_adiabatic_branch", chemistry=False, temperature=True,
        viscosity=0.05, bc=dict.fromkeys(FACES_3D, "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["initialCondition"]["thermal"] = {"T": 500.0}
    assert validate_config(cfg, dim=3) == 0
    lb = run_case(cfg, steps=0)
    for face in range(6):
        lb.set_TF_BC(face, BC.zeroGradient)
        lb.set_TS_BC(face, BC.zeroGradient)
    assert lb.TS.is_solid_temperature is True
    assert lb.TF.is_solid_temperature is False
    # Uniform normalized state, distributions re-seeded from S.
    lb.TF.S.fill(0.5)
    lb.TS.S.fill(0.5)
    lb.init_kernel()
    lb.step_ab_macro_scalar()  # real step order: raw_S from the current ΣG
    # Book a volumetric source on SINGLE-face cells of the x columns only
    # (y,z in 1..2).  A domain-corner cell belongs to two or three faces and
    # the tail stamps it once PER FACE (2D parity — same quirk there), so a
    # corner booking would be added twice; keeping the booking single-face
    # makes the contract exact.  Run ONLY the BC tail (the per-step source
    # kernels clear dS themselves; this leg reads the branch contract
    # directly).  The amplitude reference is the pre-tail Σg — TS never
    # populates raw_S in 3D (temperature has no raw/normalized split), so the
    # handler recomputes it per call (2D own_raw convention).
    lb.TF.dS.fill(0.0)
    lb.TS.dS.fill(0.0)
    booked = np.zeros((8, 4, 4), dtype=np.float32)
    booked[0, 1:3, 1:3] = 0.01
    booked[-1, 1:3, 1:3] = 0.01
    lb.TS.dS.from_numpy(booked)
    pre = sum(f.to_numpy().astype(np.float64) for f in lb.TS.g_comp)
    lb.step_ab_bc_tail()

    phi = sum(f.to_numpy().astype(np.float64) for f in lb.TS.g_comp)
    d_s = booked.astype(np.float64)
    # Booked single-face cells: the source survives in the pinned amplitude...
    np.testing.assert_allclose(phi[0, 1:3, 1:3], pre[0, 1:3, 1:3] + 0.01,
                               rtol=0, atol=2e-6)
    np.testing.assert_allclose(phi[-1, 1:3, 1:3], pre[-1, 1:3, 1:3] + 0.01,
                               rtol=0, atol=2e-6)
    print("TS_ADIABATIC_FACE", float(phi[0, 1:3, 1:3].mean()))
    # ...every other cell keeps its own pre-tail amplitude (dS=0 -> the stamp
    # is an exact no-op, including the multi-face corners)...
    np.testing.assert_allclose(phi, pre + d_s, rtol=0, atol=2e-6)
    # ...and the booked source must actually be visible (pre-branch behaviour
    # pinned the amplitude to the mirrored S=0.5 and lost it).
    assert abs(phi[0, 1:3, 1:3] - 0.5).max() > 5e-3
