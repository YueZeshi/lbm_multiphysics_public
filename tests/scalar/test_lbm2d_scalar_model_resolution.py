"""LBM2D scalar-model resolution — migrated from the LBM3D audit (H1/H3).

Two defect classes were found in LBM3D and audited here for their LBM2D twins.
Both were *structurally invisible* to the existing suite: no test in
``tests/scalar`` ever combined MRT with a state-dependent diffusivity model,
and no test ever asked a species what its *compiled* kernel reads.

H1 mirror -- MRO shadowing (``Specie``)
    ``ScalarField.diff_coefficient`` returns ``_D_phys * dt / dx**2`` and never
    consults ``diff_model``.  With the old bases ``class Specie(ScalarField,
    SpecieMixin)`` that method shadowed ``SpecieMixin.diff_coefficient``, so
    every non-CONSTANT species model was dropped -- and CONSTANT only survived
    because ``set_specie_diff`` happens to write ``_D_phys`` as a side channel
    (``common/_shared_io.py``).  Fixed by mixin-first bases, mirroring
    ``LBM3D/_chemical.py``.

H3 mirror -- baked MRT flux-moment rate
    ``ScalarField._init_mrt_rates()`` bakes ``s_mrt_q5 = [0, w, w, 1, 1]``
    *once* from the init-time ``_D_phys``, in f32.  ``mrt_collide_D2Q5`` relaxed
    the D2Q5 flux moments (m1/m2) with that constant and never read its ``tau``
    argument, so a DERIVED/PRANDTL/Schmidt model silently became one init-time
    number -- while BGK, which calls ``field.tau(i)`` per cell, kept honouring
    it.  Three setters never touched ``_D_phys`` at all:
    ``set_{fluid,solid}_thermal_diff_derived``, ``set_fluid_Prandtl``,
    ``set_specie_diff_Schmidt``.  A Schmidt species left ``_D_phys = 0`` so the
    bake wrote ``omega = 0``: the flux moments stop relaxing *towards
    equilibrium* -- which is free streaming, not no streaming (measured 13.1x
    the configured rate, not zero).

    The switch is **per field**, not unconditional: ``mrt_collide_D2Q5`` is
    shared with LBM_ax, and routing a CONSTANT field through the f64 local
    ``1/tau`` moves it off its f32-quantised baked value (measured rel
    1.5e-08 over 50 steps) -- it would break archived numbers for no physical
    gain.  ``LBM_ax`` pins ``local_flux_rate=False`` at its two call sites.

Full discovery evidence: ``scripts/experiments/scalar_mrt_flux_rate_probe.py``
and ``scripts/experiments/specie_diff_model_resolution_probe.py``.

Lane note (AGENTS "a green light is not a proof"): the structural pins are pure
Python and run in the default ``-m 'not slow'`` lane; the behavioural pins JIT
and are ``slow`` -- so naming the lane matters when reporting this file.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

from LBM.common._specie_base import SpecieMixin
from LBM.LBM2D import LBM2DSolver
from LBM.LBM2D._chemical import Specie
from LBM.LBM2D._scalarField import ScalarField
from LBM.util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    DIFF_MODEL,
    STREAMING_MODEL,
    THERMAL_DIFF_MODEL,
)

# ── shared magnitudes ────────────────────────────────────────────────
# dx=1e-3, dt=1e-5 => dt/dx**2 = 10.  Every leg targets D_lu = 0.05, which is
# *above* the 2D scalar omega floor (TAU_SCALAR_MIN => D_lu ~ 4.2735e-3 -- a
# floor-clamped leg cannot discriminate models) and small enough that a blob
# stays well inside the 48-cell periodic box over the sampling window.
NX, NY = 48, 3
DX, DT = 1e-3, 1e-5
SCALE = DT / DX**2
TARGET_DLU = 0.05
D_PHYS = TARGET_DLU / SCALE
KAPPA, CP = 0.2, 4000.0             # DERIVED: kappa / (rho=1 * cp) = D_PHYS
PR = 1.0
NU_PHYS = TARGET_DLU * PR / SCALE   # PRANDTL: nu_lu / Pr = TARGET_DLU
SC = 0.7
SIGMA0 = 4.0
STEPS = 150


# ── structural pins (default lane, no JIT) ───────────────────────────
def test_specie_diff_coefficient_resolves_to_the_model_aware_mixin():
    """H1 mirror: the MRO must keep the model-aware reader in front.

    Pinned as an identity rather than a behaviour so a future re-ordering fails
    here, in the fast lane, instead of silently re-dropping every non-CONSTANT
    species model.
    """
    assert Specie.diff_coefficient is SpecieMixin.diff_coefficient
    assert Specie.__mro__.index(SpecieMixin) < Specie.__mro__.index(ScalarField)


class _Stub:
    """Enough of a scalar field to evaluate the compile-time flag in Python."""

    flag = ScalarField._mrt_local_flux_rate


def _flag_of(**attrs):
    stub = _Stub()
    for name, value in attrs.items():
        setattr(stub, name, value)
    return bool(_Stub.flag.fget(stub))


@pytest.mark.parametrize(
    ("model", "want"),
    [(THERMAL_DIFF_MODEL.CONSTANT, False),
     (THERMAL_DIFF_MODEL.DERIVED, True),
     (THERMAL_DIFF_MODEL.PRANDTL, True)],
)
def test_tf_flag_is_per_model(model, want):
    """CONSTANT keeps the baked table; a state-dependent model does not."""
    assert _flag_of(thermal_diff_model=model) is want


@pytest.mark.parametrize(
    ("model", "want"),
    [(DIFF_MODEL.CONSTANT, False),
     (DIFF_MODEL.SCHMIDT, True),
     # An unset model still reads the kernel's own diffusivity: the baked
     # alternative for such a species is omega = 0 (from _D_phys = 0), i.e. an
     # unrelaxed flux moment.
     (DIFF_MODEL.NONE, True)],
)
def test_specie_flag_is_per_model(model, want):
    assert _flag_of(diff_model=model) is want


def test_field_without_a_diffusivity_model_keeps_the_baked_table():
    """A field that never sets a model has nothing that could go stale."""
    assert _flag_of() is False


# ── fixture ──────────────────────────────────────────────────────────
def _configure(s, leg):
    """Apply one diffusivity-model leg to a freshly built solver."""
    s.visco[None] = NU_PHYS          # physical m^2/s (the kernel scales it)
    if leg.startswith("TF"):
        if leg.endswith("CONSTANT"):
            s.set_fluid_thermal_diff(D_PHYS)
        elif leg.endswith("DERIVED"):
            s.set_fluid_conductivity(KAPPA)
            s.set_fluid_capacity(CP)
            s.set_fluid_thermal_diff_derived()
        else:
            s.set_fluid_Prandtl(PR)
    else:
        s.set_specie_viscosity("sp", D_PHYS * SC)   # Schmidt: D = nu/Sc
        s.set_specie_diff_Schmidt("sp", SC)


def _build(leg, collision):
    """Solver with one leg configured; Gaussian blob seeded; all faces periodic."""
    thermal = leg.startswith("TF")
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"mrtres_{leg.replace(' ', '_')}_{collision.name}",
        isThermal=thermal, isChemical=not thermal,
        collision_model=collision,
        # MRT auto-selects AA unless pinned -- a streaming change would
        # confound the BGK-vs-MRT comparison.
        streaming_model=STREAMING_MODEL.AB,
    )
    if thermal:
        s.set_solid_Trange([300.0, 1300.0])
        s.set_fluid_Trange([300.0, 1300.0])
    else:
        s.add_species("sp", fixed=False, molar_mass=28.0)
    _configure(s, leg)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4)
    for f in range(4):
        if thermal:
            s.set_TF_BC(f, BC.periodic)
            s.set_TS_BC(f, BC.periodic)
        else:
            s.set_specie_BC("sp", f, BC.periodic)
    field = s.TF if thermal else s.species[0]
    x = (np.arange(NX) - NX // 2) ** 2
    prof = np.exp(-x / (2.0 * SIGMA0**2))[:, None, None]
    field.S.from_numpy(np.broadcast_to(prof, (s.nx, s.ny, s.nz)).copy())
    s.init_kernel()
    if not thermal:
        field.init_g_from_S()
    return s, field


def _variance(field):
    p = field.S.to_numpy()[..., 0][:, 0].astype(np.float64)
    x = np.arange(len(p))
    xbar = float((p * x).sum() / p.sum())
    return float((p * (x - xbar) ** 2).sum() / p.sum())


def _blob_dlu(leg, collision):
    """Diffusion rate the macro field actually shows: d(variance)/dstep / 2."""
    s, field = _build(leg, collision)
    v0 = _variance(field)
    for _ in range(STEPS):
        s.step()
    return (_variance(field) - v0) / STEPS / 2.0


@contextlib.contextmanager
def forced_flag(value):
    """Override the per-field compile-time flag for every scalar field.

    The flag is consumed when the *step* kernel traces (first ``step()``), so
    this has to wrap the stepping loop, not the construction.
    """
    orig = ScalarField.__dict__["_mrt_local_flux_rate"]
    ScalarField._mrt_local_flux_rate = property(lambda self: value)
    try:
        yield
    finally:
        ScalarField._mrt_local_flux_rate = orig


def _final_field(leg, flag):
    s, field = _build(leg, COLLISION_MODEL.MRT)
    ctx = forced_flag(flag) if flag is not None else contextlib.nullcontext()
    with ctx:
        for _ in range(50):
            s.step()
    return field.S.to_numpy()


# ── behavioural pins (slow lane: JIT) ────────────────────────────────
@pytest.mark.slow
@pytest.mark.scalar
@pytest.mark.parametrize("leg", ["TF DERIVED", "TF PRANDTL", "SP SCHMIDT"])
def test_mrt_reproduces_the_bgk_diffusion_of_a_state_dependent_model(leg):
    """H3 mirror, read through the physics rather than a printout.

    Pre-fix these legs measured 0.602x (TF: the stale construction default
    3e-5 m^2/s) and 13.14x (Schmidt: an unrelaxed flux moment, i.e. free
    streaming) of the rate BGK gives for the same model.
    """
    d_bgk = _blob_dlu(leg, COLLISION_MODEL.BGK)
    d_mrt = _blob_dlu(leg, COLLISION_MODEL.MRT)
    ratio = d_mrt / d_bgk
    assert 0.9 < ratio < 1.1, f"{leg}: MRT/BGK = {ratio:.3f}"


@pytest.mark.slow
@pytest.mark.scalar
def test_constant_leg_keeps_the_baked_table_bit_identically():
    """A CONSTANT field resolves to ``False``, so it stays on the f32-quantised
    baked rate it has always used -- the archived-number contract.

    The forced-``True`` leg is the other half of the story: the two paths agree
    to the point of the local rate being *the same number*, so the per-field
    flag is a bit-reproducibility device, not an accuracy device.  (In f64 the
    probe additionally measures that they are *not* bitwise equal -- rel
    1.5e-08 over 50 steps, ``scalar_mrt_flux_rate_probe.py const`` -- which is
    exactly why an unconditional switch was rejected for the shared kernel.)
    """
    natural = _final_field("TF CONSTANT", None)
    prefix = _final_field("TF CONSTANT", False)
    forced = _final_field("TF CONSTANT", True)
    assert np.array_equal(natural, prefix), "CONSTANT does not resolve to flag False"
    rel = float(np.max(np.abs(forced - natural)) / max(np.max(np.abs(natural)), 1e-30))
    assert rel < 1e-5, (
        f"local rate vs baked table differ by rel {rel:.2e} on a CONSTANT leg -- "
        "the two paths are no longer the same physics, so the flag is hiding a "
        "real difference and the CONSTANT bake needs re-deriving")
