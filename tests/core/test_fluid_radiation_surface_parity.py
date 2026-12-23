"""Gas-phase radiation reads a DEDICATED surface field — 2D/3D parity .

`radiationProperties.fluidExchangeSurface` gives the gas phase its own
radiating surface.  3D has always stored that share in a separate field,
``TS.fluid_radiation_surface`` (H8), because the solid field
``TS.radiation_surface`` is an ACCUMULATOR that a porous cell's entry contains
twice over: once for the solid's S/V and once for the gas's.  A gas-phase
consumer that reads the accumulator double counts in porous cells — the 3D
comment records the measurement (±25 K/step oscillation, gas-phase blow-up in
park_open_3d).

LBM2D had no such field: its gas-phase block
(``LBM2D/_step_sources.py``, ``step_ab_macro_scalar``) read the accumulator
directly. ports the 3D split.

Legs:
  L1  parity      — both formats allocate the dedicated field, same shape as
                    the solid one.
  L2  live        — with ONLY the gas field set, the gas phase still moves at
                    the analytic radiative rate.  Without this leg the rest
                    would pass vacuously on an inert consumer (the repo's
                    "空转门" failure mode: a gate that cannot fail).
  L3  independent — the gas-phase trajectory does not respond to the SOLID
                    accumulator at all: zeroing it or quadrupling it must give
                    bit-identical fields.  This is the double-count leg; a
                    consumer still reading the accumulator fails it.
  L4  neutrality  — no shipped LBM2D config sets ``fluidExchangeSurface``, so
                    the port cannot move an archived 2D radiation number.  The
                    new field defaults to zero and the only config using the
                    key is a 3D one.  Machine-checked over ``configs/``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util import constant
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.scalar

DX, DT = 1e-3, 1e-5
N = 6
S_V, EPS_EM = 100.0, 1.0
CP_F = 1000.0
T_AMB, T_HOT = 300.0, 800.0
T_REF, T_SCALE = 300.0, 1000.0
N_STEPS = 40
REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_2d() -> LBM2DSolver:
    s = LBM2DSolver(
        X=N * DX, Y=N * DX, Z=DX, dx=DX, dt=DT, name="gas_rad_2d",
        isThermal=True, isChemical=False, isRadiation=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_capacity(CP_F)
    for f in range(4):
        s.set_BC(f, BC_FLOW.periodic)
    s.init_simulation()
    s.solid.fill(0.0)
    s.rhos.fill(400.0)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(EPS_EM)
    return s


def _make_3d() -> LBM3DSolver:
    s = LBM3DSolver(
        N * DX, N * DX, N * DX, DX, DT, "gas_rad_3d",
        isThermal=True, isChemical=False, isRadiation=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_capacity(CP_F)
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic)
    s.init_simulation()
    s.solid.fill(0.0)
    s.rhos.fill(400.0)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(EPS_EM)
    return s


def _run_2d(s: LBM2DSolver, steps: int = N_STEPS) -> float:
    """Mean fluid temperature after ``steps``, in K."""
    for _ in range(steps):
        s.step()
    S = s.TF.S.to_numpy().astype(np.float64)
    return float(T_REF + T_SCALE * S.mean())


def test_L1_both_formats_allocate_the_dedicated_field():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s2, s3 = _make_2d(), _make_3d()
    for name, s in (("LBM2D", s2), ("LBM3D", s3)):
        assert hasattr(s.TS, "fluid_radiation_surface"), (
            f"{name}: TS has no fluid_radiation_surface — the gas-phase "
            "radiation consumer would read the solid accumulator (F07 double "
            "count in porous cells)"
        )
        solid_shape = np.shape(s.TS.radiation_surface.to_numpy())
        fluid_shape = np.shape(s.TS.fluid_radiation_surface.to_numpy())
        assert solid_shape == fluid_shape, (name, solid_shape, fluid_shape)


def test_L2_gas_radiation_is_live_in_2d_from_the_gas_field_alone():
    """Teeth: the block must actually respond, else L3 is vacuous.

    Analytic per-step cooling (2D energy convention, F21): the normalised
    source is ``dS = q·dt/(cp·ρ·v_scale)`` and ``T = v_ref + S·v_scale``, so
    the two normalisations cancel and ``ΔT/step = q·dt/(cp·ρ)`` with
    ``q = εσ·S_V·(T_amb⁴ − T⁴)`` per unit volume.  On this fixture that is
    ~0.023 K/step, i.e. ~0.9 K over the run — small on purpose, because the
    leg is about "responds at the right rate", not about magnitude.
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    s = _make_2d()
    s.TS.fluid_radiation_surface.fill(S_V * DX)   # gas share ONLY
    s.TS.radiation_surface.fill(0.0)              # solid share deliberately zero
    s.TF.S.fill((T_HOT - T_REF) / T_SCALE)
    s.init_kernel()

    t0 = float(T_REF + T_SCALE * s.TF.S.to_numpy().astype(np.float64).mean())
    t1 = _run_2d(s)
    q = EPS_EM * constant.SIGMA * S_V * (T_AMB**4 - T_HOT**4)
    cooling = -q * DT / (CP_F * 1.0) * N_STEPS      # > 0, the expected drop
    expected = T_HOT - cooling

    assert cooling > 0.5, (
        f"fixture is too weak to judge: analytic cooling {cooling:.4f} K — a "
        "dead consumer would still pass"
    )
    assert t1 < t0 - 0.5 * cooling, (
        f"2D gas phase barely moved ({t0:.1f} -> {t1:.1f} K, analytic drop "
        f"{cooling:.3f} K): the gas-phase radiation block is inert on the "
        "dedicated field"
    )
    assert abs(t1 - expected) < 0.2 * cooling, (
        f"2D gas radiation cooled to {t1:.2f} K, analytic {expected:.2f} K "
        f"(drop {cooling:.3f} K)"
    )


@pytest.mark.parametrize("solid_share", [0.0, 4.0])
def test_L3_gas_phase_ignores_the_solid_accumulator(solid_share):
    """The double-count leg: solid S/V must not reach the gas-phase source.

    On a legacy consumer this fails twice over: at ``solid_share=4`` the gas
    gets four times the radiative power it should.
    """
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=True)
    ref = _make_2d()
    ref.TS.fluid_radiation_surface.fill(S_V * DX)
    ref.TF.S.fill((T_HOT - T_REF) / T_SCALE)
    ref.init_kernel()
    t_ref = _run_2d(ref)

    s = _make_2d()
    s.TS.fluid_radiation_surface.fill(S_V * DX)
    s.TS.radiation_surface.fill(solid_share * S_V * DX)
    s.TF.S.fill((T_HOT - T_REF) / T_SCALE)
    s.init_kernel()
    t = _run_2d(s)

    assert t == t_ref, (
        f"2D gas trajectory moved with the SOLID accumulator "
        f"(solid_share={solid_share}): t={t!r} vs reference {t_ref!r} — the "
        "gas-phase source is still reading radiation_surface (F07 double count)"
    )


def test_L4_no_shipped_2d_config_sets_fluidExchangeSurface():
    """The neutrality argument, machine-checked.

    The port is bitwise-neutral for every archived 2D radiation case exactly
    when none of them drives the gas share: the new field defaults to zero and
    only ``fluidExchangeSurface`` fills it.

    Corpus + classifier come from ``config_corpus`` (git-tracked, recursive;
    **parsed** ``basic.dimension == 2`` without ``basic.axisym: true``).  The old
    form -- non-recursive working-tree glob plus a text regex for the flag --
    both counted the gitignored scratch ``configs/my_case.yaml`` as shipped (that
    is what turned this leg red on an unrelated machine state) and was blind to
    ``configs/studies/**`` and to the column-aligned spellings this repo keeps on
    purpose (``axisym    : true`` / ``dimension : 2``) -- the aligned ``dimension``
    form is the dangerous one: a genuine 2D offender used to be invisible here.
    """
    from config_corpus import dimension, is_axial, load, shipped_configs

    offenders = []
    for path in shipped_configs():
        text = path.read_text(encoding="utf-8", errors="replace")
        if "fluidExchangeSurface" not in text:
            continue
        cfg = load(path)
        if not isinstance(cfg, dict) or is_axial(cfg) or dimension(cfg) != 2:
            continue
        offenders.append(path.relative_to(REPO_ROOT).as_posix())
    assert not offenders, (
        "an LBM2D config drives the gas-phase radiation share: "
        f"{offenders} — the 2026-10-03 field split is NOT bitwise-neutral for "
        "it and its archived radiation numbers must be re-baselined first"
    )
