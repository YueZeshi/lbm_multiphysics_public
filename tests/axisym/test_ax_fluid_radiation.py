"""Gas-phase radiation in the axisymmetric format (H8 parity).

``radiationProperties.fluidExchangeSurface`` used to be *silently skipped* on
the axisymmetric solver with

    "ignored: this solver has no fluid-phase radiation kernel (ax-only gap, H8)"

while 2D and 3D both heat the gas from a dedicated surface field.  This module
pins the port :

  L1 parity       — ax allocates ``TS_fluid_radiation_surface`` with the same
                    shape as the solid accumulator, exactly zero by default,
                    and the compile-time arm ``_fluid_radiation_active`` is off.
  L2 live         — with ONLY the gas field set, the gas heats at the analytic
                    radiative rate ``eps*sigma*(S/V)*(Tamb^4 - T_f^4)*dt/cap``.
                    Without this leg the rest would pass vacuously on an inert
                    consumer (the repo's "空转门" rule, R62/R70).
  L3 independent  — the gas trajectory does not respond to the SOLID accumulator
                    at all: filling ``TS_radiation_surface`` with a huge number
                    must leave it bit-identical.  This is the double-count leg
                    (porous cells carry both shares in the accumulator).
  L4 neutrality   — no shipped axisymmetric config arms the key, so the port
                    cannot move an archived ax radiation number (R69).  The scan
                    self-checks that it read the one 3D config that does use it.

Consumer: ``src/LBM/LBM_ax/_step_sources.py`` (TF source, gated
``ti.static(self.LBM._fluid_radiation_active)``).
Writer:    ``src/LBM/app.py::_load_radiation_props`` (fluid complement mask).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.scalar

DX, DT = 1e-3, 1e-5
NR, NZ = 6, 6
CP_F = 1000.0
T_AMB = 800.0
T_REF, T_SCALE = 300.0, 1000.0
S_V = 1.0e4                      # gas-side S/V [1/m]
SIGMA = 5.67e-8
REPO_ROOT = Path(__file__).resolve().parents[2]
STEPS = 5
CELL = (NR // 2, NZ // 2)        # interior cell away from every boundary


def _build(arm: bool) -> LBM2DAxialSolver:
    s = LBM2DAxialSolver(
        Lx=DX * (NR - 1), Ly=DX * NZ, nz=NZ, dx=DX, dt=DT,
        name="ax_gas_rad", isThermal=True, isChemical=False, isRadiation=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.eos = 1
    s.visco = 0.02
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(0.1)
    s.set_solid_thermal_diff(0.1)
    s.set_fluid_capacity(CP_F)
    s.set_solid_capacity(1500.0)
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.solid.fill(0.0)            # pure gas everywhere: no solid consumer can fire
    s.rhos.fill(400.0)
    s.TF_S.fill(0.0)             # gas at T_REF = 300 K
    s.TS_S.fill(0.0)
    s.init_simulation()
    s.set_time_lattice(DT)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(1.0)
    if arm:
        # What app._load_radiation_props writes: sv*dx on the fluid complement.
        s.TS_fluid_radiation_surface.fill(S_V * DX)
        s._fluid_radiation_active = True
    return s


def _gas(s: LBM2DAxialSolver) -> np.ndarray:
    return s.TF_S.to_numpy().astype(np.float64)


def _run(s: LBM2DAxialSolver, steps: int = 1) -> np.ndarray:
    for _ in range(steps):
        s.step()
    return _gas(s)


def test_l1_ax_allocates_the_dedicated_gas_field():
    """L1: dedicated field exists, mirrors the solid shape, defaults to zero."""
    s = _build(arm=False)
    gas = s.TS_fluid_radiation_surface.to_numpy()
    solid_field = s.TS_radiation_surface.to_numpy()
    assert gas.shape == solid_field.shape
    assert np.all(gas == 0.0), "gas radiation field must default to zero"
    assert s._fluid_radiation_active is False, (
        "the compile-time arm must stay off unless the loader sets it — "
        "archived ax legs have to stay bit-identical")
    # The proxy used by the shared loader must reach the field.
    assert hasattr(s.TS, "fluid_radiation_surface")


def test_l2_the_gas_phase_heats_at_the_radiative_rate():
    """L2 (live): one step of gas heating == eps*sigma*S_V*(Tamb^4-T_f^4)*dt/cap.

    Phase detail : the ax scalar pass APPLIES ``TF_dS`` in the macro
    kernel that runs BEFORE the source kernel of the same step, so a source
    written on step N lands on step N+1 — every ax source has that explicit
    lag (chemistry included).  With two steps, exactly ONE contribution has
    landed, so the analytic comparison is one step at the initial gas
    temperature; the increment is what pins the amplitude.
    """
    cold = _build(arm=False)
    hot = _build(arm=True)
    t_f0 = T_REF + float(_gas(hot)[CELL]) * T_SCALE
    _run(cold, 1)
    _run(hot, 1)
    assert np.array_equal(_gas(cold), _gas(hot)), (
        "the first step must not heat the gas yet (TF_dS is applied on the next "
        "macro pass); if this fires the apply order changed")
    _run(cold, 1)
    _run(hot, 1)
    i, j = CELL
    radiative = float(_gas(hot)[i, j] - _gas(cold)[i, j]) * T_SCALE
    expected = SIGMA * S_V * (T_AMB ** 4 - t_f0 ** 4) * DT / CP_F
    assert expected > 0.0
    rel = abs(radiative - expected) / expected
    print(f"\nL2 one-step gas deltaT: measured {radiative:.6e} K, "
          f"analytic {expected:.6e} K (rel {rel:.2e})")
    assert rel < 5e-2, (
        f"gas heating does not follow the analytic radiative rate: "
        f"measured {radiative:.3e} K vs {expected:.3e} K in one applied step")


def test_l3_the_gas_reads_only_the_dedicated_field():
    """L3 (independent): the solid accumulator cannot reach the gas consumer."""
    hot = _build(arm=True)
    polluted = _build(arm=True)
    # Porous cells would carry BOTH shares in the accumulator; a consumer that
    # reads it double counts.  Deliberately fill it with something enormous.
    polluted.TS_radiation_surface.fill(1.0e6)
    hot_traj = _run(hot, STEPS)
    pol_traj = _run(polluted, STEPS)
    assert np.array_equal(hot_traj, pol_traj), (
        "gas trajectory moved when the SOLID accumulator changed — the ax gas "
        "block is reading TS_radiation_surface instead of "
        "TS_fluid_radiation_surface (H8 double count)")


def test_l4_no_shipped_axisymmetric_config_arms_the_key():
    """L4 (neutrality): the opt-in key stays unused by axisymmetric configs."""
    arms: list[Path] = []
    ax_armed: list[str] = []
    for root in ("configs", "benchmarks"):
        for path in sorted((REPO_ROOT / root).rglob("*.yaml")):
            try:
                cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError:  # pragma: no cover - malformed drafts
                continue
            if not isinstance(cfg, dict):
                continue
            rad = (cfg.get("radiationProperties") or {})
            sv = float(rad.get("fluidExchangeSurface", 0) or 0)
            if sv <= 0.0:
                continue
            arms.append(path)
            basic = cfg.get("basic") or {}
            axisym = bool(basic.get("axisym", False)) or (
                str(basic.get("dimension", "")) == "2"
                and str(basic.get("axisymmetric", "")).lower() in ("true", "1"))
            if axisym:
                ax_armed.append(str(path.relative_to(REPO_ROOT)))
    # Teeth first (R62): the scan has to read the one 3D config that uses it.
    assert arms, ("no config under configs/ or benchmarks/ sets "
                  "fluidExchangeSurface — the scan read nothing")
    assert any(p.name == "park_open_3d_fex.yaml" for p in arms), (
        "expected configs/park_open_3d_fex.yaml to be the shipped user of the "
        f"key; found: {[p.name for p in arms]}")
    assert not ax_armed, (
        "an axisymmetric config now arms fluidExchangeSurface — that is the "
        f"new opt-in; record the leg in the report first: {ax_armed}")
