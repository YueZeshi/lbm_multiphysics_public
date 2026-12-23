"""`conductivity.type: eucken` must be the SAME gas book on 3D/2D as on ax.

Defect (2026-11-15, park6 30 s parity ladder): every 3D twin had to fall back to
``type: polynomial`` because 3D refused ``eucken`` with *"3D has no gas-state
book"* -- a message that went stale when ``LBM3D/_pressure.py::set_gas_state``
landed. The park6 polynomial coefficients are a LOW-TEMPERATURE fit: they return
0.0247 W/(m K) at 300 K (N2: 0.0259, good) but 0.178 W/(m K) at 879 K where N2 is
0.062 and Eucken is 0.060. At 30 s that 2.75x over-conducts the gap gas and is worth
+47.3 K on the pellet surface -- it was the dominant residual of the 3D-vs-ax
comparison, and it is a CALIPER difference: ax runs Eucken, the twin could not.

What this file pins:

1. **Census** -- the shared kernel helper, the shared setter and the per-format
   gas-state backstops all exist (a missing setter makes the loader raise, a missing
   helper is a compile-time AttributeError inside ``ti.static``).
2. **The number** -- ``k = mu(T)*Cv*(1.32 + 1.77*R/Cv)``, ``Cv = cp - R`` with
   ``mu`` the DYNAMIC Sutherland viscosity in Pa s, reproduced on both formats to
   float32 precision against a hand computation (this is the ax formula).
3. **The diffusivity site moves with it** -- Eucken forces ``alpha = k/(rho_phys*cp)``
   and deliberately SKIPS the pore-tortuosity divisor, mirroring
   ``LBM_ax/_step_sources.py:509-515``; otherwise capacity and diffusivity would read
   two different densities (the defect ``test_capacity_volumetric_2d3d`` covers).
4. **No silent R = 0** -- arming Eucken without ``flowProperties.gasState`` raises at
   ``init_simulation`` naming the key, instead of returning ``cp*mu*1.32``.

Taichi gotcha this file works around: a compiled kernel is cached by ``__qualname__``
(plus arguments), NOT by source text, so every probe below is a distinct function
object and each test is written per format rather than parametrized.

Role:
    Gate for the 2D/3D modified-Eucken gas conductivity (`conductivity.type: eucken`).
Callers:
    ``pytest`` (fast lane). Related: ``tests/axisym/test_ax_eucken_*.py`` (the ax
    side), ``src/LBM/common/_thermal_base.py::eucken_conductivity``,
    ``src/LBM/common/_shared_io.py::set_fluid_conductivity_eucken``.
"""

from pathlib import Path

import pytest
import taichi as ti

from LBM.common._thermal_base import fluid_conductivity, fluid_diff_coefficient
from LBM.util.flag import CONDUCTIVITY_MODEL, THERMAL_DIFF_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]

SRC = Path(__file__).resolve().parents[2] / "src"
THERMAL = SRC / "LBM" / "common" / "_thermal_base.py"
SHARED_IO = SRC / "LBM" / "common" / "_shared_io.py"

#: Sutherland pair the park6 configs use (N2, dynamic basis).
AS_SUTH = 1.67212e-06
TS_SUTH = 170.672
#: Gas state of the park6 twins.
P0 = 1.0e5
R_SPEC = 287.0
T_HOT = 879.0
CP_CONST = 1000.0  # default THERMO_MODEL.CONSTANT `cm`
DX = 0.001
DT = 1e-6


def _ax_eucken_k(mu, cp, r_spec):
    """Hand copy of `LBM_ax/_eucken.py::eucken_conductivity`."""
    cv = cp - r_spec
    return mu * cv * (1.32 + 1.77 * r_spec / cv)


def _sutherland_mu(t_phys):
    return AS_SUTH * t_phys**1.5 / (t_phys + TS_SUTH)


def _build_3d():
    from LBM.LBM3D import LBM3DSolver as Solver

    s = Solver(X=0.006, Y=0.006, Z=0.006, dx=DX, dt=DT, isThermal=True)
    s.TF.v_ref, s.TF.v_scale = T_HOT, 1.0
    s.set_gas_state(P0, R_SPEC, T_HOT)
    s.set_viscosity_sutherland(AS_SUTH, TS_SUTH, dynamic=True)
    s.set_fluid_conductivity_eucken()
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)
    ti.sync()
    return s


def _build_2d():
    from LBM.LBM2D import LBM2DSolver as Solver

    s = Solver(X=0.006, Y=0.006, Z=0.001, dx=DX, dt=DT, isThermal=True)
    s.TF.v_ref, s.TF.v_scale = T_HOT, 1.0
    s.set_gas_state(P0, R_SPEC, T_HOT)
    s.set_viscosity_sutherland(AS_SUTH, TS_SUTH, dynamic=True)
    s.set_fluid_conductivity_eucken()
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)
    ti.sync()
    return s


def test_eucken_helper_setter_and_backstops_are_declared():
    thermal = THERMAL.read_text(encoding="utf-8")
    assert "def eucken_conductivity(tf, i):" in thermal, (
        "the shared thermal layer must own the Eucken arithmetic; per-format copies "
        "would drift (R13)"
    )
    assert "EUCKEN_C1 + EUCKEN_C2 * tf.LBM._gas_R / cv" in thermal, (
        "the kernel must use the shared EUCKEN_C1/C2 constants, not literals"
    )
    assert "def set_fluid_conductivity_eucken(" in SHARED_IO.read_text(encoding="utf-8"), (
        "the shared I/O mixin must expose set_fluid_conductivity_eucken; without it "
        "the loader raises and no format can run the ax caliper"
    )
    for rel in ("LBM2D/_initialize.py", "LBM3D/_initialize.py"):
        text = (SRC / "LBM" / rel).read_text(encoding="utf-8")
        assert "Cv = cp - R" in text, (
            f"{rel} must carry the gas-state backstop for the eucken arm: with R = 0 "
            f"the kernel silently returns cp*mu*1.32"
        )
        assert "CONDUCTIVITY_MODEL.EUCKEN" in text, (
            f"{rel} must test the model enum the kernel dispatches on"
        )


@ti.kernel
def _probe_k_3d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 2])
    out[0] = fluid_conductivity(s.TF, i)


@ti.kernel
def _probe_k_2d(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 0])
    out[0] = fluid_conductivity(s.TF, i)


def test_3d_eucken_k_matches_the_ax_formula():
    s = _build_3d()
    out = ti.field(ti.f32, shape=1)
    _probe_k_3d(s, out)
    ti.sync()
    got = float(out[0])
    want = _ax_eucken_k(_sutherland_mu(T_HOT), CP_CONST, R_SPEC)
    assert want > 0.0
    assert got == pytest.approx(want, rel=2e-4), (
        f"3D Eucken k = {got:.6g} W/(m K), ax formula gives {want:.6g} "
        f"(N2 at 879 K is ~0.062; the park6 polynomial returns 0.178)"
    )


def test_2d_eucken_k_matches_the_ax_formula():
    s = _build_2d()
    out = ti.field(ti.f32, shape=1)
    _probe_k_2d(s, out)
    ti.sync()
    got = float(out[0])
    want = _ax_eucken_k(_sutherland_mu(T_HOT), CP_CONST, R_SPEC)
    assert got == pytest.approx(want, rel=2e-4), (
        f"2D Eucken k = {got:.6g} W/(m K), ax formula gives {want:.6g}"
    )


@ti.kernel
def _probe_d_3d_armed(s: ti.template(), out: ti.template()):
    i = ti.Vector([2, 2, 2])
    out[0] = fluid_diff_coefficient(s.TF, i)
    out[1] = s._rho_phys(i)
    out[2] = s.TF.capacity_m(i)


def test_eucken_diffusivity_uses_the_physical_density_and_skips_the_pore_divisor():
    s = _build_3d()
    s._fluid_capacity_volumetric = True  # must NOT divide the Eucken alpha by eps
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    s.solid.fill(0.6)  # a porous cell: the pore divisor would cost 2.5x
    ti.sync()

    out = ti.field(ti.f32, shape=3)
    _probe_d_3d_armed(s, out)
    ti.sync()
    d_lu, rho_phys, cp = float(out[0]), float(out[1]), float(out[2])

    k = _ax_eucken_k(_sutherland_mu(T_HOT), cp, R_SPEC)
    want = k / rho_phys / cp * DT / DX**2
    assert d_lu == pytest.approx(want, rel=3e-4), (
        f"Eucken alpha must be k/(rho_phys*cp) -- got {d_lu:.6g}, "
        f"k/(rho_phys*cp)*dt/dx^2 = {want:.6g}"
    )
    assert rho_phys < 0.9, (
        f"rho_phys = {rho_phys} did not move away from the lattice 1.0 -- the leg "
        f"has no teeth (no gas state?)"
    )
    eps_divisor = want / max(1.0 - 0.6, 1e-12)
    assert not d_lu == pytest.approx(eps_divisor, rel=1e-3), (
        "the Eucken branch must SKIP the pore-tortuosity divisor (ax does); it was "
        "divided by (1 - solid)"
    )


def test_eucken_without_gas_state_raises_naming_the_key():
    from LBM.LBM3D import LBM3DSolver as Solver3D

    s3 = Solver3D(X=0.006, Y=0.006, Z=0.006, dx=DX, dt=DT, isThermal=True)
    s3.set_viscosity_sutherland(AS_SUTH, TS_SUTH, dynamic=False)
    s3.set_fluid_conductivity_eucken()
    with pytest.raises(ValueError, match="gasState"):
        s3.init_simulation()

    from LBM.LBM2D import LBM2DSolver as Solver2D

    s2 = Solver2D(X=0.006, Y=0.006, Z=0.001, dx=DX, dt=DT, isThermal=True)
    s2.set_viscosity_sutherland(AS_SUTH, TS_SUTH, dynamic=False)
    s2.set_fluid_conductivity_eucken()
    with pytest.raises(ValueError, match="gasState"):
        s2.init_simulation()


def test_eucken_replaces_a_polynomial_record_rather_than_stacking():
    """The enum is single-valued: the last setter wins (no stale poly read)."""
    s = _build_3d()
    s.set_fluid_conductivity_poly([0.178, 0.0, 0.0, 0.0, 0.0])
    s.set_fluid_conductivity_eucken()
    assert s.TF.conductivity_model == CONDUCTIVITY_MODEL.EUCKEN
    out = ti.field(ti.f32, shape=1)
    _probe_k_3d(s, out)
    ti.sync()
    assert float(out[0]) == pytest.approx(
        _ax_eucken_k(_sutherland_mu(T_HOT), CP_CONST, R_SPEC), rel=2e-4
    )
