"""3D gas state and the explicit p / rho_g ledger (LBM3D/_pressure.py).

Role:
    Pin the three properties the 3D pressure ledger promises:
      1. the published `p_abs` / `rho_g` equal the affine map the lattice already
         integrates (`p = P0 + k(T)(rho-1)`, `k = rho_ref(T) u_ref^2/3`,
         `rho_g = p/(R T)`) -- computed here in plain Python from the same inputs;
      2. without `flowProperties.gasState` the ledger refuses to arm and every
         accessor stays an identity (archived legs bit-identical);
      3. the capability probe: the 3D solver really carries `set_gas_state`,
         `pyro_lattice_increment` and `ab_pressure_evolution_step` (a mixin that
         silently fell out of the composite would otherwise only show up as a
         wrong temperature six hours into a production leg).
Callers:
    `make test-fast` (default lane); no GPU needed beyond the solver's own backend.
"""

from pathlib import Path

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

N = 6
BAND = (300.0, 400.0)
P0 = 101325.0
R_GAS = 296.803          # N2, J/(kg K)
T_SEED = 600.0           # K, well inside the band so the map is exercised


def _make() -> LBM3DSolver:
    s = LBM3DSolver(
        float(N), float(N), float(N), 1.0, 1.0, "pressure_ledger_3d",
        isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange(list(BAND))
    s.set_solid_Trange(list(BAND))
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_thermal_diff(0.01)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.TF.S.fill((T_SEED - float(s.TF.v_ref)) / float(s.TF.v_scale))
    s.TS.S.fill((T_SEED - float(s.TS.v_ref)) / float(s.TS.v_scale))
    s.init_kernel()
    return s


def _expected(T: float, rho: float):
    """Host-side mirror of common/_pressure_ledger.py (same arithmetic, same order)."""
    u_ref = 1.0 / 1.0                      # dx = dt = 1 in this fixture
    rho_ref = P0 / (R_GAS * T)
    k = rho_ref * u_ref * u_ref / 3.0
    p_abs = P0 + k * (rho - 1.0)
    return p_abs, p_abs / (R_GAS * T)


def test_capability_probe():
    s = LBM3DSolver(4.0, 4.0, 4.0, 1.0, 1.0, "probe", isThermal=False)
    for name in ("set_gas_state", "pyro_lattice_increment", "ab_pressure_evolution_step",
                 "_rho_phys", "set_pressure_evolution"):
        assert hasattr(s, name), f"3D solver lost {name}"


def test_refuses_to_arm_without_gas_state():
    s = _make()
    with pytest.raises(ValueError, match="gasState"):
        s.set_pressure_evolution(True)
    assert s.pressure_summary()["enabled"] is False


def test_publishes_the_affine_map():
    s = _make()
    s.set_gas_state(P0, R_GAS, 879.0)
    s.set_pressure_evolution(True)
    for _ in range(2):
        s.step()

    rho = s.rho.to_numpy().astype(np.float64)
    T = float(s.TF.v_ref) + s.TF.S.to_numpy().astype(np.float64) * float(s.TF.v_scale)
    p, rho_g = _expected(T, rho)

    got_p = s._p_abs.to_numpy().astype(np.float64)
    got_rho = s._p_rho_g.to_numpy().astype(np.float64)
    assert np.isfinite(got_p).all() and np.isfinite(got_rho).all()
    # f32 fields vs an f64 host mirror: 1e-4 relative is far above the rounding floor
    # (measured max rel err ~2e-7) and far below any physics difference worth a gate.
    assert np.max(np.abs(got_p - p) / np.abs(p)) < 1e-4
    assert np.max(np.abs(got_rho - rho_g) / np.abs(rho_g)) < 1e-4
    # Activity: the fixture must sit on a real (T, rho) point, not on the identity.
    assert abs(float(np.mean(T)) - T_SEED) < 5.0
    summary = s.pressure_summary()
    assert summary["enabled"] is True
    assert summary["rho_g_min"] > 0.0


def test_ledger_is_a_no_op_when_not_armed():
    s = _make()
    for _ in range(2):
        s.step()
    assert s.pressure_summary() == {"enabled": False}


# ---------------------------------------------------------------------------
# Gas heat-capacity density book: `thermalPropertiesFluid.capacityDensity`.
# ax has had `physical` (cp*_rho_phys) since the thermal books audit; the 3D twins
# could not express it, so ax's gas carried 1/rho_g = 2.58x less volumetric capacity
# at 879 K. With the 3D ledger in place the key is now legal on all three formats --
# and it must not degrade into a silently-inert switch (R16): the loader validates
# it, `common/_thermal_base.volumetric_heat_capacity_fluid` must read it.
# ---------------------------------------------------------------------------


def test_capacity_density_flag_is_consumed_not_just_declared():
    root = Path(__file__).resolve().parents[2] / "src" / "LBM"
    helper = (root / "common" / "_thermal_base.py").read_text(encoding="utf-8")
    assert "_fluid_capacity_density_physical" in helper, (
        "volumetric_heat_capacity_fluid lost the physical-density branch: the loader "
        "would accept capacityDensity: physical and do nothing"
    )
    assert "_rho_phys(i)" in helper
    for rel in ("LBM2D/_core.py", "LBM3D/_core.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "_fluid_capacity_density_physical = False" in src, (
            f"{rel} stopped declaring the flag; every capacityDensity config in that "
            "format would then raise AttributeError instead of the documented default"
        )


def test_capacity_density_physical_reads_rho_g():
    """`capacityDensity: physical` must divide by rho_g through the production helper.

    The book is a compile-time (`ti.static`) branch, so this leg pins the *wiring*:
    the flag defaults OFF on the 3D base, and the helper that every TF heat source
    calls switches to `_rho_phys` when it is armed. Without this pin the loader would
    accept `capacityDensity: physical` on 3D and silently keep `cp*rho_lattice` -- the
    exact no-fallback failure R16 forbids (ax's gas carried 1/rho_g = 2.58x less
    volumetric capacity at 879 K, so the gap is worth 2.58x in the exchange term).
    """
    s = _make()
    assert s._fluid_capacity_density_physical is False, (
        "the archived (lattice) book must stay the default"
    )
    root = Path(__file__).resolve().parents[2] / "src" / "LBM"
    helper = (root / "common" / "_thermal_base.py").read_text(encoding="utf-8")
    assert "if ti.static(tf.LBM._fluid_capacity_density_physical):" in helper
    assert "tf.LBM._rho_phys(i)" in helper
    # and the archived branch must still be there, else the flag would be mandatory
    assert "tf.LBM.rho[i]" in helper
