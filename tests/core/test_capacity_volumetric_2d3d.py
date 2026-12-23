"""`basic.fluidCapacityVolumetric` must MOVE the 2D/3D gas book, not be ignored.

Defect (found 2026-11-14 on the park6 3D campaign): every 3D config under
``configs/park6_3d_2026-11-01/`` declares ``basic.fluidCapacityVolumetric: true``,
and the loader answered with a warning -- *"axisymmetric-only key ... ignored"* --
because only ``LBM_ax`` owned ``set_fluid_capacity_volumetric``. The 3D gas side
therefore booked the WHOLE cell's heat capacity ``cp_g * rho`` while ax booked
``cp_g * rho * phi``; at ``phi = 0.4`` (the park6 particle) the gas phase carried
2.5x the physical thermal inertia, and the LTNE exchange handed the solid a
correspondingly wrong flux (``analytic_exchange_heat`` scales with ``c_f`` while
``c_f << c_s``). This is a CALIBER difference between two legs that the twin
generator billed as identical, not a modelling opinion.

The switch is compile-time (``ti.static``), so it must be settled before the
first step; OFF reproduces the archived digits exactly, which is what makes
arming it a measurement rather than a silent change of the benchmark.

What this file pins:

1. **Declaration census** -- 2D and 3D each declare ``_fluid_capacity_volumetric
   = False`` exactly once, and the shared I/O mixin carries the setter. A missing
   attribute is a compile-time ``AttributeError`` inside a ``ti.static`` read --
   the failure mode ``tests/core/test_capacity_ref_three_family_parity.py`` was
   written for.
2. **The factor is real** -- on a stamped porous cell the armed capacity is
   exactly ``eps`` times the disarmed one, and a free-fluid cell does not move.
3. **The diffusivity moves with it** -- ``DERIVED`` fluid diffusivity divides by
   the same ``eps`` (``alpha_g = k/(phi*rho*cp)``, ax's default), otherwise
   capacity would be per-pore and diffusion per-cell in one operator.
4. **The key reaches the solver at all** -- the loader applies it at FUNCTION
   level. Adding the setter alone was not enough: the application sat inside the
   ax branch, so 2D/3D ignored the key silently while ``hasattr`` answered true.
   Two 30 s park6 arms that differed only in this flag came out BIT-IDENTICAL
   (TS_surface 506.50 K both) and exposed it.

Taichi gotcha this file works around: a compiled kernel is cached by its
``__qualname__`` (plus call arguments), NOT by the source text, so re-declaring
the same nested ``probe`` twice in one test silently reuses the first
compilation and the flipped ``ti.static`` flag reads as stale. Every probe below
is therefore a DISTINCT function object with its own name, and every test is
written per format rather than parametrized (a parametrized function shares its
qualname across legs).

Role:
    Gate for the 2D/3D pore-volume gas capacity book (`fluidCapacityVolumetric`).
Callers:
    ``pytest`` (fast lane). Related: ``tests/axisym/test_ax_fluid_capacity_volumetric.py``
    (the same book on the ax side), ``src/LBM/common/_thermal_base.py``,
    ``src/LBM/common/_shared_io.py::set_fluid_capacity_volumetric``.
"""

import logging
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import (
    fluid_diff_coefficient,
    volumetric_heat_capacity_fluid,
)
from LBM.util.flag import THERMAL_DIFF_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.regression]

SRC = Path(__file__).resolve().parents[2] / "src"
THERMAL = SRC / "LBM" / "common" / "_thermal_base.py"
SHARED_IO = SRC / "LBM" / "common" / "_shared_io.py"

FAMILY_CORES = ("LBM2D/_core.py", "LBM3D/_core.py")

#: eps of the stamped porous cell. 0.4 is the park6 particle's porosity.
SOLID = 0.6
EPS = 1.0 - SOLID


def _build(fmt: str):
    """Minimal thermal solver of the requested family (fields are (nx, ny, nz))."""
    if fmt == "3d":
        from LBM.LBM3D import LBM3DSolver as Solver

        s = Solver(X=0.006, Y=0.006, Z=0.006, dx=0.001, dt=1e-6, isThermal=True)
    else:
        from LBM.LBM2D import LBM2DSolver as Solver

        s = Solver(X=0.006, Y=0.006, Z=0.001, dx=0.001, dt=1e-6, isThermal=True)
    s.init_simulation()
    s.rho.fill(1.0)
    s.TF.S.fill(0.0)
    return s


def _stamp(s, flat_idx: int, value: float) -> int:
    """Write ``solid`` at a flat C-order cell, whatever the declared field shape.

    NOTE this REPLACES the whole field, so call it once per solver: a second call
    with a zero value would erase the first cell (that is why the porous and the
    free cell are stamped by one call in ``_stamp_pair``).
    """
    shape = tuple(s.solid.shape)
    arr = np.zeros(int(np.prod(shape)), dtype=np.float32)
    arr[flat_idx] = value
    s.solid.from_numpy(arr.reshape(shape))
    ti.sync()
    return flat_idx


def _stamp_pair(s, porous_idx: int, solid_value: float):
    """Stamp ONE porous cell and leave the rest free; return (porous, free) indices."""
    shape = tuple(s.solid.shape)
    n = int(np.prod(shape))
    arr = np.zeros(n, dtype=np.float32)
    arr[porous_idx] = solid_value
    free_idx = porous_idx + 1 if porous_idx + 1 < n else 0
    if free_idx == porous_idx:
        raise AssertionError("the grid has a single cell -- no free cell to compare")
    s.solid.from_numpy(arr.reshape(shape))
    ti.sync()
    return porous_idx, free_idx


def _assert_pore_factor(off_porous, off_free, on_porous, on_free, label):
    """OFF inert, ON loses exactly eps in the porous cell, free cell unmoved."""
    assert off_porous > 0.0, "probe read a zero capacity -- the leg has no teeth"
    assert off_free == pytest.approx(off_porous, rel=1e-6), (
        f"{label}: OFF must book the same capacity in a free cell and a porous "
        f"cell -- the whole-cell book is the archived behaviour"
    )
    assert on_porous == pytest.approx(off_porous * EPS, rel=1e-5), (
        f"{label}: armed, the porous cell must lose exactly eps={EPS} of its gas "
        f"capacity (got {on_porous / max(off_porous, 1e-30):.6f}x)"
    )
    assert on_free == pytest.approx(off_free, rel=1e-6), (
        f"{label}: a free-fluid cell (eps = 1) must not move when the book is armed"
    )


def test_the_switch_is_declared_on_both_formats_and_settable_everywhere():
    for rel in FAMILY_CORES:
        text = (SRC / "LBM" / rel).read_text(encoding="utf-8")
        assert text.count("self._fluid_capacity_volumetric = False") == 1, (
            f"{rel} must declare `self._fluid_capacity_volumetric = False` exactly "
            f"once; a missing declaration raises AttributeError inside ti.static, "
            f"two of them and one becomes dead code"
        )
    setter = SHARED_IO.read_text(encoding="utf-8")
    assert "def set_fluid_capacity_volumetric(" in setter, (
        "the shared I/O mixin must expose set_fluid_capacity_volumetric; without "
        "it the loader can only warn and the key stays a no-op on 2D/3D"
    )


def test_the_pore_factor_guards_both_sites_it_governs():
    text = THERMAL.read_text(encoding="utf-8")
    assert "cap = cap * ti.max(1.0 - tf.LBM.solid[i], 0.0)" in text, (
        "the armed capacity must multiply by the pore volume eps = 1 - solid, "
        "matching LBM_ax/_step_sources.py::fluid_capacity"
    )
    assert "D = D / ti.max(1.0 - tf.LBM.solid[i], EPS)" in text, (
        "the DERIVED fluid diffusivity must carry the same eps divisor "
        "(alpha_g = k/(phi*rho*cp)); capacity per pore with diffusion per cell "
        "is two conventions in one operator"
    )


def test_2d_armed_capacity_loses_exactly_eps_in_a_porous_cell():
    s = _build("2d")
    porous, free = _stamp_pair(s, 0, SOLID)
    ny, nz = int(s.ny), int(s.nz)

    s._fluid_capacity_volumetric = False
    off = ti.field(float, shape=(2,))

    @ti.kernel
    def probe_off_2d(out: ti.template(), a: ti.i32, b: ti.i32):
        out[0] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )
        out[1] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([b // (ny * nz), (b // nz) % ny, b % nz])
        )

    probe_off_2d(off, porous, free)
    ti.sync()

    s._fluid_capacity_volumetric = True
    on = ti.field(float, shape=(2,))

    @ti.kernel
    def probe_on_2d(out: ti.template(), a: ti.i32, b: ti.i32):
        out[0] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )
        out[1] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([b // (ny * nz), (b // nz) % ny, b % nz])
        )

    probe_on_2d(on, porous, free)
    ti.sync()

    _assert_pore_factor(
        float(off[0]), float(off[1]), float(on[0]), float(on[1]), "2D"
    )


def test_3d_armed_capacity_loses_exactly_eps_in_a_porous_cell():
    s = _build("3d")
    porous, free = _stamp_pair(s, 0, SOLID)
    ny, nz = int(s.ny), int(s.nz)

    s._fluid_capacity_volumetric = False
    off = ti.field(float, shape=(2,))

    @ti.kernel
    def probe_off_3d(out: ti.template(), a: ti.i32, b: ti.i32):
        out[0] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )
        out[1] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([b // (ny * nz), (b // nz) % ny, b % nz])
        )

    probe_off_3d(off, porous, free)
    ti.sync()

    s._fluid_capacity_volumetric = True
    on = ti.field(float, shape=(2,))

    @ti.kernel
    def probe_on_3d(out: ti.template(), a: ti.i32, b: ti.i32):
        out[0] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )
        out[1] = volumetric_heat_capacity_fluid(
            s.TF, ti.Vector([b // (ny * nz), (b // nz) % ny, b % nz])
        )

    probe_on_3d(on, porous, free)
    ti.sync()

    _assert_pore_factor(
        float(off[0]), float(off[1]), float(on[0]), float(on[1]), "3D"
    )


@pytest.mark.parametrize("fmt", ["2d", "3d"])
def test_armed_derived_diffusivity_is_larger_by_one_over_eps(fmt):
    """DERIVED: alpha = k/(phi*rho*cp) -- armed, the porous cell diffuses faster."""
    s = _build(fmt)
    porous = _stamp_pair(s, 0, SOLID)[0]
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    ny, nz = int(s.ny), int(s.nz)

    s._fluid_capacity_volumetric = False
    off_f = ti.field(float, shape=())

    @ti.kernel
    def probe_off_diff(out: ti.template(), a: ti.i32):
        out[None] = fluid_diff_coefficient(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )

    probe_off_diff(off_f, porous)
    ti.sync()

    s._fluid_capacity_volumetric = True
    on_f = ti.field(float, shape=())

    @ti.kernel
    def probe_on_diff(out: ti.template(), a: ti.i32):
        out[None] = fluid_diff_coefficient(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )

    probe_on_diff(on_f, porous)
    ti.sync()

    off, on = float(off_f[None]), float(on_f[None])
    assert off > 0.0, "probe read a zero diffusivity -- the leg has no teeth"
    assert on == pytest.approx(off / EPS, rel=1e-5), (
        f"{fmt}: armed, the DERIVED diffusivity must be 1/eps times larger "
        f"(got {on / max(off, 1e-30):.6f}x, expected {1.0 / EPS:.6f}x)"
    )


@pytest.mark.parametrize("fmt", ["2d", "3d"])
def test_physical_density_book_moves_the_derived_diffusivity(fmt):
    """``capacityDensity: physical`` must move BOTH sites, not just the capacity.

    Measured 2026-11-15 on the park6 parity twin: 3D booked its gas capacity per
    ``_rho_phys`` (``cp*rho_g``) but its DERIVED diffusivity per the LATTICE
    density (~1), i.e. the same operator read two different densities. At 879 K
    the ratio is ``rho_lat/rho_phys = 1/0.397 = 2.52``; it was masked because
    1/rho_phys ~= 1/eps, so the two errors cancelled. With the physi
    conductivity arm (Eucken, k ~= 0.065) instead of the 2.75x polynomial fit the
    cancellation is gone, so both sites must follow the SAME book.
    """
    s = _build(fmt)
    free = _stamp_pair(s, 0, 0.0)[1]
    s.TF.thermal_diff_model = THERMAL_DIFF_MODEL.DERIVED
    # 879 K is the park6 furnace: rho_g = 1e5/(287*879) = 0.396 kg/m3, well below
    # the lattice density (~1), so the two books are visibly different.
    s.TF.v_ref, s.TF.v_scale = 879.0, 1.0
    s.set_gas_state(1.0e5, 287.0, 879.0)
    ny, nz = int(s.ny), int(s.nz)

    rho_phys_f = ti.field(float, shape=())

    @ti.kernel
    def _read_rho_phys(out: ti.template(), a: ti.i32):
        out[None] = s._rho_phys(ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz]))

    @ti.kernel
    def _read_rho_lat(out: ti.template(), a: ti.i32):
        out[None] = s.rho[ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])]

    _read_rho_phys(rho_phys_f, free)
    rho_lat_f = ti.field(float, shape=())
    _read_rho_lat(rho_lat_f, free)
    ti.sync()
    rho_phys, rho_lat = float(rho_phys_f[None]), float(rho_lat_f[None])
    assert 0.0 < rho_phys and rho_phys != pytest.approx(rho_lat, rel=1e-3), (
        f"{fmt}: the physical density must differ from the lattice one, else this "
        f"leg has no teeth (rho_phys={rho_phys}, rho_lat={rho_lat})"
    )

    s._fluid_capacity_density_physical = False
    lat_f = ti.field(float, shape=())

    @ti.kernel
    def _d_lat(out: ti.template(), a: ti.i32):
        out[None] = fluid_diff_coefficient(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )

    _d_lat(lat_f, free)
    ti.sync()

    s._fluid_capacity_density_physical = True
    phys_f = ti.field(float, shape=())

    @ti.kernel
    def _d_phys(out: ti.template(), a: ti.i32):
        out[None] = fluid_diff_coefficient(
            s.TF, ti.Vector([a // (ny * nz), (a // nz) % ny, a % nz])
        )

    _d_phys(phys_f, free)
    ti.sync()

    d_lat, d_phys = float(lat_f[None]), float(phys_f[None])
    assert d_lat > 0.0, "probe read a zero diffusivity -- the leg has no teeth"
    assert d_phys == pytest.approx(d_lat * rho_lat / rho_phys, rel=1e-5), (
        f"{fmt}: the physical capacity book must also divide the DERIVED "
        f"diffusivity by rho_phys (got {d_phys / max(d_lat, 1e-30):.6f}x, "
        f"expected {rho_lat / rho_phys:.6f}x = rho_lat/rho_phys)"
    )


def test_loader_actually_calls_the_setter_on_2d3d():
    """The key must REACH the solver: a ``hasattr``-true no-op is still a no-op.

    Measured 2026-11-15 on the park6 campaign: two 30 s arms differing only in
    this flag came out bit-identical (TS_surface 506.50 K both) because the
    application used to sit inside ``load_axis_closures``'s ax branch, so the
    2D/3D path never called the setter the formats had grown.
    """
    from LBM.config._config_loader import load_axis_closures

    class _Solver:
        """2D/3D-like: no ``set_pyro_mass_source``, so the ax branch is skipped."""

        def __init__(self):
            self.calls = []

        def set_pyro_mass_enthalpy(self, value):
            self.calls.append(("enthalpy", bool(value)))

        def set_fluid_capacity_volumetric(self, value):
            self.calls.append(("capacity", bool(value)))

    log = logging.getLogger("test_capacity_volumetric_2d3d")
    on = _Solver()
    load_axis_closures({"basic": {"fluidCapacityVolumetric": True}}, on, log)
    assert on.calls == [("capacity", True)], (
        "basic.fluidCapacityVolumetric: true reached no setter on a 2D/3D-like "
        f"solver (calls={on.calls}) -- the key is a silent no-op again"
    )
    off = _Solver()
    load_axis_closures({"basic": {"fluidCapacityVolumetric": False}}, off, log)
    assert off.calls == [("capacity", False)]
    absent = _Solver()
    load_axis_closures({"basic": {}}, absent, log)
    assert absent.calls == [], "an ABSENT key must not call any setter"
