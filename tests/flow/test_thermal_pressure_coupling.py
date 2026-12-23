"""Thermal -> pressure -> flow coupling: behaviour + loader gates.

``flowProperties.thermalPressure {TRef}`` arms the thermal ideal-gas pressure
``p = rho*cs^2*theta``, ``theta = T_fluid/TRef`` — the momentum equation gets
``-grad(p)`` instead of the native ``-cs^2*grad(rho)``; the difference is
injected per cell (``thermal_pressure_force(i)``, the eos_force 有效压力
route).  Contracts pinned here:

* T ≡ TRef            -> theta = 1   -> bitwise-zero force (armed idle);
* uniform T != TRef   -> constant field -> sum(w*e) = 0 -> exact zero
  (uniform temperature never creates internal currents — only T gradients
  drive the flow, which is the whole point of the T->p->u chain);
* a hot/cold interface drives flow FROM the hot side INTO the cold side;
* the loader requires module.temperature and an explicit positive TRef
  (no silent calibration default); key absent = OFF.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config
from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.scalar, pytest.mark.slow]

T_REF = 400.0
T_HOT = 500.0
T_COLD = 350.0
BAND = [300.0, 1300.0]


@pytest.fixture(autouse=True)
def _serial_env(monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("TI_CPU_MULTI_THREAD", "0")
    original_init = ti.init

    def serial_init(*args, **kwargs):
        kwargs["cpu_max_num_threads"] = 1
        original_init(*args, **kwargs)

    monkeypatch.setattr(ti, "init", serial_init)


def _solver2d(nx=16, ny=16, dx=1e-3, dt=1e-5):
    # the constructor takes PHYSICAL lengths: nx = X/dx
    s = LBM2DSolver(nx * dx, ny * dx, dx, dx, dt, "tpr2d",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(4):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_fluid_Trange(BAND)
    s.set_solid_Trange(BAND)
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    return s


def _norm(s, T):
    return s.TF.get_normalized_value(T)


def test_uniform_temperature_stays_exact_zero_2d():
    """Armed, uniform T != TRef: constant fields -> force exactly zero."""
    s = _solver2d()
    s._thermal_T_ref[None] = T_REF
    s.TF.S.fill(_norm(s, 500.0))
    s.TS.S.fill(_norm(s, 500.0))
    s.init_kernel()
    for _ in range(300):
        s.step()
    v = s.v.to_numpy().astype(np.float64)
    assert float(np.abs(v).max()) < 1e-12, (
        "uniform temperature developed flow — the thermal force is not "
        "zero on constant fields (sum(w*e) identity broken)"
    )


def test_hot_cold_interface_drives_flow_hot_to_cold_2d():
    """Left half warm / right half cool: v_x at the interface points hot->cold.

    Moderate contrast (theta 1.125 / 0.9375): a step theta jump of 0.375
    drives ~0.1 LU force per step and leaves the weakly-compressible
    envelope, so the sign gate samples the early window where the linear
    mechanism dominates.
    """
    s = _solver2d(nx=32, ny=8)
    s._thermal_T_ref[None] = T_REF
    ic = np.full((32, 8, 1), _norm(s, 450.0), dtype=np.float32)
    ic[16:, :, 0] = _norm(s, 375.0)
    s.TF.S.from_numpy(ic)
    s.TS.S.from_numpy(ic)
    s.init_kernel()
    rho0 = float(s.rho.to_numpy().astype(np.float64).sum())
    vx_interface = []
    for step in range(60):
        s.step()
        v = s.v.to_numpy().astype(np.float64)
        # interface cells on the warm side (x = 14, 15): flow must point +x
        vx_interface.append(float(v[14:16, :, :, 0].mean()))
    assert np.all(np.isfinite(vx_interface)), "coupling leg went non-finite"
    assert np.mean(vx_interface[10:]) > 0.0, (
        "flow at the hot->cold interface does not point from hot to cold — "
        "the thermal pressure gradient sign is wrong"
    )
    rho1 = float(s.rho.to_numpy().astype(np.float64).sum())
    assert abs(rho1 - rho0) < 1e-6 * rho0, "thermal pressure must not create mass"


def test_hot_block_into_cold_medium_expands_2d():
    """A hot block in a cold medium expands: outflow at the block boundary."""
    s = _solver2d()
    s._thermal_T_ref[None] = T_REF
    ic = np.full((16, 16, 1), _norm(s, T_COLD), dtype=np.float32)
    ic[6:10, 6:10, 0] = _norm(s, T_HOT)
    s.TF.S.from_numpy(ic)
    s.TS.S.from_numpy(ic)
    s.init_kernel()
    vmax = 0.0
    for _ in range(120):
        s.step()
        v = s.v.to_numpy().astype(np.float64)
        vmax = max(vmax, float(np.abs(v).max()))
    assert vmax > 1e-6, (
        "heated block produced no flow — the T->p->u coupling is inert"
    )


def _cfg(dim, thermal=True, fp_key=None):
    faces = ["left", "right", "down", "up"] + (["forward", "back"] if dim == 3 else [])
    cfg = build_case(dim=dim, nx=8, ny=8, nz=8 if dim == 3 else 1,
                     temperature=thermal, name="tpr_loader",
                     bc=dict.fromkeys(faces, "periodic"))
    if fp_key is not None:
        cfg["flowProperties"]["thermalPressure"] = fp_key
    return cfg


def test_loader_default_off_and_key_arms():
    cfg = _cfg(2)
    assert validate_config(cfg, dim=2) == 0
    lb = run_case(cfg, steps=0)
    assert lb._thermal_T_ref[None] == 0.0, "no key must stay OFF"

    cfg2 = _cfg(2, fp_key={"TRef": 350.0})
    assert validate_config(cfg2, dim=2) == 0
    lb2 = run_case(cfg2, steps=0)
    assert lb2._thermal_T_ref[None] == pytest.approx(350.0)


def test_loader_rejects_without_temperature_module():
    cfg = _cfg(2, thermal=False, fp_key={"TRef": 350.0})
    with pytest.raises(ValueError, match="module.temperature"):
        run_case(cfg, steps=0)


def test_loader_requires_explicit_tref():
    cfg = _cfg(2, fp_key={})
    with pytest.raises(ValueError, match="TRef is required"):
        run_case(cfg, steps=0)


def test_loader_rejects_nonpositive_tref():
    cfg = _cfg(2, fp_key={"TRef": 0.0})
    with pytest.raises(ValueError, match="TRef must be > 0"):
        run_case(cfg, steps=0)


def test_3d_interface_smoke():
    """3D AB composition point: the same hot->cold sign on the D3Q19 path."""
    s = LBM3DSolver(16 * 1e-3, 8 * 1e-3, 8 * 1e-3, 1e-3, 1e-5, "tpr3d",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.set_fluid_Trange(BAND)
    s.set_solid_Trange(BAND)
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill([0.0, 0.0, 0.0])
    s._thermal_T_ref[None] = T_REF
    ic = np.full((16, 8, 8), _norm(s, 450.0), dtype=np.float32)  # 3D S: no trailing axis
    ic[8:, :, :] = _norm(s, 375.0)
    s.TF.S.from_numpy(ic)
    s.TS.S.from_numpy(ic)
    s.init_kernel()
    vx = []
    for step in range(40):
        s.step()
        v = s.v.to_numpy().astype(np.float64)
        vx.append(float(v[..., 0][14:16].mean()))
    assert np.all(np.isfinite(vx)), "3D coupling leg went non-finite"
    assert np.mean(vx[8:]) > 0.0, "3D hot->cold interface flow sign wrong"
