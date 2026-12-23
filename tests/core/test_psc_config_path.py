"""Config-path regression for PSC (``basic.psc`` + geometry ``psc: true``)."""

import logging

import numpy as np
import pytest

from LBM.app import load_geometry
from LBM.LBM2D import LBM2DSolver
from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import STREAMING_MODEL


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


def _make(dim, axisym=False, nx=40, ny=40, nz=1, dx=1e-3):
    log = logging.getLogger(f"psc_cfg_test_{dim}_{axisym}")
    log.setLevel(logging.INFO)
    cap = _Capture()
    log.addHandler(cap)
    if axisym:
        lb = LBM2DAxialSolver(Lx=float(nx) * dx, Ly=float(ny) * dx,
                              nz=max(ny, 8), dx=dx, dt=dx,
                              name="psc_cfg_ax", streaming_model=STREAMING_MODEL.AB)
    elif dim == 3:
        lb = LBM3DSolver(X=float(nx) * dx, Y=float(ny) * dx, Z=float(nx) * dx,
                         dx=dx, dt=dx, name="psc_cfg_3d",
                         streaming_model=STREAMING_MODEL.AB)
    else:
        lb = LBM2DSolver(X=float(nx) * dx, Y=float(ny) * dx, Z=1.0,
                         dx=dx, dt=dx, name="psc_cfg_2d",
                         streaming_model=STREAMING_MODEL.AB)
    return lb, log, cap


def _sphere_cfg(center_m, radius_m, *, psc=True, switch=True,
                shape="sphere", extra=None):
    body = {"type": shape, "center": list(center_m), "radius": radius_m}
    if psc:
        body["psc"] = True
    if extra:
        body.update(extra)
    cfg = {"geometry": {"body": body}}
    if switch:
        cfg["basic"] = {"psc": True}
    return cfg


class TestPscConfigPath:
    def test_2d_body_builds_fraction_in_lattice_units(self):
        lb, log, _ = _make(2, nx=40, ny=40, dx=1e-3)
        cfg = _sphere_cfg([0.020, 0.020], 0.005)
        geo_dict = load_geometry(cfg, lb, log)
        assert lb._has_psc
        assert "body" not in geo_dict, "PSC body leaked into the material-zone pipeline"
        b = lb.psc.b.to_numpy()
        assert abs(b.sum() - np.pi * 25.0) < 1e-3 * np.pi * 25.0
        assert float(lb.solid.to_numpy().max()) == 0.0
        assert float(lb.psc.pos[0][0]) == pytest.approx(20.0)
        assert float(lb.psc.radius[0]) == pytest.approx(5.0)

    def test_3d_body_volume(self):
        lb, log, _ = _make(3, nx=24, ny=24, nz=24, dx=1e-3)
        cfg = _sphere_cfg([0.012, 0.012, 0.012], 0.004)
        load_geometry(cfg, lb, log)
        exact = 4.0 / 3.0 * np.pi * 64.0
        assert abs(lb.psc.b.to_numpy().sum() - exact) < 1e-3 * exact

    def test_body_without_switch_raises(self):
        lb, log, _ = _make(2)
        with pytest.raises(ValueError, match="basic.psc"):
            load_geometry(_sphere_cfg([0.020, 0.020], 0.005, switch=False), lb, log)

    def test_switch_without_body_raises(self):
        lb, log, _ = _make(2)
        with pytest.raises(ValueError, match="at least one body"):
            load_geometry({"basic": {"psc": True}, "geometry": {}}, lb, log)

    def test_unsupported_shape_raises(self):
        lb, log, _ = _make(2)
        with pytest.raises(ValueError, match="sphere"):
            load_geometry(_sphere_cfg([0.020, 0.020], 0.005, shape="box"), lb, log)

    def test_ibm_and_psc_are_mutually_exclusive(self):
        lb, log, _ = _make(2)
        cfg = _sphere_cfg([0.020, 0.020], 0.005,
                          extra={"ibm": True})
        cfg["basic"] = {"psc": True, "ibm": True}
        with pytest.raises(ValueError, match="mutually exclusive"):
            load_geometry(cfg, lb, log)

    def test_moving_requires_mass(self):
        lb, log, _ = _make(2)
        cfg = _sphere_cfg([0.020, 0.020], 0.005, extra={"moving": True})
        with pytest.raises(ValueError, match="requires an explicit mass"):
            load_geometry(cfg, lb, log)

    def test_ax_body_must_be_on_axis(self):
        lb, log, _ = _make(2, axisym=True, nx=16, ny=48)
        cfg = _sphere_cfg([0.004, 0.024], 0.005)
        with pytest.raises(ValueError, match="on-axis"):
            load_geometry(cfg, lb, log)
