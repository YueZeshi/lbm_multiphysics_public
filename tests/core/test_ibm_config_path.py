"""Config-path regression for IBM (``basic.ibm`` + geometry ``ibm: true`` bodies).

Until feat/ibm-3d-ax the config/app path could not reach IBM at all — the
switch existed only as the Python API ``enable_ibm()``. The wiring:

* ``basic.ibm: true`` is the single enabling switch (compile-time kernel gate);
* a geometry entry with ``ibm: true`` declares an immersed body — it is
  routed to marker generation and must NOT voxel into the solid pipeline;
* marker positions are lattice units derived from the physical
  ``center``/``radius`` via ``dx`` (this is the units trap of the repo —
  asserted exactly here);
* missing switch + present body raises; unsupported shape raises; ax drops
  circle markers with r<0 (mirrored by the axis of revolution).
"""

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
    """Bare solvers (pre-step): load_geometry only needs dx/grid/flags here."""
    log = logging.getLogger(f"ibm_cfg_test_{dim}_{axisym}")
    log.setLevel(logging.INFO)
    cap = _Capture()
    log.addHandler(cap)
    if axisym:
        lb = LBM2DAxialSolver(Lx=float(nx) * dx, Ly=float(ny) * dx,
                              nz=max(ny, 8), dx=dx, dt=dx,
                              name="ibm_cfg_ax", streaming_model=STREAMING_MODEL.AB)
    elif dim == 3:
        lb = LBM3DSolver(X=float(nx) * dx, Y=float(ny) * dx, Z=float(nx) * dx,
                         dx=dx, dt=dx, name="ibm_cfg_3d",
                         streaming_model=STREAMING_MODEL.AB)
    else:
        lb = LBM2DSolver(X=float(nx) * dx, Y=float(ny) * dx, Z=1.0,
                         dx=dx, dt=dx, name="ibm_cfg_2d",
                         streaming_model=STREAMING_MODEL.AB)
    return lb, log, cap


def _sphere_cfg(center_m, radius_m, *, ibm=True, switch=True, spacing=None,
                shape="sphere", extra=None):
    body = {"type": shape, "center": list(center_m), "radius": radius_m}
    if ibm:
        body["ibm"] = True
    if spacing is not None:
        body["markerSpacing"] = spacing
    if extra:
        body.update(extra)
    cfg = {"geometry": {"body": body}}
    if switch:
        cfg["basic"] = {"ibm": True}
    return cfg


class TestIbmConfigPath:
    def test_3d_sphere_generates_markers_in_lattice_units(self):
        lb, log, _ = _make(3, nx=40, ny=40, nz=40, dx=1e-3)
        # radius 4 mm at dx=1 mm → R=4 lu; center (20,20,20) mm → (20,20,20) lu
        cfg = _sphere_cfg([0.020, 0.020, 0.020], 0.004)
        load_geometry(cfg, lb, log)
        assert lb._has_ibm
        n = int(lb.ibm.n_markers[None])
        assert 4 * np.pi * 16 * 0.5 < n < 4 * np.pi * 16 * 2.0  # ~201 at Δs=1
        pos = lb.ibm.marker_pos.to_numpy()[:n]
        r = np.linalg.norm(pos - np.array([20.0, 20.0, 20.0]), axis=1)
        assert np.allclose(r, 4.0, atol=1e-3), "markers off the sphere surface"

    def test_2d_circle_is_planar(self):
        lb, log, _ = _make(2, nx=40, ny=40, nz=1)
        cfg = _sphere_cfg([0.020, 0.020], 0.005)
        load_geometry(cfg, lb, log)
        n = int(lb.ibm.n_markers[None])
        assert 2 * np.pi * 5 * 0.7 < n < 2 * np.pi * 5 * 1.4  # ~31 at Δs=1
        pos = lb.ibm.marker_pos.to_numpy()[:n]
        assert pos.shape[1] == 3 and np.allclose(pos[:, 2], 0.0), (
            "2D markers are 3-vectors with z=0")
        r = np.linalg.norm(pos[:, :2] - np.array([20.0, 20.0]), axis=1)
        assert np.allclose(r, 5.0, atol=1e-3)

    def test_ax_drops_negative_radius_markers(self):
        lb, log, cap = _make(2, axisym=True, nx=16, ny=48, nz=1)
        # on-axis sphere: circle crosses r=0 → r<0 arc dropped (revolves to the
        # same sphere); center/radius in (r, z) metres
        cfg = _sphere_cfg([0.0, 0.024], 0.005)
        load_geometry(cfg, lb, log)
        assert lb._has_ibm
        n = int(lb.ibm.n_markers[None])
        assert 2 * np.pi * 5 * 0.5 * 0.7 < n < 2 * np.pi * 5 * 1.4  # half circle ~16
        pos = lb.ibm.marker_pos.to_numpy()[:n]
        assert np.all(pos[:, 0] >= 0.0), "r<0 markers must be dropped on ax"
        rr = np.hypot(pos[:, 0] - 0.0, pos[:, 1] - 24.0)
        assert np.allclose(rr, 5.0, atol=1e-3)

    def test_body_without_switch_raises(self):
        lb, log, _ = _make(3, nx=24, ny=24, nz=24)
        cfg = _sphere_cfg([0.012, 0.012, 0.012], 0.003, switch=False)
        with pytest.raises(ValueError, match="basic.ibm"):
            load_geometry(cfg, lb, log)

    def test_switch_without_body_warns(self):
        lb, log, cap = _make(3, nx=24, ny=24, nz=24)
        cfg = {"basic": {"ibm": True}, "geometry": {}}
        load_geometry(cfg, lb, log)
        assert lb._has_ibm, "explicit switch must enable IBM even with no body"
        assert any("zero markers" in m for m in cap.records)

    def test_unsupported_shape_raises(self):
        lb, log, _ = _make(3, nx=24, ny=24, nz=24)
        cfg = _sphere_cfg([0.012, 0.012, 0.012], 0.003, shape="box")
        with pytest.raises(ValueError, match="sphere"):
            load_geometry(cfg, lb, log)

    def test_ibm_body_is_not_voxelized_into_solid(self):
        lb, log, _ = _make(3, nx=24, ny=24, nz=24)
        cfg = _sphere_cfg([0.012, 0.012, 0.012], 0.003)
        geo_dict = load_geometry(cfg, lb, log)
        assert "body" not in geo_dict, "IBM body leaked into the material-zone pipeline"
        if hasattr(lb, "solid"):
            assert float(lb.solid.to_numpy().max()) == 0.0

    def test_marker_spacing_key(self):
        lb, log, _ = _make(3, nx=40, ny=40, nz=40, dx=1e-3)
        cfg = _sphere_cfg([0.020, 0.020, 0.020], 0.004, spacing=2.0)
        load_geometry(cfg, lb, log)
        n = int(lb.ibm.n_markers[None])
        assert n < 4 * np.pi * 16 / 2.0 * 1.5, "markerSpacing=2 ignored"
