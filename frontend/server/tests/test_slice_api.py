"""Slice pipeline tests — synthetic frames written in the solver's exact
export contract (``get_data_pyvista`` / ``get_data_pyevtk``), then read back
through the console service and HTTP layer.

No Taichi, no LBM import: frames are generated with pyvista/pyevtk directly.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest
from server.services import case_store, vtk_reader

DT = 1e-3


# ────────────────────────────────────────────────────────────────
# synthetic frames, mirroring src/LBM/common/_shared_io.py
# ────────────────────────────────────────────────────────────────
def _write_pvd(out_dir, name, entries):
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1">',
        "  <Collection>",
    ]
    for i, (fname, t) in enumerate(entries):
        lines.append(f'    <DataSet part="{i}" file="{fname}" time="{t}"/>')
    lines += ["  </Collection>", "</VTKFile>"]
    (out_dir / f"{name}.pvd").write_text("\n".join(lines), encoding="utf-8")


def _write_vts(path, dims, spacing, with_species=True):
    """StructuredGrid frame exactly as export_VTK_pyvista writes it."""
    import pyvista as pv

    nx, ny, nz = dims
    axes = [np.linspace(0, (n - 1) * s, n) for n, s in zip(dims, spacing)]
    mx, my, mz = np.meshgrid(*axes, indexing="ij")
    grid = pv.StructuredGrid(mx, my, mz)

    def F(arr3d):  # solver ravel convention
        return arr3d.ravel(order="F")

    rng = np.random.default_rng(42)
    v = rng.normal(0, 0.01, (nx, ny, nz, 3))
    v[..., 0] += 0.05
    grid.point_data["solid"] = F((mx < 0.2).astype(float))
    grid.point_data["rho"] = F(np.full((nx, ny, nz), 1.0) + 0.01 * rng.random((nx, ny, nz)))
    grid.point_data["velocity"] = v.reshape(-1, 3, order="F")
    grid.point_data["Tf"] = F(300.0 + 200.0 * mx / mx.max())
    if with_species:
        grid.point_data["Wood"] = F(np.full((nx, ny, nz), 0.6))
        grid.point_data["d Wood"] = F(np.full((nx, ny, nz), -0.01))
        grid.point_data["N2(S)"] = F(np.full((nx, ny, nz), 0.3))
    grid.save(str(path))


def _write_vtr(path, dims, spacing):
    """RectilinearGrid frame exactly as export_VTK_pyevtk writes it."""
    from pyevtk.hl import gridToVTK

    nx, ny, nz = dims
    x = np.linspace(0, (nx - 1) * spacing[0], nx)
    y = np.linspace(0, (ny - 1) * spacing[1], ny)
    z = np.linspace(0, (nz - 1) * spacing[2], nz)
    rng = np.random.default_rng(7)
    rho = np.ascontiguousarray(1.0 + 0.01 * rng.random((nx, ny, nz)))
    vx = np.ascontiguousarray(0.05 * np.ones((nx, ny, nz)))
    gridToVTK(
        str(path.with_suffix("")),
        x=x,
        y=y,
        z=z,
        pointData={
            "rho": rho,
            "velocity": (vx, vx * 0.5, vx * 0.25),
        },
    )


def _make_case(case_id: str, dims, spacing, n_frames=3, dim=3) -> str:
    """Register a case in the console index and write frames into its output."""
    case_dir = case_store.case_dir(case_id)
    case_dir.mkdir(parents=True, exist_ok=True)
    out = case_store.output_dir(case_id)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "basic": {"name": case_id, "dimension": dim},
        "timeControl": {"DT": DT, "endTime": n_frames * 10 * DT},
        "outputControl": {"vtk": {"interval": 10, "path": "output/vtk"}},
    }
    (case_dir / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    index = case_store._load()
    index[case_id] = {
        "id": case_id,
        "name": case_id,
        "dimension": dim,
        "arch": "cpu",
        "streaming": "ab",
        "collision": "bgk",
        "steps": n_frames * 10,
        "created_at": "2026-09-09T00:00:00",
        "updated_at": "2026-09-09T00:00:00",
        "config_path": str(case_dir / "config.yaml"),
        "status": "finished",
    }
    case_store._save(index)

    entries = []
    for k in range(n_frames):
        step = 10 * (k + 1)
        fname = f"{case_id}_{step}.vts" if dim == 3 else f"{case_id}_{step}.vtr"
        if dim == 3:
            _write_vts(out / fname, dims, spacing)
        else:
            _write_vtr(out / fname, dims, spacing)
        entries.append((fname, step * DT))
    _write_pvd(out, case_id, entries)
    return out


@pytest.fixture(scope="module")
def case3d(tmp_path_factory):
    _make_case("test3d", (40, 30, 20), (1e-3, 1e-3, 1e-3), n_frames=3, dim=3)
    return "test3d"


@pytest.fixture(scope="module")
def case2d(tmp_path_factory):
    _make_case("test2d", (40, 30, 1), (1e-3, 1e-3, 1e-3), n_frames=2, dim=2)
    return "test2d"


# ────────────────────────────────────────────────────────────────
# service level
# ────────────────────────────────────────────────────────────────
def test_load_frame_vts(case3d):
    out = case_store.output_dir(case3d)
    frame = vtk_reader.load_frame(out / "test3d_30.vts")
    assert frame.dims == (40, 30, 20)
    assert "rho" in frame.arrays and "Tf" in frame.arrays and "Wood" in frame.arrays
    assert frame.velocity is not None and frame.velocity.shape == (40, 30, 20, 3)
    # Fortran ravel must round-trip: Tf was seeded with a gradient along x
    assert frame.arrays["Tf"][0, 0, 0] < frame.arrays["Tf"][-1, 0, 0]


def test_extract_slice_shapes_and_extent(case3d):
    out = case_store.output_dir(case3d)
    frame = vtk_reader.load_frame(out / "test3d_30.vts")
    s = vtk_reader.extract_slice(frame, "Tf", "y", 15)
    assert (s["height"], s["width"]) == (20, 40)  # rows = z (vertical), cols = x
    assert s["range"][0] < s["range"][1]
    assert s["unit"] == "K"
    assert s["extent"]["labels"] == ["x (m)", "z (m)"]
    payload = np.frombuffer(base64.b64decode(s["data"]), dtype="<f4")
    assert payload.size == s["width"] * s["height"]


def test_extract_slice_derived(case3d):
    out = case_store.output_dir(case3d)
    frame = vtk_reader.load_frame(out / "test3d_30.vts")
    for key in ("umag", "p", "vort"):
        s = vtk_reader.extract_slice(frame, key, "z", 10)
        assert s["width"] == 40 and s["height"] == 30
    p = vtk_reader.derive(frame, "p")
    assert np.allclose(p, (frame.arrays["rho"] - 1.0) / 3.0)


def test_pvd_times(case3d):
    out = case_store.output_dir(case3d)
    times = vtk_reader.read_pvd_times(out / "test3d.pvd")
    assert times["test3d_10.vts"] == pytest.approx(0.01)
    assert times["test3d_30.vts"] == pytest.approx(0.03)


def test_pvd_times_timestep_attribute(tmp_path):
    """PVD 标准属性是 timestep（PVDWriter 写它）——历史 bug 只读 time 使
    真实 PVD 的帧时间全部静默回落 0.0（ax console 适配 2026-09-22 发现）。"""
    pvd = tmp_path / "writer.pvd"
    pvd.write_text(
        "\n".join(
            [
                '<?xml version="1.0" encoding="utf-8"?>',
                '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
                "    <Collection>",
                '        <DataSet timestep="0.05" group="" part="0" file="a_100.vts" name="a"/>',
                '        <DataSet timestep="0.1" group="" part="0" file="a_200.vts" name="a"/>',
                "    </Collection>",
                "</VTKFile>",
            ]
        ),
        encoding="utf-8",
    )
    times = vtk_reader.read_pvd_times(pvd)
    assert times["a_100.vts"] == pytest.approx(0.05)
    assert times["a_200.vts"] == pytest.approx(0.1)


# ────────────────────────────────────────────────────────────────
# HTTP level
# ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    # TestClient needs httpx, which is not in the console dependency group —
    # without the guard every HTTP test here reports ERROR instead of SKIP,
    # which reads like a regression in the suite summary.
    pytest.importorskip("httpx", reason="TestClient needs httpx (not in the console dep group)")
    from fastapi.testclient import TestClient
    from server.main import app

    return TestClient(app)


def test_frames_have_real_times(client, case3d):
    r = client.get(f"/api/fields/{case3d}/frames")
    assert r.status_code == 200
    frames = r.json()["frames"]
    assert len(frames) == 3
    assert frames[-1]["step"] == 30
    assert frames[-1]["time"] == pytest.approx(0.03)


def test_slice_endpoint(client, case3d):
    r = client.get(f"/api/fields/{case3d}/slice", params={"field": "Tf", "axis": "y", "pos": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert body["field"] == "Tf" and body["step"] == 30
    assert body["width"] == 40 and body["height"] == 20
    assert 0.0 <= body["pos"] <= 1.0
    assert len(body["range"]) == 2
    assert len(base64.b64decode(body["data"])) == body["width"] * body["height"] * 4


def test_slice_endpoint_2d_forced_z(client, case2d):
    r = client.get(f"/api/fields/{case2d}/slice", params={"field": "rho", "axis": "x", "pos": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert body["axis"] == "z"  # 2D case forced to the only meaningful slice
    assert body["dims"] == [40, 30, 1]
    assert body["time"] == pytest.approx(0.02)  # from .pvd, not 0.0


def test_slice_unknown_field_404(client, case3d):
    r = client.get(f"/api/fields/{case3d}/slice", params={"field": "nope", "axis": "y"})
    assert r.status_code == 404


def test_slice_no_output_404(client):
    r = client.get("/api/fields/ghost_case/slice", params={"field": "rho"})
    assert r.status_code == 404


def test_catalogue_merged(client, case3d):
    r = client.get("/api/fields/catalogue", params={"case_id": case3d})
    assert r.status_code == 200
    items = r.json()
    by_key = {i["key"]: i for i in items}
    # static entries stay, availability annotated
    assert by_key["umag"]["enabled"] is True  # velocity present
    assert by_key["conversion"]["enabled"] is False  # not derivable
    assert by_key["epsilon"]["enabled"] is False
    assert by_key["Y_wood"]["enabled"] is True  # matches "Wood" case-insensitively
    # derivatives / solid-phase species appended from the frame data
    assert by_key["d Wood"]["enabled"] is True
    assert by_key["N2(S)"]["label"] == "N2（固相）"
