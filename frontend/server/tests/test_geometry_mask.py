"""Geometry-mask tests — 采样页域图底图（流体/固体/多孔三相）。

Regression guard for the 2D blank-canvas defect: ``_grid`` returns ``(ny, nx)``
for 2D while ``resolve_categories`` allocates ``(nz, ny, nx)``; indexing the
latter with the former raised
``IndexError: size of axis is 1 but size of corresponding boolean axis is N``,
so ``POST /geometry/mask`` answered 500, the frontend caught it and dropped the
mask — every 2D case with a solid zone rendered an empty domain. 3D never hit
it because ``_grid`` is already 3D there.

No Taichi / solver import: the service is pure numpy + Pillow. HTTP tests need
``httpx`` (TestClient) and skip when it is absent.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from server.services import geometry as geomsvc

# thick_particle_2d.yaml: 16 mm box, DX = 0.5 mm -> 32x32, R = 3 mm particle
DOMAIN_2D = 0.016
DX_2D = 5e-4
N_2D = 32
CYL_2D = {
    "wood_particle": {
        "type": "cylinder",
        "center": [0.008, 0.008, 0],
        "radius": 0.003,
        "height": 0.005,
        "axis": [0, 0, 1],
    }
}
SOLID_2D_PORO = {"particle": {"zone": "wood_particle", "type": "poro"}}
# 12 cells across the diameter (2R / DX); corners of the 12x12 bbox fall out
DISC_CELLS_2D = 112


# ────────────────────────────────────────────────────────────────
# service level
# ────────────────────────────────────────────────────────────────
def test_resolve_categories_2d_does_not_raise():
    """The exact defect: a 2D boolean index must not blow up."""
    cat = geomsvc.resolve_categories(CYL_2D, SOLID_2D_PORO, 2, N_2D, N_2D, 1, DX_2D)
    assert cat.shape == (N_2D, N_2D, 1)
    assert cat.dtype == np.uint8
    assert cat.max() == geomsvc.CATEGORY_POROUS


def test_resolve_categories_2d_disc_geometry():
    """Mask must be a disc of the right radius — not merely non-empty."""
    cat = geomsvc.resolve_categories(CYL_2D, SOLID_2D_PORO, 2, N_2D, N_2D, 1, DX_2D)
    sl = cat[:, :, 0]
    axis = (np.arange(N_2D) + 0.5) * DX_2D
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    expected = (X - 0.008) ** 2 + (Y - 0.008) ** 2 <= 0.003**2
    assert np.array_equal(sl == geomsvc.CATEGORY_POROUS, expected)
    assert int(expected.sum()) == DISC_CELLS_2D


def test_resolve_categories_2d_solid_is_concrete_not_porous():
    cat = geomsvc.resolve_categories(
        CYL_2D, {"particle": {"zone": "wood_particle", "type": "concrete"}}, 2, N_2D, N_2D, 1, DX_2D
    )
    assert (cat == geomsvc.CATEGORY_SOLID).sum() == DISC_CELLS_2D
    assert (cat == geomsvc.CATEGORY_POROUS).sum() == 0


def test_resolve_categories_2d_zone_all():
    """`zone: ALL` must stay on the 3D-aligned path too."""
    cat = geomsvc.resolve_categories(
        CYL_2D, {"s": {"zone": "ALL", "type": "concrete"}}, 2, N_2D, N_2D, 1, DX_2D
    )
    assert cat.shape == (N_2D, N_2D, 1)
    assert (cat == geomsvc.CATEGORY_SOLID).all()


def test_resolve_categories_2d_invert_flips_in_place():
    """invert runs in YAML order and flips solid<->fluid; porous is untouched."""
    cat = geomsvc.resolve_categories(
        CYL_2D,
        {"p": {"zone": "wood_particle", "type": "concrete"}, "i": {"type": "invert"}},
        2, N_2D, N_2D, 1, DX_2D,
    )
    total = N_2D * N_2D
    assert (cat == geomsvc.CATEGORY_SOLID).sum() == total - DISC_CELLS_2D
    assert (cat == geomsvc.CATEGORY_FLUID).sum() == DISC_CELLS_2D


def test_resolve_categories_2d_porous_survives_invert():
    """`invert` only swaps solid/fluid — porous keeps its category."""
    cat = geomsvc.resolve_categories(
        CYL_2D,
        {"p": {"zone": "wood_particle", "type": "poro"}, "i": {"type": "invert"}},
        2, N_2D, N_2D, 1, DX_2D,
    )
    assert (cat == geomsvc.CATEGORY_POROUS).sum() == DISC_CELLS_2D


def test_resolve_categories_2d_unknown_zone_and_empty_geometry():
    cat = geomsvc.resolve_categories({}, {"p": {"zone": "ghost", "type": "concrete"}}, 2, 8, 8, 1, 1e-3)
    assert cat.shape == (8, 8, 1)
    assert (cat == geomsvc.CATEGORY_FLUID).all()


def test_resolve_categories_3d_unchanged():
    """3D path must keep working — it never had the shape mismatch.

    10x10x10 at dx = 1 mm, R = 2 mm axially-aligned: 3 (|dx|,|dy|) magnitude
    pairs satisfy dx²+dy² <= R², x4 sign combinations = 12 cells per layer,
    and |z - 0.005| <= h/2 = 5 mm admits all 10 layers.
    """
    geo3d = {
        "p": {"type": "cylinder", "center": [0.005, 0.005, 0.005], "radius": 0.002,
              "height": 0.01, "axis": [0, 0, 1]}
    }
    cat = geomsvc.resolve_categories(geo3d, {"s": {"zone": "p", "type": "concrete"}}, 3, 10, 10, 10, 1e-3)
    assert cat.shape == (10, 10, 10)
    assert (cat == geomsvc.CATEGORY_SOLID).sum() == 12 * 10


def test_uniform_along_z_2d_true():
    cat = geomsvc.resolve_categories(CYL_2D, SOLID_2D_PORO, 2, N_2D, N_2D, 1, DX_2D)
    assert geomsvc.uniform_along_z(cat) is True


# ────────────────────────────────────────────────────────────────
# PNG contract
# ────────────────────────────────────────────────────────────────
def _png_array(data_url: str) -> np.ndarray:
    from PIL import Image

    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(payload))))


def test_mask_png_rgba_and_flip():
    """Row 0 of the PNG is y-high, and colours match the frontend legend."""
    cat = geomsvc.resolve_categories(CYL_2D, SOLID_2D_PORO, 2, N_2D, N_2D, 1, DX_2D)
    img = _png_array(geomsvc.mask_png_b64(cat[:, :, 0]))
    assert img.shape == (N_2D, N_2D, 4)
    assert tuple(img[N_2D // 2, N_2D // 2]) == geomsvc._MASK_RGBA[geomsvc.CATEGORY_POROUS]
    assert img[0, 0, 3] == 0  # corner is fluid -> transparent


# ────────────────────────────────────────────────────────────────
# router body — direct call, no httpx needed
# ────────────────────────────────────────────────────────────────
def _request(dim: int, nx: int, ny: int, nz: int, dx: float, solid=None, plane_z=None):
    from server.schemas import GeometryMaskRequest

    return GeometryMaskRequest(
        dim=dim, nx=nx, ny=ny, nz=nz, dx=dx,
        geometry=CYL_2D, solid=SOLID_2D_PORO if solid is None else solid, plane_z=plane_z,
    )


def test_router_2d_slice_selection():
    from server.routers.geometry import geometry_mask

    body = geometry_mask(_request(2, N_2D, N_2D, 1, DX_2D))
    assert (body["width"], body["height"]) == (N_2D, N_2D)
    assert body["uniform_z"] is True
    assert body["png"].startswith("data:image/png;base64,")
    assert (_png_array(body["png"])[:, :, 3] > 0).sum() == DISC_CELLS_2D


def test_router_2d_without_solid_is_all_fluid():
    from server.routers.geometry import geometry_mask

    body = geometry_mask(_request(2, N_2D, N_2D, 1, DX_2D, solid={}))
    assert int(_png_array(body["png"])[:, :, 3].sum()) == 0


def test_router_3d_plane_z_picks_slice():
    """3D: plane_z selects the depth slice instead of the mid-plane."""
    from server.routers.geometry import geometry_mask

    nz = 10
    body = geometry_mask(_request(3, 10, 10, nz, 1e-3, plane_z=(nz * 1e-3) / 2))
    assert (body["width"], body["height"]) == (10, 10)


def test_uniform_along_z_3d_false_for_short_cylinder():
    """A cylinder that does not span the depth must report uniform_z=False —
    the frontend uses it to decide whether the z slider is worth showing.

    10x10x10 at dx=1 mm, centre z=5 mm: height 2 mm keeps only the two cell
    layers at z=4.5/5.5 mm, while ``uniform_along_z`` samples layers 0/5/9.
    """
    base = {"type": "cylinder", "center": [0.005, 0.005, 0.005], "radius": 0.002,
            "height": 0.002, "axis": [0, 0, 1]}
    short = {"p": base}
    tall = {"p": {**base, "height": 0.05}}
    solid = {"s": {"zone": "p", "type": "concrete"}}
    assert geomsvc.uniform_along_z(geomsvc.resolve_categories(short, solid, 3, 10, 10, 10, 1e-3)) is False
    assert geomsvc.uniform_along_z(geomsvc.resolve_categories(tall, solid, 3, 10, 10, 10, 1e-3)) is True


def test_router_3d_uniform_along_z_flag():
    from server.routers.geometry import geometry_mask

    body = geometry_mask(_request(3, 10, 10, 10, 1e-3, plane_z=0.005))
    assert body["uniform_z"] is False  # short cylinder -> slice-dependent


def test_router_grid_too_large_rejected():
    """P0-5 整改：守卫从「64M 格」改为按预估字节判定，超限响亮拒绝。

    旧行为：64M 格 3D 恰好放行 → meshgrid 1.5GB + 每 zone 512MB 临时量，
    Windows 无 OOM killer，整机换页（求解器与后端一起卡死）。
    """
    from server.routers.geometry import geometry_mask
    from server.services.geometry import GeometryTooLargeError

    with pytest.raises(GeometryTooLargeError) as exc:
        geometry_mask(_request(2, 5000, 5000, 1, DX_2D))
    # 消息必须可操作：告知当前格数与上限、建议减小域（R16）
    assert "超过" in str(exc.value) and "减小" in str(exc.value), str(exc.value)


def test_router_mask_64m_cells_3d_is_rejected_not_allocated():
    """旧守卫恰好放行、实际最危险的量级：64M 格 3D。"""
    from server.routers.geometry import geometry_mask
    from server.services.geometry import GeometryTooLargeError, preview_memory_estimate

    est = preview_memory_estimate(3, 400, 400, 400, n_zones=1)
    assert est > 256 * 1024 * 1024, est  # ~2.6 GB 预估
    with pytest.raises(GeometryTooLargeError):
        geometry_mask(_request(3, 400, 400, 400, 1e-3))


# ────────────────────────────────────────────────────────────────
# HTTP level — the layer the user actually hits
# ────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    pytest.importorskip("httpx", reason="TestClient needs httpx (not in the console dep group)")
    from fastapi.testclient import TestClient
    from server.main import app

    return TestClient(app)


def _mask_body(dim: int, nx: int, ny: int, nz: int, dx: float) -> dict:
    return {
        "dim": dim,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dx": dx,
        "geometry": CYL_2D,
        "solid": SOLID_2D_PORO,
        "plane_z": None,
    }


def test_mask_endpoint_2d_cylinder(client):
    """Would have failed with 500 before the fix."""
    r = client.post("/api/geometry/mask", json=_mask_body(2, N_2D, N_2D, 1, DX_2D))
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["width"], body["height"]) == (N_2D, N_2D)
    assert body["uniform_z"] is True
    assert (_png_array(body["png"])[:, :, 3] > 0).sum() == DISC_CELLS_2D


@pytest.mark.parametrize("endpoint,extra", [
    ("preview", {"geometry": {}}),
    ("mask", {"geometry": CYL_2D, "solid": SOLID_2D_PORO}),
])
def test_oversized_geometry_request_is_422_not_500(client, endpoint, extra):
    """P0-5 门：超预算请求必须 422 且消息含格数/上限/建议，不得 500。"""
    body = {"dim": 2, "nx": 3000, "ny": 3000, "nz": 1, "dx": DX_2D}
    body.update(extra)
    r = client.post(f"/api/geometry/{endpoint}", json=body)
    assert r.status_code == 422, f"{endpoint} → {r.status_code}: {r.text[:200]}"
    detail = r.json()["detail"]
    assert isinstance(detail, dict) and detail.get("message"), r.text[:200]
    text = detail["message"]
    assert "超过" in text and "减小" in text and "3000" in text, text
