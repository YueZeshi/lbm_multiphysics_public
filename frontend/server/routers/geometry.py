"""Geometry: STL upload + solid-fraction preview.

错误形制（P1-16，2026-10-24 整改）：全部 HTTPException 的 detail 都是对象
``{"message": ..., "errors": [...]}``，与 main.py 领域错误处理同形。
"""
from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..schemas import (
    GeometryMaskRequest,
    GeometryPreviewRequest,
    GeometryPreviewResponse,
    StlUploadResponse,
)
from ..services import geometry as geomsvc

router = APIRouter(prefix="/geometry", tags=["geometry"])

# STL 上传体积上限（与 services/geometry.save_upload 的常量同一口径）。
_STL_MAX_BYTES = 50 * 1024 * 1024
_STL_CHUNK = 1024 * 1024  # 1MB 分块


@router.post("/stl", response_model=StlUploadResponse, status_code=201)
async def upload_stl(file: UploadFile = File(...)):
    """STL 上传——**流式**大小校验（P1-18，2026-10-24）。

    旧实现 ``data = await file.read()`` 全读后才查 50MB：Starlette 对
    >1MB 的 body 会溢写临时文件，上限在完整落盘后才生效——失误上传可写满
    临时盘（通常与 workspace 同盘），连带毁掉求解器 VTK 输出。现在先查
    ``Content-Length`` 头超限即拒；再分块读取，累计超过 cap+1 字节即拒
    （不把超大 body 读完）。
    """
    def _too_large() -> HTTPException:
        return HTTPException(
            413,
            {
                "message": "STL 文件超过 50 MB 上限",
                "errors": [f"file exceeds the {_STL_MAX_BYTES // 1024 // 1024} MB limit"],
            },
        )

    # 第一道闸：声明的大小（Content-Length）超限即拒，不读 body
    try:
        declared = file.size
    except (AttributeError, OSError):  # 部分测试客户端不给 size
        declared = None
    if declared is not None and declared > _STL_MAX_BYTES:
        raise _too_large()
    # 第二道闸：分块读取，累计超 cap+1 字节即拒（不把超大 body 读完）
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(_STL_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > _STL_MAX_BYTES:
                raise _too_large()
            chunks.append(chunk)
        data = b"".join(chunks)
        path = geomsvc.save_upload(file.filename or "model.stl", data)
        info = geomsvc.stl_info(path)
    except geomsvc.StlError as exc:
        raise HTTPException(400, {"message": str(exc), "errors": [str(exc)]}) from exc
    except HTTPException:
        raise
    except Exception as exc:  # malformed binary, etc.
        raise HTTPException(
            422, {"message": "无法解析该 STL 文件", "errors": ["could not parse STL"]}
        ) from exc
    return StlUploadResponse(**info)


@router.get("/stl")
def list_stl():
    from .. import settings

    return [
        {"id": p.stem, "filename": p.name, "path": str(p), "size_bytes": p.stat().st_size}
        for p in sorted(settings.STL_DIR.glob("*.stl"))
    ]


@router.post("/preview", response_model=GeometryPreviewResponse)
def preview(req: GeometryPreviewRequest):
    s = geomsvc.preview_stats(req.geometry, req.dim, req.nx, req.ny, req.nz, req.dx, assembly=req.assembly)
    return GeometryPreviewResponse(**{k: v for k, v in s.items() if k != "too_large"})


@router.post("/mask")
def geometry_mask(req: GeometryMaskRequest):
    """解析后的流体/固体/多孔归属掩码（采样页域图底图）。

    按 initialCondition.solid 的 YAML 顺序解析装配层级（concrete/poro/
    substract/invert），返回逐格归属的 RGBA PNG（流体透明）。3D 时取
    plane_z 所在切片，让深度滑条即时刷新看到的截面。

    附带三相逐格计数：前端据此区分「这张切片本来就没有固体」（算例未定义
    solid）与「底图没渲染出来」，避免空域图无从解释。
    """
    nz_eff = max(req.nz, 1) if req.dim == 3 else 1
    # P0-5：与 preview 同一把尺——按预估字节判定而不是格数，超限 422。
    # zone 数以 solid 条目计：每个条目都会跑一遍 _zone_mask（含 _grid）。
    geomsvc.check_preview_size(req.dim, req.nx, req.ny, nz_eff,
                               n_zones=max(1, len(req.solid or {})), what="掩码预览")
    cat = geomsvc.resolve_categories(req.geometry, req.solid, req.dim, req.nx, req.ny, nz_eff, req.dx)
    z_idx = nz_eff // 2
    if req.dim == 3:
        z_idx = int(round(max(0.0, min(req.plane_z if req.plane_z is not None else (req.nz * req.dx) / 2, req.nz * req.dx)) / req.dx)) if req.dx > 0 else z_idx
        z_idx = max(0, min(nz_eff - 1, z_idx))
        cat2d = cat[:, :, z_idx]
    else:
        cat2d = cat[:, :, 0]
    counts = {
        "fluid": int((cat2d == geomsvc.CATEGORY_FLUID).sum()),
        "solid": int((cat2d == geomsvc.CATEGORY_SOLID).sum()),
        "porous": int((cat2d == geomsvc.CATEGORY_POROUS).sum()),
    }
    return {
        "width": int(cat2d.shape[1]),
        "height": int(cat2d.shape[0]),
        "png": f"data:image/png;base64,{geomsvc.mask_png_b64(cat2d)}",
        "uniform_z": geomsvc.uniform_along_z(cat),
        "z_index": int(z_idx),
        **counts,
    }


@router.post("/zone", status_code=201)
def stl_to_zone(filename: str, scale: float = 1.0, translate: list[float] | None = None):
    """Convert an uploaded STL into a ``geometry`` zone entry for the YAML."""
    try:
        p = geomsvc.resolve_uploaded(filename)
        info = geomsvc.stl_info(p)
    except geomsvc.StlNotFound as exc:
        raise HTTPException(404, {"message": str(exc), "errors": [str(exc)]}) from exc
    except geomsvc.StlError as exc:
        raise HTTPException(400, {"message": str(exc), "errors": [str(exc)]}) from exc
    except Exception as exc:
        raise HTTPException(
            422, {"message": "无法解析该 STL 文件", "errors": ["could not parse STL"]}
        ) from exc
    return {
        "type": "stl",
        "path": info["path"],
        "scale": scale,
        "translate": translate or [0.0, 0.0, 0.0],
        "bounds": info["bounds"],
        "triangles": info["triangles"],
    }
