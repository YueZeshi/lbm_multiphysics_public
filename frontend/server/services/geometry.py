"""Geometry helpers — STL intake + solid-fraction voxelisation preview.

STL parsing is done with ``numpy`` only (``meshio``/``vtk`` are heavy and not
needed for a bounding-box + triangle count + voxel preview). If the model is
huge we downsample to the first N triangles for the preview and still report
the true triangle count.
"""
from __future__ import annotations

import struct
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .. import settings


class StlError(Exception):
    pass


class StlNotFoundError(FileNotFoundError):
    """工作区里确实没有这个文件（区别于「名字不合法」）。"""


# 历史名保留为别名：路由与测试里有 `except StlNotFound`。
StlNotFound = StlNotFoundError


class GeometryTooLargeError(ValueError):
    """预览/掩码请求的预估内存超预算（P0-5，2026-10-24 整改）。

    旧守卫是「格数 > 64M 才拒」：64M 格恰好放行，而 dim=3 时 ``_grid`` 的
    三张 meshgrid float64 就是 1.5 GB，每个 zone 的 ``_stamp_zone`` 再产
    ~512 MB 临时量 —— 单请求 GB 级瞬时分配。Windows 没有 OOM killer，
    分配失败前整机换页，正在运行的求解器与后端一起卡死，恰好违反
    「后端必须活着」的设计前提。现在按**预估字节**在门口拒绝。
    """


# 单请求内存预算：meshgrid 本体 + 每 zone 临时量 + 掩码/类别栅格。
# 256MB 的依据：16GB 机器上「求解器（数 GB）+ 后端 + 帧缓存（默认 800MB
# 上限）+ OS」同存，预览类请求只是辅助视图，不值得为此冒换页风险。
_PREVIEW_MAX_BYTES = 256 * 1024 * 1024


def preview_memory_estimate(dim: int, nx: int, ny: int, nz: int, n_zones: int = 1) -> int:
    """一次体素化预览的**预估**峰值内存（字节，保守上取）。

    构成：``_grid`` 的 meshgrid 本体（dim=3 三张 float64、dim=2 两张）、
    每个 zone 在 ``_stamp_zone`` 里的临时量（保守按 2 张全尺寸 float64）、
    布尔掩码 / uint8 类别栅格。并发请求会叠加，所以这个数是单请求的
    「安静上限」而不是安全上限。
    """
    cells = nx * ny * (max(nz, 1) if dim == 3 else 1)
    grid_bytes = cells * 8 * (3 if dim == 3 else 2)
    zone_bytes = max(1, n_zones) * cells * 8 * 2
    return grid_bytes + zone_bytes + cells * 2


def check_preview_size(
    dim: int, nx: int, ny: int, nz: int, n_zones: int = 1, what: str = "几何预览"
) -> None:
    """预估内存超预算即响亮拒绝（R16：缺键/失败响亮失败，不猜默认值）。"""
    est = preview_memory_estimate(dim, nx, ny, nz, n_zones)
    if est > _PREVIEW_MAX_BYTES:
        nz_eff = max(nz, 1) if dim == 3 else 1
        raise GeometryTooLargeError(
            f"{what}的预估内存约 {est / 2**20:.0f} MB，超过单请求上限 "
            f"{_PREVIEW_MAX_BYTES / 2**20:.0f} MB（当前网格 {nx}×{ny}×{nz_eff}，"
            f"{n_zones} 个几何 zone）——请减小网格或域尺寸后重试"
        )


def _safe_stem(filename: str) -> str:
    """上传名的可用部分：剥扩展名、去掉一切路径成分与危险字符。

    POSIX 下 ``Path("..\\\\..\\\\x.stl").name`` 仍带反斜杠，Windows 拼接时
    会翻出 STL_DIR —— 所以按字符白名单重写，而不是信任 pathlib 的拆分。
    扩展名单独剥掉：``model.stl`` 的存储名是 ``model-<id>.stl``，
    不是 ``model.stl-<id>.stl``。
    """
    name = Path(str(filename or "")).name
    if name.lower().endswith(".stl"):
        name = name[:-4]
    name = "".join(c if (c.isalnum() or c in "._- ") else "_" for c in name)
    name = name.strip(" .") or "model"
    return name[:80]


def save_upload(filename: str, data: bytes) -> Path:
    ext = Path(str(filename)).suffix.lower()
    if ext != ".stl":
        raise StlError("only .stl files are accepted")
    if len(data) > 50 * 1024 * 1024:
        raise StlError("file exceeds the 50 MB limit")
    target = settings.STL_DIR / f"{_safe_stem(filename)}-{uuid.uuid4().hex[:8]}{ext}"
    if target.resolve().parent != settings.STL_DIR.resolve():
        raise StlError(f"refused to write outside the STL directory: {filename!r}")
    target.write_bytes(data)
    return target


def resolve_uploaded(filename: str) -> Path:
    """把「用户给的文件名」限制在 STL_DIR 内，只认单层名字。

    旧实现是 ``STL_DIR / filename``：绝对路径与 ``../`` 都能穿透出去，实测
    ``filename=C:\\...\\x.stl`` 返回 201 并把该文件的包围盒算了回来——
    等于任意文件读取原语（本工具虽只在本地跑，也不该有这条口子）。
    """
    name = str(filename or "").strip()
    if not name or name != Path(name).name or Path(name).is_absolute():
        raise StlError(f"只接受工作区内的文件名（不含路径），实际是 {filename!r}")
    root = settings.STL_DIR.resolve()
    p = root / name
    if p.resolve().parent != root:
        raise StlError(f"只接受工作区内的文件名（不含路径），实际是 {filename!r}")
    if not p.exists():
        raise StlNotFound(f"{name} not found")
    return p


def read_stl(path: Path) -> np.ndarray:
    """Return an (N, 3, 3) array of triangles. Supports ASCII and binary STL."""
    raw = path.read_bytes()
    if raw[:5] == b"solid":
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return _read_binary(path)
        if "facet normal" not in text[:4000]:
            return _read_binary(path)
        return _read_ascii(text)
    return _read_binary(path)


def _read_ascii(text: str) -> np.ndarray:
    verts: list[float] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex"):
            parts = s.split()
            if len(parts) >= 4:
                verts.append(float(parts[1]))
                verts.append(float(parts[2]))
                verts.append(float(parts[3]))
    arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)
    return arr


def _read_binary(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.read(80)
        if len(header) < 80:
            raise StlError("truncated STL header")
        count_bytes = f.read(4)
        if len(count_bytes) < 4:
            raise StlError("truncated STL triangle count")
        (count,) = struct.unpack("<I", count_bytes)
        body = f.read(count * 50)
    if len(body) < count * 50:
        raise StlError("truncated STL body")
    dtype = np.dtype(
        [("normal", "<f4", (3,)), ("v0", "<f4", (3,)), ("v1", "<f4", (3,)), ("v2", "<f4", (3,)), ("attr", "<u2")]
    )
    rec = np.frombuffer(body, dtype=dtype, count=count)
    return np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1).astype(np.float64)


def stl_info(path: Path) -> dict[str, Any]:
    tri = read_stl(path)
    if tri.size == 0:
        raise StlError("no triangles found in STL")
    lo = tri.reshape(-1, 3).min(axis=0)
    hi = tri.reshape(-1, 3).max(axis=0)
    return {
        "id": path.stem,
        "filename": path.name,
        "path": str(path.resolve()),
        "triangles": int(tri.shape[0]),
        "bounds": {"min": [float(x) for x in lo], "max": [float(x) for x in hi]},
        "size_bytes": path.stat().st_size,
    }


# ────────────────────────────────────────────────────────────────
# Analytic primitives -> solid mask
# ────────────────────────────────────────────────────────────────
def _grid(dim: int, nx: int, ny: int, nz: int, dx: float):
    # cell-centred coordinates
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    zs = (np.arange(max(nz, 1)) + 0.5) * dx if dim == 3 else np.array([0.5 * dx])
    if dim == 3:
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        return X, Y, Z
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return X, Y, None


def voxelise(
    geometry: dict[str, dict[str, Any]],
    dim: int,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    assembly: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Return a boolean solid mask for the configured zones.

    ``assembly`` (the Setup view's ordered step list) drives application
    order when given; ``{"kind": "invert"}`` steps flip the whole mask, so
    the preview statistics match what the solver will actually stamp.
    """
    X, Y, Z = _grid(dim, nx, ny, nz, dx)
    mask = np.zeros(X.shape, dtype=bool)
    if not geometry:
        return mask

    if assembly:
        for step in assembly:
            if not isinstance(step, dict):
                continue
            if str(step.get("kind")) == "invert":
                mask = ~mask
                continue
            zone = geometry.get(str(step.get("key") or ""))
            if isinstance(zone, dict):
                _stamp_zone(mask, zone, X, Y, Z, dx)
        return mask

    for zone in geometry.values():
        _stamp_zone(mask, zone, X, Y, Z, dx)
    return mask


def _stamp_zone(mask: np.ndarray, zone: dict[str, Any], X, Y, Z, dx: float) -> None:
    """OR one primitive's shape into the solid mask (cell-centred sampling)."""
    t = str(zone.get("type", "")).lower()
    center = np.asarray(zone.get("center") or [0.0, 0.0, 0.0], dtype=float)
    cx, cy = float(center[0]), float(center[1])
    cz = float(center[2]) if len(center) > 2 else 0.0
    if t == "sphere":
        r = float(zone.get("radius", 0.0))
        d2 = (X - cx) ** 2 + (Y - cy) ** 2 + ((Z - cz) ** 2 if Z is not None else 0.0)
        mask |= d2 <= r * r
    elif t == "cylinder":
        r = float(zone.get("radius", 0.0))
        h = float(zone.get("height", 0.0))
        n = np.asarray(zone.get("axis") or [0, 0, 1], dtype=float)
        nl = float(np.linalg.norm(n)) or 1.0
        nx_, ny_, nz_ = n / nl
        # 任意轴向：到轴线的距离² = |p-c|² − (p-c)·n)²；轴向范围 |proj| ≤ h/2
        dx_ = X - cx
        dy_ = Y - cy
        dz_ = (Z - cz) if Z is not None else 0.0
        proj = dx_ * nx_ + dy_ * ny_ + dz_ * nz_
        d2 = dx_ * dx_ + dy_ * dy_ + dz_ * dz_ - proj * proj
        axial = np.abs(proj) <= h / 2
        mask |= (d2 <= r * r) & axial
    elif t == "box":
        size = np.asarray(zone.get("size") or [dx, dx, dx], dtype=float)
        sx = float(size[0]) / 2
        sy = float(size[1]) / 2
        inx = np.abs(X - cx) <= sx
        iny = np.abs(Y - cy) <= sy
        if Z is not None:
            sz = float(size[2]) / 2 if len(size) > 2 else sx
            mask |= inx & iny & (np.abs(Z - cz) <= sz)
        else:
            mask |= inx & iny
    elif t == "cone":
        r = float(zone.get("radius", 0.0))
        h = float(zone.get("height", 0.0))
        zc = (Z if Z is not None else np.zeros_like(X)) - cz
        frac = np.clip(0.5 - zc / max(h, 1e-12), 0.0, 1.0)
        d2 = (X - cx) ** 2 + (Y - cy) ** 2
        mask |= (d2 <= (r * frac) ** 2) & (np.abs(zc) <= h / 2)
    elif t == "stl":
        # Bounding-box stand-in: a true STL voxeliser belongs in the solver.
        b = zone.get("bounds")
        if not b:
            return
        lo = np.asarray(b["min"], dtype=float)
        hi = np.asarray(b["max"], dtype=float)
        scale = zone.get("scale", 1.0)
        tr = np.asarray(zone.get("translate") or [0, 0, 0], dtype=float)
        if np.isscalar(scale):
            lo = lo * float(scale)
            hi = hi * float(scale)
        lo = lo + tr
        hi = hi + tr
        inx = (X >= lo[0]) & (X <= hi[0])
        iny = (Y >= lo[1]) & (Y <= hi[1])
        if Z is not None:
            inz = (Z >= lo[2]) & (Z <= hi[2])
            mask |= inx & iny & inz
        else:
            mask |= inx & iny


def preview_stats(
    geometry: dict[str, dict[str, Any]], dim: int, nx: int, ny: int, nz: int, dx: float = 1e-3,
    assembly: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    # P0-5：旧守卫 `nx*ny*max(nz,1) > 64M` 放行的恰好是危险量级本身
    # （64M 格 3D = 1.5GB meshgrid）。改为按预估字节判定，见
    # check_preview_size 的注释。
    n_zones = max(len(geometry or {}), len(assembly or []), 1)
    check_preview_size(dim, nx, ny, nz, n_zones=n_zones)
    # grid coords must share the geometry's unit (metres), otherwise every
    # zone lands outside the sampled domain and solid is always 0
    mask = voxelise(geometry, dim, nx, ny, max(nz, 1), dx, assembly=assembly)
    total = int(mask.size)
    solid = int(mask.sum())
    fluid = total - solid
    ratio = solid / total if total else 0.0
    # "Quality" is a heuristic: how far the solid fraction is from a degenerate
    # 0% / 100% domain, plus a penalty for very thin features.
    quality = float(1.0 - abs(ratio - 0.15) / 0.85)
    quality = max(0.0, min(1.0, quality))
    return {
        "total": total,
        "fluid": fluid,
        "solid": solid,
        "solid_ratio": round(ratio, 4),
        "quality": round(quality, 3),
    }


# ────────────────────────────────────────────────────────────────
# 解析后的三相归属（流体/固体/多孔）—— 采样页域图直接看"是不是固体"
# ────────────────────────────────────────────────────────────────
CATEGORY_FLUID = 0
CATEGORY_SOLID = 1
CATEGORY_POROUS = 2

# 与采样页图例一致：固体蓝、多孔品红、流体透明
_MASK_RGBA = {
    CATEGORY_SOLID: (90, 102, 216, 205),
    CATEGORY_POROUS: (176, 50, 126, 205),
}


def _zone_mask(zone: dict[str, Any], dim: int, nx: int, ny: int, nz: int, dx: float):
    """单 zone 掩码，**始终返回 3D** ``(nz, ny, nx)`` 以对齐 ``cat`` 的轴序。

    2D 时 ``_grid`` 只给 ``(ny, nx)``；直接拿去布尔索引 ``cat``（3D）会抛
    ``IndexError: size of axis is 1 but size of corresponding boolean axis
    is N``。采样页 2D 域图整张底图空白就是这个形状不匹配导致的
    （服务器 500 → 前端 catch 掉 → maskUrl=null）。
    """
    X, Y, Z = _grid(dim, nx, ny, nz, dx)
    m = np.zeros(X.shape, dtype=bool)
    _stamp_zone(m, zone, X, Y, Z, dx)
    if m.ndim == 2:  # 2D：补一层 z 轴
        m = m[None, :, :]
    return m


def resolve_categories(
    geometry: dict[str, dict[str, Any]],
    solid_entries: dict[str, dict[str, Any]],
    dim: int,
    nx: int,
    ny: int,
    nz: int,
    dx: float,
) -> np.ndarray:
    """按 solid 条目顺序解析逐格归属（0=流体 1=固体 2=多孔）。

    与求解器 `_load_solid_ic` 同序同义：concrete 盖固体、poro 盖多孔、
    substract 减为流体、invert 翻转 固体↔流体（多孔保持，与求解器一致）。
    ``solid_entries`` 为 YAML initialCondition.solid（dict 保序）。
    """
    nz_eff = max(nz, 1)
    # 内部轴序 (z, y, x)——与 _grid/_stamp_zone 的 3D 网格一致；
    # 返回前转置成 (ny, nx, nz) 供切片
    cat = np.zeros((nz_eff, ny, nx), dtype=np.uint8)
    for entry in (solid_entries or {}).values():
        if not isinstance(entry, dict):
            continue
        etype = str(entry.get("type", "")).lower()
        if etype == "invert":
            was_solid = cat == CATEGORY_SOLID
            was_fluid = cat == CATEGORY_FLUID
            cat[was_solid] = CATEGORY_FLUID
            cat[was_fluid] = CATEGORY_SOLID
            continue
        zone = str(entry.get("zone", ""))
        if zone == "ALL":
            m = np.ones((nz_eff, ny, nx), dtype=bool)
        elif zone in geometry:
            m = _zone_mask(geometry[zone], dim, nx, ny, nz_eff, dx)
        else:
            continue
        if etype == "poro":
            cat[m] = CATEGORY_POROUS
        elif etype == "substract":
            cat[m] = CATEGORY_FLUID
        else:  # concrete / 未识别类型按固体处理
            cat[m] = CATEGORY_SOLID
    return cat.transpose(1, 2, 0)


def uniform_along_z(cat: np.ndarray) -> bool:
    """几何是否沿 z 均匀（各深度切片相同）——采样页据此提示「拖 z 不会变」。"""
    nz = cat.shape[2]
    if nz <= 1:
        return True
    seen = {cat[:, :, 0].tobytes(), cat[:, :, -1].tobytes(), cat[:, :, nz // 2].tobytes()}
    return len(seen) == 1


def mask_png_b64(cat2d: np.ndarray) -> str:
    """类别栅格 → RGBA PNG（流体透明），行 0 = y 高端。"""
    import base64
    import io

    from PIL import Image

    rgba = np.zeros((cat2d.shape[0], cat2d.shape[1], 4), dtype=np.uint8)
    for category, color in _MASK_RGBA.items():
        rgba[cat2d == category] = color
    img = Image.fromarray(rgba[::-1], "RGBA")  # 翻转：行 0 = y 高端（画布顶部）
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()
