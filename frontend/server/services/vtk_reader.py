"""VTK frame reading and slice extraction for the post-processing views.

Sits in the services layer so routers stay thin; no router imports pyvista
directly. This module only *reads* files the solver wrote (``.vts``/``.vtr``
frames plus ``.pvd`` collections) — per the project's hard rule it must not
import ``LBM``.

Data contract (frozen, see ``src/LBM/common/_shared_io.py``):
point data arrays are Fortran-ordered over ``(nx, ny, nz)``; ``velocity`` is
a 3-component vector; ``Tf``/``Ts`` are already in Kelvin, everything else in
lattice units.
"""
from __future__ import annotations

import base64
import os
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Longest slice side sent to the browser; anything larger is stride-decimated.
MAX_SIDE = 1024

#: Physical units for arrays the solver exports in physical units already.
#: Everything else (rho, velocity, species, derived) stays in lattice units.
FIELD_UNITS: dict[str, str] = {
    "Tf": "K",
    "Ts": "K",
    # 压力台账（basic.pressureEvolution）的三个导出场在求解器侧就是物理量：
    # p_abs 是 P0 + k(T)(ρ−1) 的绝对压强 [Pa]，rho_g = p/(R_mix T) 是真实气相
    # 密度 [kg/m³]，div_u 是柱坐标散度 [1/s]。注意它们与 `p` 不是一个东西
    # —— `p` 是无量纲格点压力 (ρ−1)/3，故意不列进这张表。
    "p_abs": "Pa",
    "rho_g": "kg/m³",
    "div_u": "1/s",
}

#: Fields computed in the console from other arrays (never exported by the solver).
#: `p` is the weak-compressibility lattice pressure (rho - 1)/3 — DIMENSIONLESS,
#: which is why it is not in FIELD_UNITS.
DERIVED_FIELDS = ("umag", "p", "vort")


@dataclass
class Frame:
    """One loaded ``.vts``/``.vtr`` frame — arrays in logical ``(nx, ny, nz)`` layout."""

    path: Path
    dims: tuple[int, int, int]
    bounds: tuple[float, float, float, float, float, float]  # x0,x1,y0,y1,z0,z1
    arrays: dict[str, np.ndarray]
    velocity: np.ndarray | None  # (nx, ny, nz, 3) or None

    @property
    def nx(self) -> int:
        return self.dims[0]

    @property
    def ny(self) -> int:
        return self.dims[1]

    @property
    def nz(self) -> int:
        return self.dims[2]

    def available_keys(self) -> list[str]:
        """Every displayable field key, derived ones included."""
        keys = list(self.arrays)
        if self.velocity is not None:
            keys += ["ux", "uy", "uz"]
            keys += [k for k in DERIVED_FIELDS if k != "p" or "rho" in self.arrays]
        return keys


# ────────────────────────────────────────────────────────────────
# Frame cache — parsing a 100³ frame costs real time; runs re-request the
# same frames for every field/axis/slice combination.
#
# Bounded by total bytes (LRU), not frame count: a 6M-cell frame costs
# ~5× its file size in RAM (~345 MB), so a fixed 4-frame cap could hold
# >1 GB and starve the machine on big cases. Override with
# LBM_CONSOLE_FRAME_CACHE_MB (default 800 MB — keep modest: on 16 GB
# machines the solver + backend + OS compete; a bigger budget starved the
# backend into native crashes under memory pressure).
# ────────────────────────────────────────────────────────────────
_CACHE_MAX_BYTES = int(os.environ.get("LBM_CONSOLE_FRAME_CACHE_MB", "800")) * 1024 * 1024
# 单帧超过总预算的 80% 时完全不缓存（避免一个巨帧把缓存挤穿）
_NO_CACHE_FRACTION = 0.8
_cache: dict[str, tuple[float, int, Frame]] = {}
_cache_lock = threading.Lock()


def _cache_key(path: Path) -> str:
    return str(path.resolve())


def _cache_evict_locked() -> None:
    """LRU: drop oldest entries until under the byte budget."""
    total = sum(size for _mt, size, _f in _cache.values())
    while total > _CACHE_MAX_BYTES and _cache:
        oldest = next(iter(_cache))
        total -= _cache.pop(oldest)[1]


def load_frame(path: Path) -> Frame:
    """Load (or fetch from cache) one VTK frame."""
    import pyvista as pv  # lazy: keeps server startup light

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"frame not found: {path}")
    stat = path.stat()
    key = _cache_key(path)
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
            return hit[2]

    grid = pv.read(str(path))
    dims = tuple(int(d) for d in grid.dimensions)
    if len(dims) != 3:
        raise ValueError(f"unsupported grid rank in {path.name}: dims={dims}")
    nx, ny, nz = dims
    bounds = tuple(float(b) for b in grid.bounds)

    arrays: dict[str, np.ndarray] = {}
    velocity: np.ndarray | None = None
    for name in grid.point_data:
        arr = np.asarray(grid.point_data[name])
        if arr.ndim == 2 and arr.shape[1] == 3 and name == "velocity":
            velocity = arr.reshape((nx, ny, nz, 3), order="F")
            continue
        if arr.ndim == 1:
            arrays[name] = arr.reshape((nx, ny, nz), order="F")
        elif arr.ndim == 3:
            arrays[name] = arr
    # pyevtk paths may store velocity as separate components
    if velocity is None:
        comp = {}
        for name in ("vx", "vy", "vz", "ux", "uy", "uz"):
            if name in grid.point_data:
                comp[name] = np.asarray(grid.point_data[name]).reshape((nx, ny, nz), order="F")
        if len(comp) >= 3:
            vx = comp.get("vx", comp.get("ux"))
            vy = comp.get("vy", comp.get("uy"))
            vz = comp.get("vz", comp.get("uz"))
            velocity = np.stack([vx, vy, vz], axis=-1)

    frame = Frame(path=path, dims=dims, bounds=bounds, arrays=arrays, velocity=velocity)
    with _cache_lock:
        _cache.pop(key, None)  # 刷新 LRU 位置（重读的帧视为最近使用）
        # 估算驻留内存：文件 size × ~5（pyvista 网格 + numpy 副本）。
        # 超预算的巨帧不缓存——读一次用完即弃，保证缓存总量可控。
        resident = stat.st_size * 5
        if resident <= _CACHE_MAX_BYTES * _NO_CACHE_FRACTION:
            _cache[key] = (stat.st_mtime, stat.st_size, frame)
            _cache_evict_locked()
    return frame


# ────────────────────────────────────────────────────────────────
# .pvd parsing — the solver's PVDWriter records real physical time per frame
# ────────────────────────────────────────────────────────────────
def read_pvd_times(pvd_path: Path) -> dict[str, float]:
    """Map frame filename → physical time from a ``.pvd`` collection."""
    try:
        root = ET.parse(str(pvd_path)).getroot()
    except ET.ParseError:
        return {}
    out: dict[str, float] = {}
    for ds in root.iter("DataSet"):
        f = ds.get("file")
        # PVD 标准属性是 timestep（PVDWriter 写它）；测试/旧文件可能写 time。
        # 历史 bug：只读 "time" 使真实 PVD 的所有帧时间静默回落 0.0
        t = ds.get("timestep")
        if t is None:
            t = ds.get("time")
        if f:
            try:
                out[Path(f).name] = float(t) if t is not None else 0.0
            except ValueError:
                out[Path(f).name] = 0.0
    return out


# ────────────────────────────────────────────────────────────────
# Derived fields
# ────────────────────────────────────────────────────────────────
def derive(frame: Frame, key: str) -> np.ndarray:
    """Compute a derived field over the whole frame, logical layout."""
    if key == "umag":
        if frame.velocity is None:
            raise KeyError("umag")
        return np.sqrt(np.sum(frame.velocity**2, axis=-1))
    if key == "p":
        if "rho" not in frame.arrays:
            raise KeyError("p")
        # Lattice isothermal pressure: p = cs²·ρ with cs² = 1/3, reference ρ₀ = 1
        return (frame.arrays["rho"] - 1.0) / 3.0
    if key == "vort":
        if frame.velocity is None:
            raise KeyError("vort")
        vx, vy, vz = (frame.velocity[..., i] for i in range(3))
        nz = frame.nz
        if nz == 1:  # 2D: ω_z = ∂uy/∂x − ∂ux/∂y
            return np.gradient(vy, axis=0) - np.gradient(vx, axis=1)
        # 3D: report the in-plane curl component per slice orientation; the
        # full curl vector needs all three gradients, the viewer shows one.
        wx = np.gradient(vz, axis=1) - np.gradient(vy, axis=2)
        wy = np.gradient(vx, axis=2) - np.gradient(vz, axis=0)
        wz = np.gradient(vy, axis=0) - np.gradient(vx, axis=1)
        # default to ω_z magnitude convention; slicing picks the component
        return {"x": wx, "y": wy, "z": wz}["z"]
    raise KeyError(key)


def vort_component(frame: Frame, axis: str) -> np.ndarray:
    """Vorticity component normal to ``axis`` slices (3D) or ω_z (2D)."""
    assert frame.velocity is not None
    vx, vy, vz = (frame.velocity[..., i] for i in range(3))
    if frame.nz == 1:
        return np.gradient(vy, axis=0) - np.gradient(vx, axis=1)
    comps = {
        "x": np.gradient(vz, axis=1) - np.gradient(vy, axis=2),
        "y": np.gradient(vx, axis=2) - np.gradient(vz, axis=0),
        "z": np.gradient(vy, axis=0) - np.gradient(vx, axis=1),
    }
    return comps[axis]


# ────────────────────────────────────────────────────────────────
# Slice extraction
# ────────────────────────────────────────────────────────────────
_AXIS_NORMAL = {"x": 0, "y": 1, "z": 2}
#: (horizontal, vertical) in-plane axes for each slice normal
_IN_PLANE = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}
_AXIS_NAMES = ("x", "y", "z")


def resolve_field(frame: Frame, field: str, axis: str) -> np.ndarray:
    """Return the full 3D array for ``field``, deriving when needed."""
    if field in ("ux", "uy", "uz"):
        if frame.velocity is None:
            raise KeyError(field)
        return frame.velocity[..., ("ux", "uy", "uz").index(field)]
    if field == "vort" and frame.velocity is not None:
        return vort_component(frame, axis)
    if field in frame.arrays:
        return frame.arrays[field]
    return derive(frame, field)  # raises KeyError when impossible


def extract_slice(
    frame: Frame,
    field: str,
    axis: str,
    index: int,
) -> dict:
    """Extract one slice as a browser-ready payload.

    Returns ``{width, height, data (base64 <f4), range, unit, extent}``.
    Row 0 of the payload corresponds to the *high* end of the vertical axis
    (canvas images draw row 0 at the top, physical axes point up).
    """
    if axis not in _AXIS_NORMAL:
        raise ValueError(f"axis must be one of x/y/z, got {axis!r}")
    arr = resolve_field(frame, field, axis)
    if arr.shape != frame.dims:
        raise ValueError(f"field {field} shape {arr.shape} != grid {frame.dims}")

    # A 2D case (nz == 1) only has meaningful z-slices; force them so the UI
    # never requests a degenerate 1-pixel line.
    if frame.nz == 1:
        axis = "z"
    normal = _AXIS_NORMAL[axis]
    n_axis = frame.dims[normal]
    index = int(max(0, min(n_axis - 1, index)))

    sl = [slice(None)] * 3
    sl[normal] = index
    # transpose so payload columns = horizontal in-plane axis and rows =
    # vertical in-plane axis (matches the extent labels below)
    plane = arr[tuple(sl)].T

    # vertical axis points up: flip so low coordinate ends up at canvas bottom
    plane = np.flipud(plane)

    # stride-decimate to MAX_SIDE on the longest side
    h, w = plane.shape
    stride = max(1, -(-max(h, w) // MAX_SIDE))
    if stride > 1:
        plane = plane[::stride, ::stride]

    plane = np.ascontiguousarray(plane, dtype="<f4")
    finite = plane[np.isfinite(plane)]
    if finite.size:
        lo = float(finite.min())
        hi = float(finite.max())
    else:
        lo = hi = 0.0
    plane = np.nan_to_num(plane, nan=0.0, posinf=hi or 1.0, neginf=lo or 0.0)
    if hi <= lo:
        hi = lo + 1e-12

    return {
        "width": int(plane.shape[1]),
        "height": int(plane.shape[0]),
        "data": base64.b64encode(plane.tobytes()).decode("ascii"),
        "range": [lo, hi],
        "unit": FIELD_UNITS.get(field, "LU" if field in DERIVED_FIELDS or field == "rho" else "—"),
        "extent": _extent(frame, axis),
        "index": index,
        "axis": axis,
    }


def finalize_slice_payload(plane: np.ndarray, field: str, extent: dict, index: int, axis: str) -> dict:
    """NaN 清洗 + range + base64 —— 与 extract_slice 同构的收尾打包。"""
    plane = np.nan_to_num(plane, nan=0.0)
    finite = plane[np.isfinite(plane)]
    lo = float(finite.min()) if finite.size else 0.0
    hi = float(finite.max()) if finite.size else 0.0
    if hi <= lo:
        hi = lo + 1e-12
    return {
        "width": int(plane.shape[1]),
        "height": int(plane.shape[0]),
        "data": base64.b64encode(np.ascontiguousarray(plane, dtype=np.float32).tobytes()).decode("ascii"),
        "range": [lo, hi],
        "unit": FIELD_UNITS.get(field, "LU" if field in DERIVED_FIELDS or field == "rho" else "—"),
        "extent": extent,
        "index": index,
        "axis": axis,
    }


def _extent(frame: Frame, axis: str) -> dict:
    """Physical coordinate ranges of the two in-plane axes, for canvas labels."""
    h_ax, v_ax = _IN_PLANE[axis]
    out = {"labels": [], "min": [], "max": []}
    for a in (h_ax, v_ax):
        lo, hi = float(frame.bounds[2 * a]), float(frame.bounds[2 * a + 1])
        out["labels"].append(f"{_AXIS_NAMES[a]} (m)")
        out["min"].append(lo)
        out["max"].append(hi)
    return out


# ────────────────────────────────────────────────────────────────
# Slice-plane overlays: isolines / streamlines / velocity arrows.
#
# All output coordinates are fractional (0..1) on the slice plane:
# h from left to right, v from BOTTOM to TOP (canvas maps v→(1-y)).
# Computation happens in raw index space, where the grid is isotropic
# (uniform DX), so index-space directions equal physical directions.
# ────────────────────────────────────────────────────────────────
def _raw_slice(arr, axis: str, index: int):
    """Slice at ``index`` WITHOUT the payload transpose/flip — (n_h, n_v), v up."""
    h_ax, v_ax = _IN_PLANE[axis]
    normal = _AXIS_NORMAL[axis]
    sl = [slice(None)] * 3
    sl[normal] = index
    return arr[tuple(sl)]


def _plane_velocity(frame: Frame, axis: str, index: int):
    """In-plane velocity components (u along h, v along v) or (None, None)."""
    if frame.velocity is None:
        return None, None
    h_ax, v_ax = _IN_PLANE[axis]
    u = _raw_slice(frame.velocity[..., h_ax], axis, index)
    v = _raw_slice(frame.velocity[..., v_ax], axis, index)
    return u, v


def _contour_segments(plane, n_levels: int = 8) -> list:
    """Isolines of ``plane`` as polylines in fractional plane coordinates.

    Uses contourpy (ships with matplotlib, C++ core — ~3 ms for 8 levels on
    a 160×80 plane). The previous implementation rebuilt a matplotlib figure
    per request, which alone cost ~9 s and made the Workbench feel dead.
    """
    finite = plane[np.isfinite(plane)]
    if finite.size < 4 or float(finite.max()) - float(finite.min()) <= 1e-12:
        return []
    levels = np.linspace(float(finite.min()), float(finite.max()), n_levels + 2)[1:-1]
    nh, nv = plane.shape
    segs = []
    try:
        from contourpy import contour_generator

        gen = contour_generator(z=np.asarray(plane, dtype=float))
        for level in levels:
            for pts in gen.lines(float(level)):
                if len(pts) < 2:
                    continue
                f = np.stack(
                    [pts[:, 1] / max(nh - 1, 1), 1.0 - pts[:, 0] / max(nv - 1, 1)], axis=1
                )
                segs.append(np.round(f, 4).tolist())
        return segs
    except ImportError:  # pragma: no cover - contourpy ships with matplotlib
        pass
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    try:
        cs = plt.contour(plane, levels=levels)
        # matplotlib maps Z[row, col] to (x=col, y=row): x walks the v axis,
        # y walks the h axis — both as fractional plane coords with v up.
        for pts_list in cs.allsegs:
            for pts in pts_list:
                if len(pts) < 2:
                    continue
                f = np.stack(
                    [pts[:, 1] / max(nh - 1, 1), 1.0 - pts[:, 0] / max(nv - 1, 1)], axis=1
                )
                segs.append(np.round(f, 4).tolist())
        return segs
    finally:
        plt.close(fig)


def _bilinear(u, v, x: float, y: float):
    i0, j0 = int(x), int(y)
    i1, j1 = min(i0 + 1, u.shape[0] - 1), min(j0 + 1, u.shape[1] - 1)
    fx, fy = x - i0, y - j0
    uu = (
        u[i0, j0] * (1 - fx) * (1 - fy)
        + u[i1, j0] * fx * (1 - fy)
        + u[i0, j1] * (1 - fx) * fy
        + u[i1, j1] * fx * fy
    )
    vv = (
        v[i0, j0] * (1 - fx) * (1 - fy)
        + v[i1, j0] * fx * (1 - fy)
        + v[i0, j1] * (1 - fx) * fy
        + v[i1, j1] * fx * fy
    )
    return float(uu), float(vv)


def _sampled_velocity(u, v):
    """Coarsen the velocity plane to ≈24×18 samples for arrow rendering."""
    nh, nv = u.shape
    sx, sy = max(1, nh // 24), max(1, nv // 18)
    mag = np.hypot(u, v)
    mmax = float(mag.max()) if mag.size else 0.0
    out = []
    if mmax <= 1e-12:
        return out
    for j in range(sy // 2, nv, sy):
        for i in range(sx // 2, nh, sx):
            m = float(mag[i, j])
            if m <= 1e-12:
                continue
            out.append(
                [
                    round(i / max(nh - 1, 1), 4),
                    round(j / max(nv - 1, 1), 4),
                    round(float(u[i, j]) / m, 4),
                    round(float(v[i, j]) / m, 4),
                    round(m / mmax, 4),
                ]
            )
    return out


def _streamlines(u, v, n_seeds=(10, 8), max_steps=400):
    """RK2 streamlines through the in-plane velocity field (fraction coords).

    Cost note: pure-Python RK2 loop over ~80 seeds × 2 directions × 400
    steps; heavier settings only made the first stream-mode request seconds
    slower — results are cached per (frame, field, plane) anyway.
    """
    nh, nv = u.shape
    mag = np.hypot(u, v)
    mmax = float(mag.max()) if mag.size else 0.0
    if mmax <= 1e-12:
        return []
    dt = 1.0 / mmax  # ≈1 cell per step at max speed
    lines = []
    m0, n0 = n_seeds
    for a in range(m0):
        for b in range(n0):
            x0 = (nh - 1) * (0.05 + 0.90 * a / max(m0 - 1, 1))
            y0 = (nv - 1) * (0.05 + 0.90 * b / max(n0 - 1, 1))
            line: list[list[float]] = []
            for sgn in (1, -1):  # forward then backward, joined at the seed
                half: list[list[float]] = []
                cx, cy = x0, y0
                for _ in range(max_steps):
                    uu, vv = _bilinear(u, v, cx, cy)
                    if sgn * (uu * uu + vv * vv) ** 0.5 < 1e-9:
                        break
                    kx, ky = sgn * uu * dt, sgn * vv * dt
                    mx_, my_ = cx + 0.5 * kx, cy + 0.5 * ky
                    uu2, vv2 = _bilinear(u, v, mx_, my_)
                    cx += 0.5 * (kx + sgn * uu2 * dt)
                    cy += 0.5 * (ky + sgn * vv2 * dt)
                    if not (0 <= cx <= nh - 1 and 0 <= cy <= nv - 1):
                        break
                    half.append([cx, cy])
                line = half[::-1] + line if sgn < 0 else half
            if len(line) >= 10:
                f = [
                    [round(px / max(nh - 1, 1), 4), round(py / max(nv - 1, 1), 4)]
                    for px, py in line[::3]  # decimate: payload stays small
                ]
                lines.append(f)
    return lines


def compute_overlays(frame: Frame, field: str, axis: str, index: int, kinds: set[str] | None = None) -> dict:
    """Contour lines + streamlines + arrows for one slice, fraction coords.

    ``kinds`` selects which layers to compute ({"contours", "streams",
    "arrows"}); the viewer only ever needs one at a time, and skipping the
    others cuts both compute and payload.
    """
    kinds = kinds or {"contours", "streams", "arrows"}
    if axis not in _AXIS_NORMAL:
        raise ValueError(f"axis must be one of x/y/z, got {axis!r}")
    if frame.nz == 1:
        axis = "z"
    normal = _AXIS_NORMAL[axis]
    n_axis = frame.dims[normal]
    index = int(max(0, min(n_axis - 1, index)))

    scalar = resolve_field(frame, field, axis)
    if scalar.shape != frame.dims:
        raise ValueError(f"field {field} shape {scalar.shape} != grid {frame.dims}")
    plane = _raw_slice(scalar, axis, index)
    u, v = _plane_velocity(frame, axis, index)

    out: dict = {
        "field": field,
        "axis": axis,
        "index": index,
        "size": [int(plane.shape[0]), int(plane.shape[1])],  # (n_h, n_v)
        "contours": [],
        "streams": [],
        "arrows": [],
        "extent": _extent(frame, axis),
    }
    if "contours" in kinds:
        out["contours"] = _contour_segments(plane)
    if u is not None and v is not None:
        if "streams" in kinds:
            out["streams"] = _streamlines(u, v)
        if "arrows" in kinds:
            out["arrows"] = _sampled_velocity(u, v)
    return out


# ────────────────────────────────────────────────────────────────
# 任意法向（相机视线）切片——三线性采样
# ────────────────────────────────────────────────────────────────
def _trilinear(vol: np.ndarray, FI: np.ndarray, FJ: np.ndarray, FK: np.ndarray) -> np.ndarray:
    """三线性插值：vol (nx,ny,nz)，FI/FJ/FK 为分数索引（出界 → NaN）。"""
    nx, ny, nz = vol.shape
    inside = (
        (FI >= 0) & (FI <= nx - 1) & (FJ >= 0) & (FJ <= ny - 1) & (FK >= 0) & (FK <= nz - 1)
    )
    Xi = np.clip(FI, 0, nx - 1)
    Yi = np.clip(FJ, 0, ny - 1)
    Zi = np.clip(FK, 0, nz - 1)
    x0 = np.floor(Xi).astype(np.int64)
    y0 = np.floor(Yi).astype(np.int64)
    z0 = np.floor(Zi).astype(np.int64)
    x1 = np.minimum(x0 + 1, nx - 1)
    y1 = np.minimum(y0 + 1, ny - 1)
    z1 = np.minimum(z0 + 1, nz - 1)
    fx = Xi - x0
    fy = Yi - y0
    fz = Zi - z0
    out = (
        vol[x0, y0, z0] * (1 - fx) * (1 - fy) * (1 - fz)
        + vol[x1, y0, z0] * fx * (1 - fy) * (1 - fz)
        + vol[x0, y1, z0] * (1 - fx) * fy * (1 - fz)
        + vol[x0, y0, z1] * (1 - fx) * (1 - fy) * fz
        + vol[x1, y1, z0] * fx * fy * (1 - fz)
        + vol[x1, y0, z1] * fx * (1 - fy) * fz
        + vol[x0, y1, z1] * (1 - fx) * fy * fz
        + vol[x1, y1, z1] * fx * fy * fz
    )
    return np.where(inside, out, np.nan)


def extract_oblique_slice(frame: Frame, field: str, normal, offset_frac: float = 0.0, n_side: int = 320) -> dict:
    """沿任意法向的三线性采样切片（相机视线视图）。

    返回与 ``extract_slice`` 同构的 payload：plane 行 0 = v 高端，
    extent 为平面内两个正交方向（u/v）的物理范围（±L/2，L = 对角线）。
    """
    arr = resolve_field(frame, field, "z" if frame.nz == 1 else "x")
    if arr.shape != frame.dims:
        raise ValueError(f"field {field} shape mismatch")

    b = frame.bounds
    sizes = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]], dtype=float)
    n = np.asarray(normal, dtype=float)
    n = n / (np.linalg.norm(n) or 1.0)
    up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(up, n)
    u = u / (np.linalg.norm(u) or 1.0)
    v = np.cross(n, u)

    L = float(np.linalg.norm(sizes))
    center = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
    origin = center + n * (offset_frac * L / 2)

    ax = (np.arange(n_side) / (n_side - 1) - 0.5) * L
    A, Bp = np.meshgrid(ax, ax)
    pts = origin[None, None, :] + A[..., None] * u + Bp[..., None] * v
    fi = pts[..., 0] / max(sizes[0], 1e-12) * frame.dims[0] - 0.5
    fj = pts[..., 1] / max(sizes[1], 1e-12) * frame.dims[1] - 0.5
    fk = pts[..., 2] / max(sizes[2], 1e-12) * frame.dims[2] - 0.5

    plane = _trilinear(arr, fi, fj, fk)

    vel_u = vel_v = None
    if frame.velocity is not None:
        vel = np.stack([
            _trilinear(frame.velocity[..., 0], fi, fj, fk),
            _trilinear(frame.velocity[..., 1], fi, fj, fk),
            _trilinear(frame.velocity[..., 2], fi, fj, fk),
        ], axis=-1)
        vel_u = vel @ u
        vel_v = vel @ np.asarray(v)

    extent = {
        "labels": ["平面u (m)", "平面v (m)"],
        "min": [-L / 2, -L / 2],
        "max": [L / 2, L / 2],
    }
    out = {
        "plane": plane,
        "vel_u": vel_u,
        "vel_v": vel_v,
        "u_vec": u.tolist(),
        "v_vec": np.asarray(v).tolist(),
        "normal": n.tolist(),
        "extent": extent,
    }
    return out


def compute_overlays_from_plane(plane: np.ndarray, vel_u: np.ndarray | None, vel_v: np.ndarray | None, kinds: set[str]) -> dict:
    """对（任意朝向的）已采样平面生成叠加层，与 compute_overlays 同构。"""
    out: dict = {"contours": [], "streams": [], "arrows": []}
    if "contours" in kinds:
        out["contours"] = _contour_segments(plane)
    if vel_u is not None and vel_v is not None:
        if "streams" in kinds:
            out["streams"] = _streamlines(vel_u, vel_v)
        if "arrows" in kinds:
            out["arrows"] = _sampled_velocity(vel_u, vel_v)
    return out
