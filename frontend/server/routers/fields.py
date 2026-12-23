"""Post-processing data: field catalogue, frame index, slice extraction.

错误形制（P1-16，2026-10-24 整改）：全部 HTTPException 的 detail 都是对象
``{"message": ..., "errors": [...]}``，与 main.py 领域错误处理同形；旧的
裸字符串形全部收敛。500 只在真正意外时出现，且不回传异常原文/绝对路径
（P1-17：原文进服务端日志）。
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from .. import settings
from ..schemas import FieldDescriptor, SliceResponse, TimeSeriesResponse
from ..services import bridge, case_store, vtk_reader

log = logging.getLogger("lbm_console.fields")

# overlay 结果缓存：等值线/流线重算占请求时延大头；键含帧文件路径（mtime
# 由帧级缓存负责，输出目录 clear 后路径不复现）
_OVERLAY_CACHE_MAX = 32
_overlay_cache: dict[tuple, str] = {}
_oblique_cache: dict[tuple, dict] = {}
_OBLIQUE_CACHE_MAX = 24

router = APIRouter(prefix="/fields", tags=["fields"])

RE_STEP = re.compile(r"_(\d+)\.(vtr|vts|vti)$", re.IGNORECASE)


def _output_dir(case_id: str) -> Path:
    """Locate VTK output for a case.

    The solver writes relative to its CWD (repo root), so we probe a few known
    locations before giving up. Keeping this lookup in one place means a future
    solver change to an absolute ``outputControl.vtk.path`` is a one-line fix.
    """
    candidates = [
        case_store.output_dir(case_id),
        settings.REPO_ROOT / "examples" / case_id / "vtk",
        settings.REPO_ROOT / "examples" / case_id,
    ]
    cfg = case_store.read_config(case_id) or {}
    oc = (cfg.get("outputControl") or {}).get("vtk") or {}
    if oc.get("path"):
        candidates.insert(0, settings.REPO_ROOT / str(oc["path"]))
        candidates.insert(0, case_store.case_dir(case_id) / str(oc["path"]))
    for c in candidates:
        if c.exists() and any(c.rglob("*.pvd")) or (c.exists() and any(c.glob("*.vtr"))):
            return c
    return candidates[0]


def _rel(p: Path) -> str:
    """Repo-relative path when possible; the workspace may live outside the
    repo (LBM_CONSOLE_WORKSPACE), where an absolute path is the honest answer."""
    try:
        return str(p.relative_to(settings.REPO_ROOT))
    except ValueError:
        return str(p.resolve())


_DIR_CACHE: dict[str, tuple[float, list[tuple[int, Path]], dict[str, float]]] = {}
# 自适应 TTL：目录内容没变时翻倍（最多 30s），变了回 1s——空闲算例的
# 重复切片请求几乎零开销，运行中算例仍保持 1s 新鲜度
_DIR_CACHE_TTL_MIN = 1.0
_DIR_CACHE_TTL_MAX = 30.0


def _dir_snapshot(d: Path) -> tuple[list[tuple[int, Path]], dict[str, float]]:
    """(frames, pvd times) with an adaptive-TTL cache — every slice/overlay
    request used to re-glob the output dir and re-parse the PVD XML."""
    key = str(d)
    now = time.time()
    hit = _DIR_CACHE.get(key)
    if hit and now - hit[0] < hit[3]:
        return hit[1], hit[2]
    files = _frame_files(d)
    times = _pvd_times(d)
    if len(_DIR_CACHE) > 16:
        _DIR_CACHE.clear()
    if hit and files == hit[1] and times == hit[2]:
        ttl = min(hit[3] * 2, _DIR_CACHE_TTL_MAX)
    else:
        ttl = _DIR_CACHE_TTL_MIN
    _DIR_CACHE[key] = (now, files, times, ttl)
    return files, times


def _frame_files(d: Path) -> list[tuple[int, Path]]:
    """All frames as (step, path), ordered by step."""
    out: list[tuple[int, Path]] = []
    if not d.exists():
        return out
    for f in d.rglob("*.vt[ris]"):
        m = RE_STEP.search(f.name)
        out.append((int(m.group(1)) if m else 0, f))
    out.sort(key=lambda x: x[0])
    return out


def _pvd_times(d: Path) -> dict[str, float]:
    """filename → physical time from the newest .pvd, when present."""
    pvds = sorted(d.glob("*.pvd")) if d.exists() else []
    return vtk_reader.read_pvd_times(pvds[-1]) if pvds else {}


def _frame_time(name: str, step: int, times: dict[str, float], cfg: dict | None) -> float:
    if name in times:
        return times[name]
    dt = ((cfg or {}).get("timeControl") or {}).get("DT")
    try:
        return step * float(dt) if dt else 0.0
    except (TypeError, ValueError):
        return 0.0


def _load_latest(case_id: str) -> tuple[vtk_reader.Frame, int, float]:
    """Latest frame of a case, with step and physical time."""
    d = _output_dir(case_id)
    files, times = _dir_snapshot(d)
    if not files:
        raise HTTPException(
            404, {"message": f"算例 {case_id} 没有输出帧", "errors": [f"no output frames for case {case_id}"]}
        )
    step, path = files[-1]
    try:
        frame = vtk_reader.load_frame(path)
    except FileNotFoundError as exc:
        raise HTTPException(
            404, {"message": "输出帧不存在", "errors": ["frame file vanished between scan and load"]}
        ) from exc
    except Exception as exc:  # unreadable/corrupt frame
        # P1-17：异常原文/绝对路径只进服务端日志；客户端得到帧号与结论
        log.warning("latest frame unreadable for case %s: %s: %s", case_id, path, exc)
        raise HTTPException(
            422,
            {
                "message": f"帧数据损坏或缺失（帧 step={step}），请重新导出或检查输出目录",
                "errors": ["frame data is corrupt or missing"],
            },
        ) from exc
    cfg = case_store.read_config(case_id) or {}
    t = _frame_time(path.name, step, times, cfg)
    return frame, step, t


def _resolve_frame(case_id: str, step: int | None) -> tuple[vtk_reader.Frame, int, float]:
    """Frame for ``step`` (latest when None), with step number and physical time.

    P2-17：旧实现先 ``_load_latest`` 再加载目标帧——请求旧帧时同一个
    6M 格帧（vtk_reader 自证 ~345MB 驻留）白加载一遍，纯粹为了拿
    「最新 step」与目标值比较。帧缓存会兜住第二次读取，但首访/缓存被
    逐出的请求双倍付费。现在直接从目录快照定位目标帧，只读它自己。
    """
    d = _output_dir(case_id)
    files, times = _dir_snapshot(d)
    if not files:
        raise HTTPException(
            404, {"message": f"算例 {case_id} 没有输出帧", "errors": [f"no output frames for case {case_id}"]}
        )
    if step is None:
        fstep, path = files[-1]
    else:
        hit = next(((s, p) for s, p in files if s == step), None)
        if hit is None:
            raise HTTPException(
                404,
                {
                    "message": f"算例 {case_id} 不存在 step={step} 的输出帧",
                    "errors": [f"step {step} not found for case {case_id}"],
                },
            )
        fstep, path = hit
    try:
        frame = vtk_reader.load_frame(path)
    except FileNotFoundError as exc:
        raise HTTPException(
            404, {"message": "输出帧不存在", "errors": ["frame file vanished between scan and load"]}
        ) from exc
    except Exception as exc:  # unreadable/corrupt frame
        # P1-17：异常原文只进服务端日志；客户端得到帧号与结论，无内部细节
        log.warning("frame unreadable for case %s: %s: %s", case_id, path, exc)
        raise HTTPException(
            422,
            {
                "message": f"帧数据损坏或缺失（帧 step={fstep}），请重新导出或检查输出目录",
                "errors": ["frame data is corrupt or missing"],
            },
        ) from exc
    cfg = case_store.read_config(case_id) or {}
    t = _frame_time(path.name, fstep, times, cfg)
    return frame, fstep, t


def _plane_index(frame: vtk_reader.Frame, axis: str) -> str:
    """Normalise the requested slice axis (2D cases always slice at z)."""
    if frame.nz == 1:
        return "z"
    if axis not in ("x", "y", "z"):
        raise HTTPException(
            422,
            {"message": "axis 必须是 x/y/z 之一", "errors": [f"axis must be x/y/z, got {axis!r}"]},
        )
    return axis


def _parse_normal(normal: str | None) -> list[float] | None:
    """``normal="a,b,c"`` → 有限、非零的三维向量；畸形输入 422 而不是 500。

    旧实现直接 ``float(x)``：``normal=abc`` 抛 ValueError 变 500，``0,0,0``
    在 overlay 路径上没有校验（除零 → NaN 平面），且 ``1,2`` 会被 ``[:3]``
    静默当成二维法向。
    """
    if not normal:
        return None
    out: list[float] = []
    for part in normal.split(","):
        try:
            v = float(part.strip())
        except ValueError:
            raise HTTPException(
                422,
                {
                    "message": "normal 需要三个逗号分隔的数值",
                    "errors": [f"normal needs three comma-separated numbers, got {normal!r}"],
                },
            ) from None
        if not math.isfinite(v):
            raise HTTPException(
                422,
                {"message": "normal 含非有限分量", "errors": [f"normal has a non-finite component: {normal!r}"]},
            )
        out.append(v)
    if len(out) != 3:
        raise HTTPException(
            422,
            {"message": "normal 需要恰好三个分量", "errors": [f"normal needs exactly 3 components, got {normal!r}"]},
        )
    if max(abs(v) for v in out) < 1e-9:
        raise HTTPException(
            422, {"message": "normal 不能是零向量", "errors": ["normal cannot be the zero vector"]}
        )
    return out


def _plane_position(n_axis: int, index: int | None, pos: float | None) -> int:
    """切片平面选择：``index`` 必须落在真实格面上（越界 422，不外钳）。"""
    if index is not None:
        if not 0 <= index < n_axis:
            raise HTTPException(
                422,
                {
                    "message": f"index {index} 超出该轴的合法范围",
                    "errors": [f"index {index} is out of range 0..{n_axis - 1}"],
                },
            )
        return int(index)
    if pos is not None:
        return int(round(max(0.0, min(1.0, pos)) * (n_axis - 1)))
    return n_axis // 2


@router.get("/catalogue", response_model=list[FieldDescriptor])
def catalogue(case_id: str | None = None):
    """Static catalogue ∪ the arrays actually present in the latest frame.

    Entries whose data does not exist for the case (module off, species not
    simulated, derived-only fields) are marked ``enabled=false`` so the UI can
    grey them out instead of erroring at render time.
    """
    cfg = case_store.read_config(case_id) if case_id else None
    out = [FieldDescriptor(**f) for f in bridge.fields_for(cfg)]
    if not case_id:
        return out
    try:
        frame, _, _ = _load_latest(case_id)
    except HTTPException:
        return out

    arrays = set(frame.arrays)
    lower = {a.lower(): a for a in arrays}
    # 兜底白名单：静态目录没收录、但帧里出现了的名字，至少别被贴上
    # 「xxx 质量分数」这种错标签（那会让压力场看起来像个组分）。
    # 压力台账三个场平时由静态目录带标签，这里只防「帧有、目录说它不可用」
    # 的情况（配置被手改过、或压力台账在别处被打开）。
    misc = {
        "rho_solid", "dTf", "dTs", "emissivity", "solid_init",
        "p_abs", "rho_g", "div_u",
    }

    def available(key: str) -> bool:
        if key in ("umag", "ux", "uy", "uz", "vort"):
            return frame.velocity is not None
        if key == "p":
            return "rho" in arrays
        if key == "T":
            return "Tf" in arrays
        if key.startswith("Y_"):
            return key[2:].lower() in lower
        return key in arrays

    for f in out:
        f.enabled = f.enabled and available(f.key)

    # append arrays the static catalogue does not know (species, extra exports)
    surfaced: set[str] = set()
    for f in out:
        k = f.key
        if k in arrays:
            surfaced.add(k)
        elif k.startswith("Y_") and k[2:].lower() in lower:
            surfaced.add(lower[k[2:].lower()])
        elif k == "T" and "Tf" in arrays:
            surfaced.add("Tf")
    for name in sorted(arrays):
        if name in surfaced:
            continue
        if name.startswith("d ") and name[2:] in surfaced:
            out.append(
                FieldDescriptor(
                    key=name, label=f"d {name[2:]}", group="组分 SPECIES", unit="—", enabled=True
                )
            )
        elif name.endswith("(S)"):
            out.append(
                FieldDescriptor(
                    key=name,
                    label=f"{name[:-3]}（固相）",
                    group="组分 SPECIES",
                    unit="—",
                    enabled=True,
                )
            )
        elif name in misc or name.startswith(("solid_fluid_", "radiation_")):
            out.append(
                FieldDescriptor(key=name, label=name, group="其他 MISC", unit="", enabled=True)
            )
        else:
            out.append(
                FieldDescriptor(
                    key=name, label=f"{name} 质量分数", group="组分 SPECIES", unit="—", enabled=True
                )
            )
        surfaced.add(name)
    return out


@router.get("/{case_id}/frames", response_model=TimeSeriesResponse)
def frames(case_id: str):
    d = _output_dir(case_id)
    cfg = case_store.read_config(case_id) or {}
    times = _pvd_times(d)
    out = [
        {
            "step": step,
            "time": _frame_time(f.name, step, times, cfg),
            "file": _rel(f),
        }
        for step, f in _frame_files(d)
    ]
    pvds = sorted(d.glob("*.pvd")) if d.exists() else []
    return TimeSeriesResponse(
        frames=out, pvd=_rel(pvds[0]) if pvds else None
    )


@router.get("/{case_id}/colormap")
def colormap(name: str = "inferno"):
    """Server-side colour table so the canvas and any PNG export agree."""
    stops = {
        "inferno": ["#0B0F3C", "#2C2A8F", "#6B2E9E", "#B23A83", "#E85A4B", "#F5A623", "#FCE9A8"],
        "viridis": ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"],
        "coolwarm": ["#3B4CC0", "#7B9FF9", "#DDDDDD", "#F6A385", "#B40426"],
        "plasma": ["#0D0887", "#7E03A8", "#CC4678", "#F89441", "#F0F921"],
        "turbo": [
            "#30123B", "#4458CB", "#2F9BDA", "#0BD0D9", "#3ACCB2",
            "#8FD744", "#C9E634", "#F8B93E", "#F7803E", "#E35933", "#B81A27",
        ],
        "jet": ["#000080", "#0000FF", "#00FFFF", "#FFFF00", "#FF0000", "#800000"],
    }.get(name, ["#0B0F3C", "#5865F2", "#35ED7E", "#F5A623", "#FCE9A8"])
    return {"name": name, "stops": stops}


@router.get("/{case_id}/stats")
def stats(case_id: str):
    """Aggregate statistics — sourced from the run log when available."""
    from ..services.run_manager import run_manager as rm

    run = rm.latest_for_case(case_id)
    if not run:
        return {"available": False}
    p = run.progress
    return {
        "available": True,
        "rho": p.rho,
        "vmax": p.vmax,
        "tmax": p.tmax,
        "mlups": p.mlups,
        "step": p.step,
        "percent": p.percent,
    }


@router.get("/{case_id}/slice", response_model=SliceResponse)
def slice_data(
    case_id: str,
    field: str = "Tf",
    axis: str = "y",
    pos: float | None = None,
    index: int | None = None,
    step: int | None = None,
    normal: str | None = None,
):
    """Extract one 2D slice of ``field`` as a browser-ready payload.

    ``pos`` (0..1) is the fractional position along ``axis``; ``index`` picks
    an exact lattice plane and wins when both are given. ``step`` selects a
    frame; the latest one is used when omitted. 2D cases always slice at z.

    ``normal="a,b,c"`` switches to a camera-normal oblique slice: ``pos``
    becomes the offset along the normal (0.5 = through the volume center).
    """
    frame, fstep, t = _resolve_frame(case_id, step)

    if field not in frame.available_keys():
        raise HTTPException(
            404,
            {
                "message": f"帧 step={fstep} 中场 {field} 不存在",
                "errors": [f"field {field!r} not present in frame {fstep}"],
            },
        )

    if normal:
        nvec = _parse_normal(normal)
        off = (pos if pos is not None else 0.5) * 2 - 1
        cache_key = (str(frame.path), field, tuple(np.round(nvec, 4)), round(off, 4))
        cached = _oblique_cache.get(cache_key)
        if cached is None:
            ob = vtk_reader.extract_oblique_slice(
                frame, field, nvec, off
            )
            cached = vtk_reader.finalize_slice_payload(ob["plane"], field, ob["extent"], 0, "view")
            if len(_oblique_cache) >= _OBLIQUE_CACHE_MAX:
                _oblique_cache.pop(next(iter(_oblique_cache)))
            _oblique_cache[cache_key] = cached
        return SliceResponse(
            field=field,
            axis="view",
            index=0,
            pos=pos if pos is not None else 0.5,
            step=fstep,
            time=t,
            width=cached["width"],
            height=cached["height"],
            unit=cached["unit"],
            data=cached["data"],
            range=cached["range"],
            dims=list(frame.dims),
            extent=cached["extent"],
        )

    axis = _plane_index(frame, axis)

    n_axis = frame.dims[("x", "y", "z").index(axis)]
    idx = _plane_position(n_axis, index, pos)

    payload = vtk_reader.extract_slice(frame, field, axis, idx)
    return SliceResponse(
        field=field,
        axis=payload["axis"],
        index=payload["index"],
        pos=idx / max(n_axis - 1, 1),
        step=fstep,
        time=t,
        width=payload["width"],
        height=payload["height"],
        unit=payload["unit"],
        data=payload["data"],
        range=payload["range"],
        dims=list(frame.dims),
        extent=payload["extent"],
    )


def _sampling_dirs(case_id: str) -> list[Path]:
    """Probe the locations the solver writes sampling CSVs to."""
    cfg = case_store.read_config(case_id) or {}
    dirs = [case_store.case_dir(case_id) / "output" / "sampling"]
    oc = ((cfg.get("sampling") or {}).get("output_dir")) or ""
    if oc:
        dirs.insert(0, case_store.case_dir(case_id) / str(oc))
        dirs.append(settings.REPO_ROOT / str(oc))
    dirs.append(settings.REPO_ROOT / "output" / "sampling")  # solver CWD default
    seen, out = set(), []
    for d in dirs:
        r = str(d.resolve())
        if r not in seen:
            seen.add(r)
            out.append(d)
    return out


_SAMPLING_TYPES = ("global_integral", "source_integral", "outlet_flux", "inlet_flux", "point")


def _parse_sampling_csv(path: Path) -> dict | None:
    """Parse one solver sampling CSV into a JSON-ready series."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    meta_line = next((l for l in lines if l.startswith("#")), "")
    meta = meta_line.lstrip("#,").strip()
    data_lines = [l for l in lines if l.strip() and not l.startswith("#")]
    if len(data_lines) < 1:
        return None
    columns = [c.strip() for c in data_lines[0].split(",")]
    rows = []
    for l in data_lines[1:]:
        try:
            rows.append([float(x) for x in l.split(",")])
        except ValueError:
            continue
    if not rows:
        return None
    # 长序列降采样：>4000 点按步长抽取，保留首末点
    if len(rows) > 4000:
        stride = -(-len(rows) // 4000)
        rows = rows[::stride] + [rows[-1]]
    fname = path.stem  # {safe_name}_{type}
    stype = next((t for t in _SAMPLING_TYPES if fname.endswith("_" + t)), "point")
    name = fname[: len(fname) - len(stype) - 1]
    return {
        "name": name,
        "type": stype,
        "file": _rel(path),
        "columns": columns,
        "rows": rows,
        "meta": meta,
    }


@router.get("/{case_id}/sampling")
def sampling_series(case_id: str):
    """All user-defined sampling series recorded for a case (2D/3D alike)."""
    out = []
    for d in _sampling_dirs(case_id):
        if not d.exists():
            continue
        for f in sorted(d.glob("*.csv")):
            s = _parse_sampling_csv(f)
            if s:
                out.append(s)
    return {"series": out}


@router.get("/{case_id}/sampling/raw")
def sampling_raw(case_id: str, file: str):
    """Serve the original CSV for download."""
    p = Path(file)
    allowed = {str(d.resolve()) for d in _sampling_dirs(case_id)}
    if not p.exists() or p.suffix != ".csv" or str(p.resolve().parent) not in allowed:
        raise HTTPException(
            404, {"message": "采样文件不存在或不在允许的目录", "errors": ["sampling file not found"]}
        )
    from fastapi.responses import FileResponse

    return FileResponse(str(p), media_type="text/csv", filename=p.name)


@router.get("/{case_id}/overlay")
def overlay_data(
    case_id: str,
    field: str = "umag",
    axis: str = "y",
    pos: float | None = None,
    index: int | None = None,
    step: int | None = None,
    kind: str = "all",
    normal: str | None = None,
):
    """Contour lines + streamlines + velocity arrows for one slice.

    Same plane selection semantics as ``/slice``; coordinates are fractional
    on the slice plane (v from bottom to top) so the canvas can map them onto
    the drawn quad directly.

    ``kind`` selects a single layer (iso | stream | vector) — the viewer only
    needs one at a time. The response is a hand-rolled JSON string: payload
    nesting (tens of thousands of 2-float lists) makes FastAPI's
    jsonable_encoder the dominant cost, dwarfing the actual computation.
    Results are cached per (frame file, field, axis, index, kind).
    """
    kinds_map = {"iso": {"contours"}, "stream": {"streams"}, "vector": {"arrows"}}
    kinds = kinds_map.get(kind, {"contours", "streams", "arrows"})
    frame, fstep, _ = _resolve_frame(case_id, step)
    if field not in frame.available_keys():
        raise HTTPException(
            404,
            {
                "message": f"帧 step={fstep} 中场 {field} 不存在",
                "errors": [f"field {field!r} not present in frame {fstep}"],
            },
        )

    # 相机法向切片：oblique 平面直接生成叠加层（缓存含法向与偏移）
    if normal:
        nvec = _parse_normal(normal)
        off = (pos if pos is not None else 0.5) * 2 - 1
        cache_key = (str(frame.path), field, "view", tuple(np.round(nvec, 4)), round(off, 4), kind)
        body = _overlay_cache.get(cache_key)
        if body is None:
            ob = vtk_reader.extract_oblique_slice(frame, field, nvec, off)
            vu, vv = ob.get("vel_u"), ob.get("vel_v")
            payload = vtk_reader.compute_overlays_from_plane(ob["plane"], vu, vv, kinds)
            payload["step"] = fstep
            body = json.dumps(payload)
            if len(_overlay_cache) >= _OVERLAY_CACHE_MAX:
                _overlay_cache.pop(next(iter(_overlay_cache)))
            _overlay_cache[cache_key] = body
        return Response(content=body, media_type="application/json")

    axis = _plane_index(frame, axis)
    n_axis = frame.dims[("x", "y", "z").index(axis)]
    idx = _plane_position(n_axis, index, pos)

    cache_key = (str(frame.path), field, axis, idx, kind)
    body = _overlay_cache.get(cache_key)
    if body is None:
        payload = vtk_reader.compute_overlays(frame, field, axis, idx, kinds)
        payload["step"] = fstep
        body = json.dumps(payload)
        if len(_overlay_cache) >= _OVERLAY_CACHE_MAX:
            _overlay_cache.pop(next(iter(_overlay_cache)))
        _overlay_cache[cache_key] = body
    return Response(content=body, media_type="application/json")
