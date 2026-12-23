"""Run control + live progress over WebSocket."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

from ..schemas import (
    AotExportRequest,
    LogLine,
    RunProgress,
    RunRequest,
    RunStatus,
    RunSummary,
)
from ..services import case_store, run_manager
from ..services.run_manager import run_manager as rm

log = logging.getLogger("lbm_console.runs")

router = APIRouter(prefix="/runs", tags=["runs"])


def _resolve(case_id: str, body: RunRequest):
    case = case_store.get_case(case_id)
    if not case:
        raise HTTPException(404, {"message": f"算例 {case_id} 不存在", "errors": [f"case {case_id} not found"]})
    cfg = case_store.read_config(case_id) or {}
    tc = cfg.get("timeControl") if isinstance(cfg.get("timeControl"), dict) else {}
    try:
        dt = float(tc.get("DT") or 0) or 1.0
        end_time = float(tc.get("endTime") or 0)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            422,
            {
                "message": (
                    f"算例 {case_id} 的 timeControl 含非数值字段"
                    f"（DT={tc.get('DT')!r}, endTime={tc.get('endTime')!r}），无法计算总步数"
                ),
                "errors": ["请先修正配置中的 timeControl.DT / timeControl.endTime"],
            },
        ) from exc
    req = body.model_dump()
    req["total_steps"] = int(round(end_time / dt))
    req["end_time"] = end_time
    return case, req


def _start_failure_response(run) -> None:
    """求解器启动失败（run.status == failed 且未建泵）→ 422。

    run_manager.start() 的 OSError 早退路径把 run 置 failed 后直接 return，
    不建日志泵。此时必须**响亮失败**：把算例状态写成 failed（而不是
    running——那会让列表页永久显示「运行中」、监控页永远转圈，且没有
    任何路径能纠正，P1-13），并把 run 日志里的错误线索回给客户端。
    """
    clues = [l.text for l in run.logs if l.level == "ERROR"][-3:]
    raise HTTPException(
        422,
        {
            "message": "求解器启动失败：请检查求解器安装与启动模式（LBM_CONSOLE_LAUNCH）",
            "errors": clues or ["start() 未留下错误日志（异常路径）"],
        },
    )


@router.post("/{case_id}", response_model=RunSummary, status_code=201)
async def start_run(case_id: str, body: RunRequest):
    case, req = _resolve(case_id, body)
    # 迁移自愈：index 里存的绝对路径可能已失效，按当前工作区解析
    meta = case_store.get_meta(case_id)
    cfg_path = str(case_store.resolve_config_path(meta)) if meta else case.config_path
    run = rm.create(case_id, cfg_path, req)
    await rm.start(run)
    if run.status == RunStatus.failed:
        # P1-13：启动失败不得置 running——先回写 failed 再拒绝
        case_store.update_case(case_id, status=RunStatus.failed)
        _start_failure_response(run)
    case_store.update_case(case_id, status="running")
    return RunSummary(**run.summary())


@router.get("", response_model=list[RunSummary])
def list_runs(limit: int = 200, offset: int = 0):
    """运行列表（新→旧）。

    为什么要分页：长跑数月后 runs 会无限增长，而前端只滚一个 max-h-44 的
    小列表 —— 后端全量返回纯属浪费。默认取最近 200 条，够 UI 用；需要更多
    显式给 limit/offset。

    P2-15：旧实现 ``[RunSummary(**r) for r in all_runs[lo:hi]]`` 先全量
    构造摘要再切片——limit=10 时也构造 10 万条。摘要构造含 pydantic 校验，
    是真开销；现在先按时间排序切片（``rm.list_page``）、再只构造被选中的
    摘要。``_load_persisted`` 启动时全量读入的问题单独评估（见整改报告）：
    改动需要 run 记录的分页存储格式，风险大于收益，保持现状。
    """
    page = rm.list_page(limit=limit, offset=offset)
    return [RunSummary(**r.summary()) for r in page]


@router.get("/{run_id}")
def get_run(run_id: str):
    run = rm.get(run_id)
    if not run:
        raise HTTPException(404, {"message": f"运行 {run_id} 不存在", "errors": [f"run {run_id} not found"]})
    return run.snapshot()


@router.post("/{run_id}/stop")
async def stop_run(run_id: str):
    if not await rm.stop(run_id):
        raise HTTPException(
            404,
            {"message": f"运行 {run_id} 不存在或未在运行", "errors": [f"run {run_id} not found or not running"]},
        )
    return {"stopped": run_id}


@router.get("/{run_id}/logs", response_model=list[LogLine])
def get_logs(run_id: str, limit: int = 400):
    run = rm.get(run_id)
    if not run:
        raise HTTPException(404, {"message": f"运行 {run_id} 不存在", "errors": [f"run {run_id} not found"]})
    return list(run.logs)[-limit:]


@router.get("/{run_id}/logs/stream")
def stream_logs(run_id: str):
    run = rm.get(run_id)
    if not run:
        raise HTTPException(404, {"message": f"运行 {run_id} 不存在", "errors": [f"run {run_id} not found"]})

    def gen():
        seen = 0
        while True:
            logs = list(run.logs)
            for line in logs[seen:]:
                seen += 1
                yield f"data: {line.model_dump_json()}\n\n"
            if run.status in ("finished", "failed", "killed"):
                yield "event: done\ndata: {}\n\n"
                break
            import time

            time.sleep(0.4)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/{run_id}/progress", response_model=RunProgress)
def get_progress(run_id: str):
    run = rm.get(run_id)
    if not run:
        raise HTTPException(404, {"message": f"运行 {run_id} 不存在", "errors": [f"run {run_id} not found"]})
    return run.progress


@router.websocket("/{run_id}/ws")
async def run_ws(ws: WebSocket, run_id: str):
    await ws.accept()
    if rm.get(run_id) is None:
        await ws.send_json({"type": "error", "data": {"message": f"run {run_id} not found"}})
        await ws.close()
        return
    try:
        async for payload in rm.stream(run_id):
            await ws.send_json(payload)
    except WebSocketDisconnect:
        return


# ────────────────────────────────────────────────────────────────
# AOT 工件（solver 侧 export_aot / manifest 指纹，2026-09-22 console 接入）
# 工件目录 = workspace/cases/<id>/aot/；导出走 run_manager 子进程
# （CLI --export-aot，构建 2 编译步后退出），校验走 CLI --check-aot
# 子进程（纯 Python 指纹比对，无 Taichi init）——求解器永不进本进程。
# ────────────────────────────────────────────────────────────────
def _aot_dir(case_id: str) -> Any:
    case = case_store.get_case(case_id)
    if not case:
        raise HTTPException(404, {"message": f"算例 {case_id} 不存在", "errors": [f"case {case_id} not found"]})
    return case_store.case_dir(case_id) / "aot"


def _read_aot_manifest(aot_dir: Any) -> dict[str, Any] | None:
    import json

    mf = aot_dir / "manifest.json"
    if not mf.exists():
        return None
    try:
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return None
    return manifest if isinstance(manifest, dict) else None


def _friendly_arch(arch: Any) -> Any:
    """taichi arch 枚举串（str(ti.cfg.arch)='Arch.x64'）→ 配置词汇（cpu）。"""
    return {
        "Arch.x64": "cpu",
        "Arch.arm64": "cpu",
        "Arch.cuda": "cuda",
        "Arch.vulkan": "vulkan",
        "Arch.metal": "metal",
        "Arch.dx11": "dx11",
        "Arch.opengl": "opengl",
    }.get(str(arch), arch)


@router.post("/{case_id}/aot", response_model=RunSummary, status_code=201)
async def export_aot(case_id: str, body: AotExportRequest | None = None):
    """编译当前算例变体并导出 AOT 工件（kernels+fields+manifest.json）。

    冷变体首次编译 ~1-3 分钟：走 run_manager 后台子进程（可停止、日志实时
    可见、运行列表可见 kind=aot 条目）。算例已有活动仿真时拒绝（409）——
    导出不需要打断仿真，也不应被单实例语义顺手杀掉。
    """
    case = case_store.get_case(case_id)
    if not case:
        raise HTTPException(404, {"message": f"算例 {case_id} 不存在", "errors": [f"case {case_id} not found"]})
    active = [
        r for r in rm.list()
        if r.get("case_id") == case_id and r.get("status") in ("running", "starting")
    ]
    if active:
        raise HTTPException(
            409,
            {
                "message": f"算例 {case_id} 有活动运行，导出 AOT 前请先停止",
                "errors": ["stop the active run before exporting AOT"],
            },
        )
    cfg_path = case_store.resolve_config_path(case_store.get_meta(case_id) or {})
    run = rm.create(
        case_id,
        str(cfg_path),
        {
            "case_id": case_id,
            "kind": "aot",
            "arch": (body.arch if body else None),
            "verbose": 1,
            # CLI 导出模式只跑 2 个编译步；total_steps 给进度条一个真实分母
            "total_steps": 2,
            "end_time": 0.0,
        },
    )
    await rm.start(run)
    if run.status == RunStatus.failed:
        # 与 start_run 同一道理：启动失败不返回假 201（P1-13）
        _start_failure_response(run)
    return RunSummary(**run.summary())


@router.get("/{case_id}/aot")
def aot_status(case_id: str):
    """AOT 工件状态：清单摘要（已导出时）+ 进行中的导出 run（若有）。"""
    aot_dir = _aot_dir(case_id)
    manifest = _read_aot_manifest(aot_dir)
    active = next(
        (
            r
            for r in rm.list()
            if r.get("case_id") == case_id
            and r.get("kind") == "aot"
            and r.get("status") in ("running", "starting")
        ),
        None,
    )
    out: dict[str, Any] = {
        "dir": str(aot_dir),
        "exported": manifest is not None,
        "active_run": active,
    }
    if manifest is not None:
        try:
            mtime = (aot_dir / "manifest.json").stat().st_mtime
        except OSError:
            mtime = None
        excluded = manifest.get("excluded") or {}
        out.update(
            {
                "kernels": len(manifest.get("kernels", [])),
                "fields": len(manifest.get("fields", [])),
                "excluded_kernels": len(excluded.get("kernels", [])),
                "excluded_fields": len(excluded.get("fields", [])),
                "taichi": manifest.get("taichi"),
                "arch": _friendly_arch(manifest.get("arch")),
                "has_fingerprint": manifest.get("fingerprint") is not None,
                "exported_at": mtime,
            }
        )
    return out


@router.post("/{case_id}/aot/check")
async def check_aot(case_id: str):
    """当前算例 config ↔ 已导出工件的编译期冻结项校验（CLI --check-aot）。

    编译期冻结项（维度/流式/碰撞/模块开关/物种/BC 类型/网格…）
    不一致时逐条列差异；BC 数值、IC 值、endTime 等运行期项允许不同。
    """
    import asyncio
    import json
    import os
    import sys

    from .. import settings

    aot_dir = _aot_dir(case_id)
    if not (aot_dir / "manifest.json").exists():
        raise HTTPException(
            404,
            {"message": f"算例 {case_id} 尚无 AOT 工件，请先导出", "errors": ["export first"]},
        )
    cfg_path = case_store.resolve_config_path(case_store.get_meta(case_id) or {})
    if settings.SOLVER_LAUNCH_MODE == "console":
        cmd = ["lbm"]
    else:
        cmd = [sys.executable, "-m", "cli"]
    cmd += ["-c", str(cfg_path), "-v", "0", "--check-aot", str(aot_dir)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(settings.SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(settings.REPO_ROOT),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout=120)
    except asyncio.TimeoutError:
        raise HTTPException(
            504,
            {"message": "AOT 校验超时（120 秒）", "errors": ["AOT validation timed out after 120s"]},
        ) from None
    text = raw.decode("utf-8", errors="replace").strip()
    # CLI 在 WARNING 级日志之上输出一行 JSON verdict——取最后一行可解析的
    verdict = None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                verdict = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if verdict is None:
        # P1-17：不把求解器 stdout 原文（含绝对路径/异常栈）回传给客户端。
        # 原文只进服务端日志；客户端得到结论 + 不带内部细节的简短提示。
        log.warning("AOT check produced no verdict for case %s; raw tail: %s",
                    case_id, text[-500:])
        return {
            "ok": False,
            "message": "校验器未给出结论（求解器输出异常）——请查看运行日志或重试",
        }
    return verdict


__all__ = ["router", "run_manager", "case_store"]
