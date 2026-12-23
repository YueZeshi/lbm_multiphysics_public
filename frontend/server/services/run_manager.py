"""Run management: launch the solver as a child process, tail its log, emit progress.

Design notes
------------
The solver is launched **out of process** on purpose:

* a Taichi/GPU crash cannot take the web server (and the user's session) down;
* the frontend keeps serving cached results while a run is in flight;
* ``kill()`` is a real ``SIGTERM`` on the child, not a cooperative flag.

Progress has two channels, in this order:

1. **structured hook** (``__LBM_PROGRESS__ {json}``) —— 唯一正式通道。
2. **regex over the human-readable log** — legacy fallback. It is fragile by
   construction: ``RE_STEP`` will happily eat any line containing the word
   "step" and a number, and it only survives today because the solver's log
   wording happens to be controlled.

The fallback is therefore **on notice**: the first time a run falls back to it,
the run gets a WARN log line naming ``LEGACY_PROGRESS_DEADLINE``, and a test
fails once that date has passed (forcing the fallback to be deleted rather than
silently kept forever).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from .. import settings
from ..schemas import LogLine, RunProgress, RunStatus
from . import case_store

log = logging.getLogger("lbm_console.runs")

# ── Log line patterns emitted by src/LBM (see runner.py / solver log_info)
# ⚠️ LEGACY：下面这些正则是「结构化钩子出现之前」的权宜之计，只在求解器没有
# 打 __LBM_PROGRESS__ 时兜底。新增解析需求请走 PROGRESS_HOOK，不要再加正则。
RE_MLUPS = re.compile(r"MLUPS=([\d.]+)")
RE_EXEC = re.compile(r"Execution time:([\d.]+)s")
RE_STEP = re.compile(r"\bstep\s*[:=]?\s*(\d+)", re.IGNORECASE)
RE_TIME = re.compile(r"\bt(?:ime)?\s*[:=]\s*([-\d.eE+]+)", re.IGNORECASE)
RE_RHO = re.compile(r"ρ|rho", re.IGNORECASE)
RE_VMAX = re.compile(r"vmax\s*[:=]\s*([-\d.eE+]+)", re.IGNORECASE)
RE_TMAX = re.compile(r"T_?max\s*[:=]\s*([-\d.eE+]+)", re.IGNORECASE)
RE_LEVEL = re.compile(r"\b(INFO|WARN|WARNING|ERROR|DEBUG|CRITICAL)\b")
RE_PROGRESS_JSON = re.compile(r"__LBM_PROGRESS__\s*(\{.*\})")
RE_JIT = re.compile(r"JIT compilation:([\d.]+)s")

# 结构化进度钩子：求解器每步（或按间隔）打一行 `__LBM_PROGRESS__ {json}`，
# 是唯一正式通道。正则组只在它缺席时兜底，并限期移除。
PROGRESS_HOOK = "__LBM_PROGRESS__"
LEGACY_PROGRESS_DEADLINE = date(2026, 12, 31)
# 求解阶段标记：让 Monitor 在 JIT 编译期间显示「编译中」而不是像卡死
RE_PHASE_INIT = re.compile(r"Simulation initializing")
RE_PHASE_COMPILE = re.compile(r"first step will take long time|compilation time")

MAX_LOG_LINES = 2000

# taskkill 自身超时（秒）：超过就收尸它并回退 proc.kill()。提成常量是为
# 测试可打补丁——15s 的等待不能进单元测试。
_TASKKILL_TIMEOUT = 15


async def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """尽力杀掉 solver 进程树（async：stop() 在事件循环里调用）。

    Windows 上 .venv 的 python.exe 可能是 uv 转发 stub，真身是其子进程——
    只 terminate 会把真身留成孤儿继续烧 CPU/内存（真实事故），所以走
    ``taskkill /T /F``。taskkill 自身超时/找不到进程都只记日志：停止按钮
    背后抛 500 会让用户以为「停不下来」，而进程其实已经死了。

    P1-12（2026-10-24）：旧实现是同步 ``subprocess.run(taskkill,
    timeout=15)``，被 async stop() 直接调用会冻结事件循环最多 15 秒——
    WS 进度推送、日志泵、其他请求全部停顿，单用户界面表现就是「后端
    卡死」。改为 ``create_subprocess_exec`` + ``wait_for``，等待期间
    事件循环继续服务其他协程。
    """
    try:
        if os.name == "nt":
            tk = await asyncio.create_subprocess_exec(
                "taskkill", "/PID", str(proc.pid), "/T", "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(tk.wait(), timeout=_TASKKILL_TIMEOUT)
            except asyncio.TimeoutError:
                # taskkill 自身卡死（极少见）：先收尸它，再走 kill() 兜底
                with contextlib.suppress(Exception):
                    tk.kill()
                raise
        else:
            proc.terminate()
    except ProcessLookupError:
        pass  # 进程已退出：停止按钮背后不需要一场 500
    except Exception:  # noqa: BLE001 — timeout / OSError / already-exited races
        log.warning("kill of pid %s failed; falling back to kill()", proc.pid, exc_info=True)
        try:
            proc.kill()
        except Exception:
            pass

# ── 非有限浮点：HTTP 层承载不了，必须在进模型前清理 ──────────────
# ``src/LBM/run/runner.py`` 的进度钩子用 ``json.dumps`` 打印 ``vmax``，而
# Python 的 json 默认允许 ``NaN``/``Infinity`` 字面量；``json.loads`` 也照收。
# 于是求解器一发散，``RunProgress.vmax`` 就是 nan，随后快照经 starlette 的
# ``JSONResponse``（``allow_nan=False``）序列化时抛 ValueError，``GET /runs/{id}``
# 与 WebSocket 快照双双 500 —— 恰好在最该看到「异常」的时候把监控页打崩。
# 对策：诊断量的非有限值降级为 None，另置 ``nonfinite`` 标志让 UI 报异常；
# 派生量（速率/估计值）直接清零或置 None。
_DIAG_FIELDS = ("rho", "vmax", "tmax", "du", "dT")
_OPT_FLOAT_FIELDS = ("eta_s", "compile_s")
_DERIVED_FIELDS = ("mlups", "step_ms", "sim_time", "percent", "end_time")


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _sanitise_progress(p: RunProgress) -> None:
    """Replace non-finite floats with JSON-safe values (see module note)."""
    for name in _DIAG_FIELDS:
        v = getattr(p, name, None)
        if v is not None and not _is_finite_number(v):
            setattr(p, name, None)
            p.nonfinite = True
    for name in _OPT_FLOAT_FIELDS:
        v = getattr(p, name, None)
        if v is not None and not _is_finite_number(v):
            setattr(p, name, None)
    for name in _DERIVED_FIELDS:
        if not _is_finite_number(getattr(p, name, 0.0)):
            setattr(p, name, 0.0)


def _now_iso() -> str:
    """本地时间 + UTC 偏移（ISO 8601）。

    旧实现是裸的 ``%Y-%m-%dT%H:%M:%S``：换机器读 runs JSON 时两台机器的
    时间不可比（不知道各自时区）。带上偏移后排序/归档才是可信的。
    """
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass
class Run:
    run_id: str
    case_id: str
    config_path: str
    request: dict[str, Any]
    status: RunStatus = RunStatus.idle
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    output_dir: str | None = None
    progress: RunProgress = field(default_factory=RunProgress)  # type: ignore[arg-type]
    # 进度通道："hook"（结构化，正式）/ "legacy"（正则兜底，限期迁移）/ None（还没判出）
    progress_mode: str | None = field(default=None, repr=False, compare=False)
    logs: deque[LogLine] = field(default_factory=lambda: deque(maxlen=MAX_LOG_LINES))
    proc: subprocess.Popen | None = None
    _subs: set[asyncio.Queue] = field(default_factory=set)

    # ── pub/sub ────────────────────────────────────────────────
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def _publish(self, payload: dict[str, Any]) -> None:
        for q in list(self._subs):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:  # slow consumer — drop, never block the reader
                pass

    def total_steps(self) -> int:
        return self.progress.total_steps

    # ── log ingestion ──────────────────────────────────────────
    def add_log(self, raw: str) -> None:
        raw = raw.rstrip("\n")
        if not raw.strip():
            return
        m = RE_LEVEL.search(raw)
        level = (m.group(1) if m else "INFO").upper()
        if level == "WARNING":
            level = "WARN"
        if level == "CRITICAL":
            level = "ERROR"
        line = LogLine(ts=_now_iso(), level=level, text=raw)
        self.logs.append(line)
        self._parse_progress(raw)
        self._publish({"type": "log", "data": line.model_dump()})

    def _parse_progress(self, raw: str) -> None:
        p = self.progress

        m = RE_PROGRESS_JSON.search(raw)
        if m:  # structured hook mode（唯一正式通道）
            try:
                payload = json.loads(m.group(1))
                p.step = int(payload.get("step", p.step))
                p.sim_time = float(payload.get("t", p.sim_time))
                p.total_steps = int(payload.get("total", p.total_steps))
                for k in ("rho", "vmax", "tmax", "mlups", "du", "dT", "eta_s"):
                    if k in payload:
                        setattr(p, k, float(payload[k]))
                if "steady" in payload:
                    p.steady = bool(payload["steady"])
                if p.step > 0:
                    self._set_phase(p, "求解中")
                self.progress_mode = "hook"
                self._finalise_progress()
                return
            except Exception:
                pass

        # ── legacy 兜底：只有真的靠正则取到了东西才算「回落」，否则不打告警
        # （普通日志行不该把 run 标记成 legacy 模式）
        before = (
            p.step, p.mlups, p.vmax, p.tmax, p.rho, p.sim_time, p.compile_s, p.step_ms,
        )
        m = RE_MLUPS.search(raw)
        if m:
            p.mlups = float(m.group(1))
        m = RE_JIT.search(raw)
        if m:
            p.compile_s = float(m.group(1))
        if RE_PHASE_INIT.search(raw):
            self._set_phase(p, "初始化求解器")
        elif RE_PHASE_COMPILE.search(raw):
            self._set_phase(p, "Taichi JIT 编译中（首步较慢）")
        elif p.step > 0:
            self._set_phase(p, "求解中")
        m = RE_EXEC.search(raw)
        if m:
            p.step_ms = float(m.group(1)) * 1000.0
        m = RE_STEP.search(raw)
        if m:
            p.step = int(m.group(1))
        m = RE_TIME.search(raw)
        if m:
            try:
                p.sim_time = float(m.group(1))
            except ValueError:
                pass
        m = RE_VMAX.search(raw)
        if m:
            try:
                p.vmax = float(m.group(1))
            except ValueError:
                pass
        m = RE_TMAX.search(raw)
        if m:
            try:
                p.tmax = float(m.group(1))
            except ValueError:
                pass
        if RE_RHO.search(raw):
            m2 = re.search(r"ρ\s*[:=]\s*([-\d.eE+]+)", raw) or re.search(
                r"rho\s*[:=]\s*([-\d.eE+]+)", raw, re.IGNORECASE
            )
            if m2:
                try:
                    p.rho = float(m2.group(1))
                except ValueError:
                    pass

        self._finalise_progress()
        after = (
            p.step, p.mlups, p.vmax, p.tmax, p.rho, p.sim_time, p.compile_s, p.step_ms,
        )
        if after != before:
            self._note_legacy_progress()

    def _note_legacy_progress(self) -> None:
        """正则兜底命中 —— 每个 run 只报一次，并给出迁移 deadline。

        结构化钩子（``__LBM_PROGRESS__``）才是正式通道；正则能吃进任何含
        "step" 的数字行，今天没炸只是因为日志措辞凑巧受控。这里把「正在用
        兜底」这件事显式写进 run 日志，别让迁移变成没人记得的债。
        """
        if self.progress_mode == "legacy":
            return
        self.progress_mode = "legacy"
        line = LogLine(
            ts=_now_iso(),
            level="WARN",
            text=(
                f"求解器未输出 {PROGRESS_HOOK} 结构化进度，已回落到正则解析（legacy）。"
                f"请在 {LEGACY_PROGRESS_DEADLINE.isoformat()} 前完成迁移，届时该兜底会被移除。"
            ),
        )
        self.logs.append(line)
        self._publish({"type": "log", "data": line.model_dump()})

    @staticmethod
    def _set_phase(p: RunProgress, phase: str) -> None:
        """Set the solver phase; record the switch time for live elapsed display."""
        if p.phase != phase:
            p.phase = phase
            p.phase_since = time.time()

    def _finalise_progress(self) -> None:
        p = self.progress
        if p.total_steps > 0:
            p.percent = min(100.0, max(0.0, 100.0 * p.step / p.total_steps))
        # eta_s 由 solver 进度钩子提供（步进速率 EMA 外推）。此处不再有
        # fallback：旧实现拿「Execution time:..s, Total:..s」的 Total 当
        # 每步毫秒数，算出的 ETA 偏差百倍且每行日志都覆盖 solver 的正确值。
        _sanitise_progress(p)
        self._publish({"type": "progress", "data": p.model_dump()})

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "case_id": self.case_id,
            "status": self.status.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "config_path": self.config_path,
            "output_dir": self.output_dir,
            "exit_code": self.exit_code,
            "kind": str(self.request.get("kind", "simulation")),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "run": self.summary(),
            "progress": self.progress.model_dump(),
            "logs": [l.model_dump() for l in list(self.logs)[-400:]],
        }


# ────────────────────────────────────────────────────────────────
# Manager
# ────────────────────────────────────────────────────────────────
class RunManager:
    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self._readers: dict[str, asyncio.Task] = {}
        self._load_persisted()

    # ── persistence：运行记录落盘，重启后仍可扫描 ──────────────
    @staticmethod
    def _persist(run: Run, force: bool = False) -> None:
        """落盘一次运行记录。

        节流：非终态事件之间至少隔 2s 才重写一次。每条日志都重写会把
        ~100KB（含 200 行日志）反复写盘；而两次进度事件之间丢一次落盘的
        代价只是「最多丢 2 秒的进度」，重启后由日志重建即可。终态
        （finished/failed/killed）与首次创建一律 force 落盘。
        """
        now = time.time()
        terminal = run.status in (
            RunStatus.finished,
            RunStatus.failed,
            RunStatus.killed,
        )
        if not force and not terminal and now - getattr(run, "_last_persist", 0.0) < 2.0:
            return
        run._last_persist = now  # type: ignore[attr-defined]
        try:
            settings.RUNS_DIR.mkdir(parents=True, exist_ok=True)
            data = {
                "run": run.summary(),
                "request": run.request,
                "progress": run.progress.model_dump(),
                "logs": [l.model_dump() for l in list(run.logs)[-200:]],
            }
            (settings.RUNS_DIR / f"{run.run_id}.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            log.warning("failed to persist run %s", run.run_id, exc_info=True)

    def _load_persisted(self) -> None:
        if not settings.RUNS_DIR.exists():
            return
        for f in sorted(settings.RUNS_DIR.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rid = str(data.get("run", {}).get("run_id", ""))
            if not rid or rid in self.runs:
                continue
            try:
                self.runs[rid] = self._run_from_record(data)
            except Exception:
                log.warning("skipping malformed run record %s", f.name, exc_info=True)

    @staticmethod
    def _run_from_record(data: dict[str, Any]) -> Run:
        summary = data["run"]
        status = summary.get("status", "finished")
        progress = data.get("progress", {})
        message = progress.get("message")
        if status in ("running", "starting"):
            # 服务器重启意味着子进程已随宿主消亡
            status = "failed"
            progress["status"] = "failed"
            message = "服务器重启，运行中断（结果文件已保留）"
        # 迁移自愈：持久化的是旧机器的绝对路径，换机后按当前工作区找回
        config_path = str(summary.get("config_path", "") or "")
        if not config_path or not Path(config_path).exists():
            meta = case_store.get_meta(str(summary.get("case_id", "")))
            config_path = str(case_store.resolve_config_path(meta) if meta
                              else case_store.case_dir(str(summary.get("case_id", ""))) / "config.yaml")
        output_dir = summary.get("output_dir")
        if not output_dir or not Path(str(output_dir)).exists():
            output_dir = str(Path(config_path).parent)
        run = Run(
            run_id=summary["run_id"],
            case_id=summary["case_id"],
            config_path=config_path,
            request=data.get("request") or {},
            status=RunStatus(status),
            started_at=summary.get("started_at"),
            finished_at=summary.get("finished_at"),
            exit_code=summary.get("exit_code"),
            output_dir=output_dir,
            progress=RunProgress(**{**progress, "message": message}),
        )
        # 旧记录可能把 NaN/Inf 落过盘（json 允许这两个字面量）：读回来立刻清理，
        # 否则这台服务器的每次 GET /runs 都会 500。
        _sanitise_progress(run.progress)
        for l in data.get("logs", []):
            try:
                run.logs.append(LogLine(**l))
            except Exception:
                continue
        return run

    # ── command construction ───────────────────────────────────
    def _build_cmd(self, run: Run) -> list[str]:
        """求解器子进程 argv。旗标契约由 test_run_lifecycle 钉住。

        契约真值是 ``src/cli.py`` 的 click 选项：``--solver/-S lbm|slbm``、
        ``--arch cpu|gpu|vulkan|cuda``、``--verify``、``--restart``、
        ``--export-aot``。**没有 ``--slbm`` 这个选项**——旧实现直接拼
        ``--slbm``，带 ``slbm: true`` 的请求让子进程以 click
        "no such option" 秒退，用户看到一次无解释的失败（P1-19）。
        """
        req = run.request
        if settings.SOLVER_LAUNCH_MODE == "console":
            cmd = ["lbm"]
        else:
            cmd = [sys.executable, "-m", "cli"]
        cmd += ["-c", run.config_path, "-v", str(int(req.get("verbose", 1)))]
        if req.get("slbm"):
            cmd += ["--solver", "slbm"]
        if req.get("mode") == "verify":
            cmd += ["--verify"]
        if req.get("restart"):
            cmd += ["--restart", str(req["restart"])]
        if req.get("kind") == "aot":
            # AOT 导出模式：构建变体（2 编译步）→ export_aot 到工件目录 → 退出。
            # 工件落在算例目录下（config_path = workspace/cases/<id>/config.yaml）。
            # arch 经 CLI 运行时覆盖（工件是平台相关的，config 不改）。
            cmd += ["--export-aot", str(Path(run.config_path).parent / "aot")]
            if req.get("arch"):
                cmd += ["--arch", str(req["arch"])]
        cmd += settings.SOLVER_EXTRA_ARGS
        return cmd

    # ── lifecycle ──────────────────────────────────────────────
    def create(self, case_id: str, config_path: str, request: dict[str, Any]) -> Run:
        run_id = uuid.uuid4().hex[:12]
        total_steps = int(request.get("total_steps") or 0)
        # Pass progress explicitly: Run.progress uses RunProgress as a
        # default_factory, which cannot know run_id at construction time.
        run = Run(
            run_id=run_id,
            case_id=case_id,
            config_path=config_path,
            request=request,
            output_dir=str(Path(config_path).parent),
            progress=RunProgress(
                run_id=run_id,
                status=RunStatus.idle,
                total_steps=total_steps,
                end_time=float(request.get("end_time") or 0.0),
            ),
        )
        self.runs[run_id] = run
        _sanitise_progress(run.progress)
        self._persist(run, force=True)
        return run

    async def stop_case_runs(self, case_id: str) -> int:
        """终止同一算例的全部活动运行（防双开：600 万格级算例双实例内存
        叠加会在 VTK 导出峰值时把进程压崩）。"""
        n = 0
        for run in list(self.runs.values()):
            if run.case_id == case_id and run.status in (RunStatus.running, RunStatus.starting):
                try:
                    if await self.stop(run.run_id):
                        n += 1
                except Exception:
                    log.warning("failed to stop run %s", run.run_id, exc_info=True)
        return n

    async def start(self, run: Run) -> Run:
        if run.status in (RunStatus.running, RunStatus.starting):
            return run
        # 同算例已有活动运行：先停旧的再启动（单实例语义）
        await self.stop_case_runs(run.case_id)
        cmd = self._build_cmd(run)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(settings.SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUNBUFFERED"] = "1"

        run.status = RunStatus.starting
        run.started_at = _now_iso()
        run.progress.status = RunStatus.starting
        run.add_log(f"[console] $ {' '.join(cmd)}")
        run.add_log(f"[console] cwd={settings.REPO_ROOT}")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(settings.REPO_ROOT),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as exc:
            # 启动失败（FileNotFoundError：lbm 未装 / 启动模式配错；其他
            # OSError：权限、路径过长…）不建泵、直接置 failed 返回。旧实现
            # 只捕 FileNotFoundError，PermissionError 之类会冒成 500；
            # 且 routers/runs.py 旧代码在 await start() 后无条件写
            # status="running"——算例列表永久显示「运行中」，监控页永远
            # 转圈，没有任何路径能纠正（P1-13，前端表现为死寂）。
            run.status = RunStatus.failed
            run.progress.status = RunStatus.failed
            run.add_log(f"[console] ERROR failed to launch solver: {exc}")
            self._persist(run)
            return run

        run.proc = proc
        run.status = RunStatus.running
        run.progress.status = RunStatus.running
        self._persist(run)
        self._readers[run.run_id] = asyncio.create_task(self._pump(run))
        return run

    async def _pump(self, run: Run) -> None:
        assert run.proc is not None and run.proc.stdout is not None
        try:
            async for raw in run.proc.stdout:
                run.add_log(raw.decode("utf-8", errors="replace"))
        except Exception as exc:  # pragma: no cover
            run.add_log(f"[console] ERROR log pump failed: {exc}")
        finally:
            code = await run.proc.wait()
            run.exit_code = code
            run.finished_at = _now_iso()
            run.status = RunStatus.finished if code == 0 else RunStatus.failed
            # add_log 之后设置完成态：add_log 会经 _parse_progress 用
            # step/total 重算 percent，先设 100 会被覆盖回 <100（真实事故）
            run.add_log(f"[console] process exited with code {code}")
            run.progress.status = run.status
            run.progress.message = f"exit code {code}"
            if run.status == RunStatus.finished:
                run.progress.percent = 100.0
                # step 保持真实值：稳态提前收敛时 step < total 是诚实信息
                run.progress.eta_s = 0.0
            # keep the case index in sync so other pages see the real state.
            # AOT 导出是构建动作不是仿真运行：不把算例状态改成 finished/failed
            # （否则没跑过仿真的算例在列表里显示「已结束」，误导）。
            if run.request.get("kind") != "aot":
                try:
                    case_store.update_case(run.case_id, status=run.status)
                except Exception:  # pragma: no cover
                    log.warning("failed to update case status for %s", run.case_id, exc_info=True)
            run._publish({"type": "progress", "data": run.progress.model_dump()})
            run._publish({"type": "status", "data": run.summary()})
            self._persist(run)
            self._readers.pop(run.run_id, None)

    async def stop(self, run_id: str) -> bool:
        run = self.runs.get(run_id)
        if not run or run.proc is None:
            return False
        await _kill_tree(run.proc)
        try:
            await asyncio.wait_for(run.proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            run.proc.kill()
        run.status = RunStatus.killed
        run.progress.status = RunStatus.killed
        # P2-20：AOT 导出是构建动作不是仿真运行——停一次导出不该把算例
        # 标成「已杀死」（_pump 早有 kind != "aot" 守卫，stop 过去没有，
        # 没跑过仿真的算例会在列表里显示假状态，误导）。
        if run.request.get("kind") != "aot":
            try:
                case_store.update_case(run.case_id, status=RunStatus.killed)
            except Exception:  # pragma: no cover
                log.warning("failed to update case status for %s", run.case_id, exc_info=True)
        run._publish({"type": "status", "data": run.summary()})
        self._persist(run)
        return True

    # ── queries ────────────────────────────────────────────────
    def get(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    async def shutdown_kill_all(self) -> None:
        """后端退出时杀掉全部受管 solver 进程树——防孤儿继续烧 CPU/内存。"""
        for run in list(self.runs.values()):
            if run.proc is None or run.status not in (RunStatus.running, RunStatus.starting):
                continue
            await _kill_tree(run.proc)
            run.status = RunStatus.killed
            self._persist(run)

    def list(self) -> list[dict[str, Any]]:
        return [r.summary() for r in reversed(list(self.runs.values()))]

    def list_page(self, limit: int = 200, offset: int = 0) -> list[Run]:
        """按 started_at（新→旧）排序切片后的 Run 对象（P2-15 真分页）。

        旧路线是 ``list()`` 全量构造摘要（含 pydantic 校验）再切片：
        limit=10 也要付 10 万条摘要的钱。这里只碰 Run 对象本身，
        摘要由调用方对被选中的少数条目构造。``started_at`` 缺失
        （手工构造/异常记录）按空串排到最后，不炸排序。
        """
        ordered = sorted(self.runs.values(), key=lambda r: r.started_at or "", reverse=True)
        lo = max(0, offset)
        hi = lo + max(1, min(limit, 1000))
        return ordered[lo:hi]

    def latest_for_case(self, case_id: str) -> Run | None:
        for r in reversed(list(self.runs.values())):
            if r.case_id == case_id:
                return r
        return None

    async def stream(self, run_id: str) -> AsyncIterator[dict[str, Any]]:
        run = self.runs.get(run_id)
        if run is None:
            return
        q = run.subscribe()
        try:
            # Replay history first so a page refresh is not a blank screen.
            yield {"type": "snapshot", "data": run.snapshot()}
            if run.status in (RunStatus.finished, RunStatus.failed, RunStatus.killed):
                # 终态 run 不会再有发布：快照发完就收流。旧实现让 generator
                # 永远卡在 await q.get()，每次刷新已结束的 run 都吊住一个任务。
                return
            while True:
                payload = await q.get()
                yield payload
        finally:
            run.unsubscribe(q)


run_manager = RunManager()
