"""FastAPI application factory for the LBM Console backend.

Run (dev):    python -m server.main            (from frontend/)
              uvicorn server.main:app --reload --port 8000
Run (prod):   uvicorn server.main:app --port 8000  → serves web/dist as well

The app deliberately never imports Taichi. The solver runs as a child
process (services/run_manager) and its log stream is parsed for progress.
"""
from __future__ import annotations

import contextlib
import logging
import tempfile
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import settings
from .routers import cases, docs, fields, geometry, runs, system
from .services import bridge
from .services.bridge import BuildError
from .services.case_store import CaseDataError
from .services.geometry import GeometryTooLargeError
from .services.run_manager import RunStatus, run_manager

log = logging.getLogger("lbm_console")

API = settings.API_PREFIX

# ── 日志 handler：不依赖启动方式（可观测性整改，2026-10-24）─────────
# 文档推荐的 `uvicorn server.main:app` 路径下，``basicConfig`` 从未执行
# （它只存在于 ``python -m server.main`` 的 main() 里），lbm_console 的
# INFO 级运维日志（拒绝的请求、case 状态回写失败…）被 root 的 lastResort
# handler（仅 WARNING）全部丢弃。这里在模块加载时幂等挂一个
# StreamHandler；propagate=False 防 root 也配了 handler 时双打。
if not log.handlers:
    _console_handler = logging.StreamHandler()
    _console_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-5s %(name)s: %(message)s")
    )
    log.addHandler(_console_handler)
    log.setLevel(logging.INFO)
    log.propagate = False


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    yield
    # 后端退出（含被重启）时杀掉全部受管 solver 进程树——否则子进程
    # 成孤儿继续烧 CPU/内存，且监控永远停在最后一个状态（真实事故）
    await run_manager.shutdown_kill_all()


app = FastAPI(
    title="LBM Console",
    # 版本唯一真值 = web/package.json（settings.APP_VERSION）。此前这里写死
    # "0.1.0"，与前端 0.8.0-beta.1 对不上 —— 三处版本号两个值是验收事故预备役。
    version=settings.APP_VERSION,
    docs_url=f"{API}/openapi",
    lifespan=_lifespan,
)


# ── 领域错误 → 4xx（鲁棒性契约：畸形输入不得变成 500）────────────
# 消息形状与前端 lib/api.ts 的结构化错误约定一致：detail.message 单独成句，
# detail.errors 只在有多条独立原因时给出（否则同一段文字会出现两遍）。
@app.exception_handler(BuildError)
@app.exception_handler(CaseDataError)
@app.exception_handler(GeometryTooLargeError)
async def _domain_error_handler(_: Request, exc: Exception) -> JSONResponse:
    log.warning("rejected request: %s: %s", type(exc).__name__, exc)
    return JSONResponse(status_code=422, content={"detail": {"message": str(exc)}})


@app.exception_handler(RequestValidationError)
async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """pydantic 的 422 默认把 detail 打成对象数组，前端只会 JSON.stringify 一坨。

    统一折叠成 {message, errors[]} —— 与导入对话框已有的结构化错误同形。
    """
    errors = []
    for item in exc.errors():
        loc = ".".join(str(p) for p in item.get("loc", ())[1:]) or "body"
        errors.append(f"{loc}: {item.get('msg')}")
    return JSONResponse(
        status_code=422,
        content={"detail": {"message": "请求参数不符合约束", "errors": errors}},
    )


# 切片 base64 / 叠加层 JSON 等大响应压缩传输（叠加层折线 JSON 压缩率 ~70%）
app.add_middleware(GZipMiddleware, minimum_size=1024)

app.add_middleware(
    CORSMiddleware,
    # 来源白名单改由 settings 承载（可用 LBM_CONSOLE_CORS_ORIGINS 覆盖），
    # 不再硬编码在应用装配代码里。
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 跨站写请求守卫 ────────────────────────────────────────────────
# CORS 放行 5173 只约束"浏览器是否让页面读到响应"，约束不了"恶意网页能否
# 替用户发请求"（DNS rebinding / CSRF）—— 后者必须由服务端自己判。
# 规则：带 Origin 头的写请求，来源必须与 Host 同源或在显式白名单里。
# 无 Origin 头的调用（curl / 本机脚本）不受影响。
@app.middleware("http")
async def _same_origin_write_guard(request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith(API):
        origin = request.headers.get("origin")
        if origin:
            host = request.headers.get("host", "")
            ok = origin in settings.CSRF_ALLOWED_ORIGINS or _origin_matches_host(origin, host)
            if not ok:
                log.warning("rejected cross-site %s %s (origin=%s host=%s)", request.method, request.url.path, origin, host)
                return JSONResponse(
                    status_code=403,
                    content={"detail": {"message": "跨站写请求被拒绝（同源校验未通过）"}},
                )
    return await call_next(request)


# ── 请求日志 / 耗时（可观测性整改，2026-10-24）─────────────────────
# 旧实现没有任何请求日志：排查「用户点了按钮后端收到什么」只能靠翻进程外
# 证据。只记 method/path/status/耗时——**不打 body**：请求体可能是 YAML /
# STL 字节，进日志既是噪声也是泄露面。5xx 用 ERROR 级，正常请求 INFO。
@app.middleware("http")
async def _request_log(request: Request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        level = log.error if status >= 500 else log.info
        level("%s %s -> %s (%.1f ms)", request.method, request.url.path, status, elapsed_ms)


def _origin_matches_host(origin: str, host: str) -> bool:
    """origin 的 scheme://host[:port] 与 Host 头一致即同源。"""
    try:
        from urllib.parse import urlsplit

        parts = urlsplit(origin)
        if not parts.scheme or not parts.netloc:
            return False
        return parts.netloc == host
    except ValueError:
        return False

app.include_router(cases.router, prefix=API)
app.include_router(runs.router, prefix=API)
app.include_router(geometry.router, prefix=API)
app.include_router(fields.router, prefix=API)
app.include_router(docs.router, prefix=API)
app.include_router(system.router, prefix=API)


def _workspace_writable() -> bool:
    """工作区可写探测：健康检查该说的第二件事（原 health 只探 solver）。"""
    try:
        with tempfile.NamedTemporaryFile(dir=settings.WORKSPACE_DIR, prefix=".health_", delete=True):
            pass
        return True
    except OSError:
        return False


@app.get(f"{API}/health")
def health():
    """Liveness + solver availability + workspace/runs 摘要。

    加深（可观测性整改，2026-10-24）：旧实现只回答 ``solver_health()``——
    工作区不可写（磁盘满/权限）时 UI 状态栏照样亮绿灯，而创建算例早就
    在 500。``ok`` 保持「进程活着」的语义（前端据此判后端在不在），
    工作区与 run_manager 状态以字段暴露，供运维与状态栏警告使用。
    """
    active = sum(
        1 for r in run_manager.runs.values()
        if r.status in (RunStatus.running, RunStatus.starting)
    )
    return {
        "ok": True,
        "solver": bridge.solver_health(),
        "workspace": {"path": str(settings.WORKSPACE_DIR), "writable": _workspace_writable()},
        "runs": {"total": len(run_manager.runs), "active": active},
    }


# ── Static frontend (production: vite build output) ─────────────────
_dist = settings.REPO_ROOT / "frontend" / "web" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):  # SPA fallback — client-side router owns the URLs
        if full_path.startswith(API.strip("/")):
            # /api/* 未匹配必须 404：答 200 + {"detail":"not found"} 会让前端
            # 的 res.ok 判定失效，路径写错与「真的没有数据」在 UI 上不可区分。
            raise HTTPException(
                404,
                {"message": f"API 路径不存在：/{full_path}", "errors": [f"no API route /{full_path}"]},
            )
        return FileResponse(_dist / "index.html")


def main() -> None:
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
    )
    log.info("Repo root: %s", settings.REPO_ROOT)
    log.info("Workspace: %s", settings.WORKSPACE_DIR)
    uvicorn.run("server.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
