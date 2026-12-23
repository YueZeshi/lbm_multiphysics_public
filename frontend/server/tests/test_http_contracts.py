"""HTTP 契约补位测试（2026-10-24 整改驱动）。

覆盖此前零测试的区域：CSRF 同源写守卫、docs 路由（含 i18n 变体）、
system 路由基本契约、AOT arch 校验、P1-13 启动失败 422、P1-14 多余
case_id 容忍、P1-15 status 端点已删、STL 流式超限、health 加深、
损坏帧不泄露（P1-17）、patch_config 回显一致性（P2-21）。
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from server import settings

API = "/api"


@pytest.fixture
def client():
    pytest.importorskip("httpx", reason="TestClient needs httpx (not in the console dep group)")
    from fastapi.testclient import TestClient
    from server.main import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(autouse=True)
def _isolated_runs():
    from server.services.run_manager import run_manager as rm

    before = set(rm.runs)
    yield
    for rid in list(rm.runs):
        if rid not in before:
            rm.runs.pop(rid, None)
            rm._readers.pop(rid, None)


@pytest.fixture
def _restore_workspace():
    """switch_workspace 会改写全局 WORKSPACE_DIR——测完还原。"""
    before = str(settings.WORKSPACE_DIR)
    yield
    settings.set_workspace(before)


def _new_case(client, **overrides) -> str:
    payload = {"name": "contract", "dim": 2, "nx": 8, "ny": 6, "nz": 1, "dx": 1e-3,
               "dt": 1e-3, "steps": 4, "viscosity": 1e-5}
    payload.update(overrides)
    r = client.post(f"{API}/cases", json=payload)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _fake_running_start(run):
    from server.schemas import RunStatus

    async def _start(r):
        r.status = RunStatus.running
        r.progress.status = RunStatus.running
        return r

    return _start


# ── CSRF 同源写守卫 ────────────────────────────────────────────────
def test_cross_site_write_is_403(client):
    r = client.post(f"{API}/cases/validate", json={"config": {}},
                    headers={"Origin": "http://evil.example"})
    assert r.status_code == 403, r.text[:200]
    detail = r.json()["detail"]
    assert detail["message"], r.text[:200]


def test_same_origin_write_passes(client):
    r = client.post(f"{API}/cases/validate", json={"config": {}},
                    headers={"Origin": "http://testserver"})
    assert r.status_code == 200, r.text[:200]


def test_write_without_origin_is_allowed(client):
    """curl / 本机脚本无 Origin 头——不受同源守卫影响。"""
    r = client.post(f"{API}/cases/validate", json={"config": {}})
    assert r.status_code == 200, r.text[:200]


# ── P1-13 / P1-14 / P1-15：runs 端点契约 ──────────────────────────
def test_start_run_solver_failure_returns_422_and_marks_case_failed(client):
    """P1-13：start() 早退（FileNotFoundError）→ 422 + case=failed，不是 running。"""
    cid = _new_case(client)
    from server.schemas import RunStatus
    from server.services.run_manager import run_manager as rm

    async def _fail(run):
        run.status = RunStatus.failed
        run.add_log("[console] ERROR failed to launch solver: [WinError 2] 找不到文件")
        return run

    with patch.object(rm, "start", _fail):
        r = client.post(f"{API}/runs/{cid}", json={})
    assert r.status_code == 422, r.text[:200]
    detail = r.json()["detail"]
    assert "启动失败" in detail["message"], detail
    assert any("failed to launch solver" in e for e in detail["errors"]), detail
    # 算例状态必须是 failed——旧实现无条件写 running，列表页永久转圈
    case = client.get(f"{API}/cases/{cid}").json()
    assert case["status"] == "failed"


def test_start_run_tolerates_legacy_body_case_id(client):
    """P1-14：RunRequest.case_id 删除后，旧前端（api.ts 仍传 body case_id）
    的请求体不得被 422——pydantic 默认忽略多余字段。"""
    cid = _new_case(client)
    from server.services.run_manager import run_manager as rm

    with patch.object(rm, "start", _fake_running_start(None)):
        r = client.post(f"{API}/runs/{cid}",
                        json={"case_id": "ignored-but-tolerated", "mode": "production"})
    assert r.status_code == 201, r.text[:200]
    assert r.json()["case_id"] == cid  # 路径参数才是真值


def test_status_endpoint_removed(client):
    """P1-15：任意状态注入端点已删（全仓无调用点）——现在不得再被接受。

    405/404 都算「不存在」：dist 存在时 SPA catch-all 只收 GET，未匹配的
    POST 落到 405；无论如何都不是 2xx（不得创建假成功）。
    """
    cid = _new_case(client)
    r = client.post(f"{API}/cases/{cid}/status", params={"status": "running"})
    assert r.status_code in (404, 405), r.text[:200]
    case = client.get(f"{API}/cases/{cid}").json()
    assert case["status"] == "idle", "端点已删：状态不得被注入"


# ── P2-19：AOT arch 校验 ──────────────────────────────────────────
def test_export_aot_rejects_unknown_arch(client):
    """arch 直达 argv 的时代结束：白名单外值 422，不进去子进程。"""
    cid = _new_case(client)
    r = client.post(f"{API}/runs/{cid}/aot", json={"arch": "tpu"})
    assert r.status_code == 422, r.text[:200]
    assert r.json()["detail"]["message"]


def test_export_aot_accepts_cli_whitelisted_arch(client):
    """白名单与 src/cli.py 的 --arch Choice 对齐：cpu/gpu/vulkan/cuda。"""
    cid = _new_case(client)
    from server.services.run_manager import run_manager as rm

    with patch.object(rm, "start", _fake_running_start(None)):
        r = client.post(f"{API}/runs/{cid}/aot", json={"arch": "cuda"})
    assert r.status_code == 201, r.text[:200]
    assert r.json()["kind"] == "aot"


# ── docs 路由 ──────────────────────────────────────────────────────
def test_docs_tree(client):
    r = client.get(f"{API}/docs/tree")
    assert r.status_code == 200
    tree = r.json()
    assert isinstance(tree, list) and tree


def test_docs_page_contract(client):
    r = client.get(f"{API}/docs/page/config/basic")
    assert r.status_code == 200, r.text[:200]
    body = r.json()
    assert body["id"] == "config/basic"
    assert body["markdown"] and body["toc"] is not None


def test_docs_page_i18n_variants(client):
    """X-Console-Lang 驱动 requested_lang；未知语言回落默认 zh。"""
    r_en = client.get(f"{API}/docs/page/config/basic", headers={"X-Console-Lang": "en"})
    assert r_en.json()["requested_lang"] == "en"
    r_bad = client.get(f"{API}/docs/page/config/basic", headers={"X-Console-Lang": "xx"})
    assert r_bad.json()["requested_lang"] == "zh"
    r_none = client.get(f"{API}/docs/page/config/basic")
    assert r_none.json()["requested_lang"] == "zh"


def test_docs_page_missing_is_404_with_message(client):
    r = client.get(f"{API}/docs/page/no/such/doc")
    assert r.status_code == 404
    assert r.json()["detail"]["message"]


def test_docs_search_and_empty_query(client):
    r = client.get(f"{API}/docs/search", params={"q": "配置"})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "配置"
    assert isinstance(body["results"], list) and body["results"]
    assert all({"id", "title", "snippet"} <= set(item) for item in body["results"])
    r2 = client.get(f"{API}/docs/search", params={"q": ""})
    assert r2.status_code == 200 and r2.json()["results"] == []


def test_docs_search_uses_ttl_cache(client):
    """P2-18：同一 query 在 TTL 内只扫一遍全库（key=规范化 query）。"""
    from server.services import doc_index

    calls: list[str] = []
    orig = doc_index._search_uncached

    def counting(q, lang, limit):
        calls.append(q)
        return orig(q, lang, limit)

    doc_index._search_uncached = counting
    try:
        probe = "zzz-unique-probe-42"
        doc_index.search(probe)
        doc_index.search(probe)
        assert len(calls) == 1, f"第二次应命中缓存，实际扫了 {len(calls)} 遍"
    finally:
        doc_index._search_uncached = orig


def test_docs_page_ids_and_section_map(client):
    ids = client.get(f"{API}/docs/page-ids").json()
    assert isinstance(ids, list) and "config/basic" in ids
    m = client.get(f"{API}/docs/section-map").json()
    assert m["basic"] == "config/basic"


# ── system 路由 ────────────────────────────────────────────────────
def test_system_browse_roots_and_subdir(client, tmp_path):
    roots = client.get(f"{API}/system/workspaces/browse")
    assert roots.status_code == 200
    assert isinstance(roots.json()["dirs"], list)
    (tmp_path / "sub").mkdir()
    r = client.get(f"{API}/system/workspaces/browse", params={"path": str(tmp_path)})
    assert r.status_code == 200
    assert any(d["name"] == "sub" for d in r.json()["dirs"])


def test_system_browse_missing_path_is_404(client):
    r = client.get(f"{API}/system/workspaces/browse", params={"path": "/no/such/dir/zz"})
    assert r.status_code == 404
    assert r.json()["detail"]["message"]


def test_system_info_honest_probe(client):
    r = client.get(f"{API}/system/info")
    assert r.status_code == 200
    body = r.json()
    assert "host" in body and "cpu" in body
    assert isinstance(body["gpus"], list)
    assert body["accelerator"] == bool(body["gpus"])  # 不许虚构 GPU
    assert body["gpu_count"] == len(body["gpus"])


def test_system_workspace_switch_remove_contract(client, tmp_path, _restore_workspace):
    ws = tmp_path / "ws_probe"
    assert client.post(f"{API}/system/workspaces/add", json={"path": str(ws)}).status_code == 200
    r = client.post(f"{API}/system/workspaces/switch", json={"path": str(ws)})
    assert r.status_code == 200
    assert any(w["active"] for w in r.json()["workspaces"])
    # 活动工作区不可移除
    r3 = client.post(f"{API}/system/workspaces/remove", json={"path": str(ws)})
    assert r3.status_code == 400
    # 非活动工作区可移除
    other = tmp_path / "ws_other"
    client.post(f"{API}/system/workspaces/add", json={"path": str(other)})
    r4 = client.post(f"{API}/system/workspaces/remove", json={"path": str(other)})
    assert r4.status_code == 200
    assert all(not w["path"].endswith("ws_other") for w in r4.json()["workspaces"])


# ── P1-18：STL 流式超限 ───────────────────────────────────────────
def test_stl_upload_oversize_rejected_before_writing(client):
    """Content-Length 超限即拒，且不落盘（旧实现全读后才查 50MB）。"""
    blob = b"solid " + b"x" * (60 * 1024 * 1024)
    r = client.post(f"{API}/geometry/stl",
                    files={"file": ("big.stl", blob, "application/octet-stream")})
    assert r.status_code == 413, r.text[:200]
    assert "50" in r.json()["detail"]["message"]
    assert not list(settings.STL_DIR.glob("big-*")), "超限文件不得落盘"


# ── P1-17：损坏帧不泄露内部细节 ───────────────────────────────────
def test_resolve_frame_corrupt_is_422_without_internals(client, monkeypatch):
    """P1-17 直接钉住 except 分支：load_frame 抛异常时回 422 且不泄露。

    vtk 对彻底损坏的文件返回空 frame 而不抛，所以这条单测打补丁逼出
    「读帧中途炸」的形状——旧行为是把 ``failed to read {path}: {exc}``
    （绝对路径 + 异常原文）原样回给客户端。
    """
    from server.services import vtk_reader

    cid = _new_case(client)
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    rel = ((cfg.get("outputControl") or {}).get("vtk") or {}).get("path") or "output"
    out = settings.CASES_DIR / cid / str(rel)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cid}_10.vts").write_bytes(b"x")

    def _boom(path):
        raise ValueError(f"truncated XML at {path}")

    monkeypatch.setattr(vtk_reader, "load_frame", _boom)
    r = client.get(f"{API}/fields/{cid}/slice", params={"field": "rho"})
    assert r.status_code == 422, r.text[:200]
    text = r.text
    assert "损坏" in text
    assert str(out) not in text, "绝对路径不得回传客户端"
    assert "truncated XML" not in text, "异常原文不得回传客户端"


def test_corrupt_frame_is_not_500_and_leaks_nothing(client):
    """同一契约的 HTTP 层版本：vtk 对坏文件返回空 frame（不抛），走到
    「场不存在」404——同样不得泄露路径与内部细节，更不得 500。"""
    cid = _new_case(client)
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    rel = ((cfg.get("outputControl") or {}).get("vtk") or {}).get("path") or "output"
    out = settings.CASES_DIR / cid / str(rel)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cid}_10.vts").write_bytes(b"not a real vtk file at all")
    r = client.get(f"{API}/fields/{cid}/slice", params={"field": "rho"})
    assert r.status_code in (404, 422), r.text[:200]
    assert str(out) not in r.text


# ── P2-21：patch_config 回显一致性 ────────────────────────────────
def test_patch_config_echo_matches_disk_readback(client):
    cid = _new_case(client)
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    cfg["basic"]["name"] = "echo-probe"
    r = client.patch(f"{API}/cases/{cid}/config", json={"config": cfg})
    assert r.status_code == 200
    echoed = r.json()["yaml"]
    # 回显必须与「落盘后读回」同内容（get_yaml 走读回路径）；旧实现回显
    # 客户端输入重 dump，write_case 一旦重排/补默认值就与磁盘不一致。
    on_disk = client.get(f"{API}/cases/{cid}/yaml").text
    assert echoed == on_disk
    assert "echo-probe" in on_disk


# ── 可观测性：health 加深 ─────────────────────────────────────────
def test_health_is_deep(client):
    r = client.get(f"{API}/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["workspace"]["writable"] is True
    assert body["runs"]["total"] >= 0
    assert body["runs"]["active"] >= 0
