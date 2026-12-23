"""Console API 鲁棒性门 —— 畸形输入不得变成 500，越界路径不得读出去。

这套门来自 2026-09-30 的一轮黑盒探测（162 个畸形请求），当时打出 16 条 5xx
与 3 条「看着正常其实是错的」：

* ``basic: null`` / ``dimension: "abc"`` / ``DT: notanumber`` → 500
  （case_store 裸 ``int()``/``float()``/``.get()``）；
* index.json 顶层是列表时 ``/cases`` 与 ``/system/workspaces`` 全崩；
* 400 层嵌套的 YAML 把 ``/cases/parse`` 打成 RecursionError → 500；
* ``POST /geometry/zone?filename=C:\\...\\x.stl`` **返回 201** 并把那个文件
  的包围盒算了回来 —— 任意文件读取原语；
* ``workspaces/add {"path": "relative/path"}`` 在**仓库根**建了目录
  （``Path(...).resolve()`` 让「必须绝对」的守卫永不触发）；
* 生产默认 ``flow_format: legacy``（当时）已被求解器删除 ⇒ ``build_case`` 每次抛
  ValueError、被 bridge 吞掉、静默改走本地拼装器 —— 控制台于是接受了
  求解器跑不了的配置（护栏全丢，界面上一切正常）。2026-11 起 ``flow_format``
  整个键（``basic.flowFormat``）已删除：旧载荷带非空值由 bridge 响亮拒绝 422。

判据一律写成「状态码 + 消息里必须出现的词」，而不是只断言 <500：只断言
不崩的门，修复退化成 try/except-pass 时也照样绿。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from server import settings

API = "/api"


@pytest.fixture
def client():
    # httpx is deliberately not in the console dependency group: without this guard
    # the TestClient import reads as ERROR in every HTTP test (and a module-level one
    # kills collection of the whole tests/ dir), and that looks like a suite regression.
    pytest.importorskip("httpx", reason="TestClient needs httpx (not in the console dep group)")
    from fastapi.testclient import TestClient
    from server.main import app

    # raise_server_exceptions=False：让 5xx 以状态码回来，失败信息指得到是哪条请求
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(autouse=True)
def _isolated_run_manager():
    """状态泄漏修复（2026-10-24）：run_manager 是全局单例，本文件多个测试
    往里注入 ghost run（rm.create(...)）。旧结构是模块级共享 client + 无清理，
    注入的 run 一直留在 rm.runs 里——后续测试的 list_runs / stop_case_runs /
    latest_for_case 都看得见这些幽灵，测试间互相污染。

    现在每个测试前后快照一次 runs/_readers，只清理本测试新增的条目；
    client 同时改为 function scope，测试之间不再共享同一个客户端实例。
    """
    from server.services.run_manager import run_manager as rm

    before = set(rm.runs)
    yield
    for rid in list(rm.runs):
        if rid not in before:
            rm.runs.pop(rid, None)
            rm._readers.pop(rid, None)


def _new_case(client, **overrides) -> str:
    payload = {"name": "robust", "dim": 2, "nx": 8, "ny": 6, "nz": 1, "dx": 1e-3,
               "dt": 1e-3, "steps": 4, "viscosity": 1e-5}
    payload.update(overrides)
    r = client.post(f"{API}/cases", json=payload)
    assert r.status_code == 201, r.text
    return r.json()["id"]


# ────────────────────────────────────────────────────────────────
# 1. 畸形输入一律不得升到 5xx
# ────────────────────────────────────────────────────────────────
HOSTILE_PATCHES = [
    ({"config": {"basic": None}}, 200, None),          # 逃生舱：原样落盘，不崩
    ({"config": {"basic": "a string"}}, 200, None),
    ({"config": {"basic": {"dimension": "abc"}}}, 422, "dimension"),
    ({"config": {"basic": {"dimension": [1, 2]}}}, 422, "dimension"),
    ({"config": {"timeControl": {"DT": "abc", "endTime": 1}}}, 422, "DT"),
    ({"config": {"timeControl": {"DT": None}}}, 200, None),
    ({"config": {}}, 200, None),
]


@pytest.mark.parametrize("body,expected,needle", HOSTILE_PATCHES)
def test_patch_config_never_500(client, body, expected, needle):
    cid = _new_case(client)
    r = client.patch(f"{API}/cases/{cid}/config", json=body)
    assert r.status_code < 500, f"{body} → {r.status_code}: {r.text[:200]}"
    assert r.status_code == expected, r.text[:200]
    if needle:
        assert needle in r.text, r.text[:200]


HOSTILE_YAML = [
    "",
    "- 1\n- 2\n",
    "42\n",
    "{{{{",
    "!!python/object/apply:os.system ['echo hi']\n",
    "basic:\n  name: \x00abc\n",
    "basic:\n  dimension: not-an-int\n",
    "basic: 7\n",
    "timeControl:\n  DT: notanumber\n  endTime: also\n",
    "spaceControl:\n  DX: [1, 2]\n",
    "a: " + "[" * 200 + "]" * 200,
]


@pytest.mark.parametrize("text", HOSTILE_YAML)
def test_parse_never_500(client, text):
    """parse 是只读预览：要么 200 带 ok=false + 人类可读 errors，要么 422。"""
    r = client.post(f"{API}/cases/parse", json={"yaml": text})
    assert r.status_code < 500, f"parse 500 on {text[:40]!r}: {r.text[:200]}"
    if r.status_code == 200:
        body = r.json()
        assert body["ok"] is False or body["config"] is not None
        assert body["errors"], f"畸形 YAML 必须给出原因，不只是 ok=false：{text[:40]!r}"
    else:
        assert isinstance(r.json()["detail"], dict), r.text[:200]


@pytest.mark.parametrize("text", HOSTILE_YAML)
@pytest.mark.parametrize("skip", [False, True])
def test_import_never_500(client, text, skip):
    r = client.post(f"{API}/cases/import", json={"yaml": text, "skip_validation": skip})
    assert r.status_code < 500, f"import 500 on {text[:40]!r}: {r.text[:200]}"
    if r.status_code == 422:
        # 结构化错误：前端 lib/api.ts 认 detail.message，别退回一坨 JSON
        detail = r.json()["detail"]
        assert isinstance(detail, dict) and detail.get("message"), r.text[:200]


@pytest.mark.parametrize("name", ["   ", "", "../../evil", "x" * 500, "中文/名字", "a\\b"])
def test_rename_rejects_unusable_names(client, name):
    cid = _new_case(client)
    r = client.post(f"{API}/cases/{cid}/rename", json={"name": name})
    assert r.status_code == 422, r.text[:200]
    assert "名称" in r.text, r.text[:200]


@pytest.mark.parametrize("payload", [
    {"bc": {"left": "nonsense"}},     # 工厂的 FLOW_BC_TYPES 白名单
    {"dim": 9},
    {"nx": 0},
    {"nx": -5},
    {"dx": 0},
    {"dx": -1},
    {"dt": 0},
    {"viscosity": 0},
    {"steps": -10},
    {"streaming": "bogus"},
    {"collision": "bogus"},
    {"flow_format": "legacy", "axisym": True, "dim": 2},
    {"flow_format": "nonsense", "axisym": True, "dim": 2},
    {"axisym": True, "dim": 3},        # 工厂：axisym requires dim=2
])
def test_build_payloads_are_rejected_not_silently_fallback(client, payload):
    """关键门：工厂/契约拒绝 ⇒ 422，而不是回退到本地拼装器后 2xx。

    旧行为下这些请求全部 200 —— build_case 的异常被 ``log.exception`` 吞掉，
    换成本地拼装器生成一份「看起来能跑」的 YAML；``bc: nonsense`` 那条最能
    说明问题：真实工厂明确 raise，回退路径却照单全收。
    """
    base = {"name": "hostile", "dim": 2, "nx": 8, "ny": 8, "nz": 1}
    base.update(payload)
    r = client.post(f"{API}/cases/preview", json=base)
    assert r.status_code == 422, f"expected rejection, got {r.status_code}: {r.text[:200]}"


def test_2d_request_with_nz_is_coerced_not_rejected(client):
    """接受腿：2D 算例的 nz 由 bridge 归一到 1（工厂要求 nz=1），不是报错。"""
    r = client.post(f"{API}/cases/preview",
                    json={"name": "coerce", "dim": 2, "nx": 8, "ny": 8, "nz": 3})
    assert r.status_code == 200, r.text[:200]
    assert "output" in r.text or r.json()["yaml"], r.text[:120]


def test_removed_flow_format_payload_names_the_removal(client):
    r = client.post(f"{API}/cases/preview",
                    json={"name": "ax", "dim": 2, "axisym": True, "flow_format": "legacy"})
    assert r.status_code == 422, r.text[:200]
    text = r.json()["detail"]["message"]
    assert "flowFormat" in text and "已删除" in text, text


def test_non_axisym_case_does_not_write_flowformat(client):
    """该键已删除 ⇒ 任何算例都不该带 basic.flowFormat。"""
    cid = _new_case(client)
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    assert "flowFormat" not in cfg.get("basic", {}), cfg["basic"]


def test_axisym_case_writes_no_flow_format(client):
    cid = _new_case(client, name="axcase", axisym=True, bc={"left": "wall", "right": "wall",
                                                            "down": "inlet", "up": "outlet"})
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    assert cfg["basic"].get("axisym") is True
    assert "flowFormat" not in cfg["basic"], cfg["basic"]


# ────────────────────────────────────────────────────────────────
# 2. 路径包含：工作区之外的文件读不到、目录不乱建
# ────────────────────────────────────────────────────────────────
def test_zone_endpoint_cannot_read_outside_stl_dir(client, tmp_path):
    outside = tmp_path / "outside.stl"
    outside.write_text(
        "solid\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
        "vertex 0 1 0\nendloop\nendfacet\nendsolid\n",
        encoding="utf-8",
    )
    for probe in [str(outside), "../" * 6 + "CONTRIBUTING.md", "..\\..\\CONTRIBUTING.md", "/etc/passwd"]:
        r = client.post(f"{API}/geometry/zone", params={"filename": probe})
        assert r.status_code in (400, 404), f"traversal {probe!r} → {r.status_code}: {r.text[:160]}"
        assert "bounds" not in r.text, r.text[:160]


def test_zone_accepts_a_real_upload(client):
    stl = (
        b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
        b"vertex 0 1 0\nendloop\nendfacet\nendsolid x\n"
    )
    r = client.post(f"{API}/geometry/stl", files={"file": ("tri.stl", stl, "application/octet-stl")})
    assert r.status_code == 201, r.text[:200]
    stored = Path(r.json()["path"])
    assert stored.parent.resolve() == settings.STL_DIR.resolve()
    assert stored.name.startswith("tri-"), stored.name  # 剥掉扩展名，不留 tri.stl-xxx.stl
    ok = client.post(f"{API}/geometry/zone", params={"filename": stored.name})
    assert ok.status_code == 201, ok.text[:200]
    assert ok.json()["type"] == "stl"


def _message_of(response) -> str:
    """错误 detail 的对象形 ``{message, errors[]}``（P1-16 收敛后唯一形状）。

    字符串形兜底留着只为「漏网点漏成 500 之外的旧形状」时不至于让测试
    以 TypeError 崩掉——收敛是否完整由上面的形状扫描负责，不靠这里。
    """
    detail = response.json()["detail"]
    return str(detail.get("message", detail)) if isinstance(detail, dict) else str(detail)


@pytest.mark.parametrize("raw", ["relative/path", "", "   ", "."])
def test_workspace_add_rejects_non_absolute_without_creating_anything(client, raw):
    r = client.post(f"{API}/system/workspaces/add", json={"path": raw})
    assert r.status_code == 422, r.text[:200]
    message = _message_of(r)
    assert ("绝对" in message) or ("不能为空" in message), message
    # 旧实现把 "relative/path" resolve 成 CWD 下的目录并真的 mkdir 了
    assert not (settings.REPO_ROOT / "relative").exists()


def test_workspace_listing_survives_a_non_dict_index(client):
    idx = settings.CASES_DIR / "index.json"
    backup = idx.read_text(encoding="utf-8") if idx.exists() else None
    try:
        idx.write_text("[1, 2, 3]", encoding="utf-8")
        r = client.get(f"{API}/system/workspaces")
        assert r.status_code == 200, r.text[:200]
        # /cases 走 case_store（会响亮拒绝）；列表页不得跟着崩
        bad = client.get(f"{API}/cases")
        assert bad.status_code == 422, bad.text[:200]
        assert "index.json" in bad.text, bad.text[:200]
    finally:
        if backup is not None:
            idx.write_text(backup, encoding="utf-8")


def test_list_cases_warns_instead_of_silently_dropping(client, caplog):
    idx = settings.CASES_DIR / "index.json"
    backup = idx.read_text(encoding="utf-8")
    try:
        idx.write_text(json.dumps({"broken": {"id": "broken", "name": None}}), encoding="utf-8")
        with caplog.at_level("WARNING", logger="lbm_console.cases"):
            listed = client.get(f"{API}/cases").json()
        assert all(c["id"] != "broken" for c in listed)
        assert any("broken" in rec.getMessage() for rec in caplog.records), \
            "坏条目被静默丢弃 —— 用户看不见自己的算例，日志也不说"
    finally:
        idx.write_text(backup, encoding="utf-8")


def test_unknown_api_path_is_404_not_200(client):
    """/api/* 未匹配必须 404。SPA catch-all 旧答 200 + {"detail":"not found"}，
    前端 ``res.ok`` 因此永远为真，路径写错与「真的没有数据」不可区分。"""
    r = client.get(f"{API}/no/such/endpoint")
    assert r.status_code == 404, r.text[:200]


# ────────────────────────────────────────────────────────────────
# 3. 后处理：畸形切片参数
# ────────────────────────────────────────────────────────────────
@pytest.fixture
def framed_case(client):
    """一个带真实 .vts 帧的算例（写进 config 自己声明的输出目录）。

    function scope：client 改 function 后本 fixture 不能再是 module scope；
    小网格帧重建成本可忽略，隔离性更重要。
    """
    import pyvista as pv

    cid = _new_case(client, name="framed")
    cfg = client.get(f"{API}/cases/{cid}/config").json()
    rel = ((cfg.get("outputControl") or {}).get("vtk") or {}).get("path") or "output"
    out = settings.CASES_DIR / cid / str(rel)
    out.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = 6, 5, 4
    axes = [np.linspace(0, (n - 1) * 1e-3, n) for n in (nx, ny, nz)]
    mx, my, mz = np.meshgrid(*axes, indexing="ij")
    grid = pv.StructuredGrid(mx, my, mz)
    grid.point_data["rho"] = np.ones((nx, ny, nz)).ravel(order="F")
    grid.point_data["Tf"] = (300.0 + mx / max(mx.max(), 1e-12)).ravel(order="F")
    grid.save(str(out / "framed_000005.vts"))
    return cid, (nx, ny, nz)


@pytest.mark.parametrize("normal", ["abc", "0,0,0", "1,2", "1,2,", "nan,0,0", "1e999,0,0"])
def test_bad_normal_is_422(client, framed_case, normal):
    cid, _ = framed_case
    for ep in ("slice", "overlay"):
        r = client.get(f"{API}/fields/{cid}/{ep}", params={"field": "Tf", "normal": normal})
        assert r.status_code == 422, f"{ep} normal={normal!r} → {r.status_code}: {r.text[:160]}"


def test_good_normal_still_works(client, framed_case):
    cid, _ = framed_case
    r = client.get(f"{API}/fields/{cid}/slice", params={"field": "Tf", "normal": "1,1,0", "pos": 0.5})
    assert r.status_code == 200, r.text[:200]
    assert r.json()["width"] > 0


@pytest.mark.parametrize("index", [-1, 999, 10**9])
def test_out_of_range_index_is_422_not_a_wrong_plane(client, framed_case, index):
    """旧行为：越界被静默外钳 —— 请求 999 号面拿到最后一面，图上看不出来。"""
    cid, dims = framed_case
    r = client.get(f"{API}/fields/{cid}/slice", params={"field": "Tf", "axis": "z", "index": index})
    assert r.status_code == 422, r.text[:200]
    assert str(dims[2] - 1) in r.text, "消息应给出合法范围"


def test_in_range_index_still_works(client, framed_case):
    cid, dims = framed_case
    r = client.get(f"{API}/fields/{cid}/slice",
                   params={"field": "Tf", "axis": "z", "index": dims[2] - 1})
    assert r.status_code == 200, r.text[:200]


def test_sampling_raw_still_refuses_traversal(client):
    r = client.get(f"{API}/fields/whatever/sampling/raw",
                   params={"file": "../../../../etc/passwd"})
    assert r.status_code == 404, r.text[:200]


# ────────────────────────────────────────────────────────────────
# 4. 运行控制：脏配置不得让启动路径 500；终态 run 的套接字要收流
# ────────────────────────────────────────────────────────────────
def test_start_run_with_non_numeric_time_control_is_422(client):
    """脏配置直接从磁盘进来（PATCH 现在也拒绝这类值，所以绕开 PATCH 写文件）。"""
    cid = _new_case(client, name="baddt")
    cfg_path = settings.CASES_DIR / cid / "config.yaml"
    cfg_path.write_text(
        "basic:\n  name: baddt\n  dimension: 2\n"
        "spaceControl:\n  geometry: [0.008, 0.006]\n  DX: 0.001\n"
        "timeControl:\n  DT: notanumber\n  endTime: 0.004\n"
        "flowProperties:\n  viscosity: 1.0e-5\n  streaming: ab\n"
        "module:\n  flow: true\n",
        encoding="utf-8",
    )
    started = client.post(f"{API}/runs/{cid}", json={"case_id": cid})
    assert started.status_code == 422, started.text[:200]
    assert "timeControl" in started.text, started.text[:200]


def test_stream_on_a_terminal_run_ends_instead_of_hanging(client):
    """终态 run 的 stream() 必须自己收尾。

    旧实现发完 snapshot 就 `await q.get()`，而没人再发布任何东西 —— 每次刷新
    已结束的监控页都在服务端吊一个永不返回的 generator（TestClient 的
    websocket 会话会卡在这里，所以这条门直接驱动 stream()，不绕 HTTP）。
    """
    import asyncio

    from server.schemas import RunStatus
    from server.services.run_manager import run_manager as rm

    run = rm.create("ghost-case", "ghost.yaml", {"case_id": "ghost-case",
                                                 "total_steps": 1, "end_time": 1.0})
    run.status = RunStatus.finished

    async def drain():
        seen = []
        async for payload in rm.stream(run.run_id):
            seen.append(payload["type"])
        return seen

    assert asyncio.run(asyncio.wait_for(drain(), timeout=10)) == ["snapshot"]


def test_socket_to_a_finished_run_delivers_the_snapshot_and_closes(client):
    from server.schemas import RunStatus
    from server.services.run_manager import run_manager as rm

    run = rm.create("ghost-case-2", "ghost.yaml", {"case_id": "ghost-case-2",
                                                   "total_steps": 1, "end_time": 1.0})
    run.status = RunStatus.finished
    with client.websocket_connect(f"{API}/runs/{run.run_id}/ws") as ws:
        first = ws.receive_json()
        assert first["type"] == "snapshot", first
        ws.close()


@pytest.mark.parametrize("limit", [-5, 10**9])
def test_log_limit_is_bounded(client, limit):
    from server.services.run_manager import run_manager as rm

    run = rm.create("log-case", "log.yaml", {"case_id": "log-case"})
    r = client.get(f"{API}/runs/{run.run_id}/logs", params={"limit": limit})
    assert r.status_code < 500, r.text[:200]


# ────────────────────────────────────────────────────────────────
# 5. 几何预览：非正尺度与 dim 词汇
# ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("payload", [
    {"dx": 0}, {"dx": -1}, {"nx": 0}, {"nz": -3}, {"dim": 4}, {"dim": 1},
])
@pytest.mark.parametrize("endpoint", ["preview", "mask"])
def test_geometry_requests_validate(client, endpoint, payload):
    base = {"dim": 2, "nx": 8, "ny": 8, "nz": 1, "dx": 1e-3, "geometry": {}, "solid": {}}
    base.update(payload)
    r = client.post(f"{API}/geometry/{endpoint}", json=base)
    assert r.status_code == 422, f"{endpoint} {payload} → {r.status_code}: {r.text[:160]}"
    assert isinstance(r.json()["detail"], dict), "422 必须折叠成 {message, errors}"


def test_geometry_preview_accepts_a_real_request(client):
    r = client.post(f"{API}/geometry/preview", json={
        "dim": 2, "nx": 20, "ny": 20, "nz": 1, "dx": 1e-3,
        "geometry": {"c": {"type": "cylinder", "radius": 0.005, "height": 0.02,
                           "center": [0.01, 0.01, 0.0], "axis": [0, 1, 0]}},
    })
    assert r.status_code == 200, r.text[:200]
    assert r.json()["solid"] > 0


@pytest.mark.parametrize("fname, blob", [
    ("x.txt", b"solid\n"),
    ("x.stl", b""),
    ("x.stl", b"solid\n"),
    ("x.stl", b"solid " + b"\x00" * 84 + b"\xff\xff\xff\xff"),  # 三角形数越界
    ("x.stl", b"not an stl at all" * 20),
    ("üñï.stl", b"solid facet normal\nvertex 0 0 0\n"),
])
def test_stl_upload_rejects_garbage_without_500(client, fname, blob):
    r = client.post(f"{API}/geometry/stl", files={"file": (fname, blob, "application/octet-stream")})
    assert r.status_code in (400, 422), f"{fname} {blob[:12]!r} → {r.status_code}: {r.text[:200]}"


def test_stl_upload_name_cannot_escape_the_directory(client):
    r = client.post(f"{API}/geometry/stl",
                    files={"file": ("..\\..\\evil.stl", b"solid\n", "application/octet-stream")})
    # 名字非法 → 400（内容只有 header，解析也失败），但绝不落到工作区之外
    assert r.status_code in (400, 422), r.text[:200]
    assert not (settings.WORKSPACE_DIR.parent / "evil.stl").exists()
