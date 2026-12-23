"""run_manager 生命周期契约（P1-12/13/19、P2-15/20 的测试钉住）。

覆盖：_build_cmd 旗标契约（跨进程契约不能靠注释，必须靠测试）、start 的
OSError 早退路径、stop 的 AOT 守卫、_kill_tree 异步化后的行为、真分页。
不启动真子进程——create_subprocess_exec / _kill_tree 全部打补丁。
"""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest
from server import settings
from server.schemas import RunStatus
from server.services import run_manager as rm_mod
from server.services.run_manager import Run


@pytest.fixture(autouse=True)
def _isolated_runs():
    """rm 是全局单例：本文件造的 run 用完即清，别泄漏给别的测试文件。"""
    rm = rm_mod.run_manager
    before = set(rm.runs)
    yield
    for rid in list(rm.runs):
        if rid not in before:
            rm.runs.pop(rid, None)
            rm._readers.pop(rid, None)


def _run(request: dict | None = None, run_id: str = "r1") -> Run:
    return Run(run_id=run_id, case_id="c1", config_path="/tmp/c1/config.yaml",
               request=request or {})


def _cmd(request: dict) -> list[str]:
    return rm_mod.run_manager._build_cmd(_run(request))


# ── P1-19：旗标契约（CLI 真值 = src/cli.py 的 click 选项） ──────────
def test_build_cmd_default_shape():
    cmd = _cmd({})
    assert cmd[:3] == [sys.executable, "-m", "cli"]
    assert cmd[cmd.index("-c") + 1] == "/tmp/c1/config.yaml"
    assert cmd[cmd.index("-v") + 1] == "1"
    # P1-20：默认不再追加 --skip-preflight（生产运行不绕过崩溃预检）
    assert "--skip-preflight" not in cmd
    assert "--solver" not in cmd and "--slbm" not in cmd


def test_build_cmd_slbm_maps_to_solver_flag():
    """P1-19：CLI 只有 --solver/-S lbm|slbm，没有 --slbm 选项。

    旧实现拼 ``--slbm`` 让子进程以 click "no such option" 秒退——
    契约漂移，且零测试覆盖。这里钉住映射。
    """
    cmd = _cmd({"slbm": True})
    assert "--slbm" not in cmd, "CLI 不存在 --slbm 选项（见 src/cli.py --solver）"
    assert cmd[cmd.index("--solver") + 1] == "slbm"


def test_build_cmd_other_flags_are_pinned():
    cmd = _cmd({"mode": "verify", "restart": "/tmp/restart.yaml", "verbose": 3})
    assert "--verify" in cmd
    assert cmd[cmd.index("--restart") + 1] == "/tmp/restart.yaml"
    assert cmd[cmd.index("-v") + 1] == "3"


def test_build_cmd_aot_export_and_arch():
    cmd = _cmd({"kind": "aot", "arch": "cuda"})
    # Path 拼的目录（Windows 上是反斜杠）——断「紧邻 config 的 aot 子目录」
    assert cmd[cmd.index("--export-aot") + 1].endswith("aot")
    assert cmd[cmd.index("--arch") + 1] == "cuda"


def test_solver_extra_args_default_is_empty():
    """P1-20：SOLVER_EXTRA_ARGS 默认 []（环境变量可覆盖，测试环境未设）。"""
    assert settings.SOLVER_EXTRA_ARGS == []


# ── P1-13：start 的启动失败早退路径 ────────────────────────────────
def test_start_launch_failure_sets_failed_without_pump(monkeypatch):
    """FileNotFoundError → run 置 failed、不建泵、日志留线索。

    旧实现只捕 FileNotFoundError；PermissionError 之类会冒成 500。
    """
    rm = rm_mod.run_manager
    run = rm.create("c1", "/tmp/c1/config.yaml", {})

    async def _raise(*_a, **_k):
        raise FileNotFoundError("[WinError 2] 系统找不到指定的文件")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _raise)
    out = asyncio.run(rm.start(run))

    assert out.status is RunStatus.failed
    assert run.run_id not in rm._readers, "启动失败不得建日志泵"
    assert any("failed to launch solver" in l.text for l in run.logs)
    assert any(l.level == "ERROR" for l in run.logs)


def test_start_launch_failure_persists_terminal_state(monkeypatch):
    """失败 run 必须 force 落盘：重启后列表里是 failed 而不是永远 starting。"""
    rm = rm_mod.run_manager
    run = rm.create("c1", "/tmp/c1/config.yaml", {})

    async def _raise(*_a, **_k):
        raise PermissionError("denied")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _raise)
    asyncio.run(rm.start(run))
    persisted = (settings.RUNS_DIR / f"{run.run_id}.json").read_text(encoding="utf-8")
    assert '"failed"' in persisted


# ── P2-20：stop 的 AOT 守卫 ────────────────────────────────────────
class _FakeProc:
    pid = 999999

    async def wait(self):
        return 0

    def kill(self):
        raise AssertionError("stop 超时兜底不该在这条路径触发")


async def _noop_kill_tree(proc):
    return None


def test_stop_does_not_overwrite_case_status_for_aot_runs(monkeypatch):
    """P2-20：AOT 导出是构建动作——停一次不该把算例标成「已杀死」。"""
    rm = rm_mod.run_manager
    run = rm.create("c1", "/tmp/c1/config.yaml", {"kind": "aot", "total_steps": 1})
    run.proc = _FakeProc()
    run.status = RunStatus.running

    writes: list[tuple] = []
    monkeypatch.setattr(rm_mod, "_kill_tree", _noop_kill_tree)
    monkeypatch.setattr(
        rm_mod.case_store, "update_case",
        lambda cid, **kw: writes.append((cid, kw)) or None,
    )
    assert asyncio.run(rm.stop(run.run_id)) is True
    assert run.status is RunStatus.killed  # run 自身仍是 killed
    assert writes == [], f"AOT run 的 stop 不得覆写算例状态，实际 {writes}"


def test_stop_still_writes_case_status_for_simulation_runs(monkeypatch):
    """对照组：普通仿真 run 停止后算例状态照旧回写 killed。"""
    rm = rm_mod.run_manager
    run = rm.create("c2", "/tmp/c2/config.yaml", {"total_steps": 1})
    run.proc = _FakeProc()
    run.status = RunStatus.running

    writes: list[tuple] = []
    monkeypatch.setattr(rm_mod, "_kill_tree", _noop_kill_tree)
    monkeypatch.setattr(
        rm_mod.case_store, "update_case",
        lambda cid, **kw: writes.append((cid, kw)) or None,
    )
    asyncio.run(rm.stop(run.run_id))
    assert writes == [("c2", {"status": RunStatus.killed})]


# ── P1-12：_kill_tree 异步化 ───────────────────────────────────────
def test_kill_tree_uses_async_subprocess_not_blocking_call(monkeypatch):
    """_kill_tree 必须是协程、经 create_subprocess_exec 起 taskkill。

    旧实现同步 subprocess.run(timeout=15) 在 async stop() 里冻结事件循环
    最多 15s——WS 推送、日志泵、其他请求全停（单用户表现=后端卡死）。
    """
    created: list[tuple] = []

    async def _fake_exec(*args, **_k):
        created.append(args)

        class _P:
            async def wait(self):
                return 0

            def kill(self):
                raise AssertionError

        return _P()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    asyncio.run(rm_mod._kill_tree(SimpleNamespace(pid=4242)))
    if __import__("os").name == "nt":
        assert created and created[0][0] == "taskkill", "Windows taskkill 语义必须保留"
        assert "/PID" in created[0] and "4242" in created[0]
    else:
        # POSIX：走 terminate，不spawn taskkill
        assert not created


def test_kill_tree_missing_process_is_quiet(monkeypatch):
    """taskkill 找不到进程（returncode≠0）只当没发生：停止按钮不 500。"""

    async def _fake_exec(*_a, **_k):
        class _P:
            async def wait(self):
                return 128  # taskkill: 进程不存在

            def kill(self):
                raise AssertionError("不该回退 kill()——进程本来就不在")

        return _P()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    asyncio.run(rm_mod._kill_tree(SimpleNamespace(pid=999999)))  # 不抛即过


def test_kill_tree_timeout_falls_back_to_kill(monkeypatch):
    """taskkill 自身超时：收尸它 + 回退 proc.kill()，且只记日志。"""
    monkeypatch.setattr(rm_mod, "_TASKKILL_TIMEOUT", 0.05)
    warnings: list[str] = []
    monkeypatch.setattr(rm_mod.log, "warning", lambda *a, **k: warnings.append(a[0] % a[1:]))

    async def _slow_exec(*_a, **_k):
        class _P:
            killed = False

            async def wait(self):
                await asyncio.sleep(5)

            def kill(self):
                type(self).killed = True

        return _P()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _slow_exec)

    class _Proc:
        pid = 4242
        killed = False

        def kill(self):
            self.killed = True

    proc = _Proc()
    asyncio.run(rm_mod._kill_tree(proc))
    assert proc.killed, "taskkill 超时后必须回退 proc.kill()"
    assert warnings, "超时必须留下日志线索"


# ── P2-15：真分页 ──────────────────────────────────────────────────
def test_list_page_slices_before_building_summaries():
    """先排序切片、再构造摘要；limit=2 时另外 3 个 run 不付摘要的钱。"""
    rm = rm_mod.run_manager
    runs = []
    for i in range(5):
        r = rm.create(f"cp{i}", "/tmp/cp/config.yaml", {"total_steps": 1})
        r.started_at = f"2026-10-2{i}T00:00:00+00:00"
        runs.append(r)
    page = rm.list_page(limit=2, offset=0)
    assert [r.run_id for r in page] == [runs[4].run_id, runs[3].run_id]
    page2 = rm.list_page(limit=2, offset=2)
    assert [r.run_id for r in page2] == [runs[2].run_id, runs[1].run_id]
    assert rm.list_page(limit=2, offset=10) == []


def test_list_page_tolerates_missing_started_at():
    """持久化加载的旧记录可能没有 started_at：不能炸排序。"""
    rm = rm_mod.run_manager
    r = rm.create("cn", "/tmp/cn/config.yaml", {})
    assert r.started_at is None
    assert rm.list_page(limit=10)[-1].run_id != ""  # 排序键空串兜底
