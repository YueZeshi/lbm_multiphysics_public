"""test_safe_rmtree.py — 删除助手必须扛得住「宿主守卫用 SystemExit 表达拦截」。

背景（ 真实事故）：WorkBuddy 沙箱的 sitecustomize.py 会把
``shutil.rmtree`` 换成走回收站的实现，并在「本回合删除文件数超阈值」时
``raise SystemExit(1)``；而它的兜底只写 ``except Exception``。于是
``shutil.rmtree(path, ignore_errors=True)`` **照样**把 SystemExit 抛穿——
控制台拉起的求解器在清空几百帧旧 VTK 时死在第一步之前，前端只看到
``[console] process exited with code 1``，看着像物理崩了，其实只是家务活。

``LBM.util.path.safe_rmtree`` 是这条规则的单点实现：删除是尽力而为，
被拦就记 warning 继续跑，绝不中断仿真。
"""

from __future__ import annotations

import shutil

import pytest

from LBM.util.path import safe_rmtree

pytestmark = [pytest.mark.regression]


class _Log:
    def __init__(self):
        self.warnings: list[str] = []

    def warning(self, msg, *args, **kwargs):
        self.warnings.append(msg % args if args else msg)


@pytest.fixture
def blocked_rmtree(monkeypatch):
    """模拟宿主守卫：任何删除都 raise SystemExit(1)。"""

    def _blocked(path, *args, **kwargs):
        raise SystemExit(1)

    monkeypatch.setattr(shutil, "rmtree", _blocked)


def test_plain_ignore_errors_lets_systemexit_through(blocked_rmtree):
    """先复现缺陷本身——否则这个 guard 的存在没法被说明。"""
    with pytest.raises(SystemExit):
        shutil.rmtree("whatever", ignore_errors=True)


def test_safe_rmtree_reports_blocked_without_raising(blocked_rmtree):
    log = _Log()
    assert safe_rmtree("whatever", log, what="VTK output directory") is False
    assert len(log.warnings) == 1
    assert "VTK output directory" in log.warnings[0]


def test_safe_rmtree_without_logger_still_survives(blocked_rmtree):
    assert safe_rmtree("whatever") is False


def test_safe_rmtree_does_not_swallow_keyboard_interrupt(monkeypatch):
    """Ctrl-C 必须仍然能停下进程。"""

    def _interrupt(path, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(shutil, "rmtree", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        safe_rmtree("whatever")


def test_safe_rmtree_removes_a_real_tree(tmp_path):
    """正常路径：真的删掉，返回 True。"""
    d = tmp_path / "out"
    (d / "nested").mkdir(parents=True)
    (d / "nested" / "frame.vtk").write_text("x", encoding="utf-8")
    assert safe_rmtree(str(d)) is True
    assert not d.exists()
