"""`tests/workspace_tmp.py` 的门 —— 今天它被 145 处测试依赖，此前**零门**。

它修的是「本机 `%TEMP%` 里 `mode=0o700` 建出来的目录写不进也删不掉」这一整族
setup 期失败；把 tmp 搬进工作区之后，新的失败模式换了一个样子：**重跑同一个测试**
时目录名撞车。实测撞到它的正是本仓新加的语料门 —— 它在自己 tmp 目录里 `git init`，
`.git` 让 Windows 上的 `shutil.rmtree` 静默失败，于是 `rmtree(ignore_errors=True)`
后面那句 `mkdir(exist_ok=False)` 在**夹具 setup 阶段**抛 FileExistsError：
环境错误穿着测试失败的衣服，而第一次运行是干净的。这条正是本模块存在的目的
（消灭 setup 期环境失败）自己变成的新事故。

判据不是 `exist_ok=True`：那样会把上一次的残留留给读 `listdir` 的腿，
错的是**读数**而不是报错，更难查。正解 = 名字回收不了就换一个（`_fresh_dir`）。

零 Taichi、默认道。
"""
from __future__ import annotations

from pathlib import Path

import pytest
import workspace_tmp
from workspace_tmp import _TMP_ROOT, _fresh_dir


def _base(name: str):
    return _TMP_ROOT / "fresh_dir_probe" / name


def test_fresh_dir_uses_the_requested_name_when_it_is_clean():
    path = _fresh_dir(_base("normal"))
    assert path.name == "normal", f"干净情况下不该改名：拿到 {path.name}"
    assert path.is_dir()
    (path / "written.txt").write_text("ok", encoding="utf-8")   # 必须可写可列
    assert [p.name for p in path.iterdir()] == ["written.txt"]


def test_fresh_dir_rerolls_when_the_name_cannot_be_reclaimed(monkeypatch):
    """回收不了（rmtree 静默失败）⇒ 必须换新名字，而不是抛 FileExistsError。"""
    base = _base("locked")
    base.mkdir(parents=True, exist_ok=True)
    (base / "stale.txt").write_text("previous run", encoding="utf-8")

    monkeypatch.setattr(workspace_tmp.shutil, "rmtree",
                        lambda *a, **k: None)      # 模拟 Windows 上的静默失败
    path = _fresh_dir(base)
    assert path != base, "撞名却没换名 —— 就是这次 FileExistsError 的形状"
    assert path.parent == base.parent
    assert path.name.startswith("locked"), path.name
    assert list(path.iterdir()) == [], "换到的名字必须也是干净的"


def test_fresh_dir_gives_a_clean_dir_even_when_the_leftover_is_readable(monkeypatch):
    """rmtree 部分失败（文件删了、目录留着）时，拿到的目录也必须是空的。

    这条盯的是「读数污染」而不是「报错」：残留可读时 `exist_ok=True` 那类写法会让
    腿读到上一轮的文件，静默出错。
    """
    base = _base("partial")
    base.mkdir(parents=True, exist_ok=True)
    (base / "leftover.txt").write_text("x", encoding="utf-8")

    def half_way(path, *a, **k):        # 删掉文件、留着目录 = 回收失败的常见形态
        target = Path(path)
        if target.is_dir():
            for child in list(target.iterdir()):
                child.unlink()

    monkeypatch.setattr(workspace_tmp.shutil, "rmtree", half_way)
    path = _fresh_dir(base)
    assert path.is_dir()
    assert list(path.iterdir()) == [], f"{path} 带着上一轮的残留：读数会被污染"


def test_fresh_dir_gives_up_loudly_rather_than_looping(monkeypatch):
    """每条候选名都被占 ⇒ 到上限必须响亮抛出，并说明「别把残留读成结果」。"""
    monkeypatch.setattr(workspace_tmp.shutil, "rmtree", lambda *a, **k: None)
    base = _base("exhausted")
    made = [base]
    for i in range(workspace_tmp._MAX_REROLL):
        made.append(base.with_name(f"exhausted{i + 1}"))
    for p in made:
        p.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError) as exc:
        _fresh_dir(base)
    assert str(base.parent) in str(exc.value) or "tmp dir" in str(exc.value)

def test_fresh_dir_reclaims_a_read_only_leftover_instead_of_rolling():
    """A read-only file (git objects) must be cleared, not turned into `<name>1` ... `<name>50`."""
    base = _base("readonly")
    base.mkdir(parents=True, exist_ok=True)
    blob = base / "locked.bin"
    blob.write_text("previous run", encoding="utf-8")
    blob.chmod(0o444)
    try:
        path = _fresh_dir(base)
        assert path == base, f"read-only 残留被当成撞名换掉了：{path.name}"
        assert list(path.iterdir()) == []
    finally:
        for child in base.iterdir():
            child.chmod(0o666)
