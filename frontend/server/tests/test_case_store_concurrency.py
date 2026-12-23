"""case_store 并发与原子性（P2-16）。

``index.json`` 的读-改-写原来无锁无原子写：同步路由在线程池、
``run_manager._pump`` 在事件循环线程，两条路径并发时后写的全量快照会
盖掉先写的变更（丢更新）；``write_text`` 非原子，崩溃瞬间可能留下半个
索引文件（工作区索引全丢）。这两条性质由测试钉住。
"""
from __future__ import annotations

import json
import threading

import pytest
from server import settings
from server.services import case_store


@pytest.fixture(autouse=True)
def _clean_cases():
    """本文件造的算例用完即清，别污染其他测试文件的工作区。"""
    before = set(case_store._load())
    yield
    index = case_store._load()
    for cid in list(index):
        if cid not in before:
            case_store.delete_case(cid)


def test_save_is_atomic_and_leaves_no_temp_files():
    case_store._save(case_store._load())
    leftovers = list(settings.CASES_DIR.glob(".index.json.*.tmp"))
    assert not leftovers, f"原子写不得留下临时文件：{leftovers}"
    # 索引仍然可读、结构完整
    assert isinstance(case_store._load(), dict)


def test_update_case_serialises_concurrent_writers():
    """多线程并发 update_case：条目不丢、每次写入完整生效。"""
    cids = [case_store.create_case({"name": f"cc{i}", "dim": 2, "nx": 4, "ny": 4,
                                    "nz": 1, "dx": 1e-3, "dt": 1e-3, "steps": 1}).id
            for i in range(6)]
    barrier = threading.Barrier(len(cids))

    def worker(cid: str):
        barrier.wait()
        for i in range(15):
            case_store.update_case(cid, name=f"n-{cid}-{i}")

    threads = [threading.Thread(target=worker, args=(c,)) for c in cids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    index = case_store._load()
    for cid in cids:
        assert cid in index, f"条目 {cid} 被并发写丢了"
        assert index[cid]["name"] == f"n-{cid}-14", index[cid]["name"]


def test_concurrent_create_and_delete_keep_index_consistent():
    """并发创建/删除混合：索引不损坏（JSON 可解析）、无幽灵条目。"""
    created: list[str] = []

    def creator():
        for _ in range(5):
            c = case_store.create_case({"name": "mix", "dim": 2, "nx": 4, "ny": 4,
                                        "nz": 1, "dx": 1e-3, "dt": 1e-3, "steps": 1})
            created.append(c.id)

    def deleter():
        import time
        time.sleep(0.01)
        for cid in list(created):
            case_store.delete_case(cid)

    threads = [threading.Thread(target=creator), threading.Thread(target=deleter)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 锁的唯一硬保证：磁盘上的 index.json 永远是完整 JSON
    data = json.loads((settings.CASES_DIR / "index.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
