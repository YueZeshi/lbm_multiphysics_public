"""迁移场景验证 — 换电脑后控制台仍可用的自愈逻辑体检。

模拟三类真实迁移残留，全部直接调用服务层（不起服务器、不污染真实工作区，
所有写入都在临时目录）：
  1. index.json 里存着旧机器的 config_path 绝对路径 → 读取时回退派生路径
  2. runs/*.json 里存着旧机器的 config_path / output_dir → 载入时自愈
  3. 算例 YAML 里 STL zone 的旧机器绝对路径 → 建配置时按文件名在当前 STL_DIR 找回
  4. 工作区注册表里的失效路径 → 列表标注 missing

用法：.venv/Scripts/python.exe frontend/check_migration.py   （退出码 0=全过）
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent
sys.path.insert(0, str(FRONTEND.parent))

from server import settings  # noqa: E402
from server.services import bridge, case_store  # noqa: E402
from server.services.run_manager import RunManager  # noqa: E402

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, note: str = "") -> None:
    RESULTS.append((bool(cond), name, note if not cond else ""))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="lbm_migration_"))
    # 把「当前工作区」指到临时目录：服务层全部经 settings 动态读取
    settings.WORKSPACE_DIR = tmp
    settings.CASES_DIR = tmp / "cases"
    settings.RUNS_DIR = tmp / "runs"
    settings.STL_DIR = tmp / "stl"
    for d in (settings.CASES_DIR, settings.RUNS_DIR, settings.STL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ── 建一个真算例（config.yaml 落在临时工作区）──
    payload = {
        "name": "migration_check", "dim": 2, "nx": 20, "ny": 10, "nz": 1,
        "dx": 1e-3, "dt": 1e-5, "steps": 5,
        "bc": {"left": "inlet", "right": "outlet", "down": "wall", "up": "wall"},
        "geometry": {"box1": {"type": "box", "center": [0.01, 0.005, 5e-4],
                              "size": [0.002, 0.002, 0.001], "role": "concrete"}},
    }
    case = case_store.create_case(payload)
    cid = case.id

    # 1) 模拟迁移：index 里的 config_path 指向旧机器的不存在路径
    stale = r"D:\__old_machine__\somewhere\config.yaml"
    index = json.loads((settings.CASES_DIR / "index.json").read_text(encoding="utf-8"))
    index[cid]["config_path"] = stale
    (settings.CASES_DIR / "index.json").write_text(json.dumps(index), encoding="utf-8")
    healed = case_store.resolve_config_path(case_store.get_meta(cid))
    check("index 绝对路径失效 → 回退派生路径", healed == settings.CASES_DIR / cid / "config.yaml", str(healed))
    check("read_config 自愈后仍可读", (case_store.read_config(cid) or {}).get("basic", {}).get("name") == "migration_check")

    # 2) run 持久化记录里的旧绝对路径
    data = {
        "run": {"run_id": "deadbeef0001", "case_id": cid, "status": "finished",
                "config_path": stale, "output_dir": r"D:\__old_machine__\somewhere"},
        "request": {}, "progress": {"status": "finished"}, "logs": [],
    }
    run = RunManager._run_from_record(data)
    check("run config_path 自愈", Path(run.config_path) == settings.CASES_DIR / cid / "config.yaml", run.config_path)
    check("run output_dir 自愈", Path(run.output_dir or "") == settings.CASES_DIR / cid, str(run.output_dir))

    # 3) STL zone 旧机器绝对路径 → 按文件名在当前 STL_DIR 找回
    (settings.STL_DIR / "part.stl").write_bytes(b"solid x endsolid x\n")
    geometry = {"stl_part": {"type": "stl", "path": r"D:\__old_machine__\stl\part.stl",
                             "scale": 1, "translate": [0, 0, 0]}}
    cfg = bridge.build_config(name="t", dim=2, nx=20, ny=10, nz=1, dx=1e-3, dt=1e-5,
                              geometry=geometry)
    healed_path = cfg["geometry"]["stl_part"]["path"]
    check("STL path 按文件名找回", Path(healed_path) == settings.STL_DIR / "part.stl", healed_path)

    # 4) 注册表失效路径 → 列表标注 missing
    from server.routers import system as sys_router

    orig = settings.load_registry
    settings.load_registry = lambda: {"workspaces": [r"D:\__old_machine__\ws", str(tmp)], "active": str(tmp)}
    try:
        ws = sys_router._ws_list()
        by_missing = {i["path"]: i.get("missing") for i in ws["workspaces"]}
        check("注册表失效路径标注 missing", by_missing.get(r"D:\__old_machine__\ws") is True, str(by_missing))
        check("有效路径 missing=False", by_missing.get(str(tmp)) is False, str(by_missing))
    finally:
        settings.load_registry = orig

    # 5) 未上传过的 STL：找不到时不静默替换（保留原路径，交给求解器报错）
    cfg2 = bridge.build_config(name="t", dim=2, nx=20, ny=10, nz=1, dx=1e-3, dt=1e-5,
                               geometry={"stl_x": {"type": "stl", "path": r"D:\__old_machine__\ghost.stl",
                                                    "scale": 1, "translate": [0, 0, 0]}})
    check("找不到的 STL 不静默替换", cfg2["geometry"]["stl_x"]["path"] == r"D:\__old_machine__\ghost.stl")

    failed = [r for r in RESULTS if not r[0]]
    for ok, name, note in RESULTS:
        print(("PASS " if ok else "FAIL ") + name + ((" — " + note) if note and not ok else ""))
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
