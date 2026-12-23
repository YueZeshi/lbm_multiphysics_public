"""Persistence for cases and their generated YAML.

Deliberately boring: a JSON index plus one directory per case. No database,
so the whole workspace can be ``rsync``-ed to a compute node.

并发与原子性（P2-16，2026-10-24）：同步路由在线程池执行、
``run_manager._pump`` 在事件循环线程回写算例状态——两条路径都会做
「读 index → 改 → 全量写回」。无锁时后写的全量快照会盖掉先写的变更
（丢更新），且 ``write_text`` 非原子：崩溃瞬间可能留下半个 index.json
（工作区索引全丢）。对策：所有读-改-写走同一把 ``threading.Lock``，
落盘走「临时文件 + ``os.replace``」原子写。
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .. import settings
from ..schemas import CaseSummary, RunStatus
from . import bridge

log = logging.getLogger("lbm_console.cases")


class CaseDataError(ValueError):
    """工作区里持久化的算例数据不合法（脏 index / 非数值字段）。

    由 HTTP 层映射成 422 并把**文件名与字段**写进消息：换机迁移或手工编辑过
    的 index.json 之前会让 /cases 直接 500，用户只看到「服务器错误」。
    """


def _index_file() -> Path:
    """Dynamic lookup — the workspace can be switched at runtime."""
    return settings.CASES_DIR / "index.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _load() -> dict[str, Any]:
    path = _index_file()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CaseDataError(f"算例索引 {path} 无法解析：{exc}") from exc
    if not isinstance(data, dict):
        raise CaseDataError(
            f"算例索引 {path} 顶层必须是对象（算例 id → 元数据），"
            f"实际是 {type(data).__name__}"
        )
    return data


def _num(value: Any, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise CaseDataError(f"{field} 必须是数值，实际是 {value!r}") from exc


def _int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise CaseDataError(f"{field} 必须是整数，实际是 {value!r}") from exc


def _steps_from_time_control(cfg: dict[str, Any], fallback: Any) -> int:
    """timeControl.{DT,endTime} → 步数；任一项非数值即响亮拒绝（422）。"""
    tc = cfg.get("timeControl")
    if not isinstance(tc, dict):
        tc = {}
    dt = _num(tc.get("DT") or 0, "timeControl.DT")
    end = _num(tc.get("endTime") or 0, "timeControl.endTime")
    if dt > 0 and end > 0:
        return int(round(end / dt))
    return _int(fallback or 0, "basic.steps")


def _basic(cfg: dict[str, Any]) -> dict[str, Any]:
    """``basic`` 节段的宽松读取：null / 标量 / 列表都视作未填。"""
    basic = cfg.get("basic")
    return basic if isinstance(basic, dict) else {}


def _flow_props(cfg: dict[str, Any]) -> dict[str, Any]:
    flow = cfg.get("flowProperties")
    return flow if isinstance(flow, dict) else {}


def _save(index: dict[str, Any]) -> None:
    """原子写：同目录临时文件 + ``os.replace``（P2-16）。

    旧实现直接 ``write_text``：崩溃/掉电瞬间可能留下半个 index.json——
    工作区索引全丢，所有算例从列表消失。临时文件与目标同目录，保证
    ``os.replace`` 落在同一文件系统上（原子）；replace 失败时清理残留。
    """
    path = _index_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


# 读-改-写临界区：单次操作一次持锁（P2-16）。粒度说明——故意不做
# 「锁只包 _load/_save」的细粒度拆分：临界区内还含 meta 加工，两次
# 持锁之间放行会把「按旧 meta 算出的新 index」写回去，恰是要防的丢更新。
# 单用户本地工具的写入频率（人工操作 + run 终态回写）下，串行化无感。
_index_lock = threading.Lock()


_SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def case_dir(case_id: str) -> Path:
    """算例目录。**只接受单层安全名字**——id 直接来自 URL 路径段。

    索引里的 id 一律是 uuid 片段，但 index.json 可被手工编辑/迁移带歪；
    ``CASES_DIR / "../../x"`` 会把 rmtree/mkdir 指到工作区之外，所以在拼接
    前按名字拒绝（``remove_case_dir`` 另有一道 resolve 后的包含检查）。
    """
    if not _SAFE_ID.fullmatch(case_id or "") or case_id in (".", ".."):
        raise CaseDataError(f"算例 id 不是合法目录名：{case_id!r}")
    return settings.CASES_DIR / case_id


def resolve_config_path(meta: dict[str, Any]) -> Path:
    """算例 config.yaml 的定位（迁移自愈）。

    index.json 里持久化的是建算例那台机器的绝对路径；换电脑/换盘/工作区
    整体拷贝后会失效。目录布局是约定（workspace/cases/<id>/config.yaml），
    stored 路径不存在时回退到按当前工作区派生的路径。
    """
    stored = meta.get("config_path")
    if stored:
        p = Path(str(stored))
        if p.exists():
            return p
    return case_dir(str(meta.get("id", ""))) / "config.yaml"


def list_cases() -> list[CaseSummary]:
    out: list[CaseSummary] = []
    for cid, meta in _load().items():
        try:
            out.append(CaseSummary(**meta))
        except Exception as exc:
            # 单条坏数据不该让整张列表消失，但也不能无声蒸发（台账 A9 同族）
            log.warning("算例索引条目 %s 无法解析，已从列表隐藏：%s", cid, exc)
            continue
    out.sort(key=lambda c: c.updated_at, reverse=True)
    return out


def get_case(case_id: str) -> CaseSummary | None:
    meta = _load().get(case_id)
    if not meta:
        return None
    try:
        return CaseSummary(**meta)
    except Exception as exc:
        log.warning("算例索引条目 %s 无法解析：%s", case_id, exc)
        return None


def get_meta(case_id: str) -> dict[str, Any] | None:
    """Raw index entry (includes config_path) — for path resolution."""
    return _load().get(case_id)


def create_case(payload: dict[str, Any]) -> CaseSummary:
    case_id = uuid.uuid4().hex[:10]
    d = case_dir(case_id)
    d.mkdir(parents=True, exist_ok=True)

    cfg = bridge.build_config(**payload)
    cfg_path = d / "config.yaml"
    bridge.write_config(cfg, cfg_path)

    basic = _basic(cfg)
    now = _now()
    meta = CaseSummary(
        id=case_id,
        name=str(basic.get("name", payload.get("name", "case"))),
        dimension=_int(basic.get("dimension", 2), "basic.dimension"),
        arch=str(basic.get("arch", "cpu")),
        streaming=str(_flow_props(cfg).get("streaming", "ab")),
        collision=str(basic.get("collisionModel", "bgk")).lower(),
        steps=_int(payload.get("steps", 0), "steps"),
        created_at=now,
        updated_at=now,
        config_path=str(cfg_path),
        status=RunStatus.idle,
        axisym=bool(basic.get("axisym", False)),
    )
    with _index_lock:
        index = _load()
        index[case_id] = meta.model_dump()
        _save(index)
    return meta


def _unique_name(name: str, exclude_id: str | None = None) -> tuple[str, bool]:
    """工作区内算例名去重：撞车则追加 _2 / _3 …（返回 最终名, 是否被改名）。"""
    taken = {m.get("name") for cid, m in _load().items() if cid != exclude_id}
    if name not in taken:
        return name, False
    i = 2
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}", True


def find_by_name(name: str) -> dict[str, Any] | None:
    """按**算例名**（而非 id）定位索引条目 —— 导入覆盖的撞车判定。

    同名理论上由 _unique_name 保证唯一，但历史/手工编辑过的工作区可能出现重复，
    取 updated_at 最新的那个作为覆盖目标。
    """
    hits = [m for m in _load().values() if str(m.get("name")) == name]
    if not hits:
        return None
    return max(hits, key=lambda m: str(m.get("updated_at") or ""))


def import_case(
    config: dict[str, Any], name: str | None = None, overwrite: bool = False
) -> tuple[CaseSummary, bool, bool]:
    """从**已有 config 字典**建算例（YAML 导入）。

    与 create_case 的差别：config 不经 build_case 重建——导入的文件可能含表单
    未暴露的字段，重建会静默丢弃。名称可选覆盖。

    撞车策略：``overwrite=False``（默认）新建算例并自动加后缀；
    ``overwrite=True`` 命中同名已有算例时就地覆盖（沿用其 id 与目录，
    只回写 config.yaml，不产生副本），返回 ``(case, renamed=False, overwritten=True)``。
    """
    cfg = dict(config or {})
    # `basic:` 存在但为 null / 标量时 setdefault 不会替换，必须显式兜底
    basic = cfg.get("basic")
    if not isinstance(basic, dict):
        basic = {}
    cfg["basic"] = basic
    raw_name = str(name or basic.get("name") or "imported_case").strip() or "imported_case"

    if overwrite:
        target = find_by_name(raw_name)
        if target is not None:
            basic["name"] = raw_name
            cfg["basic"] = basic
            existing = update_case(str(target.get("id", "")), config=cfg)
            if existing is not None:
                return existing, False, True

    case_id = uuid.uuid4().hex[:10]
    d = case_dir(case_id)
    d.mkdir(parents=True, exist_ok=True)

    with _index_lock:
        # 去重检查与写入在同一临界区内：两个并发导入同名算例时，
        # 锁外做 _unique_name 会让两者算出同一个「未占用」名字。
        final_name, renamed = _unique_name(raw_name)
        basic["name"] = final_name
        cfg["basic"] = basic

        cfg_path = d / "config.yaml"
        bridge.write_config(cfg, cfg_path)

        steps = _steps_from_time_control(cfg, basic.get("steps", 0))

        now = _now()
        meta = CaseSummary(
            id=case_id,
            name=final_name,
            dimension=_int(basic.get("dimension", 2), "basic.dimension"),
            arch=str(basic.get("arch", "cpu")),
            streaming=str(_flow_props(cfg).get("streaming", "ab")),
            collision=str(basic.get("collisionModel", "bgk")).lower(),
            steps=steps,
            created_at=now,
            updated_at=now,
            config_path=str(cfg_path),
            status=RunStatus.idle,
            axisym=bool(basic.get("axisym", False)),
        )
        index = _load()
        index[case_id] = meta.model_dump()
        _save(index)
    return meta, renamed, False


def update_case(case_id: str, *, config: dict[str, Any] | None = None, status: RunStatus | None = None,
                name: str | None = None) -> CaseSummary | None:
    # 整段读-改-写在临界区内（P2-16）：_pump 在事件循环线程回写状态、
    # 路由在线程池改配置，两条路径并发时后写的全量快照会盖掉先写的变更。
    with _index_lock:
        index = _load()
        meta = index.get(case_id)
        if not meta:
            return None
        if config is not None:
            cfg_path = resolve_config_path(meta)
            bridge.write_config(config, cfg_path)
            basic = _basic(config)
            meta["dimension"] = _int(basic.get("dimension", meta["dimension"]), "basic.dimension")
            meta["arch"] = str(basic.get("arch", meta["arch"]))
            meta["name"] = str(basic.get("name", meta["name"]))
            meta["axisym"] = bool(basic.get("axisym", False))
            tc = config.get("timeControl") if isinstance(config, dict) else None
            if isinstance(tc, dict) and tc.get("DT") and tc.get("endTime"):
                meta["steps"] = _steps_from_time_control(config, meta.get("steps", 0))
        if name:
            meta["name"] = name
        if status is not None:
            meta["status"] = status.value if isinstance(status, RunStatus) else status
        meta["updated_at"] = _now()
        index[case_id] = meta
        _save(index)
    return CaseSummary(**meta)


def delete_case(case_id: str) -> bool:
    """Drop the index entry and try to unlink the case directory.

    Returns ``True`` when the case existed (and is therefore gone from the
    workspace as far as the API is concerned). The directory cleanup is
    deliberately best-effort — see ``remove_case_dir``.
    """
    with _index_lock:
        index = _load()
        if case_id not in index:
            return False
        index.pop(case_id)
        _save(index)
    # rmtree 在锁外：它可能很慢（宿主沙箱守卫），不该堵住其他算例操作
    remove_case_dir(case_id)
    return True


def remove_case_dir(case_id: str) -> bool:
    """Best-effort removal of a case directory; ``True`` when it is gone.

    The index entry is already dropped by the time we get here, so a failure to
    unlink must **never** bubble up: the caller would report HTTP 500 for a
    delete that actually succeeded, and a retry would then 404 (both observed
    in the wild).

    Note that ``shutil.rmtree(ignore_errors=True)`` is *not* sufficient: it only
    swallows ``OSError``. A ``BaseException`` — e.g. the host sandbox's
    safe-delete bulk guard raising ``SystemExit`` once its per-conversation
    delete budget is exhausted — walks straight through it and escapes as a
    500. So the guard is caught explicitly and downgraded to a warning.
    """
    d = case_dir(case_id)
    root = settings.CASES_DIR.resolve()
    try:
        if d.exists() and d.resolve().parent != root:
            # 名字检查之外再验一次落点：CASES_DIR 里的符号链接也能指向别处
            log.warning("refusing to remove case directory outside the workspace: %s", d)
            return False
    except OSError:
        return False
    try:
        shutil.rmtree(d, ignore_errors=True)
    except BaseException:  # noqa: BLE001 — deliberate: see docstring
        log.warning("case directory not removed: %s", d, exc_info=True)
    if d.exists():
        log.warning("case directory left on disk after delete: %s", d)
        return False
    return True


def read_config(case_id: str) -> dict[str, Any] | None:
    meta = _load().get(case_id)
    if not meta:
        return None
    p = resolve_config_path(meta)
    if not p.exists():
        return None
    # 必须用 ruamel（与求解器 cli.py 同一解析器）：YAML 1.1 下 `1e-05`
    # 无小数点是字符串，pyyaml 会把 float 读成 str，PATCH 回写后毒化配置。
    # 2026-10-03：改走 LBM.config._config_codec 这个唯一入口——它在 ruamel 之上
    # 另做一件事（输出时强制浮点带小数点，使 ruamel 与 pyyaml 读出同一类型），
    # 并且按后缀接受 .json（agent 产 JSON 的算例也能在 Console 里开）。
    # 2026-10-24：硬规则是「frontend/ 里只有 bridge 能 import LBM」，这里改为
    # 经 bridge 门面取 codec（同一模块、同一口径，但不破坏接缝）。
    return bridge.load_config_file(p)


def output_dir(case_id: str) -> Path:
    return case_dir(case_id) / "output"
