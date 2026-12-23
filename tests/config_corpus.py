"""``configs/`` 语料的唯一定义 —— 给所有自称「读全部在役配置」的门用。

为什么要有这个模块（ 实测，不是预防性整理）：
仓库里「全部在役配置」曾有**两定义**，而且两边各朝一个方向错：

* `tests/axisym/test_ax_bgk_omega_clamp.py` 与 `test_omega_cap_provenance.py`
  那族按 **`git ls-files configs`**（跟踪集）读；
* `test_yaml_units_si.py` / `test_ax_species_property_rejection.py` L3 /
  `test_fluid_radiation_surface_parity.py` L4 按 **`configs/*.yaml` 非递归 glob**
  （工作树集）读。

后果两头都量到了：非递归 glob **看不见 30 份** `configs/studies/**`（含 develop
新并入的 jet_bed leg1/leg2 与本支重生成的 11 条 ax_bed_sweep 腿），而工作树口径把
**本地未跟踪残件** `configs/my_case.yaml`（`.gitignore:73` 明列，由
`_case_factory` 文档串那句 ``write_case(cfg, "my_case.yaml")`` 跑出来）也算进
「在役」⇒ 一条机身上的临时文件就把三道仓门判红。串行快道实测：
``1 failed``×3，三条红**全部**指向 my_case.yaml，跟踪集上三条违规数均为 0。

判据口径：**在役 = git 跟踪 = 递归**。git 用不了/返回空 ⇒ **响亮 raise**，
绝不静默退回 glob —— 静默退回等于把这次修的分歧再种回去（台账 A38
「同一判据的第二份抄本」的同族）。

用法：

.. code-block:: python

    from config_corpus import shipped_configs
    for path in shipped_configs():
        ...

配套门：``tests/misc/test_config_corpus_helper.py``（分母 / 嵌套可见 /
未跟踪不可见 / git 不可用必须响）。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

_SUFFIXES = (".yaml", ".yml")


def _git_tracked(root: Path, subdir: str) -> list[str]:
    """``git ls-files`` 的相对路径列表；任何失败都响亮抛出，不返回半成品。"""
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--", subdir],
        cwd=str(root), capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"git ls-files 在 {root} 上失败（rc={proc.returncode}）："
            f"{proc.stderr.decode('utf-8', 'replace')[:200]}\n"
            "在役语料的口径是「git 跟踪」，拿不到跟踪集就不能出读数 —— "
            "不许退回工作树 glob（那会把未跟踪残件算进在役，也会漏掉 configs/studies/**）。")
    names = [n.decode("utf-8", "replace") for n in proc.stdout.split(b"\0") if n]
    if not names:
        raise RuntimeError(
            f"git ls-files 在 {root} 的 {subdir!r} 下返回空 —— 语料读不到东西。"
            "「零文件的普查不是普查」：先修读取路径，再引用任何绿色读数。")
    return names


def shipped_configs(*, root: Path | None = None, subdir: str = "configs") -> list[Path]:
    """返回**跟踪的**、`subdir` 下递归的、仍存在于工作树的配置文件的绝对路径。"""
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    out: list[Path] = []
    for rel in _git_tracked(root, subdir):
        if not rel.endswith(_SUFFIXES):
            continue
        path = root / rel
        if path.is_file():
            out.append(path)
    if not out:
        raise RuntimeError(
            f"{subdir!r} 下没有任何被跟踪的 yaml/yml —— 扫描集为空，不能出读数。")
    return sorted(out)


def shipped_relpaths(*, root: Path | None = None,
                     subdir: str = "configs") -> set[str]:
    """同一份集合的正斜杠相对路径形式（比较/登记用，Windows 下免分隔符歧义）。"""
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    return {p.relative_to(root).as_posix() for p in shipped_configs(root=root, subdir=subdir)}


# ───────────────────────── 语料的两个分类器 ─────────────────────────
#
# 为什么连分类器也放这里（ 实测）：L3/L4 两道门原先用文本正则认格式
# （`^\s*axisym:\s*true` / `^\s*dimension:\s*(\d+)`），而本仓的 YAML 迁移工具**刻意
# 保留** `axisym    : true` 这种列对齐写法 ⇒ 正则与字面串两种口径数出来的 ax 集合
# 差 20 条。跟踪集上实测两个分类器**不一致的文件 22 份**，其中 11 份是 ax 配置被
# 误归进「2D 那一桶」，另有 `dimension : 2` 写法让真 2D 配置对门**隐形**（假绿方向）。
# 判据：**格式归属一律读解析值，不读字面串。**

_yaml_cache: dict[Path, object] = {}


def load(path: Path):
    """按 YAML 解析值读配置；读不动/空文件返回 None（调用方自己决定怎么算分母）。"""
    key = Path(path)
    if key in _yaml_cache:
        return _yaml_cache[key]
    from ruamel.yaml import YAML

    value = None
    try:
        value = YAML(typ="safe").load(key.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001 —— 由调用方计数
        value = None
    _yaml_cache[key] = value
    return value


def is_axial(cfg) -> bool:
    """ax 求解器的唯一标志 = `basic.axisym: true`（解析值为真）。"""
    basic = cfg.get("basic") if isinstance(cfg, dict) else None
    return isinstance(basic, dict) and basic.get("axisym") is True


def dimension(cfg) -> int | None:
    """`basic.dimension`，缺省 None（不要拿 2 当默认——那会把「没写」读成「是 2D」）。"""
    basic = cfg.get("basic") if isinstance(cfg, dict) else None
    if not isinstance(basic, dict):
        return None
    value = basic.get("dimension")
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
