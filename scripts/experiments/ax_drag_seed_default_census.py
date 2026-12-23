"""ax 拖曳**速度口径**翻默认的影响面普查（纯 Python；不导入 LBM/Taichi，不起 JIT）。

动机（`` §11.5）：
`darcyExactIntegrator`（怎么积分）翻默认已按预登记判据 G2 判负并回退；λR=30 那一端
被实测支持的动作是翻 `dragSeedCompensation`（力打在**哪个速度**上）。它的代价是
「#19 性质的归档重跑」，而重跑清单必须**数出来**而不是回忆出来 —— 本台给出三件事：

1. **class (a) = 显式 `true` 的腿**：翻默认对它们**逐位无影响**（当前已经开着，
   键只是把它写明）。它们是「已武装」存量，不是暴露面。
2. **class (b) = 武装了 Darcy 拖曳、但从未提及该键的算例**：这才是翻默认的**真暴露面**
   —— 它们的归档腿是在「阻力吃种子极化矩」的旧缺省下产生的。
3. **class (c) = 显式 `false` 的腿**：钉位保归档的既有防线（当前若有，翻默认必须逐个摘）。

判活跃性必须**读解析后的键**：`grep` 会把注释里的键名算成一次武装（本仓 A9 的同族教训，
见 AGENTS「配置里写了这个键 ≠ 这条代码路径活着」），`configs/*.yaml` 这种非递归 glob
会静默漏掉整个 `configs/studies/`，而按**字面串**数键值会把列对齐写法
（`axisym    : true`，本仓迁移工具刻意保留的手工对齐）整批漏掉。三个反例都在下面的
腿里实测给出，第三个由 `reconcile_axisym_marker()` 对账到 0 差。

用法::

    python scripts/experiments/ax_drag_seed_default_census.py
        # 可选开关：--text-compare --emit-pin-list --probe-polarity --probe-surface

`--emit-pin-list` 打印 class (b) 的逐条清单（= 翻默认时要钉位/重跑的对象），
由 `pin_checklist()` 给出，族归并表与逐条清单是同一个对象，不存在两套数。
`--probe-polarity` / `--probe-surface` 打印两套**篡改探针**读数（门的判别力，不是语料）：
前者验「断言缺省极性」那条口径的两种死法，后者验文档半的三条守卫。

账单有两层，本台都数：`pin_checklist()` 数**配置条数**，`archived_readings()` 数
其中**在仓库里有归档读数的条数**（翻默认后不再逐位可复现的发表量），
`default_text_sites()` 数**缺省文案与断言面**（翻默认时必须同步改写的地方，
代码 `*.py` 与记载 `*.md` 两半，分账打印；每半再分「提及」与「真在断言缺省极性」两层，
后者才是 S6 的改写对象）。
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"

# 三枚拖曳钩子：速度口径两枚 + 时间积分口径一枚。
SPEED_HOOKS = ("dragSeedCompensation", "axisDragPhysical")
TIME_HOOK = "darcyExactIntegrator"


def _iter_keys(obj, path=""):
    """深度遍历 yaml 树，产出 (末级键名, 值, 完整路径)。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k)
            yield key, v, f"{path}/{key}"
            yield from _iter_keys(v, f"{path}/{key}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_keys(v, f"{path}[{i}]")


def _is_numbered_true(value) -> bool:
    return isinstance(value, bool) and value


def _drag_armed(doc) -> tuple[bool, str]:
    """Darcy 拖曳是否在该算例里活着：darcy/darcyUdf 给出正阻力，或孔隙率 <1。

    返回 (armed, 证据路径)。`darcy: 0` 与 `porosity: 1` 都不算武装。
    """
    for key, val, path in _iter_keys(doc):
        if key == "darcyUdf" and isinstance(val, str) and val.strip():
            return True, path
        if key == "darcy":
            try:
                if float(val) > 0.0:
                    return True, path
            except (TypeError, ValueError):
                pass
        if key == "porosity":
            try:
                p = float(val)
            except (TypeError, ValueError):
                continue
            if 0.0 < p < 1.0:
                return True, path
    return False, ""


def _hook_values(doc) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val, _path in _iter_keys(doc):
        if key in SPEED_HOOKS + (TIME_HOOK,) and not isinstance(val, (dict, list)):
            # 后见覆盖先见：一个文件里同名键出现多次时（分区各写一次）取最后一个，
            # 并在 mixed 里记账。
            if key in out and out[key] != val:
                out[key] = "MIXED"
            else:
                out.setdefault(key, val)
    return out


def _ax_marker(doc) -> tuple[bool, str]:
    """轴对称判据：basic.axisym 权威；pyroMassSource 只作旁证。"""
    axisym = None
    for key, val, _p in _iter_keys(doc):
        if key == "axisym" and isinstance(val, bool):
            axisym = val if axisym is None else ("MIXED" if axisym != val else axisym)
    secondary = any(k in ("pyroMassSource",)
                    for k, _v, _p in _iter_keys(doc))
    if isinstance(axisym, bool):
        return axisym, ("axisym" if axisym else "axisym=false")
    return (False, "secondary-only" if secondary else "none")


def scan() -> list[dict]:
    rows = []
    for f in sorted(CONFIG_DIR.rglob("*.yaml")):
        doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            rows.append({"file": str(f.relative_to(ROOT)), "parse": "not-a-mapping"})
            continue
        ax, ax_src = _ax_marker(doc)
        armed, why = _drag_armed(doc)
        hooks = _hook_values(doc)
        seed = hooks.get("dragSeedCompensation")
        axis = hooks.get("axisDragPhysical")
        expint = hooks.get(TIME_HOOK)
        if not ax:
            cls = "not-ax"
        elif not armed:
            cls = "ax-no-drag"
        elif _is_numbered_true(seed) or _is_numbered_true(axis):
            cls = "a-armed-explicit"
        elif seed is False or axis is False:
            cls = "c-pinned-off"
        else:
            cls = "b-exposed"
        rows.append({"file": str(f.relative_to(ROOT)), "parse": "ok", "ax": ax,
                     "ax_src": ax_src, "armed": armed, "why": why, "cls": cls,
                     "seed": seed, "axis": axis, "expint": expint})
    return rows


def _family(path: str) -> str:
    # 目录分隔符两种都要剥：rows 里的 file 来自 `relative_to(ROOT)`，Windows 上给
    # 反斜杠 ⇒ 只 split("/") 会让整条路径当文件名，族表变成「按目录 + 前缀」分组。
    stem = path.replace("\\", "/").split("/")[-1].replace(".yaml", "")
    for cut in ("_688", "_736", "_783", "_831", "_879", "_diag", "_long"):
        i = stem.find(cut)
        if i > 0:
            return stem[:i]
    return stem.split("_m3")[0] if "_m3" in stem else stem


def pin_checklist(rows: list[dict]) -> list[dict]:
    """class (b) 的重跑账单，按算例族归并且**可机读**（不是给人抄的表格）。

    存在理由：翻速度口径 = 「#19 性质」（旧归档数字不再逐位可复现），而重跑清单
    必须从语料**数出来**。返回 `[{family, count, files}, ...]`（count 降序、族名
    升序；files 路径升序），恒等式 `sum(count) == class (b) 条数` 且每条恰好出现
    一次 —— 这两条由 `tests/misc/test_ax_drag_seed_default_census.py` 钉住。
    """
    fams: dict[str, list[str]] = {}
    for r in rows:
        if r.get("cls") == "b-exposed":
            fams.setdefault(_family(r["file"]), []).append(r["file"])
    return [{"family": fam, "count": len(files), "files": sorted(files)}
            for fam, files in sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[0]))]


def _config_stem(path: str) -> str:
    return path.replace("\\", "/").split("/")[-1].rsplit(".yaml", 1)[0]


def tracked_data_paths(root: pathlib.Path = ROOT) -> list[str]:
    """git **跟踪**的 `data/` 文件路径（posix 分隔符）。

    必须走 git 而不是 `rglob`：本地残留的未跟踪算例目录会把账单**虚报**成「有归档
    读数」。账单虚报的代价是让裁决以为防线比实际厚。
    """
    proc = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--", "data"],
                          capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"`git ls-files data` 失败（rc={proc.returncode}）："
                           f"{proc.stderr.strip()}")
    return sorted(p for p in proc.stdout.split("\0") if p)


def archived_readings(rows: list[dict], cls: str = "b-exposed",
                      paths: list[str] | None = None) -> list[dict]:
    """class (cls) 里**在仓库有归档读数**的算例 = 翻默认后不再逐位可复现的发表量。

    判据是**目录名逐字等于配置名**（`data/benchmark/ax_macro_tga_legs/<name>/`），
    不做模糊匹配：归档目录常带后缀（`_ofcal`、`_t600`、`__RHO-BLOWUP_t194s_KILLED`），
    那些不是「这条配置的归档」，把它们算进来会把账单读成回忆。

    返回 `[{file, stem, family, archive_dirs, n_files}, ...]`（按文件升序）。
    `archive_dirs` = 命中的归档目录**完整路径**（升序、去重），`n_files` = 这些目录下
    被跟踪的读数文件数。恒等式「账单 ⊆ class (cls) 且每条真的命中目录」由门钉住。
    """
    paths = list(paths) if paths is not None else tracked_data_paths()
    split = [(p, p.split("/")) for p in paths]
    out = []
    for r in rows:
        if r.get("cls") != cls or r.get("parse") != "ok":
            continue
        stem = _config_stem(r["file"])
        # 归档目录 = data/ 下**逐字等于配置名**的目录分量（跳过 `data` 与末级文件名；
        # `enumerate(parts[1:-1])` 的 k 是切片下标，故前缀取到 parts[:k+2]）
        hits = sorted({"/".join(parts[:k + 2]) for _p, parts in split
                       for k, comp in enumerate(parts[1:-1]) if comp == stem})
        if not hits:
            continue
        n_files = sum(1 for p, _parts in split
                      if any(p.startswith(h + "/") or p == h for h in hits))
        out.append({"file": r["file"], "stem": stem, "family": _family(r["file"]),
                    "archive_dirs": hits, "n_files": n_files})
    return sorted(out, key=lambda d: d["file"])


#: 「这句在断言缺省极性」的说法集合（大小写不敏感的英文半 + 原样匹配的中文半）。
#: 口径是**下界**：只认钩子名 ±`_POLARITY_WINDOW` 字内出现的措辞，跨句/换段的断言
#: 抓不到。它的用途不是穷举，而是把 S6 的改写对象从「所有提及」收成「会说反话的提及」。
_POLARITY_PATTERNS = (
    "default off", "defaults off", "default: off", "both default off",
    "off by default", "default is off", "opt-in", "opt in",
    "pending production-family validation", "is false", "== false",
    "缺省 off", "默认 off", "缺省为 off", "缺省即旧", "缺省断言",
    "默认关闭", "缺省关闭", "旧缺省", "历史行为", "不设键", "未设键",
)
_POLARITY_WINDOW = 220


def _polarity_hits(text: str, names: tuple[str, ...],
                   window: int | None = None) -> int:
    """钩子名出现处 ±window 字内是否断言了缺省极性；返回这样的**出现次数**。

    存在理由：翻转后失真的是「这句话说明它是缺省 OFF」，而不是每一次提及。
    把两者混成一个数，S6 的清单就会把**整面记载**全当成待改点位（其中大多数只是在
    叙述某条腿开着哪个钩子）。

    `window=None` ⇒ 每次调用**现读**模块常量 `_POLARITY_WINDOW`。这不是风格选择：
    默认参数在 def 期求值会把窗口烧进函数对象，`polarity_probe()` 那种「改常量做
    膨胀实验」的写法就会静默无效（探针读到旧窗口 ⇒ 假绿）。
    """
    if window is None:
        window = _POLARITY_WINDOW
    n = 0
    for name in names:
        start = 0
        while True:
            k = text.find(name, start)
            if k < 0:
                break
            seg = text[max(0, k - window):k + len(name) + window].lower()
            if any(p in seg for p in _POLARITY_PATTERNS):
                n += 1
            start = k + len(name)
    return n


def _doc_files(root: pathlib.Path) -> list[pathlib.Path]:
    """文档面候选：仓库根的 `*.md` + `docs/` + `tests/docs/`（递归，互不重叠）。"""
    out: list[pathlib.Path] = []
    base = root / "CONTRIBUTING.md"
    if base.is_file():
        out.append(base)
    for top in ("docs", "tests/docs"):
        d = root / top
        if d.is_dir():
            out.extend(sorted(d.rglob("*.md")))
    return out


def default_text_sites(root: pathlib.Path = ROOT,
                       names: tuple[str, ...] = SPEED_HOOKS + (TIME_HOOK,)) -> list[dict]:
    """三枚拖曳钩子的**声明面** = 代码（src/tests/scripts 的 `*.py`）+ 文档（`*.md`）。

    存在理由：本仓对翻默认的规矩是「加载器文案必须随缺省翻转改写」（§13 S6），
    而漏改的那半不会让任何测试变红——它只会让日志开始说反话（「缺席 = 旧缺省」的
    INFO 在翻转后变成谎言）。这里把点位数出来，不替人回忆。

    **文档面在射程内是本轮补的缺口**：`CONTRIBUTING.md` / `docs/` / `tests/docs/` 里写的
    「Both default OFF」「缺省 OFF」在翻转后同样变成反话，而它比日志更难发现
    （没有人会在跑算例前重读一遍记载）。`*.py` 与 `*.md` 两次扫描的 glob 互斥，
    故不存在同一文件计两遍。yaml 不在此面内——由 census 自己按解析数。

    **提及 ≠ 会说反话**：`total` 是钩子名出现的次数，其中只有一部分旁边真的断言了
    缺省极性（`polarity`，见 `_polarity_hits`）⇒ S6 的**改写对象**是 `polarity` 那一层，
    `total` 只是定位表。

    返回 `[{file, role, counts: {name: n}, total, polarity}, ...]`（按文件升序）。
    `role` 按顶层目录判定：`src` → solver/loader（`_config_loader.py` 单列 loader）、
    `tests` → test、`scripts` → instrument、文档面 → docs。
    """
    roles = {"src": "solver", "tests": "test", "scripts": "instrument"}
    out = []
    for top in ("src", "tests", "scripts"):
        base = root / top
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*.py")):
            rel = f.relative_to(root).as_posix()
            text = f.read_text(encoding="utf-8", errors="replace")
            counts = {n: text.count(n) for n in names}
            if not any(counts.values()):
                continue
            role = roles[top]
            if top == "src" and f.name == "_config_loader.py":
                role = "loader"
            out.append({"file": rel, "role": role, "counts": counts,
                        "total": sum(counts.values()),
                        "polarity": _polarity_hits(text, names)})
    for f in sorted(_doc_files(root)):
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8", errors="replace")
        counts = {n: text.count(n) for n in names}
        if any(counts.values()):
            out.append({"file": rel, "role": "docs", "counts": counts,
                        "total": sum(counts.values()),
                        "polarity": _polarity_hits(text, names)})
    return sorted(out, key=lambda d: d["file"])


def polarity_probe(root: pathlib.Path = ROOT) -> dict[str, dict]:
    """两支**反向**篡改探针 + 基线，把「极性口径」的两种死法做成常驻可复跑读数。

    存在理由 = 本仓规矩「判决探针必须落在版本控制里」（`_tmp/` 被 gitignore，
    报告里写「可复现探针：_tmp/x.py」= 清理即蒸发）。第 8 腿的五条极性判据里，
    单向自检只能抓一种失配：

    - `dead`（口径死亡）：清空 `_POLARITY_PATTERNS` ⇒ 极性读数归零，门里
      「全局 > 0 / loader > 0 / docs 存在点位」三条活性判据必须**同时**变假。
    - `inflated`（口径膨胀）：词表换成命中一切 + 窗口放到全文件 ⇒ 每个点位的
      断言数 == 提及数。此时那三条活性判据**照样为真**（极性读数反而比基线大），
      只有「两层不得塌成一层」变假 ⇒ 证明两组判据职责不重叠，不是同一件事的两行。

    跑的是模块全局（词表按调用期读取、窗口经 `_polarity_hits(window=None)` 现读），
    `finally` 无条件还原 ⇒ 同进程内后续读数不受本探针影响。
    """
    keep = (_POLARITY_PATTERNS, _POLARITY_WINDOW)
    out: dict[str, dict] = {}
    try:
        for mode, (pats, win) in (("baseline", keep),
                                  ("dead", ((), keep[1])),
                                  ("inflated", (("e",), 10 ** 6))):
            globals()["_POLARITY_PATTERNS"] = pats
            globals()["_POLARITY_WINDOW"] = win
            sites = default_text_sites(root)
            out[mode] = {
                "mentions": sum(s["total"] for s in sites),
                "polarity": sum(s["polarity"] for s in sites),
                "polarity_files": len([s for s in sites if s["polarity"]]),
                "loader_polarity": sum(s["polarity"] for s in sites
                                       if s["role"] == "loader"),
                "docs_have_polarity": any(s["polarity"] for s in sites
                                          if s["role"] == "docs"),
                "layers_distinct": any(s["polarity"] < s["total"] for s in sites),
            }
    finally:
        globals()["_POLARITY_PATTERNS"], globals()["_POLARITY_WINDOW"] = keep
    return out


def surface_probe(root: pathlib.Path = ROOT) -> dict[str, dict]:
    """文档半的三条篡改探针 + 基线，落成常驻读数（存在理由同 `polarity_probe`）。

    第 8 腿的文档半有**三条**守卫，各自抓一种「记载面失效」的形态；探针逐条把它们
    打成该红的样子，证明守卫不是装饰：

    - `docs_empty`：文档认领清空 ⇒ **角色集合里 `docs` 消失**（抓「文档面整段掉出
      射程」——本轮补的那个缺口如果哪天被删回去）。
    - `py_in_docs`：把一个**代码面已认领**的 `*.py` 塞进文档认领 ⇒ 同一文件计两次
      **且**角色↔后缀错配（抓「代码/文档两套 glob 串口径」）。
    - `no_root_guide`：只认 `docs/**` 而不认仓库根指引 ⇒ `CONTRIBUTING.md` 掉出认领表
      （抓「记载面迁移位置」；此时 `docs` 角色仍活着 ⇒ 与 `docs_empty` 可区分，
      两条守卫不重叠）。

    替换的是模块全局 `_doc_files`（`default_text_sites` 在调用期按名解析），
    `finally` 无条件还原。`code_mentions` 在四种模式下必须**逐字相同**——它是
    「本探针只动文档半」的自证，缺它则整张表可被口径整体漂移冒充。
    """
    keep = globals()["_doc_files"]
    real = keep(root)
    tampered = (root / "src" / "LBM" / "config" / "_config_loader.py").resolve()

    def docs_empty(_root):
        return []

    def py_in_docs(_root):
        return list(real) + [tampered]

    def no_root_guide(_root):
        return [f for f in real if f.name != "CONTRIBUTING.md"]

    out: dict[str, dict] = {}
    try:
        for mode, fn in (("baseline", keep), ("docs_empty", docs_empty),
                        ("py_in_docs", py_in_docs), ("no_root_guide", no_root_guide)):
            globals()["_doc_files"] = fn
            sites = default_text_sites(root)
            files = [s["file"] for s in sites]
            # 认领 = 文档面**射程**里有仓库根指引，而不是「它恰好提及了钩子」。
            # CONTRIBUTING.md 已瘦身成规则清单、不再逐个提钩子名，但根指引仍在扫描面上
            # 这条不变量仍然成立（no_root_guide 探针靠的正是它）。
            surface = {f.relative_to(root).as_posix() for f in fn(root)}
            out[mode] = {
                "mentions": sum(s["total"] for s in sites),
                "code_mentions": sum(s["total"] for s in sites if s["role"] != "docs"),
                "docs_mentions": sum(s["total"] for s in sites if s["role"] == "docs"),
                "files": len(files),
                "has_docs_role": any(s["role"] == "docs" for s in sites),
                "agents_claimed": "CONTRIBUTING.md" in surface,
                "dup_files": len(files) - len(set(files)),
                "suffix_mismatch": sum(1 for s in sites
                                      if (s["role"] == "docs")
                                      != s["file"].endswith(".md")),
            }
    finally:
        globals()["_doc_files"] = keep
    return out


def reconcile_axisym_marker(rows: list[dict]) -> dict[str, int]:
    """把「按文本数 axisym」与「按解析数 axisym」对账到 0 差。

    存在理由（不是假设出来的口径问题）：本仓 yaml 迁移工具刻意做**逐行文本外科**、
    保留 `name      :` 的手工列对齐 ⇒ 一批配置写的是 `axisym    : true`。
    `grep "axisym: true"` 数到 133 而解析数到 153，差的全部来源就是这 20 条；
    其中含 `thick_particle_ax*` / `compare_ax_pyrolysis` / `_vv_darcy_scan_base` /
    `ax_strict_conservation` 等生产与验收主力 ⇒ 按文本数 ax 会系统性漏掉它们。

    返回四个互斥桶（exact / spaced / not-true / no-key），恒等式：
    `exact + spaced == 解析 True 数`，`not-true == 解析 False 数`，
    `no-key == 总数 − 解析 True − 解析 False`。
    """
    exact = spaced = not_true = no_key = 0
    parsed_true = parsed_false = 0
    for f in sorted(CONFIG_DIR.rglob("*.yaml")):
        text = f.read_text(encoding="utf-8-sig", errors="replace")
        lines = [l for l in text.splitlines() if "axisym" in l
                 and not l.lstrip().startswith("#")]
        row = next((r for r in rows
                    if r["file"] == str(f.relative_to(ROOT))), None)
        if row is None or row.get("parse") != "ok":
            continue
        if row["ax_src"].startswith("axisym"):
            if row["ax"]:
                parsed_true += 1
            else:
                parsed_false += 1
        if any("axisym: true" in l for l in lines):
            exact += 1
        elif any(re.search(r"axisym\s*:\s*true", l) for l in lines):
            spaced += 1
        elif lines:
            not_true += 1
        else:
            no_key += 1
    return {"exact": exact, "spaced": spaced, "not-true": not_true,
            "no-key": no_key, "parsed-true": parsed_true,
            "parsed-false": parsed_false}


def main(argv: list[str]) -> int:
    rows = scan()
    bad = [r for r in rows if r["parse"] != "ok"]
    if bad:
        print(f"!! parse 失败/非映射 {len(bad)} 个: "
              + ", ".join(r["file"] for r in bad[:5]))
    ok = [r for r in rows if r["parse"] == "ok"]
    print(f"configs/*.yaml（递归）= {len(ok) + len(bad)} 个，可解析 {len(ok)} 个")

    buckets: dict[str, list[dict]] = {}
    for r in ok:
        buckets.setdefault(r["cls"], []).append(r)
    print("\n分类计数（翻默认的成本就写在 class b 那一行）")
    for cls in ("a-armed-explicit", "b-exposed", "c-pinned-off",
                "ax-no-drag", "not-ax"):
        print(f"  {cls:18s} = {len(buckets.get(cls, [])):3d}")

    print("\nclass (a) 已显式武装（速度口径）:")
    for r in buckets.get("a-armed-explicit", []):
        print(f"  {r['file']:58s} seed={r['seed']!s:5s} axis={r['axis']!s:5s} "
              f"expint={r['expint']!s}")
    print("\nclass (c) 显式钉 OFF（翻默认时必须逐个摘）:")
    for r in buckets.get("c-pinned-off", []):
        print(f"  {r['file']:58s} seed={r['seed']!s} axis={r['axis']!s}")

    checklist = pin_checklist(rows)
    n_b = len(buckets.get("b-exposed", []))
    print(f"\nclass (b) 暴露面按算例族归并（{n_b} 条 / {len(checklist)} 族）:")
    for item in checklist:
        print(f"  {item['count']:3d}  {item['family']}")
    assert sum(i["count"] for i in checklist) == n_b, "族归并漏条/双计 = 账单不可信"

    if "--emit-pin-list" in argv:
        print("\n== class (b) 逐条清单（翻默认时的钉位/重跑对象）==")
        for item in checklist:
            print(f"  [{item['count']}] {item['family']}")
            for f in item["files"]:
                print(f"      {f}")

    paths = tracked_data_paths()
    bill = archived_readings(rows, paths=paths)
    bill_a = archived_readings(rows, cls="a-armed-explicit", paths=paths)
    by_fam: dict[str, list[dict]] = {}
    for b in bill:
        by_fam.setdefault(b["family"], []).append(b)
    print(f"\nclass (b) 的**读数级**账单（{n_b} 条暴露面里，仓库里有归档读数的）= "
          f"{len(bill)} 条 / {sum(b['n_files'] for b in bill)} 个跟踪读数文件")
    # 位中性那一侧也数：class (a) 的落盘归档 = S1「逃生舱逐位复现」的唯一磁盘对象。
    interp = ("⇒ 翻默认不碰任何已落盘的归档读数，逐位风险全部在 class (b)"
              if not bill_a else
              "⇒ 这些才是翻默认后仍可逐位复现的对象，S1 的逃生舱腿应从这边选")
    print(f"  class (a) 已武装存量的落盘归档 = {len(bill_a)} 条 / "
          f"{sum(b['n_files'] for b in bill_a)} 个跟踪读数文件（{interp}）")
    for fam, items in sorted(by_fam.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n_files = sum(i["n_files"] for i in items)
        print(f"  {len(items):3d} 条  {fam:24s} 归档文件 {n_files:5d}")
        if "--emit-pin-list" in argv:
            for i in items:
                print(f"        {i['stem']:44s} {i['n_files']:3d}  {i['archive_dirs'][0]}")

    sites = default_text_sites()
    per_name = {n: sum(s["counts"][n] for s in sites) for n in SPEED_HOOKS + (TIME_HOOK,)}
    roles: dict[str, int] = {}
    for s in sites:
        roles[s["role"]] = roles.get(s["role"], 0) + 1
    code = [s for s in sites if s["role"] != "docs"]
    docs = [s for s in sites if s["role"] == "docs"]
    print(f"\n缺省文案/断言面（翻默认时必须同步改写的点位，S6 的静态半）："
          f"{len(sites)} 个文件 / {sum(s['total'] for s in sites)} 次出现")
    print(f"  代码面 `*.py`   = {len(code)} 文件 / {sum(s['total'] for s in code)} 次"
          f"（改缺省值本身 + 断言）")
    print(f"  文档面 `*.md`   = {len(docs)} 文件 / {sum(s['total'] for s in docs)} 次"
          f"（翻转后会说反话的记载；不翻转则不动）")
    pol = [s for s in sites if s["polarity"]]
    print(f"  其中**真在断言缺省极性**的点位（S6 的实际改写对象，口径 = 钩子名旁 ±"
          f"{_POLARITY_WINDOW} 字内出现「default OFF / 缺省 OFF / opt-in / is False / "
          f"历史行为」等说法）= {sum(s['polarity'] for s in sites)} 处 / "
          f"{len(pol)} 文件；剩下的提及只是叙述某条腿开了哪个钩子，翻转不动它")
    for tag, sel in (("代码", code), ("文档", docs)):
        k = sum(s["polarity"] for s in sel)
        print(f"    {tag}面：{k} 处断言 / {len([s for s in sel if s['polarity']])} 文件"
              f"（占该面提及的 {k}/{sum(s['total'] for s in sel)}）")
    for n, c in per_name.items():
        print(f"  {n:22s} 出现 {c:3d} 次")
    print("  按角色分文件数：" + ", ".join(f"{k}={v}" for k, v in sorted(roles.items())))
    if "--emit-pin-list" in argv:
        for s in sites:
            print(f"    {s['total']:3d} 次提及 / {s['polarity']:3d} 处断言缺省"
                  f"  [{s['role']:11s}] {s['file']}")

    if "--probe-polarity" in argv:
        # 极性口径的两种死法（版本控制里的篡改探针，替代一次性 _tmp 脚本）。
        print("\n极性口径双向篡改探针（门的判别力读数，不是语料读数）")
        pr = polarity_probe()
        base, dead, inf = pr["baseline"], pr["dead"], pr["inflated"]
        print(f"  {'mode':10s} {'提及':>6s} {'断言':>6s} {'断言文件':>8s} "
              f"{'loader断言':>10s} {'docs有断言':>10s} {'两层分明':>8s}")
        for mode, d in (("baseline", base), ("dead", dead), ("inflated", inf)):
            print(f"  {mode:10s} {d['mentions']:6d} {d['polarity']:6d} "
                  f"{d['polarity_files']:8d} {d['loader_polarity']:10d} "
                  f"{str(d['docs_have_polarity']):>10s} {str(d['layers_distinct']):>8s}")
        print(
            "  判读：dead 三条活性腿同假 = 口径死亡可抓；inflated 三条仍真而"
            "「两层分明」为假 = 口径膨胀只有塌层那条能抓 ⇒ 两组职责不重叠")

    if "--probe-surface" in argv:
        # 文档半三条守卫的篡改探针（同上一条的存在理由：判决探针进版本控制）。
        print("\n文档面三条守卫的篡改探针（门的判别力读数，不是语料读数）")
        sp = surface_probe()
        print(f"  {'mode':14s} {'提及':>6s} {'代码半':>7s} {'文档半':>7s} {'文件':>5s} "
              f"{'有docs角色':>10s} {'AGENTS在册':>10s} {'重复文件':>8s} {'角色错配':>8s}")
        for mode, d in sp.items():
            print(f"  {mode:14s} {d['mentions']:6d} {d['code_mentions']:7d} "
                  f"{d['docs_mentions']:7d} {d['files']:5d} "
                  f"{str(d['has_docs_role']):>10s} {str(d['agents_claimed']):>10s} "
                  f"{d['dup_files']:8d} {d['suffix_mismatch']:8d}")
        print("  判读：docs_empty 抓「文档面整段掉出射程」（角色消失）；"
              "py_in_docs 同时给重复文件与角色↔后缀错配（两套 glob 串口径）；"
              "no_root_guide 只让 CONTRIBUTING.md 掉出而 docs 角色仍活 ⇒ 与 docs_empty 可区分"
              "⇒ 三条守卫职责不重叠")
        print("  不变式：四种 mode 的「代码半」必须逐字相同（本探针只动文档半）")

    exp = [r for r in ok if r["expint"] is True]
    print(f"\n时间积分钩子显式 true 的算例 = {len(exp)}（当前缺省 OFF）")

    rec = reconcile_axisym_marker(rows)
    closes = (rec["exact"] + rec["spaced"] == rec["parsed-true"]
              and rec["not-true"] == rec["parsed-false"]
              and rec["exact"] + rec["spaced"] + rec["not-true"] + rec["no-key"]
              == rec["parsed-true"] + rec["parsed-false"] + rec["no-key"])
    print("\nax 判据的文本/解析对账（本仪器的轴对称识别走解析，这里只证明文本口径为何不够）")
    print(f"  逐字 `axisym: true`          = {rec['exact']:3d}")
    print(f"  列对齐 `axisym    : true`    = {rec['spaced']:3d}"
          f"   ← 裸 grep 的 133-vs-153 差全部来自这里")
    print(f"  含 axisym 但值非 true        = {rec['not-true']:3d}"
          f"   (解析 False = {rec['parsed-false']})")
    print(f"  无 axisym 键                 = {rec['no-key']:3d}")
    print(f"  解析 True                    = {rec['parsed-true']:3d}"
          f"   ⇒ 对账{'闭合' if closes else '**不闭合：文本口径另有未知漏源**'}")

    if "--text-compare" in argv:
        print("\n== 反例对照：为什么必须读解析后的键 ==")
        g_all, g_top, g_comment = _text_scan()
        n_seed_true = sum(1 for r in ok if r.get("seed") is True)
        n_a = len(buckets.get("a-armed-explicit", []))
        print(f"  递归文本命中键名的文件（含注释）  = {g_all:3d}")
        print(f"  其中只在**注释**里出现的文件      = {g_comment:3d}"
              f"   ← 非递归/裸 grep 会把它算成一次武装")
        print(f"  非递归 glob（configs/*.yaml）命中 = {g_top:3d}"
              f"   ← 静默漏掉整个 configs/studies/（{g_all - g_top} 条）")
        print(f"  yaml 解析后 seed=true 的算例       = {n_seed_true:3d}")
        print(f"  其中落在「已武装 Darcy 拖曳」面上  = {n_a:3d}"
              f"   ← 差值 = 键写了但阻力不在（A9 同族）")
    return 0


def _text_scan() -> tuple[int, int, int]:
    """返回 (递归命中键名的文件数, 其中顶层 configs/ 且非注释的, 只在注释里出现的)。"""
    pat = re.compile(r"dragSeedCompensation")
    hit_all, comment_only, top = set(), set(), 0
    for f in CONFIG_DIR.rglob("*.yaml"):
        commented = active = 0
        for line in f.read_text(encoding="utf-8").splitlines():
            if not pat.search(line):
                continue
            if line.lstrip().startswith("#"):
                commented += 1
            else:
                active += 1
        if active or commented:
            hit_all.add(str(f.relative_to(ROOT)))
        if commented and not active:
            comment_only.add(str(f.relative_to(ROOT)))
        if active and f.parent == CONFIG_DIR:
            top += 1
    return len(hit_all), top, len(comment_only)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
