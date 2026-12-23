"""`tests/harness.py` 的合约门 —— 它收敛掉的两类缺陷不许长回来。

这个文件存在的理由是三件**已经发生过**的事，而不是风格偏好：

1. **`sys.path.insert(0, "src")` 是 cwd 相对的。** 在仓库根跑 pytest 时它正常，
   换个工作目录（`cd tests && pytest`、IDE runner、`--rootdir`）就静默失效，
   表现为 "No module named LBM"，而没人会先怀疑那行 path。
2. **`Path(__file__).resolve().parents[2]` 把文件深度写死。** 模块往下一层挪
   （`tests/core/deep/`）仓库根就悄悄变成 `tests/`。同一个意图在 43 个文件里
   有 15 种写法，其中两种是上面这两种错法。
3. **`pytest.mark.axisym` 从未注册。** 它只出现在一个文件上，`-m axisym`
   既不是"跑 ax 道"也不是报错，而是**静默选空集** —— 看着像"全过了"。

前两条由 `add_path()` 收口（模块只写 `add_path("src")`，绝对路径、幂等），
第三条由"每个用到的 mark 必须注册"的扫描收口。三条都自带活性腿：把坏写法喂给
同一个扫描函数必须红（AGENTS：门要有牙）。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tests.harness import REPO, SRC, TESTS, add_path

pytestmark = [pytest.mark.regression]

# pytest 自带、不需要注册的 mark。
_BUILTIN_MARKS = {
    "parametrize", "skip", "skipif", "xfail", "usefixtures", "filterwarnings",
    "tryfirst", "trylast", "no_cover",
}


def _test_sources() -> list[Path]:
    """tests/ 下的模块，排除本文件自己（它的 docstring 里就有反例字面量）。"""
    me = Path(__file__).resolve()
    return sorted(p for p in TESTS.rglob("*.py")
                  if "__pycache__" not in p.parts and p.name != "conftest.py"
                  and p.resolve() != me)


def _read(p: Path) -> str:
    # utf-8-sig: 早期的两个模块带 BOM，ast.parse 会直接抛 SyntaxError。
    return p.read_text(encoding="utf-8-sig")


def _relative_path_literals(src: str, path: Path) -> list[tuple[int, str]]:
    """`sys.path.insert/append` 里出现**相对字面量**的位置。

    只看 AST 里的 str 常量：写在三引号模板字符串里的 `sys.path.insert(0, "{root}")`
    是生成给子进程的源码，不是本进程的 path 操作，不该被抓。
    """
    bad: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr in {"insert", "append"}
                and isinstance(fn.value, ast.Attribute) and fn.value.attr == "path"
                and isinstance(fn.value.value, ast.Name) and fn.value.value.id == "sys"):
            continue
        args = [a for a in node.args[1:] if isinstance(a, ast.Constant)
                and isinstance(a.value, str)]
        for a in args:
            if not Path(a.value).is_absolute():
                bad.append((node.lineno, a.value))
    return bad


def _module_level_path_edits(src: str) -> list[int]:
    """列 0 上的 `sys.path.*` 调用行号（conftest 之外的都该走 add_path）。"""
    rows = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and node.col_offset == 0:
            txt = ast.unparse(node.func)
            if txt in {"sys.path.insert", "sys.path.append"}:
                rows.append(node.lineno)
    return sorted(rows)


def _marks_used(src: str) -> set[str]:
    return set(re.findall(r"pytest\.mark\.([A-Za-z_]\w*)", src))


def _registered_marks() -> set[str]:
    import tomllib

    cfg = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return {m.split(":")[0].strip()
            for m in cfg["tool"]["pytest"]["ini_options"]["markers"]}


# ── 合约 ────────────────────────────────────────────────────────────────


def _disables_offline_cache(src: str) -> int:
    """`ti.init(..., offline_cache=False)` 的调用个数（AST，注释/文档串不算）。"""
    n = 0
    for node in ast.walk(ast.parse(src)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "init"):
            continue
        for kw in node.keywords:
            if (kw.arg == "offline_cache" and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False):
                n += 1
    return n


def test_fast_lane_modules_do_not_disable_the_offline_cache() -> None:
    """默认道模块不许关离线缓存 —— 关掉就等于每次重跑都重新编译。

    实测（taichi 1.7.4，本机，2026-12-01，同一模块连跑两次）：

        test_smoke_ax_drho                  67.2 s -> 18.3 s   (-73 %)
        test_fluid_radiation_surface_parity 62.4 s -> 20.2 s   (-68 %)
        test_trange_linear_map_2d           29.9 s -> 11.9 s   (-60 %)
        test_trange_linear_map_3d          >200 s -> 80.1 s   (冷 JIT 占大头)

    也就是说：`offline_cache=False` 的代价不是一次，而是**每次**。整个套件里 500+
    个模块都开着缓存，只有 12 个（全是 slow 模块，跑得少）关着 —— 默认道里一个都
    不该再有。慢道模块保留豁免：它们本来就不天天跑。
    """
    offenders = []
    for p in _test_sources():
        src = _read(p)
        if _disables_offline_cache(src) == 0:
            continue
        if "pytest.mark.slow" in src:      # 整个模块都在慢道：豁免
            continue
        offenders.append(f"{p.relative_to(REPO).as_posix()}"
                         f" ({_disables_offline_cache(src)} site(s))")
    assert not offenders, (
        "默认道模块关了离线缓存（每次重跑都要重编译，实测 1.6–3.7× 慢）:\n  "
        + "\n  ".join(offenders))


def test_harness_constants_point_into_this_repo() -> None:
    assert REPO == TESTS.parent == SRC.parent, (REPO, SRC, TESTS)
    assert all(p.is_dir() for p in (REPO, SRC, TESTS))


def test_add_path_is_absolute_and_idempotent() -> None:
    import sys

    first = add_path("src")
    before = list(sys.path)
    add_path("src")
    assert sys.path == before, "重复 add_path 不该再往 sys.path 里塞一份"
    assert first.is_absolute(), first
    assert str(first) in sys.path


def test_no_relative_sys_path_literals() -> None:
    """相对字面量只在这个进程的 cwd 下成立 —— 换目录就静默坏掉。"""
    offenders = []
    for p in _test_sources():
        for line, lit in _relative_path_literals(_read(p), p):
            offenders.append(f"{p.relative_to(REPO).as_posix()}:{line} -> {lit!r}")
    assert not offenders, (
        "相对 sys.path 字面量（改用 from tests.harness import add_path）:\n  "
        + "\n  ".join(offenders))


def test_module_level_path_edits_go_through_the_harness() -> None:
    """模块级 path 操作只允许出现在 conftest（唯一合法的引导点）。"""
    offenders = []
    for p in _test_sources():
        for line in _module_level_path_edits(_read(p)):
            offenders.append(f"{p.relative_to(REPO).as_posix()}:{line}")
    assert not offenders, (
        "模块级 sys.path 操作（改用 add_path(...)）:\n  " + "\n  ".join(offenders))


def test_every_pytest_mark_is_registered() -> None:
    """未注册的 mark 不会报错，只会让 `-m <name>` 静默选空集。"""
    registered = _registered_marks() | _BUILTIN_MARKS
    seen: dict[str, set[str]] = {}
    for p in _test_sources():
        for m in _marks_used(_read(p)):
            seen.setdefault(m, set()).add(p.relative_to(REPO).as_posix())
    unknown = {m: sorted(v)[:3] for m, v in seen.items() if m not in registered}
    assert not unknown, (
        "未注册的 pytest mark（要么删、要么进 pyproject 的 markers）: "
        f"{unknown}")


# ── 活性腿：扫描函数自己必须能红 ────────────────────────────────────────


def test_the_scanners_have_teeth() -> None:
    """喂坏样本给上面两条扫描 —— 不红就说明门是假的（AGENTS 的活性要求）。"""
    src = "import sys\nsys.path.insert(0, 'src')\n"
    assert _relative_path_literals(src, REPO) == [(2, "src")]

    # 绝对路径不该被误报
    src_ok = f"import sys\nsys.path.insert(0, r'{REPO / 'src'}')\n"
    assert _relative_path_literals(src_ok, REPO) == []

    # 三引号模板里的同一行是「生成给子进程的源码」，不算本进程的 path 操作
    template = 'PROBE = """\nimport sys\nsys.path.insert(0, "{root}")\n"""\n'
    assert _relative_path_literals(template, REPO) == []

    assert _module_level_path_edits("import sys\nsys.path.insert(0, '/x')\n") == [2]
    assert _module_level_path_edits("import sys\ndef f():\n    sys.path.insert(0, '/x')\n") == []

    assert _marks_used("import pytest\npytestmark = pytest.mark.typo\n") == {"typo"}

    # 离线缓存扫描：真调用算，注释里那句不算（harness.py 自己的 docstring 就有一句）
    assert _disables_offline_cache(
        "import taichi as ti\nti.init(arch=ti.cpu, offline_cache=False)\n") == 1
    assert _disables_offline_cache(
        '"""跑 ti.init(arch=ti.cpu, offline_cache=False) 会慢"""\n') == 0
    assert _disables_offline_cache(
        "import taichi as ti\nti.init(arch=ti.cpu, offline_cache=True)\n") == 0
