"""死调用面扫描器：找出调用了求解器上**已不存在**的方法的脚本/示例。

为什么需要它
------------
仓内有一条已被记录的事故链：「三个测试全是 `__main__` 脚本、零 pytest 覆盖」
⇒ 一次默认翻转就让全部工况 NaN 而门全绿。本脚本处理同一族的另一半：
**仪器本身腐坏**。 审计发现
`scripts/probe/ax_scalar_tracer_flush_probe.py` 调用了早已删除的
`set_scalar_stream_mode`，每次 `build()` 都抛 `ValueError` —— 它没有任何
pytest 覆盖，所以坏了没人知道。

口径
----
* 用**活对象**取 API：构造求解器后沿 MRO 收集全部属性名，三种格式都收，
  任何一个格式还留着就算「不是死调用」。
* 只在**确实持有求解器**的变量上判定：变量名命中 `solver_vars`，或右侧是
  三种构造器之一。避免把 `np.mean(...)` 之类误报。
* 白名单吸收 `os/sys/np/ti/log/pathlib/json/csv/Path/...` 的属性访问。
* AST 扫描，不 import、不执行目标脚本。

判据
----
`call surface` 必须为空。任何命中都要么修脚本、要么删脚本、要么把该 API 恢复；
**不要**为了让扫描器变绿去放宽白名单。

用法
----
    python scripts/experiments/scan_dead_solver_calls.py            # 全仓
    python scripts/experiments/scan_dead_solver_calls.py src tests   # 指定子树
"""
from __future__ import annotations

import ast
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

SOLVER_VARS = {
    "s", "sb", "solver", "sim", "lb", "self", "model", "m", "case",
    "s1", "s2", "s3", "solver2", "lbm",
}
CTORS = {"LBM2DAxialSolver", "LBM2DSolver", "LBM3DSolver"}

# attributes that belong to the standard library / third-party modules
WHITELIST = set("""
encode decode read write close open readlines writelines format keys values
items append extend update pop popitem get setdefault copy deepcopy sort
reverse index count insert remove clear startswith endswith split rsplit
splitlines join strip lstrip rstrip replace upper lower title capitalize
find rfind partition rpartition zfill ljust rjust center isdigit isalpha
isupper islower isspace real imag conjugate astype tolist reshape flatten
ravel squeeze sum mean std var min max argmin argmax any all round floor
ceil sqrt exp log log10 log2 sin cos tan asin acos atan atan2 sinh cosh tanh
hypot degrees radians isnan isinf isfinite sign abs pow fabs mod divmod
clip concatenate stack vstack hstack diff cumsum prod ptp argsort take
put repeat tile diagonal trace linalg det inv solve norm dot outer inner
matmul t transpose reshape ravel fill zeros ones full arange linspace
logspace eye identity asarray array asscalar broadcast_to meshgrid
splitlines print write writelines flush read readline seek tell name with_name
stem with_suffix parent mkdir exists is_file is_dir unlink rename replace
mkdir rmdir glob rglob iterdir resolve absolute samefile stat chmod
mkdir open_text write_text read_text read_bytes write_bytes
append extend update flush join parse safe_load dump dumps loads
lower_case upper_case getcwd chdir environ environb
call run start stop wait join is_alive
debug info warning error critical exception addHandler removeHandler
setLevel getEffectiveLevel
group groups groupdict start end span fullmatch match search sub subn findall finditer
""".split())


def _dynamically_attached_attrs() -> set[str]:
    """`self.X = ...` assignment targets across `src/` -- attributes that ARE
    live API but are attached by setters (e.g. `TS_darcy_udf_np` in
    `set_darcy_udf`), so a freshly-constructed solver never shows them in its
    MRO.  Without this the scanner reports phantom dead calls for exactly the
    attributes the UDF campaign reads back in its numpy oracles."""
    import ast as _ast

    src_root = os.path.join(_ROOT, "src")
    names: set[str] = set()
    for dirpath, _, files in os.walk(src_root):
        for f in files:
            if not f.endswith(".py"):
                continue
            try:
                tree = _ast.parse(open(os.path.join(dirpath, f),
                                       encoding="utf-8").read())
            except (OSError, SyntaxError):
                continue
            for node in _ast.walk(tree):
                targets: list[_ast.AST] = []
                if isinstance(node, _ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, (_ast.AnnAssign, _ast.AugAssign)):
                    targets = [node.target]
                elif isinstance(node, _ast.NamedExpr):
                    targets = [node.target]
                for tgt in targets:
                    if (isinstance(tgt, _ast.Attribute)
                            and isinstance(tgt.value, _ast.Name)
                            and tgt.value.id == "self"):
                        names.add(tgt.attr)
    return names


def solver_api() -> set[str]:
    """Attribute names reachable on any of the three live solver classes."""
    names: set[str] = set()
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=False)
    from LBM.LBM2D import LBM2DSolver
    from LBM.LBM3D import LBM3DSolver
    from LBM.LBM_ax import LBM2DAxialSolver

    for cls in (LBM2DAxialSolver, LBM2DSolver, LBM3DSolver):
        for klass in cls.__mro__:
            names.update(vars(klass).keys())
            names.update(dir(klass))
    # attributes attached at runtime by setters (UDF numpy twins etc.)
    names.update(_dynamically_attached_attrs())
    return names


def _assign_is_solver_value(val: ast.AST) -> bool | None:
    """Classify an assignment's RHS as solver / not-solver / unknown.

    Positive: a CTOR name (``s = LBM2DSolver(...)`` or the class object itself).
    Negative: a THIRD-PARTY attribute constructor -- ``argparse.ArgumentParser()``,
    ``sub.add_parser(...)`` -- which is what an argparse CLI in this repo looks like.
    The name heuristic alone used to swallow those: ``s = sub.add_parser("shapes")``
    then made every ``s.add_argument(...)`` a phantom solver dead call.
    """
    if isinstance(val, ast.Call):
        if isinstance(val.func, ast.Name):
            return val.func.id in CTORS or None
        if isinstance(val.func, ast.Attribute):
            return False
        return None
    if isinstance(val, ast.Name):
        return val.id in CTORS or None
    if isinstance(val, ast.Attribute):
        return False
    return None


def _is_solver_var(tree: ast.AST) -> set[str]:
    """Variable names that hold a solver in this module."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                names: list[str] = []
                if isinstance(tgt, ast.Name):
                    names = [tgt.id]
                elif isinstance(tgt, ast.Tuple):
                    names = [e.id for e in tgt.elts if isinstance(e, ast.Name)]
                for nm in names:
                    val = node.value
                    vals = (list(val.elts) if isinstance(val, (ast.List, ast.Tuple))
                            else [val])
                    verdicts = [_assign_is_solver_value(v) for v in vals]
                    if any(v is True for v in verdicts):
                        found.add(nm)
                    elif any(v is False for v in verdicts):
                        # a third-party constructor: never a solver, name heuristic
                        # cannot override direct evidence
                        continue
                    elif nm in SOLVER_VARS:
                        found.add(nm)
    return found - _locally_typed_vars(tree)


def _annotation_class_names(ann: ast.AST) -> set[str]:
    """Every class-ish name mentioned in an annotation (``X | None`` included)."""
    names: set[str] = set()
    for node in ast.walk(ann):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def _locally_typed_vars(tree: ast.AST) -> set[str]:
    """Names whose annotation names a class defined **in this very module**.

    为什么需要：``SOLVER_VARS`` 里有 ``lbm``，而 instrumentation 脚本常用
    ``lbm: LbmLeg | None`` 这样的本地数据类作形参 —— 于是
    ``scripts/experiments/compare_park_macro_tga_scan.py`` 的 ``lbm.metrics()``
    （``LbmLeg.metrics`` 就定义在本文件第 287 行）被当成求解器死调用。那是**误报**，
    而门的要求是「误报要用更精确的判定解决，不许放宽白名单」。

    判定用的是**比变量名更强的直接证据**：被注解为本模块内定义的类 ⇒ 接收者不可能是
    求解器（三个求解器类都不在本文件里定义）。这与 ``_assign_is_solver_value`` 里
    「第三方构造器的反面证据压过变量名启发式」同一手法，不引入任何按名字豁免。
    """
    local_classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    if not local_classes:
        return set()

    found: set[str] = set()

    def consider(name: str | None, ann: ast.AST | None) -> None:
        if name and ann is not None and _annotation_class_names(ann) & local_classes:
            found.add(name)

    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            consider(node.target.id, node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in (list(getattr(args, "posonlyargs", [])) + list(args.args)
                        + list(args.kwonlyargs)):
                consider(arg.arg, arg.annotation)
    return found


def scan(paths: list[str], api: set[str]) -> list[tuple[str, int, str, str]]:
    hits: list[tuple[str, int, str, str]] = []
    for base in paths:
        root = os.path.join(_ROOT, base) if not os.path.isabs(base) else base
        files = ([root] if os.path.isfile(root)
                 else [os.path.join(d, f)
                       for d, _, fs in os.walk(root) for f in fs
                       if f.endswith(".py")])
        for path in sorted(files):
            try:
                src = open(path, encoding="utf-8").read()
                tree = ast.parse(src)
            except (OSError, SyntaxError):
                continue
            svars = _is_solver_var(tree)
            if not svars:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)):
                    continue
                recv, meth = node.func.value, node.func.attr
                if not isinstance(recv, ast.Name) or recv.id not in svars:
                    continue
                if meth in WHITELIST or meth in api:
                    continue
                if meth.startswith("__"):
                    continue
                hits.append((os.path.relpath(path, _ROOT), node.lineno,
                             meth, recv.id))
    return hits


def main() -> int:
    paths = sys.argv[1:] or ["scripts", "examples", "tests", "src"]
    api = solver_api()
    print(f"solver API surface: {len(api)} attribute names "
          f"(ax + 2D + 3D, all MROs)")
    hits = scan(paths, api)
    if not hits:
        print("call surface: CLEAN - no script calls a solver method that no "
              "longer exists")
        return 0
    print(f"call surface: {len(hits)} DEAD CALL SITE(S)")
    seen: dict[tuple[str, str], list[int]] = {}
    for path, line, meth, var in hits:
        seen.setdefault((path, meth), []).append(line)
    for (path, meth), lines in sorted(seen.items()):
        where = ", ".join(str(n) for n in sorted(lines)[:6])
        more = "" if len(lines) <= 6 else f" (+{len(lines) - 6} more)"
        print(f"  {path}:{where}{more}  ->  .{meth}()  no longer exists")
    return 1


if __name__ == "__main__":
    sys.exit(main())
