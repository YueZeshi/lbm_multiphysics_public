"""_udf.py — 公式字符串 → Taichi func / numpy func 编译器（物性 UDF）。

yaml 物性值接受公式字符串，例如 ``darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"``。
变量（生成函数的位置参数，顺序 = ``variables``）：``T`` 局部物理温度 [K]；``X`` 逐格固相
转化度 0..1（需 porosityEvolution）；``eps`` 逐格孔隙率 0..1；``rho`` 逐格气相密度 [kg/m³]；
``min``/``max`` 映射 ``ti.min``/``ti.max`` 与 ``np.minimum``/``np.maximum``（f32 重结合安全）。

实现：``ast.parse`` 后白名单校验（四则/一元/幂/白名单函数/注册变量/数值常量）后以 ``return
<源码>`` 生成函数体 ``exec`` 出两版；函数名含公式摘要（同公式命中同一 Taichi 缓存条目）。白名单
之外的节点在加载期 raise ValueError：公式来自 yaml，是不可信输入。

**双后端铁律（实测）**：刷新步间耦合场（Darcy 系数、固相分数）**只能用 numpy 版**在 host 侧刷新；
Taichi 1.7.4 会把阻力路径 kernel 内的 UDF 调用错编译（2000 步 rho → 1e17，确定性，与 adv_opt/离线
缓存无关，host 路径绕开内联器）。taichi 版仅用于内联处本就负责该量的场景（如辐射源发射率）。
"""

import ast
import hashlib
import linecache

import numpy as np
import taichi as ti

_ALLOWED_FUNCS_TI = {
    "min": ti.min,
    "max": ti.max,
    "exp": ti.exp,
    "log": ti.log,
    "sqrt": ti.sqrt,
    "abs": ti.abs,
}
_ALLOWED_FUNCS_NP = {
    "min": np.minimum,
    "max": np.maximum,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
}
_ALLOWED_FUNCS = _ALLOWED_FUNCS_TI

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def validate_expression(expr: str, variables) -> None:
    # YAML 的 "0.25" 解析成 float，而 ast.parse 要求 str；没有这一行常数表达式会在首次
    # load 时崩溃。
    expr = str(expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"UDF expression syntax error in {expr!r}: {e}") from e
    known = set(variables) | set(_ALLOWED_FUNCS)
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(
                f"UDF expression {expr!r}: node {type(node).__name__} not allowed; "
                "only arithmetic (+ - * / **), min/max/exp/log/sqrt/abs, "
                f"variables {sorted(variables)} and numeric constants are supported"
            )
        if isinstance(node, ast.Name) and node.id not in known:
            raise ValueError(
                f"UDF expression {expr!r}: unknown name {node.id!r}; "
                f"known variables {sorted(variables)}"
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise ValueError(
                    f"UDF expression {expr!r}: only {sorted(_ALLOWED_FUNCS)} calls allowed"
                )
            if node.keywords:
                raise ValueError(f"UDF expression {expr!r}: keyword arguments not allowed")


def compile_expression(expr: str, variables):
    """Compile ``expr`` over ``variables`` into (taichi_func, numpy_func); the iron rule
    on which backend to use is in the module docstring."""
    validate_expression(expr, variables)
    expr = str(expr)
    digest = hashlib.sha1(f"{list(variables)}|{expr}".encode()).hexdigest()[:10]
    fname = f"_udf_expr_{digest}"
    filename = f"<udf:{digest}>.py"

    tree = ast.parse(expr, mode="eval")
    ren = {v: f"_udf_v{i}" for i, v in enumerate(variables)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ren:
            node.id = ren[node.id]
    safe_expr = ast.unparse(tree)

    params = ", ".join(ren[v] for v in variables)
    ti_src = "def " + fname + "(" + params + "):\n    return " + safe_expr + "\n"
    linecache.cache[filename] = (len(ti_src), None, ti_src.splitlines(True), filename)
    namespace = {"ti": ti, **_ALLOWED_FUNCS_TI}
    exec(compile(ti_src, filename, "exec"), namespace)  # noqa: S102 — whitelisted
    fn = namespace[fname]
    fn.__module__ = __name__
    ti_fn = ti.func(fn)

    np_src = "def " + fname + "_np(" + params + "):\n    return " + safe_expr + "\n"
    np_namespace = {"np": np, **_ALLOWED_FUNCS_NP}
    exec(compile(np_src, f"<udfnp:{digest}>", "exec"), np_namespace)  # noqa: S102
    np_fn = np_namespace[fname + "_np"]

    return ti_fn, np_fn
