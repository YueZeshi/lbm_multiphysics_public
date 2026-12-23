"""The mass_fraction corruption net must stay *fail-fast* in 2D AB (2026-12-06).

`_check_species_transport_error()` reads a 0-D field (~120 us device→host sync
per call).  It looks like an obvious host-access "optimization" target: the
`_species_transport_error` flag is sticky (only cleared at init), so a single
read at the end of the step would catch every flag that was set.  That would
be WRONG: the three checks in `_step_ab` are fail-fast gates placed right after
the three kernels that set the flags, so a bad composition stops the step
before a later kernel runs on it (NaN / divide-by-zero instead of a clear
error).  The decision "do not merge / do not delete the three checks" is
recorded in the devlog; this gate makes it executable.

Legs (all AST, has teeth):
1. `_step_ab` calls `_check_species_transport_error()` exactly 3 times, and
   each call immediately follows its flag-setting kernel, in order:
   `_validate_species_transport_state` → check → `step_ab_scalar_sources` →
   check → `step_ab_macro_scalar` → check.
2. `_check_species_transport_error` still reads `self._species_transport_error[None]`
   (a no-op / always-zero stub would silently drop the net).
3. The flag is cleared only at init (`_initialize.py`), never inside `_step_ab`
   (clearing it mid-step would lose the sticky accumulation the checks rely on).
"""

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
_EVOLUTION = _SRC / "LBM2D" / "_evolution.py"
_CORE = _SRC / "LBM2D" / "_core.py"
_INITIALIZE = _SRC / "LBM2D" / "_initialize.py"

_CHECK = "_check_species_transport_error"
_FLAG_KERNELS = (
    "_validate_species_transport_state",
    "step_ab_scalar_sources",
    "step_ab_macro_scalar",
)
_FLAG_FIELD = "_species_transport_error"


def _method(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found — gate has no subject (NO TEETH)")


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else ""


def test_step_ab_keeps_three_failfast_checks_in_order():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    step = _method(tree, "_step_ab")
    watch = set(_FLAG_KERNELS) | {_CHECK}
    seq = [
        (_call_name(n), n.lineno)
        for n in ast.walk(step)
        if isinstance(n, ast.Call) and _call_name(n) in watch
    ]
    seq.sort(key=lambda t: t[1])
    names = [n for n, _ in seq]
    expected = [
        _FLAG_KERNELS[0], _CHECK,
        _FLAG_KERNELS[1], _CHECK,
        _FLAG_KERNELS[2], _CHECK,
    ]
    assert names == expected, (
        f"_step_ab 的 corruption-net 检查序列变成 {names}（期望 {expected}）——"
        "三次 fail-fast 检查不得合并/删除/换序（NO TEETH 若 seq 为空）"
    )


def test_check_method_still_reads_the_flag_field():
    tree = ast.parse(_CORE.read_text(encoding="utf-8"))
    fn = _method(tree, _CHECK)
    reads = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == _FLAG_FIELD
        and isinstance(n.ctx, ast.Load)
    ]
    assert len(reads) >= 1, (
        f"{_CHECK} 不再读 self.{_FLAG_FIELD}[None]——错误网被静默清空（NO TEETH）"
    )


def test_flag_is_not_cleared_inside_step_ab():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    step = _method(tree, "_step_ab")
    clears = []
    for node in ast.walk(step):
        targets = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for t in targets:
            if (
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Attribute)
                and t.value.attr == _FLAG_FIELD
            ):
                clears.append(node.lineno)
    assert not clears, (
        f"_step_ab 内清掉了 {_FLAG_FIELD}（行 {clears}）——"
        "flag 必须跨三步粘滞，检查才能累积捕获所有置位"
    )
    # The flag must be cleared somewhere at init, otherwise the gate is vacuous.
    init_src = _INITIALIZE.read_text(encoding="utf-8")
    assert f"self.{_FLAG_FIELD}[None] = 0" in init_src, (
        f"{_INITIALIZE.name} 里找不到 init 清零——门没有可解析的基线（NO TEETH）"
    )
