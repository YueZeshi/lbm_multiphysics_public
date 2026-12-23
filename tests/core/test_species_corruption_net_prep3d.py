"""3D keeps its corruption-net check ONCE at step start, right after the prep kernel (2026-12-06).

Unlike 2D (three scattered flag-setting kernels → three fail-fast checks in
`_step_ab`, guarded by `test_species_corruption_net_failfast.py`), 3D sets ALL
corruption flags inside a single kernel `_prepare_species_transport_step`
(via `_validate_species_fluid_point`), then reads the sticky flag once at step
start before `ab_step_fluid` consumes/clears drho (`LBM3D/_evolution.py`).
Merging the check into a later step position, or moving a flag-setter into a
kernel that runs AFTER the check, would silently drop the net. This gate makes
the 3D structure executable (R13: same role, format-specific shape registered).

Legs (AST, has teeth):
1. In `step()`, the call sequence `_prepare_species_transport_step` →
   `_check_species_transport_error` → `ab_step_fluid` holds, with the check
   gated on the mass_fraction form and BEFORE `ab_step_fluid`.
2. `_check_species_transport_error` (LBM3D/_core.py) still reads the sticky
   flag field `self._species_transport_error[None]`.
3. Every `ti.atomic_or(..., self._species_transport_error[None], ...)` sits in
   a function that is dispatched from `_prepare_species_transport_step` —
   i.e. all flag setters run before the single check. The flag is cleared only
   at init, never inside `step()`.
"""

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
_EVOLUTION = _SRC / "LBM3D" / "_evolution.py"
_CORE = _SRC / "LBM3D" / "_core.py"
_INITIALIZE = _SRC / "LBM3D" / "_initialize.py"

_STEP = "step"
_PREP = "_prepare_species_transport_step"
_CHECK = "_check_species_transport_error"
_FLUID = "ab_step_fluid"
_FLAG_FIELD = "_species_transport_error"
# Functions dispatched from the prep kernel (direct or one ti.func hop).
_PREP_DISPATCHED = {_PREP, "_validate_species_fluid_point", "_validate_chem_ledger_point"}


def _func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found — gate has no subject (NO TEETH)")


def _call_name(node: ast.Call) -> str:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def test_step_start_orders_prep_check_fluid():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    step = _func(tree, _STEP)
    watch = {_PREP, _CHECK, _FLUID}
    seq = sorted(
        ((_call_name(n), n.lineno)
         for n in ast.walk(step)
         if isinstance(n, ast.Call) and _call_name(n) in watch),
        key=lambda t: t[1],
    )
    names = [n for n, _ in seq]
    expected = [_PREP, _CHECK, _FLUID]
    assert names == expected, (
        f"3D step() 的 corruption-net 序列变成 {names}（期望 {expected}）——"
        "单次检查必须紧跟步首 prep、且在 ab_step_fluid 消费 drho 之前"
    )
    # The check must be form-gated on mass_fraction, not unconditional.
    # Locate the enclosing `if` of the check call by scanning source lines.
    src = _EVOLUTION.read_text(encoding="utf-8").splitlines()
    check_line = next(ln for name, ln in seq if name == _CHECK)
    window = "\n".join(src[max(0, check_line - 4):check_line - 1])
    assert "mass_fraction" in window, (
        "3D 的 _check_species_transport_error 不再被 mass_fraction form 门控——"
        "无条件读 0-D 字段会给所有算例加上每步 device→host 同步（NO TEETH）"
    )


def test_check_method_still_reads_the_flag_field():
    tree = ast.parse(_CORE.read_text(encoding="utf-8"))
    fn = _func(tree, _CHECK)
    reads = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == _FLAG_FIELD
        and isinstance(n.ctx, ast.Load)
    ]
    assert len(reads) >= 1, (
        f"LBM3D {_CHECK} 不再读 self.{_FLAG_FIELD}[None]——错误网被静默清空（NO TEETH）"
    )


def test_all_flag_setters_run_before_the_check():
    tree = ast.parse(_EVOLUTION.read_text(encoding="utf-8"))
    owners = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for n in ast.walk(fn):
            if not (isinstance(n, ast.Call) and _call_name(n) == "atomic_or"):
                continue
            if not n.args:
                continue
            target = n.args[0]
            if (isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == _FLAG_FIELD):
                owners.add(fn.name)
    assert owners, "找不到任何 _species_transport_error 置位点——门没有主体（NO TEETH）"
    assert owners <= _PREP_DISPATCHED, (
        f"3D 的 corruption flag 置位扩散到 {owners - _PREP_DISPATCHED}——"
        f"这些 kernel 在步首单次检查之后运行，标志会被漏掉；"
        f"置位必须都在 prep 派发链 {sorted(_PREP_DISPATCHED)} 内"
    )
    # prep kernel must dispatch the validator that sets the flags.
    prep = _func(tree, _PREP)
    assert any(
        isinstance(n, ast.Call) and _call_name(n) == "_validate_species_fluid_point"
        for n in ast.walk(prep)
    ), "_prepare_species_transport_step 不再派发 _validate_species_fluid_point——置位链断开（NO TEETH）"
    # Flag cleared only at init, never inside step().
    step = _func(tree, _STEP)
    cleared = [
        n.lineno for n in ast.walk(step)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == _FLAG_FIELD
        and isinstance(n.ctx, ast.Store)
    ]
    assert not cleared, f"3D step() 内清掉了 {_FLAG_FIELD}（行 {cleared}）——flag 必须步内粘滞"
    init_src = _INITIALIZE.read_text(encoding="utf-8")
    assert f"self.{_FLAG_FIELD}[None] = 0" in init_src, (
        f"{_INITIALIZE.name} 找不到 init 清零——门没有可解析基线（NO TEETH）"
    )
