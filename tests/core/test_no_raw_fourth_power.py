"""No format may evaluate a raw fourth power of a temperature .

``Trange`` is an affine map in all three formats, so the fluid/solid
temperature may legitimately leave the declared band (an exothermic
overshoot, a sub-zero cold cell).  In float32 a direct ``T**4`` overflows at
T ~ 4e4 K -> Inf, and the radiation sources all compute a DIFFERENCE of two
fourth powers -> ``Inf - Inf`` -> NaN.  That path is exactly what made the
3D clamp removal impossible (see
````).

Every radiation site therefore goes through
``common._thermal_base.quartic_exchange``, which evaluates the identity

    Ta^4 - T^4 = -(T - Ta)(T + Ta)(T^2 + Ta^2)

so every intermediate is O(T) and nothing can overflow.  As of all
six sites (1 shared solid + 5 gas-phase: 2D x1, 3D x3, ax x1) use it, and this
gate makes that machine-checked across the whole of ``src/LBM`` rather than
per-format.

The gate is pure AST and has no teeth of its own until the self-test leg
plants the two idioms — which is the point of including it: the scan has to
recognise both spellings (``** 4`` and ``ti.pow(x, 4)``) on any operand.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "LBM"
# particle1d 是离线 NumPy 参考模型（全场 float64，见 model.py 的 dtype=float），
# 没有本门要防的 f32 `T**4 -> Inf -> Inf-Inf` 路径；Taichi 三条在线格式仍全扫。
SKIP_DIRS = {"__pycache__", "particle1d"}


def _raw_fourth_powers(tree: ast.AST) -> list[tuple[str, int]]:
    """Locate ``x ** 4`` and ``ti.pow(x, 4)`` in executable code."""
    hits: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and node.right.value == 4
        ):
            hits.append(("**", node.lineno))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "pow"
            and len(node.args) == 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == 4
        ):
            hits.append(("ti.pow", node.lineno))
    return hits


def _scan() -> list[str]:
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if SKIP_DIRS & set(path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for kind, lineno in _raw_fourth_powers(tree):
            rel = path.relative_to(SRC)
            offenders.append(f"{rel}:{lineno} ({kind})")
    return offenders


def test_no_raw_fourth_power_of_a_temperature_anywhere():
    offenders = _scan()
    assert not offenders, (
        "raw fourth powers reappeared in src/LBM: "
        + ", ".join(offenders)
        + " — every radiation site must go through "
        "common._thermal_base.quartic_exchange (Ta^4 - T^4 factored so no "
        "intermediate can overflow float32)"
    )


@pytest.mark.parametrize(
    "snippet",
    [
        "y = x ** 4\n",
        "y = ti.pow(x, 4)\n",
        "y = ti.pow(T, 4.0)\n",
        "y = T**4\n",
    ],
)
def test_scanner_has_teeth(snippet):
    """Self-test: both spellings, both exponent spellings must be caught."""
    found = _raw_fourth_powers(ast.parse(snippet))
    assert len(found) == 1, f"scanner missed {snippet!r} (found {found})"


def test_exemption_list_is_exactly_the_float64_reference_model():
    """The one skip must stay documented; adding a Taichi format must be loud."""
    assert SKIP_DIRS == {"__pycache__", "particle1d"}, (
        "a format joined the raw-T^4 exemption — the f32 overflow path is real there")


def test_scanner_stays_quiet_on_factored_expressions():
    """Negative leg: the identity quartic_exchange actually evaluates."""
    ok = [
        "d = T - Ta\ny = -d * (T + Ta) * (T * T + Ta * Ta)\n",
        "y = T ** 2\n",          # a square is fine, only the 4th power overflows
        "y = ti.pow(T, 3)\n",
        "s = 'x ** 4'\n",          # inside a string literal, not executed
    ]
    for snippet in ok:
        assert not _raw_fourth_powers(ast.parse(snippet)), (
            f"scanner fired on a legitimate expression: {snippet!r}"
        )
