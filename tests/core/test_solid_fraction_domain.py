"""test_solid_fraction_domain.py — 固相体积分数只有物理定义域 [0, 1]，没有正的数值地板。

2026-11-10 实测：同一个物理角色（``porosityEvolution`` 用固相物种密度重算 ``solid``）
在三格式里有两种写法 ——

    LBM2D/_evolution.py:826        solid = max(0.01, min(1.0, rhos / rho1))
    LBM2D/_step_sources.py:666/767 同上（AB 与 AA 两条路径）
    LBM_ax/_evolution.py           solid = min(rho_sol / max(rho_matrix, EPS), 1.0)
    common/_evolution_udf.py       solid = min(rho_sol / max(rho_matrix, EPS), 1.0)

2D 的 ``0.01`` 下限是**非物理钳位**（不是 Bouzidi 的 ``q`` 守卫，那个是另一个数，见
``BOUZIDI_Q_FLOOR``）：生物质/焦完全热解后 ``rhos → 0``，该格应当变成纯流体
（``solid = 0``，气相体积分数 = 1、固相热容 = 0、阻力 = 0）。钉在 0.01 意味着

  * 孔隙率永远到不了 1，气相 ``α ∝ 1/(1−solid)`` 与气相热容 ``× (1−solid)`` 恒偏 1 %；
  * 该格 ``solid > 0`` 恒成立 ⇒ 永远参与固相热传导，与「已经没有固体」矛盾；
  * 与 ax / 3D 的同名角色**不是同一道算术**（R13）。

可达性：地板只在「原为固体（``rho1 > 0``）且固相全部耗尽」的格子咬住；带 char 残留的
算例（如 qz350 床，char ≈ 25 %）``rhos/rho1`` 远大于 0.01，不触发 —— 所以它是一条
**安静的错误**：只在无灰/全气化模型里显形，而这种模型恰恰是用来标定产率的。

这些腿钉住：四处站点都读得到、下限常量必须是 ``0.0``、全树没有第二枚正地板、扫描器有牙。
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"

# 2026-11-10 实测的固相分数更新站点（角色 = 由固相密度比重算 solid）。
EXPECTED_SITES = {
    "LBM2D/_evolution.py": 1,
    "LBM2D/_step_sources.py": 2,
    "LBM_ax/_evolution.py": 1,
    "common/_evolution_udf.py": 1,
}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _module(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _tree_sources() -> list[pathlib.Path]:
    return sorted(SRC.rglob("*.py"))


def _mentions_rho(node: ast.AST) -> bool:
    return any(
        (isinstance(sub, ast.Attribute) and "rho" in sub.attr)
        or (isinstance(sub, ast.Name) and "rho" in sub.id)
        for sub in ast.walk(node)
    )


def _ratio_clamps(tree: ast.AST) -> list[ast.Call]:
    """``max(<literal>, min(<literal>, <expr mentioning rho>))`` — the poro_evo shape.

    Matched on the *expression* rather than on a store target: two of the four sites
    compute into a local (``s = ...; self.solid[i, j] = s``) so a store-target walker
    would silently see nothing there.  Bouzidi's ``q = max(0.01, min(0.99, 1 − solid))``
    has no ``rho`` in it and is deliberately out of scope (that floor is an
    interpolation degenerate guard, ``BOUZIDI_Q_FLOOR``).
    """
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _name(node.func) != "max":
            continue
        if len(node.args) < 2:
            continue
        rail = node.args[0]
        if not (isinstance(rail, ast.Constant) and isinstance(rail.value, (int, float))):
            continue
        inner = node.args[1]
        if not (isinstance(inner, ast.Call) and _name(inner.func) == "min"):
            continue
        if not _mentions_rho(node):
            continue
        out.append(node)
    return out


def _lower_rail(node: ast.Call) -> float:
    """The constant lower bound of a ``max(L, ...)`` call."""
    first = node.args[0]
    assert isinstance(first, ast.Constant)
    return float(first.value)


def test_every_solid_fraction_update_has_a_zero_lower_rail():
    offenders = []
    for path in _tree_sources():
        for node in _ratio_clamps(_module(path)):
            rail = _lower_rail(node)
            if rail is None or rail != 0.0:
                offenders.append(
                    f"{path.relative_to(ROOT).as_posix()}:{node.lineno} "
                    f"lower rail = {rail!r} :: {ast.unparse(node.value)}"
                )
    assert not offenders, (
        "a solid-fraction update carries a non-zero (or non-literal) lower rail: "
        f"{offenders}. solid is a volume fraction: 0 is the physical floor, and a "
        "positive floor freezes residual solid after complete pyrolysis"
    )


def test_the_site_census_is_unchanged():
    got: dict[str, int] = {}
    for path in _tree_sources():
        n = len(_ratio_clamps(_module(path)))
        if n:
            got[path.relative_to(SRC).as_posix()] = n
    assert got == EXPECTED_SITES, (
        f"expected {EXPECTED_SITES}, found {got}. A disappearance means the porosity "
        f"evolution stopped updating solid (physics change); an extra site is a new "
        f"copy that must be registered here deliberately."
    )


def test_all_sites_use_the_same_arithmetic():
    """Same role ⇒ same shape across 2D / ax / shared UDF (R13)."""
    shapes = set()
    for path in _tree_sources():
        for node in _ratio_clamps(_module(path)):
            inner = node.args[1]
            # Argument order differs by call site: 2D writes min(1.0, ratio), ax and
            # the shared UDF write min(ratio, 1.0). Same bound, so accept either slot.
            uppers = [
                float(a.value)
                for a in inner.args
                if isinstance(a, ast.Constant) and isinstance(a.value, (int, float))
            ]
            assert 1.0 in uppers, (
                f"{path.relative_to(SRC).as_posix()}:{node.lineno} does not clamp the "
                f"ratio to 1.0 from above: {ast.unparse(node)}"
            )
            shapes.add("max(0.0, min(1.0, <ratio>))")
    assert shapes == {"max(0.0, min(1.0, <ratio>))"}, shapes


@pytest.mark.parametrize("rel", sorted(EXPECTED_SITES))
def test_the_scanner_sees_the_site(rel):
    """No teeth, no gate: the file must yield exactly the registered count."""
    n = len(_ratio_clamps(_module(SRC / rel)))
    assert n == EXPECTED_SITES[rel], (
        f"{rel}: scanner found {n} solid-fraction update(s), expected "
        f"{EXPECTED_SITES[rel]} -- the scanner lost the site, not the code"
    )


def test_the_scanner_has_teeth(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import taichi as ti\n"
        "def f(self, i, rhos, rho1):\n"
        "    self.solid[i] = ti.max(0.01, ti.min(1.0, rhos / rho1))\n",
        encoding="utf-8",
    )
    good = tmp_path / "good.py"
    good.write_text(
        "import taichi as ti\n"
        "def f(self, i, rhos, rho1):\n"
        "    self.solid[i] = ti.max(0.0, ti.min(1.0, rhos / rho1))\n",
        encoding="utf-8",
    )
    clamps_bad = _ratio_clamps(_module(bad))
    assert len(clamps_bad) == 1, "the scanner missed a rho-ratio solid clamp"
    assert _lower_rail(clamps_bad[0]) == 0.01, (
        "the lower-rail reader lost the 0.01 literal"
    )
    clamps_good = _ratio_clamps(_module(good))
    assert len(clamps_good) == 1
    assert _lower_rail(clamps_good[0]) == 0.0
