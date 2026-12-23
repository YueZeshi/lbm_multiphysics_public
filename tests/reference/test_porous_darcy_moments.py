"""Exact D2Q9 reference moments; no solver import and no Taichi execution.

Run with PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 and pytest --noconftest.
Expressions are read from the current AB BGK source, not imported. Uniform
periodic streaming is the identity. NEE here denotes the processing model,
NOT a nonperiodic face condition. These are legacy characterization tests,
not certification of the physical porous flow implementation.
"""

import ast
import sys
from fractions import Fraction as Q
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
E = ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
W = (Q(4, 9),) + (Q(1, 9),) * 4 + (Q(1, 36),) * 4


class ExactArithmetic(ast.NodeTransformer):
    """Replace only lattice weight lookup and numeric literal representation."""

    def visit_Subscript(self, node):
        if ast.unparse(node) == "self.LBM.w9[k]":
            return ast.copy_location(ast.Name(id="weight", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="Q", ctx=ast.Load()),
                    args=[ast.Constant(str(node.value))],
                    keywords=[],
                ),
                node,
            )
        return node


def expression(node):
    tree = ExactArithmetic().visit(ast.Expression(body=node))
    return compile(ast.fix_missing_locations(tree), "<flow-source-expression>", "eval")


@pytest.fixture(scope="module")
def source_expressions():
    tree = ast.parse((ROOT / "src/LBM/LBM2D/_flow.py").read_text(encoding="utf-8"))
    method = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "ab_step_fluid_bgk"
    )
    branch = next(
        n
        for n in ast.walk(method)
        if isinstance(n, ast.If) and "FLUID_STATE_EQUATION.INCOMPRESSIBLE" in ast.unparse(n.test)
    )
    result = {}
    for eos, body in (("incompressible", branch.body), ("compressible", branch.orelse)):
        assigns = {
            n.targets[0].id: n.value
            for n in body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        result[eos] = (expression(assigns["feq"]), expression(assigns["guo_term"]))
    collision = next(
        n
        for n in ast.walk(method)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "f_q"
    )
    result["collision"] = expression(collision.value)
    return result


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))


def populations(expressions, eos, rho, velocity, force, omega, scale):
    eq, forcing = [], []
    for weight, direction in zip(W, E):
        values = dict(
            Q=Q,
            weight=weight,
            rho_local=rho,
            scale=scale,
            eu=dot(direction, velocity),
            # Route B 重构后源码把中间量改名/新增：uu ≡ uv、
            # force_weight ≡ guo_margin；双名提供使符号表兼容新旧源码。
            uv=dot(velocity, velocity),
            uu=dot(velocity, velocity),
            eF=dot(direction, force),
            uF=dot(velocity, force),
            guo_margin=1 - omega / 2,
            force_weight=1 - omega / 2,
        )
        eq.append(eval(expressions[eos][0], {"__builtins__": {}}, values))
        forcing.append(eval(expressions[eos][1], {"__builtins__": {}}, values))
    return eq, forcing


def moments(f):
    zero = sum(f, Q(0))
    first = tuple(sum((p * e[a] for p, e in zip(f, E)), Q(0)) for a in range(2))
    second = tuple(
        tuple(sum((p * e[a] * e[b] for p, e in zip(f, E)), Q(0)) for b in range(2))
        for a in range(2)
    )
    return zero, first, second


def collide(expressions, f, eos, rho, velocity, beta, omega, scale):
    force = tuple(-beta * u for u in velocity)
    eq, forcing = populations(expressions, eos, rho, velocity, force, omega, scale)
    return [
        eval(
            expressions["collision"],
            {"__builtins__": {}},
            dict(Q=Q, f_ik=p, omega=omega, feq=equilibrium),
        )
        + guo
        for p, equilibrium, guo in zip(f, eq, forcing)
    ]


@pytest.mark.parametrize("eos", ["incompressible", "compressible"])
@pytest.mark.parametrize("scale", [Q(1), Q(5, 2), Q(10**6)])
def test_source_equilibrium_and_guo_moments(source_expressions, eos, scale):
    rho, omega = Q(7, 5), Q(3, 2)
    u, force = (Q(1, 100), Q(-1, 80)), (Q(-1, 200), Q(1, 300))
    eq, guo = populations(source_expressions, eos, rho, u, force, omega, scale)
    mass_factor = rho if eos == "compressible" else Q(1)
    zero, first, second = moments(eq)
    assert zero == rho
    assert first == tuple(mass_factor * x for x in u)
    assert second == tuple(
        tuple((rho / 3 if a == b else 0) + mass_factor * scale * u[a] * u[b] for b in range(2))
        for a in range(2)
    )
    gzero, gfirst, gsecond = moments(guo)
    assert gzero == 0
    assert gfirst == tuple((1 - omega / 2) * mass_factor * x for x in force)
    assert gsecond == tuple(
        tuple(
            (1 - omega / 2) * mass_factor * scale * (u[a] * force[b] + force[a] * u[b])
            for b in range(2)
        )
        for a in range(2)
    )


@pytest.mark.parametrize("omega", [Q(1), Q(3, 2)])
@pytest.mark.parametrize("sync", [False, True])
def test_uniform_periodic_half_force_decay_from_populations(source_expressions, omega, sync):
    """Half-force Darcy decay: recovery divides by (1+beta/2).

    First step keeps a transient omega dependence (the momentum starts at
    the unshifted feq convention); from the second step on the convention
    m = rho*(1+beta/2)*u is established and the omega terms cancel exactly,
    leaving the trapezoidal factor (1-beta/2)/(1+beta/2). The post-BC sync
    path discards the recovery and keeps the legacy omega-dependent raw
    factor every step.
    """
    rho, beta, scale = Q(7, 5), Q(1, 5), Q(5, 2)
    u = (Q(1, 100), Q(-1, 200))
    # Production initialization uses the nonporous equilibrium.
    f, _ = populations(source_expressions, "compressible", rho, u, (Q(0), Q(0)), omega, Q(1))
    c = 1 + beta / 2
    for step in range(4):
        previous = u
        f = collide(source_expressions, f, "compressible", rho, u, beta, omega, scale)
        density, momentum, _ = moments(f)
        assert density == rho
        raw = tuple(x / density for x in momentum)
        corrected = tuple(x / c for x in raw)
        u = raw if sync else corrected
        if sync:
            factor = 1 - beta * (1 - omega / 2)
            assert u != corrected  # Global post-BC sync discards Darcy recovery.
        elif step == 0:
            factor = (1 - beta * (1 - omega / 2)) / c
        else:
            factor = (1 - beta / 2) / c  # steady state: omega cancels exactly
        assert u == tuple(factor * x for x in previous)


@pytest.mark.parametrize("omega", [Q(1), Q(3, 2)])
def test_half_force_target_from_populations(source_expressions, omega):
    rho, beta, scale = Q(7, 5), Q(1, 5), Q(5, 2)
    u = (Q(1, 100), Q(-1, 200))
    f, _ = populations(source_expressions, "compressible", rho, u, (Q(0), Q(0)), omega, scale)
    # Add a zero-mass population shift with first moment -rho*F/2.
    force = tuple(-beta * x for x in u)
    f = [p - Q(3, 2) * w * rho * dot(e, force) for p, w, e in zip(f, W, E)]
    assert moments(f)[1] == tuple(rho * (1 + beta / 2) * x for x in u)
    for _ in range(4):
        old = u
        f = collide(source_expressions, f, "compressible", rho, u, beta, omega, scale)
        density, momentum, _ = moments(f)
        assert density == rho
        u = tuple(x / (rho * (1 + beta / 2)) for x in momentum)
        assert u == tuple(Q(9, 11) * x for x in old)


def test_periodic_faces_do_not_disable_model_selected_sync():
    # 重构后 BC 分发从 _evolution._step_ab 归位到
    # _flow.FlowSolver2D.apply_boundary_model（"流场 BC 分发归位 flow"），
    # 本测试随之跟到新家；断言语义不变：模型选中的 sync 不被周期面条件
    # （self.bc）门控，且 sync 宏观恢复不被多孔系数污染。
    tree = ast.parse((ROOT / "src/LBM/LBM2D/_flow.py").read_text(encoding="utf-8"))
    dispatch = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "apply_boundary_model"
    )
    # NEE 的边界 kernel 现在自己刷新宏观量（不再调 sync）；真正走 sync 的是
    # REGULARIZED / BOUZIDI 两支。判据不变：模型选中的 sync 不受 self.bc 门控。
    sync_branches = [
        n
        for n in ast.walk(dispatch)
        if isinstance(n, ast.If)
        and any(
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and ast.unparse(s.value.func) == "self.sync_macro_from_f"
            for s in n.body
        )
    ]
    assert len(sync_branches) >= 2, "model-selected sync branches vanished -- gate is blind"
    for branch in sync_branches:
        assert "self.bc" not in ast.unparse(branch.test)
    sync = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "sync_macro_from_f"
    )
    text = ast.unparse(sync)
    # 2026-12-05 后 sync 只刷边界平面：整域 _sparse_iter 被 _sync_macro_faces
    # + _sync_macro_cell 取代（逐单元算术不变，见 test_sync_macro_boundary_only）。
    assert "self._sync_macro_faces(f_cur)" in text
    assert "coefDarcy" not in text
    cell = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_sync_macro_cell"
    )
    cell_text = ast.unparse(cell)
    assert "self.LBM.v[i] = v" in cell_text
    assert "self.LBM.rho[i] = rho" in cell_text
    assert "coefDarcy" not in cell_text


def test_reference_session_has_no_solver_or_taichi_import(request):
    # 判据必须是「是不是独立模式」，不是「conftest 有没有导 taichi」：后者在
    # conftest 改成延迟 init（tests/harness.py）后就恒为假，于是这条门从
    # 「永久跳过」变成「真跑并必然失败」。--noconftest 才能去掉仓库 conftest 的
    # session 级 taichi 初始化，独立模式下的导入卫生才可判。
    if not request.config.getoption("noconftest"):
        pytest.skip("仓库 conftest 的 session 初始化会 import taichi；独立模式检查用 "
                    "`pytest --noconftest <file>`；矩恒等式测试不受影响")
    assert not any(
        name == "taichi" or name.startswith("taichi.") or name == "LBM" or name.startswith("LBM.")
        for name in sys.modules
    )
