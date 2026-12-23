"""velocityProfile — 非均匀入流边界：builder / loader / validator 单测。

背景（）：在此之前 ``boundaryCondition.<face>.flow`` 只能表达整面
均匀的常矢量速度——配置里没有任何键能描述"入口某局部高速、其余零"的射流型
分布，射流的非均匀性只能靠几何打孔（``concrete`` 板 / ``zone_plate``）产生。
本特性在 loader 侧新增 ``velocityProfile`` 键，经 ``set_v_bc_profile`` 写入
求解器**本来就逐格读取**的 ``v_bc_profile[face]`` 场（Poiseuille/Ghia 入口
一直在用这个机制），内核零新路径；唯一需要小心的是 init 与 2D 每步
``update_bc_kernel`` 会把该场重新均匀铺平——由活跃旗守卫（集成门见
tests/flow/test_velocity_profile_inlet.py，AST 门在本文件末尾）。

本文件只跑纯 Python（桩求解器 + numpy），不建 Taichi 求解器。
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from LBM.config._config_loader import _face_tangent_layout, _load_flow_bc
from LBM.config._config_validator import _validate_boundary_conditions
from LBM.config._velocity_profile import (
    parse_profile_multipliers,
    validate_profile_spec,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"

pytestmark = pytest.mark.config_validation


# ─────────────────────────────────────────────────────────────── builder ──
class TestProfileBuilder:
    def test_parabolic_is_mean_normalised(self):
        """mean(m) == 1：质量通量与同速均匀入口一致，只有形状不同。"""
        m = parse_profile_multipliers("parabolic", (16,))
        assert m.shape == (16,)
        assert m.mean() == pytest.approx(1.0, abs=1e-12)
        # 节点采样（t=j/(n-1)，零点在墙节点）下峰/均 = 1.4933/0.9333 = 1.6
        # （连续极限 1.5；格心采样会得 1.49，但那样墙格带非零值——
        # 见 test_channel_parabolic_anchors_zeros_on_the_wall_nodes）
        assert m.max() == pytest.approx(1.6, abs=0.01)
        assert m.argmax() in (7, 8)          # 中轴线在 16 格的两枚中格之间
        assert m[0] == 0.0 and m[-1] == 0.0  # 零点恰好落在两端墙节点上

    def test_parabolic_product_form_over_two_axes(self):
        m = parse_profile_multipliers("parabolic", (8, 4))
        assert m.shape == (8, 4)
        assert m.mean() == pytest.approx(1.0, abs=1e-12)
        assert m[3:5, 1:3].mean() > m[0, 0]   # 中心高、角部低
        assert m[0, :].sum() == 0.0 and m[-1, :].sum() == 0.0   # 两端墙行

    def test_channel_parabolic_anchors_zeros_on_the_wall_nodes(self):
        """回归门（）：channel 抛物线的零点必须锚在墙**节点**上。

        2D/3D 的 wall BC 是 full-way——v=0 盖在边界格心（j=0 / j=n-1）。
        若抛物线按格心 t=(j+0.5)/n 构建，零点落在墙格外半格处，墙格会带
        ~0.09·U 的非零值，随后被 wall stamp 盖成 0：入口列质量比声明速度
        少 ~1.5%（ny=20 实测 1.46%），且内流场与该求解器的实测稳态离散
        抛物线（节点口径，吻合 0.3%）存在固有半格错位。
        """
        n = 20
        m = parse_profile_multipliers("parabolic", (n,), face="left")
        assert m[0] == 0.0 and m[-1] == 0.0
        # 墙 stamp 之后均值必须仍是 1（零点已在墙上，stamp 是 no-op）
        stomped = m.copy()
        stomped[0] = 0.0
        stomped[-1] = 0.0
        assert stomped.mean() == pytest.approx(1.0, abs=1e-12)
        # 内流场稳态 = 同一根节点口径离散抛物线 4t(1-t) = 1-(2t-1)^2：
        # m 按均值归一，故与稳态形状是**正比**关系（比例常数处处相等）
        t = np.arange(n) / (n - 1)
        steady = 4.0 * t * (1.0 - t)
        ratio = m[1:-1] / steady[1:-1]
        assert np.allclose(ratio, ratio[0], atol=1e-12)

    def test_channel_parabolic_rejects_a_two_cell_face(self):
        """n=2 时两端都是墙节点、中间没有流格——抛物线无意义，响亮报错。"""
        with pytest.raises(ValueError, match="at least 3 tangential cells"):
            parse_profile_multipliers("parabolic", (2,), face="left")

    def test_parabolic_pipe_form_on_a_radius(self):
        """ax 半径网格：pipe 形式 1-t²，环权重均值 = 1（声明速度 = 体积速度）。

        channel 形式 6t(1-t) 映射到半径会把最大值放在中径、轴心为 0——
        那不是圆管泊肃叶（实测：内流场被拖到 ring≈1.84 而非 1.99）。
        """
        n = 15
        m = parse_profile_multipliers("parabolic", (n,), kind="pipe")
        assert m.shape == (n,)
        r = (np.arange(n) + 0.5) / n                 # = r_i / R（壁在末格右面）
        assert np.average(m, weights=r) == pytest.approx(1.0, abs=1e-12)
        assert m[0] == m.max() > 1.9                 # 轴心最大
        assert m[-1] < 0.15                          # 壁面附近趋零
        assert np.all(np.diff(m) < 0)                # 沿半径单调降
        # 同一根抛物线的 plain 均值口径也恰好是 1.5（与 channel 形式同值）
        assert m.max() / m.mean() == pytest.approx(1.5, abs=0.01)
        # 解析形状核对：1-(r/R)^2 归一化
        raw = 1.0 - r**2
        assert np.allclose(m, raw / np.average(raw, weights=r), atol=1e-12)

    def test_pipe_form_needs_a_1d_grid(self):
        with pytest.raises(ValueError, match="1-D radius"):
            parse_profile_multipliers("parabolic", (6, 5), kind="pipe")

    def test_unknown_kind_is_rejected(self):
        with pytest.raises(ValueError, match="unknown kind"):
            parse_profile_multipliers("parabolic", (8,), kind="round")

    def test_uniform_plug_and_bare_number(self):
        assert np.all(parse_profile_multipliers("uniform", (5,)) == 1.0)
        assert np.all(parse_profile_multipliers("plug", (5,)) == 1.0)
        assert np.all(parse_profile_multipliers(0.5, (5,)) == 0.5)

    def test_window_tophat_counts_cells(self):
        """2mm 缝 / 15mm 通道 / 30 格 → 恰好 4 格全速，mean = 4/30。"""
        m = parse_profile_multipliers(
            {"type": "window", "center": 0.5, "width": 4 / 30}, (30,))
        assert (m > 0).sum() == 4
        assert m.mean() == pytest.approx(4 / 30, abs=1e-12)
        assert m[13:17].tolist() == [1.0] * 4

    def test_full_width_window_excludes_the_wall_nodes(self):
        """width=1 的顶帽也不覆盖两端墙节点（full-way 无滑移）。

        channel 窗口与抛物线同口径（节点坐标 t=j/(n-1)）；墙节点被显式置
        0——求解器本来就会把它们盖 0，置零只是让字面 mean(m) 契约只计流
        体格。要真正的平头入口请用 ``uniform``。
        """
        m = parse_profile_multipliers(
            {"type": "window", "center": 0.5, "width": 1.0}, (10,))
        assert m[0] == 0.0 and m[-1] == 0.0
        assert m[1:-1].tolist() == [1.0] * 8
        assert m.mean() == pytest.approx(8 / 10, abs=1e-12)

    def test_window_edge_tapers_monotonically(self):
        m = parse_profile_multipliers(
            {"type": "window", "center": 0.5, "width": 4 / 30, "edge": 2 / 30},
            (30,))
        core = m == 1.0
        assert core.sum() == 4                       # 顶帽核宽度不变
        partial = (m > 0) & (m < 1)
        assert partial.sum() > 0                     # 出现了过渡带
        # 从核向外单调不增
        i = int(np.argmax(core))
        wing = m[i:]
        assert np.all(np.diff(wing) <= 1e-12)

    def test_explicit_list_broadcasts_and_grid_matches(self):
        m1 = parse_profile_multipliers([1.0, 1.0, 0.0, 0.0], (4, 3))
        assert m1.shape == (4, 3)
        assert np.all(m1[:2] == 1.0) and np.all(m1[2:] == 0.0)
        m2 = parse_profile_multipliers([[0.0, 1.0], [1.0, 0.0]], (2, 2))
        assert m2[0, 0] == 0.0 and m2[1, 1] == 0.0
        assert m2[0, 1] == 1.0 and m2[1, 0] == 1.0

    @pytest.mark.parametrize(
        "spec,shape,fragment",
        [
            ("nope", (4,), "unknown built-in"),
            ({"type": "window"}, (4,), "requires 'width'"),
            ({"type": "box", "width": 0.2}, (4,), "requires type: 'window'"),
            ({"type": "window", "width": 1.5}, (4,), "width"),
            ({"type": "window", "width": 0.2, "center": 2.0}, (4,), "center"),
            ({"type": "window", "width": 0.2, "bogus": 1}, (4,), "unknown key"),
            ([1.0, 2.0, 3.0], (4,), "!= tangential grid"),
            ([[1.0, 2.0], [3.0]], (2, 2), "rectangular"),
            ([[0.0] * 3] * 3, (4, 4), "!= tangential grid"),
            ([1.0, 2.0, 3.0, 4.0, 5.0], (4, 3), "first tangential"),
        ],
    )
    def test_bad_specs_raise_loudly(self, spec, shape, fragment):
        """仓库约定：不静默降级——坏 spec 必须带 face 名和原因报错。"""
        with pytest.raises(ValueError, match=fragment):
            parse_profile_multipliers(spec, shape, face="left")

    def test_validator_form_checks(self):
        assert validate_profile_spec("parabolic") == []
        assert validate_profile_spec("uniform") == []
        assert validate_profile_spec({"type": "window", "width": 0.2}) == []
        assert validate_profile_spec([1.0, 0.5, 0.0]) == []
        assert validate_profile_spec(0.5) == []
        assert validate_profile_spec("bogus")
        assert validate_profile_spec({"type": "window"})
        assert validate_profile_spec({"type": "window", "width": 0})
        assert validate_profile_spec(True)
        assert validate_profile_spec([1.0, [2.0]])          # ragged
        assert validate_profile_spec([[[1.0]]])             # 3 层嵌套


# ───────────────────────────────────────────────────── loader（桩求解器）──
class _Comp:
    def __init__(self, n):
        self.n = n


class _FieldShape:
    """Stands in for a taichi field: the loader only reads ``.shape``."""

    def __init__(self, shape):
        self.shape = shape


class _StubSolver:
    """Records setter calls; carries the v_bc_profile layout of one format."""

    def __init__(self, *, axisym=False, three_d=False,
                 nx=8, ny=6, nz=1, nr=15, dx=5e-4, dt=1e-4):
        self.dx, self.dt = dx, dt
        self.nx, self.ny, self.nz = nx, ny, nz
        self.v_BC = [_Comp(3) for _ in range(6 if three_d else 4)]
        self.calls = []
        if axisym:
            self.r_field = object()          # marks LBM_ax for the loader
            self.nr = nr
            self.v_bc_profile = [_FieldShape((nr,)) for _ in range(4)]
        elif three_d:
            self.v_bc_profile = [
                _FieldShape((1, ny, nz)), _FieldShape((1, ny, nz)),
                _FieldShape((nx, 1, nz)), _FieldShape((nx, 1, nz)),
                _FieldShape((nx, ny, 1)), _FieldShape((nx, ny, 1)),
            ]
        else:
            self.v_bc_profile = [
                _FieldShape((1, ny, nz)), _FieldShape((1, ny, nz)),
                _FieldShape((nx, 1, nz)), _FieldShape((nx, 1, nz)),
            ]

    def set_BC(self, i, t):
        self.calls.append(("set_BC", i, t))

    def set_v_BC_value(self, i, v):
        self.calls.append(("set_v_BC_value", i, list(v)))

    def set_rho_BC_value(self, i, r):
        self.calls.append(("set_rho_BC_value", i, r))

    def set_v_bc_profile(self, face, arr):
        self.calls.append(("set_v_bc_profile", face, np.asarray(arr)))


def _prof_call(lb):
    hits = [c for c in lb.calls if c[0] == "set_v_bc_profile"]
    assert len(hits) == 1, f"expected exactly one profile install, got {lb.calls}"
    return hits[0][1], hits[0][2]


class TestLoaderInstallsProfile:
    def test_2d_left_face_shape_and_values(self):
        """2D x-normal 面：切向 (ny, nz)，数组带 singleton 法向轴。"""
        lb = _StubSolver()
        _load_flow_bc(0, {"type": "inlet", "velocity": [0.01, 0.0, 0.0],
                          "velocityProfile": "parabolic"}, lb, "left")
        face, arr = _prof_call(lb)
        assert face == 0
        assert arr.shape == (1, lb.ny, lb.nz, 3)          # (1, 6, 1, 3)
        x = arr[0, :, 0, 0]
        assert x.mean() == pytest.approx(0.01, rel=1e-6)  # 均值守恒
        # 节点口径离散峰/均 = 1.44/0.8 = 1.8（ny=6；连续极限 1.5）
        assert x.max() == pytest.approx(0.018, rel=1e-6)
        assert x[0] == 0.0 and x[-1] == 0.0               # 零点在墙节点
        assert arr[0, :, 0, 1].max() == 0.0               # 切向分量不受影响

    def test_ax_axial_face_varies_along_radius(self):
        """ax：profile 只存在于轴向面，沿半径 i 变化（pipe 形式）。"""
        lb = _StubSolver(axisym=True)
        _load_flow_bc(2, {"type": "inlet", "velocity": [0.0, 0.02, 0.0],
                          "velocityProfile": "parabolic"}, lb, "down")
        face, arr = _prof_call(lb)
        assert face == 2
        assert arr.shape == (lb.nr, 3)
        z = arr[:, 1]
        # 环权重均值 = 声明速度（体积流量口径）
        r = (np.arange(lb.nr) + 0.5) / lb.nr
        assert np.average(z, weights=r) == pytest.approx(0.02, rel=1e-6)
        assert z[0] == z.max()                       # 轴心最大
        assert np.all(arr[:, 0] == 0.0) and np.all(arr[:, 2] == 0.0)

    def test_3d_z_normal_face(self):
        lb = _StubSolver(three_d=True, nx=6, ny=5, nz=2)
        _load_flow_bc(4, {"type": "inlet", "velocity": [0.0, 0.0, 0.03],
                          "velocityProfile": "parabolic"}, lb, "forward")
        face, arr = _prof_call(lb)
        assert face == 4
        assert arr.shape == (6, 5, 1, 3)                  # 法向轴在 2
        assert arr[:, :, 0, 2].mean() == pytest.approx(0.03, rel=1e-6)

    def test_si_units_convert_before_multiply(self):
        """basic.units: si 先换算成格子速度，乘子再作用（单位无关）。"""
        lb = _StubSolver(dx=5e-4, dt=1e-4)
        _load_flow_bc(0, {"type": "inlet", "velocity": [0.005, 0.0, 0.0],
                          "velocityProfile": "uniform"},
                      lb, "left", units="si")
        _, arr = _prof_call(lb)
        # 0.005 m/s × dt/dx = 0.001 LU，再乘全 1 乘子
        assert arr[0, :, 0, 0] == pytest.approx(0.001, rel=1e-6)

    def test_window_spec_reaches_field_shape(self):
        lb = _StubSolver(ny=30, nz=1)
        _load_flow_bc(0, {"type": "inlet", "velocity": [0.094, 0.0, 0.0],
                          "velocityProfile": {"type": "window", "width": 4 / 30}},
                      lb, "left")
        _, arr = _prof_call(lb)
        assert arr.shape == (1, 30, 1, 3)
        assert (arr[0, :, 0, 0] > 0).sum() == 4
        assert arr[0, :, 0, 0].max() == pytest.approx(0.094, rel=1e-6)

    def test_no_profile_key_means_no_setter_call(self):
        """向后兼容：不带 velocityProfile 时调用序列与改动前逐字一致。"""
        lb = _StubSolver()
        _load_flow_bc(0, {"type": "inlet", "velocity": [0.01, 0.0, 0.0]},
                      lb, "left")
        assert [c[0] for c in lb.calls] == [
            "set_BC", "set_v_BC_value"]

    def test_profile_on_non_inlet_face_is_rejected(self):
        lb = _StubSolver()
        with pytest.raises(ValueError, match=r"requires flow\.type=inlet"):
            _load_flow_bc(1, {"type": "wall", "velocityProfile": "parabolic"},
                          lb, "right")
        assert lb.calls == [], "rejected BC must not touch the solver"

    def test_profile_without_solver_support_is_rejected(self):
        class _Bare(_StubSolver):
            def __init__(self):
                super().__init__()
                del self.v_bc_profile

        lb = _Bare()
        with pytest.raises(ValueError, match="v_bc_profile"):
            _load_flow_bc(0, {"type": "inlet", "velocity": [0.01, 0, 0],
                              "velocityProfile": "parabolic"}, lb, "left")

    def test_profile_on_ax_radial_face_is_rejected(self):
        """ax 的 face 0/1 是轴与壁——速度 profile 无意义，显式拒绝。"""
        lb = _StubSolver(axisym=True)
        with pytest.raises(ValueError, match="axial faces"):
            _load_flow_bc(0, {"type": "inlet", "velocity": [0.01, 0, 0],
                              "velocityProfile": "parabolic"}, lb, "left")

    def test_face_tangent_layout_matches_field_shapes(self):
        lb2 = _StubSolver()
        assert _face_tangent_layout(lb2, 0) == ((lb2.ny, lb2.nz), 0)
        assert _face_tangent_layout(lb2, 2) == ((lb2.nx, lb2.nz), 1)
        lb3 = _StubSolver(three_d=True)
        assert _face_tangent_layout(lb3, 4) == ((lb3.nx, lb3.ny), 2)
        lbax = _StubSolver(axisym=True)
        assert _face_tangent_layout(lbax, 3) == ((lbax.nr,), None)


# ───────────────────────────────────────────────────────── validator ──
class TestValidator:
    def _run(self, bc, dim=2):
        errors, warnings = [], []
        _validate_boundary_conditions(bc, dim, errors, warnings)
        return errors

    def test_profile_on_inlet_is_accepted(self):
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0, 0],
                              "velocityProfile": "parabolic"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        assert self._run(bc) == []

    def test_profile_on_wall_is_an_error(self):
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0, 0]}},
            "right": {"flow": {"type": "wall", "velocityProfile": "parabolic"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        errors = self._run(bc)
        assert any("velocityProfile" in e and "type=inlet" in e for e in errors)

    def test_bad_profile_form_is_an_error(self):
        bc = {
            "left": {"flow": {"type": "inlet", "velocity": [0.01, 0, 0],
                              "velocityProfile": "bogus"}},
            "right": {"flow": {"type": "wall"}},
            "down": {"flow": {"type": "wall"}},
            "up": {"flow": {"type": "wall"}},
        }
        errors = self._run(bc)
        assert any("velocityProfile" in e and "unknown built-in" in e
                   for e in errors)


# ─────────────────────────────────────────────────── AST 门（防回退）──
def _function_node(path: pathlib.Path, name: str) -> ast.AST:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{path.name} has no function named {name!r}")


def _names_in(fn: ast.AST) -> set[str]:
    return {
        sub.attr if isinstance(sub, ast.Attribute) else sub.id
        for sub in ast.walk(fn)
        if isinstance(sub, (ast.Attribute, ast.Name))
    }


def test_two_d_per_step_stomp_is_guarded():
    """2D 的 update_bc_kernel 每步把 face-0 inlet 的 v_bc_profile 盖回 v_BC。

    这是本特性唯一的"每步" stomp 点（3D 的 update_bc_kernel 只碰
    inlet_flow 面；ax 走 _z_flow_bc_point）。若守卫被删，非均匀入口会在
    第一步之后被静默抹平——单测看不见，只有集成门会红，所以在这里用 AST
    先把"内核确实读了活跃旗"钉住。
    """
    names = _names_in(_function_node(SRC / "LBM2D" / "_boundary.py",
                                     "update_bc_kernel"))
    assert "v_bc_profile_active" in names, (
        "LBM2D/_boundary.py update_bc_kernel no longer consults "
        "v_bc_profile_active: a velocityProfile inlet would be flattened "
        "back to uniform on the first step"
    )


@pytest.mark.parametrize("rel,fn", [
    ("LBM2D/_initialize.py", "_init_boundary_face"),
    ("LBM3D/_initialize.py", "_init_boundary_face"),
])
def test_init_flatten_is_guarded(rel, fn):
    names = _names_in(_function_node(SRC / rel, fn))
    assert "v_bc_profile_active" in names, (
        f"{rel}::{fn} no longer consults v_bc_profile_active: init would "
        "re-flatten a loader-installed profile from the scalar v_BC"
    )


@pytest.mark.parametrize("rel,fn", [
    ("LBM_ax/_flow.py", "_z_flow_bc_point"),
    ("LBM_ax/_slbm.py", "_slbm_bc_face"),
])
def test_ax_inlet_reads_the_profile_field(rel, fn):
    names = _names_in(_function_node(SRC / rel, fn))
    assert "v_bc_profile" in names and "v_bc_profile_active" in names, (
        f"{rel}::{fn} no longer reads v_bc_profile: the axisymmetric "
        "velocityProfile inlet would silently fall back to uniform bc_v"
    )
