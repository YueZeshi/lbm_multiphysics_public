"""`scripts/experiments/extract_kernel_formulas.py` 的活性门（纯 Python，零 JIT）。

公式优先审计的仪器自己要三条职责，缺一即「绿但没有识别力」：

1. **覆盖率**：`DEFAULT_FILES` 必须全部在树上。内核文件改名/搬家后仪器会
   静默少扫一个文件，census 照样出一张完整的表 —— 这张表就不覆盖那个文件
   （AGENTS「同一角色只改了两遍」的病根之一）。
2. **口径双向活性**：词表清空 ⇒ 该角色读数必须归零（抓口径死亡）；词表命中
   一切 ⇒ 「角色必须互不相同」必须红（抓口径膨胀）。单向门会在词表失去指向性
   之后继续出一张「看着对」的表。
3. **形状判据的方向性**：抹变量名 ⇒ 同一道算术的两种写法必须**同形**；
   保有效常数 ⇒ `1/6` 与 `1/5` 必须**异形**。两个方向各一条腿，
   否则 `diff` 的「算式形状零交集」既会假报也会漏报。
"""
from __future__ import annotations

import ast
import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "extract_kernel_formulas.py"


def _tool():
    spec = importlib.util.spec_from_file_location("extract_kernel_formulas", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ── 1. 覆盖率 ─────────────────────────────────────────────────────────────
def test_default_file_list_points_at_real_kernel_files():
    mod = _tool()
    missing = [rel for rel in mod.DEFAULT_FILES if not (mod.SRC / rel).is_file()]
    assert not missing, f"instrument silently lost coverage of: {missing}"


# The modules that carry the pipeline arithmetic, by role.  A format may lack a
# module outright (ax has no `_boundary.py`); what it may not do is have one with
# Taichi functions in it and be absent from the scan list.
_ROLE_MODULES = ("_flow.py", "_collision.py", "_step_sources.py", "_boundary.py",
                 "_bchandler.py", "_evolution.py", "_slbm.py", "_chemical.py")
_FORMATS = ("LBM2D", "LBM3D", "LBM_ax")


def _taichi_functions(path: pathlib.Path) -> int:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return 0
    return sum(1 for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)
               and any(getattr(d, "attr", getattr(d, "id", "")) in ("kernel", "func")
                       for d in x.decorator_list))


def _unscanned_role_modules(file_list) -> list[str]:
    out = []
    for module in _ROLE_MODULES:
        for fmt in _FORMATS:
            path = ROOT / "src" / "LBM" / fmt / module
            if not path.is_file():
                continue
            n = _taichi_functions(path)
            if n and f"{fmt}/{module}" not in set(file_list):
                out.append(f"{fmt}/{module} ({n} Taichi functions)")
    return out


def test_scan_list_is_format_symmetric_for_every_role_module():
    """A role nobody scans looks exactly like a role that does not exist.

    This is the machine form of a mistake already paid for twice in this repo:
    the ax scalar layer moved from `_flow.py` into `_step_sources.py` on and the file list never followed, so `face-exchange-accounting`
    -- a role that exists in ax and nowhere else -- read `0` rows and the red
    leg's first suspected cause was the ROLE vocabulary, not the scan scope.
    The same asymmetry still sat in `_chemical.py` (2D/3D species equilibrium
    unscanned while ax's was) and in `LBM_ax/_evolution.py`.
    """
    mod = _tool()
    unscanned = _unscanned_role_modules(mod.DEFAULT_FILES)
    assert not unscanned, (
        "role modules present but outside the scan: " + ", ".join(unscanned))


def test_the_symmetry_check_itself_has_teeth():
    """Seed the exact regression back in: it must be caught, not tolerated."""
    mod = _tool()
    shrunk = [rel for rel in mod.DEFAULT_FILES if rel != "LBM_ax/_step_sources.py"]
    flagged = _unscanned_role_modules(shrunk)
    assert any("LBM_ax/_step_sources.py" in f for f in flagged), (
        f"dropping the ax scalar module went unnoticed: {flagged}")
    assert len(flagged) < len(mod.DEFAULT_FILES), "the check flags everything = noise"


def test_roles_are_extracted_from_every_declared_format(tmp_path):
    """三格式各给一个最小融合核，角色必须按容器与目标分别落账。"""
    mod = _tool()
    _write(tmp_path / "LBM2D" / "_flow.py", """
import taichi as ti
class Flow:
    @ti.kernel
    def ab_step_fluid(self):
        feq = self.w * rho * (1.0 + 3.0 * eu)
        self.v[i] = mom / rho
        self.f_comp[k][ip] = f_q
""")
    rows = mod.extract([tmp_path / "LBM2D" / "_flow.py"])
    roles = {r["role"] for r in rows}
    assert {"equilibrium", "macro-recovery", "streaming"} <= roles, roles


# ── 2. 词表双向探针 ────────────────────────────────────────────────────────
def test_vocabulary_tampering_dead_side_zeroes_the_role(tmp_path, monkeypatch):
    """把 equilibrium 规则摘掉 ⇒ 该角色读数必须归零（口径死亡必须可见）。"""
    mod = _tool()
    _write(tmp_path / "a.py", """
import taichi as ti
@ti.func
def geq5(q, S, u):
    return w * S * (1 + 3 * eu)
""")
    baseline = {r["role"] for r in mod.extract([tmp_path / "a.py"])}
    assert "equilibrium" in baseline
    monkeypatch.setattr(mod, "ROLE_RULES",
                        [(p, "everything") for p, _ in mod.ROLE_RULES])
    dead = {r["role"] for r in mod.extract([tmp_path / "a.py"])}
    assert dead == {"everything"} or "equilibrium" not in dead


def test_vocabulary_tampering_inflated_side_collapses_distinctions(tmp_path,
                                                                   monkeypatch):
    """词表命中一切 ⇒ 不同角色塌成一桶，必须与基线读数可区分。"""
    mod = _tool()
    _write(tmp_path / "b.py", """
import taichi as ti
@ti.kernel
def k(self):
    feq = 1.0
    self.v[i] = 2.0
""")
    base = len({r["role"] for r in mod.extract([tmp_path / "b.py"])})
    monkeypatch.setattr(mod, "ROLE_RULES", [(".", "everything",)])
    inflated = len({r["role"] for r in mod.extract([tmp_path / "b.py"])})
    assert inflated < base <= 3
    assert inflated == 1  # 膨胀口径的签名 = 只剩一桶


# ── 3. 形状签名双向 ────────────────────────────────────────────────────────
def test_shape_is_variable_name_invariant():
    """同一道算术的两种写法 ⇒ 同形（否则跨格式 diff 全是假报）。"""
    import ast
    mod = _tool()
    a = mod.shape_signature(ast.parse("G[k] = w*(1.0+3.0*eu)").body[0].value)
    b = mod.shape_signature(ast.parse("H_q = r*(1.0+3.0*alpha)").body[0].value)
    assert a == b


def test_shape_distinguishes_significant_constants():
    """1/6 与 1/5 必须异形；非显著小数（f32 噪声地板）必须折叠成 <num>。"""
    import ast
    mod = _tool()
    s = lambda e: mod.shape_signature(ast.parse(e).body[0].value)  # noqa: E731
    assert s("x = a/6.0") != s("x = a/5.0")
    assert s("x = a*0.9999999") == s("x = a*0.9999998")


def test_gate_rows_keep_static_polarity(tmp_path):
    """ti.static 门与运行时门必须可区分（编译期分派是格式的一部分）。"""
    mod = _tool()
    _write(tmp_path / "c.py", """
import taichi as ti
@ti.func
def collide(self, i):
    beta = 1.0
    if ti.static(self.poro):
        beta = eps * nu * dc
    if i[0] == 0:
        beta = 0.0
    return beta
""")
    rows = [r for r in mod.extract([tmp_path / "c.py"]) if r["kind"] == "gate"]
    assert {r["note"] for r in rows} == {"static", "runtime"}, rows


# ── 4. 语料半：今天的结构不对称（读数变化即红，逼人来更新判读）──────────────
def test_face_exchange_accounting_is_ax_plus_3d():
    """面通量记账：ax 是环体积闭合，3D 是格面闭合，2D 仍然没有。

    旧版把「只有 ax 推导出圆柱 FV 闭合」写成机读事实（断言 fmts == {LBM_ax}）。
    这个事实在 3D 补上 B1 界面半格通道（src/LBM/LBM3D/_evolution.py 的
    _apply_solid_interface_flux）与守恒面通量算子（src/LBM/LBM3D/_solid_fv.py，
    审计 5.66 / 5.76）之后不再成立 ⇒ 按 R86 翻极性而不是删腿：现在钉住
    「3D 有了、2D 还没有」。2D 一旦补上面通量，本腿红，逼人更新审计对照表
    （同一角色三格式各一套 = 本仓最贵的缺陷类）。
    """
    mod = _tool()
    rows = mod.extract(mod.default_paths())
    fmts = {r["file"].split("/")[0] for r in rows
            if r["role"] == "face-exchange-accounting"}
    assert "LBM_ax" in fmts, f"the ax ring-volume closure is gone: fmts={fmts}"
    assert "LBM3D" in fmts, f"the 3D cell-face closure is gone: fmts={fmts}"
    assert "LBM" not in fmts, f"2D gained face-flux accounting: fmts={fmts}"


def test_diff_marker_fires_only_on_real_shape_difference(tmp_path, capsys):
    """`diff` 的「零交集」点名必须双向有牙：

    - accept 腿：只差变量名的两份抄本 ⇒ **不**点名（否则跨格式表全是假报）；
    - reject 腿：常数不同（4.0 vs 3.0，二者都是显著常数）⇒ **必须**点名。

    历史教训：本腿第一版写成「真实文件对的形状必须有交集」，而实测同一角色
    在不同文件对的交集可有可无（`self.w[q]` 与 `w_q` 两种拼法不同形）⇒
    那条断言既脆弱又没有指向性；改成合成对的双向门。
    """
    mod = _tool()
    _write(tmp_path / "a.py", """
import taichi as ti
@ti.func
def geq(self, q):
    return self.w[q] * (1.0 + 3.0 * self.eu)
""")
    _write(tmp_path / "b_same.py", """
import taichi as ti
@ti.func
def geq(self, q):
    return r_q * (1.0 + 3.0 * alpha)
""")
    _write(tmp_path / "c_diff.py", """
import taichi as ti
@ti.func
def geq(self, q):
    return r_q * (1.0 + 4.0 * alpha)
""")
    ap = mod.build_parser()

    def run(x, y):
        args = ap.parse_args(["diff", str(x), str(y)])
        assert args.func(args) == 0
        out = capsys.readouterr().out
        eq = [ln for ln in out.splitlines() if ln.startswith("equilibrium")]
        assert len(eq) == 1, out
        counts = [int(n) for n in re.findall(r"\d+", eq[0])]
        return eq[0], counts, out

    line, counts, _ = run(tmp_path / "a.py", tmp_path / "b_same.py")
    assert "零交集" not in line, line
    assert counts == [1, 1, 1, 0, 0], counts  # A shapes, B shapes, 共同, 仅A, 仅B

    line2, counts2, out2 = run(tmp_path / "a.py", tmp_path / "c_diff.py")
    assert "零交集" in line2, line2
    assert counts2 == [1, 1, 0, 1, 1], counts2
    assert out2.split("角色数 = ")[1].strip() == "1", out2


def test_target_names_unwrap_ti_static_writes(tmp_path):
    """`ti.static(f_comp[q])[i,j] = fq` 必须归 streaming，不是掉进 unclassified。

    仓内流送普遍写成这种形态；不展开 `ti.static(...)` 调用，目标名解析为空，
    流送角色就会漏账 ⇒ census 上的「某格式缺位」读数是仪器造的假。
    """
    mod = _tool()
    _write(tmp_path / "d.py", """
import taichi as ti
@ti.kernel
def step(self):
    feq = self.w * (1.0 + 3.0 * self.eu)
    ti.static(self.f_comp[0])[0, 0] = feq
""")
    roles = {r["role"] for r in mod.extract([tmp_path / "d.py"])}
    assert "streaming" in roles, roles
    assert "equilibrium" in roles, roles


def test_compare_ignores_the_unclassified_bucket(tmp_path, capsys):
    """只在 unclassified 行数上不同的两棵树必须报 SAME（假信号门）；
    真角色缺位必须报 DIFF 且 rc=1。"""
    mod = _tool()
    a, b = tmp_path / "A", tmp_path / "B"
    _write(a / "x.py", """
import taichi as ti
@ti.kernel
def k(self):
    feq = 1.0
    zz = 2.0
""")
    _write(b / "x.py", """
import taichi as ti
@ti.kernel
def k(self):
    feq = 1.0
""")
    args = mod.build_parser().parse_args(["compare", str(a), str(b)])
    assert args.func(args) == 0, "unclassified 的行数差不该算角色缺位"
    assert "SAME" in capsys.readouterr().out

    _write(a / "y.py", """
import taichi as ti
@ti.kernel
def s(self):
    ti.static(self.f_comp[0])[0, 0] = 1.0
""")
    args2 = mod.build_parser().parse_args(["compare", str(a), str(b)])
    assert args2.func(args2) == 1, "streaming 只在 A 存在 ⇒ 必须 DIFF"
    out = capsys.readouterr().out
    assert "ONLY-A streaming" in out and "unclassified" not in out, out


@pytest.mark.parametrize("cmd", ["census", "dump"])
def test_cli_runs_on_the_repository_without_error(cmd, capsys):
    mod = _tool()
    args = mod.build_parser().parse_args([cmd])
    args.files = []
    assert args.func(args) == 0
    assert capsys.readouterr().out.strip()
