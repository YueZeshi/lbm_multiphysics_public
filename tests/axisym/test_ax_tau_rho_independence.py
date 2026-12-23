"""ax 松弛时间与格点密度无关 —— §3.8「stale-tau」登记缺陷的**退役门**。

**被退役的登记**（ §3.8，round 7）：
ab_step_fluid 里同一个格子用了两个松弛时间——先按 rho_guess 定 τ 去重构几何因子，
再用重构出的 rho 重算 τ 给碰撞：

    rho_guess = ti.max(self.LBM.rho[i, j], EPS)
    tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess     # (1) 传给 _macro_local
    rho, u, acceleration = self._macro_local(G, r, tau_paper, i, j)
    tau_paper = 3.0 * self._mu_lu(i, j) / rho           # (2) 用新密度重算，碰撞用它

当时实测 f_stale/f_now = 1.00000（rho 场与 G 同步），判为「真实但**未激活**的潜伏
风险」，并写明「本轮未改（改了就是物理变更，需要位级 A/B）」。

**为什么它现在不再存在**（本门钉的就是这一条）：粘性口径在 改成**运动
粘度**（计划 §3.52）之后，ax 流动核里再没有一处 τ 读密度——两处 tau_paper 都变成
同一个与 ρ 无关的 "3.0 * self._mu_lu(i, j)"，而 _mu_lu 读的是孔隙气温度（TS）而不是
G。两次赋值恒等 ⇒ 潜伏路径在结构上消失，「外科式修法」已无对象。

**为什么值得为一条「已消失的缺陷」立门**：复盘的根因是「默认路径 = 历史兼容层」，而
这类潜伏缺陷的寿命等于没人记得它的年限。门把「它为什么没了」变成会执行的东西，顺带
挡住 /rho 从别处长回来（_mu_lu 的 docstring 明写 "Do not reintroduce a /rho here"，
但 docstring 不是门）。

**门的形状**（零 JIT、纯 AST，默认道）：

1. **覆盖率腿**——必须真的读到 _flow.py，且 _macro_local 调用点 >= 5（仓规：门出了绿
   判据之前，先问它是否读到了东西）。
2. **主判据**——_flow.py 里任何 tau* 局部赋值、以及 _macro_local 的**任何位置实参**，
   都不得读 rho* 名字。判据比缺陷本身宽：它同时覆盖 §3.8 的 pre/post 形态、plain
   路径的内联 "/ti.max(self.LBM.rho, EPS)" 形态，以及同一提交里 §3.8 没登记的
   "tau1 = 3*mu/rho1" 一类。
3. **签名判据（B）**——同一函数里 τ 局部量若在 _macro_local 调用前后各赋值一次，两
   个表达式必须逐 AST 相同。这是 stale-tau 的**签名**，比主判据更贴近缺陷本身。
4. **_mu_lu 腿**——该访问器自身不得读**格点密度场**（`self.LBM.rho` 或裸 `rho`
   名），否则主判据与 B 会同时失效（/rho 藏在访问器里时两把尺子一起瞎）。**例外**：
   kind 2 动力 Sutherland 要按 EOS 气态密度 `rho_mix = P0/(R_mix T)` 把 μ 换成 ν，
   它只读温度与组分、不读演进中的密度场，因此 `rho_mix` 不算回退（见 `_flow.py`
   的 `_mu_lu` docstring "the one correct division by rho"）。
5. **双向活性腿**——种回**真实的修复前片段**（逐字取自 8bc846d3^，出处钉在注释与一条
   git 比对腿上）必须报红；三条判据各自在自己的签名上响、且**不越界**（内联形态不触发
   B）。单向门会在口径失效后继续绿。
6. **量级 oracle**（纯 Python）——回答「这条潜伏路径一旦激活值多少 LU」。**它不是被测
   对象的副本**：它不读内核；同一条腿里同时断言「运动粘度口径逐位不变」与「动力学口径
   确实会变」，后者就是反平对照，用来证明夹具没有冻住。

⚠ **口径**：本门证明的是「τ 与 ρ 无关」这条**源码不变量**，不证明物理场不变——后者
由 scripts/experiments/ax_bitwise_ab.py 的位级腿负责。两者不要互相引用。
"""
from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
FLOW_REL = "src/LBM/LBM_ax/_flow.py"
FLOW = ROOT / FLOW_REL

# The commit that introduced the kinematic-viscosity convention; its parent tree
# still carries the density-dependent tau that this gate retires.
PREFIX_REF = "8bc846d3^"

MIN_MACRO_SITES = 5
_TAU_NAME = re.compile(r"^tau", re.IGNORECASE)
_RHO_NAME = re.compile(r"^rho", re.IGNORECASE)


def _leaf_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _reads_rho(node):
    return any(nm and _RHO_NAME.match(nm) for nm in (_leaf_name(s) for s in ast.walk(node)))


def _macro_calls(tree):
    out = [
        (n.lineno, n)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "_macro_local"
    ]
    return sorted(out, key=lambda p: p[0])


def tau_violations(src):
    """Main criterion: no relaxation time in the ax flow kernel may read density.

    Two shapes, because the defect existed in both:
      tau* = <expr reading rho>              (the ab_step_fluid pre/post pair)
      _macro_local(..., <expr reading rho>) (the plain-path inline form)
    """
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _TAU_NAME.match(node.targets[0].id)
            and _reads_rho(node.value)
        ):
            bad.append({
                "line": node.lineno,
                "shape": "tau-assignment",
                "text": ast.unparse(node).split("=", 1)[1].strip(),
            })
    for lineno, call in _macro_calls(tree):
        for idx, arg in enumerate(call.args):
            if _reads_rho(arg):
                bad.append({"line": lineno, "shape": f"macro-arg[{idx}]",
                            "text": ast.unparse(arg)})
    return bad


def recompute_violations(src):
    """Criterion B: the stale-tau SIGNATURE -- tau recomputed to a different
    expression on the far side of a _macro_local call."""
    tree = ast.parse(src)
    bad = []
    funcs = [n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in funcs:
        assigns = {}
        for node in ast.walk(fn):
            if (isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                assigns.setdefault(node.targets[0].id, []).append(
                    (node.lineno, ast.dump(node.value), ast.unparse(node.value)))
        for lineno, call in _macro_calls(fn):
            if len(call.args) < 3 or not isinstance(call.args[2], ast.Name):
                continue
            nm = call.args[2].id
            seq = assigns.get(nm, [])
            before = [a for a in seq if a[0] < lineno]
            after = [a for a in seq if a[0] > lineno]
            if before and after and before[-1][1] != after[0][1]:
                bad.append({
                    "func": fn.name,
                    "line": lineno,
                    "name": nm,
                    "before": before[-1][2],
                    "after": after[0][2],
                })
    return bad


def mu_lu_reads_lattice_density(src):
    """Reads of the EVOLVING lattice density inside ``_mu_lu`` (density-field reads).

    The retired defect divided by ``self.LBM.rho`` -- the density field, the same
    quantity ``rho_guess`` could desync from G.  It is NOT the same thing as the
    EOS gas density ``rho_mix = P0/(R_mix T)`` that the kind-2 dynamic Sutherland
    record needs to convert mu [Pa s] -> nu [m2/s]: that one reads temperature and
    composition only, so it is allowed here.  The criterion is therefore the
    *field read* (attribute ``.rho``) or a bare name ``rho``, not the ``rho*``
    prefix the two tau criteria use.
    """
    hits = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == "_mu_lu":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "rho":
                    hits.append(ast.unparse(sub))
                elif (isinstance(sub, ast.Name) and sub.id == "rho"
                        and isinstance(sub.ctx, ast.Load)):
                    hits.append(ast.unparse(sub))
    return hits


def _seed_factor(r_lu, tau):
    """The reconstruction factor f = r_lu/(r_lu + tau/3) that _macro_local applies."""
    return r_lu / (r_lu + tau / 3.0)


# ── verbatim fragments from the pre-fix tree (8bc846d3^) ────────────────────
# Provenance: "git show 8bc846d3^:src/LBM/LBM_ax/_flow.py" at the line numbers in
# each header.  test_embedded_fragments_still_match_the_pre_fix_tree re-reads git
# and fails if an edit drifts from the real former code.

_PREFIX_RECOMPUTE = """\
def ab_step_fluid(self):        # _flow.py:557-562 (pre-fix)
    r = self.LBM.r_field[i]
    G = self.LBM.G_comp[i, j]
    rho_guess = ti.max(self.LBM.rho[i, j], EPS)
    tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess
    rho, u, acceleration = self._macro_local(G, r, tau_paper, i, j)
    tau_paper = 3.0 * self._mu_lu(i, j) / rho
"""

_PREFIX_INLINE = """\
def aa_twisted_read_pair(self):  # _flow.py:1228-1230 (pre-fix)
    rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], 3.0 * self._mu_lu(iw, j) / ti.max(self.LBM.rho[iw, j], EPS), iw, j)
    rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], 3.0 * self._mu_lu(i2, j) / ti.max(self.LBM.rho[i2, j], EPS), i2, j)
    tau1 = 3.0 * self._mu_lu(iw, j) / rho1
"""

_PREFIX_RHO_WRITEBACK = """\
def aa_local_reverse(self):     # _flow.py:1339-1342 (pre-fix)
    r = self.LBM.r_field[i]
    rho_guess = ti.max(self.LBM.rho[i, j], EPS)
    tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess
    rho, u, acceleration = self._macro_local(self.LBM.G_buffer[i, j], r, tau_paper, i, j)
    self.LBM.rho[i, j] = rho
"""


# ── 1. coverage ─────────────────────────────────────────────────────────────


def test_gate_reads_the_ax_flow_kernel_file():
    """The scan must find the file AND enough macro_local sites to mean something."""
    assert FLOW.is_file(), f"missing {FLOW}"
    tree = ast.parse(FLOW.read_text(encoding="utf-8"))
    sites = _macro_calls(tree)
    assert len(sites) >= MIN_MACRO_SITES, (
        f"only {len(sites)} _macro_local call sites found (expected >= "
        f"{MIN_MACRO_SITES}); the scan lost its subject")
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_mu_lu" in funcs, "_mu_lu accessor is gone; its leg has no subject"
    taus = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and _TAU_NAME.match(n.targets[0].id)
    )
    assert taus >= 3, f"only {taus} tau assignments found; the main criterion is thin"


# ── 2. the retired defect cannot come back ─────────────────────────────────


def test_no_ax_relaxation_time_reads_density():
    bad = tau_violations(FLOW.read_text(encoding="utf-8"))
    assert not bad, f"ax relaxation time reads density again: {bad}"


def test_tau_local_is_not_recomputed_to_a_different_expression():
    bad = recompute_violations(FLOW.read_text(encoding="utf-8"))
    assert not bad, f"stale-tau signature reintroduced: {bad}"


def test_mu_lu_accessor_never_reads_the_lattice_density_field():
    hits = mu_lu_reads_lattice_density(FLOW.read_text(encoding="utf-8"))
    assert not hits, f"_mu_lu reads the lattice density field again: {hits}"


# ── 3. teeth: the real pre-fix tree must be rejected ───────────────────────


def test_the_real_pre_fix_fragments_are_rejected():
    for name, frag in (
        ("ab_step_fluid recompute", _PREFIX_RECOMPUTE),
        ("plain inline /rho args", _PREFIX_INLINE),
        ("rho field write-back", _PREFIX_RHO_WRITEBACK),
    ):
        assert tau_violations(frag), "main criterion cannot see the pre-fix form: " + name


def test_the_stale_tau_signature_is_rejected():
    bad_b = recompute_violations(_PREFIX_RECOMPUTE)
    assert bad_b, "criterion B cannot see the rho_guess -> rho recompute"
    hit = bad_b[0]
    assert "rho_guess" in hit["before"] and "/ rho" in hit["after"], (
        f"B fired on something else: {hit}")
    assert hit["func"], "B reported no enclosing function"


def test_each_criterion_is_specific():
    """The inline form must NOT trip B (no recompute there); the pre/post form
    trips both.  A criterion that fires on everything is decoration."""
    inline_bad_a = tau_violations(_PREFIX_INLINE)
    inline_bad_b = recompute_violations(_PREFIX_INLINE)
    assert inline_bad_a, "main criterion missed the inline /rho form"
    assert not inline_bad_b, (
        f"criterion B fired on a form with no recompute: {inline_bad_b}")
    both_a = tau_violations(_PREFIX_RECOMPUTE)
    both_b = recompute_violations(_PREFIX_RECOMPUTE)
    assert both_a and both_b, "the pre/post form must trip both criteria"


def test_the_mu_lu_leg_is_specific():
    """The leg must see a /rho against the density FIELD and still allow the EOS
    conversion the kind-2 dynamic Sutherland record needs (rho_mix is not a field)."""
    leaky = "def _mu_lu(self, i, j):\n    return self.LBM.visco / self.LBM.rho[i, j]\n"
    assert mu_lu_reads_lattice_density(leaky), (
        "the _mu_lu leg cannot see a /rho in the accessor")
    leaked_via_local = (
        "def _mu_lu(self, i, j):\n"
        "    rho = self.LBM.rho[i, j]\n"
        "    return self.LBM.visco / rho\n"
    )
    assert mu_lu_reads_lattice_density(leaked_via_local), (
        "the _mu_lu leg cannot see a density-field read laundered through a local")
    eos_conversion = (
        "def _mu_lu(self, i, j):\n"
        "    rho_mix = self.LBM._gas_p0 / (self.LBM._gas_R * T)\n"
        "    return mu_or_nu / rho_mix\n"
    )
    assert not mu_lu_reads_lattice_density(eos_conversion), (
        "the _mu_lu leg fires on the legitimate rho_mix = P0/(R T) conversion")
    clean = "def _mu_lu(self, i, j):\n    return self._nu_constant\n"
    assert not mu_lu_reads_lattice_density(clean), (
        "the _mu_lu leg fires on a clean accessor")


def test_clean_source_is_silent():
    clean = (
        "def ab_step_fluid(self):\n"
        "    tau_paper = 3.0 * self._mu_lu(i, j)\n"
        "    rho, u, a = self._macro_local(G, r, tau_paper, i, j)\n"
        "    tau_paper = 3.0 * self._mu_lu(i, j)\n"
    )
    assert not tau_violations(clean)
    assert not recompute_violations(clean)


def test_embedded_fragments_still_match_the_pre_fix_tree():
    """Provenance: the teeth must be the REAL former code, not a paraphrase.

    Skips loudly when git or the ref is unavailable -- a skip is NOT a green
    reading, so the other teeth legs carry the verdict on their own.
    """
    if shutil.which("git") is None:
        pytest.skip("git unavailable: embedded pre-fix fragments unverified")
    try:
        # encoding must be explicit: text=True alone decodes with the Windows
        # console codepage (GBK here) and dies on the tree's UTF-8 bytes -- the
        # same root cause as the _gbk_print_scan family (AGENTS retrospective C).
        pre = subprocess.run(
            ["git", "show", f"{PREFIX_REF}:{FLOW_REL}"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60, check=True,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"{PREFIX_REF} unreadable ({type(exc).__name__}): fragments unverified")

    for frag in (_PREFIX_RECOMPUTE, _PREFIX_INLINE, _PREFIX_RHO_WRITEBACK):
        for line in frag.splitlines():
            code = line.split("#", 1)[0].rstrip()
            if code.startswith("def ") or not code:
                continue
            assert code in pre, f"embedded fragment drifted from {PREFIX_REF}: {code!r}"


# ── 4. magnitude oracle: what the latent path would have been worth ────────


def test_kinematic_tau_is_invariant_to_a_density_desync_and_dynamic_is_not():
    r_lu, nu_lu = 0.5, 0.0225  # an inner row; production nu_lu for the 879 K leg
    rho_field, rho_from_G = 1.0, 1.1  # the plan's "rho field and G out of step"

    f_field = _seed_factor(r_lu, 3.0 * nu_lu)
    f_G = _seed_factor(r_lu, 3.0 * nu_lu)
    assert f_field == f_G, "kinematic tau moved under a density desync"

    d_field = _seed_factor(r_lu, 3.0 * (nu_lu * rho_field) / rho_field)
    d_G = _seed_factor(r_lu, 3.0 * (nu_lu * rho_field) / rho_from_G)
    rel = abs(d_G - d_field) / d_field
    assert rel > 1e-4, (
        f"dynamic tau barely moved under the same desync (rel={rel:.3e}); the oracle "
        "cannot resolve this defect and proves nothing")


@pytest.mark.parametrize("r_lu", [0.5, 1.5, 5.0])
def test_the_retired_path_would_have_shifted_the_radial_seed(r_lu):
    """The seed is -1/(6 r_lu); _macro_local scales it by the tau-dependent f.

    Reports what the latent path was worth at three radii using the SAME factor
    the kernel applies.  The current convention pins the seed exactly.
    """
    nu_lu = 0.0225
    rho_desync = 1.1
    seed_lu = 1.0 / (6.0 * r_lu)

    f_kin = _seed_factor(r_lu, 3.0 * nu_lu)
    f_dyn = _seed_factor(r_lu, 3.0 * nu_lu / rho_desync)

    shift_lu = abs(seed_lu * (f_dyn - f_kin))
    assert shift_lu > 0.0, f"r={r_lu}: the retired path moved nothing; fixture frozen"
    assert seed_lu * f_kin == seed_lu * _seed_factor(r_lu, 3.0 * nu_lu)
