"""ax 粘性口径转换的**语料侧**合同（与 `tests/axisym/test_ax_viscosity_is_kinematic.py`
配对，两份不重叠）。

上游 `8bc846d3`「粘性口径改为运动粘度（去掉 3*visco/rho）」把 26 个站点的
`tau = 3*visco/rho + 0.5` 改成 `tau = 3*visco + 0.5`。那一支的门把**代码**侧钉得很死
（核内不得再除密度、MRT 率集同步、docstring 单位）——但没有回答另一半问题：

  **仓库里有没有一个配置，它的 `viscosity.value` 是按旧口径写死的？**

这不是装饰性的担心，它有唯一的答案并且答案是红的：`configs/ax_strict_conservation.yaml`
的注释逐字写着「气相 ρ0 被抬到 100 kg/m³ … 故 μ **同比放大**」，即该 value 里含着
一个 ×100 的补偿，用来抵消 `8bc846d3` 删掉的那个 `/rho`。口径一改，补偿不再被抵消
⇒ 该夹具按 `nu_lu = 5.0` 运行，而它自己声明的工作点是 `nu_lu ≈ 0.05`（tau 15.5 对
0.65，差 100 倍）。它正是慢道上那三条红腿（`test_ax_strict_multiphysics_conservation`）
的夹具。

⇒ 本模块把「口径变更 ⇒ 语料必须重新推导」钉成可执行判据，而不是靠人在提交信息里
记得。三件事分别有腿：
  ① 夹具声明的工作点 == 加载器**实际会算出的** `nu_lu`（公式从 `_io.py` 的 AST 里读，
     不在测试里抄第二份 —— 台账 A38「判据的第二份抄本」）；
  ② 配置注释不得再声称一个已被作废的补偿（代码修了、头还挂着 = 本仓老失败形态）；
  ③ 全队 ax 配置里「初密度离开 1」的集合必须等于清单 —— 新增一份就是要重新做一次
     这次推导，否则它会静默地按 100 倍错的粘度跑。

道次：纯 Python、零 Taichi、零场分配，默认道收集（`tests/axisym/` 那支配对门全在
slow 道 ⇒ 若本模块也放 slow，口径变更后再没有任何默认道判据能看见语料失配）。
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from config_corpus import shipped_configs
from ruamel.yaml import YAML

_ROOT = Path(__file__).resolve().parents[2]
_IO = _ROOT / "src" / "LBM" / "LBM_ax" / "_io.py"
_CONFIGS = _ROOT / "configs"
_FIXTURE = _CONFIGS / "ax_strict_conservation.yaml"

# 该夹具注释里声明的工作点（nu_lu，无量纲格点运动粘度）与它对应的 tau / omega。
_OPERATING_NU_LU = 0.05
# 清单：允许初密度不等于 1 的 ax 配置（仓库相对路径）。见模块 docstring ③。
_OFF_UNITY_DENSITY_CONFIGS = {"configs/ax_strict_conservation.yaml"}

_yaml = YAML(typ="safe")


def _load(path: Path):
    try:
        return _yaml.load(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_axial(cfg) -> bool:
    basic = cfg.get("basic") if isinstance(cfg, dict) else None
    return isinstance(basic, dict) and basic.get("axisym") is True


# ─────────────── ① 加载器公式：从 AST 读，不抄第二份 ───────────────

def _visco_assignment_shape() -> str:
    """返回 `AxialIoMixin.set_viscosity` 里给 `self.visco` 赋值的**算式形状**。

    规范化写法：变量一律缩成叶子名，`self.dt` -> `dt`、`self.dx**2` -> `dx**2`，
    于是本函数给正常实现返回 `"mu*dt/dx**2"`。测试自己按同一形状求值 ——
    所以这条腿测的是「加载器的换算式还是不是我用的这个」，不是「我算得对不对」。
    """
    tree = ast.parse(_IO.read_text(encoding="utf-8"))

    def find_func(node, name):
        for child in ast.walk(node):
            if isinstance(child, ast.FunctionDef) and child.name == name:
                return child
        return None

    def leaf_name(expr) -> str:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):          # self.dt / self.dx
            return expr.attr
        if isinstance(expr, ast.Constant):
            return repr(expr.value)
        if isinstance(expr, ast.BinOp):
            op = {ast.Mult: "*", ast.Div: "/", ast.Pow: "**", ast.Add: "+",
                  ast.Sub: "-"}.get(type(expr.op))
            if op is None:
                return "?"
            return f"{leaf_name(expr.left)}{op}{leaf_name(expr.right)}"
        return "?"

    setter = find_func(tree, "set_viscosity")
    assert setter is not None, "ax 的 set_viscosity 不见了：本门的读取口径需重判"
    for stmt in ast.walk(setter):
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if (isinstance(tgt, ast.Attribute) and tgt.attr == "visco"
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"):
                    return leaf_name(stmt.value)
    raise AssertionError("set_viscosity 里没有 self.visco = ... 赋值")


def _nu_lu_from_config(cfg, formula: str) -> float:
    """按 `formula` 描述的换算式求值；公式不是预期形状时**响亮拒绝**而不是默认套用一个。"""
    if formula != "mu*dt/dx**2":
        pytest.fail(
            f"加载器的粘度换算式变成了 `{formula}`，而本门按 `{_OPERATING_NU_LU}` "
            "推导工作点的方式与该公式绑定。请同步改本模块的求值与形状断言 —— "
            "不要放宽它：这个断言存在的意义就是「公式变了，工作点判据必须重新推导」。")
    value = float(cfg["flowProperties"]["viscosity"]["value"])
    dt = float(cfg["timeControl"]["DT"])
    dx = float(cfg["spaceControl"]["DX"])
    return value * dt / dx ** 2


def test_loader_formula_is_the_one_this_gate_assumes():
    shape = _visco_assignment_shape()
    assert shape == "mu*dt/dx**2", f"unexpected shape: {shape}"


def test_the_fixture_lands_on_its_stated_operating_point():
    """`8bc846d3` 之后 value 就是 nu_lu 本身：夹具注释写的 0.05 必须真的是算出来的数。"""
    cfg = _load(_FIXTURE)
    assert isinstance(cfg, dict), f"{_FIXTURE.name} 读不到"
    nu_lu = _nu_lu_from_config(cfg, _visco_assignment_shape())
    assert nu_lu == pytest.approx(_OPERATING_NU_LU, rel=1e-12), (
        f"nu_lu = {nu_lu:g}，夹具声明的工作点是 {_OPERATING_NU_LU:g} —— "
        f"差 {nu_lu / _OPERATING_NU_LU:g} 倍。该夹具的守恒台账门是按工作点推的 "
        "tau/omega 建的，跑在别的粘度上读到的不是同一道题。")


def test_the_derived_relaxation_is_not_clamp_fed():
    """工作点必须落在 ax BGK 的**可达**区间内（tau=3*nu+0.5，omega 不得撞上限）。

    撞上限的夹具会被 `OMEGA_BGK_MAX` 静默夹紧 ⇒ 粘度值不再是它自己声明的那个数，
    上面那条腿就变成装饰。上限从 `constant.py` 读，不写死。
    """
    const = (_ROOT / "src" / "LBM" / "util" / "constant.py").read_text(encoding="utf-8")
    #: OMEGA_BGK_MAX became a DERIVED value (`1.0 / TAU_MIN`) rather
    # than a bare literal, so the source-line float() parse this used to do now
    # raises.  Import it -- reading the value the code actually uses is also the
    # stronger check: a source-text parse can disagree with what is imported.
    from LBM.util.constant import OMEGA_BGK_MAX as cap
    assert "OMEGA_BGK_MAX" in const, "OMEGA_BGK_MAX 已不在 constant.py：本腿失去意义"
    tau = 3.0 * _OPERATING_NU_LU + 0.5
    omega = 1.0 / tau
    assert omega < cap, (
        f"工作点 omega = {omega:.4f} >= 上限 {cap} -> 会被夹紧，"
        "夹具粘度不再等于声明值，工作点门失效")
    assert abs(tau - 0.65) < 1e-12, tau


# ─────────────── ② 注释不得替一个已作废的口径说话 ───────────────

def _viscosity_comment_block(cfg_path: Path) -> str:
    """取 `viscosity:` 块里 `value:` 之前的注释行（口径出处的承载体）。

    块里还夹着 `type: constant` 这类兄弟键 —— 它们不是块尾，注释可能写在它们
    之后，所以只有 `value` 才是终止符。（第一版把「任何非注释行」当块尾，
    `type:` 一行就把注释读空了 ⇒ 「探测器自己失明」的同族，见本模块 docstring。）
    """
    out = []
    seen = False
    for ln in cfg_path.read_text(encoding="utf-8").splitlines():
        if not seen:
            if ln.strip().startswith("viscosity:"):
                seen = True
            continue
        s = ln.strip()
        if s.startswith("value"):
            break
        if s.startswith("#"):
            out.append(s)
    return "\n".join(out)


# 「同比放大」这类说法只在旧口径（tau = 3*nu/rho）下成立；rho0=100 的补偿
# 在新口径下没有任何东西抵消，因此注释里不许再留它。
_RETIRED_COMPENSATION_PHRASES = ("同比放大", "同比补偿")


def test_the_fixture_comment_does_not_defend_a_retired_convention():
    block = _viscosity_comment_block(_FIXTURE)
    assert block, "viscosity 块的注释消失了：工作点出处没人记了"
    for phrase in _RETIRED_COMPENSATION_PHRASES:
        assert phrase not in block, (
            f"注释仍在说「{phrase}」——那是旧口径（tau 含 /rho）下的补偿理由。"
            "8bc846d3 之后 value 就是 nu_lu，补偿必须落到 value 自身，"
            "注释要改成描述新口径（代码已改、头还挂着 = 本仓 A8/A41 同族）。")
    assert "0.05" in block, (
        "注释不再声明工作点：那上面两条腿的锚就没有出处了。"
        "要么改判据要么把出处写回来，别让它变成无源断言。")


def test_the_comment_reader_has_teeth(tmp_path):
    """种回验证：把「同比放大」塞回注释、值改成 2.5e-3 ⇒ 两条判据必须都报。

    读空了的注释探测器和扫不到东西的清单一样危险（本模块第一版就栽过一次：
    `type: constant` 那行被当成块尾，注释恒空 ⇒ ② 那条腿空转）。
    """
    src = _FIXTURE.read_text(encoding="utf-8")
    planted = src.replace(
        "    type: constant\n",
        "    type: constant\n    # 气相 rho0 被抬到 100，故 mu 同比放大。\n",
    ).replace("value: 2.5e-5", "value: 2.5e-3")
    assert planted != src, "种回锚点没命中（配置形状变了）：本腿现在是装饰"
    bad = tmp_path / "planted_retired_comment.yaml"
    bad.write_text(planted, encoding="utf-8")
    block = _viscosity_comment_block(bad)
    assert any(p in block for p in _RETIRED_COMPENSATION_PHRASES), (
        "种回的旧口径说法没被读到 -> 注释探测器失明")
    cfg = _load(bad)
    assert _nu_lu_from_config(cfg, _visco_assignment_shape()) == pytest.approx(5.0), (
        "种回的 2.5e-3 没被算成 5 -> 工作点探测器失明")


# ─────────────── ③ 语料清单：谁还敢把初密度设离 1 ───────────────

def off_unity_density_configs(paths) -> set[str]:
    """在给定文件集里返回 ax 且 `initialCondition.flow.rho` 明显不等于 1 的相对路径。

    枚举**不在这里做** —— 由调用方给（在役集走 `config_corpus.shipped_configs()`，
    种回腿给临时目录里的清单）。同名判据的两份抄本会各自漂移，语料口径也一样。
    按 **YAML 解析值**数，不按文本数（本仓教训：列对齐写法 `axisym    : true`
    让文本口径恰好漏掉最不该漏的一批）。
    """
    hits = set()
    root = _ROOT
    for path in sorted(paths):
        cfg = _load(path)
        if not isinstance(cfg, dict) or not _is_axial(cfg):
            continue
        rho = ((cfg.get("initialCondition") or {}).get("flow") or {}).get("rho")
        if isinstance(rho, (int, float)) and abs(float(rho) - 1.0) > 0.05:
            try:
                hits.add(Path(path).relative_to(root).as_posix())
            except ValueError:
                hits.add(Path(path).name)      # 种回腿用的临时树，按文件名认领
    return hits


def test_the_corpus_matches_the_declared_off_unity_list():
    found = off_unity_density_configs(shipped_configs())
    assert found == _OFF_UNITY_DENSITY_CONFIGS, (
        f"实读 {sorted(found)} != 清单 {sorted(_OFF_UNITY_DENSITY_CONFIGS)}。"
        "初密度离开 1 的 ax 夹具是粘性口径变更唯一会**放大**的地方（rho 恰好是旧"
        "公式的除数），新增一份就必须按新口径重新推导它的 value，并把它加进清单；"
        "删掉一份则说明该夹具退役，清单要跟着走。")


def test_the_detector_has_teeth(tmp_path):
    """种一份 `rho: 5.0` 的 ax 配置 ⇒ 必须被点名。扫不到东西的清单是一条假绿门。"""
    src = _FIXTURE.read_text(encoding="utf-8")
    planted = src.replace("rho: 100.0", "rho: 5.0")
    assert planted != src, "夹具里找不到 rho: 100.0 锚点，种回无效"
    bad = tmp_path / "planted_off_unity.yaml"
    bad.write_text(planted, encoding="utf-8")
    # 谓词回的是「相对仓库根的路径」（本仓 tmp_path 就在 _tmp/wstmp 下，所以种下的
    # 文件也照样有相对形式）—— 断言用同一种形状，别跟文件名比。
    assert off_unity_density_configs([bad]) == {bad.relative_to(_ROOT).as_posix()}

    # 反向：一份 rho 恰为 1 的孪生体必须**不**被点名（否则清单在什么都上报）。
    twin = tmp_path / "unity_twin.yaml"
    twin.write_text(src.replace("rho: 100.0", "rho: 1.0"), encoding="utf-8")
    assert twin.name not in {Path(p).name for p in
                             off_unity_density_configs([bad, twin])}, (
        "rho == 1 的配置也被点名 -> 判据在报「文件存在」而不是「密度偏离 1」")


def test_the_scan_actually_reads_the_corpus():
    """自证分母：跟踪语料 >= 200 份，其中 ax >= 100 份。"""
    paths = shipped_configs()
    assert len(paths) >= 200, f"只看到 {len(paths)} 份配置：语料口径读错了"
    ax = sum(1 for p in paths
             if isinstance((c := _load(p)), dict) and _is_axial(c))
    assert ax >= 100, f"ax 配置只读到 {ax} 份：口径失明"
