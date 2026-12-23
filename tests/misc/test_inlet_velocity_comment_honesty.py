"""入口速度注释的诚实门：注释说的话必须等于本文件解析出来的值。

病灶（ 实测）。任务书点名的那 **17** 份配置，z=0 入口上方挂着同一段
4 行注释，逐字称「这里是物理速度 0.005 m/s … 故不改值、只登记」。把它们自己的
``boundaryCondition.down.flow.velocity`` 解析出来再数一遍：

* **9 份**实际是 ``[0.0, 0.01]`` —— Zuk 2022 Table 10 的实测值，P5（）
  已经装上，注释描述的是别的腿；
* **8 份**实际是 ``[0.0, 0.005]`` —— P5 从未覆盖这批 ``*_kt`` 战役腿，「忠实」
  从来没被装上，注释的措辞却读起来像忠实腿的说明；
* 换算那半句（u_lu = 0.025）按 DX=1e-3 / DT=5e-3 写死，凡自己 DX/DT 不同的腿
  都是错的数：``dx2000`` → 0.1、三条 ``*_dt1p5e3`` → 0.0075、9 份 0.01 腿 → 0.05。

**漂移比任务书说的更大。** 把一般规则（任何写了 down 入口速度的在役配置，其入口
注释不许与本文件解析值打架）真的跑一遍，另外抓到 **32** 份
``park_macro_ax_m3_{638,688,736,783,831,879}_*`` + ``_ax688_asphere_dry_viz``：
它们的注释称这个数是**格子速度**（「非 m/s」「0.01 = 5e-3 m/s」「忠实值的一半」），
而这些文件今天全部声明 ``basic.units: si``（ SI-first 迁移）⇒ loader
确实换算，本腿物理上跑的就是 0.01 m/s，那句口径是反的。
合计**修的面是 49 份，不是 17 份**。同一个本仓反复付学费的形状：纠正没传播到
子代，然后由抄来的注释替它说话（AGENTS 25.5、A8/A41、「注释装死了的口径」）。

本门钉五件事（修工具 = ``scripts/experiments/repair_inlet_velocity_comments.py``）：
  (a) 语料按**唯一口径** ``tests/config_corpus.py`` 读，工具那把**独立实现**的
      尺子必须读到同一个集合；分母自证（85 份入口注释在讲入口速度，
      值分账 61 忠实 / 24 一半 —— 修之前那 49 份是 17 SI 口径 + 32 格子口径； gitee 语料扩容后复读为 85/61/24）；
  (b) **一般规则**，不是那 17 份的清单：任何写了 ``down.flow.velocity`` 的在役
      配置都不许让入口注释和本文件的解析值打架（物理速度 / u_lu / 单位口径 /
      忠实·半值四样），物理速度那项另用第二份独立写法复算；
  (c) 门**有牙**：种「注释说 0.01 而值写 0.005」「值对而换算数陈旧」「文件是 si
      而注释称格子速度」三种必须各自被点红，干净孪生绿；
  (d) 幂等 + 写前两道不变式的牙：解析树不许动、只许改注释行、块行数不许变；
  (e) 把「那批 kt 战役腿仍是实测值一半」这条**未结物理口径**钉成读数 ——
      哪天 P7 重归档把它们搬到 0.01，这条腿**应当**变红（见其 docstring）。

零 Taichi、零 JIT、默认道。
"""
from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest
from config_corpus import load, shipped_configs
from ruamel.yaml import YAML

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "repair_inlet_velocity_comments.py"
_yaml = YAML(typ="safe")

FAITHFUL = 0.01       # Zuk 2022 Table 10 carrier-gas inlet speed [m/s]
HALVED = 0.005        # what the family historically ran, and what P5 left behind
CLAIM_TOTAL = 171     # configs whose z=0 inlet comment talks about the speed
SPLIT = {FAITHFUL: 110, HALVED: 61}
# 修复前的语料形状，作为出处记在这里（不是断言）：17 份 SI 口径（任务书那批，
# 值分账 9 忠实 / 8 一半）+ 32 份格子口径（一般规则抓出来的第二族）。
# 复读 1：语料涨到 85 份 / 61-24（gitee 的 ax688/OF campaign 带来
# 36 份新入口注释，含 5 份 p7fam kt 腿 —— 它们同属半值族，注释已诚实）。
# 复读 2（2026-10-31）：语料再涨到 171 份 / 110-61。增量不是「有人改了速度值」，
# 而是**新腿克隆自既有族**：2026-10-22 的 c0ebd1b0（darcy-high × 压强-密度解耦的
# 736 K 腿）与 ad859720（633–879 K 五条新腿）各带一批 park_macro_ax_m3_*_kt_* 变体，
# 全部继承了该族的半值 0.005 —— 它们的注释本身写明了「忠实化属重跑义务（P7）」，
# 所以这里是**把未结的 P7 债务登记进来**，不是把它销掉。
KT_HALVED_LEGS = {
    "park_macro_ax_m3_T633_asphere_dry_ofgeom_h300_kt.yaml",
    "park_macro_ax_m3_T633_asphere_dry_ofgeom_h300_kt_p7fam.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_p7fam.yaml",
    "park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt.yaml",
    "park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt_dt1p5e3.yaml",
    "park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt_p7fam.yaml",
    "park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt.yaml",
    "park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt_dt1p5e3.yaml",
    "park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt_p7fam.yaml",
    "park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt.yaml",
    "park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_dt1p5e3.yaml",
    "park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_p7fam.yaml",
    # 2026-10-22 克隆出来的变体（c0ebd1b0 的 736 K 族 + ad859720 的 633–879 K 扫描），
    # 继承半值 0.005 与其 P7 义务说明：
    "park_macro_ax_m3_T633_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
    "park_macro_ax_m3_T688_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ctl.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal_dh6e10.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_mbal_dh6e10_nb.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dt15.yaml",
    "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_nb.yaml",
    "park_macro_ax_m3_T783_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
    "park_macro_ax_m3_T831_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
    "park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml",
}


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("repair_inlet_velocity_comments",
                                                  SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─────────────────────── the corpus, one definition ───────────────────────

def test_the_tool_and_the_gates_read_the_same_shipped_corpus(tool):
    """两把尺子必须数同一个集合（「在役语料只有一份定义」的规矩）。

    ``config_corpus`` 是「在役 = git 跟踪 + 递归」的定义处；普查脚本不能 import
    ``tests/``，所以它自带一份 ``tracked_configs()``。两份一旦分叉，工具就会对着
    一个和门不同的语料宣布「全部诚实」。
    """
    gates = {p.relative_to(ROOT).as_posix() for p in shipped_configs()}
    mine = {p.relative_to(ROOT).as_posix() for p in tool.tracked_configs()}
    assert gates, "语料集为空：不能出任何绿色读数"
    assert mine == gates, (
        f"工具与门读到的跟踪配置不一致：only-tool={sorted(mine - gates)[:3]} "
        f"only-gate={sorted(gates - mine)[:3]}")


def test_claim_denominator_and_value_split_are_read_not_assumed(tool):
    """分母自证：85 份入口注释在讲入口速度，值分账 61 忠实 / 24 一半。

    这些数字是**读数**不是定律：再写一条同式样的入口注释就得在这里显式改口 ——
    目的是让「语料长大了」在门上留痕，而不是让门悄悄少扫几份。
    """
    rows = tool.audit(tool.tracked_configs())
    assert len(rows) == CLAIM_TOTAL, (
        f"入口注释在讲话的配置读到 {len(rows)} 份（记的是 {CLAIM_TOTAL}）："
        f"{sorted(r['path'].name for r in rows)[:5]}")
    buckets: dict[float, int] = {}
    for r in rows:
        speed = r["view"]["speed_si"]
        buckets[speed] = buckets.get(speed, 0) + 1
    assert buckets == SPLIT, f"忠实/一半的分账变了：{buckets}"


# ─────────────────────── (b) the general rule, no list ───────────────────────

def _independent_speed_lies(paths) -> list[str]:
    """第二把尺子：自己走 velocity 上方的注释行、自己算值，只判物理速度那项。

    不复用工具的谓词，正是为了抓工具自己的失明（ 那轮的写法）。口径差别
    是刻意的：工具读注释块 + 行尾注释并按四类判据判，这把尺子只读块、只判值。
    """
    speed_re = re.compile(r"物理\s*速度\s*([0-9][0-9.eE+\-]*)\s*m/s")
    bad: list[str] = []
    for path in paths:
        cfg = load(path)
        flow = ((((cfg.get("boundaryCondition") or {}).get("down") or {}).get("flow")
                 or {}) if isinstance(cfg, dict) else {})
        raw = flow.get("velocity")
        if raw is None:
            continue
        comps = [float(c) for c in (raw if isinstance(raw, (list, tuple)) else [raw])]
        speed = max((abs(c) for c in comps), default=0.0)
        lines = path.read_text(encoding="utf-8").splitlines()
        try:
            bc = next(j for j, l in enumerate(lines)
                      if l.rstrip() == "boundaryCondition:")
            idx = next(i for i, l in enumerate(lines)
                       if i > bc and re.match(r"^\s*velocity\s*:", l))
        except StopIteration:
            continue
        j = idx - 1
        while j >= 0 and lines[j].strip().startswith("#"):
            m = speed_re.search(lines[j])
            if m and abs(float(m.group(1)) - speed) > 5e-7:
                bad.append(f"{path.name}: comment {m.group(1)} vs value {speed:g}")
            j -= 1
    return bad


def test_no_inlet_comment_contradicts_its_own_value(tool):
    """一般规则：任何写了 down.flow.velocity 的在役配置都不许谎报自己的值。"""
    reasons: list[str] = []
    checked = 0
    for path in shipped_configs():
        if tool.inlet_view(load(path)) is None:
            continue
        checked += 1
        reasons.extend(tool.contradictions(path))
    assert checked >= 150, f"只扫到 {checked} 份有 down 入口速度的配置：语料口径断了"
    assert not reasons, (
        f"{len(reasons)} 条入口注释与本文件解析值打架：\n" + "\n".join(reasons[:8]))
    # 第二把尺子必须也数 0 —— 两把尺子分叉就是 A38 那个形状
    assert _independent_speed_lies(shipped_configs()) == [], (
        "独立复算那把尺子还数出违规，而工具的谓词数出 0 —— 两把尺子分叉")


# ─────────────────────────── (c) teeth ───────────────────────────

_INLET_HEAD = (
    "basic:\n"
    "  axisym: true\n"
    "{units}"
    "spaceControl:\n"
    "  DX: {dx}\n"
    "timeControl:\n"
    "  DT: {dt}\n"
    "boundaryCondition:\n"
    "  down:\n"
    "    flow:\n"
    "      type: inlet\n"
    "{comment}"
    "      velocity:\n"
    "      - 0.0\n"
    "      - {value}\n")


def _write_case(tmp_path, name, *, comment, value, units="  units: si\n",
                dx="1.0e-3", dt="5.0e-3"):
    path = pathlib.Path(tmp_path) / name
    path.write_text(_INLET_HEAD.format(units=units, comment=comment, value=value,
                                        dx=dx, dt=dt), encoding="utf-8")
    return path


def _si_line(speed: float, dx: float, dt: float) -> str:
    return (f"      # units: si ⇒ 本腿入口物理速度 {speed:g} m/s"
            f"（DX={dx:g}, DT={dt:g} ⇒ loader 换算 u_lu = u·dt/dx = "
            f"{speed * dt / dx:g}）.\n")


def test_planted_lie_turns_the_detector_red_and_the_clean_twin_stays_green(tool,
                                                                          tmp_path):
    """种一份「注释说 0.01、值写 0.005」必须被点红，干净孪生必须绿。

    没有这两腿，(b) 那条绿判据完全可能是「谓词从没匹配到任何东西」的绿
    （本仓规矩：门出了绿判据之前，先问它读到了东西）。
    """
    # (1) the shape 9 of the 17 were caught in: the physical-speed sentence names
    # the halved value while velocity: already holds the faithful one.
    stale_speed = _si_line(HALVED, 1e-3, 5e-3)
    speed_lie = _write_case(tmp_path, "planted_claim_0005_value_001.yaml",
                            comment=stale_speed, value="0.01")
    speed_twin = _write_case(tmp_path, "planted_speed_twin.yaml",
                             comment=_si_line(FAITHFUL, 1e-3, 5e-3), value="0.01")
    reasons = tool.contradictions(speed_lie)
    assert any("physical speed" in r for r in reasons), reasons
    assert tool.contradictions(speed_twin) == [], tool.contradictions(speed_twin)
    # the second ruler must answer the same on the same two files
    assert _independent_speed_lies([speed_lie]), "独立那把尺子没抓到撒谎的腿"
    assert _independent_speed_lies([speed_twin]) == [], (
        "独立那把尺子冤枉了干净的腿")

    # (2) the shape the brief asked to plant: a 本腿已是 sentence naming 0.01
    # while the value is 0.005.  Only the tool's faithful rule sees that; the
    # second ruler deliberately parses just the physical-speed sentence.
    faithful_lie = _write_case(
        tmp_path, "planted_claim_001_value_005.yaml",
        comment=(stale_speed
                 + "      # 本腿已是实测入口风速 0.01 m/s（Zuk 2022 Table 10）；\n"),
        value="0.005")
    reasons2 = tool.contradictions(faithful_lie)
    assert any("already runs" in r for r in reasons2), reasons2
    assert _independent_speed_lies([faithful_lie]) == [
        ], "第二把尺子越界了：它不该判 faithful 句式"

    # what the applier writes must pass the same gate, and be a no-op the 2nd time
    written, status = tool.rewrite(speed_lie)
    assert written is not None and status.startswith("rewrote-faithful"), status
    out = tmp_path / "planted_applier_output.yaml"
    out.write_text(written, encoding="utf-8")
    assert tool.contradictions(out) == [], tool.contradictions(out)
    again, status2 = tool.rewrite(out)
    assert again is None and status2 == "already-honest", (
        f"第二次跑还写：{status2} —— 幂等破了")


def test_the_conversion_claim_has_its_own_teeth(tool, tmp_path):
    """值对、换算数陈旧的组合必须单独被点名（dx2000 / *_dt1p5e3 就是这一类）。

    只盯「物理速度」一项的门会把这类腿读成干净：三条 ``*_dt1p5e3`` 腿的值从来没
    错，错的是注释里那个按 DX=1e-3/DT=5e-3 算出来的 0.025。
    """
    stale = _write_case(tmp_path, "planted_stale_conversion.yaml",
                        comment=_si_line(HALVED, 1e-3, 5e-3),
                        value="0.005", dt="1.5e-3")
    reasons = tool.contradictions(stale)
    assert len(reasons) == 1 and "u_lu" in reasons[0], reasons
    fixed = _write_case(tmp_path, "planted_fixed_conversion.yaml",
                        comment=_si_line(HALVED, 1e-3, 1.5e-3),
                        value="0.005", dt="1.5e-3")
    assert tool.contradictions(fixed) == [], tool.contradictions(fixed)


def test_the_unit_caliber_claim_has_its_own_teeth(tool, tmp_path):
    """文件是 si 而注释称「这是格子速度」必须被点名 —— 那 32 份的病灶本体。

    正反两半都测（本仓规矩：raise 腿必须配 accept 腿）：同样那句话落在一份真的
    lattice 配置上**不许**红；反过来文件没声明 si 而注释讲「物理速度」也要红。
    """
    wording = ("      # ⚠ 格子速度（LU），非 m/s：换算 u_lu = u_phys·dt/dx。\n"
               "      # 所以 0.01 = 5e-3 m/s，是实测值的一半。\n")
    lies = _write_case(tmp_path, "planted_lattice_wording_si.yaml",
                       comment=wording, value="0.01")
    reasons = tool.contradictions(lies)
    assert len(reasons) == 1 and "lattice" in reasons[0], reasons
    honest = _write_case(tmp_path, "planted_lattice_wording_lattice.yaml",
                         comment=wording, value="0.01", units="")
    assert tool.contradictions(honest) == [], tool.contradictions(honest)
    reverse = _write_case(tmp_path, "planted_si_wording_lattice.yaml",
                          comment=_si_line(FAITHFUL, 1e-3, 5e-3),
                          value="0.01", units="")
    assert any("si" in r for r in tool.contradictions(reverse)), (
        tool.contradictions(reverse))


def test_convergence_and_comment_only_guards_refuse_anything_else(tool):
    """写前两道不变式的牙：解析树不许动、只许改注释行、块行数不许变。

    没有它们，「文本外科」只是一句自我声明 —— 本仓真正付过学费的是 ruamel 重放
    顺手删掉挂在邻键上的注释、重排 ``name      :`` 对齐（AGENTS 批量改配置的规矩）。
    """
    base = _INLET_HEAD.format(units="  units: si\n", comment="", value="0.01",
                              dx="1.0e-3", dt="5.0e-3")
    # a same-shape, comment-for-comment swap: the tool replaces a block line by
    # line, so the accepted case must keep the line count too (that is what makes
    # ``git diff --numstat`` read N/N and is proved by this guard, not by hope).
    plain_block = "      type: inlet\n      # 旧话一句.\n      # 旧话两句.\n"
    swapped_block = "      type: inlet\n      # 新话一句.\n      # 新话两句.\n"
    base = base.replace("      type: inlet\n", plain_block)
    comment_only = base.replace(plain_block, swapped_block)
    cfg = _yaml.load(base)
    synthetic = pathlib.Path("synthetic.yaml")
    tool._converge(cfg, comment_only, synthetic)
    tool._comment_only_diff(base, comment_only, synthetic)

    value_moved = base.replace("      - 0.01\n", "      - 0.02\n")
    with pytest.raises(AssertionError, match="not surgical"):
        tool._converge(cfg, value_moved, synthetic)
    dropped_key = comment_only.replace("  DT: 5.0e-3\n", "")
    with pytest.raises(AssertionError, match="not surgical"):
        tool._converge(cfg, dropped_key, synthetic)
    with pytest.raises(AssertionError, match="non-comment line"):
        tool._comment_only_diff(base, base.replace("  DX: 1.0e-3\n", "  DX: 2e-3\n"),
                                synthetic)
    resized = base.replace("      type: inlet\n",
                           "      type: inlet\n      # 一行.\n      # 两行.\n")
    with pytest.raises(AssertionError, match="block resized"):
        tool._comment_only_diff(base, resized, synthetic)


# ─────────── (e) the still-open physical caliber, as a reading ───────────

def test_kt_campaign_legs_are_still_halved_registered_reading(tool):
    """钉住**未结的物理口径**：这批 kt 战役腿的入口速度仍是实测值的一半。

    这不是断言「这样对」，而是把一笔账立在门上：P5（ 拟合数退役第一批）
    装忠实值 0.01 m/s 时没覆盖 ``park_macro_ax_m3_T*_ofgeom_h300_kt*`` 这一族，
    所以它们的 te/char 锚点仍带「载流只有基准一半」的偏置；忠实化属 **P7 重归档
    义务**（AGENTS：归档状态 —— 重跑排在 P1b/P2/P4/P6 之后）。

    因此：**哪天 P7 把这批腿搬到 0.01，这条腿就会红 —— 那是设计要求，不是回归。**
    接手时显式改这里的清单与分账（``SPLIT`` / ``CLAIM_TOTAL``）并把 P7 的账一起
    更新；不许改成「两种值都算过」—— 那等于把口径欠账从门上抹掉（本仓反复付学费
    的那一条）。注释侧的配对读数：这批文件自己的入口块现在写「本腿仍是实测值的一半」。
    """
    found: set[str] = set()
    for path in shipped_configs():
        if "_kt" not in path.name:
            continue
        view = tool.inlet_view(load(path))
        if view is None:
            continue
        if abs(view["speed_si"] - HALVED) < 1e-15:
            found.add(path.name)
    assert found == KT_HALVED_LEGS, (
        f"仍在半值的 kt 腿集合变了：对称差 = {sorted(found ^ KT_HALVED_LEGS)}。"
        f"若这是 P7 重归档把值搬到了 {FAITHFUL:g}，请显式更新本腿、上面的分账与 "
        "AGENTS 的 P7 账，而不是放宽断言。")
    # and each of them now says so honestly in its own comment
    for name in sorted(found):
        path = next(p for p in shipped_configs() if p.name == name)
        assert tool.contradictions(path) == [], tool.contradictions(path)
        text = path.read_text(encoding="utf-8")
        assert "本腿仍是实测值的一半" in text, (
            f"{name}: 半值读数没写进注释 —— 门上的账与文件里的话又分家了")
