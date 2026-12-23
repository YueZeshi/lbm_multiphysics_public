"""`scripts/experiments/ax_drag_seed_default_census.py` 的分类器不变式（纯 Python，无 JIT）。

这里钉的是**分类逻辑**，不是普查读数：读数（16 / 130 / 0、账单 30 条 / 747 文件、
文案面的代码半/文档半文件数与提及数等）写进
`` §11.5.1 与
§13.2 的按语，随语料变化而变化，不该由测试锁死。锁死的是「下次翻默认的预登记阶梯
拿到的分类不会静默错位」。

前八条是要守住的性质（第 9、10 腿 = 第 8 条最后两句话的**常驻篡改探针实证**，
一条验极性口径、一条验文档面守卫）：
1. **划分完备**：每个可解析的 yaml 恰好落进一个类（漏类 = 暴露面被静默吞掉）。
2. **显式 true ⇒ 必属 class (a)**：已武装的存量绝不能同时被算进暴露面（双计）。
3. **注释不算武装**（AGENTS A9 同族：「配置里写了这个键」≠「这条路径活着」）。
4. **文本口径与解析口径对账到 0 差**（含列对齐变体那条腿的活性自检）。
5. **账单 ≡ class (b)**：族归并后的重跑清单必须恰好是暴露面，不漏不重不混别类。
6. **读数级账单只认 git 跟踪的归档目录，目录层必须落在配置名那一层，且一个目录只能
   被一条腿认领**（前缀差一层 = 把整个归档根的文件数算成一条腿的读数，账单被放大
   一个量级；重复认领 = 同一批读数文件被数两遍，总额虚高）。
7. **class (a) 与 class (b) 的落盘归档必须分账且目录集不相交**（S1 的「逐位复现」只
   认 (a) 那一边；两类共用目录 = 逐位风险双计）。
8. **缺省文案面必须覆盖 loader / solver / test / docs**（扫不到 = S6 的「文案随缺省
   翻转」无账可查；文档半缺失 = 记载在翻转后说反话而无人记账）。代码面与文档面还
   必须按后缀分账（重叠即双计）。**「提及」与「断言缺省极性」两层必须同时活着且不
   塌成一层**：前者归零 = 口径死亡，后者等于前者 = 口径膨胀到没有指向性。
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "ax_drag_seed_default_census.py"


def _census():
    spec = importlib.util.spec_from_file_location("ax_drag_seed_census", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rows():
    mod = _census()
    return mod.scan()


CLASSES = {"a-armed-explicit", "b-exposed", "c-pinned-off", "ax-no-drag", "not-ax"}


def test_classification_is_a_complete_partition(rows):
    parsed = [r for r in rows if r["parse"] == "ok"]
    assert parsed, "普查没有解析出任何 config ⇒ 仪器本身坏了，不是语料干净"
    for r in parsed:
        assert r["cls"] in CLASSES, f"{r['file']} 落在类外 = 暴露面静默丢失"
    unparseable = [r["file"] for r in rows if r["parse"] != "ok"]
    assert not unparseable, f"语料里有不可解析的 yaml，普查会静默少算: {unparseable}"


def test_explicit_true_speed_hook_is_never_counted_as_exposure(rows):
    for r in rows:
        if r["parse"] != "ok" or not r["ax"]:
            continue
        armed_hook = r["cls"] == "a-armed-explicit"
        if r.get("seed") is True or r.get("axis") is True:
            assert armed_hook or not r["armed"], (
                f"{r['file']} 显式开了速度口径钩子却落进 {r['cls']} "
                f"(armed={r['armed']}) ⇒ 已武装存量被双计成翻默认的暴露面")


def test_ax_marker_falls_back_loudly_and_drag_proxy_is_numeric(rows):
    mod = _census()
    # 孔隙率 = 1 且无 darcy 键 ⇒ 不算武装（否则 class (b) 会被灌水）。
    assert mod._drag_armed({"initialCondition": {"porosity": 1.0}}) == (False, "")
    assert mod._drag_armed({"basic": {"darcy": 0}})[0] is False
    assert mod._drag_armed({"basic": {"darcy": 2.5e6}})[0] is True
    assert mod._drag_armed({"basic": {"porosity": 0.4}})[0] is True
    assert mod._drag_armed({"udf": {"darcyUdf": "1/((1-X)/2.5e6)"}})[0] is True
    # axisym 权威判据：显式 false 与缺席都要和「只有旁证键」区分开。
    assert mod._ax_marker({"basic": {"axisym": False}})[1] == "axisym=false"
    # `basic.flowFormat` was removed, so it is no longer a secondary ax marker:
    # a stale key in an old config must classify as "none", not as an ax hint.
    assert mod._ax_marker({"basic": {"flowFormat": "strict"}})[1] == "none"
    assert mod._ax_marker({"basic": {"pyroMassSource": True}})[1] == "secondary-only"
    assert mod._ax_marker({"basic": {}})[1] == "none"


def test_axisym_text_scan_reconciles_with_parse(rows):
    """文本口径必须能被解析口径完全解释 —— 否则普查的 ax 识别有未知漏源。

    这条同时是「列对齐变体」那条腿的**活性自检**：若 `spaced` 归零，说明语料已不再
    写 `axisym    : true`，那条警告随之失去对象（届时应删掉它而不是留着当装饰）。
    """
    mod = _census()
    rec = mod.reconcile_axisym_marker(rows)
    assert rec["parsed-true"] > 0, "语料里没有轴对称算例 ⇒ 仪器与本轮议题同时失效"
    assert rec["exact"] + rec["spaced"] == rec["parsed-true"], (
        f"逐字({rec['exact']}) + 列对齐({rec['spaced']}) ≠ 解析 True({rec['parsed-true']})"
        " ⇒ 文本口径的缺口未被这两种写法解释，普查的 ax 判据不可信")
    assert rec["not-true"] == rec["parsed-false"], (
        "含 axisym 但非 true 的文件数与解析 False 数不符 ⇒ axisym 键的写法有第三种形态")
    assert rec["spaced"] > 0, (
        "列对齐腿已无对象（语料不再写 `axisym    : true`）"
        " ⇒ 删掉该腿与报告里对应的警告，不要留装饰")


def test_pin_checklist_is_the_bill_and_nothing_else(rows):
    """重跑账单 = class (b) 的**恰好**那批文件：族归并不漏不重，也不混进别类。

    钉这条的理由是账单要拿去定工作量（#19 性质 ⇒ 归档数字不可逐位复现的腿有几条、
    落在哪些族）。若清单与划分类脱钩（漏一条 = 低估账单；多一条 = 把位中性的存量
    算成要重跑的腿），只有这条门会红。
    """
    mod = _census()
    checklist = mod.pin_checklist(rows)
    exposed = {r["file"] for r in rows if r.get("cls") == "b-exposed"}
    listed = [f for item in checklist for f in item["files"]]

    assert sum(item["count"] for item in checklist) == len(listed) == len(exposed), (
        f"账单 {len(listed)} 条 vs class (b) {len(exposed)} 条不符 ⇒ 族归并漏计或双计")
    assert set(listed) == exposed, "账单成员必须恰好是暴露面（不得混入位中性/钉 OFF 的腿）"
    assert len(listed) == len(set(listed)), "同一文件出现在两个族 = 归并键不稳定"
    for item in checklist:
        assert item["count"] == len(item["files"]) > 0
        assert item["files"] == sorted(item["files"])
    # 族归并的单调性（账单要能一眼看出成本集中在哪几族）
    counts = [item["count"] for item in checklist]
    assert counts == sorted(counts, reverse=True), "族未按条数降序 ⇒ 表读起来像随机数"
    # 归并必须真的归并过：族数 < 条数（否则 `_family` 退化成一文件一族）
    assert 0 < len(checklist) < len(exposed), (
        f"族数 {len(checklist)} / 条数 {len(exposed)} ⇒ 族归并没有发生")


def test_archived_readings_bill_only_counts_tracked_legs(rows):
    """读数级账单：只数 git 跟踪的归档，且目录层必须正好落在配置名那一层。

    这条门抓的是**前缀差一层**那类缺陷：若命中目录被截在归档根
    （`data/benchmark/ax_macro_tga_legs` 而不是 `.../<leg>/`），每条腿的 `n_files`
    会同时变成整个归档根的文件数（本仓实测 1000 vs 真实 ~25），账单被系统性放大
    一个量级而族表看起来完全正常。⇒ `n_files` 在测试里**独立重算**，不复用仪器表达式。

    第二条判据抓**重复认领**：两条腿认领同一个归档目录（同名配置落在两个目录、或一条
    的目录嵌套在另一条之内）时，逐腿 `n_files` 各自都对、加总却把同一批读数文件数了
    两遍 ⇒ 账单总额虚高。判据 = 目录→腿的所有权唯一 + 逐腿读数之和 = 目录并集的文件
    数（并集去重，所以嵌套同样会红）。
    """
    mod = _census()
    paths = mod.tracked_data_paths()
    assert paths, "git 里没有跟踪任何 data/ 读数 ⇒ 归档账单无从可数"
    assert all("\\" not in p and p.startswith("data/") for p in paths), (
        "归档路径必须是 git 口径的 posix 相对路径 ⇒ 否则族/目录切分会按平台分裂")

    bill = mod.archived_readings(rows, paths=paths)
    exposed = {r["file"] for r in rows if r.get("cls") == "b-exposed"}
    listed = [b["file"] for b in bill]
    assert set(listed) <= exposed, "读数级账单必须是暴露面的子集（位中性的存量不得计入）"
    assert len(listed) == len(set(listed)), "同一条腿出现两次 = 目录匹配不稳定"
    assert bill, (
        "暴露面里没有任何一条在仓库有归档读数 ⇒ 语料/归档布局已变动，"
        "本门与报告 §13 S5 的读数级账单同时失去对象，应删掉而不是留着当装饰")

    for b in bill:
        assert b["archive_dirs"], b["file"]
        for d in b["archive_dirs"]:
            assert d.split("/")[-1] == b["stem"], (
                f"{b['file']} 的归档目录 {d} 末级 ≠ 配置名 ⇒ 前缀取错层")
        n = sum(1 for p in paths
                if any(p.startswith(d + "/") or p == d for d in b["archive_dirs"]))
        assert n == b["n_files"] > 0, (
            f"{b['stem']}: 独立重算 {n} vs 仪器 {b['n_files']} ⇒ 读数计数与目录集不自洽")

    owner: dict[str, str] = {}
    for b in bill:
        for d in b["archive_dirs"]:
            assert d not in owner, (
                f"归档目录 {d} 被 {owner[d]} 与 {b['file']} 双认领 ⇒ 同批读数计两次")
            owner[d] = b["file"]
    union = {p for p in paths for d in owner
             if p.startswith(d + "/") or p == d}
    assert sum(b["n_files"] for b in bill) == len(union), (
        f"逐腿读数之和 {sum(b['n_files'] for b in bill)} ≠ 目录并集 {len(union)} 个文件"
        " ⇒ 有归档目录嵌套在另一目录之内，账单总额被放大")


def test_class_a_archives_bill_separately_from_exposure(rows):
    """class (a)（显式 ON = 翻默认位中性）的落盘归档必须单独成账，且与暴露面不相交。

    存在理由 = S1「逃生舱逐位复现」的磁盘对象**只可能**来自这一边：若 (a) 那 16 条存量
    在仓库里有归档读数，翻默认才谈得上「逐位复现旧数」；本轮实测 = 0 条 / 0 文件
    （报告 §13.2），所以 S1 的靶子必须改写成「新钉 `false` 的锚点腿 + 报告表格口径」。

    今天**非恒真**的那半 = `cls` 参数真的在换账目：若 `archived_readings` 忽略 `cls`
    （回归成恒按 class (b) 数），这条账单会立刻变成暴露面那 30 条 ⇒ 与 class (a) 的
    文件集相交非空，当场红。这类「换个参数却返回同一份」的缺陷不会在任何绝对读数上
    显形，只能靠集合关系钉。
    """
    mod = _census()
    paths = mod.tracked_data_paths()
    bill_a = mod.archived_readings(rows, cls="a-armed-explicit", paths=paths)
    bill_b = mod.archived_readings(rows, paths=paths)

    armed = {r["file"] for r in rows if r.get("cls") == "a-armed-explicit"}
    exposed = {r["file"] for r in rows if r.get("cls") == "b-exposed"}
    files_a = {b["file"] for b in bill_a}
    files_b = {b["file"] for b in bill_b}
    assert files_a <= armed and files_b <= exposed
    assert not (files_a & files_b), (
        "同一批腿同时进了位中性账与暴露面账 ⇒ cls 过滤失效，S1 的靶子不可信")

    dirs_a = {d for b in bill_a for d in b["archive_dirs"]}
    dirs_b = {d for b in bill_b for d in b["archive_dirs"]}
    assert not (dirs_a & dirs_b), (
        f"两类共同认领归档目录 {sorted(dirs_a & dirs_b)} ⇒ 逐位风险双计")
    for b in bill_a:
        assert b["n_files"] > 0 and b["archive_dirs"]
        for d in b["archive_dirs"]:
            assert d.split("/")[-1] == b["stem"], (
                f"{b['file']} 的归档目录 {d} 末级 ≠ 配置名 ⇒ 前缀取错层")


def test_default_text_sites_covers_loader_solver_and_docs():
    """文案面必须扫到 loader / solver / test / **docs**，且「提及」与「断言缺省极性」两层分账。"""
    mod = _census()
    sites = mod.default_text_sites()
    assert sites, "三枚拖曳钩子在全仓声明面里一次都没出现 ⇒ 仪器或接线已失效"
    files = [s["file"] for s in sites]
    assert files == sorted(files)
    assert len(files) == len(set(files)), (
        "同一文件出现两次 ⇒ 代码 glob 与文档 glob 重叠，文案面被双计")
    for s in sites:
        assert s["total"] == sum(s["counts"].values()) > 0
        assert (ROOT / s["file"]).is_file(), f"点位指向不存在的文件: {s['file']}"
        # 两层口径必须嵌套：断言极性的点位是「提及」的子集，不可能更多。
        # 诚实记载：以当前实现（逐次提及最多半命中一次）这条是结构恒真、今天没有判别力，
        # 它防的是「计数基准改成按窗口/按文件数」那一次改动，不是当下的读数。
        assert 0 <= s["polarity"] <= s["total"], (
            f"{s['file']}: 断言数 {s['polarity']} > 提及数 {s['total']} ⇒ 两套计数不同源")
        # 角色与后缀必须一一对应：docs 只可能是 `*.md`，其余只可能是 `*.py`。
        suffix = s["file"].rsplit(".", 1)[-1]
        assert suffix == ("md" if s["role"] == "docs" else "py"), (
            f"{s['file']} 的角色 {s['role']!r} 与后缀 {suffix!r} 不匹配 ⇒ 两次扫描的口径"
            "已串（文档面混进代码面 = S6 的改动清单会被当成代码点位去改）")
    roles = {s["role"] for s in sites}
    assert {"loader", "solver", "test", "docs"} <= roles, (
        f"角色集合 {sorted(roles)} 缺项 ⇒ 翻默认要改写的文案面被低估")
    loader_seed = sum(s["counts"]["dragSeedCompensation"]
                      for s in sites if s["role"] == "loader")
    assert loader_seed > 0, (
        "加载器不再提及 `dragSeedCompensation` ⇒ 键的读取点已迁移，"
        "§13 S6 的「文案随缺省翻转改写」需重新定位而不是沿用本清单")
    # CONTRIBUTING.md 已瘦身为规则清单、不再提及拖曳钩子，因此它不在「提及」集合里是
    # 合法的；仍然必须成立的不变量是「根指引在文档扫描面内」（记载面迁移位置时
    # 这条会红）。no_root_guide 探针在第 10 腿里验这条守卫。
    surface = {f.relative_to(ROOT).as_posix() for f in mod._doc_files(ROOT)}
    assert "CONTRIBUTING.md" in surface, (
        f"仓库根指引不在文档扫描面内（现认领 {sorted(surface)}）⇒ 记载面已迁移位置")
    # S6 真正要改的是「会翻转成反话的那句」，不是每一次提及 ⇒ 极性口径整体归零 = 口径失效。
    assert sum(s["polarity"] for s in sites) > 0, (
        "全仓没有任何一处钩子名旁边断言了缺省极性 ⇒ 措辞已整体改写，"
        "`_POLARITY_PATTERNS` 这套口径失效，S6 的改写对象需重新定位而不是沿用本表")
    assert sum(s["polarity"] for s in sites if s["role"] == "loader") > 0, (
        "加载器不再在键名旁写明缺省极性 ⇒ 先分清是措辞迁移（改本腿）还是那句 INFO/"
        "docstring 真的消失（那是可观测性回归，见「unset 也报出实际生效值」规矩）")
    assert any(s["polarity"] for s in sites if s["role"] == "docs"), (
        "记载面只剩提及、没有一处断言缺省极性 ⇒ 文档半的 S6 对象已消失，"
        "应删掉文档扫描而不是留着当装饰")
    # 反向的一半：两层若塌成一层，S6 拿到的就是「所有提及」而不是「哪几句会说反话」。
    # 篡改探针已做成常驻读数（`polarity_probe()`，本文件第 9 腿钉它），不再是
    # 一次性 _tmp 脚本：把 `_POLARITY_PATTERNS` 换成命中一切（窗口放到全文件）⇒
    # 只有本条红，三条活性腿全部照样绿 ⇒ 它们抓口径死亡，本条抓口径膨胀。
    # 本腿上方那三条文档判据（docs 角色在册 / CONTRIBUTING.md 在册 / 后缀↔角色分账）同理，
    # 由第 10 腿 `test_surface_probe_covers_doc_half_guards` 钉成常驻读数。
    assert any(s["polarity"] < s["total"] for s in sites), (
        "每个点位的断言数都等于它的提及数 ⇒ 极性口径已退化成提及口径，"
        "S6 的清单失去指向性；先收紧词表/窗口，而不是照旧出表")


def test_polarity_probe_is_two_sided():
    """极性口径的**两种**死法都必须被抓住，而且被不同的判据抓住。

    存在理由：第 8 腿里的三条活性判据（全局 / loader / docs 的极性 > 0）只防「口径
    死亡」——词表被清空、措辞整体改写、扫描迁移，都表现为读数归零。但口径还能**膨胀**
    到失去意义（词表命中一切 ⇒ 「断言数 = 提及数」，S6 的清单退化成「全部记载」），
    那种失效下三条活性判据反而更红。所以把两半各做成一次篡改，钉成常驻读数。

    顺带钉两件工程事实：① 篡改只动极性半（提及数三模式必须同值）；② `finally`
    真在还原全局——探针跑完后再扫一次，读数必须回到基线（否则同进程里后续腿会被
    前一条腿的篡改污染，这类「探针泄漏」在本仓的 Taichi 特化缓存上已有先例）。
    """
    mod = _census()
    pr = mod.polarity_probe(ROOT)
    base, dead, inf = pr["baseline"], pr["dead"], pr["inflated"]

    assert set(pr) == {"baseline", "dead", "inflated"}
    assert base["polarity"] > 0 and base["loader_polarity"] > 0
    assert base["docs_have_polarity"] and base["layers_distinct"]

    # 口径死亡：三条活性判据同时失去对象（第 8 腿的那三条正是在这里变红）。
    assert dead["polarity"] == 0 and dead["loader_polarity"] == 0
    assert not dead["docs_have_polarity"], (
        "清空词表后记载面仍有「极性读数」⇒ 极性与词表脱钩，那条 docs 活性判据是装饰")

    # 口径膨胀：三条活性判据全部**照样真**，只有塌层判据抓得住。
    assert not inf["layers_distinct"], (
        "命中一切的词表下仍存在「断言 < 提及」的点位 ⇒ 极性扫描没有真的按词表判定，"
        "第 8 腿的塌层判据与本探针同时失去对象")
    assert inf["polarity"] > 0 and inf["loader_polarity"] > 0 \
        and inf["docs_have_polarity"], (
        "膨胀态下三条活性判据竟然变假 ⇒ 它们与塌层判据职责重叠，"
        "本腿要证明的「两组各抓一种死法」不成立")

    # 篡改只该动极性半；提及半是三模式的公共分母。
    assert base["mentions"] == dead["mentions"] == inf["mentions"], (
        "提及数随词表/窗口变化 ⇒ 两套计数已串口径，分账读数不可信")

    # 探针不留全局泄漏：跑完再扫一次必须回到基线。
    again = mod.default_text_sites(ROOT)
    assert sum(s["polarity"] for s in again) == base["polarity"], (
        "`polarity_probe()` 没把 `_POLARITY_PATTERNS/_POLARITY_WINDOW` 还原 ⇒ "
        "同进程内后续读数被前一次篡改污染")


def test_surface_probe_covers_doc_half_guards():
    """第 8 腿文档半的三条守卫各抓一种失效，必须各被一次篡改打红——否则它们是装饰。

    存在理由与第 9 腿相同（本仓规矩：判决探针必须落在版本控制里，`_tmp/` 清理即蒸发），
    对象却不同：第 9 腿验的是「极性口径」这套**词表**的两种死法，本腿验的是**记载面
    本身的认领范围**。三条守卫各自可被绕过的方式：

    - 文档 glob 整段掉出射程（`docs_empty`）⇒ 「docs 里有极性断言」那条活性判据失去
      对象，而角色集合里 `docs` 消失是最直接的签名。
    - 代码 glob 与文档 glob 串口径（`py_in_docs`）⇒ 同一文件被两半各认领一次 = 双计，
      且角色↔后缀错配。这一条必须**同时**给两个签名，因为「重复」与「错配」是两条
      独立判据，探针要让它们同拍变红，才能证明不是同一件事写两行。
    - 记载面迁移位置（`no_root_guide`）⇒ 仓库根指引掉出而 `docs/**` 仍活。它与
      `docs_empty` 必须**可区分**（后者角色整个消失），否则两条守卫职责重叠。
    """
    mod = _census()
    sp = mod.surface_probe(ROOT)
    assert set(sp) == {"baseline", "docs_empty", "py_in_docs", "no_root_guide"}

    base = sp["baseline"]
    assert base["has_docs_role"] and base["agents_claimed"]
    assert base["dup_files"] == 0 and base["suffix_mismatch"] == 0
    assert base["docs_mentions"] > 0, (
        "文档半提及数为 0 ⇒ 本腿与第 8 腿的文档判据都没有对象，先修扫描再谈探针")

    # 守卫一：文档面整段掉出射程。
    de = sp["docs_empty"]
    assert not de["has_docs_role"], (
        "清空文档认领后角色集合仍有 docs ⇒ 角色不是由文档扫描决定的，那条分支是装饰")
    assert de["docs_mentions"] == 0 and de["mentions"] == de["code_mentions"]

    # 守卫二：代码/文档两套 glob 串口径——两个签名必须同拍。
    py = sp["py_in_docs"]
    assert py["dup_files"] > 0, (
        "把代码面已认领的文件塞进文档认领却不产生重复 ⇒ 计账不是按文件，"
        "「同一文件不得双计」那条判据抓不到本篡改")
    assert py["suffix_mismatch"] > 0, (
        "同上文件的角色↔后缀错配未被抓到 ⇒ 角色是按路径而非后缀判定，判据失去对象")

    # 守卫三：迁移位置——与守卫一必须可区分。
    ng = sp["no_root_guide"]
    assert not ng["agents_claimed"], (
        "把仓库根指引从认领表剔除后仍报它在册 ⇒ 该判据是装饰")
    assert ng["has_docs_role"], (
        "剔除 CONTRIBUTING.md 却连 docs 角色一起消失 ⇒ 两条守卫重叠，"
        "本腿无法区分「文档面整段掉出」与「只是根指引迁移」")

    # 篡改只该动文档半：代码半是四种 mode 的公共分母。
    code = {d["code_mentions"] for d in sp.values()}
    assert len(code) == 1, (
        f"代码半提及数随文档篡改变化（{sorted(code)}）⇒ 两半已串口径，分账读数不可信")

    # 探针不留全局泄漏：跑完再扫一次必须回到基线。
    again = mod.default_text_sites(ROOT)
    assert sum(s["total"] for s in again) == base["mentions"], (
        "`surface_probe()` 没把 `_doc_files` 还原 ⇒ 同进程内后续读数被篡改污染")
