"""park5_report_snapshot -- 把某个动力学家族（`park5` / `park6` / `park6comsol`）
六腿的**判据原始输出**汇成一份可归档的文本快照（判决证据必须落在盘上，不是留在终端里）。

为什么要有这个脚本：`` §4 的每个数字都来自三支仪器的
stdout（对照表 / 能量账 / 方案参数核对），而三支仪器要按腿各跑一次；手工粘贴既慢又
不可复现。本脚本只做「跑 + 落盘」，不改任何判据，也不写采样/图版之外的东西。

三个家族（`--scheme`，默认 `park5`）：
  * 腿目录 / run 名后缀 = scheme 名（`sampling_ofcp_T{X}_<scheme>` /
    `ax_ofcp_T{X}_<scheme>`）；model-3 对照腿**恒为** `ofcp_T{X}_paperprop`；
  * 快照落在 `_viz_flow_attribution/sweep/<scheme>_scan_snapshot.txt`
    ——`park5` 即归档的 `park5_scan_snapshot.txt`，路径与内容都不动；
  * 图版步骤：park5 走 `plot_park5_vs_m3.py`（无参数，硬编码 park5 vs model-3）；
    六反应家族跑**两支**，缺一不可：判决板
    `plot_exotherm_verdict.py --schemes m3,park5,<scheme>`（按炉温给**形态**判据：
    状态 / dT_max / t_max / fallback）**以及** `plot_park5_vs_m3.py --scheme <scheme>`
    （给**数字四源表**：X exp/OF/m3/本家族、dX、t50、终态 char/m0、dT_peak、
    max|dTS|）。后者自 `plot_park5_vs_m3.py` 长出 `--scheme` 后才可用；在那之前本快照
    对六反应家族把它整支跳过，后果是 `char/m0` 与 `max|dTS|` 不出现在 6/6 工件里，
    两次独立审计都把这两个量列进"无法用仓内工件核验"清单。快照第 5 行记一条
    `plate step:` 说明跑的是哪一支。

身份门：每腿先过 `sweep_leg_guard.read_series(..., expect_run=...)` —— 目录属于
别的 run 时硬停（`sampling.clear` 曾抹掉过别人的数据），未跑完（<98 % endTime）则跳过
并在快照里记明，绝不把半条曲线写进证据。选中范围内**一条完整腿都没有**时脚本
**不写文件**、把六条腿的状态打出来并以退出码 2 结束 —— 空快照等于把「没跑」当证据
归档（`park6comsol` 尚未开跑时走的就是这条路）。

用法：
  .venv/Scripts/python.exe scripts/experiments/park5_report_snapshot.py
  .venv/Scripts/python.exe scripts/experiments/park5_report_snapshot.py --scheme park6 --only 879
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import sweep_leg_guard as guard  # noqa: E402  (同目录工具)

PY = sys.executable
OUT_DIR = os.path.join(ROOT, "_viz_flow_attribution", "sweep")
# 炉温 -> endTime [s]（六条腿各自的规范端点，三个家族共用同一张表）
LEGS = ((633.0, 1500.0), (688.0, 1200.0), (736.0, 800.0),
        (783.0, 600.0), (831.0, 600.0), (879.0, 500.0))
COMPLETE = 0.98
# 实验侧 hot spot：**每个炉温用自己的尺子**（跨温度借尺子是这个 campaign 反复登记的错
# 口径错误）。数值取自 `` 的实验列；688 K 同时有 46 K 的
# 下降段，与本表的过冲量不是同一个量。这把尺子是**实验的**，与动力学方案无关 ——
# 三个 scheme 共用同一张表，不按家族改写。
REF = {633.0: 4.0, 688.0: 34.0, 736.0: 58.57, 783.0: 25.3, 831.0: -5.9, 879.0: -16.0}

SCHEMES = ("park5", "park6", "park6comsol")
M3_LEG = "paperprop"                      # model-3 对照腿的后缀，任何 scheme 下都不变
# 快照第 1 行：park5 那一条必须与归档件逐字节相同。
SCHEME_LABEL = {
    "park5": "park5 (Park 2010 Table 3 model-1, five reactions)",
    "park6": "park6 (Park 2010 Table 10 proposed, six reactions)",
    "park6comsol": "park6comsol (six reactions, COMSOL reference parameters)",
}
SCHEME_REPORT = {
    "park5": "tests/docs/experiments/ax_park5_tscan_2026-10-15.md",
    "park6": "tests/docs/experiments/ax_park6_tscan_2026-10-16.md",
    "park6comsol": "tests/docs/experiments/ax_park6_tscan_2026-10-16.md",
}
# 六反应家族的图版与表格：需要的是**全四方案**对比（m3 基准 + park5 上一代五反应 +
# 两个六反应家族），而不是「m3 + park5 + 本家族」——后者会在两个六反应家族之间造成
# 静默漏项（本家族的快照里看不到姊妹族，反之亦然）。这与 §10 item 10 是同一族缺陷：
# 一个为了「当时只有一个家族」而写的选择，在第二个家族出现后就变成了静默省略。
# park5 腿保持原样（只带 m3），以保住已归档的 park5 快照读数可复现。
PARK5_SCHEMES = "park5,m3"
ALL_FOUR = "m3,park5,park6,park6comsol"


def sibling_list(scheme):
    """快照里所有 `--scheme(s)` 词表的唯一来源（见上面的理由）。

    park5 的取值是 `"park5,m3"` —— 那是已归档 park5 快照**原有的行序**，换序等于换工件；
    六反应家族才是全四方案。同名量不再有第二个定义处。
    """
    return PARK5_SCHEMES if scheme == "park5" else ALL_FOUR


def run(title, argv, buf):
    """跑一支仪器并把它的 stdout/stderr 原样写进快照（UTF-8 显式解码：控制台是 GBK）。"""
    buf.append(f"\n{'=' * 100}\n== {title}\n{'=' * 100}\n")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([PY, "-u"] + argv, cwd=ROOT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       encoding="utf-8", errors="replace")
    buf.append(p.stdout or "")
    buf.append(f"[exit {p.returncode}]  {' '.join(argv)}\n")
    return p.returncode


def leg_state(t_bath, end, scheme):
    """(state, t_end) —— state in {complete, partial, missing, wrong-run}。

    `sweep_leg_guard.read_series` 收 `Path`（它要 `d.glob`）；首版传了 str 又用
    `except Exception` 兜住 `AttributeError`，于是六条腿全被读成 partial/missing——
    **一个宽 except 把 TypeError 变成了数据状态结论**。现在只接 WrongLeg，
    其余异常照常抛出：门不许吞异常（宁可在快照里响亮失败）。
    """
    d = Path(ROOT) / "runs" / f"sampling_ofcp_T{t_bath:.0f}_{scheme}"
    if not d.is_dir():
        return "missing", float("nan")
    try:
        t, _ = guard.read_series(d, "TS_center_point",
                                 expect_run=f"ax_ofcp_T{t_bath:.0f}_{scheme}")
    except guard.WrongLeg:
        return "wrong-run", float("nan")
    if not t:
        return "missing", float("nan")
    t_end = float(t[-1])
    return ("complete" if t_end >= COMPLETE * end else "partial"), t_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="park5", choices=SCHEMES,
                    help="kinetics family to snapshot (default: park5)")
    ap.add_argument("--only", default=None,
                    help="逗号分隔的炉温子集，例如 879,831（默认六腿全跑）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    scheme = a.scheme
    want = None
    if a.only:
        want = {float(x) for x in a.only.split(",") if x.strip()}

    def selected(t_bath):
        """这把炉温是否在本轮 `--only` 的选择范围内（未给 --only 即全选）。"""
        return want is None or t_bath in want

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = a.out or os.path.join(OUT_DIR, f"{scheme}_scan_snapshot.txt")
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT,
                            stdout=subprocess.PIPE, encoding="utf-8").stdout.strip()
    # 图版步骤（两族各一支，见模块 docstring）：park5 走 park5-vs-m3 板，
    # 六反应家族走判决板 `plot_exotherm_verdict.py --schemes m3,park5,park6,park6comsol`。
    plate_step = ("plot_park5_vs_m3.py" if scheme == "park5" else
                  f"plot_exotherm_verdict.py --schemes {sibling_list(scheme)}")
    buf = [f"{SCHEME_LABEL[scheme]} scan snapshot -- {stamp}\n"
           f"branch: {branch}\n"
           f"report: {SCHEME_REPORT[scheme]}\n"
           f"scheme record: docs/reference/pyrolysis_kinetics_schemes.md\n"]
    if scheme != "park5":
        buf.append(f"plate step: {plate_step} (the shape verdict) **and** "
                   f"plot_park5_vs_m3.py --scheme {scheme} (the numeric four-source "
                   f"table: X / dX / t50 / char / dT_peak / max|dTS|)\n")

    states = []
    for t_bath, end in LEGS:
        st, t_end = leg_state(t_bath, end, scheme)
        states.append((t_bath, end, st, t_end))

    # `done` 与归档件同义（六腿全表，不受 --only 影响，写进 SNAPSHOT 尾行）；
    # 身份门只看**本轮选择范围内**完整腿的条数：0 条 = 没有证据可归档。
    done = sum(1 for _, _, st, _ in states if st == "complete")
    done_sel = sum(1 for t_bath, _e, st, _t in states
                   if st == "complete" and selected(t_bath))
    if done_sel == 0:
        sel = ("all six levels" if want is None
               else "levels " + ",".join(f"{t:.0f}" for t in sorted(want)))
        print(f"REFUSING to write {out}")
        print(f"  scheme {scheme}: 0 complete legs in the requested selection ({sel})")
        print(f"  plate step would have been: {plate_step}")
        print("  leg state (98 %-of-endTime gate, run header checked):")
        for t_bath, end, st, t_end in states:
            print(f"    {t_bath:5.0f} K  endTime={end:5.0f} s  "
                  f"t_end={t_end:7.1f} s  {st}")
        print("  a snapshot with zero complete legs would archive an empty table as")
        print("  evidence; refusing to write it (exit 2)")
        return 2

    buf.append("\nleg state (98 %-of-endTime gate, run header checked):\n")
    for t_bath, end, st, t_end in states:
        buf.append(f"  {t_bath:5.0f} K  endTime={end:5.0f} s  t_end={t_end:7.1f} s  {st}\n")

    # 1) 两方案对照（一次跑出六温度的状态表 + 数字表）/ 六反应家族的判决图版
    if scheme == "park5":
        run("plot_park5_vs_m3.py  (status + X / t50 / peak-wall / char / max|dTS|)",
            [os.path.join(HERE, "plot_park5_vs_m3.py")], buf)
    else:
        # 两支都要跑，不能二选一：
        #   判决板 `plot_exotherm_verdict.py` 给的是**形态**判据（升-峰-降 vs 单调）；
        #   `plot_park5_vs_m3.py --scheme <本家族>` 给的是**数字四源表**
        #   （X exp/OF/m3/本家族、dX、t50、终态 char/m0、dT_peak、max|dTS|）。
        # 早先这里对六反应家族把后者整支跳过（当时它还没有 --scheme），代价是
        # `char/m0` 与 `max|dTS|` 两个量在 6/6 快照里根本不存在 —— 两次独立审计都把
        # 它们列进"无法用仓内工件核验"清单。跳过不是省一步，是把读数变成不可核验。
        run(f"{plate_step}  (per-level status + dT_max / t_max / fallback)",
            [os.path.join(HERE, "plot_exotherm_verdict.py"),
             "--schemes", sibling_list(scheme)], buf)
        run(f"plot_park5_vs_m3.py --scheme {scheme}  "
            f"(status + X / t50 / peak-wall / char / max|dTS|, model-3 as the control)",
            [os.path.join(HERE, "plot_park5_vs_m3.py"), "--scheme", scheme], buf)
    # 1b) 热斑表：同一炉温下本家族与 model-3 两条腿用**同一把尺子**（各自完整窗口）
    for t_bath, end, st, t_end in states:
        if st != "complete" or not selected(t_bath):
            continue
        run(f"ax_centre_hotspot_table.py --t-bath {t_bath:.0f}  ({scheme} vs model-3)",
            [os.path.join(HERE, "ax_centre_hotspot_table.py"),
             "--legs", f"ofcp_T{t_bath:.0f}_{scheme}", f"ofcp_T{t_bath:.0f}_{M3_LEG}",
             "--t-bath", f"{t_bath:.0f}", "--t-end", f"{end:.0f}",
             "--ref-dt", f"{REF[t_bath]:g}", "--ref-t", "0",
             "--ref-note", f"{t_bath:.0f} K overlay (own ruler)"], buf)
    # 1c) 形状判决（本家族 vs model-3 vs park5）：判决量 = dT_max 与 fallback，即
    #     「中心是否先升后降」。这是预登记判决规则唯一认的量，必须与判决图版同源，
    #     否则图版说「出峰」而快照里找不到对应的数。--scheme 的打印顺序 = 参数顺序。
    # 词表唯一来源 = sibling_list(scheme)：六反应家族一律全四方案（见它在模块顶部的理由）。
    shape_schemes = sibling_list(scheme)
    run(f"park5_overheat_shape.py --scheme {shape_schemes}  "
        f"(dT_max / t_max / fallback / above-bath; the pre-registered verdict quantity)",
        [os.path.join(HERE, "park5_overheat_shape.py"),
         "--scheme", shape_schemes], buf)
    # 1d) 放热池的**释放时刻** vs 当时中心离炉温还差多少 —— 回答「为什么有/没有过冲」。
    #     池峰来自采样积分，dH/因子取自本家族自己的反应表（ax_exotherm_criteria.SCHEMES），
    #     所以 delivered[J] 可与预登记预算逐档对表。
    run(f"ax_pool_release.py --scheme {shape_schemes}  "
        f"(pool peak / t_peak / TS_c@peak / delivered J vs the pre-registered budget)",
        [os.path.join(HERE, "ax_pool_release.py"),
         "--scheme", shape_schemes], buf)
    # 1e) 池**存在哪里**（中心探针 = 物理密度 kg/m3）与**排空多快**（drain x |dH| = W）。
    #     1c/1d 说明「何时放热」，这一步说明「存了多少、在哪放」—— 的读数显示
    #     出峰与否由**池质量**分组（>=1.31 g 三例全出峰，<=0.95 g 六例全不出），
    #     而排空速率/中心富集度都不分组，故这一列必须与判决同源留档。
    run(f"ax_centre_species_probe.py --scheme {shape_schemes}  "
        f"(centre probe density / centre-unif ratio / pool drain and reaction power)",
        [os.path.join(HERE, "ax_centre_species_probe.py"),
         "--scheme", shape_schemes], buf)
    # 1f) Park 本人的 F3 尺子：中心自己的**峰值**减表面峰值（他原文写 "centre overshoots
    #     the surface by 10-70 K"）。它必须进同一份档，因为壁面口径（hot = Tc_max - T_bath）
    #     会把 m3 的 633/688 两行读成成功，而 F3 口径显示 m3 的出峰在**错**的炉温上
    #     （688 K 而非 736 K）。该脚本自带参照自检：从 Fig. 3 曲线重算的 exp_hot 与
    #     manifest.csv 逐格吻合到 0.0000 K，所以它读的确实是那份参照。
    run(f"ax_exp_feature_score.py --scheme {shape_schemes}  "
        f"(Park F3: centre peak minus surface peak, per scheme and level)",
        [os.path.join(HERE, "ax_exp_feature_score.py"),
         "--scheme", shape_schemes], buf)
    # 1g) 判决表的单一出处：四方案 x 六炉温一行一格，每列都取自拥有该量的仪器
    #     （形态来自 park5_overheat_shape.classify，F3/F5 来自 ax_exp_feature_score.score），
    #     所以 §7 的判定不必手工誊抄——手抄正是最容易被读者相信的那一处出错。
    #     它同时印 dX_run（归档 park5 报告的口径，已逐格复现其 +0.034/+0.020/... 列）
    #     与 dX_same（两侧都取实验窗口末端）。
    run(f"park6_verdict_table.py --scheme {shape_schemes}  "
        f"(four schemes x six levels: X_end, dX_run, dX_same, shape, F3, F5)",
        [os.path.join(HERE, "park6_verdict_table.py"),
         "--scheme", shape_schemes], buf)
    # 1h) 转化率曲线的跨方案判决板（冻结温度板 plot_exotherm_verdict.py 的姊妹）。
    #     F5 的数字表在 1f/1g 里，但"终值一致、中段偏快"这件事只有残差曲线看得见：
    #     左栏 X(t) 各方案几乎重合，右栏 X(scheme)-X(experiment) 鼓到 +0.10...+0.16。
    #     所以板和数字必须同处一个证据文件里，否则报告里那句"rate error"没有可查的图。
    run(f"plot_conversion_verdict.py --schemes {shape_schemes}  "
        f"(X(t) per scheme vs the macro-TGA record, plus the residual curve)",
        [os.path.join(HERE, "plot_conversion_verdict.py"),
         "--schemes", shape_schemes], buf)
    # 1i) Park 本人的 F3 跨家族判决板：每个方案每个温度只贡献**一个数**
    #     （中心峰 − 同一来源自己的表面峰），所以整张图就是 §7.5 那张判据表。
    #     一栏全局量程、一栏放大到实验与本次战役真正所处的 0–80 K 带：
    #     "实验非单调、峰在 736 K；参考求解器高估 3.4×" 一眼可见，而这是温度曲线板和
    #     转化率板都给不出的（那两块板各自只放一个方案，或只放一个温度）。
    #     参考列与双腿口径都从仪器 import（`ax_exp_feature_score` / `of_reference_f3`
    #     / `park5_overheat_shape.leg_dir`），所以板和表不会各自漂移。
    run(f"plot_f3_family.py --schemes {shape_schemes}  "
        f"(Park's F3 across the family: centre peak minus own surface peak)",
        [os.path.join(HERE, "plot_f3_family.py"),
         "--schemes", shape_schemes], buf)
    # 1j) 峰-残炭权衡的前沿图（本战役的压卷图）。x = Park 口径的 pgap，
    #     y = 终态残炭比（各自窗口末端）。放大率板与质量账板各自只回答一半问题，
    #     只有这一张把两者放进同一散点 —— 于是"残炭不是这个权衡的通货"成为读数
    #     （18 个已发表参数点全落在 0.77–1.06×），而参考参数腿那个 (12.61 K, 1.98×)
    #     是全场唯一的幅度丰点。
    #     它是**四方案**图（跨家族对比才是它的意义），所以走 sibling_list —— 六反应家族
    #     一律全四方案，不沿用"只带本家族"的词表（那会把姊妹六反应族整支漏掉）。
    #     缺腿只是没有数据点，脚本自己会跳过；只有"什么都没读到"才拒绝出图。
    ft_schemes = sibling_list(scheme)
    run(f"plot_peak_residue_frontier.py --schemes {ft_schemes}  "
        f"(peak vs terminal residue frontier: amplitude against mass balance)",
        [os.path.join(HERE, "plot_peak_residue_frontier.py"),
         "--schemes", ft_schemes], buf)
    # 2) 方案参数与预登记算术（零 JIT）。这一支只认 model-3 / model-1：park5 下它就是
    #    本家族的核对表；六反应家族下它是同一块**对照**（m3 vs model-1 预登记），
    #    故再按 --m1 读一次本家族自己的 config 反应表（该脚本体内把那一栏印成
    #    "model-1 (park5)"，标题里点明，免得读者把 park6 的表当成 park5 的）。
    if scheme == "park5":
        run("park5_scheme_compare.py  (kinetics + net dH per kg wood)",
            [os.path.join(HERE, "park5_scheme_compare.py")], buf)
    else:
        run("park5_scheme_compare.py  (kinetics + net dH per kg wood; "
            "m3 vs model-1 pre-registration reference)",
            [os.path.join(HERE, "park5_scheme_compare.py")], buf)
        run(f"park5_scheme_compare.py --m1 configs/ax_ofcp_T879_{scheme}.yaml  "
            f"({scheme} reaction table; the script's in-body label still says "
            f"'model-1 (park5)' and its family check is model-1's)",
            [os.path.join(HERE, "park5_scheme_compare.py"),
             "--m1", f"configs/ax_ofcp_T879_{scheme}.yaml"], buf)
    # 3) 能量账 / Semenov：每腿用**它自己那套**反应表（--scheme 不是可选项）
    for t_bath, end, st, t_end in states:
        if st != "complete":
            buf.append(f"\n[skip criteria] {t_bath:.0f} K {scheme}: {st} "
                       f"(t_end={t_end:.1f} s)\n")
            continue
        if not selected(t_bath):
            continue
        run(f"ax_exotherm_criteria.py --leg ofcp_T{t_bath:.0f}_{scheme} "
            f"--t-bath {t_bath:.0f} --scheme {scheme}",
            [os.path.join(HERE, "ax_exotherm_criteria.py"),
             "--leg", f"ofcp_T{t_bath:.0f}_{scheme}", "--t-bath", f"{t_bath:.0f}",
             "--scheme", scheme], buf)
        run(f"ax_exotherm_criteria.py --leg ofcp_T{t_bath:.0f}_{M3_LEG} "
            f"--t-bath {t_bath:.0f}  (m3 counterpart)",
            [os.path.join(HERE, "ax_exotherm_criteria.py"),
             "--leg", f"ofcp_T{t_bath:.0f}_{M3_LEG}", "--t-bath", f"{t_bath:.0f}"], buf)

    buf.append(f"\nSNAPSHOT: {done}/6 {scheme} legs complete at {stamp}\n")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("".join(buf))
    print(f"snapshot -> {out}")
    print(f"legs complete: {done}/6")
    for t_bath, end, st, t_end in states:
        print(f"  {t_bath:5.0f} K  {st:9s} t_end={t_end:7.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
