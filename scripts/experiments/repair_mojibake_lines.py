"""Hand-repair of the two damaged files, line-number addressed.

Each entry asserts that the line being replaced still carries the code prefix it
had when the repair was written (comments were destroyed; code was not), so a
drifted file refuses to be patched instead of silently corrupting a line.

Text is restored from the lenient round trip (the damaged bytes' own inverse),
with the few characters the original lossy decode destroyed filled from the
surrounding sentence. Nothing here is invented: where the round trip and the
file's own facts disagreed, the facts won.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path("D:/yzs/lbm")

# (relpath, line_no, expected_code_prefix_before_hash, new_full_line)
REPAIRS = [
    # ---------------- src/LBM/util/constant.py ----------------
    ("src/LBM/util/constant.py", 120, "#",
     "# ── 数值稳定性常量 " + "─" * 60),
    ("src/LBM/util/constant.py", 121, "#",
     "# 集中在同一处，避免各求解器模块散落魔法数字 (code audit R6)。"),
    ("src/LBM/util/constant.py", 123, "EPS = 1e-12 ",
     "EPS = 1e-12  # 通用数值地板/容差 (密度/浓度地板、时间/几何/收敛容差)"),
    ("src/LBM/util/constant.py", 124, "EPS_RHO = EPS ",
     "EPS_RHO = EPS  # 密度/浓度地板 (audit 建议命名, EPS 的别名)"),
    ("src/LBM/util/constant.py", 125, "TAU_MIN = 0.5001 ",
     "TAU_MIN = 0.5001  # τ 下限 —— BGK 稳定性要求 τ > 0.5 (ω < 2)"),
    ("src/LBM/util/constant.py", 146, "#",
     "# D2Q5 标量 ω 上限 = **推导值，不是独立常量**"
     "（2026-10-03 用户裁定「拒绝魔法数与钳位」）。"),
    ("src/LBM/util/constant.py", 147, "#",
     '# 原 `OMEGA_SCALAR_MAX = 1.95` 的注释写的是"与 MRT 一致"——那是把一个稳定性余量'),
    ("src/LBM/util/constant.py", 148, "#",
     "# 当成了自己的常量，于是同一个文件里并存两个数（TAU_MIN=0.5001 与 1.95），而它们"),
    ("src/LBM/util/constant.py", 149, "#",
     "# 说的是同一件事：BGK 标量的稳定性条件就是 τ > 0.5，即 ω < 2。"),
    ("src/LBM/util/constant.py", 150, "#",
     "# 收敛成一个陈述后："),
    ("src/LBM/util/constant.py", 151, "#",
     '#   * 余量不再是"和谁一致"，而是 BGK 本身的界；'),
    ("src/LBM/util/constant.py", 152, "#",
     "#   * 由它导出的扩散率地板从 4.2735e-3 降到 3.3333e-5（**覆盖了本仓两条宏观热解腿"),
    ("src/LBM/util/constant.py", 153, "#",
     "#     的 d_lu：2.27e-4 与 2.48e-4**）——即那个地板从此不再是本族的有效约束，"),
    ("src/LBM/util/constant.py", 154, "#",
     "#     而不需要为它再加一道钳；"),
    ("src/LBM/util/constant.py", 155, "#",
     "#   * 由 ω 导出 d_lu 的反函数 D_LU_FLOOR = (1/ω_max - 0.5)/3 随之唯一。"),
    ("src/LBM/util/constant.py", 156, "OMEGA_SCALAR_MAX = 1.0 / TAU_MIN ",
     "OMEGA_SCALAR_MAX = 1.0 / TAU_MIN  # ≈ 1.9996，BGK 标量稳定界的推导值"),
    ("src/LBM/util/constant.py", 157, "TAU_SCALAR_MIN = TAU_MIN ",
     "TAU_SCALAR_MIN = TAU_MIN  # 标量 τ 下限与 BGK 同一个陈述，不再是第二个数"),
    ("src/LBM/util/constant.py", 158, "#",
     "# D_LU_FLOOR = (1/OMEGA_SCALAR_MAX - 0.5)/3 = 3.3333e-5  （见 _io._scalar_tau_omega）"),
    ("src/LBM/util/constant.py", 175, "VELOCITY_LIMIT = 0.3 ",
     "VELOCITY_LIMIT = 0.3  # D3Q19 流场宏量速度上限 (LU) —— BGK 稳定性边界 "
     "(cs=1/√3 ≈ 0.577,"),
    ("src/LBM/util/constant.py", 176, "#",
     "# u ≥ 0.3 时二次 feq 项 4.5u² 远小于线性项 3u)。闭炉质量源驱动的射流一旦越过该值，"),
    ("src/LBM/util/constant.py", 177, "#",
     "# 过松弛 (ω>1) 会在数步内指数放大 → NaN (厚颗粒热解 3D 崩溃根因, 2026-10)。"),
    ("src/LBM/util/constant.py", 179, "#",
     "# ── 格子拓扑常量 " + "─" * 60),
    ("src/LBM/util/constant.py", 180, "#",
     "# 各求解器共享的格子方向映射（避免在 bchandler / flow 模块各自定义）。"),
    ("src/LBM/util/constant.py", 182, "#",
     "# D2Q5 反向方向映射：q → LR[q]（0=静止, 1→3, 2→4）"),
    # ---------------- src/LBM/LBM_ax/_io.py ----------------
    ("src/LBM/LBM_ax/_io.py", 893, "        ",
     "        was identified as the root cause of the porous-advective blow-up \u2014"),
    ("src/LBM/LBM_ax/_io.py", 894, "        ",
     "        four independent tests in the AGENTS\u300c\u4f4e darcy \u53d1\u6563\u300dsection, plus the"),
    ("src/LBM/LBM_ax/_io.py", 1825, "    #:",
     "    #: \uff08043d2ea8/db3e614 \u5f15\u5165\uff1b\u7c7b\u5c5e\u6027\u5b9a\u4e49\u5728\u540e\u7eed\u4e00\u6b21 _io.py "
     "\u5408\u5e76\u4e2d\u88ab\u5355\u4fa7\u4e22\u5f03\u800c\u7528\u9014\u4fdd\u7559"),
    ("src/LBM/LBM_ax/_io.py", 1826, "    #:",
     "    #: \u2014\u20142026-09-28 \u7531 aligned \u817f\u7684 AttributeError \u66b4\u9732\u5e76\u6062\u590d\u3002"
     "\uff09\u89e6\u53d1\u4e0a\u754c\uff1a"),
    ("src/LBM/LBM_ax/_io.py", 1829, "    #:",
     "    #: \u4e0a\u8ff0\u7a97\u53e3\u552f\u4e00\u6709\u5b9e\u6d4b\u8bc1\u636e\u7684\u5b54\u9699\u7387\u533a\u95f4\uff08eps <= 0.1 "
     "\u4e0e 1/eps >= 10\uff09\u3002\u533a\u95f4\u5916"),
    ("src/LBM/LBM_ax/_io.py", 1830, "    #:",
     "    #: \u544a\u793a\u4fdd\u6301\u9759\u9ed8\u2014\u2014\u5168\u4ed3\u590d\u6838"
     "\uff08scripts/experiments/ax_re_adv_survey.py\uff09"),
    ("src/LBM/LBM_ax/_io.py", 1831, "    #:",
     "    #: \u91cc\u9a8c\u8bc1\u57fa\u7ebf thin_layer_tube_ax \u62a5 Re_adv = 113..127\uff08eps=0.5"
     "\uff09\u957f\u671f\u7a33\u5b9a\uff0c"),
    ("src/LBM/LBM_ax/_io.py", 1832, "    #:",
     "    #: Re_adv \u4e0e Re_adv*(1/eps-1) \u90fd\u5206\u4e0d\u5f00\u5df2\u77e5\u597d\u4e0e\u5df2\u77e5\u53d1\u6563\u3002"),
    ("src/LBM/LBM_ax/_io.py", 2434, "        ",
     "        WHAT THIS NO LONGER DOES (2026-10-03, \u7528\u6237\u88c1\u5b9a\u300c\u62d2\u7edd\u9b54\u6cd5"
     "\u6570\u4e0e\u94b3\u4f4d\u300d)"),
    ("src/LBM/LBM_ax/_io.py", 2665, "    # branch.",
     "    # branch.  \u53e6\u4e00\u6761\u540c\u6837\u6d3b\u7740\u7684\u8def\u5f84 = "
     "``thermalPropertiesSolid.solidK`` +"),
    ("src/LBM/LBM_ax/_io.py", 2666, "    # ``",
     "    # ``thermalDiff.type: derived``\uff08\u6309\u76f8 k \u8986\u5199\uff0cOFF \u65f6\u9010\u4f4d\u4e0d"
     "\u53d8\uff09\uff1b\u4e24\u8005\u90fd\u53ef\u7ed9"),
    ("src/LBM/LBM_ax/_io.py", 2667, "    #",
     "    # \u300c\u9010\u76f8\u5bfc\u70ed\u7387\u300d\uff0c\u540c\u914d\u65f6 solidK \u540e\u5199\u751f\u6548"
     "\uff08\u89c1 `_step_sources._solid_diffusivity`\uff09\u3002"),
    ("src/LBM/LBM_ax/_io.py", 2683, "    #",
     "            # \u6fc0\u6d3b _flow.py \u7684\u8f90\u5c04\u6e90\u9879\uff08\u539f TS_isRadiation \u6052 False "
     "\u2192 \u8f90\u5c04\u4ece\u672a\u751f\u6548,"),
    ("src/LBM/LBM_ax/_io.py", 2684, "    #",
     "            # 2026-10 ax \u8f90\u5c04\u652f\u6301\u4fee\u590d)"),
    ("src/LBM/LBM_ax/_io.py", 2694, "    #",
     "            # \u4e0d\u9759\u9ed8\u964d\u7ea7\uff1aP1_APPROACH / REAL_RADIATION \u65e0\u5185\u6838\u5b9e\u73b0\u3002"),
    ("src/LBM/LBM_ax/_io.py", 3296, "    #",
     "                # Vector.field(3): .shape \u4e0d\u542b\u5206\u91cf\u7ef4\u5ea6\uff0cto_numpy() \u672b\u5c3e"
     "\u591a\u4e00\u5217"),
]


def ascii_tokens(line: str) -> list[str]:
    """Runs of >=3 ASCII alphanumerics/punctuation -- the parts damage cannot touch."""
    out, cur = [], ""
    for ch in line:
        if ch.isascii() and (ch.isalnum() or ch in "._/-()"):
            cur += ch
        else:
            if len(cur) >= 3:
                out.append(cur)
            cur = ""
    if len(cur) >= 3:
        out.append(cur)
    return out


def main() -> int:
    by_file: dict[str, list[tuple[int, str, str]]] = {}
    for rel, row, prefix, new in REPAIRS:
        by_file.setdefault(rel, []).append((row, prefix, new))
    problems: list[str] = []
    staged: dict[str, list[str]] = {}
    for rel, items in by_file.items():
        path = REPO / rel
        lines = path.read_text(encoding="utf-8").splitlines()
        for row, prefix, new in sorted(items):
            old = lines[row - 1]
            old_ind = old[:len(old) - len(old.lstrip())]
            new_ind = new[:len(new) - len(new.lstrip())]
            if old_ind != new_ind:
                problems.append(f"INDENT {rel}:{row} {old_ind!r} != {new_ind!r}")
                continue
            if prefix and not old.lstrip().startswith(prefix.lstrip()):
                problems.append(f"PREFIX {rel}:{row} expected {prefix!r} got {old[:24]!r}")
                continue
            missing = [t for t in ascii_tokens(old) if t not in new]
            if missing:
                problems.append(f"ASCII {rel}:{row} lost {missing}")
                continue
            lines[row - 1] = new
        staged[rel] = lines
    if problems:
        for p in problems:
            print("GUARD " + p)
        print(f"refused to write; {len(problems)} guard(s) tripped, files untouched")
        return 1
    for rel, lines in staged.items():
        (REPO / rel).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"repaired {sum(1 for r, _p, _n in by_file[rel])} lines in {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
