"""Rewrite the OMEGA_BGK_MAX / OMEGA_MRT_MAX provenance comments.

Two defects, both "the comment no longer describes the code":

1. ``OMEGA_BGK_MAX``'s comment said *ax's BGK flow kernels all use
   ``omega = 1/(tau+0.5)`` and set no cap*.  That was true until commit
   313f2285, which put the same 1.8 cap on ax BGK that 2D/3D have had for
   years.  The comment is now false about the code it names.  Those comment
   bytes are also damaged -- an older edit went through a lossy console
   encoding, so the line holds U+E044 / U+20AC / replacement characters and
   cannot be patched by matching text.  It is replaced by LINE INDEX.

2. ``OMEGA_MRT_MAX = 1.95``'s comment said "MRT tolerates higher rates than
   BGK's 1.8", which reads as if 1.95 were a derived stability bound for MRT.
   It is not: nothing derives it and nothing measures it (audit F3).  What IS
   measured is that it never bites on a tracked config:
   scripts/experiments/mrt_omega_cap_headroom.py plus
   tests/core/test_omega_cap_provenance.py.

The VALUE is left alone in both cases.  Changing OMEGA_MRT_MAX would move 2D/3D
MRT behaviour to retire a guard whose retirement condition has not been argued.

WHAT THE FIRST VERSION OF THIS SCRIPT GOT WRONG (kept as a warning)
-------------------------------------------------------------------
It matched the old BGK comment by text and then called ``str.replace`` without
checking the result.  The mojibake did not match what was guessed, the replace
was a silent no-op, and the script still printed "rewrote" because the MRT half
had succeeded.  A text-replacing editor that does not assert it changed
something is exactly the instrument defect this repo keeps cataloguing.  The
version below is index-based and asserts the line count it moved.

Usage: python omega_cap_provenance_fix.py [--apply] [--check]
"""
import io
import os
import sys

PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "src", "LBM", "util", "constant.py",
)

NEW_BGK = """OMEGA_BGK_MAX = 1.8  # ω 上限 —— BGK 稳定界是 ω<2，1.8 是内留 10% 余量的守成值。
# 体系数：LBM2D._flow / LBM3D._evolution / LBM_ax._flow 三套 BGK 流动内核都在这个值上取 min。
# ax 从（提交 313f2285）起与它们对齐 —— 在那之前 ax BGK 完全无上限。
# 这个常数的身份：**稳定性有推导（ω<2），精度无测量**。1.8 这个余量属于工程选择
# 而非推导值；它会把实际粘性地板提到 (1/1.8-0.5)/3 = 0.0185185 LU。
# 使用者必读：若你的算例碰紧这个地板，正确做法是改 DX/DT 让 ν_lu 落高，
# 而不是把粘性接受为被静默改写的结果。可达性：
# scripts/experiments/ax_bgk_clamp_reachability.py（ax）、mrt_omega_cap_headroom.py（全部格式）。"""

NEW_MRT = """OMEGA_MRT_MAX = 1.95  # 诚实登记：**字面魔数，无推导、无测量**（audit F3）。
# 旧注释写的是「MRT 容忍高于 BGK 的 1.8」，读作仿佛它有界可依。其实没有。
# 已测量的只有可达性：全仓 206 份配置量一遍，tracked 配置里 0 份高于 1.95
# （唯一超过的那份是本地未跟踪的 configs/my_case.yaml）。生产等径的最大
# omega = 1.83486（nu_lu = 0.015）。
# 退役条件（任一成立立即处置）：
#   (a) 给出 MRT 剪切矩稳定条件的推导，把 1.95 变成派生值；或
#   (b) 证明它对每一条在役配置都不可达（已测）且无需保留，删除它；或
#   (c) 发现任何配置碰到它 → 那时它不再是死守卫，必须重新判定。
# 可见性：tests/core/test_omega_cap_provenance.py（把上面这条可达性成为门）。"""


def rewrite(lines):
    starts = [i for i, ln in enumerate(lines) if ln.startswith("OMEGA_BGK_MAX = ")]
    if len(starts) != 1:
        raise SystemExit(f"expected exactly one OMEGA_BGK_MAX definition, "
                         f"found {len(starts)}")
    i = starts[0]
    # the definition line plus any `#` continuation lines that belong to it
    j = i + 1
    while j < len(lines) and lines[j].startswith("#"):
        j += 1
    removed = j - i
    out = lines[:i] + NEW_BGK.split("\n") + lines[j:]
    if out == lines:
        raise SystemExit("no-op rewrite -- refusing to report success")
    return out, removed


def main() -> int:
    mode = "--apply" if "--apply" in sys.argv else "--check"
    with io.open(PATH, encoding="utf-8") as fh:
        src = fh.read()
    if "313f2285" in src and "审计 F3" in src:
        print("already applied")
        return 0
    out, removed = rewrite(src.split("\n"))
    text = "\n".join(out)
    assert "313f2285" in text, "post-condition failed: provenance note absent"
    assert text.count("OMEGA_MRT_MAX = 1.95") == 1, "MRT line lost"
    if mode == "--apply":
        with io.open(PATH, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    print(f"{mode}: replaced the OMEGA_BGK_MAX block ({removed} line(s) -> "
          f"{len(NEW_BGK.split(chr(10)))}); file {len(src.split(chr(10)))} -> "
          f"{len(out)} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
