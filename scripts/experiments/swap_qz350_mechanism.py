#!/usr/bin/env python
"""把一份 qz350 配置的化学反应块换成另一份配置的（单旋钮派生）。

## 为什么需要

`qz350` 家族有两套机理，必须能在**同一网格、同一域、同一条温度轨迹**下 A/B：

- **m3** = Park model-3 三反应（`M1_wood_to_tar` / `M2_wood_to_intermediate` /
  `M3_intermediate_to_char_gas`）—— 生产口径、与 Zuk 2022 Table 5 一致
- **6rxn** = COMSOL 六反应（`R1_wood_to_tar` … `R6_tar_to_gas`）—— 灵敏度套件基准

手抄 300 行 YAML 不可接受（会把两套机理解释不清的差异混进拼写错误）。
本脚本只做**一处**替换：`chemicalProperties.reactions` 整块（连同它前面的
注释），外加 `name` / `author` / `output.path` / 文首注释块。几何、网格、DT、
边界、物种定义、升温曲线一律逐字保留 —— 脚本跑完自己 `diff` 一遍，
**除这四处外不许有差异**，否则 exit 2。

## 用法

    PYTHONPATH=. python scripts/experiments/swap_qz350_mechanism.py \\
        --base configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml \\
        --mech m3 \\
        --src configs/ax_qz350_bed_ramp20.yaml \\
        --out configs/ax_qz350_bed_ramp20_3rxn_coarse.yaml

`--src` 是机理的来源配置（默认按 mech 走：m3 → `ax_qz350_bed_ramp20.yaml`，
6rxn → `ax_qz350_bed_ramp20_6rxn.yaml`）。
"""
from __future__ import annotations

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

DEFAULT_SRC = {
    "m3": "configs/ax_qz350_bed_ramp20.yaml",
    "6rxn": "configs/ax_qz350_bed_ramp20_6rxn.yaml",
}
TAG = {
    "m3": ("3rxn", "Park model-3 三反应", "M1/M2/M3"),
    "6rxn": ("6rxn", "COMSOL 六反应", "R1…R6"),
}


def _read(path: str) -> list[str]:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read().splitlines(keepends=True)


def _find_reaction_block(lines: list[str]) -> tuple[int, int]:
    """返回 reactions 块的 [start, end)：含其前导注释行，止于下一个顶层键之前。"""
    start = None
    for i, ln in enumerate(lines):
        if ln.rstrip("\r\n") == "  reactions:":
            start = i
            break
    if start is None:
        raise SystemExit("找不到 `  reactions:`（缩进必须是 2 空格）")
    # 向上吃掉紧贴的注释行
    j = start
    while j > 0 and lines[j - 1].lstrip().startswith("#"):
        j -= 1
    start = j
    # 向下到第一个顶层键（列 0 起、非注释、非空）
    k = start
    while k < len(lines):
        s = lines[k]
        if k > start and s.strip() and not s[0].isspace() and not s.startswith("#"):
            break
        k += 1
    return start, k


def _set_scalar(lines: list[str], key: str, value: str, count: int = 1) -> int:
    pat = re.compile(rf"^(\s*){re.escape(key)}:.*$")
    hit = 0
    for i, ln in enumerate(lines):
        m = pat.match(ln.rstrip("\r\n"))
        if m:
            lines[i] = f"{m.group(1)}{key}: {value}\n"
            hit += 1
            if hit == count:
                break
    return hit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mech", required=True, choices=sorted(DEFAULT_SRC))
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src = a.src or DEFAULT_SRC[a.mech]
    base_lines = _read(a.base)
    src_lines = _read(src)

    b0, b1 = _find_reaction_block(base_lines)
    s0, s1 = _find_reaction_block(src_lines)
    block = src_lines[s0:s1]
    if not block:
        raise SystemExit(f"{src} 的 reactions 块是空的")

    out = base_lines[:b0] + block + base_lines[b1:]

    # 文首注释块整体重写（第一个非注释行之前）
    hdr_end = 0
    while hdr_end < len(out) and (out[hdr_end].lstrip().startswith("#")
                                  or not out[hdr_end].strip()):
        hdr_end += 1
    tag, mech_name, names = TAG[a.mech]
    stem = os.path.splitext(os.path.basename(a.out))[0]
    header = [
        "# =============================================================================\n",
        f"# {stem} —— 由 swap_qz350_mechanism.py 生成，勿手改\n",
        "# =============================================================================\n",
        f"# base : {a.base}\n",
        f"# mech : {mech_name}（{names}），取自 {src}\n",
        "#\n",
        "# 除 `chemicalProperties.reactions` 整块与 name/author/output.path 三行外，\n",
        "# 与 base **逐字相同** —— 这是「只看机理」这一条 A/B 的单旋钮保证。\n",
        "# 要改别的旋钮请改 base 再重新生成。\n",
        "# =============================================================================\n",
        "\n",
    ]
    out = header + out[hdr_end:]

    n_name = _set_scalar(out, "name", stem)
    n_auth = _set_scalar(out, "author",
                         f"generated from {os.path.basename(a.base)} with {tag} kinetics")
    n_path = _set_scalar(out, "path", f"runs/vtk_{stem}")
    if min(n_name, n_auth, n_path) < 1:
        raise SystemExit(f"name/author/path 三行没找全（{n_name}/{n_auth}/{n_path}）")

    dst = os.path.join(ROOT, a.out)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(out)

    # 自证（结构化，不信文本 diff）：解析后逐块比对
    #   1. 除 chemicalProperties 外的每个顶层键必须与 base 完全相等
    #   2. chemicalProperties.reactions 必须与 src 的完全相等
    #   3. 反应条数与名字必须与声明的机理一致
    try:
        import yaml
    except ImportError:  # pragma: no cover
        print("  ! 没有 yaml，跳过结构化自证")
        return 0
    b = yaml.safe_load("".join(base_lines))
    s = yaml.safe_load("".join(src_lines))
    o = yaml.safe_load("".join(out))
    expect_n = {"m3": 3, "6rxn": 6}[a.mech]
    IGNORE = {"name", "author", "path"}   # 本脚本有意改写的三个键（任意深度）

    def walk(x, y, at=""):
        """递归找差异，跳过 IGNORE 里的键名。"""
        out_ = []
        if type(x) is not type(y) and not (isinstance(x, (int, float))
                                           and isinstance(y, (int, float))):
            return [f"{at}: 类型 {type(x).__name__} vs {type(y).__name__}"]
        if isinstance(x, dict):
            for k in set(x) | set(y):
                if k in IGNORE:
                    continue
                if k not in x:
                    out_.append(f"{at}.{k}: 只在后者")
                elif k not in y:
                    out_.append(f"{at}.{k}: 只在前者")
                else:
                    out_ += walk(x[k], y[k], f"{at}.{k}")
        elif isinstance(x, list):
            if len(x) != len(y):
                out_.append(f"{at}: 长度 {len(x)} vs {len(y)}")
            else:
                for i, (xi, yi) in enumerate(zip(x, y)):
                    out_ += walk(xi, yi, f"{at}[{i}]")
        elif x != y:
            out_.append(f"{at}: {x!r} vs {y!r}")
        return out_

    bad: list[str] = []
    for k in b:
        if k == "chemicalProperties":
            continue
        bad += [f"顶层键 `{k}` 差异 -> {d}" for d in walk(b[k], o.get(k), k)]
    rt_o = o["chemicalProperties"]["reactions"]
    rt_s = s["chemicalProperties"]["reactions"]
    if rt_o != rt_s:
        bad.append("reactions 与 src 不一致")
    if len(rt_o) != expect_n:
        bad.append(f"反应数 {len(rt_o)} != 期望 {expect_n}")
    # reactions 之外，chemicalProperties 其余键也必须与 base 一致
    cp_b = {k: v for k, v in b["chemicalProperties"].items() if k != "reactions"}
    cp_o = {k: v for k, v in o["chemicalProperties"].items() if k != "reactions"}
    bad += [f"chemicalProperties 差异 -> {d}" for d in walk(cp_b, cp_o, "chemicalProperties")]

    names = " / ".join(r["name"] for r in rt_o)
    print(f"wrote {a.out}  ({len(out)} 行, reactions 块 {len(block)} 行, {len(rt_o)} 反应)")
    print(f"  机理: {names}")
    if bad:
        for m in bad:
            print("  !", m)
        print("  => 结构自证失败，请检查")
        return 2
    print("  自证: 除 chemicalProperties.reactions 外与 base 逐键相同；反应块与 src 逐键相同")
    return 0


if __name__ == "__main__":
    sys.exit(main())
