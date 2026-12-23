"""生成「直筒臂」孪生配置：以 ax_qz350_ifc.yaml 为底，只删掉收口锥。

用途：直筒 vs 收口锥的**严格**几何 A/B。附件
`ax_qz_350mm_m3_base_2.yaml` 是直筒基线，但它与 ifc.yaml 的 DT、入口速度、
壁温 ramp、阻力车道、气固换热、内边界全不一样，直接对拍无法归因。所以
这里以生产配置 ifc.yaml 为底，仅删除两处几何/固相定义：
  - geometry.outlet_cone        （24mm 厚石英实心锥，长缓锥 200->350mm）
  - initialCondition.solid.cone （锥的 poro 物性，porosity=0 -> solid=1）
其余所有行**逐字保留**（含 solidInterfaceBC / radiationProperties：没有
solid>=1 墙时前者是 no-op，surfaceSV 只给锥用也是 no-op），保证两条腿只差几何。

输出 configs/ax_qz350_ifc_nocone.yaml，并打印删除行清单便于核对。
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "configs/ax_qz350_ifc.yaml")
DST = os.path.join(ROOT, "configs/ax_qz350_ifc_nocone.yaml")

HEADER = """# 直筒臂（严格几何 A/B 用）—— 由 make_qz350_nocone_config.py 从
# ax_qz350_ifc.yaml 生成，仅删除 geometry.outlet_cone 与
# initialCondition.solid.cone 两个块，其余逐字不变。
# 直筒几何来源：附件 ax_qz_350mm_m3_base_2.yaml（"straight-bore, no inlet
# nozzle or outlet taper"），但那份配置的 DT/入口速度/壁温/阻力车道/气固换热
# 与生产口径全不同，不能直接对拍；本文件把它对齐到 ax_qz350_ifc.yaml。
# A 臂（有锥）= ax_qz350_ifc.yaml，B 臂（直筒）= 本文件。
"""

lines = open(SRC, encoding="utf-8").read().splitlines(keepends=True)
out, removed, in_block, block_indent, block_name = [], [], False, None, None
TARGETS = {"  outlet_cone:": "geometry.outlet_cone",
           "    cone:": "initialCondition.solid.cone"}

for ln in lines:
    stripped = ln.rstrip("\n")
    if in_block:
        # 块结束：遇到缩进 <= 块自身缩进的非空行
        if stripped.strip() and (len(stripped) - len(stripped.lstrip())) <= block_indent:
            in_block = False
        else:
            removed.append(stripped)
            continue
    key = stripped if stripped in TARGETS else None
    if key is not None:
        in_block = True
        block_indent = len(stripped) - len(stripped.lstrip())
        block_name = TARGETS[key]
        removed.append(stripped)
        continue
    out.append(ln)

if len([r for r in removed if r.strip()]) < 2:
    raise SystemExit("没有匹配到两个目标块，拒绝生成（避免静默 no-op A/B）")

text = HEADER + "".join(out)
with open(DST, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)

print(f"写入 {DST}")
print(f"删除 {len(removed)} 行（{block_name} 是最后一个块）")
print("删除的非空行：")
for r in removed:
    if r.strip() and not r.lstrip().startswith("#"):
        print("   -", r.strip())

# 校验：用 yaml 解析两份配置，确认除这两个键外完全一致
import yaml
a = yaml.safe_load(open(SRC, encoding="utf-8"))
b = yaml.safe_load(open(DST, encoding="utf-8"))
a["geometry"].pop("outlet_cone", None)
a["initialCondition"]["solid"].pop("cone", None)
same = (a == b)
print("解析后除两处几何外完全一致:", same)
if not same:
    for k in set(a) | set(b):
        if a.get(k) != b.get(k):
            print("  差异顶层键:", k)
    raise SystemExit("生成结果与严格 A/B 要求不符")
print("geometry 区:", sorted(b["geometry"]))
print("solid 区  :", sorted(b["initialCondition"]["solid"]))
