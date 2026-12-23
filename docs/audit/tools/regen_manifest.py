#!/usr/bin/env python3
"""Update manifest.json after the ofax replacement: rewrite ofax blocks + add a caveat."""
import json
from pathlib import Path

REF = Path('/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga')
m = json.loads((REF/'manifest.json').read_text(encoding='utf-8'))

m['generated_utc'] = '2026-10-22T04:30:00Z'
m['description'] = (
    'Park 25.4 mm 木球 macro-TGA 实验 + porousGasificationFoam 仿真的六温度（633-879 K）对标数据集。'
    '**ofax 已于 2026-10-22 用上游原版 a9da3e5 / OpenFOAM-v2606 重跑替换（endTime 统一 800 s）；'
    'of3d 仍为 2026-09 旧构建，二者不可同表比较。**'
)
m['criteria_source'] = ('scripts/cases/of_macro_tga_anchors.py（crossing = 线性插值首穿越）；'
                        '2026-10-22 由 docs/audit/tools/regen_anchors.py 重算 ofax 行')

NEW_SOLVER = ('porousGasificationFoam (pjzuk/porousGasificationFoam @ a9da3e5, origin/main) '
              'built against OpenFOAM-v2606')
OLD_SOLVER_NOTE = ('porousGasificationFoam @ OpenFOAM 8 (Foundation, official deb) — '
                   '2026-09 build WITH REGRESSIONS (Srho cache R1, RRg(i) R2); kept in of3d only')

for lv, blk in m['levels'].items():
    T = int(lv)
    ofa = blk['files']['ofax']
    ofa['m0_kg'] = 4.451175e-05
    ofa['solver'] = NEW_SOLVER
    ofa['endTime_s'] = '800'
    ofa['probe_rows_source'] = 161
    ofa['probe_rows_distilled'] = 801
    ofa['regenerated'] = '2026-10-22'
    ofa['supersedes'] = OLD_SOLVER_NOTE
    blk['solver'] = NEW_SOLVER + ' (ofax) / ' + OLD_SOLVER_NOTE + ' (of3d)'

m.setdefault('caveats', []).append(
    'ofax 于 2026-10-22 由上游原版重跑（A=800 s）；of3d 仍是 2026-09 带 R1/R2 回归的旧构建。'
    '两者的 3D/ax 一致性声明（旧 README 的「晚期温度 <=0.1 K」）在新树上不再成立，不得混用。'
)

(REF/'manifest.json').write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('manifest.json updated:', len(m['levels']), 'levels')
print('caveats now:', len(m['caveats']))
