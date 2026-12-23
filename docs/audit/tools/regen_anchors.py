#!/usr/bin/env python3
"""Recompute anchors.csv + summary_yields.csv after the ofax replacement.

Reuses the EXACT criteria of scripts/cases/import_park_macro_tga_benchmark.py
(crossing = linear-interpolated first crossing; peak = max) so the numbers stay
comparable with the LBM-side analysis scripts.  Only the ofax source changes:
it now reads the 2026-10-21 upstream-v2606 runs.

of3d rows are KEPT AS-IS (2026-09 build) but tagged in the README; see report §8.

Correction (re-applied): the experiment rows must carry Park's own curve peaks
(Ts_center_peak_K / Ts_center_peak_t_s / Ts_surface_peak_K) read from
``<level>K/experiment/temperature_park.csv``; the first ofax rerun dropped them,
which made the documented 688 K centre peak (722 K @ 720 s) disappear from the
table.  ``Ts_avg_end_K`` is an OF probe average and stays blank for experiment.
REF is repo-relative so the script runs on any checkout (R73).
"""
import json
from pathlib import Path

REF = Path(__file__).resolve().parents[3] / 'data' / 'reference' / 'park_macro_tga'
LEVELS = [633, 688, 736, 783, 831, 879]

ANCHOR_COLUMNS = [
    "level_K", "source", "m0_kg", "t_end_s", "y_solid_end", "char_m0_end",
    "te_Ys_090", "te_Ys_075", "te_Ys_050", "te_Ys_025",
    "te_wood_050", "te_wood_010", "te_wood_001", "te_wood_0001", "te_char_090",
    "Ts_avg_end_K", "Ts_center_peak_K", "Ts_center_peak_t_s", "Ts_surface_peak_K",
    "Tgas_center_peak_K",
]
ANCHOR_HEADER = [
    "# Park macro-TGA 同判据锚点表（porousGasificationFoam + Park 实验）",
    "# 判据同 scripts/cases/of_macro_tga_anchors.py（crossing = 线性插值首穿越）；空 = 该源没有这一列 / 记录窗口内未穿越",
    "# te_Ys_xxx  : Y_solid = m_total/m0 <= xxx（experiment 行只有这条，源 = massdrop m_over_m0）",
    "# te_wood_xxx: m_wood/m0 <= xxx；010 = LBM analyze_macro_sep 判据，0001 = OF 原生 te",
    "# te_char_090: m_char/m0 达终值 90 %（analyze_park_open te_90 口径）",
    "# *_peak_*   : 全分辨率温度探针（of3d/ofax）或 Park 温度曲线（experiment）的极大值与时刻",
    "# ofax 的广延量（kg）已乘 360/3 = 120 还原完整轴对称体；本表全是归一量与温度，与该缩放无关",
    "# 2026-10-22: ofax 行由上游原版 a9da3e5 / OpenFOAM-v2606 重跑（endTime 统一 800 s）替换；of3d 行仍是 2026-09 旧构建，见 README 横幅",
    "# 2026-11-01: experiment 行补回 Park 温度曲线峰列（上一步重算漏写；688K 中心峰 722 K @ 720 s 见 README「已知特征」）",
]

def read_csv(p):
    rows = []
    with open(p, newline='', encoding='utf-8') as f:
        hdr = None
        for line in f:
            if line.startswith('#'):
                if hdr is None and 'time_s' in line:
                    # strip trailing "(Park macro-TGA, ...)" prose after the column list
                    txt = line.lstrip('#').split('(')[0]
                    hdr = [h.strip() for h in txt.split(',') if h.strip()]
                continue
            if hdr is None:
                continue
            rows.append(dict(zip(hdr, [x.strip() for x in line.split(',')])))
    return rows

def col(rows, k):
    return [float(r[k]) for r in rows]

def read_csv_plain(path):
    """time,value CSV with optional '#' comment lines (fig3 files)."""
    out=[]
    for line in open(path, encoding='utf-8'):
        if line.startswith('#') or not line.strip(): continue
        p=line.split(',')
        if len(p) < 2: continue
        try: out.append((float(p[0]), float(p[1])))
        except ValueError: pass
    return out

def crossing(t, y, thr):
    for i in range(1, len(y)):
        a, b = y[i-1], y[i]
        if (a >= thr > b) or (a < thr <= b):
            return t[i-1] + (thr-a)/(b-a)*(t[i]-t[i-1])
    return None

def peak(t, y):
    i = max(range(len(y)), key=lambda k: y[k])
    return y[i], t[i]

def anchors_for_level(lv):
    out = []
    ldir = REF / ('%dK' % lv)
    exp = ldir / 'experiment' / ('massdrop_%dK_column.csv' % lv)
    if exp.exists():
        d = read_csv(exp); t = col(d,'time_s'); y = col(d,'m_over_m0')
        row = dict(level_K=lv, source='experiment', m0_kg=None, t_end_s=t[-1],
                   y_solid_end=y[-1], te_Ys_090=crossing(t,y,0.90),
                   te_Ys_075=crossing(t,y,0.75), te_Ys_050=crossing(t,y,0.50),
                   te_Ys_025=crossing(t,y,0.25))
        # Park temperature curves: the per-level temperature_park.csv is the
        # authority where it exists (633/688/879 K); the 2026-10-24 WIP added
        # fig3/ vector-PDF digitisation as a fallback so regeneration covers
        # all six levels. Keep both, with the original curve first.
        curve = ldir / 'experiment' / 'temperature_park.csv'
        if curve.exists():
            c = read_csv(curve); tc = col(c,'time_s')
            row['Ts_center_peak_K'], row['Ts_center_peak_t_s'] = peak(
                tc, col(c,'T_center_K'))
            row['Ts_surface_peak_K'] = peak(tc, col(c,'T_surface_K'))[0]
        else:
            f3c = REF/'fig3'/('park_fig3_T%d_center.csv' % lv)
            f3s = REF/'fig3'/('park_fig3_T%d_surface.csv' % lv)
            if f3c.exists():
                rows3 = read_csv_plain(f3c)
                tc = [r[0] for r in rows3]; vc = [r[1] for r in rows3]
                if vc:
                    row['Ts_center_peak_K'], row['Ts_center_peak_t_s'] = peak(tc, vc)
                    row['Tgas_center_peak_K'] = row['Ts_center_peak_K']
            if f3s.exists():
                rows3 = read_csv_plain(f3s)
                ts = [r[0] for r in rows3]; vs = [r[1] for r in rows3]
                if vs:
                    row['Ts_surface_peak_K'] = peak(ts, vs)[0]
        out.append(row)
    for source in ('of3d','ofax'):
        sdir = ldir / source
        meta = json.loads((sdir/'meta.json').read_text(encoding='utf-8'))
        d = read_csv(sdir/'mass_yields.csv')
        t = col(d,'time_s'); ys = col(d,'m_total_m0')
        wood = col(d,'m_wood_m0'); char = col(d,'m_char_m0')
        row = dict(level_K=lv, source=source, m0_kg=meta['m0_kg'], t_end_s=t[-1],
                   y_solid_end=ys[-1], char_m0_end=char[-1],
                   te_Ys_090=crossing(t,ys,0.90), te_Ys_075=crossing(t,ys,0.75),
                   te_Ys_050=crossing(t,ys,0.50), te_Ys_025=crossing(t,ys,0.25),
                   te_wood_050=crossing(t,wood,0.50), te_wood_010=crossing(t,wood,0.10),
                   te_wood_001=crossing(t,wood,0.01), te_wood_0001=crossing(t,wood,1e-3),
                   te_char_090=(crossing(t,char,0.90*char[-1]) if char[-1]>0 else None),
                   Ts_avg_end_K=float(d[-1]['Ts_avg_K']))
        pr = sdir/'temperature_probes_1s.csv'
        if pr.exists():
            p = read_csv(pr); tp = col(p,'time_s')
            row['Tgas_center_peak_K'] = peak(tp, col(p,'T_gas_center_K'))[0]
            row['Ts_center_peak_K'], row['Ts_center_peak_t_s'] = peak(tp, col(p,'Ts_solid_center_K'))
            row['Ts_surface_peak_K'] = peak(tp, col(p,'Ts_solid_surface_K'))[0]
        out.append(row)
    return out

SPECS = {'m0_kg':'.6g', 't_end_s':'.0f', 'y_solid_end':'.6f', 'char_m0_end':'.6f',
         'Ts_avg_end_K':'.3f', 'Ts_center_peak_K':'.1f', 'Ts_center_peak_t_s':'.1f',
         'Ts_surface_peak_K':'.1f', 'Tgas_center_peak_K':'.1f'}

def render(rows):
    lines = list(ANCHOR_HEADER); lines.append(','.join(ANCHOR_COLUMNS))
    for r in rows:
        cells = []
        for c in ANCHOR_COLUMNS:
            v = r.get(c)
            if c == 'level_K': cells.append('%d' % v)
            elif c == 'source': cells.append(v)
            elif v is None: cells.append('')
            elif c.startswith('te_'): cells.append('%.1f' % v)
            else: cells.append(format(v, SPECS.get(c,'.6f')))
        lines.append(','.join(cells))
    return '\n'.join(lines) + '\n'

def summary():
    lines = ['# 各温度级别最终产率(时间终点见各行; 实验 m_gas = 1 - 末点失重)',
             '# temp_level_K, source, m0_kg, t_end_s, m_total_m0, m_wood_m0, m_char1_m0, m_char_m0, m_gas_plus_tar_m0']
    for lv in LEVELS:
        ldir = REF / ('%dK' % lv)
        exp = ldir/'experiment'/('massdrop_%dK_column.csv' % lv)
        if exp.exists():
            d = read_csv(exp); y = col(d,'m_over_m0'); t = col(d,'time_s')
            lines.append('%d,experiment,,%.0f,%.5f,,,,%.5f' % (lv, t[-1], y[-1], 1-y[-1]))
        for source in ('of3d','ofax'):
            d = read_csv(ldir/source/'mass_yields.csv')
            meta = json.loads((ldir/source/'meta.json').read_text(encoding='utf-8'))
            lines.append('%d,%s,%.6f,%.0f,%.5f,%.5g,%.5g,%.5g,%.5f' % (
                lv, source, meta['m0_kg'], float(d[-1]['time_s']),
                float(d[-1]['m_total_m0']), float(d[-1]['m_wood_m0']),
                float(d[-1]['m_char1_m0']), float(d[-1]['m_char_m0']),
                float(d[-1]['m_gas_plus_tar_m0'])))
    return '\n'.join(lines) + '\n'

if __name__ == '__main__':
    rows = []
    for lv in LEVELS:
        rows.extend(anchors_for_level(lv))
    # newline='\n': these files are pinned to LF by .gitattributes (R08), and the
    # byte-level importer --check compares them as bytes.
    for name, text in (('anchors.csv', render(rows)),
                       ('summary_yields.csv', summary())):
        with open(REF/name, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(text)
    print('anchors.csv rows=%d' % len(rows))
    print('summary_yields.csv written')
