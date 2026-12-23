#!/usr/bin/env python3
"""OF (v2606 upstream) vs Park experiment: centre/surface temperature, all available levels.

Reads:
  data/reference/park_macro_tga/<T>K/ofax/temperature_probes_1s.csv   (new, 2026-10-21)
  data/reference/park_macro_tga/<T>K/experiment/temperature_park.csv  (only 633/688/879)
"""
import csv, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = Path('D:/YZS/lbm_multiphysics/data/reference/park_macro_tga')
FIG = Path('D:/YZS/lbm_multiphysics/docs/audit/figures')

LEVELS = [633, 688, 736, 783, 831, 879]
COL = {633:'#1f77b4', 688:'#2ca02c', 736:'#d62728', 783:'#9467bd', 831:'#ff7f0e', 879:'#8c564b'}
# experiment temperature curves exist only for 633(->638), 688, 879
EXPMAP = {633: (633, '638 K exp'), 688: (688, '688 K exp'), 879: (879, '879 K exp')}

def read(path):
    rows = []
    hdr = None
    for line in open(path, encoding='utf-8'):
        if line.startswith('#'):
            if hdr is None and 'time' in line:
                txt = line.lstrip('#').split('(')[0]
                hdr = [h.strip() for h in txt.split(',') if h.strip()]
            continue
        if hdr is None: continue
        rows.append(dict(zip(hdr, [x.strip() for x in line.split(',')])))
    return rows

def col(rows, k):
    return [float(r[k]) for r in rows]

def main():
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.6), sharex=True)
    for T in LEVELS:
        d = REF / ('%dK' % T) / 'ofax' / 'temperature_probes_1s.csv'
        if not d.exists():
            print('skip model', T); continue
        r = read(d)
        t = col(r,'time_s')
        ax[0].plot(t, col(r,'T_gas_center_K'), color=COL[T], lw=1.7, label='%d K (gas)'%T)
        ax[1].plot(t, col(r,'Ts_solid_center_K'), color=COL[T], lw=1.7, label='%d K (solid)'%T)
        ax[0].axhline(T, color=COL[T], lw=0.7, ls=':', alpha=0.55)
        # experiment markers (only where available)
        if T in EXPMAP:
            e = REF / ('%dK' % T) / 'experiment' / 'temperature_park.csv'
            if e.exists():
                re_ = read(e)
                te = col(re_,'time_s')
                ax[0].plot(te, col(re_,'T_center_K'), 'o', ms=3.0, mfc='none',
                           color=COL[T], alpha=0.9, label='%d K exp'%T)
    ax[0].set_title('pellet CENTRE temperature: OF (lines) vs Park experiment (circles)')
    ax[1].set_title('pellet CENTRE temperature, solid phase (OF only; no exp data)')
    for a in ax:
        a.set_xlabel('time [s]'); a.set_ylabel('T [K]')
        a.grid(alpha=0.3); a.set_xlim(0, 800)
        a.legend(fontsize=7.5, ncol=2)
    fig.suptitle('porousGasificationFoam @ OpenFOAM-v2606 (upstream a9da3e5), six furnace levels', fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.95])
    fig.savefig(FIG/'fig_of_vs_exp_temperature.png', dpi=140, bbox_inches='tight')
    print('saved fig_of_vs_exp_temperature.png')

if __name__ == '__main__':
    main()
