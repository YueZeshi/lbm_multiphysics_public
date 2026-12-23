#!/usr/bin/env python3
"""OF (v2606 upstream) vs Park experiment for ALL SIX furnace levels.

Experiment temperature history comes from fig3/ (Park 2010 Fig.3, digitised from
the vector PDF and validated against four independent records to within 0.5 K):
    fig3/park_fig3_T{level}_{center,surface}.csv    columns: time_s, T_K

Also overlays the uncertainty where it exists (688 / 879 K only).
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = Path('D:/YZS/lbm_multiphysics/data/reference/park_macro_tga')
FIG = Path('D:/YZS/lbm_multiphysics/docs/audit/figures')
DATA = Path('D:/YZS/lbm_multiphysics/docs/audit/data')

LEVELS = [633, 688, 736, 783, 831, 879]
COL = {633:'#1f77b4', 688:'#2ca02c', 736:'#d62728', 783:'#9467bd', 831:'#ff7f0e', 879:'#8c564b'}

def read_kv(path):
    rows=[]; hdr=None
    for line in open(path, encoding='utf-8'):
        if line.startswith('#'):
            if hdr is None and 'time' in line:
                txt = line.lstrip('#').split('(')[0]
                hdr=[h.strip() for h in txt.split(',') if h.strip()]
            continue
        if hdr is None: continue
        rows.append(dict(zip(hdr, [x.strip() for x in line.split(',')])))
    return rows

def read_plain(path):
    """simple time,value csv (fig3 files)"""
    t=[]; v=[]
    for line in open(path, encoding='utf-8'):
        if line.startswith('#') or not line.strip(): continue
        p=line.split(',')
        if len(p)<2: continue
        try: t.append(float(p[0])); v.append(float(p[1]))
        except ValueError: pass
    return t,v

def load_T_errors(temp):
    P = DATA / ('exp_Terr_%d.dat' % temp)
    out=[]
    if not P.exists(): return out
    for line in open(P, encoding='utf-8'):
        if line.startswith('#'): continue
        f=line.split()
        if len(f)<3: continue
        try: out.append((float(f[0]), float(f[-2]), float(f[-1])))
        except ValueError: pass
    return out

def main():
    # ============ figure 1: centre temperature, 2x3 panels ============
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))
    for ax, T in zip(axes.flat, LEVELS):
        ax.axhline(T, color='0.6', ls=':', lw=1.1)
        p = REF / ('%dK' % T) / 'ofax' / 'temperature_probes_1s.csv'
        if p.exists():
            d = read_kv(p)
            tt=[float(r['time_s']) for r in d]
            ax.plot(tt, [float(r['T_gas_center_K']) for r in d],
                    color=COL[T], lw=2.0, label='OF centre (gas)')
            ax.plot(tt, [float(r['Ts_solid_center_K']) for r in d],
                    color=COL[T], lw=1.3, ls='--', alpha=0.75, label='OF centre (solid)')
        f3 = REF/'fig3'/('park_fig3_T%d_center.csv'%T)
        if f3.exists():
            te,ve = read_plain(f3)
            ax.plot(te, ve, 'o', ms=2.2, mfc='none', color='#222222',
                    alpha=0.8, label='exp centre (Fig.3)')
        err = load_T_errors(T)
        if err:
            ax.errorbar([e[0] for e in err],[e[1] for e in err],yerr=[e[2] for e in err],
                        fmt='s', ms=3.6, mfc='none', color='#000000',
                        elinewidth=0.9, capsize=3, label='exp ± err')
        ax.set_title('%d K  (furnace = dotted)' % T, fontsize=11)
        ax.set_xlabel('time [s]'); ax.set_ylabel('T$_{centre}$ [K]')
        ax.set_xlim(0, 820); ax.grid(alpha=0.3)
        ax.legend(fontsize=6.8, loc='lower right')
    fig.suptitle('pellet CENTRE temperature — OF (v2606 a9da3e5, ax) vs Park experiment (Fig.3 digitised)',
                 fontsize=13)
    fig.tight_layout(rect=[0,0,1,0.955])
    fig.savefig(FIG/'fig_of_vs_exp_T_6panel.png', dpi=135, bbox_inches='tight')
    print('saved fig_of_vs_exp_T_6panel.png')

    # ============ figure 2: overlay all six ============
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    for T in LEVELS:
        p = REF / ('%dK' % T) / 'ofax' / 'temperature_probes_1s.csv'
        if p.exists():
            d = read_kv(p)
            ax.plot([float(r['time_s']) for r in d],
                    [float(r['T_gas_center_K']) for r in d],
                    color=COL[T], lw=2.0, label='%d K OF' % T)
        f3 = REF/'fig3'/('park_fig3_T%d_center.csv'%T)
        if f3.exists():
            te,ve = read_plain(f3)
            ax.plot(te, ve, 'o', ms=1.8, mfc='none', color=COL[T], alpha=0.55)
        ax.axhline(T, color=COL[T], lw=0.6, ls=':', alpha=0.5)
    ax.set_xlabel('time [s]'); ax.set_ylabel('T$_{centre}$ [K]')
    ax.set_xlim(0, 820); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, title='line = OF, circles = experiment', title_fontsize=8)
    ax.set_title('centre temperature, all six levels: OF (solid line) vs Park experiment (open circles)', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG/'fig_of_vs_exp_T_all6.png', dpi=140, bbox_inches='tight')
    print('saved fig_of_vs_exp_T_all6.png')

if __name__ == '__main__':
    main()
