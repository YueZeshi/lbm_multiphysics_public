#!/usr/bin/env python3
"""OF (v2606 upstream) vs Park experiment, WITH experimental error bars.

Experimental sources handled here:
  massdrop_park.dat          6 columns: 633/683/736/783/831/879 (the yield reference)
  massdrop_errors.txt        2 columns with SWAPPED headers (verified in tools/_swapchk.py):
                               header says #879K but values match 683 K, and vice versa
  <T>K_temperature_errors.dat  centre-temperature uncertainty (688, 879)

Outputs:
  figures/fig_of_vs_exp_mass.png        mass loss, 4 panels (633/688/736/879)
  figures/fig_of_vs_exp_T_all.png       centre temperature with error bars
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = Path('D:/YZS/lbm_multiphysics/data/reference/park_macro_tga')
FIG = Path('D:/YZS/lbm_multiphysics/docs/audit/figures')
UP  = Path('D:/YZS/lbm_multiphysics/docs/audit/data')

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

def col(rows,k):
    return [float(r[k]) for r in rows]

# ---------- experimental errors ----------
def load_mass_errors():
    """returns {temp: [(t, m, err), ...]} with corrected temperature labels"""
    P = Path('D:/YZS/lbm_multiphysics/docs/audit/data/massdrop_errors.txt')
    a=[]; b=[]
    for line in open(P, encoding='utf-8'):
        if line.startswith('#'): continue
        f=line.split('\t')
        try: a.append((int(f[0]), float(f[1].split()[0]), float(f[1].split()[1])))
        except Exception: pass
        try: b.append((int(f[2]), float(f[3].split()[0]), float(f[3].split()[1])))
        except Exception: pass
    # headers are swapped: column "879K" is really 683 K, column "688K" is really 879 K
    return {683: a, 879: b}

def load_T_errors(temp):
    P = Path('D:/YZS/lbm_multiphysics/docs/audit/data/exp_Terr_%d.dat' % temp)
    out=[]
    if not P.exists(): return out
    for line in open(P, encoding='utf-8'):
        if line.startswith('#'): continue
        f=line.split()
        if len(f) < 3: continue
        try:
            t=float(f[0]); v=float(f[-2]); e=float(f[-1])
            out.append((t, v, e))
        except Exception: pass
    return out

def main():
    mass_err = load_mass_errors()

    # ---------- fig 1: mass loss 2x2 ----------
    panels = [(633,'638 K exp'), (688,'688 K exp (683 col)'), (736,'736 K exp'), (879,'879 K exp')]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=False, sharey=True)
    for ax, (T, title) in zip(axes.flat, panels):
        ecol = 683 if T == 688 else T
        # model (ofax)
        m = read_kv(REF / ('%dK' % T) / 'ofax' / 'mass_yields.csv')
        ax.plot(col(m,'time_s'), col(m,'m_total_m0'), color=COL[T], lw=2.0,
                label='OF (v2606)')
        # experiment curve
        e = REF / ('%dK' % T) / 'experiment' / ('massdrop_%dK_column.csv' % T)
        if e.exists():
            d = read_kv(e)
            ax.plot(col(d,'time_s'), col(d,'m_over_m0'), 'o-', ms=3.2, lw=1.2,
                    mfc='none', color='#333333', label='Park exp')
        # error bars (only 683 / 879 exist)
        if ecol in mass_err:
            pts = mass_err[ecol]
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        fmt='s', ms=3.4, mfc='none', color='#111111', ecolor='#111111',
                        elinewidth=0.9, capsize=3, label='exp ± err')
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel('time [s]'); ax.set_ylabel('m / m$_0$')
        ax.set_xlim(0, 820); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc='lower left')
    fig.suptitle('mass loss: OF @ v2606 (a9da3e5) vs Park experiment, with experimental error bars',
                 fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.95])
    fig.savefig(FIG/'fig_of_vs_exp_mass.png', dpi=140, bbox_inches='tight')
    print('saved fig_of_vs_exp_mass.png')

    # ---------- fig 2: centre temperature with error bars ----------
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for T in LEVELS:
        p = REF / ('%dK' % T) / 'ofax' / 'temperature_probes_1s.csv'
        if not p.exists(): continue
        d = read_kv(p)
        ax.plot(col(d,'time_s'), col(d,'T_gas_center_K'), color=COL[T], lw=1.8,
                label='%d K OF' % T)
    # experiment centre temperature + errors
    for T, ecol in ((633,633), (688,688), (879,879)):
        e = REF / ('%dK' % T) / 'experiment' / 'temperature_park.csv'
        if not e.exists(): continue
        d = read_kv(e)
        ax.plot(col(d,'time_s'), col(d,'T_center_K'), 'o', ms=2.8, mfc='none',
                color=COL[T], alpha=0.85, label='%d K exp centre' % T)
    for T in (688, 879):
        pts = load_T_errors(T)
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        fmt='s', ms=4.0, mfc='none', color=COL[T], ecolor=COL[T],
                        elinewidth=1.0, capsize=3.5, alpha=0.9,
                        label='%d K exp ± err' % T)
    ax.set_xlabel('time [s]'); ax.set_ylabel('T$_{centre}$ [K]')
    ax.set_xlim(0, 820); ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    ax.set_title('pellet centre temperature: OF vs Park experiment (with uncertainty)', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG/'fig_of_vs_exp_T_all.png', dpi=140, bbox_inches='tight')
    print('saved fig_of_vs_exp_T_all.png')

if __name__ == '__main__':
    main()
