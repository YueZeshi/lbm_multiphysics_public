#!/usr/bin/env python3
"""Centre-temperature history figure (macroTGA 6-furnace sweep)."""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = r'D:/YZS/lbm_multiphysics/docs/audit/data'
FIG = r'D:/YZS/lbm_multiphysics/docs/audit/figures/fig_center_T.png'
CASES = [(633, 'T633'), (688, 'T688'), (736, 'UP'), (783, 'T783'), (831, 'T831'), (879, 'T879')]
COLS = {633: '#1f77b4', 688: '#2ca02c', 736: '#d62728', 783: '#9467bd', 831: '#ff7f0e', 879: '#8c564b'}

def load(name):
    d = {'time': [], 'Tc': [], 'Tsc': [], 'Tmean': [], 'Tmax': []}
    with open(os.path.join(DATA, 'center_T_%s.csv' % name), newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            for k in d:
                d[k].append(float(r[k]))
    return d

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
for T, name in CASES:
    d = load(name)
    ax[0].plot(d['time'], d['Tc'], color=COLS[T], lw=1.8, label='%d K' % T)
    ax[1].plot(d['time'], d['Tsc'], color=COLS[T], lw=1.8, label='%d K' % T)
    ax[0].axhline(T, color=COLS[T], lw=0.7, ls=':', alpha=0.6)
    ax[1].axhline(T, color=COLS[T], lw=0.7, ls=':', alpha=0.6)

ax[0].set_title('gas temperature at pellet centre (r=0.44 mm, z=-1.0 mm)')
ax[1].set_title('solid temperature at pellet centre')
for a in ax:
    a.set_xlabel('time [s]')
    a.set_ylabel('T [K]')
    a.grid(alpha=0.3)
    a.legend(fontsize=8, ncol=2)
    a.set_xlim(0, 800)
ax[0].annotate('dotted = furnace temperature', xy=(0.02, 0.03), xycoords='axes fraction', fontsize=8, color='0.35')
fig.tight_layout()
fig.savefig(FIG, dpi=130)
print('saved', FIG)
for T, name in CASES:
    d = load(name)
    i = max(range(len(d['Tc'])), key=lambda k: d['Tsc'][k])
    print('%3d K  Tc(800)=%.1f  Tsc(800)=%.1f  Ts max=%.1f @%.0fs  Tc max=%.1f' % (
        T, d['Tc'][-1], d['Tsc'][-1], d['Tsc'][i], d['time'][i], max(d['Tc'])))
