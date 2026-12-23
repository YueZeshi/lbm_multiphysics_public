#!/usr/bin/env python3
"""Figures for the porousGasificationFoam temperature sweep (audit report)."""
import os, csv, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r'D:/YZS/lbm_multiphysics/docs/audit'
DATA = os.path.join(ROOT, 'data')
FIG = os.path.join(ROOT, 'figures')
EXP = r'D:/YZS/lbm_multiphysics/docs/audit/data/massdrop_park.dat'

CASES = [(633, 'T633'), (688, 'T688'), (736, 'up_736'), (783, 'T783'),
         (831, 'T831'), (879, 'T879')]
COLS = {633: '#1f77b4', 688: '#2ca02c', 736: '#d62728', 783: '#9467bd',
        831: '#ff7f0e', 879: '#8c564b'}
RHOS = 1050.0
# the Park table has a 683 K column; the tutorial/case set uses 688 K
EXPCOL = {633: 633, 688: 683, 736: 736, 783: 783, 831: 831, 879: 879}

def load_csv(p):
    with open(p, newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(x for x in f if not x.startswith('#'))]
    d = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (TypeError, ValueError):
                vals.append(np.nan)
        d[k] = np.array(vals)
    return d

def exp_table():
    cols, rows = None, []
    for line in open(EXP, encoding='utf-8'):
        if line.startswith('#'):
            if 'time' in line:
                cols = [c for c in line[1:].split() if c != 'time']
            continue
        p = line.split()
        if p: rows.append([float(x) for x in p])
    return cols, rows

def lstsq(x, y, base=1e-12):
    """time of first crossing; simple."""
    for i in range(1, len(y)):
        if y[i] <= base < y[i-1]:
            return x[i]
    return np.nan

def main():
    os.makedirs(FIG, exist_ok=True)
    cols, exprows = exp_table()
    expt = np.array([r[0] for r in exprows])
    expv = {}
    for i, c in enumerate(cols):
        expv[float(c)] = np.array([r[1+i] if len(r) > 1+i else np.nan for r in exprows])

    series, logs = {}, {}
    for T, name in CASES:
        ps = os.path.join(DATA, name + '_series.csv')
        pl = os.path.join(DATA, name + '_log.csv')
        if not (os.path.exists(ps) and os.path.exists(pl)):
            print('skip', name); continue
        series[T] = load_csv(ps)
        logs[T] = load_csv(pl)
    if not series:
        print('no data'); return

    # ---------- fig 1: mass drop ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=150)
    for T in sorted(series):
        lg = logs[T]; m0 = RHOS * 0.6 * 7.065e-8
        t = lg['time']; m = 1.0 - (-lg['lost'])/m0
        keep = t <= 800
        ax.plot(t[keep], m[keep], '-', color=COLS[T], lw=1.4, label='%d K model' % T)
        if EXPCOL.get(T, T) in expv:
            e = expv[EXPCOL.get(T, T)]
            ax.plot(expt, e, 'o', ms=2.6, mfc='none', color=COLS[T], alpha=0.8)
    ax.set_xlabel('time [s]'); ax.set_ylabel('m / m$_0$ [-]')
    ax.set_xlim(0, 800); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title('TGA mass loss: lines = model, circles = Park experiment')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_massdrop.png')); plt.close(fig)

    # ---------- fig 2: gas release rate ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    for T in sorted(logs):
        lg = logs[T]
        ax.plot(lg['time'], lg['rate']*1e6, '-', color=COLS[T], lw=1.3, label='%d K' % T)
    ax.set_xlabel('time [s]'); ax.set_ylabel('gas release rate [mg/s]')
    ax.set_xlim(0, 800); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title('pyrolysis gas release rate')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_rate.png')); plt.close(fig)

    # ---------- fig 3: pressure ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    for T in sorted(series):
        s = series[T]
        ax.semilogy(s['time'], np.maximum(s['p2p'], 1e-6), '-', color=COLS[T], lw=1.3,
                    label='%d K' % T)
    ax.set_xlabel('time [s]'); ax.set_ylabel('p$_{max}$ - p$_{min}$ [Pa]')
    ax.set_xlim(0, 800); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    ax.set_title('pressure non-uniformity in the domain')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_pressure.png')); plt.close(fig)

    # ---------- fig 4: pellet velocity ----------
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    for T in sorted(series):
        s = series[T]
        ax.semilogy(s['time'], np.maximum(s['Umean'], 1e-9), '-', color=COLS[T], lw=1.3,
                    label='%d K' % T)
    ax.set_xlabel('time [s]'); ax.set_ylabel('mean |U| in pellet [m/s]')
    ax.set_xlim(0, 800); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    ax.set_title('gas velocity inside the pellet')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_velocity.png')); plt.close(fig)

    # ---------- summary table ----------
    print('T,t_peak[s],rate_peak[mg/s],produced_end[mg],mfinal,p2p_max,Upel_max')
    for T in sorted(logs):
        lg = logs[T]; s = series[T]
        m0 = RHOS * 0.6 * 7.065e-8
        i = int(np.nanargmax(lg['rate']))
        print('%d,%.1f,%.3f,%.3f,%.3f,%.2f,%.2e' % (
            T, lg['time'][i], lg['rate'][i]*1e6, (-lg['lost'][-1])*1e6,
            1.0+lg['lost'][-1]/m0, np.nanmax(s['p2p']), np.nanmax(s['Umean'])))

if __name__ == '__main__':
    main()
