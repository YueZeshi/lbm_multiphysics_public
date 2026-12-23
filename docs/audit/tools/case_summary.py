#!/usr/bin/env python3
"""Merge collected CSVs into one summary row per case (temperature sweep)."""
import sys, os, csv, bisect

RHOS = 1050.0
M0 = RHOS * 0.6 * 7.065e-8   # kg, same mesh in every case
DATA = '/mnt/d/YZS/lbm_multiphysics/docs/audit/data'

def load(p):
    rows = []
    with open(p, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(x for x in f if not x.startswith('#')):
            t = r.get('time')
            if t in (None, ''): continue
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = float('nan')
            rows.append(d)
    return rows

def col(rows, k):
    return [r.get(k, float('nan')) for r in rows]

def argmax(v):
    best = None
    for i, x in enumerate(v):
        if x != x: continue
        if best is None or x > v[best]: best = i
    return best if best is not None else 0

def cum(t, f):
    """trapezoid integral of f over t, returns running list same length."""
    s = [0.0]
    for i in range(1, len(t)):
        s.append(s[-1] + 0.5*(f[i]+f[i-1])*(t[i]-t[i-1]))
    return s

def at(t, s, x):
    if x <= t[0]: return s[0]
    if x >= t[-1]: return s[-1]
    i = bisect.bisect_left(t, x)
    w = (x-t[i-1])/(t[i]-t[i-1])
    return s[i-1]*(1-w) + s[i]*w

def exp_col(path, T):
    cols, rows = None, []
    for line in open(path, encoding='utf-8'):
        if line.startswith('#'):
            if 'time' in line: cols = [c for c in line[1:].split() if c != 'time']
            continue
        p = line.split()
        if p: rows.append([float(x) for x in p])
    j = cols.index(str({688: 683}.get(int(T), int(T))))
    return [(r[0], r[1+j]) for r in rows if len(r) > 1+j]

def main(name, T, expfile):
    S = load(os.path.join(DATA, name + '_series.csv'))
    L = load(os.path.join(DATA, name + '_log.csv'))
    P = load(os.path.join(DATA, name + '_src.csv'))
    tS, tL, tP = col(S, 'time'), col(L, 'time'), col(P, 'time')
    netf = [a-b for a, b in zip(col(S, 'mout'), col(S, 'minn'))]
    cumout = cum(tS, netf)
    ci_all = cum(tP, col(P, 'inj_all'))
    ci_eps = cum(tP, col(P, 'inj_eps'))
    tf = tL[-1]
    dM = at(tS, col(S, 'Mtot'), tf) - at(tS, col(S, 'Mtot'), 0.0)
    injall, injeps = at(tP, ci_all, tf), at(tP, ci_eps, tf)
    out = at(tS, cumout, tf)
    resid = injeps - out - dM
    lost = col(L, 'lost')
    mfin = 1.0 + lost[-1]/M0
    rate = col(L, 'rate')
    i_rate = argmax(rate); i_p = argmax(col(S, 'p2p')); i_u = argmax(col(S, 'Umean'))
    sse = 0.0; n = 0; worst = 0.0; tworst = 0.0
    for te, me in (exp_col(expfile, T) if os.path.exists(expfile) else []):
        if te <= 0 or te > tf: continue
        m = 1.0 + at(tL, lost, te)/M0
        sse += (m-me)**2; n += 1
        if abs(m-me) > abs(worst): worst = m-me; tworst = te
    print('%s,%s,%.1f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.2e,%.1f,%.3f,%.3f,%.3f,%.4f,%.4f,%.1f,%.3f,%.1f,%+.3f' % (
        T, name, tf, col(L,'produced')[-1]*1e6, mfin,
        rate[i_rate]*1e6, tL[i_rate], col(S,'p2p')[i_p], tS[i_p],
        col(S,'Umean')[i_u]*1e3, tS[i_u],
        injall*1e6, injeps*1e6, out*1e6, dM*1e6, resid*1e6,
        resid/injeps*100 if injeps else 0.0,
        (sse/n)**0.5 if n else float('nan'), tworst, worst))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
