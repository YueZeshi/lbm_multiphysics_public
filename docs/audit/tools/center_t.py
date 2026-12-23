import os, sys
sys.path.insert(0, '/home/yzs/dev/an')
import ofstat

CASES = [(633,'T633'),(688,'T688'),(736,'UP'),(783,'T783'),(831,'T831'),(879,'T879')]
BASE = '/home/yzs/dev/benchmarks/v2606/'
OUT = '/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'

def times(case):
    ts = []
    for d in os.listdir(case):
        try:
            v = float(d)
        except ValueError:
            continue
        if os.path.isdir(os.path.join(case, d)):
            ts.append((v, d))
    ts.sort()
    return ts

for T, name in CASES:
    case = BASE + name
    g = ofstat.geometry(case)
    C = g['C']; nC = g['nC']; own = g['own']; nei = g['nei']
    eps0 = ofstat.scalar_list(ofstat.read_scalar(os.path.join(case, '0/porosityF0')), nC)
    pel = set(i for i in range(nC) if eps0[i] < 0.5)
    ic = min(pel, key=lambda i: C[i][0]**2 + C[i][2]**2)
    surf = set()
    for fi in range(len(nei)):
        o, n = own[fi], nei[fi]
        if (o in pel) != (n in pel):
            surf.add(o if o in pel else n)
    surf = sorted(surf)
    rows = []
    for t, d in times(case):
        Tg = ofstat.scalar_list(ofstat.read_scalar(os.path.join(case, d, 'T')), nC)
        Ts = ofstat.scalar_list(ofstat.read_scalar(os.path.join(case, d, 'Ts')), nC)
        tc = Tg[ic]; tsc = Ts[ic]
        ts_mean = sum(Tg[i] for i in surf)/len(surf)
        tss_mean = sum(Ts[i] for i in surf)/len(surf)
        tm = sum(Tg[i] for i in pel)/len(pel)
        rows.append((t, tc, tsc, tm, max(Tg[i] for i in pel), ts_mean, tss_mean))
    with open(OUT + 'center_T_' + name + '.csv', 'w', encoding='utf-8') as f:
        f.write('time,Tc,Tsc,Tmean,Tmax,Tsurf,TsurfS\n')
        for r in rows:
            f.write('%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n' % r)
    print('%d  nsurf=%d  Tc_end=%.1f Tsurf_end=%.1f  Tsurf_max=%.1f' % (T, len(surf), rows[-1][1], rows[-1][5], max(r[5] for r in rows)))