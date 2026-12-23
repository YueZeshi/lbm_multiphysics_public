#!/usr/bin/env python3
"""Consolidate OF (v2606 upstream) + Park experiment into ONE tidy dataset.

Output tree (under data/reference/park_macro_tga_of_v2606/):
    README.md
    manifest.json
    of_ax_level<K>.csv        one row per output time: gas/solid centre+surface T,
                              mass yields, mass flow, pressure
    exp_level<K>.csv          experiment: mass drop + centre/surface T, merged on time
    summary.csv               one row per level: peaks, endpoints, RMSE vs exp

Sources (all already in the repo, no new downloads):
    OF   : docs/audit/data/{center_T_*, *_series.csv, *_log.csv}
           + data/reference/park_macro_tga/<K>K/ofax/mass_yields.csv
    EXP  : data/reference/park_macro_tga/<K>K/experiment/*.csv
           + data/reference/park_macro_tga/fig3/park_fig3_T<K>_{center,surface}.csv
           + data/reference/park_macro_tga/massdrop_errors.txt (labels swapped; corrected here)
"""
import json
from pathlib import Path

REPO   = Path('D:/YZS/lbm_multiphysics')
REF    = REPO/'data/reference/park_macro_tga'
AUD    = REPO/'docs/audit/data'
OUT    = REPO/'data/reference/park_macro_tga_of_v2606'
LEVELS = [633, 688, 736, 783, 831, 879]
CASE   = {633:'T633', 688:'T688', 736:'up_736', 783:'T783', 831:'T831', 879:'T879'}
EXPCOL = {633:633, 688:683, 736:736, 783:783, 831:831, 879:879}   # 688 case <-> 683 exp column

def kv(path):
    """CSV whose header is either a '# ...' comment line or a plain first line."""
    rows=[]; hdr=None
    for line in open(path, encoding='utf-8'):
        if not line.strip():
            continue
        if line.startswith('#'):
            if hdr is None and 'time' in line:
                txt=line.lstrip('#').split('(')[0]
                hdr=[h.strip() for h in txt.split(',') if h.strip()]
            continue
        if hdr is None:
            # plain header line (center_T_*.csv / *_series.csv / *_log.csv)
            hdr=[h.strip() for h in line.split(',')]
            continue
        rows.append(dict(zip(hdr,[x.strip() for x in line.split(',')])))
    return rows

def plain(path):
    t=[];v=[]
    for line in open(path, encoding='utf-8'):
        if line.startswith('#') or not line.strip(): continue
        p=line.split(',')
        if len(p)<2: continue
        try: t.append(float(p[0])); v.append(float(p[1]))
        except ValueError: pass
    return t,v

def interp(xs, ys, x):
    if x<=xs[0]: return ys[0]
    if x>=xs[-1]: return ys[-1]
    lo,hi=0,len(xs)-1
    while hi-lo>1:
        m=(lo+hi)//2
        if xs[m]<=x: lo=m
        else: hi=m
    w=(x-xs[lo])/(xs[hi]-xs[lo])
    return ys[lo]*(1-w)+ys[hi]*w

def massdrop_errors():
    """massdrop_errors.txt has SWAPPED headers: '879K' column is really 683 K,
    the '#688K' column is really 879 K. Verified against massdrop_park.dat."""
    P=REF/'massdrop_errors.txt'
    a=[];b=[]
    for line in open(P, encoding='utf-8'):
        if line.startswith('#'): continue
        f=line.split('\t')
        try: a.append((int(f[0]), float(f[1].split()[0]), float(f[1].split()[1])))
        except Exception: pass
        try: b.append((int(f[2]), float(f[3].split()[0]), float(f[3].split()[1])))
        except Exception: pass
    return {683:a, 879:b}

def build_of(K):
    case=CASE[K]
    # center_T files are named by run tag (UP for the 736 K case), not by case name
    ctag={'T633':'T633','T688':'T688','up_736':'UP','T783':'T783','T831':'T831','T879':'T879'}[case]
    cent=kv(AUD/('center_T_%s.csv'%ctag))
    ser =kv(AUD/('%s_series.csv'%case))
    log =kv(AUD/('%s_log.csv'%case))
    yld =kv(REF/('%dK'%K)/'ofax'/'mass_yields.csv')

    times=[float(r['time']) for r in cent]
    ls=[float(r['time']) for r in log]; lprod=[float(r['produced']) for r in log]
    lrate=[float(r['rate']) for r in log]
    ss=[float(r['time']) for r in ser]
    sp2p=[float(r['p2p']) for r in ser]; sU=[float(r['Umean']) for r in ser]
    sUx=[float(r['Umax']) for r in ser]
    yt=[float(r['time_s']) for r in yld]
    yw=[float(r['m_wood_m0']) for r in yld]
    yc1=[float(r['m_char1_m0']) for r in yld]
    ych=[float(r['m_char_m0']) for r in yld]
    ytot=[float(r['m_total_m0']) for r in yld]

    hdr=['time_s','T_gas_center_K','T_solid_center_K','T_gas_surface_K','T_solid_surface_K',
         'T_gas_mean_K','T_gas_max_K',
         'm_total_m0','m_wood_m0','m_char1_m0','m_char_m0',
         'gas_produced_kg','gas_rate_kg_s','p2p_Pa','U_pellet_mean_m_s','U_pellet_max_m_s']
    lines=[','.join(hdr)]
    for r in cent:
        t=float(r['time'])
        lines.append('%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f,%.5f,%.6e,%.6e,%.4f,%.6e,%.6e' % (
            t, float(r['Tc']), float(r['Tsc']), float(r['Tsurf']), float(r['TsurfS']),
            float(r['Tmean']), float(r['Tmax']),
            interp(yt,ytot,t), interp(yt,yw,t), interp(yt,yc1,t), interp(yt,ych,t),
            interp(ls,lprod,t), interp(ls,lrate,t),
            interp(ss,sp2p,t), interp(ss,sU,t), interp(ss,sUx,t)))
    return '\n'.join(lines)+'\n', cent, ser, log

def build_exp(K):
    """merge experiment mass drop + centre/surface T (fig3) + uncertainty where present"""
    ec=EXPCOL[K]
    md=REF/('%dK'%K)/'experiment'/('massdrop_%dK_column.csv'%K)
    te,me=[],[]
    if md.exists():
        for line in open(md, encoding='utf-8'):
            if line.startswith('#') or not line.strip(): continue
            p=line.split(',')
            try: te.append(float(p[0])); me.append(float(p[1]))
            except ValueError: pass
    f3c=REF/'fig3'/('park_fig3_T%d_center.csv'%K)
    f3s=REF/'fig3'/('park_fig3_T%d_surface.csv'%K)
    tc,vc = plain(f3c) if f3c.exists() else ([],[])
    ts,vs = plain(f3s) if f3s.exists() else ([],[])
    errs=massdrop_errors().get(ec,[])
    hdr=['time_s','m_over_m0','m_over_m0_err','T_center_K','T_surface_K','T_source']
    # union grid so the digitised temperature peak is not lost on the 40 s mass grid
    grid=set(round(x,1) for x in te)
    if tc: grid |= set(round(x,1) for x in tc)
    if ts: grid |= set(round(x,1) for x in ts)
    grid=sorted(grid)
    lines=[','.join(hdr)]
    for t in grid:
        m = interp(te,me,t) if te else float('nan')
        e = float('nan')
        if errs:
            et=[p[0] for p in errs]
            if et[0]<=t<=et[-1]:
                e = interp(et,[p[2] for p in errs],t)
        c = interp(tc,vc,t) if tc and tc[0]<=t<=tc[-1] else float('nan')
        s = interp(ts,vs,t) if ts and ts[0]<=ts[-1] else float('nan')
        src = 'fig3' if (tc and tc[0]<=t<=tc[-1]) else ''
        lines.append('%.1f,%s,%s,%s,%s,%s' % (t,
            ('%.4f'%m) if te and te[0]<=t<=te[-1] else '',
            ('%.4f'%e) if e==e else '',
            ('%.2f'%c) if c==c else '', ('%.2f'%s) if s==s else '', src))
    return '\n'.join(lines)+'\n'

def rmse_model_vs_exp(K, cent):
    md=REF/('%dK'%K)/'experiment'/('massdrop_%dK_column.csv'%K)
    if not md.exists(): return None
    te,me=[],[]
    for line in open(md, encoding='utf-8'):
        if line.startswith('#') or not line.strip(): continue
        p=line.split(',')
        try: te.append(float(p[0])); me.append(float(p[1]))
        except ValueError: pass
    tm=[float(r['time']) for r in cent]
    y=REF/('%dK'%K)/'ofax'/'mass_yields.csv'
    d=kv(y); ty=[float(r['time_s']) for r in d]; my=[float(r['m_total_m0']) for r in d]
    hi=min(te[-1], tm[-1])
    grid=[k for k in range(20,int(hi)+1,20)]
    s=0.0
    for k in grid:
        s+=(interp(ty,my,k)-interp(te,me,k))**2
    return (s/len(grid))**0.5

def exp_peaks(K):
    """experiment centre/surface peak and time, from the merged exp csv"""
    p=OUT/('exp_level%d.csv'%K)
    if not p.exists(): return None,None,None,None
    rows=kv(p)
    cs=[r for r in rows if r.get('T_center_K')]
    ss=[r for r in rows if r.get('T_surface_K')]
    pc = max(cs, key=lambda r: float(r['T_center_K'])) if cs else None
    ps = max(ss, key=lambda r: float(r['T_surface_K'])) if ss else None
    a = (float(pc['T_center_K']), float(pc['time_s'])) if pc else (None, None)
    b = (float(ps['T_surface_K']), float(ps['time_s'])) if ps else (None, None)
    return a, b

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ=['level_K,T_center_peak_model_K,t_peak_model_s,T_center_peak_exp_K,t_peak_exp_s,'
          'T_surface_peak_exp_K,t_peak_surface_exp_s,delta_peak_K,m_final,rmse_mass_vs_exp,n_rows']
    for K in LEVELS:
        body, cent, ser, log = build_of(K)
        (OUT/('of_ax_level%d.csv'%K)).write_text(body, encoding='utf-8')
        (OUT/('exp_level%d.csv'%K)).write_text(build_exp(K), encoding='utf-8')
        # peaks
        pk=max(cent, key=lambda r: float(r['Tsc']))
        rm=rmse_model_vs_exp(K, cent)
        rowsf=len(body.strip().split('\n'))-1
        (ec,et),(esc,est)=exp_peaks(K)
        delta=(float(pk['Tsc'])-ec) if ec is not None else None
        summ.append('%d,%.2f,%.1f,%s,%s,%s,%s,%s,%.4f,%s,%d' % (
            K, float(pk['Tsc']), float(pk['time']),
            ('%.2f'%ec) if ec is not None else '', ('%.1f'%et) if et is not None else '',
            ('%.2f'%esc) if esc is not None else '', ('%.1f'%est) if est is not None else '',
            ('%.2f'%delta) if delta is not None else '',
            float(kv(REF/('%dK'%K)/'ofax'/'mass_yields.csv')[-1]['m_total_m0']),
            ('%.4f'%rm) if rm is not None else '', rowsf))
    (OUT/'summary.csv').write_text('\n'.join(summ)+'\n', encoding='utf-8')
    print('wrote', len(list(OUT.glob('*.csv'))), 'csv files')
    for f in sorted(OUT.glob('summary.csv')):
        print(f.read_text(encoding='utf-8'))

if __name__ == '__main__':
    main()
