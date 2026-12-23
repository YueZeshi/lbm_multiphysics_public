
import bisect
M0=4.451175e-05
LOST='/home/yzs/dev/an/out/'
REF='/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga/'
def new_mm0(case):
    ts=[];ms=[]
    for line in open(LOST+'lost_'+case+'.txt'):
        p=line.split()
        if len(p)!=2: continue
        ts.append(float(p[0])); ms.append(1.0+float(p[1])/M0)
    return list(zip(ts,ms))
def ref_mm0(T):
    out=[]
    for line in open(REF+'%dK/ofax/mass_yields.csv'%T):
        if line.startswith('#'): continue
        f=line.split(',')
        try: out.append((float(f[0]),float(f[5])))
        except: pass
    return out
def ip(rows,x):
    t=[r[0] for r in rows]
    if x<=t[0]: return rows[0][1]
    if x>=t[-1]: return rows[-1][1]
    i=bisect.bisect_left(t,x); w=(x-t[i-1])/(t[i]-t[i-1])
    return rows[i-1][1]*(1-w)+rows[i][1]*w
print('peak rate (from log, mg/s @ s) and peak p2p')
import csv
for T,nc in [(633,'T633'),(688,'T688'),(736,'up_736'),(783,'T783'),(831,'T831'),(879,'T879')]:
    L=list(csv.DictReader(open('/mnt/d/YZS/lbm_multiphysics/docs/audit/data/%s_log.csv'%nc)))
    r=max(L,key=lambda x:float(x['rate']))
    S=list(csv.DictReader(open('/mnt/d/YZS/lbm_multiphysics/docs/audit/data/%s_series.csv'%nc)))
    p=max(S,key=lambda x:float(x['p2p']))
    u=max(S,key=lambda x:float(x['Umean']))
    print('%d  rate=%.3f@%.0f  p2p=%.1f@%.0f  Upel=%.2e@%.0f' % (
        T, float(r['rate'])*1e6, float(r['time']), float(p['p2p']), float(p['time']),
        float(u['Umean']), float(u['time'])))
