
import bisect
REF='/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga/'
NEW='/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'
LOST='/home/yzs/dev/an/out/'
M0=4.451175e-05
cases=[(633,'633K','T633',633),(688,'688K','T688',683),(736,'736K','UP',736),
       (783,'783K','T783',783),(831,'831K','T831',831),(879,'879K','T879',879)]

def rd(p):
    out=[]
    for line in open(p):
        if line.startswith('#'): continue
        out.append(line.split(','))
    return out

def ref_mm0(T):
    r=rd(REF+'%dK/'%T+'ofax/mass_yields.csv'); return [(float(x[0]),float(x[5])) for x in r if len(x)>5]

def ref_exp(T):
    import os,glob
    p=glob.glob(REF+'%dK/experiment/massdrop_*.csv'%T)
    if not p: return []
    out=[]
    for line in open(p[0]):
        if line.startswith('#'): continue
        f=line.split(',')
        try: out.append((float(f[0]),float(f[1])))
        except: pass
    return out

def new_mm0(case):
    ts=[];ms=[]
    for line in open(LOST+'lost_'+case+'.txt'):
        p=line.split()
        if len(p)!=2: continue
        ts.append(float(p[0])); ms.append(1.0+float(p[1])/M0)
    return list(zip(ts,ms))

def ip(rows,x):
    t=[r[0] for r in rows]
    if x<=t[0]: return rows[0][1]
    if x>=t[-1]: return rows[-1][1]
    i=bisect.bisect_left(t,x); w=(x-t[i-1])/(t[i]-t[i-1])
    return rows[i-1][1]*(1-w)+rows[i][1]*w

print('| T | 共同窗口 s | WRONG RMSE | CORRECT RMSE | 更好者 |')
print('|---|---|---|---|---|')
for T,rk,nc,et in cases:
    r=ref_mm0(T); e=ref_exp(T); n=new_mm0(nc)
    hi=min(r[-1][0], n[-1][0], e[-1][0] if e else 1e9)
    grid=[k for k in range(20,int(hi)+1,20)]
    se_w=se_c=0.0; m=0
    for k in grid:
        if not e: break
        ev=ip(e,k); se_w+=(ip(r,k)-ev)**2; se_c+=(ip(n,k)-ev)**2; m+=1
    if m==0: print('| %d | - | - | - | 无实验列 |'%T); continue
    rw=(se_w/m)**0.5; rc=(se_c/m)**0.5
    print('| %d | 20-%d (n=%d) | %.4f | %.4f | %s |'%(T,int(hi),m,rw,rc,'CORRECT' if rc<rw else 'WRONG'))

print()
print('| T | exp 末值 | WRONG @同窗口末 | CORRECT @同窗口末 |')
print('|---|---|---|---|')
for T,rk,nc,et in cases:
    r=ref_mm0(T); e=ref_exp(T); n=new_mm0(nc)
    if not e: continue
    hi=min(r[-1][0], n[-1][0], e[-1][0])
    print('| %d | %.3f | %.3f | %.3f |'%(T, ip(e,hi), ip(r,hi), ip(n,hi)))
