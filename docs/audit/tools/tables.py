
import bisect
m0=4.451175e-05
D='/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'
exp=D+'massdrop_park.dat'
cols=None; rows=[]
for line in open(exp):
    if line.startswith('#'):
        if 'time' in line: cols=[float(c) for c in line[1:].split() if c!='time']
        continue
    p=line.split()
    if p: rows.append([float(x) for x in p])
cases=[(633,'T633','T633',633),(688,'T688','T688',683),(736,'up_736','UP',736),(783,'T783','T783',783),(831,'T831','T831',831),(879,'T879','T879',879)]
print('| 炉温 K | 产气 mg | 速率峰 mg/s @s | m/m0 | 实验 m/m0 | RMSE | p2p max Pa @s | Upel 均值峰 m/s @s | Upel max m/s @s | Tpel max K @s | mout@200 kg/s | mout@800 kg/s |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for T,name,lname,ecol in cases:
    S=[]
    for i,line in enumerate(open(D+name+'_series.csv')):
        p=line.strip().split(',')
        if i==0: hdr=p; continue
        S.append([float(x) if x not in ('nan','') else float('nan') for x in p])
    idx={k:i for i,k in enumerate(hdr)}
    L=[]
    for i,line in enumerate(open(D+name+'_log.csv')):
        p=line.strip().split(',')
        if i==0: continue
        L.append([float(x) for x in p])
    prod=L[-1][1]*1e6
    rmax=max(L,key=lambda r:r[3]); rmax=(rmax[3]*1e6,rmax[0])
    p2=max(S,key=lambda r:r[idx['p2p']]); p2=(p2[idx['p2p']],p2[0])
    um=max(S,key=lambda r:r[idx['Umean']]); um=(um[idx['Umean']],um[0])
    ux=max(S,key=lambda r:r[idx['Umax']]); ux=(ux[idx['Umax']],ux[0])
    tp=max(S,key=lambda r:r[idx['TmaxPel']]); tp=(tp[idx['TmaxPel']],tp[0])
    def getcol(t,key):
        best=min(S,key=lambda r:abs(r[0]-t)); return best[idx[key]]
    mo200=getcol(200,'mout'); mo800=getcol(800,'mout')
    # rmse
    j=cols.index(ecol); ts=[];ms=[]
    for line in open('/home/yzs/dev/an/out/lost_'+lname+'.txt'):
        p=line.split()
        if len(p)!=2: continue
        ts.append(float(p[0])); ms.append(1.0+float(p[1])/m0)
    e=[];endm=None
    for r in rows:
        if r[0]>ts[-1] or len(r)<2+j: break
        k=bisect.bisect_left(ts,r[0])
        if k==0: mv=ms[0]
        elif k>=len(ts): mv=ms[-1]
        else:
            f=(r[0]-ts[k-1])/(ts[k]-ts[k-1]); mv=ms[k-1]+f*(ms[k]-ms[k-1])
        e.append((mv-r[1+j])**2); endm=r[1+j]
    rmse=(sum(e)/len(e))**0.5
    print('| %d | %.2f | %.3f @%.1f | %.3f | %.3f | %.3f | %.1f @%.0f | %.2e @%.0f | %.2e @%.0f | %.1f @%.0f | %.4e | %.4e |'
          % (T,prod,rmax[0],rmax[1],ms[-1],endm,rmse,p2[0],p2[1],um[0],um[1],ux[0],ux[1],tp[0],tp[1],mo200,mo800))
