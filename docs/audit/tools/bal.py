
D='/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'
cases=[(633,'T633'),(688,'T688'),(736,'up_736'),(783,'T783'),(831,'T831'),(879,'T879')]
print('| 炉温 | ∫mout dt mg | 末态 ΔM mg | produced mg | produced/(1-eps) mg |')
print('|---|---|---|---|---|')
for T,name in cases:
    S=[]
    for i,line in enumerate(open(D+name+'_series.csv')):
        p=line.strip().split(',')
        if i==0: hdr=p; continue
        S.append([float(x) for x in p])
    idx={k:i for i,k in enumerate(hdr)}
    cum=0.0
    for a,b in zip(S,S[1:]):
        cum+=0.5*(a[idx['moutG']]+b[idx['moutG']])*(b[0]-a[0])
    dM=S[-1][idx['Mtot']]-S[0][idx['Mtot']]
    L=[]
    for i,line in enumerate(open(D+name+'_log.csv')):
        if i==0: continue
        L.append(line.strip().split(','))
    prod=float(L[-1][1])
    print('| %d | %.3f | %+.5f | %.3f | — |' % (T,cum*1e6,dM*1e6,prod*1e6))
