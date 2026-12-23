
import bisect
m0=4.451175e-05
D='/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'
cols=None; rows=[]
for line in open(D+'massdrop_park.dat'):
    if line.startswith('#'):
        if 'time' in line: cols=[float(c) for c in line[1:].split() if c!='time']
        continue
    p=line.split()
    if p: rows.append([float(x) for x in p])
cases=[(633,'T633',633),(688,'T688',683),(736,'up_736',736),(783,'T783',783),(831,'T831',831),(879,'T879',879)]
for T,name,ecol in cases:
    j=cols.index(ecol); ts=[];ms=[]
    for line in open('/home/yzs/dev/an/out/lost_'+('UP' if name=='up_736' else name)+'.txt'):
        p=line.split()
        if len(p)!=2: continue
        ts.append(float(p[0])); ms.append(1.0+float(p[1])/m0)
    worst=None; endv=None
    for r in rows:
        if r[0]>ts[-1] or len(r)<2+j: break
        k=bisect.bisect_left(ts,r[0])
        f=(r[0]-ts[k-1])/(ts[k]-ts[k-1]); mv=ms[k-1]+f*(ms[k]-ms[k-1])
        d=mv-r[1+j]
        if worst is None or abs(d)>abs(worst[0]): worst=(d,r[0])
        endv=(r[0],mv,r[1+j])
    print('%d: worst %+.3f @%.0f  end t=%.0f model %.3f exp %.3f' % (T,worst[0],worst[1],endv[0],endv[1],endv[2]))
