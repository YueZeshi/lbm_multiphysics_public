"""DECISIVE mechanism test: remove the (1-w/2) trapezoidal force weight.

If nu_eff = tau/6 comes from the (1-w/2) trapezoidal weight on the force
(combined with explicit collision), then REPLACING (1-w/2) with 1.0 should
change nu_eff. Standard schemes:
  - Guo (with 1-w/2): known to give nu_eff = nu when the velocity shift is
    also applied. Here NO shift.
  - We test: force weight = (1-w/2) vs 1.0, in the exact 1D steady solver.
"""
import numpy as np

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])

def solve_steady(nr, nu, F, force_weight, nsteps=200000):
    tau = 3*nu + 0.5
    w_rate = 1.0/tau
    r = np.arange(nr) + 0.5
    f = np.zeros((nr, 9))
    for i in range(nr):
        f[i] = W.copy()
    for it in range(nsteps):
        rho = f.sum(1)
        u = np.zeros(nr)
        for i in range(nr):
            u[i] = (E[:,1]*f[i]).sum()/max(rho[i],1e-30)
        fs = np.zeros_like(f)
        for i in range(nr):
            wi = u[i]; w2=wi*wi
            for k in range(9):
                eF=E[k][1]*F; eu=E[k][1]*wi; uF=wi*F
                feq=W[k]*(1+3*eu+4.5*eu*eu-1.5*w2)
                S=force_weight*W[k]*(3*eF+9*eu*eF-3*uF)
                fs[i,k]=f[i,k]-w_rate*(f[i,k]-feq)+S
        fnew=np.zeros_like(f)
        for i in range(nr):
            for k in range(9):
                if E[k][0]==0: fnew[i,k]+=fs[i,k]
                else:
                    src=i-E[k][0]
                    if 0<=src<nr: fnew[i,k]+=fs[src,k]
                    elif src<0:
                        rk=next(kk for kk in range(9) if E[kk][0]==-E[k][0] and E[kk][1]==E[k][1])
                        fnew[i,rk]+=fs[i,k]
                    else:
                        rk=next(kk for kk in range(9) if E[kk][0]==-E[k][0] and E[kk][1]==-E[k][1])
                        fnew[i,rk]+=fs[nr-1,k]
        f=fnew
    rho=f.sum(1)
    u=np.zeros(nr)
    for i in range(nr):
        u[i]=(E[:,1]*f[i]).sum()/max(rho[i],1e-30)
    A=np.column_stack([np.ones(nr),-r**2])
    c,*_=np.linalg.lstsq(A,u,rcond=None)
    U_fit,B=c
    nu_eff=F/(4*B)
    return U_fit, nu_eff

print("=== Mechanism test: force weight (1-w/2) vs 1.0 ===")
print("(nu_eff should be tau/6 = 0.5nu+1/12 with the (1-w/2) weight)")
for nu in (0.1, 0.2, 0.4):
    for wgt_label, wgt in (("(1-w/2)", None), ("1.0", 1.0)):
        tau=3*nu+0.5; w_rate=1.0/tau
        fw = (1-0.5*w_rate) if wgt is None else wgt
        U, ne = solve_steady(40, nu, 2e-5, fw)
        tag = "weight=1-w/2" if wgt is None else "weight=1.0  "
        print(f"nu={nu}: {tag}: nu_eff={ne:.5f}  "
              f"(tau/6={0.5*nu+1/12:.5f}, nu={nu})")
