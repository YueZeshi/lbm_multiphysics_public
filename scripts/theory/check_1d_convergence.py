"""Verify convergence of the 1D steady solver: is nu_eff = tau/6 exact at true
steady state? Track U_max over iterations for nu=0.4 and 0.8."""
import numpy as np

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])

def solve_steady_track(nr, nu, F, maxsteps):
    tau = 3*nu + 0.5
    w_rate = 1.0/tau
    r = np.arange(nr) + 0.5
    f = np.zeros((nr, 9))
    for i in range(nr):
        f[i] = W.copy()
    history = []
    for it in range(maxsteps):
        rho = f.sum(1)
        u = np.zeros(nr)
        for i in range(nr):
            u[i] = (E[:,1]*f[i]).sum()/max(rho[i],1e-30)
        fs = np.zeros_like(f)
        for i in range(nr):
            wi = u[i]; w2 = wi*wi
            for k in range(9):
                eF = E[k][1]*F; eu = E[k][1]*wi; uF = wi*F
                feq = W[k]*(1 + 3*eu + 4.5*eu*eu - 1.5*w2)
                S = (1-0.5*w_rate)*W[k]*(3*eF + 9*eu*eF - 3*uF)
                fs[i,k] = f[i,k] - w_rate*(f[i,k]-feq) + S
        fnew = np.zeros_like(f)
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
        if it % 20000 == 0 and it > 0:
            rho=f.sum(1)
            u=np.zeros(nr)
            for i in range(nr):
                u[i]=(E[:,1]*f[i]).sum()/max(rho[i],1e-30)
            A=np.column_stack([np.ones(nr),-r**2])
            c,*_=np.linalg.lstsq(A,u,rcond=None)
            U_fit,B=c
            nu_eff=F/(4*B)
            history.append((it, U_fit, nu_eff))
    return history

print("=== Convergence of nu_eff for nu=0.4 and 0.8 (1D exact solver) ===")
for nu in (0.4, 0.8):
    print(f"\nnu={nu} (tau/6 = {0.5*nu+1/12:.5f}):")
    hist = solve_steady_track(40, nu, 2e-5, 200000)
    for it, U, ne in hist:
        print(f"  it={it:>7}: U_max={U:.6f}, nu_eff={ne:.5f}")
