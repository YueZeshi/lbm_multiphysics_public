"""Numerically verify EVERY intermediate step of the exact derivation against
the 1D steady solver — proving the derivation is exact, not just asymptotically.

Derivation claims (nu=0.2, nr=40, F=2e-5):
  (a) Π_zr = Σ e_z e_r f = -c_s² τ w'  (the momentum flux)
  (b) (1/2)∂_r²(Σ e_z e_r² f^eq) = (1/6) w''  (the 2nd-order term)
  (c) the balance: ∂_r Π_zr + (1/2)∂_r²(...) = (1-w/2) F_z
  (d) hence B = (1-w/2)F/(2(c_s²τ - 1/6)) and nu_eff = tau/6.
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])

def solve_steady(nr, nu, F, nsteps=200000):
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
                S=(1-0.5*w_rate)*W[k]*(3*eF+9*eu*eF-3*uF)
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
    Pizr=np.zeros(nr)      # Π_zr
    e2_mom=np.zeros(nr)    # Σ e_z e_r² f
    for i in range(nr):
        u[i]=(E[:,1]*f[i]).sum()/max(rho[i],1e-30)
        Pizr[i]=(E[:,0]*E[:,1]*f[i]).sum()
        e2_mom[i]=(E[:,0]*E[:,0]*E[:,1]*f[i]).sum()
    return r, u, Pizr, e2_mom, rho, tau, w_rate

nu, F = 0.2, 2e-5
r, u, Pizr, e2, rho, tau, w = solve_steady(40, nu, F)
CS2 = 1.0/3.0
i = 20  # interior
# (a) check Π_zr = -c_s² τ w' at cell i (central diff w')
wp = np.gradient(u, r)
pred_a = -CS2*tau*wp[i]
print(f"(a) Π_zr at cell {i}: actual={Pizr[i]:.6e}, pred -c_s²τw'={pred_a:.6e}, "
      f"ratio={Pizr[i]/pred_a:.4f}")
# (b) check (1/2)∂_r²(Σ e_z e_r² f^eq): compute Σ e_z e_r² f^eq = w/3
wpp = np.gradient(wp, r)
pred_b = 0.5*np.gradient(np.gradient(e2, r), r)[i]
pred_b_eq = (1/6)*wpp[i]
print(f"(b) (1/2)∂_r²(Σ e_z e_r² f): actual={pred_b:.6e}, pred (1/6)w''={pred_b_eq:.6e}")
# (c) check the balance at cell i: ∂_r Π_zr + (1/2)∂_r²(...) = (1-w/2)F
drPizr = np.gradient(Pizr, r)[i]
lhs = drPizr + pred_b
rhs = (1-0.5*w)*F
print(f"(c) LHS balance={lhs:.6e}, RHS (1-w/2)F={rhs:.6e}, ratio={lhs/rhs:.4f}")
# (d) B from the balance vs fitted B
B_theory = (1-0.5*w)*F/(2*(CS2*tau - 1/6))
A = np.column_stack([np.ones(40), -r**2])
c,*_ = np.linalg.lstsq(A, u, rcond=None)
U_fit, B_fit = c
print(f"(d) B_theory={B_theory:.6e}, B_fit={B_fit:.6e}, ratio={B_theory/B_fit:.4f}")
nu_eff = F/(4*B_fit)
print(f"    nu_eff={nu_eff:.5f}, tau/6={tau/6:.5f}, match={nu_eff/(tau/6):.4f}")
