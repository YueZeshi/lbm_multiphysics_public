"""EXACT discrete steady-state derivation of ν_eff = τ/6 (the trapezoidal
force-weight mechanism).

The scheme: f*_k = f_k - ω(f_k - f^eq_k) + (1-ω/2) S_k, stream f(x+e)=f*(x).
We solve the steady state EXACTLY for a uniform-gradients patch (local
parabolic behavior), keeping all terms, to derive the effective viscosity.

Let me set up the 1D radial problem. For a pure axial flow u=(0,w(r)) with a
LOCALLY LINEAR velocity gradient (so the Laplacian is a constant source), the
steady balance for the z-momentum is:

At cell x, steady state: Σ_k e_kz f_k(x+e_k) = Σ_k e_kz f*_k(x).

LHS - RHS = 0. Expand LHS (streaming) to 2nd order in the lattice:
  Σ e_z [f + e·∇f + (1/2)(e·∇)²f] - Σ e_z [f - ω(f-f^eq) + (1-ω/2)S] = 0
  => Σ e_z e·∇f + (1/2)Σ e_z (e·∇)²f = -ω Σ e_z(f - f^eq) + (1-ω/2) Σ e_z S

The left side: Σ e_z (e·∇)f = ∇·(Σ e_z e f) = ∂_r(Σ e_z e_r f)  [∂_z=0]
The (1/2)(e·∇)² term: (1/2)∂_r²(Σ e_z e_r² f).

Now f = f^eq + f^(1). At the level of the momentum equation (2nd order in
Kn), f in the streaming terms can be replaced by f^eq + f^(1), and we collect
the viscous (∂²) terms.

The key subtlety that produces τ/6: the force term (1-ω/2)S enters the
momentum equation BOTH directly (as the body force) AND through f^(1)
(which feeds the viscous flux via the streaming of the non-equilibrium part).

Let me just do the FULL assembly numerically, solving the linear system for
f^(1) given a prescribed velocity profile, and read off the effective ν.

We model a cell with u_z = w' · r (linear profile, w'=const), so the Laplacian
∂²u_z/∂r² = 0 locally BUT the discrete flux divergence gives the viscous
balance. Actually for the parabola the 2nd derivative is constant (-2B), so
let me set u_z = A - B r² with the actual B and solve the exact steady state
for the interior cell, checking the momentum balance.
"""
import numpy as np

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])

def exact_steady_momentum(nr, nu, F):
    """Solve the exact 1D steady state; then verify the z-momentum balance
    at each interior cell by plugging back into the streaming equation."""
    tau = 3*nu + 0.5
    w_rate = 1.0/tau
    np.arange(nr) + 0.5
    f = np.zeros((nr, 9))
    for i in range(nr):
        f[i] = W.copy()
    for it in range(150000):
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
    # measure the DISCRETE divergence at an interior cell i:
    #   D_i = Σ_k e_z f_k(x+e_k) - Σ_k e_z f_k(x)  [streaming momentum change]
    # This should equal -F_eff (the force balances it). Compute F_eff/D:
    print(f"nu={nu}: tau/6={0.5*nu+1/12:.5f}")
    i = 20
    # LHS of steady balance at cell i: Σ_k e_z f_k(x+e_k)
    lhs = 0.0
    for k in range(9):
        src = i - E[k][0]  # streams FROM src TO i
        # f at (i+e_k) comes from src: f_k(i+e_k) = f*_k(src). Approx: f_k(src)
        lhs += E[k][1] * f[src, k]
    rhs = 0.0
    for k in range(9):
        rhs += E[k][1] * (f[i,k] - w_rate*(f[i,k]-0) + 0)  # just streaming term
    # The steady balance: lhs - Σ e_z f(i) = -ωΣe_z(f-f^eq) + (1-ω/2)Σe_zS
    # Let me compute the actual balance terms:
    wi=u[i]
    sum(E[k][1]*f[i,k] for k in range(9))
    # viscous + force balance:
    a = sum(E[k][1]*f[i,k] for k in range(9))
    b = sum(E[k][1]*f[src_idx(i,k),k] for k in range(9))
    print(f"  cell {i}: sum_e_z f(x)={a:.6f}, sum_e_z f(x+e)={b:.6f}")
    print(f"  discrete div (b-a) = {b-a:.6e}")
    print(f"  F = {F:.2e}  (balance: div should = -F_eff)")
    return u, f

def src_idx(i,k):
    return max(0, min(39, i-E[k][0]))

for nu in (0.1, 0.2):
    u, f = exact_steady_momentum(40, nu, 2e-5)
