"""EXACT analytical derivation of ν_eff = τ/6 from the discrete forced scheme.

We solve the exact steady-state balance f(x+e) = f*(x) for the parabolic
Poiseuille profile, keeping ALL terms, to derive the effective viscosity.

Setup (1D radial, uniform in z): u = (0, w(r)), F = (0, F_z).
The discrete scheme (per direction k, lattice units dt=dx=1):
  f*_k(x) = f_k(x) - ω(f_k(x) - f^eq_k(x)) + (1-ω/2) S_k(x)
  stream: f_k(x+e_k) = f*_k(x)

Steady state: f_k(x+e_k) = f_k(x) - ω(f_k-f^eq) + (1-ω/2)S_k

KEY: take the z-momentum. Sum over k of e_kz * [steady balance]:
  Σ e_z f(x+e) = Σ e_z f(x) - ω Σ e_z(f-f^eq) + (1-ω/2) Σ e_z S

The LHS Σ e_z f(x+e) - Σ e_z f(x) = the discrete divergence of momentum flux.
Expanding e·∇ to 2nd order:
  Σ e_z f(x+e) = Σ e_z [f + e·∇f + (1/2)(e·∇)²f + ...]
  = ρu_z + ∇·(Σ e_z e f) + (1/2)∇∇:(Σ e_z ee f) + ...

Define momentum flux Π_z = Σ e_z e f (vector), and its first moment.
At steady state (∂_t=0), the z-momentum balance to 2nd order:
  ∇·Π_z + (1/2)∇∇:(Σ e_z e e f) = (1-ω/2)F_z   [from the force, RHS]

Now f = f^eq + f^(1) (f^(2) is O(ε²), higher order).
- Π_z^eq = Σ e_z e f^eq = ρ u u_z + p δ_z (inviscid, no contribution to the
  diffusive balance for the parabolic profile where the inviscid part cancels)
- Π_z^(1) = Σ e_z e f^(1)  (viscous stress)
- The (1/2)∇∇:(Σ e_z e e f) term: at O(ε²) it's (1/2)∇∇:(Σ e_z ee f^eq).

f^(1) = -(1/ω)(∂_t f^eq + e·∇f^eq) + (1/ω)(1-ω/2)S
For steady Poiseuille, ∂_t f^eq = 0, and ∂_z f^eq = 0 (uniform in z):
  e·∇f^eq = e_r ∂_r f^eq
  f^(1) = -(1/ω) e_r ∂_r f^eq + (1/ω)(1-ω/2) S

Now Π_z^(1) = Σ e_z e f^(1) = -(1/ω) Σ e_z e e_r ∂_r f^eq + (1/ω)(1-ω/2) Σ e_z e S

Component rz (radial index r, axial z): (Π_z)_r = Σ e_z e_r f^(1)
  = -(1/ω) <e_z e_r e_r> ∂_r f^eq  [with ∂_r f^eq = w_k(...)·w']
But <e_z e_r e_r> = <e_z e_r²> = 0 (odd in z, D2Q9). So this term VANISHES.

The full 2nd-order viscous stress comes from the (1/2)(e·∇)² term. Let me
include it: the ε² momentum equation is
  ∂_t1(ρu) + (1-ω/2)∇·(Σ ee f^(1)) + (1/2)∇·(Σ ee (e·∇)f^eq)·(1/ω?) ...

Let me be very careful and do the COMPLETE 2nd-order CE numerically with all
terms. We'll compute:
  A = Σ e_z e_r e_r e_r * w_k   (for the (e·∇)²f^eq term, r-derivative)
  B = Σ e_z e_r e_r * w_k * 3e_z   (for e·∇f^eq in f^(1))
etc., and assemble the effective viscosity.
"""
import numpy as np

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])

def lsum(p):
    s=0.0
    for k in range(9):
        s += W[k]*E[k][0]**p[0]*E[k][1]**p[1]
    return s

print("Moments needed for the 2nd-order CE:")
print("  <e_z e_r^3>  =", lsum([3,1]))    # from (e·∇)²f^eq, r-deriv²
print("  <e_z^2 e_r^2> =", lsum([2,2]))   # 1/9
print("  <e_z^3 e_r>  =", lsum([1,3]))    # odd -> 0
print()

# === FULL 2nd-order CE for the axial momentum ===
# The 2nd-order equation (multiply ε² balance by e_z, sum):
#   ∂_t1(ρu_z) + ∂_t0(Σ e_z f^(1)) + ∇·(Σ e_z e f^(1)) + (1/2)∂_t0²(Σe_z f^eq)
#     + ∂_t0∇·(Σ e_z e f^eq) + (1/2)∇∇:(Σ e_z e e f^eq) = 0   [+ force at this order?]
# Actually the standard derivation (Krüger §5.3.2 / Guo 2002) gives:
#   the momentum eq: ∂_t(ρu) + ∇·(ρuu) = -∇p + ∇·σ + F
#   with σ = -Σ ee f^(1) and ν = c_s²(τ-1/2).
# The -1/2 comes from the (1/2)(e·∇)²f^eq term.

# Let me numerically assemble it for the steady case. For Poiseuille with
# u=(0,w(r)), the viscous term in the axial (z) momentum is ∂_r σ_zr where
# σ_zr = Σ e_z e_r f^(1) (radial flux of z-momentum).

# f^(1) = -(1/ω)(∂_t f^eq + e·∇f^eq) + (1/ω)(1-ω/2)S
# The σ_zr (viscous) from the e·∇f^eq part:
#   σ_zr^(visc) = Σ e_z e_r [-(1/ω)e·∇f^eq]
#   e·∇f^eq = e_r ∂_r f^eq  (∂_z=0)
#   ∂_r f^eq = [w_k(3 e_z + 9 e_z² w - 3 w)] w'
#   σ_zr^(visc) = -(1/ω) Σ e_z e_r e_r w_k(3e_z + 9e_z²w - 3w) w'
#     = -(1/ω)[3<e_z²e_r²> + 9w<e_z³e_r²> - 3w<e_z e_r²>] w'
#     = -(1/ω)[3(1/9) + 0 - 0] w' = -(1/ω)(1/3) w'
#   So σ_zr^(visc) = -(1/(3ω)) w'. This is the STRESS.
#   The viscous force: ∂_r σ_zr = -(1/(3ω)) w'' = -(c_s²/ω) w''  (c_s²=1/3)
#   = -c_s² τ w''. So this gives ν_cont = c_s²τ (CONTINUOUS, no -1/2).

# The -1/2 correction comes from the (1/2)(e·∇)²f^eq term at ε². Let me add it:
#   (1/2)∇∇:(Σ e_z e e f^eq) = (1/2) ∂_r² (Σ e_z e_r² f^eq)   [r-deriv only]
#   Σ e_z e_r² f^eq = <e_z e_r²> + 3w<e_z²e_r²> + ... = 3w(1/9) = w/3 (at O(w))
#   (1/2)∂_r²(w/3) = (1/2)(1/3)w'' = (1/6)w''
# This ADDS (1/6)w'' to the momentum balance, i.e. a correction ν_add = +1/6
# in the ... hmm, that's the -1/2 in (τ-1/2) written differently.

# Combined: the discrete steady balance for the axial momentum is
#   -(c_s²/ω) w'' + (1/2)(1/3) w'' = -F   (force on RHS)
#   -(1/3)(1/ω) w'' + (1/6) w'' = -F
#   [-(1/(3ω)) + (1/6)] w'' = -F
#   ν_eff = (1/(3ω)) - (1/6) = c_s²(1/ω - 1/2) = c_s²(τ - 1/2) = ν   ← STANDARD!

# So WITHOUT the force's (1-ω/2) complicating the picture, we'd get ν.
# The (1-ω/2)S term contributes to f^(1) as +(1/ω)(1-ω/2)S, giving an EXTRA
# σ_zr^(force) = (1/ω)(1-ω/2) Σ e_z e_r S. Let me compute Σ e_z e_r S:
#   S_k = W[k](3 eF + 9 eu eF - 3 uF), eF=e_z F, eu=e_z w, uF=wF
#   S_k = W[k]F(3e_z + 9e_z²w - 3w)
#   Σ e_z e_r S = F[3<e_z²e_r> + 9w<e_z³e_r> - 3w<e_z e_r>] = F[0 + 0 + 0] = 0!
# So the force contributes NOTHING to σ_zr at this order.

# Hmm. So neither the force nor the streaming seems to change ν at 2nd order.
# Yet the DATA (1D solver + ax solver) unambiguously give τ/6. So the
# difference must be at a HIGHER order, OR in the (1-w/2) factor on the
# DIVERGENCE of the viscous flux in the ε² momentum equation.

# KEY: in the standard derivation, the ε² momentum equation has the viscous
# flux multiplied by (1-ω/2) — this is the trapezoidal time factor:
#   ∂_t(ρu) + ∇·(ρuu) = -∇p + (1-ω/2)∇·σ + F
# With σ = -Σ ee f^(1) and f^(1) = -(1/ω)e·∇f^eq (viscous):
#   (1-ω/2)∇·σ = (1-ω/2)·(-c_s²τ)∇²u = -c_s²(τ-1/2)∇²u  (since (1-ω/2)τ=τ-1/2)
#   → ν = c_s²(τ-1/2). STILL standard!

# So where does τ/6 come from?? Let me reconsider. The 1D solver is GROUND
# TRUTH: it gives τ/6. Let me instrument the 1D solver to measure σ_zr
# directly and see what ν it implies.

print("=== Instrument the 1D solver: measure σ_zr and w' → effective ν ===")

def solve_steady_measure(nr, nu, F, nsteps):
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
            wi = u[i]; w2 = wi*wi
            for k in range(9):
                eF = E[k][1]*F; eu = E[k][1]*wi; uF = wi*F
                feq = W[k]*(1 + 3*eu + 4.5*eu*eu - 1.5*w2)
                S = (1-0.5*w_rate)*W[k]*(3*eF + 9*eu*eF - 3*uF)
                fs[i,k] = f[i,k] - w_rate*(f[i,k]-feq) + S
        fnew = np.zeros_like(f)
        for i in range(nr):
            for k in range(9):
                if E[k][0]==0:
                    fnew[i,k]+=fs[i,k]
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
    sigma=np.zeros(nr)
    for i in range(nr):
        u[i]=(E[:,1]*f[i]).sum()/max(rho[i],1e-30)
        sigma[i]=(E[:,0]*E[:,1]*f[i]).sum()  # σ_zr = Σ e_r e_z f
    # w' at interior cells (central diff)
    wp = np.gradient(u, r)
    # at steady state, σ_zr should ≈ -ν_eff · w'  (Newtonian: σ=-ρν w')
    # check: -sigma/wp = ?  (ρ=1)
    mask = slice(3, nr-3)
    ratio = -sigma[mask]/wp[mask]
    print(f"nu={nu}: nu_eff from sigma/w' = {np.mean(ratio):.5f} ± {np.std(ratio):.5f}")
    print(f"        nu={nu}, tau/6={0.5*nu+1/12:.5f}")
    return u, sigma

for nu in (0.1, 0.2):
    solve_steady_measure(40, nu, 2e-5, 150000)
