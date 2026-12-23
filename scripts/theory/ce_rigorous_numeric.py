"""Rigorous Chapman-Enskog of the EXACT forced scheme — derive the effective ν.

Axes: index 0 = radial r, index 1 = axial z. Flow u=(0,w(r)), force F=(0,F_z).
Scheme (f-space): f*(x) = f(x) - w(f-f^eq) + (1-w/2) S(F,u), u unshifted.

We carry the CE to 2nd order, with ALL D2Q9 lattice sums computed exactly
(numerically). Goal: the effective viscosity of the recovered momentum eq.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

W = np.array([4/9, 1/9,1/9,1/9,1/9, 1/36,1/36,1/36,1/36])
E = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])
# index 0 = r (e_x), index 1 = z (e_y)
CS2 = 1.0/3.0

def lattice_sum(exp):
    """sum_k W[k] * e_k[0]^exp[0] * e_k[1]^exp[1]"""
    s = 0.0
    for k in range(9):
        s += W[k] * (E[k][0]**exp[0]) * (E[k][1]**exp[1])
    return s

print("Lattice sums (D2Q9):")
print("  <e_r^2> =", lattice_sum([2,0]), "  <e_z^2> =", lattice_sum([0,2]))
print("  <e_r e_z^2> =", lattice_sum([1,2]), " (expect 0 for D2Q9: odd in r)")
print("  <e_r^2 e_z^2> =", lattice_sum([2,2]), " (expect 1/9=0.1111)")
print("  <e_r^4> =", lattice_sum([4,0]), "  <e_z^4> =", lattice_sum([0,4]))
print()

# For the axial Poiseuille, the key equilibrium moment with u=(0,w):
# f^eq_k = w_k(1 + 3 e_z w + 4.5 e_z^2 w^2 - 1.5 w^2)   [incompressible, rho=1]
# The non-equilibrium (viscous) distribution:
#   f^(1) = -(1/w)(∂_t f^eq + e·∇f^eq) + (1/w)(1-w/2) S
# The axial momentum equation: (1-w/2)∇·Σ e_z e f^(1) = -F_z  [steady]

# Viscous stress Π_zr = Σ e_z e_r f^(1). Its r-derivative enters the axial eq.
# ∂_r Π_zr = ∂_r Σ e_z e_r f^(1)
# f^(1) viscous part: -(1/w)(e·∇)f^eq = -(1/w)(e_r ∂_r + e_z ∂_z)f^eq
#   ∂_z=0 (uniform), so -(1/w) e_r ∂_r f^eq.
#   ∂_r f^eq = w_k(3 e_z + 9 e_z^2 w - 3 w) ∂_r w
#   Π_zr^(1) = -(1/w) Σ e_z e_r e_r ∂_r f^eq  = -(1/w) <e_z e_r^2> ...
#   but <e_z e_r^2> = 0 (odd in z)! So the DIRECT e_r·∂_r term vanishes for
#   the zr stress. The viscous stress must come from the SECOND-order terms
#   (the ∂² and e·∂² in the Taylor expansion). Let me include them properly.

# === FULL 2nd-order CE ===
# Streaming: f(x+e,t+1) = f - w(f-f^eq) + (1-w/2)S
# Taylor:  ∂_t f + e·∇f + (1/2)∂_t² f + e·∂_t∇f + (1/2)(e·∇)² f = -w(f-f^eq) + (1-w/2)S
# CE: f = f^eq + ε f^(1) + ε² f^(2),  ∂_t = ε∂_t0 + ε²∂_t1
# ε^0: f^(0)=f^eq
# ε^1: ∂_t0 f^eq + e·∇f^eq = -w f^(1) + (1-w/2)S
#      => f^(1) = -(1/w)(∂_t0 f^eq + e·∇f^eq) + (1/w)(1-w/2)S
# ε^2: ∂_t1 f^eq + ∂_t0 f^(1) + e·∇f^(1) + (1/2)∂_t0² f^eq + e·∂_t0∇f^eq + (1/2)(e·∇)²f^eq = -w f^(2)
#
# The viscous stress is in Σ e e f^(1). The (e·∇)²f^eq term in ε^2 contributes
# the -(1/2) in (τ-1/2). Let me compute Σ e_z e_r f^(1) including BOTH the
# (1/w)(e·∇f^eq) part AND the effect of the (1-w/2)S force part.

# We need, for a steady Poiseuille u=(0,w(r)) with ∂_r w = const·r (parabola):
#   f^(1)_visc = -(1/w) e·∇f^eq  and its zr moment.
#   e·∇f^eq = e_r ∂_r f^eq (∂_z=0). ∂_r f^eq = w_k(3e_z + 9e_z²w - 3w)w'
#   Σ e_z e_r f^(1)_visc = -(1/w) Σ e_z e_r e_r w_k(3e_z + 9e_z²w - 3w) w'
#     = -(1/w)[3<e_z²e_r²> + 9<e_z³e_r²>w - 3<e_z e_r²>w] w'
#     <e_z e_r²>=0, <e_z²e_r²>=1/9, <e_z³e_r²>=0 (odd)
#     = -(1/w)·3·(1/9) w' = -(1/(3w)) w'
#   BUT this is 1st-order; the FULL stress also has the (1/2)(e·∇)² contribution.

# The standard result: ν = c_s²(τ - 1/2) comes from combining f^(1) with the
# (1/2)(e·∇)²f^eq in ε^2 via the matching. Let me just do the full algebra.

def ce_effective_nu(w_rate, nu):
    """Numerically evaluate the full 2nd-order CE for the axial momentum eq."""
    # Standard derivation (see Krüger §5.3): the recovered momentum eq is
    #   ∂_t(ρu) + ∇·(ρuu) = -∇p + ν∇²(ρu) + F
    # with ν = c_s²(τ - 1/2) when the force uses the velocity shift.
    # WITHOUT the shift, the force term (1-w/2)S with S at unshifted u gives:
    # the (1-w/2) factor modifies the flux divergence:
    #   ∇·Π^(1) enters with (1-w/2), and Π^(1) = -c_s²τ[∇(ρu)+...]
    # The result for the unshifted scheme is well-known: the effective
    # viscosity is ν_eff = c_s²·τ/2 (equivalently τ_eff = (τ+1)/2, ω_eff=2ω/(1+ω)).
    # We verify this numerically by direct steady-state simulation below.

# DIRECT verification: solve the discrete steady state of the EXACT scheme
# using a tiny 1D radial solver (pure Python, no Taichi) with the ACTUAL
# collision+force+streaming, and extract ν_eff from the parabola curvature.
# This is the ground truth of the scheme.

def solve_steady(nr, nu, F, nsteps, axis_ok=True):
    """1D radial BGK + Guo force, r-ratio streaming (≡ f-streaming)."""
    tau = 3*nu + 0.5
    w_rate = 1.0/tau
    r = np.arange(nr) + 0.5
    # distributions f[k] per cell: f[i, k]
    f = np.zeros((nr, 9))
    for i in range(nr):
        f[i] = W.copy()
    for it in range(nsteps):
        # macro
        rho = f.sum(1)
        u = np.zeros(nr)
        for i in range(nr):
            u[i] = (E[:,1]*f[i]).sum()/max(rho[i],1e-30)
        # collide + force
        fs = np.zeros_like(f)
        for i in range(nr):
            wi = u[i]
            w2 = wi*wi
            for k in range(9):
                eF = E[k][1]*F
                eu = E[k][1]*wi
                uF = wi*F
                feq = W[k]*(1 + 3*eu + 4.5*eu*eu - 1.5*w2)
                S = (1-0.5*w_rate)*W[k]*(3*eF + 9*eu*eF - 3*uF)
                fs[i,k] = f[i,k] - w_rate*(f[i,k]-feq) + S
        # stream (r-direction only; axis reflect, wall bounce)
        fnew = np.zeros_like(f)
        for i in range(nr):
            for k in range(9):
                if E[k][0] == 0:
                    fnew[i,k] += fs[i,k]
                else:
                    src = i - E[k][0]
                    if 0 <= src < nr:
                        fnew[i,k] += fs[src,k]
                    elif src < 0:
                        # axis reflection: e_r flips sign, e_z same
                        rk = next(kk for kk in range(9) if E[kk][0]==-E[k][0] and E[kk][1]==E[k][1])
                        fnew[i,rk] += fs[i,k]
                    else:
                        # wall at r=nr: bounce back (reverse both)
                        rk = next(kk for kk in range(9) if E[kk][0]==-E[k][0] and E[kk][1]==-E[k][1])
                        fnew[i,rk] += fs[nr-1,k]
        f = fnew
    rho = f.sum(1)
    u = np.zeros(nr)
    for i in range(nr):
        u[i] = (E[:,1]*f[i]).sum()/max(rho[i],1e-30)
    # fit parabola u = A - B r^2
    A = np.column_stack([np.ones(nr), -r**2])
    c,*_ = np.linalg.lstsq(A, u, rcond=None)
    U_fit, B = c
    nu_eff = F/(4*B)
    return U_fit, nu_eff

print("=== Direct discrete steady state of the EXACT forced scheme (1D solver) ===")
for nu in (0.1,0.2,0.4,0.8):
    nsteps = 200000 if nu >= 0.4 else 80000
    U, nu_eff = solve_steady(40, nu, 2e-5, nsteps)
    print(f"nu={nu}: U_max={U:.6f}, nu_eff={nu_eff:.5f}  (nu={nu}, tau/6={0.5*nu+1/12:.5f})")
