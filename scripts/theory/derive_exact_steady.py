"""Analytical derivation: exact discrete steady state gives nu_eff = tau/6.

We solve the exact steady-state balance for the FORCED BGK with the Guo
(1-w/2) force weight and UNshifted velocity, deriving the parabola curvature.

Setup: 1D radial, uniform in z, u=(0,w(r)), F=(0,F_z). Lattice units.

The exact steady state: for each k, f_k(x+e_k) = f*_k(x) where
  f*_k = f_k - w(f_k - f^eq_k) + (1-w/2) S_k

Take the z-momentum moment at cell x, summed over the incoming directions.
For the parabolic profile w(r) = A - B r^2, the discrete Laplacian is
constant. Let me derive the effective equation.

KEY simplification for the exact derivation: consider the SECOND-order
Taylor expansion of the streaming (exact to O(dt^2)):
  f_k(x+e_k) = f_k + e_k·∇f_k + (1/2)(e_k·∇)^2 f_k  (∂_t f = 0 at steady state)

The steady balance per direction:
  f_k + e_k·∇f_k + (1/2)(e_k·∇)^2 f_k = f_k - w(f_k - f^eq_k) + (1-w/2) S_k
  => e_k·∇f_k + (1/2)(e_k·∇)^2 f_k = -w(f_k - f^eq_k) + (1-w/2) S_k

Multiply by e_kz and sum over k:
  Σ e_z e·∇f + (1/2)Σ e_z (e·∇)^2 f = -w Σ e_z(f - f^eq) + (1-w/2) Σ e_z S

LHS term 1: Σ e_z (e_r ∂_r)f = ∂_r Σ e_z e_r f   [∂_z=0]
LHS term 2: (1/2) ∂_r^2 Σ e_z e_r^2 f

RHS term: -w Σ e_z(f - f^eq) = -w [Σ e_z f - Σ e_z f^eq] = -w[ρu_z - ρu_z] = 0!
  (the momentum is conserved by the collision: Σ e_z f = Σ e_z f^eq = ρu_z)
RHS force: (1-w/2) Σ e_z S = (1-w/2) F_z

So the steady momentum balance is:
  ∂_r Π_zr + (1/2) ∂_r^2 (Σ e_z e_r^2 f) = (1-w/2) F_z
where Π_zr = Σ e_z e_r f is the momentum flux.

Now f = f^eq + f^(1). For the stress:
  Π_zr = Σ e_z e_r f^eq + Σ e_z e_r f^(1)
  Σ e_z e_r f^eq = ρ u_z u_r + p δ_zr... = ρ w·0 + p·0 = 0 (u_r=0, off-diagonal)
  So Π_zr = Σ e_z e_r f^(1).

f^(1): from the order-eps^1 balance. The full second-order balance gives
f^(1) = -(1/w)[e·∇f^eq] + (1/w)(1-w/2) S  (∂_t f^eq=0 at steady state).

  Σ e_z e_r f^(1) = -(1/w) Σ e_z e_r (e_r ∂_r f^eq) + (1/w)(1-w/2) Σ e_z e_r S
    [the e·∇ = e_r ∂_r, only radial derivative]
  = -(1/w) ∂_r(Σ e_z e_r^2 f^eq) + (1/w)(1-w/2) Σ e_z e_r S

  Σ e_z e_r^2 f^eq: for u=(0,w), f^eq = w_k(1 + 3 e_z w + ...).
    Σ e_z e_r^2 f^eq = <e_z e_r^2> + 3w <e_z^2 e_r^2> + ...
    <e_z e_r^2> = 0 (odd), <e_z^2 e_r^2> = 1/9.
    = 3w·(1/9) = w/3.
  So ∂_r(Σ e_z e_r^2 f^eq) = (1/3) ∂_r w = w'/3.

  Σ e_z e_r S: S_k = W_k F (3e_z + 9e_z^2 w - 3w).
    Σ e_z e_r S = F[3<e_z^2 e_r> + 9w<e_z^3 e_r> - 3w<e_z e_r>] = F[0+0+0] = 0.

  Therefore: Π_zr = -(1/w)(w'/3) = -(1/(3w)) w'  = -c_s^2 τ w'.

So the flux is Π_zr = -c_s^2 τ w' = -ν_cont w' with ν_cont = c_s^2 τ.

Now plug into the momentum balance:
  ∂_r Π_zr + (1/2)∂_r^2(Σ e_z e_r^2 f) = (1-w/2)F_z

The (1/2)∂_r^2(Σ e_z e_r^2 f) term: at the level of the effective equation,
f ≈ f^eq for this term (it's already O(eps^2)):
  (1/2)∂_r^2(Σ e_z e_r^2 f^eq) = (1/2)∂_r^2(w/3) = (1/6) w''

So: ∂_r(-c_s^2 τ w') + (1/6) w'' = (1-w/2) F_z
  -c_s^2 τ w'' + (1/6) w'' = (1-w/2) F_z
  -(c_s^2 τ - 1/6) w'' = (1-w/2) F_z

For the parabola w = A - B r^2, w'' = -2B, and the steady balance is
  (c_s^2 τ - 1/6)(2B) = (1-w/2) F_z
  => 2B = (1-w/2) F_z / (c_s^2 τ - 1/6)
  => B = (1-w/2) F_z / (2(c_s^2 τ - 1/6))

The measured (fitted) viscosity is defined by the parabola u = A - B r^2 with
the Hagen-Poiseuille relation B = F/(4 ν_eff) [pipe]. So:
  F/(4 ν_eff) = (1-w/2) F / (2(c_s^2 τ - 1/6))
  => ν_eff = (c_s^2 τ - 1/6) / (2(1-w/2))

c_s^2 τ = τ/3, so:
  ν_eff = (τ/3 - 1/6)/(2(1-w/2)) = ((2τ - 1)/6)/(2(1-w/2)) = (2τ-1)/(12(1-w/2))

τ = 3ν + 1/2, w = 1/τ. Let me simplify:
  1 - w/2 = 1 - 1/(2τ) = (2τ-1)/(2τ)
  ν_eff = (2τ-1)/(12 · (2τ-1)/(2τ)) = (2τ-1)·(2τ)/(12(2τ-1)) = (2τ)/(12) = τ/6 !!!

ν_eff = τ/6 = (3ν+1/2)/6 = 0.5ν + 1/12.  ✓✓✓ EXACT DERIVATION COMPLETE
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("""
EXACT DERIVATION (complete):
============================
steady momentum balance:
  ∂_r Π_zr + (1/2)∂_r²(Σ e_z e_r² f) = (1-w/2) F_z
with Π_zr = -c_s² τ w'  and  (1/2)∂_r²(Σ e_z e_r² f^eq) = (1/6) w'':

  -c_s² τ w'' + (1/6)w'' = (1-w/2) F_z
  -(c_s² τ - 1/6) w'' = (1-w/2) F_z
  => 2B = (1-w/2) F_z/(c_s² τ - 1/6)   [w''=-2B]

with B = F/(4 ν_eff) (Hagen-Poiseuille):
  ν_eff = (c_s² τ - 1/6)/(2(1-w/2))
        = (2τ-1)/(12(1-w/2))
        = τ/6      [since 1-w/2 = (2τ-1)/(2τ)]
        = (3ν+1/2)/6
        = 0.5ν + 1/12   ✓✓✓

The 1/12 = τ/6 - ν/2 = (3ν+1/2)/6 - 3ν/6 = 1/12.
Pure lattice constant: c_s²=1/3 (D2Q9) + the (1-w/2) trapezoidal force weight.
""")
