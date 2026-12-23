"""Find the EXACT closed form of nu_eff(omega) from the converged 1D solver data.

Converged data (1D exact scheme, nr=40, F=2e-5):
  nu=0.1 (w=1.2500): nu_eff=0.13311
  nu=0.2 (w=0.9091): nu_eff=0.18322
  nu=0.4 (w=0.5882): nu_eff=0.27822
  nu=0.8 (w=0.3448): nu_eff=0.43456

nu_eff*w is ~0.166 at low w... wait, high w (low nu). Let me tabulate.
"""

data = [
    (0.1, 1.2500, 0.13311),
    (0.2, 0.9091, 0.18322),
    (0.4, 0.5882, 0.27822),
    (0.8, 0.3448, 0.43456),
]
print("nu     w       nu_eff    nu_eff*w   nu_eff*w^2   nu*w")
for nu, w, ne in data:
    print(f"{nu:.2f} {w:.4f}  {ne:.6f}  {ne*w:.6f}  {ne*w*w:.6f}  {nu*w:.6f}")
print()

# H1: nu_eff = (1/6)/w  (tau/6) -> nu_eff*w = 1/6 = 0.16667 const
# H2: nu_eff = nu * g(w)? Let's see nu_eff/nu:
print("nu_eff/nu:")
for nu, w, ne in data:
    print(f"  w={w:.4f}: {ne/nu:.5f}")
print()
# H3: nu_eff = (1/6)/(w) * (1 + a w^2 + ...)? compute (nu_eff*w - 1/6):
print("nu_eff*w - 1/6:")
for nu, w, ne in data:
    print(f"  w={w:.4f}: {ne*w - 1/6:+.6f}")
print()
# Deviation grows as w DECREASES. So it's a 1/w^n or -w^n term...
# nu_eff*w - 1/6: -0.0002, -0.0001, -0.0030, -0.0168. As w decreases, more negative.
# Try: nu_eff = (1/6)/w - c*(1/w - something)? or nu_eff*w = 1/6 - h(1/w).
# Let h = 1/6 - nu_eff*w vs 1/w:
for nu, w, ne in data:
    h = 1/6 - ne*w
    print(f"  1/w={1/w:.4f}: h={h:.6f}")
print()
# h grows with 1/w. Try h = a/w (so nu_eff*w = 1/6 - a/w):
print("h * w (= a if h=a/w):")
for nu, w, ne in data:
    h = 1/6 - ne*w
    print(f"  w={w:.4f}: h*w={h*w:.6f}")
