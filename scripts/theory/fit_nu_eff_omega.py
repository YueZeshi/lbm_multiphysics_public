"""Fit the exact ν_eff(ω) from the 1D discrete-solver data.

Data (1D exact scheme solver, nr=40, F=2e-5):
  nu=0.1 (w=1.25):  nu_eff=0.13311
  nu=0.2 (w=0.909): nu_eff=0.18322
  nu=0.4 (w=0.588): nu_eff=0.27822
  nu=0.8 (w=0.345): nu_eff=0.43456

τ/6 = 0.5nu+1/12 fits nu<=0.2 well but deviates for larger nu. Fit the full
ω-dependence to find the EXACT closed form.
"""
import numpy as np

data = [
    (0.1, 1.25, 0.13311),
    (0.2, 0.9091, 0.18322),
    (0.4, 0.5882, 0.27822),
    (0.8, 0.3448, 0.43456),
]
print("nu    w     nu_eff_data  tau/6       diff%")
for nu, w, ne in data:
    print(f"{nu:.1f} {w:.4f}  {ne:.6f}  {0.5*nu+1/12:.6f}  {100*(ne-(0.5*nu+1/12))/(0.5*nu+1/12):+.2f}")
print()

# Hypotheses for the exact form. nu_eff as a function of w (=1/tau):
# H1: nu_eff = c_s^2/(2w) = 1/(6w) = tau/6   [current]
# H2: nu_eff = c_s^2(1/w - 1/2)·(correction)
# Let's compute nu_eff*w for each:
print("Check nu_eff * w (should be 1/6=0.1667 if tau/6):")
for nu, w, ne in data:
    print(f"  w={w:.4f}: nu_eff*w = {ne*w:.6f}")
print()

# The deviation grows as w decreases. Try nu_eff = 1/(6w) + correction(w).
# Compute nu_eff - 1/(6w):
print("nu_eff - 1/(6w) [deviation from tau/6]:")
for nu, w, ne in data:
    print(f"  w={w:.4f}: {ne - 1/(6*w):+.6f}")
print()

# The deviation looks like it might be ~ w^2 or 1/w or a combination.
# Let me test nu_eff = a/w + b + c*w:
A = np.array([[1/w, 1, w] for _, w, _ in data])
b = np.array([ne for _, _, ne in data])
coef, res, *_ = np.linalg.lstsq(A, b, rcond=None)
a, b0, c = coef
print(f"Fit nu_eff = a/w + b + c*w: a={a:.6f}, b={b0:.6f}, c={c:.6f}")
print("  (a=1/6=0.1667 expected for the tau/6 part; b,c = corrections)")
for nu, w, ne in data:
    pred = a/w + b0 + c*w
    print(f"  w={w:.4f}: pred={pred:.6f} vs {ne:.6f} (err {100*(pred-ne)/ne:+.3f}%)")
print()

# If the correction is O(w^2): nu_eff = 1/(6w) + d*w^2
print("Test nu_eff = 1/(6w) + d*w^2:")
for nu, w, ne in data:
    d = (ne - 1/(6*w))/w**2
    print(f"  w={w:.4f}: d={d:.6f}")
