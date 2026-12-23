"""Role: read the pole-column axial face flux at the 60 s frames of the 3D wet leg and
the ax wet leg (audit 5.273).

Callers: manual runs; the numbers it prints are the P-T4 verdict evidence
(scripts/experiments/pole_flux_60s.py).
"""


import numpy as np

V0, VS = 250.0, 2050.0
DX = 1e-3

def T(x):
    return V0 + VS * x

# ---- 3D pole column, cells (26,26,k) for k = 158..170
d3 = np.load("runs/_t879wet21ea40kepsb07/ckpt/step_0024000.npz")
ts3 = T(d3["TS_S"].astype(np.float64))
s3 = d3["solid"].astype(np.float64)
# ---- ax pole column (0, k)
da = np.load("runs/_r9axwet21ea40kepsb07/step_0024000.npz")
tsa = T(da["TS_S"].astype(np.float64))
sa = da["solid"].astype(np.float64)

print("k   z[mm]   3D Ts   3D solid   ax Ts   ax solid")
for k in range(157, 172):
    print("%3d %7.3f %9.3f %8.4f %9.3f %8.4f" % (
        k, (k + 0.5) * DX * 1e3, ts3[26, 26, k], s3[26, 26, k], tsa[0, k], sa[0, k]))

# local axial conductance across the face between k and k+1 (harmonic mean of k_eff)
# k_eff from the solid fraction: k = solid * k_wood + (1 - solid) * k_gas, k_gas ~ 0.06
def keff(solid, kw=0.2046, kg=0.06):
    return solid * kw + (1.0 - solid) * kg

def harm(a, b):
    return 2.0 * a * b / (a + b)

print("")
print("pole axial flux per unit area [W/m2]  (q = k_harm * (T[k+1]-T[k]) / dx)")
for k in (160, 161, 162, 163):
    q3 = harm(keff(s3[26, 26, k]), keff(s3[26, 26, k + 1])) * (ts3[26, 26, k + 1] - ts3[26, 26, k]) / DX
    qa = harm(keff(sa[0, k]), keff(sa[0, k + 1])) * (tsa[0, k + 1] - tsa[0, k]) / DX
    print("  k=%d  3D %12.1f   ax %12.1f   ratio %5.2f" % (k, q3, qa, q3 / qa if qa else float("nan")))

# shell-integrated inward conduction at the pole band: use the pole cell area
print("")
print("pole cell area: 3D dx^2 = %.3e m2, ax pi*dx^2 = %.3e m2" % (DX * DX, np.pi * DX * DX))
