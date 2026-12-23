"""r^alpha weight oracle — decisive version.

Exact one-step map (derived + single-mode verified to 0.3%):
  H = w(r)*g transports as plane diffusion  =>  one step gives
  dg = (dr^2/6)*[g_rr + 2(w'/w) g_r + (w''/w) g] + (dz^2/6)*g_zz.
So H = r*a*g realizes the d-dimensional radial diffusion of dimension
  d = 2a + 1  with curvature potential  (d-1)(d-3)/(4r^2) * D,
vanishing ONLY for d in {1,3} (planar, spherical).  d=2 (cylindrical,
a=1/2) is exactly the non-vanishing case:  dg gets a genuine bulk SINK
  -D/(4 r^2) * g
that is not a divergence and cannot be re-booked as a face flux, while the
scheme's exact invariant becomes sum(sqrt(r)*g) instead of the physical
ring mass sum(r*g).
"""
import numpy as np

NR = NZ = 96
dr = 1.0 / NR
dz = 1.0 / NZ
r = 1.0 + (np.arange(NR) + 0.5) * dr
z = (np.arange(NZ) + 0.5) * dz
W5 = np.array([1/3, 1/6, 1/6, 1/6, 1/6])
E = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
TAU = 0.51

def d2(f, ax, h):
    return (np.roll(f, 1, ax) - 2 * f + np.roll(f, -1, ax)) / h ** 2

def make_field(rng):
    g = np.zeros((NR, NZ))
    for _ in range(6):
        kr = rng.integers(1, 9)          # richer radial spectrum than v1
        kz = rng.integers(1, 5)
        pr, pz = rng.uniform(0, 2 * np.pi, 2)
        g += 0.3 * np.sin(2 * np.pi * kr * (r[:, None] - 1.0) + pr) \
             * np.cos(2 * np.pi * kz * z[None, :] + pz)
    return g

print(f"tau={TAU}  grid={NR}x{NZ}  torus r=[1,2]")
print("FACT 1 (exact one-step map, closed form per field):")
print("   dg = (dr^2/6)*(w*g)_rr/w + (dz^2/6)*g_zz")
print("FACT 2 (continuum limit, analytic identity):")
print("   dg/dt = D*[g_rr + (2a/r)*g_r + a(a-1)/r^2*g + g_zz],  D=(tau-1/2)/3")
print("   d = 2a+1 radial dimension; potential (d-1)(d-3)/4r^2 vanishes iff d=1,3")
print()
print(f"{'alpha':>6} {'d':>4} | {'closed-form resid (max rel)':>27} | "
      f"{'ring-mass drift @20k':>21}")
for alpha in [0.0, 0.5, 0.75, 1.0]:
    w = r ** alpha
    rng = np.random.default_rng(11)
    res = []
    for _ in range(30):
        g = make_field(rng)
        H = np.stack([w[:, None] * W5[q] * g for q in range(5)])
        s = H.sum(axis=0)
        Hc = H - (H - W5[:, None, None] * s[None]) / TAU
        H1 = np.stack([np.roll(Hc[q], E[q], axis=(0, 1)) for q in range(5)])
        dg = H1.sum(axis=0) / w[:, None] - g
        wg = w[:, None] * g
        pred = (dr ** 2 / 6.0) * d2(wg, 0, dr) / w[:, None]              + (dz ** 2 / 6.0) * d2(g, 1, dz)
        m = slice(6, -6)
        res.append(np.abs((dg - pred)[m, m]).max() / np.abs(dg[m, m]).max())
    # invariant run (positive-mean IC)
    g = np.ones((NR, NZ))
    for kr in range(1, 5):
        g += 0.3 * np.sin(2 * np.pi * kr * (r[:, None] - 1.0))              * np.cos(2 * np.pi * kr * 0.37)
    H = np.stack([w[:, None] * W5[q] * g for q in range(5)])
    mass0 = (r[:, None] * g).sum()
    for t in range(20000):
        s = H.sum(axis=0)
        Hc = H - (H - W5[:, None, None] * s[None]) / TAU
        H = np.stack([np.roll(Hc[q], E[q], axis=(0, 1)) for q in range(5)])
    gg = H.sum(axis=0) / w[:, None]
    drift = (r[:, None] * gg).sum() / mass0 - 1.0
    print(f"{alpha:>6.2f} {2*alpha+1:>4.1f} | {np.mean(res):>27.2e} | {drift:>21.4e}")
print()
print("alpha=1: ring mass = sum(H) is the EXACT invariant (drift ~ 1e-12).")
print("alpha=1/2: invariant is sum(sqrt(r)*g); ring mass is NOT conserved ->")
print("the -D/(4r^2)*g bulk sink is real and cannot be booked as a face flux.")
print("CONCLUSION: no r-weight yields the pure cylindrical operator")
print("(a(a-1)=0 forces a in {0,1}); the cylindrical closure must live in")
print("flux space - the per-link exchange booking (the unique behaviour).")
