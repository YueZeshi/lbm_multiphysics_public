"""ax_ts_diffusion_caliber.py - is the LBM_ax TS operator diffusing at the
configured alpha?

Motivation
----------
The 688 K macro-TGA leg heats its particle centre far faster than Park's
measurement: at t = 100 s the LBM centre sits at 489 K where the experiment
reads 382 K, and the radial profile is already a quasi-steady parabola, i.e.
the sphere behaves almost isothermally.  With the configured
alpha_s = 2.17e-7 m^2/s the Fourier number at 100 s is only
alpha*t/R^2 = 0.135, so the centre should still be within a few kelvin of its
initial value.  Either the operator diffuses faster than configured, or the
gas/solid two-phase coupling is carrying solid heat.

This fixture decides between the two.  Everything except solid conduction is
switched off (no chemistry, no radiation, exchangeCoef = 0), so whatever the
TS field does IS the operator.

Method
------
Seed TS with the slowest-decaying Neumann eigenmode of the sphere,

    f(x) = sin(zeta*x) / (zeta*x)   with  x = r_sph/R,  zeta = 4.493409
    (tan(zeta) = zeta, the first non-trivial Neumann root),

on top of a constant.  Under pure conduction the constant is conserved and the
mode amplitude decays as exp(-alpha * (zeta/R)^2 * t).  The same mask, the same
seed and the same measurement are then run through an independent finite-volume
solution of the axisymmetric diffusion equation, so the staircase boundary and
the discrete eigen-spectrum cancel exactly in the ratio:

    alpha_effective / alpha_configured = slope_LBM / slope_reference

A ratio of 1 means the operator honours the configured diffusivity.  No
tunable enters this measurement.

Usage
-----
    python scripts/experiments/ax_ts_diffusion_caliber.py \
        --config configs/ax_ts_diffusion_caliber.yaml --seconds 100
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

ZETA = 4.493409457909064  # first non-trivial root of tan(z) = z


def j0_mode(x):
    """sin(zeta x)/(zeta x), with the x->0 limit filled in."""
    out = np.ones_like(x)
    nz = x > 1e-12
    zx = ZETA * x[nz]
    out[nz] = np.sin(zx) / zx
    return out


def fv_reference_step(T, mask, r_idx, alpha, dx, dt):
    """One explicit finite-volume step of

        dT/dt = alpha * [ (1/r) d/dr (r dT/dr) + d2T/dz2 ]

    on the axisymmetric cell-centre grid.

    Face conductances on the ring geometry, divided by the cell volume
    pi(2i+1)dx^3 and by k, give the coefficients below (all in units of
    alpha/dx^2):

        radial face i|i+1 : 2(i+1)/(2i+1)   (face area 2*pi*(i+1)dx*dx)
        radial face i-1|i : 2i/(2i+1)       (zero at i=0: the r=0 face has no
                                             area, so the axis is automatically
                                             a symmetry plane)
        axial faces       : 1               (annulus area pi(2i+1)dx^2)

    A neighbour outside the mask contributes nothing, i.e. the staircase
    boundary of the mask is a no-flux (Neumann) wall.
    """
    nr, nz = mask.shape
    Tn = T.copy()
    denom = 2.0 * r_idx + 1.0
    for i in range(nr):
        d = denom[i]
        acc = np.zeros(nz)
        if i + 1 < nr:
            acc += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            acc += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        acc += (np.roll(T[i], -1) - T[i]) * np.roll(mask[i], -1)
        acc += (np.roll(T[i], 1) - T[i]) * np.roll(mask[i], 1)
        Tn[i] = T[i] + (alpha / dx ** 2) * dt * acc
    Tn[~mask] = T[~mask]
    return Tn


def amplitude(T, f, w, mask):
    """Volume-weighted projection of T onto the mode f, mean removed."""
    wm = w * mask
    mean = float((T * wm).sum() / wm.sum())
    num = float(((T - mean) * f * wm).sum())
    den = float((f * f * wm).sum())
    return num / den


def fit_slope(t, a, lo_frac=0.25):
    """Least-squares slope of ln(a) vs t over the tail (higher modes gone)."""
    k = int(len(t) * lo_frac)
    tt, aa = np.array(t[k:]), np.array(a[k:])
    ok = aa > 0
    tt, aa = tt[ok], np.log(aa[ok])
    if len(tt) < 3:
        return None
    return float(np.polyfit(tt, aa, 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(
        REPO, "configs", "ax_ts_diffusion_caliber.yaml"))
    ap.add_argument("--seconds", type=float, default=100.0)
    ap.add_argument("--sample-every", type=int, default=2000, help="LBM steps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from ruamel.yaml import YAML

    from LBM.run.runner import SimulationRunner

    with open(args.config, "r", encoding="utf8") as fh:
        cfg = YAML().load(fh)
    alpha_cfg = float(cfg["thermalPropertiesSolid"]["thermalDiff"]["value"])
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    z0 = float(cfg["geometry"]["wood_particle"]["center"][1])
    R = float(cfg["geometry"]["wood_particle"]["radius"])

    import logging
    log = logging.getLogger("caliber")
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.INFO)

    runner = SimulationRunner(cfg, log)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    solid = lb.solid.to_numpy()
    mask = solid > 0
    r_f = np.array([lb.r_field[i] for i in range(lb.nr)])
    z_f = np.arange(lb.nz) * lb.dx          # cell centres in z
    rr, zz = np.meshgrid(r_f, z_f - z0, indexing="ij")
    r_sph = np.sqrt(rr ** 2 + zz ** 2)
    w = 2.0 * np.pi * r_f[:, None] * np.broadcast_to(np.array([1.0]), (lb.nr, lb.nz)) * lb.dx ** 2

    x = np.clip(r_sph / R, 0.0, 1.0)
    f = j0_mode(x)
    # shift so the seed stays inside Trange: floor at the surface value
    f = (f - f.min()) / (f.max() - f.min()) if f.max() > f.min() else f
    T0 = 305.0 + 100.0 * f
    T0[~mask] = 305.0

    S0 = (T0 - lb.TS_v_ref) / lb.TS_v_scale
    lb.TS_S.from_numpy(S0.astype(np.float32))
    lb.scalar.init_scalar_g_from_S()
    lb.scalar.copy_scalar_g_to_G()

    lam2 = (ZETA / R) ** 2
    print("grid            : nr=%d nz=%d dx=%.2e  solid cells=%d" % (
        lb.nr, lb.nz, lb.dx, int(mask.sum())))
    print("alpha_configured: %.4e m^2/s   d_lu=%.4e  omega=%.6f" % (
        alpha_cfg, alpha_cfg * dt / dx ** 2,
        1.0 / (alpha_cfg * dt / dx ** 2 + 0.5)))
    print("mode            : lambda^2=(zeta/R)^2=%.4e 1/m^2 -> nominal decay "
          "rate %.5f 1/s (tau=%.1f s)" % (lam2, alpha_cfg * lam2,
                                          1.0 / (alpha_cfg * lam2)))

    nsteps = int(round(args.seconds / dt))
    tl, al = [0.0], [amplitude(T0, f, w, mask)]
    t0 = time.time()
    for s in range(1, nsteps + 1):
        lb.step()
        if s % args.sample_every == 0:
            Tk = lb.TS_v_ref + lb.TS_S.to_numpy() * lb.TS_v_scale
            tl.append(s * dt)
            al.append(amplitude(Tk, f, w, mask))
    print("LBM   : %d steps in %.1f s wall" % (nsteps, time.time() - t0))
    print("LBM   : amplitude %.4f -> %.4f" % (al[0], al[-1]))

    dt_ref = 0.005
    r_idx = np.arange(lb.nr)
    nref = int(round(args.seconds / dt_ref))
    every = max(1, int(round(args.sample_every * dt / dt_ref)))
    Tcur = T0.copy()
    tr, ar = [0.0], [amplitude(Tcur, f, w, mask)]
    t0 = time.time()
    for n in range(nref):
        Tcur = fv_reference_step(Tcur, mask, r_idx, alpha_cfg, lb.dx, dt_ref)
        if (n + 1) % every == 0:
            tr.append((n + 1) * dt_ref)
            ar.append(amplitude(Tcur, f, w, mask))
    print("REF   : %d steps in %.1f s wall" % (nref, time.time() - t0))
    print("REF   : amplitude %.4f -> %.4f (dt=%.3f s, %d steps)" % (
        ar[0], ar[-1], dt_ref, nref))

    s_lbm = fit_slope(tl, al)
    s_ref = fit_slope(tr, ar)
    print()
    print("slope LBM       : %.6e 1/s  -> alpha_eff = %.4e m^2/s" % (
        s_lbm, -s_lbm / lam2))
    print("slope reference : %.6e 1/s  -> alpha_ref = %.4e m^2/s" % (
        s_ref, -s_ref / lam2))
    if s_ref and abs(s_ref) > 0:
        print()
        print("RATIO alpha_eff / alpha_configured = %.3f" % (s_lbm / s_ref))
        print("(1.000 means the operator honours the configured diffusivity)")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out, t_lbm=np.array(tl), a_lbm=np.array(al),
                 t_ref=np.array(tr), a_ref=np.array(ar),
                 alpha_configured=alpha_cfg, lambda2=lam2)
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
