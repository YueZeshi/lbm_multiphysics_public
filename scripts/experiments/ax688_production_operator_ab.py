"""ax688_production_operator_ab.py - measure the PRODUCTION solver's own diffusivity.

Background
----------
ax_sphere_conduction_ab.py proved the *minimal* axisymmetric D2Q5 operator is
exact (LBM tracked an independent FV to 0.3 K over 20 s).  But the production
leg (configs/ax688_zerokin_nohx.yaml: A=0 so no chemistry, exchangeCoef=0 so no
interphase exchange, radiation confined to 72 skin cells) evolves its interior
as

    dT/dt = alpha_eff * Laplacian_axisym(T),   alpha_eff/alpha_s = 1.760,  q ~ 0

- the 1.760 is a two-unknown (alpha, uniform source) solve over four independent
  10 s windows; the fitted source came out ~0, so it is a DIFFUSIVITY, not a
  source.  Something in the production path carries ~1.76x the configured alpha.

Protocol
--------
1. Build the REAL production solver from the config (no production file edits).
2. Zero the radiation surface (a diagnostic knob, not a production edit) so
   nothing but conduction is left.
3. Stamp one of three initial fields, all smooth, all confined to the real
   staircase sphere mask:
       iso    T = 400 + 300*(1 - (r^2+z^2)/R^2)   -- both curvatures
       radial T = 400 + 300*(1 - r^2/R^2)         -- radial curvature ONLY
       axial  T = 400 + 300*(1 - z^2/R^2)         -- axial curvature ONLY
4. Warm up W steps to clear the LBM initial layer (g = g_eq start makes the very
   first step transport at alpha_lu = 1/6, ~190x d_lu -- measured 65x here; the
   production leg starts from a UNIFORM 305 K field so it never sees it).
5. From the SAME field (the LBM state at step W, read out) advance BOTH the LBM
   and an independent FV by K steps and compare cell by cell:

       ratio = (T_LBM(W+K) - T_LBM(W)) / (T_FV(K) - T_LBM(W))

   Equal fields in, so the ratio is the operator's own diffusivity per cell.

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import logging
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

ALPHA_S = 2.17e-7
T_REF, T_SCALE = 300.0, 1000.0
R_SPH = 0.0127


def lap_parts(T, mask, dx):
    """Axisymmetric FV Laplacian split into radial and axial parts."""
    nr, nz = mask.shape
    rad = np.zeros_like(T)
    axi = np.zeros_like(T)
    den = 2.0 * np.arange(nr) + 1.0
    for i in range(nr):
        d = den[i]
        a = np.zeros(nz)
        if i + 1 < nr:
            a += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            a += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        b = ((np.roll(T[i], -1) - T[i]) * np.roll(np.int8(mask[i]), -1)
             + (np.roll(T[i], 1) - T[i]) * np.roll(np.int8(mask[i]), 1))
        rad[i] = a / dx ** 2
        axi[i] = b / dx ** 2
    return rad, axi


def lap(T, mask, dx):
    r, a = lap_parts(T, mask, dx)
    return r + a


def shell_mask(mask):
    out = np.zeros_like(mask)
    q = mask.astype(np.int8)
    out[1:, :] |= mask[1:, :] & (q[:-1, :] == 0)
    out[:-1, :] |= mask[:-1, :] & (q[1:, :] == 0)
    out[:, 1:] |= mask[:, 1:] & (q[:, :-1] == 0)
    out[:, :-1] |= mask[:, :-1] & (q[:, 1:] == 0)
    return out


def fv_run(T0, mask, dx, alpha, dt, nsteps):
    T = T0.copy()
    for _ in range(nsteps):
        T = T + alpha * dt * lap(T, mask, dx)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ax688_zerokin_nohx.yaml")
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--field", default="iso", choices=["iso", "radial", "axial"])
    ap.add_argument("--warm", type=int, default=50)
    ap.add_argument("--meas", type=int, default=200)
    ap.add_argument("--no-rad", action="store_true")
    args = ap.parse_args()

    from ruamel.yaml import YAML
    y = YAML()
    with open(os.path.join(REPO, args.config), "r", encoding="utf8") as f:
        cfg = y.load(f)
    cfg["basic"]["arch"] = args.arch

    logger = logging.getLogger("prodab")
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, logger)
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = lb.nr, lb.nz
    print("solver %dx%d dx=%g dt=%g alpha_s=%.4e d_lu=%.4e" % (
        nr, nz, dx, dt, ALPHA_S, ALPHA_S * dt / dx ** 2))
    print("TS_diff_model=%s TS_thermal_diff=%.4e substeps TS=%d TF=%d" % (
        getattr(lb, "TS_diff_model", "?"), float(lb.TS_thermal_diff),
        int(lb._scalar_substeps_TS[None]), int(lb._scalar_substeps_TF[None])))

    solid = lb.solid.to_numpy().astype(np.float64)
    mask = solid > 0.0
    shell = shell_mask(mask)
    interior = mask & ~shell
    r = np.array([float(lb.r_field[i]) for i in range(nr)])
    z = (np.arange(nz) + 0.5) * dx
    jc = int(round(np.argwhere(mask)[:, 1].mean()))
    zc = z[jc]
    print("mask=%d shell=%d interior=%d jc=%d solid(0,%d)=%.4f" % (
        int(mask.sum()), int(shell.sum()), int(interior.sum()), jc, jc, solid[0, jc]))

    if args.no_rad and hasattr(lb, "TS_radiation_surface"):
        lb.TS_radiation_surface.from_numpy(np.zeros((nr, nz)))
        print("radiation_surface zeroed")

    rr, zz = np.meshgrid(r, z - zc, indexing="ij")
    if args.field == "iso":
        s2 = (rr ** 2 + zz ** 2) / R_SPH ** 2
    elif args.field == "radial":
        s2 = rr ** 2 / R_SPH ** 2
    else:
        s2 = zz ** 2 / R_SPH ** 2
    T0 = np.where(mask, 400.0 + 300.0 * (1.0 - s2), 300.0)
    lb.TS_S.from_numpy(((T0 - T_REF) / T_SCALE).astype(np.float32))
    lb.TF_S.from_numpy(((T0 - T_REF) / T_SCALE).astype(np.float32))
    lb.init_simulation()

    for _ in range(args.warm):
        lb.step()
    TA = T_REF + T_SCALE * lb.TS_S.to_numpy().astype(np.float64)
    for _ in range(args.meas):
        lb.step()
    TB = T_REF + T_SCALE * lb.TS_S.to_numpy().astype(np.float64)

    FB = fv_run(TA, mask, dx, ALPHA_S, dt, args.meas)

    dL = TB - TA
    dF = FB - TA
    lapA = lap(TA, mask, dx)
    radA, axiA = lap_parts(TA, mask, dx)

    print("\nfield=%s warm=%d meas=%d (%g s)" % (
        args.field, args.warm, args.meas, args.meas * dt))
    print("  |lap| radial/axial energy share: %.3f / %.3f" % (
        float((radA[interior] ** 2).sum() / ((radA[interior] ** 2).sum() + (axiA[interior] ** 2).sum())),
        float((axiA[interior] ** 2).sum() / ((radA[interior] ** 2).sum() + (axiA[interior] ** 2).sum()))))

    sel = interior & (np.abs(dF) > 0.02 * np.abs(dF[interior]).max())
    ratio = dL[sel] / dF[sel]
    print("  per-cell ratio (LBM/FV) over %d cells:" % int(sel.sum()))
    print("    median=%.4f mean=%.4f p10=%.4f p90=%.4f" % (
        float(np.median(ratio)), float(np.mean(ratio)),
        float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))))

    # least squares: dL = c * dF  (one free diffusivity, no intercept)
    x = dF[interior].ravel()
    yy = dL[interior].ravel()
    c = float(np.dot(x, yy) / np.dot(x, x))
    print("  least-squares alpha_eff/alpha_s = %.4f" % c)

    print("  equator i=0,4,8,12,16,20,24  (T at W, dL, dF):")
    print("    TA : " + " ".join("%7.2f" % TA[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))
    print("    dL : " + " ".join("%7.4f" % dL[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))
    print("    dF : " + " ".join("%7.4f" % dF[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))
    print("    ratio: " + " ".join("%7.3f" % (dL[i, jc] / dF[i, jc]) for i in (0, 4, 8, 12, 16, 20, 24)))
    print("  axis j=jc-24..jc+24 step 6:")
    js = list(range(jc - 24, jc + 25, 6))
    print("    dL : " + " ".join("%7.4f" % dL[0, j] for j in js))
    print("    dF : " + " ".join("%7.4f" % dF[0, j] for j in js))
    print("    ratio: " + " ".join("%7.3f" % (dL[0, j] / dF[0, j]) for j in js))


if __name__ == "__main__":
    main()
