"""Measure the effective diffusivity of the gas thermal operator (ax vs 3D).

Method: a Gaussian temperature bump, uniform in the transverse direction(s), diffuses
in 1-D.  sigma_z^2(t) = sigma_z^2(0) + 2*D_eff*t in lattice units (dx = dt = 1), so a
least-squares fit over the sampled times gives D_eff.  The configured lattice
diffusivity is D_lu; the interesting number is D_eff/D_lu.  A discrete Laplacian that
over-smooths shows up as ratio > 1, and running both formats on the *same* grid says
which operator smooths more.

Why 1-D: the park6 residual behaves like a smeared gas boundary layer at the particle
surface (README 8.99, audit 5.8).  A 1-D diffusion probe isolates the operator from the
geometry, the exchange book and the chemistry.

Usage (one format per process -- two Taichi solvers in one process is the documented
SIGSEGV, R60):

    python scripts/experiments/scalar_conduction_deff.py --format 3d --dl 0.1
    python scripts/experiments/scalar_conduction_deff.py --format ax --dl 0.1

Seeding (R25) is not optional here: writing TF.S / TF_S after init_simulation leaves the
populations at zero, so the field relaxes from a zeroed transport state instead of
diffusing.  Measured on an isothermal 400 K bath: one AB step gives 422.2222 K (= 400/0.9,
i.e. S 1/3 -> 10/27), and the ring case gains 3.3x in mass before settling; after seeding
the bath is conserved bitwise (400.000006 K over 40 steps).  Both run paths therefore call
the format's seeding kernel right after the S write (3D init_scalar_g_comp, ax
scalar.init_scalar_g_from_S) and print NO TEETH when they cannot.

Measured 2026-11-22 (D_eff/D_lu, 61-cell domains, sigma = 4 cells, seeded):

    flat field   dl=0.1   3D 1.0039   ax 1.0069   exact-lattice D3Q7 control 1.0038
                 dl=0.3   3D 0.9803   ax 0.9875   control 0.9746
    radial bump  dl=0.1   3D 0.8470   ax 1.0895   control 0.8303
                 dl=0.3   3D 0.7616   ax 0.9148   control 0.7603

The control is an independent numpy D3Q7 (w = [1/4, 1/8 x6]) run on the same initial
condition, so the flat-field row says the operator is right and the sub-unity values in the
radial row are the estimator's geometric bias, not over-smoothing.

Exit 0 on success, 2 when the growth is below the fit's own noise floor (NO TEETH).
"""
import argparse
import sys

import numpy as np

T0 = 400.0
AMP = 50.0
NOISE_VAR = 1.0e-4          # lattice^2; below this the sigma^2 growth is not measurable


def bump(nz, centre, sigma):
    """Gaussian temperature bump in K, uniform over the transverse directions."""
    k = np.arange(nz, dtype=np.float64)
    return AMP * np.exp(-0.5 * ((k - centre) / sigma) ** 2)


def bump_moment(planes):
    """Centre of mass and second moment of the bump (weights = excess over the bath).

    Weighting by the cell COUNT is wrong here: the bath far from the bump would dominate
    and the second moment would then *fall* as the bump spreads (measured: 118 -> 28 on a
    plain diffusion run).  The excess over the uniform bath is the diffusing quantity, so
    the moments are taken over it and normalised by its own total.
    """
    w = np.clip(planes - T0, 0.0, None)
    tot = float(w.sum())
    if not tot > 0.0:
        raise SystemExit("NO TEETH: the bump has vanished (total excess <= 0)")
    z = np.arange(w.size, dtype=np.float64)
    mu = float((w * z).sum() / tot)
    var = float((w * (z - mu) ** 2).sum() / tot)
    return mu, var


def ring_radii(nxy, centre=None):
    """Cell-centre radius (in cells) from the centre of an nxy x nxy plane."""
    c = 0.5 * nxy if centre is None else float(centre)
    ax = np.arange(nxy, dtype=np.float64) + 0.5
    xx, yy = np.meshgrid(ax - c, ax - c, indexing="ij")
    return np.sqrt(xx * xx + yy * yy)


def ring_excess(nxy, r0, sigma, centre=None):
    """Gaussian ring of temperature excess in K, uniform along z."""
    r = ring_radii(nxy, centre)
    return AMP * np.exp(-0.5 * ((r - r0) / sigma) ** 2)


def ring_moment(field, radius):
    """Centre and second moment of a ring (weights = excess over the bath)."""
    w = np.clip(field - T0, 0.0, None)
    tot = float(w.sum())
    if not tot > 0.0:
        raise SystemExit("NO TEETH: the ring has vanished (total excess <= 0)")
    mu = float((w * radius).sum() / tot)
    var = float((w * (radius - mu) ** 2).sum() / tot)
    return mu, var


def fit_deff(times, variances):
    """Least-squares sigma^2 = s0 + 2*D_eff*t; returns (D_eff, s0)."""
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(variances, dtype=np.float64)
    tm = t - t.mean()
    slope = float(np.sum(tm * (v - v.mean())) / np.sum(tm * tm))
    # intercept of sigma^2 = s0 + slope*t.  The 0.5 that turns the slope into D_eff must
    # NOT appear here: it made the printed sigma2_0 read 19.7 instead of 16.0.
    return 0.5 * slope, float(v.mean() - slope * t.mean())


def report(fmt, dl, times, variances, centres, steps, mode="planar", vmax=None, axis="z"):
    print("")
    print("t, sigma2, centre")
    for t, v, c in zip(times, variances, centres):
        print(f"{t:8d} {v:16.8e} {c:10.4f}")
    if len(times) < 3:
        print("NO TEETH: fewer than three samples")
        return 2
    growth = variances[-1] - variances[0]
    if growth <= NOISE_VAR:
        print(f"NO TEETH: sigma2 grew by {growth:.3e} lattice^2 (floor {NOISE_VAR:.1e})")
        return 2
    d_eff, s0 = fit_deff(times, variances)
    ratio = d_eff / dl if dl else float("nan")
    early = (variances[1] - variances[0]) / (2.0 * (times[1] - times[0]))
    late = (variances[-1] - variances[-2]) / (2.0 * (times[-1] - times[-2]))
    print("")
    print(f"RESULT format={fmt} mode={mode} axis={axis} dl={dl:.6g} steps={steps} "
          f"samples={len(times)}")
    if vmax is not None:
        print(f"  max |v| = {vmax:.3e} lattice (a flow would mean this is not pure conduction)")
    print(f"  sigma2_0={s0:.6f} sigma2_end={variances[-1]:.6f} growth={growth:.6f}")
    print(f"  D_eff={d_eff:.8e} D_eff/D_lu={ratio:.6f}")
    print(f"  window slopes: early={early:.8e} late={late:.8e} "
          f"(early/late={early / late if late else float('nan'):.4f})")
    drift = max(abs(c - centres[0]) for c in centres)
    print(f"  centre drift max={drift:.4f} cells")
    if mode == "planar" and drift > 0.5:
        print("NO TEETH: the bump drifted; this is not pure conduction")
        return 2
    if mode in ("ring", "diag"):
        print("  (ring/diag mode: the mean coordinate drifts by geometry, so drift is not a veto;"
              " compare D_eff/D_lu ACROSS formats, not to 1.0)")
    return 0


def run_3d(args):
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=True)
    from LBM.LBM3D import LBM3DSolver as Solver
    from LBM.util.flag import BC, STREAMING_MODEL

    ring = args.mode == "ring"
    diag = args.mode == "diag"
    nz = args.nz
    nxy = (2 * args.radius + 1) if ring else args.nxy
    model = None if args.streaming == "aa" else STREAMING_MODEL.AB
    s = Solver(X=float(nxy), Y=float(nxy), Z=float(nz), dx=1.0, dt=1.0, isThermal=True,
               streaming_model=model)
    s.visco[None] = 0.01
    s.set_fluid_thermal_diff(args.dl)
    s.set_TF_BCs([BC.zeroGradient] * 6)
    s.set_TS_BCs([BC.zeroGradient] * 6)
    s.init_simulation()
    s.set_fluid_Trange([T0 - 200.0, T0 + 400.0])
    s.set_solid_Trange([T0 - 200.0, T0 + 400.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.TS.S.fill(0.0)

    arr = np.zeros((nxy, nxy, nz), dtype=np.float32)
    axis = args.axis
    if ring or diag:
        if ring:
            coord = ring_radii(nxy)
            coord0 = args.r0
        else:
            ax = np.arange(nxy, dtype=np.float64) + 0.5
            c = 0.5 * nxy
            xx, yy = np.meshgrid(ax - c, ax - c, indexing="ij")
            coord = (xx + yy) / np.sqrt(2.0)
            coord0 = 0.0
        excess = AMP * np.exp(-0.5 * ((coord - coord0) / args.sigma) ** 2)
        arr[:, :, :] = ((T0 + excess - s.TF.v_ref) / s.TF.v_scale)[:, :, None]
    else:
        n_axis = nxy if axis in ("x", "y") else nz
        prof = (T0 + bump(n_axis, 0.5 * n_axis, args.sigma) - s.TF.v_ref) / s.TF.v_scale
        if axis == "x":
            arr[:, :, :] = prof[:, None, None]
        elif axis == "y":
            arr[:, :, :] = prof[None, :, None]
        else:
            arr[:, :, :] = prof[None, None, :]
    s.TF.S.from_numpy(arr)
    # The populations are seeded by init_kernel from S *as it was then*; AB never re-seeds them
    # (only the AA branch calls init_scalar_g_comp at tLattice == 0). Without this the field is
    # driven by stale populations: measured a uniform 400 K bath jumping to 422.2 K after one
    # step, and the ring gaining 3.3x its mass.
    if hasattr(s, "init_scalar_g_comp"):
        s.init_scalar_g_comp()
        print("  (seeded populations from S via init_scalar_g_comp)")
    else:
        print("  NO TEETH: this solver has no init_scalar_g_comp; the IC never enters the populations")

    def moments():
        a = s.TF.S.to_numpy().astype(np.float64)
        field = s.TF.v_ref + a * s.TF.v_scale
        if ring or diag:
            return ring_moment(field.mean(axis=2), coord)
        if axis == "x":
            return bump_moment(field.mean(axis=(1, 2)))
        if axis == "y":
            return bump_moment(field.mean(axis=(0, 2)))
        return bump_moment(field.mean(axis=(0, 1)))

    times, variances, centres = [], [], []
    t = 0
    times.append(0)
    mu, var = moments()
    centres.append(mu)
    variances.append(var)
    while t < args.steps:
        step = min(args.chunk, args.steps - t)
        for _ in range(step):
            s.step()
        t += step
        mu, var = moments()
        times.append(t)
        centres.append(mu)
        variances.append(var)
    vmax = float(np.abs(s.v.to_numpy()).max())
    return report("3d", args.dl, times, variances, centres, args.steps, args.mode,
                  vmax=vmax, axis=args.axis)


def run_ax(args):
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=True)
    from LBM.LBM_ax import LBM2DAxialSolver as Solver
    from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

    ring = args.mode == "ring"
    nz = 4 if ring else args.nz
    nr = (args.radius + 1) if ring else args.nr
    s = Solver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
               isThermal=True, streaming_model=STREAMING_MODEL.AB)
    s.set_BC(0, BC_FLOW.axis)
    for face in (1, 2, 3):
        s.set_BC(face, BC_FLOW.wall)
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
    s.set_fluid_thermal_diff(args.dl)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_fluid_Trange([T0 - 200.0, T0 + 400.0])
    s.set_solid_Trange([T0 - 200.0, T0 + 400.0])
    s.TS_S.fill(0.0)

    arr = np.zeros((nr, nz), dtype=np.float32)
    if ring:
        # ax has no transverse axis: the profile is a function of the cell-centred radius
        radius = np.arange(nr, dtype=np.float64) + 0.5
        prof = T0 + AMP * np.exp(-0.5 * ((radius - args.r0) / args.sigma) ** 2)
    else:
        prof = T0 + bump(nz, 0.5 * nz, args.sigma)
    s_prof = (prof - s.TF_v_ref) / s.TF_v_scale
    if ring:
        arr[:, :] = s_prof[:, None]
    else:
        arr[:, :] = s_prof[None, :]
    s.TF_S.from_numpy(arr)
    # ax keeps the same hazard as 3D: S written after init_simulation only reaches the transport
    # field if the populations are re-seeded from it. The ax counterpart of init_scalar_g_comp is
    # init_scalar_g_from_S (LBM_ax/_step_sources.py:1874).
    seed = getattr(s, "init_scalar_g_from_S", None)
    if seed is None:
        # ax composes the scalar step as solver.scalar (AxialEvolution.__init__ sets self.scalar);
        # LBM2DAxialSolver inherits AxialEvolution, so the attribute is on the solver itself.
        inner = getattr(s, "scalar", None)
        seed = getattr(inner, "init_scalar_g_from_S", None)
    if seed is None:
        raise SystemExit(
            "NO TEETH: no init_scalar_g_from_S reachable on the ax solver; "
            "the IC never enters the populations"
        )
    seed()
    print("  (seeded populations from S via init_scalar_g_from_S)")

    def moments():
        a = s.TF_S.to_numpy().astype(np.float64)
        field = s.TF_v_ref + a * s.TF_v_scale
        if ring:
            return ring_moment(field.mean(axis=1), radius)
        return bump_moment(field.mean(axis=0))

    times, variances, centres = [], [], []
    t = 0
    times.append(0)
    mu, var = moments()
    centres.append(mu)
    variances.append(var)
    while t < args.steps:
        step = min(args.chunk, args.steps - t)
        for _ in range(step):
            s.step()
        t += step
        mu, var = moments()
        times.append(t)
        centres.append(mu)
        variances.append(var)
    vmax = float(np.abs(s.v.to_numpy()).max())
    return report("ax", args.dl, times, variances, centres, args.steps, args.mode,
                  vmax=vmax, axis="z" if not ring else "r")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=("3d", "ax"), required=True)
    p.add_argument("--dl", type=float, default=0.1,
                   help="target lattice diffusivity D_lu (dx = dt = 1)")
    p.add_argument("--nz", type=int, default=100, help="cells along the diffusion axis")
    p.add_argument("--nxy", type=int, default=8, help="3D transverse cells (uniform => no flux)")
    p.add_argument("--nr", type=int, default=9, help="ax radial rows (uniform => no flux)")
    p.add_argument("--streaming", choices=("aa", "ab"), default="aa",
                   help="3D streaming model (AA is the solver default; park6 legs run AB)")
    p.add_argument("--mode", choices=("planar", "ring", "diag"), default="planar",
                   help="planar: 1-D bump along --axis; ring: axisymmetric ring in r;"
                        " diag: 3D field varying along x+y (oblique gradient)")
    p.add_argument("--axis", choices=("x", "y", "z"), default="z",
                   help="3D planar mode: diffusion direction (ax ignores it)")
    p.add_argument("--sigma", type=float, default=3.0, help="initial bump width in cells")
    p.add_argument("--r0", type=float, default=12.0, help="ring mode: initial ring radius in cells")
    p.add_argument("--radius", type=int, default=30, help="ring mode: wall radius in cells")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--chunk", type=int, default=50, help="steps between samples")
    args = p.parse_args(argv)
    if args.chunk <= 0 or args.steps <= 0:
        print("--chunk and --steps must be positive", file=sys.stderr)
        return 2
    if args.format == "3d":
        return run_3d(args)
    return run_ax(args)


if __name__ == "__main__":
    sys.exit(main())
