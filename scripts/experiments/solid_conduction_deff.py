"""Measure the effective diffusivity of the SOLID thermal operator (ax vs 3D).

The gas operator was measured in `scalar_conduction_deff.py` (audit 5.10: both formats agree to
0.4 % on a flat field).  This probe does the same for the solid field TS: a Gaussian temperature
bump inside a uniform solid diffuses in 1-D, `sigma^2(t) = sigma^2(0) + 2*D_eff*t` in lattice
units, and the ratio D_eff/D_lu says whether the two solid operators smooth at the same rate.

Why this is the last unmeasured candidate for the park6 residual: `equalx` (audit 5.13) shows that
at matched conversion 3D's core is 19-25 K COLDER than ax's while its shell is as hot or hotter.
The core is inert and heated only by solid conduction from the shell, so a stiffer or softer
solid operator moves exactly that number.  park6's heat flow is radial, so `--mode ring` is the
relevant one (ax runs a radial finite-volume closure there, 3D runs a stair-stepped D3Q7).

Isolation: `rhos = 0` switches the gas-solid exchange off in both formats (the gate is
`solid > 0 and rhos > tol`), radiation is off by default, there is no chemistry and v = 0.

Usage (one format per process -- two Taichi solvers in one process is the documented SIGSEGV, R60):

    python scripts/experiments/solid_conduction_deff.py --format 3d --mode ring --dl 0.1
    python scripts/experiments/solid_conduction_deff.py --format ax --mode ring --dl 0.1

Both run paths seed the TF/TS g_comp populations from S after writing it (3D
`init_scalar_g_comp`, ax `init_scalar_g_from_S`) and print NO TEETH when they cannot --
writing S after `init_simulation` without reseeding leaves the transport driven by stale
populations (R25 read side; measured 400 K -> 422.2 K in one step on the gas probe).

Exit 0 on success, 2 when the growth is below the fit's own noise floor (NO TEETH).
"""
import argparse
import sys

import numpy as np

T0 = 400.0
AMP = 50.0
NOISE_VAR = 1.0e-4          # lattice^2; below this the sigma^2 growth is not measurable


def bump(n_axis, centre, sigma):
    k = np.arange(n_axis, dtype=np.float64)
    return AMP * np.exp(-0.5 * ((k - centre) / sigma) ** 2)


def moment(profile):
    w = np.clip(np.asarray(profile, dtype=np.float64) - T0, 0.0, None)
    tot = float(w.sum())
    if not tot > 0.0:
        raise SystemExit('NO TEETH: the bump has vanished (total excess <= 0)')
    z = np.arange(w.size, dtype=np.float64)
    mu = float((w * z).sum() / tot)
    var = float((w * (z - mu) ** 2).sum() / tot)
    return mu, var


def ring_radii(nxy):
    c = 0.5 * nxy
    ax = np.arange(nxy, dtype=np.float64) + 0.5
    xx, yy = np.meshgrid(ax - c, ax - c, indexing='ij')
    return np.sqrt(xx * xx + yy * yy)


def ring_moment(field, radius):
    w = np.clip(np.asarray(field, dtype=np.float64) - T0, 0.0, None)
    tot = float(w.sum())
    if not tot > 0.0:
        raise SystemExit('NO TEETH: the ring has vanished (total excess <= 0)')
    mu = float((w * radius).sum() / tot)
    var = float((w * (radius - mu) ** 2).sum() / tot)
    return mu, var


def fit_deff(times, variances):
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(variances, dtype=np.float64)
    tm = t - t.mean()
    slope = float(np.sum(tm * (v - v.mean())) / np.sum(tm * tm))
    # the 0.5 that turns the slope into D_eff must not appear in the intercept (gas-probe bug)
    return 0.5 * slope, float(v.mean() - slope * t.mean())


def report(fmt, dl, times, variances, centres, steps, mode, vmax=None):
    print('')
    print('t, sigma2, centre')
    for t, v, c in zip(times, variances, centres):
        print('%8d %16.8e %10.4f' % (t, v, c))
    if len(times) < 3:
        print('NO TEETH: fewer than three samples')
        return 2
    growth = variances[-1] - variances[0]
    if growth <= NOISE_VAR:
        print('NO TEETH: sigma2 grew by %.3e lattice^2 (floor %.1e)' % (growth, NOISE_VAR))
        return 2
    d_eff, s0 = fit_deff(times, variances)
    ratio = d_eff / dl if dl else float('nan')
    early = (variances[1] - variances[0]) / (2.0 * (times[1] - times[0]))
    late = (variances[-1] - variances[-2]) / (2.0 * (times[-1] - times[-2]))
    print('')
    print('RESULT format=%s mode=%s dl=%.6g steps=%d samples=%d'
          % (fmt, mode, dl, steps, len(times)))
    if vmax is not None:
        print('  max |v| = %.3e lattice (a flow would mean this is not pure conduction)' % vmax)
    print('  sigma2_0=%.6f sigma2_end=%.6f growth=%.6f' % (s0, variances[-1], growth))
    print('  D_eff=%.8e D_eff/D_lu=%.6f' % (d_eff, ratio))
    print('  window slopes: early=%.8e late=%.8e (early/late=%.4f)'
          % (early, late, (early / late) if late else 0.0))
    drift = max(abs(c - centres[0]) for c in centres)
    print('  centre drift max=%.4f cells' % drift)
    if mode == 'planar' and drift > 0.5:
        print('NO TEETH: the bump drifted; this is not pure conduction')
        return 2
    if mode == 'ring':
        print('  (ring mode: the mean coordinate drifts by geometry, so drift is not a veto;'
              'compare D_eff/D_lu ACROSS formats, not to 1.0)')
    return 0


def _seed_or_die(seed, what):
    if seed is None:
        raise SystemExit('NO TEETH: no ' + what + ' reachable; the IC never enters the populations')
    seed()
    print('  (seeded populations from S via ' + what + ')')


def run_3d(args):
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=True)
    from LBM.LBM3D import LBM3DSolver as Solver
    from LBM.util.flag import BC, STREAMING_MODEL

    ring = args.mode == 'ring'
    nz = args.nz
    nxy = (2 * args.radius + 1) if ring else args.nxy
    s = Solver(X=float(nxy), Y=float(nxy), Z=float(nz), dx=1.0, dt=1.0, isThermal=True,
               streaming_model=STREAMING_MODEL.AB)
    s.visco[None] = 0.01
    s.set_solid_thermal_diff(args.dl)
    s.set_TF_BCs([BC.zeroGradient] * 6)
    s.set_TS_BCs([BC.zeroGradient] * 6)
    s.init_simulation()
    s.set_fluid_Trange([T0 - 200.0, T0 + 400.0])
    s.set_solid_Trange([T0 - 200.0, T0 + 400.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    # uniform solid, no gas-solid exchange (gate: solid > 0 and rhos > tol)
    s.solid.fill(1.0)
    s.rhos.fill(0.0)
    s.TF.S.fill((T0 - s.TF.v_ref) / s.TF.v_scale)

    arr = np.zeros((nxy, nxy, nz), dtype=np.float32)
    if ring:
        coord = ring_radii(nxy)
        excess = AMP * np.exp(-0.5 * ((coord - args.r0) / args.sigma) ** 2)
        arr[:, :, :] = ((T0 + excess - s.TS.v_ref) / s.TS.v_scale)[:, :, None]
    else:
        n_axis = nxy if args.axis in ('x', 'y') else nz
        prof = (T0 + bump(n_axis, 0.5 * n_axis, args.sigma) - s.TS.v_ref) / s.TS.v_scale
        if args.axis == 'x':
            arr[:, :, :] = prof[:, None, None]
        elif args.axis == 'y':
            arr[:, :, :] = prof[None, :, None]
        else:
            arr[:, :, :] = prof[None, None, :]
    s.TS.S.from_numpy(arr)
    _seed_or_die(getattr(s, 'init_scalar_g_comp', None), 'init_scalar_g_comp')

    def moments():
        a = s.TS.S.to_numpy().astype(np.float64)
        field = s.TS.v_ref + a * s.TS.v_scale
        if ring:
            return ring_moment(field.mean(axis=2), coord)
        if args.axis == 'x':
            return moment(field.mean(axis=(1, 2)))
        if args.axis == 'y':
            return moment(field.mean(axis=(0, 2)))
        return moment(field.mean(axis=(0, 1)))

    times, variances, centres = [], [], []
    times.append(0)
    mu, var = moments()
    centres.append(mu)
    variances.append(var)
    t = 0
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
    return report('3d', args.dl, times, variances, centres, args.steps, args.mode,
                  vmax=vmax)


def run_ax(args):
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=True)
    from LBM.LBM_ax import LBM2DAxialSolver as Solver
    from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

    ring = args.mode == 'ring'
    nz = 4 if ring else args.nz
    nr = (args.radius + 1) if ring else args.nr
    s = Solver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
               isThermal=True, streaming_model=STREAMING_MODEL.AB)
    s.set_BC(0, BC_FLOW.axis)
    for face in (1, 2, 3):
        s.set_BC(face, BC_FLOW.wall)
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.set_solid_thermal_diff(args.dl)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    s.set_fluid_Trange([T0 - 200.0, T0 + 400.0])
    s.set_solid_Trange([T0 - 200.0, T0 + 400.0])
    s.solid.fill(1.0)
    s.rhos.fill(0.0)
    s.TF_S.fill((T0 - s.TF_v_ref) / s.TF_v_scale)

    arr = np.zeros((nr, nz), dtype=np.float32)
    if ring:
        radius = np.arange(nr, dtype=np.float64) + 0.5
        prof = T0 + AMP * np.exp(-0.5 * ((radius - args.r0) / args.sigma) ** 2)
        s_prof = (prof - s.TS_v_ref) / s.TS_v_scale
        arr[:, :] = s_prof[:, None]
    else:
        prof = T0 + bump(nz, 0.5 * nz, args.sigma)
        s_prof = (prof - s.TS_v_ref) / s.TS_v_scale
        arr[:, :] = s_prof[None, :]
    s.TS_S.from_numpy(arr)
    seed = getattr(s, 'init_scalar_g_from_S', None)
    if seed is None:
        inner = getattr(s, 'scalar', None)
        seed = getattr(inner, 'init_scalar_g_from_S', None)
    _seed_or_die(seed, 'init_scalar_g_from_S')

    def moments():
        a = s.TS_S.to_numpy().astype(np.float64)
        field = s.TS_v_ref + a * s.TS_v_scale
        if ring:
            return ring_moment(field.mean(axis=1), radius)
        return moment(field.mean(axis=0))

    times, variances, centres = [], [], []
    times.append(0)
    mu, var = moments()
    centres.append(mu)
    variances.append(var)
    t = 0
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
    return report('ax', args.dl, times, variances, centres, args.steps, args.mode,
                  vmax=vmax)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--format', choices=('3d', 'ax'), required=True)
    p.add_argument('--dl', type=float, default=0.1,
                   help='target lattice diffusivity D_lu (dx = dt = 1)')
    p.add_argument('--nz', type=int, default=100, help='cells along the diffusion axis')
    p.add_argument('--nxy', type=int, default=8, help='3D transverse cells (uniform => no flux)')
    p.add_argument('--nr', type=int, default=9, help='ax radial rows (uniform => no flux)')
    p.add_argument('--mode', choices=('planar', 'ring'), default='ring',
                   help='planar: 1-D bump along --axis; ring: axisymmetric ring in r')
    p.add_argument('--axis', choices=('x', 'y', 'z'), default='z',
                   help='3D planar mode: diffusion direction (ax ignores it)')
    p.add_argument('--sigma', type=float, default=3.0, help='initial bump width in cells')
    p.add_argument('--r0', type=float, default=12.0, help='ring mode: initial ring radius in cells')
    p.add_argument('--radius', type=int, default=30, help='ring mode: wall radius in cells')
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--chunk', type=int, default=50, help='steps between samples')
    args = p.parse_args(argv)
    if args.chunk <= 0 or args.steps <= 0:
        print('--chunk and --steps must be positive', file=sys.stderr)
        return 2
    if args.format == '3d':
        return run_3d(args)
    return run_ax(args)


if __name__ == '__main__':
    sys.exit(main())
