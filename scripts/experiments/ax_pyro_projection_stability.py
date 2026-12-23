"""ax_pyro_projection_stability.py -- why does the armed volume-source projection blow up?

``basic.pyroVolumeProjection: true`` makes ``div(rho*u)`` carry the gas volume injected
this step: solve ``div(rho grad phi) = d`` with weighted Jacobi, then write
``du = grad phi`` into ``G_buffer`` in Guo's second-order form.  It is the registered
correct home for both couplings the ax pyrolysis legs are missing (the gas volume and,
per ``_io.set_pyro_projection``, the volume caliber the retired ``pyroMassSourceTCalib``
multiplier was faking).

Readings on record
(````): armed
at the family's DT = 5e-3 the leg NaNs inside t = 25 s, and it moved ``u_max`` by ~22 %
at step 0 where ``drho == 0``.  The knob's gate has no finiteness lane, so that is a new
reading rather than a documented limit.  Reproduced here on a 21x40 synthetic duct in
25 ms of steps: phi_max goes 3.5e-1 -> 1e16 -> NaN, with or without a compatible RHS.

Two candidate causes, and this tool separates them:

  (A) ILL-POSED FORMULATION.  The solve is all-Neumann (boundary indices clamp to the
      own cell), so its discrete null space is the constants and solvability needs
      sum(d) == 0.  Physically the injected volume may exceed what the stamped boundary
      flux can carry -- and a Neumann du CANNOT change the boundary flux.  Then no
      solution exists and the true fix is to leave the uncompromiseable part to the
      weakly-compressible pressure (i.e. project only the incompatible-in-space part).

  (B) A BAD ITERATIVE SOLVE.  300 weighted-Jacobi sweeps on a 21x40 grid are far from
      converged, and ``_pyro_phi`` is CARRIED OVER from the previous step rather than
      restarted -- so an unconverged/growing iterate compounds step after step.

Discriminator = ``solve`` mode: read a snapshot written by ``run`` mode, solve the SAME
discrete system EXACTLY in numpy (sparse direct), and compare ``phi_exact`` with the
``phi`` the Jacobi actually produced.  If the exact solve is bounded while the carried
iterate is 1e16, the formulation is fine and the iteration is the defect (B).  If the
exact solve is itself huge or nonexistent, it is (A) -- and the reported compatibility
residual says which.

Modes
-----
  run    drive the real step() path, one arm per process, print the ledger per step,
         optionally dump a snapshot .npz
  solve  numpy exact-reference solve of a snapshot + verdict

Arms (run mode): --arm off|on, --iters N, --zero-phi, --relax THETA,
                 --mean-free none|plain|rho

Console output is ASCII-only (Windows console is GBK; CONTRIBUTING.md).
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

# D2Q9 tables, matching LBM_ax (e9 = 3-component, azimuthal slot unused)
_E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
_W9 = np.array([4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
                1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0])


def _macro_from_G(s, nr, nz):
    """Density and velocity from the post-apply buffer, the way `ab_macro_from_G` reads."""
    G = s.G_buffer.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)[:, None]
    rho_g = G.sum(axis=2) / r
    ur = (G * _E9[:, 0]).sum(axis=2) / (r * rho_g)
    uz = (G * _E9[:, 1]).sum(axis=2) / (r * rho_g)
    return rho_g, ur, uz


def discrete_divergence(rho, ur, uz, nr, nz):
    """The SAME central-difference divergence the kernels use (clamped = Neumann).

    Everything here is (nr, nz) row-major: radial index i, axial index j.  A previous
    version of this helper built `dr[:, None] + dz[None, :]` from two arrays that were
    ALREADY 2-D, which broadcast into a (nr, nr, nz) tensor without raising -- and printed
    a nonsense "246 x |src|".  Shape discipline, not arithmetic, was the bug; the self-
    check at the end of this function is what makes that class of error loud.
    """
    ru_r, ru_z = rho * ur, rho * uz
    ip = np.minimum(np.arange(nr) + 1, nr - 1)
    im = np.maximum(np.arange(nr) - 1, 0)
    jp = np.minimum(np.arange(nz) + 1, nz - 1)
    jm = np.maximum(np.arange(nz) - 1, 0)
    dr = (ru_r[ip, :] - ru_r[im, :]) * 0.5          # dx = 1 lattice
    dz = (ru_z[:, jp] - ru_z[:, jm]) * 0.5
    out = dr + dz
    assert out.shape == (nr, nz), f"divergence shape {out.shape} != {(nr, nz)}"
    return out


def divergence_cyl(rho, ur, uz, r_field, nr, nz, dr=1.0):
    """The axisymmetric continuity book the rest of the solver keeps.

    div(rho u) = (1/r) d(r * rho * ur)/dr + d(rho * uz)/dz, discretised CONSERVATIVELY on
    the cell-centred radial grid: the face between rows i and i+1 sits at radius (i+1)*dr
    (`r_field = (i+0.5)dr`), so the radial flux carries that face radius while the cell
    volume carries r_i.  This is the operator the demand must be measured against -- the
    scalar closure (`_step_sources._radial_substep_flux_*`) books faces exactly this way.
    """
    q_r, q_z = rho * ur, rho * uz
    # Conservative cylindrical book.  The FLUX lives on the FACE, so the cell value must be
    # averaged onto it first.  The first version of this helper multiplied the CELL value by
    # the face radius, which reads 0.5 on a field whose analytic divergence is exactly 1 --
    # i.e. it cancelled the very u_r/r term this comparison exists to expose, and would have
    # let the solver look innocent.  tests/misc/test_divergence_books_are_not_the_same.py
    # now pins both helpers against closed forms before any reading from them is used.
    # Face between rows i and i+1 sits at radius (i+1)*dr; the axis face is r = 0 and the
    # outer wall face is r = nr*dr (r_field is the CELL-centred (i+0.5)*dr).
    rf = np.concatenate(([0.0], np.arange(1, nr, dtype=float) * dr, [nr * dr]))
    q_face_r = np.empty_like(q_r)
    q_face_r[:-1, :] = 0.5 * (q_r[:-1, :] + q_r[1:, :])
    q_face_r[-1, :] = q_r[-1, :]                    # wall row: nothing outside to average
    q_face_l = np.empty_like(q_r)
    q_face_l[1:, :] = 0.5 * (q_r[:-1, :] + q_r[1:, :])
    q_face_l[0, :] = q_r[0, :]                      # axis face: r = 0, carries no flux
    radial = (rf[1:nr + 1][:, None] * q_face_r - rf[0:nr][:, None] * q_face_l)         / dr / r_field[:, None]
    jp = np.minimum(np.arange(nz) + 1, nz - 1)
    jm = np.maximum(np.arange(nz) - 1, 0)
    axial = (q_z[:, jp] - q_z[:, jm]) / (2.0 * dr)
    out = radial + axial
    assert out.shape == (nr, nz), f"cylindrical divergence shape {out.shape} != {(nr, nz)}"
    return out


def jacobi_matrix(rho, nr, nz):
    """A such that A phi = d/rho is the kernel's fixed point.

    The Jacobi step is  phi_new = (sum_nb phi - d/rho) / 4, i.e. at the fixed point
    4 phi - sum_nb phi = -d/rho  =>  A phi = d/rho with A = 4 I - (neighbour sum),
    built with the SAME clamped (self-loop = Neumann) indexing as the kernel.
    Rows where the clamp gives fewer than 4 distinct neighbours are singular-ish on
    purpose; that is what the kernel actually solves, so mirror it exactly.
    """
    from scipy.sparse import lil_matrix
    n = nr * nz
    A = lil_matrix((n, n))
    for i in range(nr):
        for j in range(nz):
            k = i * nz + j
            A[k, k] = 4.0
            for ii, jj in ((min(i + 1, nr - 1), j), (max(i - 1, 0), j),
                           (i, min(j + 1, nz - 1)), (i, max(j - 1, 0))):
                A[k, ii * nz + jj] -= 1.0
    return A.tocsr()


def build(args):
    import taichi as ti
    ti.init(arch=ti.cpu)
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    nr, nz = args.nr, args.nz
    s = LBM2DAxialSolver(Lx=float(nr - 1) * args.dx, Ly=float(nz) * args.dx,
                         nz=nz, dx=args.dx, dt=args.dt,
                         isThermal=args.expansion, isChemical=False, isPoro=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.set_viscosity(args.visco)
    s.set_poro_Darcy(np.ones((nr, nz)), args.darcy)
    if args.arm == "on":
        s.set_pyro_projection(True, iters=args.iters,
                              demand=args.demand, expansion=args.expansion,
                              mobility=args.mobility)
    if args.faces == "open":
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    elif args.faces == "disk":
        # z-periodic so the field is 1-D in r and the analytic profile is exact
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    else:
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    if args.faces == "open":
        s.set_v_BC_value(2, [0.0, args.u_in, 0.0])
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.init_simulation()
    return s, nr, nz


def run(args):
    s, nr, nz = build(args)
    j0, j1 = (nz // 3, 2 * nz // 3) if args.band == "mid" else (0, nz)
    src = np.zeros((nr, nz), dtype=np.float32)
    if args.faces == "disk":
        src[:args.n_src, :] = args.src
    else:
        src[:, j0:j1] = args.src

    flow = s.flow
    calls = {"phi_before": None, "demand": None}

    def variant_solve(iters):
        # NOTE: the production step already ran the right prepare kernel for
        # `args.demand` before the injection cleared `drho`.  Re-preparing here would
        # read a zeroed source and silently judge an empty demand -- the "fixture never
        # executed the closure under test" trap this repo has paid for repeatedly.
        if args.mean_free != "none":
            d = s._pyro_demand.to_numpy().astype(np.float64)
            rr = np.maximum(s.rho.to_numpy().astype(np.float64), 1e-6)
            if args.mean_free == "plain":
                d = d - d.mean()
            else:                       # the component the operator cannot carry
                d = d - rr * (d / rr).sum() / (1.0 / rr).sum()
            s._pyro_demand.from_numpy(d.astype(np.float32))
        calls["demand"] = s._pyro_demand.to_numpy().astype(np.float64).copy()
        if args.zero_phi:
            s._pyro_phi.fill(0.0)
        calls["phi_before"] = s._pyro_phi.to_numpy().astype(np.float64).copy()
        if args.exact_solve:
            # Solve the SAME discrete system to convergence, matrix-free CG.
            # A x = 4x - sum of the four clamped neighbours; column sums vanish, so the
            # null space is the constants and the compatibility condition is sum(rhs)=0.
            from scipy.sparse.linalg import LinearOperator, cg
            ip = np.minimum(np.arange(nr) + 1, nr - 1)
            im = np.maximum(np.arange(nr) - 1, 0)
            jp = np.minimum(np.arange(nz) + 1, nz - 1)
            jm = np.maximum(np.arange(nz) - 1, 0)

            def Aop(x):
                X = x.reshape(nr, nz)
                return (4.0 * X - X[ip, :] - X[im, :] - X[:, jp] - X[:, jm]).ravel()

            rr = np.maximum(s.rho.to_numpy().astype(np.float64), 0.05)
            rhs = (s._pyro_demand.to_numpy().astype(np.float64) / rr).ravel()
            rhs = rhs - rhs.mean()
            L = LinearOperator((nr * nz, nr * nz), matvec=Aop, dtype=float)
            phi, info = cg(L, rhs, atol=1e-12, maxiter=20000)
            if info != 0:
                print(f"  CG info={info} (not converged)")
            s._pyro_phi.from_numpy((phi - phi.mean()).astype(np.float32).reshape(nr, nz))
        else:
            for _ in range(int(iters)):
                flow.ab_pyro_projection_jacobi()
                flow.ab_pyro_projection_swap()
            flow.ab_pyro_projection_zeromean()
        if args.relax != 1.0:
            p = s._pyro_phi.to_numpy().astype(np.float64)
            s._pyro_phi.from_numpy((p * args.relax).astype(np.float32))
        flow.ab_pyro_projection_apply()
        if args.diag:
            # Read the populations the projection just handed on, under BOTH books.
            # (An earlier version of this arm called a helper that had been deleted in a
            # rewrite -- dead, and silent until ruff F821 was run over scripts/ too.)
            rho_g, ur_g, uz_g = _macro_from_G(s, nr, nz)
            dc = discrete_divergence(rho_g, ur_g, uz_g, nr, nz)
            dy = divergence_cyl(rho_g, ur_g, uz_g, s.r_field.to_numpy().astype(np.float64),
                                nr, nz)
            m = src > 0
            print(f"   DIAG one step: CART div/src on source rows = "
                  f"{dc[m].mean() / src[m].mean():8.3f}   CYL = "
                  f"{dy[m].mean() / src[m].mean():8.3f}")

    experimental = (args.mean_free != "none" or args.zero_phi
                    or args.relax != 1.0 or args.exact_solve or args.diag)
    if args.arm == "on" and experimental:
        flow.ab_pyro_projection_solve_apply = variant_solve

    print(f"# arm={args.arm} faces={args.faces} iters={args.iters} zero_phi={args.zero_phi} "
          f"relax={args.relax} mean_free={args.mean_free} demand={args.demand} "
          f"expansion={args.expansion} mobility={args.mobility} "
          f"darcy={args.darcy} visco={args.visco} "
          f"dt={args.dt} src={args.src} "
          f"band={args.band} grid={nr}x{nz}")
    print("step      phi_max   sum(d)   gain   rms(d)   M_ring    rho_min  rho_max    umax")
    bad = None
    prev_dnorm = 0.0
    for k in range(1, args.steps + 1):
        s.drho.from_numpy(src)
        s.step()
        if k % args.every == 0 or k == 1:
            rho = s.rho.to_numpy().astype(np.float64)
            v = s.v.to_numpy().astype(np.float64)
            umax = float(np.max(np.hypot(v[:, :, 0], v[:, :, 1])))
            if args.arm == "on":
                phi = float(np.max(np.abs(s._pyro_phi.to_numpy())))
                d = s._pyro_demand.to_numpy().astype(np.float64)
                # sum(d), the table's `sum(d)` column.  A rho-weighted variant used to be
                # computed here and never printed; carrying an unused second ledger invites a
                # later reader to think the table has two of them.
                sd = float(d.sum())
                # RMS, not mean: a mislabelled ledger column is how a later reader
                # mis-derives "the demand equals the source".  rms(d) = src*sqrt(band
                # fraction) when the demand IS the source cell-for-cell, which is the
                # check `demand=source` passes (src 2e-5 over 13/40 columns -> 1.1402e-5).
                dnorm = float(np.sqrt(np.mean(d ** 2)))
            else:
                phi = sd = dnorm = float("nan")
            r_col = s.r_field.to_numpy().astype(np.float64)[:, None]
            M = float((rho * r_col).sum())
            gain = dnorm / prev_dnorm if prev_dnorm else float("nan")
            prev_dnorm = dnorm
            print(f"{k:5d} {phi:11.3e} {sd:9.3e} {gain:6.3f} {dnorm:9.3e} "
                  f"{M:9.4f} {rho.min():9.4f} {rho.max():8.4f} {umax:9.3e}")
            if not (np.isfinite(rho).all() and np.isfinite(v).all()):
                bad = k
                print(f"  NON-FINITE at step {k} (t={k * args.dt:.3f} s)")
                break
            if args.snap and k == args.snap:
                np.savez(args.snap_out,
                         rho=rho, v=v, demand=calls["demand"],
                         G=s.G_buffer.to_numpy().astype(np.float64),

                         phi=s._pyro_phi.to_numpy().astype(np.float64),
                         phi_before=calls["phi_before"], src=src,
                         nr=nr, nz=nz, iters=args.iters,
                         r_field=s.r_field.to_numpy().astype(np.float64))
                print(f"  snapshot -> {args.snap_out}")
    if args.faces == "disk" and np.isfinite(s.rho.to_numpy()).all():
        disk_report(s, nr, nz, src, args)
    if args.faces == "open" and np.isfinite(s.rho.to_numpy()).all():
        axial_report(s, nr, nz, src, args)
        if args.steady:
            steady_closure(s, nr, nz, src, args, args.steps)
    if args.oneshot:
        # ONE step from rest, read back through the solver's OWN macro fields.
        # Reconstructing u from `G_buffer` instead (an earlier version here) is not the
        # same quantity: `ab_macro_from_G` applies the Guo half-step and the axis geometric
        # factor `r_lu/(r_lu + tau/3)`, which near the axis is O(1/3) of the value -- so the
        # naive moment ratio printed ~743x on a CONVERGED solve (identical at 300 and 3000
        # sweeps, which is what proved the ruler rather than the solver was wrong).
        # The arm comparison is the control: run the identical fixture with the projection
        # disarmed, and the DIFFERENCE of these two readings is the projection's delivery.
        rho_m = s.rho.to_numpy().astype(np.float64)
        v_m = s.v.to_numpy().astype(np.float64)
        r_f = s.r_field.to_numpy().astype(np.float64)
        dc = discrete_divergence(rho_m, v_m[:, :, 0], v_m[:, :, 1], nr, nz)
        dy = divergence_cyl(rho_m, v_m[:, :, 0], v_m[:, :, 1], r_f, nr, nz)
        m = src > 0
        print("  ONE STEP FROM REST -- divergence of the solver's own readout, source rows:")
        print(f"    mean src            = {src[m].mean():.6e}")
        print(f"    CART book           = {dc[m].mean():.6e}   ratio {dc[m].mean()/src[m].mean():8.3f}")
        print(f"    CYL book            = {dy[m].mean():.6e}   ratio {dy[m].mean()/src[m].mean():8.3f}")
        print(f"    ring-weighted: CYL  = {(dy*r_f[:, None]).sum():.6e}"
              f"   src = {(src*r_f[:, None]).sum():.6e}")
    print(f"VERDICT run arm={args.arm} iters={args.iters} zero_phi={int(args.zero_phi)} "
          f"relax={args.relax} mean_free={args.mean_free} faces={args.faces} dt={args.dt} "
          f"-> " + (f"NON-FINITE at step {bad}" if bad
                     else f"FINITE through {args.steps} steps"))


def solve(args):
    """Which OPERATOR does the projection invert?  Measured against the injected source.

    The intended identity is: the divergence the POST-apply populations carry equals the
    source this step injected.  Read it with each candidate book -- the Cartesian central
    difference the kernels use, and the conservative cylindrical book the rest of the ax
    solver keeps (`_step_sources._radial_substep_flux_*` books faces with the FACE radius
    `i*dr`, because `r_field = (i+0.5)dr` is a CELL-centred radius).  The book that closes
    is the operator the solve actually implements.

    Sampling G_buffer after the apply, rather than the macro `rho`/`v`, is deliberate:
    those are the previous step's readout, and comparing a this-step demand against them is
    a one-phase error this repo has already paid for once (the `TS_dS` pending-source trap).
    """
    z = np.load(args.snap_in)
    nr, nz = int(z["nr"]), int(z["nz"])
    r_field = z["r_field"]
    G = z["G"]
    src = z["src"]
    r = r_field[:, None]
    rho_g = G.sum(axis=2) / r
    ur_g = (G * _E9[:, 0]).sum(axis=2) / (r * rho_g)
    uz_g = (G * _E9[:, 1]).sum(axis=2) / (r * rho_g)
    dcart = discrete_divergence(rho_g, ur_g, uz_g, nr, nz)
    dcyl = divergence_cyl(rho_g, ur_g, uz_g, r_field, nr, nz)
    scale = max(float(np.abs(src).mean()), 1e-30)
    print(f"# snapshot {args.snap_in}  grid {nr}x{nz}")
    print(f"  mean|src| over the grid = {scale:.4e}  (peak {src.max():.2e})")
    print("  divergence the POST-APPLY populations carry, against the source:")
    print(f"    CART (what the kernels solve):  mean|div-src| = "
          f"{np.abs(dcart - src).mean():.4e} = {np.abs(dcart - src).mean() / scale:6.2f} x |src|")
    print(f"    CYL  (the axisymmetric book):  mean|div-src| = "
          f"{np.abs(dcyl - src).mean():.4e} = {np.abs(dcyl - src).mean() / scale:6.2f} x |src|")
    print("  inside the source region only (where the r-term of div is not a boundary effect):")
    m = src > 0
    print(f"    CART mean|div-src|/src = "
          f"{np.abs(dcart[m] - src[m]).mean() / src[m].mean():6.2f}")
    print(f"    CYL  mean|div-src|/src = "
          f"{np.abs(dcyl[m] - src[m]).mean() / src[m].mean():6.2f}")
    print("  per-row radial profile (source rows then the first rows outside):")
    print("     i   r_i      src      div_CART   div_CYL")
    rows = np.unique(np.nonzero(m)[0])
    show = list(rows) + [int(rows[-1]) + 1, int(rows[-1]) + 2]
    for i in [x for x in show if x < nr]:
        print(f"  {i:4d} {r_field[i]:6.2f} {src[i, 0]:9.2e} "
              f"{dcart[i, 0]:10.3e} {dcyl[i, 0]:10.3e}")


def steady_closure(s, nr, nz, src, args, steps):
    """The delivery-fidelity instrument: a STEADY ring-weighted closure, not one step.

    At steady state the mass the source adds per step must equal the net outflow,

        Q_out - Q_in = sum_i r_i * src_i ,      Q = sum_i r_i * rho * u_z

    (the same 2*pi*dx^2 factor on both sides, so the ratio is the readable number), and the
    profile must be the linear ramp rho*u_z(z) = rho*u_in + src*(z - z_in).

    Why steady and not step 1: measured on this fixture, the FIRST step's inlet-stamp
    transient already carries a CYL divergence 11.3x the source with the projection
    DISARMED, so a one-step reading has no sensitivity to the quantity being tested.
    """
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)[:, None]
    qz = rho * v[:, :, 1]
    q_in = float((qz[:, 0] * r).sum())
    q_out = float((qz[:, -1] * r).sum())
    inj = float((src * r).sum())
    print(f"  STEADY CLOSURE after {steps} steps (open duct, uniform source over all rows):")
    print(f"    Q_in = {q_in:.6e}   Q_out = {q_out:.6e}   net = {q_out - q_in:.6e}")
    print(f"    injected/step (ring-weighted) = {inj:.6e}")
    print(f"    closure ratio (net / injected) = "
          f"{(q_out - q_in) / inj if inj else float('nan'):.4f}   (exact answer: 1.0000)")
    drift = abs(float(rho.max() - rho.min()))
    print(f"    rho spread = {drift:.4e}  (min {rho.min():.5f}, max {rho.max():.5f})"
          f"   rms|d| = {np.sqrt(np.mean(s._pyro_demand.to_numpy() ** 2)):.3e}")


def axial_report(s, nr, nz, src, args):
    """The well-posed closed form: a uniform source in an open duct has an EXACT answer.

    Steady axisymmetric continuity with nothing varying in z gives, per cell column,

        rho*u_z(z) = rho*u_in + mdot_per_cell * (z - z_0)        (linear ramp)

    and the ring-weighted closure is exact too: what leaves through the outlet minus what
    enters through the inlet must equal the volume injected per step,

        Q_out - Q_in = sum_i r_i * src_i            (same 2*pi*dx omitted on both sides).

    This replaces the disk fixture as the acceptance test for the projection, because the
    disk case asks for a STEADY PURELY RADIAL outflow and ax strict cannot host one: the
    outer radial face is a wall (and `lbm.bc[1]` is not even read on the strict path --
    registered in AGENTS), so no `u_r(R)` exists to compare against.  Measuring
    a radial profile there tested the fixture's transient, not the operator, which is how
    the retracted "1.77-1.98 = the factor 2" reading happened twice.
    """
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)[:, None]
    qz = (rho * v[:, :, 1])                     # rho*u_z per cell
    j0 = nz // 3                                # first source column
    expect_slope = src[:, 0]                    # mdot per column per step
    got = np.array([np.polyfit(np.arange(j0, nz), qz[i, j0:], 1)[0]
                    for i in (1, nr // 2, nr - 2)])
    print("  AXIAL RAMP (rho*u_z should rise by exactly src per column):")
    for i, g in zip((1, nr // 2, nr - 2), got):
        print(f"    row i={i:3d} r={r[i, 0]:6.2f}  slope(meas)={g:.4e}  "
              f"slope(exact)={expect_slope[i]:.4e}  ratio={g / expect_slope[i]:6.3f}")
    q_in = float((qz[:, 0] * r).sum())
    q_out = float((qz[:, -1] * r).sum())
    inj = float((src * r).sum())
    print(f"  RING-WEIGHTED CLOSURE: Q_out - Q_in = {q_out - q_in:.6e}"
          f"   injected/step = {inj:.6e}   ratio = "
          f"{(q_out - q_in) / inj if inj else float('nan'):.4f}")


def disk_report(s, nr, nz, src, args):
    """Compare the achieved radial velocity with cylindrical continuity's closed form.

    Steady, incompressible-limit, z-invariant:  (1/r) d(r u_r)/dr = mdot/rho  inside the
    source disk (radius R = r_{n_src-1}), 0 outside  =>  u_r = mdot*r/2 inside,
    u_r = mdot*R^2/(2r) outside.  If the projection's operator is the CARTESIAN one
    (no r in the radial flux), the achieved inside slope comes out 2x too large and the
    outside 1/r decay is absent -- so this single table discriminates the two operators.
    """
    rho = s.rho.to_numpy().astype(np.float64)
    v = s.v.to_numpy().astype(np.float64)
    r = s.r_field.to_numpy().astype(np.float64)
    mdot = float(src.max())                      # lattice density added per step, in disk
    R = float(r[args.n_src - 1])
    print("   i     r_i      u_r(meas)   u_r(analytic)   ratio     [disk]"
          "   rho    u_z")
    ur = v[:, :, 0].mean(axis=1)
    uz = v[:, :, 1].mean(axis=1)
    rr = rho.mean(axis=1)
    for i in range(nr):
        ana = mdot * r[i] / 2.0 if r[i] <= R else mdot * R * R / (2.0 * r[i])
        ratio = ur[i] / ana if ana != 0 else float("nan")
        print(f"  {i:3d} {r[i]:8.3f} {ur[i]:12.4e} {ana:13.4e} {ratio:9.3f}"
              f"            {rr[i]:7.4f} {uz[i]:9.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode_", nargs="?", default="run", choices=["run", "solve"])
    ap.add_argument("--faces", default="open", choices=["open", "closed", "disk"],
                    help="directed inlet/outlet z faces, a closed box, or a z-periodic "
                         "duct with a source DISK i<n_src: then the flow is purely radial "
                         "and the analytic answer is u_r = mdot*r/2 inside and "
                         "mdot*R^2/(2r) outside (cylindrical continuity). This is the "
                         "oracle that says whether the projection's operator is the "
                         "axisymmetric one or the Cartesian one.")
    ap.add_argument("--steady", action="store_true",
                    help="report the steady ring-weighted closure (the delivery-fidelity "
                         "number); needs enough steps to actually be steady")
    ap.add_argument("--oneshot", action="store_true",
                    help="after the run, report the divergence the projection handed on, "
                         "measured with both continuity books")
    ap.add_argument("--n-src", type=int, default=6, help="disk mode: source over i < n_src")
    ap.add_argument("--nr", type=int, default=21)
    ap.add_argument("--nz", type=int, default=40)
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--visco", type=float, default=0.05)
    ap.add_argument("--darcy", type=float, default=1.0)
    ap.add_argument("--u-in", type=float, default=0.02)
    ap.add_argument("--src", type=float, default=2e-5)
    ap.add_argument("--band", default="mid", choices=["mid", "all"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--arm", default="on", choices=["off", "on"])
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--zero-phi", action="store_true")
    ap.add_argument("--relax", type=float, default=1.0)
    ap.add_argument("--demand", default="residual", choices=["residual", "source"],
                    help="product arm: which RHS the projection solves for")
    ap.add_argument("--expansion", action="store_true",
                    help="product arm: add rho*(1/T)DT/Dt to the source demand")
    ap.add_argument("--mobility", action="store_true",
                    help="product arm: throttle the demand by the local Darcy capacity "
                         "1/(1+beta/2), i.e. ask the flow only for what the drag can carry. "
                         "Pair it with --darcy to see the factor bite: at --darcy 0 the "
                         "capacity is exactly 1 and this arm must read like --arm on alone.")
    ap.add_argument("--mean-free", default="none", choices=["none", "plain", "rho"])
    ap.add_argument("--exact-solve", action="store_true",
                    help="replace the 300-sweep Jacobi by a converged sparse solve of the SAME "
                         "discrete system. Discriminates 'the system is wrong' from "
                         "'the iteration is wrong': if a CONVERGED projection still blows up, "
                         "the formulation (not the solver) is at fault.")
    ap.add_argument("--diag", action="store_true",
                    help="after each apply, report what divergence the populations actually carry")
    ap.add_argument("--snap", type=int, default=0, help="dump a snapshot at this step")
    ap.add_argument("--snap-out", default="_tmp/pyro_proj_snap.npz")
    ap.add_argument("--snap-in", default="_tmp/pyro_proj_snap.npz")
    args = ap.parse_args()
    if args.mode_ == "solve":
        solve(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
