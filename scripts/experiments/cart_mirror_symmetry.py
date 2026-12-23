"""Do the 2D and 3D Cartesian solvers lose mirror symmetry?  Two probes, run twice each.

WHY A REFLECTION, AND WHY TWO PROBES
A mirror is the sharpest form of "is this implementation direction-blind": mirror the WHOLE
case and the mirrored run's field, flipped back, must reproduce the first one.  The ax solver
failed exactly this on (its z-face closure rebuilt the wrong population trio when
the inlet sat on the `up` face), which is why the same instrument is now pointed at the
Cartesian formats.

PROBE A -- PERIODIC BOX, INTERNALLY SYMMETRIC STATE (`--probe periodic`)
All six (four in 2D) faces periodic, and the initial state is made EXACTLY invariant under
every axis reflection by construction: rho, and the two transverse velocity components, are
symmetrised about the axis, and the axial component is ANTIsymmetrised (the mirror of a
velocity vector flips the component along the mirror normal -- getting that wrong reports
`2*u` as "asymmetry", a mistake already made once in the ax instrument).  No BC is involved,
so what this measures is the streaming index arithmetic, the periodic wrap, the collision and
the macro recovery -- and it measures all axes at once, because the state is invariant under
all of them.

PROBE B -- DRIVEN DUCT (`--probe duct`)
One axis carries inlet/outlet, the two transverse axes carry walls, u_lu = 0.02.  Two things
are read from it:
  * the AXIAL mirror: run the same duct with the inlet on the other face and the velocity
    component negated, then flip it back.  This is the BC-dispatch test -- the ax-F1 analogue
    (is the inlet/outlet closure keyed on the face, or on the BC type?).
  * the TRANSVERSE mirror, internally: a duct with a wall on both transverse faces IS
    reflection-symmetric as a configuration, and a uniform initial state is symmetric, so the
    transverse asymmetry must stay at round-off.  No second run needed.

WHAT IS PRINTED
`eta_axis` = max over cells of |f - mirror_axis(f)| with the correct component signs,
normalised by the field's own peak, at several checkpoints.  Round-off is ~1e-7 in f32;
anything at 1e-3 or above is structural.  Activity counters are printed beside it so a
"perfectly symmetric" reading cannot be an inert solver.

ASCII output only (Windows console is GBK).  CPU arch only (2D/3D Taichi JIT is slow enough
without competing for the GPU).
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

ROOT_STR = __file__
AXES = {0: "x(left/right)", 1: "y(down/up)", 2: "z(forward/back)"}


def _init_ti(fp64=False):
    import taichi as ti
    # offline_cache=True: 3D NEBB compiles a kernel per (face, BC type) template pair and
    # recompiling all of them per process turned a 10-step probe into a >10-minute one.
    ti.init(arch=ti.cpu, default_fp=(ti.f64 if fp64 else ti.f32),
            cpu_max_num_threads=1, offline_cache=True)


def _read(s, dim):
    rho = np.asarray(s.rho.to_numpy(), dtype=np.float64)
    v = np.asarray(s.v.to_numpy(), dtype=np.float64)
    rho = np.squeeze(rho)
    v = np.squeeze(v)
    return rho, v


def _mirror_delta(rho, v, axis):
    """|state - mirror_axis(state)| with the velocity component along `axis` negated."""
    rm = np.flip(rho, axis=axis)
    vm = np.flip(v, axis=axis).copy()
    vm[..., axis] *= -1.0
    d = np.abs(rho - rm)
    dv = np.abs(v - vm)
    return float(d.max()), float(dv.max())


def _peak(rho, v):
    return max(float(np.abs(v).max()), float(np.abs(rho - 1.0).max()), 1e-30)


def _symmetrise(rho, v, axes):
    """Make the state exactly invariant under the reflection in each of `axes`."""
    rho = np.asarray(rho, dtype=np.float64).copy()
    v = np.asarray(v, dtype=np.float64).copy()
    for ax in axes:
        rm = np.flip(rho, axis=ax)
        rho = 0.5 * (rho + rm)
        vac = np.flip(v[..., ax], axis=ax)
        v[..., ax] = 0.5 * (v[..., ax] - vac)          # antisymmetric
        for other in range(v.shape[-1]):
            if other == ax:
                continue
            vv = v[..., other]
            v[..., other] = 0.5 * (vv + np.flip(vv, axis=ax))
    return rho, v


def _build(dim, shape, bcs, nu, v_bc=None, rho_bc=None, name="mirror", fp64=False,
           bc_model="NEE"):
    _init_ti(fp64)
    if dim == 2:
        from LBM.LBM2D import LBM2DSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
        nx, ny = shape
        s = LBM2DSolver(float(nx), float(ny), 1, 1.0, 1.0, name,
                        False, False, False, False,
                        streaming_model=STREAMING_MODEL.AB,
                        collision_model=COLLISION_MODEL.BGK)
    else:
        from LBM.LBM3D import LBM3DSolver
        from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
        nx, ny, nz = shape
        s = LBM3DSolver(float(nx), float(ny), float(nz), 1.0, 1.0, name,
                        isThermal=False, isChemical=False, isPoro=False,
                        isRadiation=False, streaming_model=STREAMING_MODEL.AB,
                        collision_model=COLLISION_MODEL.BGK)
    for f, bc in enumerate(bcs):
        s.set_BC(f, bc)
    s.set_viscosity(nu)
    # The boundary MODEL is what selects the closure family: NEE has one outflow rule for
    # everything, NEBB is the Zou-He / bounce-back trio reconstruction -- the ax-F1 shape
    # lived in the tri-based Zou-He path, so both models have to be run.
    from LBM.util.flag import BC_MODEL
    s.boundary_condition_model = BC_MODEL[bc_model]
    for f, vec in (v_bc or {}).items():
        s.set_v_BC_value(f, vec)
    for f, r in (rho_bc or {}).items():
        s.set_rho_BC_value(f, r)
    s.init_simulation()
    return s


def _seed(s, dim, rho, v):
    import taichi as ti
    shape = rho.shape
    if dim == 2:
        s.rho.from_numpy(np.ascontiguousarray(rho[..., None], dtype=np.float32))
        s.v.from_numpy(np.ascontiguousarray(v[..., None, :], dtype=np.float32))
    else:
        s.rho.from_numpy(np.ascontiguousarray(rho, dtype=np.float32))
        s.v.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
    s.init_kernel()
    return ti


def probe_periodic(dim, shape, steps, nu, amp, checkpoints, fp64=False):
    from LBM.util.flag import BC_FLOW
    n_face = 4 if dim == 2 else 6
    s = _build(dim, shape, (BC_FLOW.periodic,) * n_face, nu, name=f"per{dim}",
               fp64=fp64)
    rng = np.random.default_rng(20261008)
    rho = 1.0 + amp * rng.standard_normal(shape)
    v = amp * rng.standard_normal(tuple(shape) + (3,))
    axes = tuple(range(dim))
    rho, v = _symmetrise(rho, v, axes)
    _seed(s, dim, rho, v)
    print(f"  periodic box {shape}  nu_lu={nu}  amp={amp}  {steps} steps  "
          f"fp={'f64' if fp64 else 'f32'}  "
          f"(state exactly reflection-invariant by construction)")
    out = {}
    t0 = time.perf_counter()
    for n in range(1, steps + 1):
        s.step()
        if n in checkpoints or n == steps:
            r, vv = _read(s, dim)
            pk = _peak(r, vv)
            row = []
            for ax in axes:
                dr, dv = _mirror_delta(r, vv, ax)
                row.append(max(dr, dv) / pk)
                out.setdefault(f"eta_{ax}", []).append(max(dr, dv) / pk)
            print(f"    {n:5d}  " + "  ".join(
                f"eta_{AXES[ax].split('(')[0]}={e:.3e}" for ax, e in zip(axes, row))
                + f"   peak|v|={np.abs(vv).max():.5f}  "
                  f"abs_asym={max(row)*pk:.3e}  [{time.perf_counter()-t0:.0f} s]")
            sys.stdout.flush()
    return out, s


def _dux_flux(v, axis, dim, plane, n_axis):
    """Through-flow: the axial velocity summed over one plane.

    `plane` is explicit because the plane ADJACENT TO THE INLET is index 1 in the forward
    arm and n-2 in the reversed one: using index 1 for both (the first version of this
    function did) measures the outflow plane in the reversed arm and prints it as the inlet
    flux -- a one-sided measurement of exactly the kind the mirror test is supposed to catch.
    """
    idx = [slice(None)] * dim
    idx[axis] = plane
    return float(v[tuple(idx) + (axis,)].sum())


def probe_duct(dim, shape, steps, nu, u_in, checkpoints, fp64=False, bc_model="NEE",
               axis=0):
    """One axis driven, transverse walls, and the axial mirror run beside it."""
    from LBM.util.flag import BC_FLOW
    n_face = 4 if dim == 2 else 6
    pair = (2 * axis, 2 * axis + 1)       # FACE indices of the driven axis
    n_axis = shape[axis]
    trans_axes = [a for a in range(dim) if a != axis]
    shots = {}
    for arm, reverse in (("fwd", False), ("rev", True)):
        bcs = [BC_FLOW.wall] * n_face
        vec = [0.0, 0.0, 0.0]
        if reverse:
            # `BC_FLOW.outlet` is what `app.py` maps the config string "outlet"/"outlet_pressure"
            # onto.  Passing the enum `BC_FLOW.outlet_pressure` directly -- as an earlier
            # version did -- has no entry in `_FLOW_BC_PRESETS`, so the flags stay at their
            # `BC.periodic` default and the face falls through to the model's generic outflow
            # rule: a different closure than any config produces.
            bcs[pair[0]], bcs[pair[1]] = BC_FLOW.outlet, BC_FLOW.inlet
            vec[axis] = -u_in
            v_bc = {pair[1]: vec}
        else:
            bcs[pair[0]], bcs[pair[1]] = BC_FLOW.inlet, BC_FLOW.outlet
            vec[axis] = u_in
            v_bc = {pair[0]: vec}
        s = _build(dim, shape, tuple(bcs), nu, v_bc=v_bc,
                   rho_bc={pair[0]: 1.0, pair[1]: 1.0}, name=f"duct{dim}{arm}",
                   fp64=fp64, bc_model=bc_model)
        _seed(s, dim, np.ones(shape), np.zeros(tuple(shape) + (3,)))
        plane_in = (n_axis - 2) if reverse else 1
        print(f"  duct {shape} arm={arm}  driven axis={AXES[axis]}  "
              f"faces=({bcs[pair[0]]},{bcs[pair[1]]})  model={bc_model}  "
              f"transverse axes={trans_axes} (wall)  u_lu={u_in}  "
              f"fp={'f64' if fp64 else 'f32'}  {steps} steps")
        t0 = time.perf_counter()
        shots[arm] = {}
        for n in range(1, steps + 1):
            s.step()
            if n in checkpoints or n == steps:
                r, vv = _read(s, dim)
                shots[arm][n] = (r.copy(), vv.copy())
                row = []
                for ax in trans_axes:
                    dr, dv = _mirror_delta(r, vv, ax)
                    row.append(max(dr, dv) / _peak(r, vv))
                q_in = _dux_flux(vv, axis, dim, plane_in, n_axis)
                q_mid = _dux_flux(vv, axis, dim, n_axis // 2, n_axis)
                nominal = u_in * float(np.prod([shape[a] for a in trans_axes]))
                print(f"    {n:5d}  transverse eta: " + "  ".join(
                    f"{AXES[ax].split('(')[0]}={e:.3e}" for ax, e in zip(trans_axes, row))
                    + f"   Q(inlet-adj)/nom={q_in/nominal:+.4f}"
                      f"   Q(mid)/nom={q_mid/nominal:+.4f}"
                      f"   peak|v|={np.abs(vv).max():.5f}"
                      f"  [{time.perf_counter()-t0:.0f} s]")
                sys.stdout.flush()
    print(f"  AXIAL MIRROR (fwd vs flipped rev, the component along the axis negated) "
          f"[model {bc_model}]:")
    print("    steps    max|drho|    max|dv|      peak      eta/peak")
    for n in sorted(set(shots["fwd"]) & set(shots["rev"])):
        rf, vf = shots["fwd"][n]
        rr, vr = shots["rev"][n]
        rm = np.flip(rr, axis=axis)
        vm = np.flip(vr, axis=axis).copy()
        vm[..., axis] *= -1.0
        dr = float(np.abs(rf - rm).max())
        dv = float(np.abs(vf - vm).max())
        pk = _peak(rf, vf)
        print(f"    {n:5d}   {dr:.3e}   {dv:.3e}   {pk:.5f}    {max(dr, dv)/pk:.3e}")
    return shots


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, choices=(2, 3), default=2)
    ap.add_argument("--probe", choices=("periodic", "duct", "both"), default="both")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--nu", type=float, default=0.02)
    ap.add_argument("--amp", type=float, default=0.02)
    ap.add_argument("--u", type=float, default=0.02)
    ap.add_argument("--fp64", action="store_true",
                    help="run in double precision: round-off scales with the precision, a "
                         "structural asymmetry does not")
    ap.add_argument("--bc-model", default="NEE", choices=("NEE", "NEBB", "ES",
                                                          "REGULARIZED", "BOUZIDI"),
                    help="boundary closure family; NEBB is the Zou-He/bounce-back trio "
                         "reconstruction, which is where the ax defect lived")
    ap.add_argument("--axis", type=int, default=0, choices=(0, 1, 2),
                    help="driven axis of the duct probe (0=x, 1=y, 2=z).  The x axis alone "
                         "is not a test: the 3D NEBB opposite-population table is wrong on "
                         "the y-hi and z-hi faces and correct on x")
    ap.add_argument("--shape", default="",
                    help="override the box, e.g. 8,4,4")
    args = ap.parse_args()
    if args.dim == 2:
        shape = (24, 16)
        steps = args.steps or 200
    else:
        shape = (12, 6, 6)
        steps = args.steps or 100
    if args.shape:
        shape = tuple(int(v) for v in args.shape.split(","))
        if len(shape) != args.dim:
            raise SystemExit(f"--shape needs {args.dim} sizes, got {shape}")
    check = tuple(sorted({1, 2, 5, 10, 50, 100, 200, 400} & set(range(1, steps + 1)))) \
        + (steps,) if steps > 1 else (1,)
    print(f"MIRROR PROBE  dim={args.dim}  shape={shape}  nu_lu={args.nu}  "
          f"{steps} steps  CPU arch  fp={'f64' if args.fp64 else 'f32'}")
    if args.probe in ("periodic", "both"):
        probe_periodic(args.dim, shape, steps, args.nu, args.amp, check,
                       fp64=args.fp64)
    if args.probe in ("duct", "both"):
        probe_duct(args.dim, shape, steps, args.nu, args.u, check, fp64=args.fp64,
                   bc_model=args.bc_model, axis=args.axis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
