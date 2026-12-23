"""Role: Prototype three D3Q7 scalar formulations and decide which one keeps solid enthalpy
`sum(C*T)` across a capacity step.

Callers: tests/core/test_enthalpy_moment_prototype.py; design record audit 5.47/5.48/5.49.

Why a numpy prototype: audit 5.45 shows the shipped solver drifts `sum(cp*rhos*T)` by 4 J on a
10x capacity step (closed domain, no sources, no flow), because the D3Q7 populations carry
TEMPERATURE as their moment: collide+stream conserves `sum(T)` exactly, which is not `sum(C*T)`
once C varies. Before touching 88 Taichi sites (audit 5.48) the algebra is settled here, on the
same closed periodic box:

  temperature          populations carry T;        conserves sum(T)      -> drifts sum(C*T)
  enthalpy             populations carry m = C*T;  conserves sum(C*T)   -> but adds a
                       spurious face flux k*T*grad(ln C), because it diffuses the moment
                       instead of the conductive flux
  enthalpy_corrected   enthalpy moment MINUS that spurious flux; conserves sum(C*T) and
                       recovers C*dT/dt = div(k*grad T)

The periodic steady state makes the difference falsifiable without any reference solver: with
no forcing and periodic ends the only admissible steady state is uniform T, so the conserved
quantity fixes its value exactly -- `E0/sum(C)` for the two enthalpy modes, `mean(T0)` for the
temperature mode.
"""

import argparse

import numpy as np

W = np.array([1.0 / 4.0] + [1.0 / 8.0] * 6)
E = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
MODES = ("temperature", "enthalpy", "enthalpy_corrected")


def omega(k, c, dx, dt):
    """D3Q7 relaxation for the diffusivity of the carried moment, `D = k/C`."""
    d_lu = k / c * dt / dx ** 2
    return 1.0 / (4.0 * d_lu + 0.5)


def collide_stream(g, m, om):
    """BGK collide towards `W*m` then stream; the moment `m` is carried, never the temperature."""
    out = np.zeros_like(g)
    for q in range(7):
        gp = g[q] - om * (g[q] - W[q] * m)
        out[q] = np.roll(gp, shift=tuple(int(v) for v in E[q]), axis=(0, 1, 2))
    return out


def capacity_flux(m, c, k, dx):
    """Rate `k*T*grad(ln C)` per unit volume that a moment-carrying D3Q7 adds by itself.

    Carrying `m = C*T` makes the solver diffuse the moment, so it recovers
    `dm/dt = div(D*grad m)` with `D = k/C`, i.e. `div(k*grad T) + div(k*T*grad ln C)`. The second
    term is not physics, it is the difference between diffusing enthalpy and dividing a
    conductive flux by a capacity. Subtracting this face flux keeps the operator honest, and the
    face sum is antisymmetric, so `sum(m)` stays conserved to round-off.
    """
    t = m / c
    rate = np.zeros_like(m)
    for axis in range(3):
        c_hi = np.roll(c, -1, axis=axis)
        t_hi = np.roll(t, -1, axis=axis)
        t_face = 0.5 * (t + t_hi)
        flux = k * t_face * (np.log(c_hi) - np.log(c)) / dx
        rate += (flux - np.roll(flux, 1, axis=axis)) / dx
    return rate


def fixture(n=8, ratio=10.0, dx=1.0e-3):
    """Capacity step halfway along z, linear temperature ramp along the same axis.

    The step and the gradient MUST share an axis: broadcasting them onto different axes makes
    the step never cross the gradient and every mode then looks conservative (first version of
    this probe reported rel = 2.6e-16 for both).
    """
    z = (np.arange(n) + 0.5) * dx
    c_hot = 600.0 * 1800.0
    c1 = np.where(z < 0.5 * n * dx, c_hot / ratio, c_hot)
    t1 = 305.0 + 2.0e4 * z
    c = np.broadcast_to(c1[None, :, None], (n, n, n)).copy()
    t = np.broadcast_to(t1[None, :, None], (n, n, n)).copy()
    return c, t


def run(n=8, steps=400, ratio=10.0, dx=1.0e-3, dt=1.0e-3, k=0.2, mode="temperature"):
    """Return `(e0, e1, rel, t_min, t_max, t_steady)` for one formulation."""
    if mode not in MODES:
        raise ValueError("unknown mode %r; expected one of %s" % (mode, MODES))
    c, t = fixture(n, ratio, dx)
    om = omega(k, c, dx, dt)
    m = t if mode == "temperature" else c * t
    g = W[:, None, None, None] * m[None]
    e0 = float(np.sum(c * t))
    t_steady = float(np.sum(c * t) / np.sum(c)) if mode != "temperature" else float(np.mean(t))
    for _ in range(steps):
        g = collide_stream(g, m, om)
        m = np.sum(g, axis=0)
        if mode == "enthalpy_corrected":
            m = m - dt * capacity_flux(m, c, k, dx)
        t = m if mode == "temperature" else m / c
    e1 = float(np.sum(c * t))
    return e0, e1, (e1 - e0) / e0, float(t.min()), float(t.max()), t_steady


def compare_fv(n=64, dt=2.0e-4, t_end=10.0, ratio=10.0, k=0.2, sigma=4.0e-3):
    """Run all three formulations against the finite-volume face operator.

    The FV reference (`scripts/experiments/fv_solid_conduction_reference.py`) updates the
    enthalpy directly, `c_i (T_i^+ - T_i) = dt/dx^2 sum_f k_f (T_j - T_i)`, so it conserves
    `sum(C*T)` by construction; audit 5.40 shows its own conservation error is +1.5e-16. It is
    therefore the yardstick for "the operator is right", not just "the total is right".

    The bump is narrow enough (sigma 4 mm in a 64 mm box) that its tails are zero at both
    ends, so the periodic LBM and the no-flux FV chain solve the same problem.
    """
    import fv_solid_conduction_reference as fv

    dx = 1.0e-3
    steps = int(round(t_end / dt))
    x = (np.arange(n) + 0.5 - 0.5 * n) * dx
    c_hot = 600.0 * 1800.0
    c1 = np.where(x < 0.0, c_hot / ratio, c_hot)
    t1 = 700.0 + 50.0 * np.exp(-(x * x) / (2.0 * sigma * sigma))
    k_arr = np.full(n, k)
    t_fv = t1.copy()
    e_fv = fv.enthalpy(t_fv, c1, dx)
    for _ in range(steps):
        t_fv = fv.step_per_face(t_fv, c1, k_arr, dx, dt)
    fv_drift = fv.enthalpy(t_fv, c1, dx) - e_fv
    c3 = np.broadcast_to(c1[None, :, None], (1, n, 1)).copy()
    t3 = np.broadcast_to(t1[None, :, None], (1, n, 1)).copy()
    out = dict(t=steps * dt, fv_drift=fv_drift, fv_min=float(t_fv.min()),
               fv_max=float(t_fv.max()), modes={})
    for mode in MODES:
        om = omega(k, c3, dx, dt)
        m = t3 if mode == "temperature" else c3 * t3
        g = W[:, None, None, None] * m[None]
        e0 = float((c3 * t3).sum())
        for _ in range(steps):
            g = collide_stream(g, m, om)
            m = np.sum(g, axis=0)
            if mode == "enthalpy_corrected":
                m = m - dt * capacity_flux(m, c3, k, dx)
            t = m if mode == "temperature" else m / c3
        prof = t[0, :, 0]
        out["modes"][mode] = dict(
            drift_pct=(float((c3 * t).sum()) - e0) / e0 * 100.0,
            max_dev=float(np.abs(prof - t_fv).max()),
            rms=float(np.sqrt(np.mean((prof - t_fv) ** 2))),
            t_min=float(prof.min()), t_max=float(prof.max()))
    return out

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--ratio", type=float, default=10.0)
    ap.add_argument("--k", type=float, default=0.2)
    ap.add_argument("--against-fv", action="store_true",
                    help="also run the three formulations against the FV face operator")
    ap.add_argument("--fv-dt", type=float, default=2.0e-4)
    ap.add_argument("--fv-t", type=float, default=10.0)
    args = ap.parse_args(argv)
    print("n=%d steps=%d capacity ratio=%.1f" % (args.n, args.steps, args.ratio))
    print("%-20s %14s %14s %11s %9s %9s %9s"
          % ("mode", "sumCT0", "sumCT1", "rel", "T_min", "T_max", "T_steady"))
    for mode in MODES:
        e0, e1, rel, tmin, tmax, tst = run(args.n, args.steps, args.ratio, k=args.k, mode=mode)
        print("%-20s %14.6e %14.6e %+11.3e %9.3f %9.3f %9.3f"
              % (mode, e0, e1, rel, tmin, tmax, tst))
    print("T_steady = the only uniform state the conserved quantity allows: E0/sum(C) for the")
    print("two enthalpy modes, mean(T0) for the temperature mode.")
    if args.against_fv:
        res = compare_fv(dt=args.fv_dt, t_end=args.fv_t)
        print("")
        print("against fv_solid_conduction_reference.step_per_face (t=%.1f s, dt=%.1e, drift %+.1e J):"
              % (res["t"], args.fv_dt, res["fv_drift"]))
        print("FV profile %.2f..%.2f K" % (res["fv_min"], res["fv_max"]))
        print("%-20s %10s %12s %9s %9s %9s" % ("mode", "drift%", "max|dT-FV|", "rms", "T_min", "T_max"))
        for mode, row in res["modes"].items():
            print("%-20s %+10.2e %12.2f %9.2f %9.2f %9.2f"
                  % (mode, row["drift_pct"], row["max_dev"], row["rms"], row["t_min"], row["t_max"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
