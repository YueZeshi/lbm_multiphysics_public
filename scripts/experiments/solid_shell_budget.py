"""Per-shell solid heat budget of one checkpoint leg, from files only.

Role:
    Post-processing CLI (numpy only, no solver, no Taichi).  For one leg it reads two
    checkpoint frames, rebuilds the solid conduction divergence cell by cell with the same
    arithmetic as the face-flux operator (harmonic face conductivity, ring volumes on the
    axial grid, dx^3 on the 3D grid), then bins by distance from the particle centre and
    prints, per shell, the conduction net `P` (positive = the cell loses heat outward), the
    volumetric gas/solid exchange `ex`, the raw band-radiation weight, the stored power and
    the residual `stored + P - ex`.  A closed shell prints ~0; a shell that is fed by
    conduction but neither warms nor exchanges shows a large residual.

    Caveat (audit 5.117): `stored` divides by a CONSTANT capacity and carries no mass-loss
    term.  In a window where chemistry shrinks the solid capacity, the true identity is
    dH/dt = integral(q) + integral(T dcap/dt) and the second term is several times the first,
    so `stored` is a net number, not a heating rate.  Use this tool on no-chemistry windows
    (or with --cap-mode field --mass-term, which switches to the mid-window capacity and books
    `sum(T dcap/dt)` as a separate column so the residual is the reaction heat);
    for a global integrated balance use
    `scripts/experiments/solid_energy_closure.py`, which integrates the mass term.
Callers:
    `docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md` sections 5.90 and 5.91 quote these
    numbers; the OI-22 discriminator runs it on the same leg at two grid spacings;
    `scripts/experiments/solid_energy_closure.py` is the integrated-balance sibling.

Example:
    python scripts/experiments/solid_shell_budget.py \
        --leg runs/_fv783/ckpt:3d:0.001:0.001:0.001 \
        --leg runs/_fv783ax/ckpt:ax:0.001:0.001:0.001 \
        --leg runs/_fv783axdx05/ckpt:ax:0.0005:0.0005:0.000625
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

REF, SCALE = 250.0, 2050.0  # temperature map T = REF + SCALE * S (park6 fixtures)
C_SOLID = 1.134e6  # J/(m3 K) at rhos=630 kg/m3, cp=1800 J/(kg K)
SIGMA = 5.670374419e-8  # W/(m2 K4), Stefan-Boltzmann
CENTRE = (0.0265, 0.0265, 0.15)  # 3D box centre, m
CENTRE_Z = 0.15  # axial centre height, m


def frames(directory):
    """Return [(t, path)] sorted by time; a leg with fewer than two is not a leg."""
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "step_*.npz"))):
        with np.load(path) as z:
            out.append((float(z["t"]), path))
    return sorted(out)


def load(path):
    with np.load(path) as z:
        spec = {}
        for name in ("wood", "intermediate", "char"):
            key = "specie_%s_S" % name
            if key in z.files:
                spec[name] = np.asarray(z[key], np.float64)
        return dict(
            spec=spec,
            T=REF + SCALE * np.asarray(z["TS_S"], np.float64),
            S=np.asarray(z["solid"], np.float64),
            Tf=REF + SCALE * np.asarray(z["TF_S"], np.float64),
            coef=np.asarray(z["TS_exchangeCoef"], np.float64),
            surf=np.asarray(z["TS_exchangeSurface"], np.float64),
            rad=np.asarray(z["TS_radiation_surface"], np.float64),
            t=float(z["t"]),
        )


def k_field(a, ks, mode):
    """Conductivity field: `solid` = ks*S (host convention), `intrinsic` = the operator's.

    The face-flux operator takes its conductivity from `_effective_solid_k`, which returns the
    composition-weighted INTRINSIC value (k_wood*S_w + k_inter*S_i + k_char*S_c)/sum(S) and
    never multiplies by `solid`; `solid` reproduces what a naive host twin would compute.
    """
    S = np.clip(a["S"], 0.0, 1.0)
    if mode == "solid":
        return ks * S
    spec = a.get("spec") or {}
    if not spec:
        return np.where(S > 0.0, ks, 0.0)
    s_w = spec.get("wood", np.zeros_like(S))
    s_i = spec.get("intermediate", np.zeros_like(S))
    s_c = spec.get("char", np.zeros_like(S))
    total = s_w + s_i + s_c
    k = np.where(S > 0.0, ks, 0.0)
    pos = total > 1e-12
    k = np.where(pos, (0.2046 * s_w + 0.0936 * s_i + 0.0936 * s_c) / np.maximum(total, 1e-30), k)
    return np.where(S > 0.0, k, 0.0)


def cap_field(a, mode):
    """Volumetric heat capacity [J/(m3 K)].

    const = cp*rhos at the initial bed (wood) density -- the historical constant.
    field = sum(cp_species * S_species), which is exactly what the adapter builds as
    cap_raw (TS.volumetric_heat_capacity = cp_mix * rhos, cp_mix = sum(cp*S)/rhos).
    """
    if mode == "const":
        return np.full_like(a["T"], C_SOLID)
    spec = a["spec"]
    cap = np.zeros_like(a["T"])
    for name, cp in (("wood", 1800.0), ("intermediate", 1054.0), ("char", 1054.0),
                     ("moisture", 1000.0)):
        s = spec.get(name)
        if s is not None:
            cap = cap + cp * s
    return np.where(cap > 0.0, cap, C_SOLID)


def div3d(T, k, dx):
    """Cartesian divergence of k*grad(T); returns (P, R)."""
    nx, ny, nz = T.shape
    xs = (np.arange(nx) + 0.5) * dx - CENTRE[0]
    ys = (np.arange(ny) + 0.5) * dx - CENTRE[1]
    zs = (np.arange(nz) + 0.5) * dx - CENTRE[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    R = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    P = np.zeros(T.shape)
    area = dx * dx
    for axis in (0, 1, 2):
        Tl = np.roll(T, 1, axis=axis)
        Kl = np.roll(k, 1, axis=axis)
        kf = 2.0 * k * Kl / np.maximum(k + Kl, 1e-30)
        f = kf * area * (T - Tl) / dx
        P += f
        P -= np.roll(f, -1, axis=axis)
    return P, R


def divax(T, k, dr, dz):
    """Ring divergence with the operator face areas/volumes; returns (P, R)."""
    nr, nz = T.shape
    rc = (np.arange(nr) + 0.5) * dr
    zf = (np.arange(nz) + 0.5) * dz - CENTRE_Z
    R = np.sqrt(rc[:, None] ** 2 + zf[None, :] ** 2)
    P = np.zeros(T.shape)
    for i in range(nr - 1):
        A = 2.0 * np.pi * (i + 1) * dr * dz
        kf = 2.0 * k[i, :] * k[i + 1, :] / np.maximum(k[i, :] + k[i + 1, :], 1e-30)
        f = kf * A * (T[i + 1, :] - T[i, :]) / dr
        P[i, :] -= f
        P[i + 1, :] += f
    for j in range(nz - 1):
        A = 2.0 * np.pi * rc * dr
        kf = 2.0 * k[:, j] * k[:, j + 1] / np.maximum(k[:, j] + k[:, j + 1], 1e-30)
        f = kf * A * (T[:, j + 1] - T[:, j]) / dz
        P[:, j] -= f
        P[:, j + 1] += f
    return P, R


def damp_exchange(a, ex, cap, cp_fluid, p0, rs, step_dt):
    """Scale the linear exchange by the kernel's analytic damping factor.

    The kernel books (`common/_thermal_base.py::analytic_exchange_heat`)
        q = dT*h*dt*(1 - exp(-A))/A,  A = dt*h*(1/c_f + 1/c_s),
    so the linear product over-estimates |ex| whenever A is not small. The gas capacity
    is c_f = cp_f * rho_phys with rho_phys = P0/(R_s*T_f) (`capacityDensity: physical`).
    """
    cf = cp_fluid * p0 / (rs * np.maximum(a["Tf"], 1.0))
    h = a["coef"] * a["surf"]
    A = step_dt * h * (1.0 / np.maximum(cf, 1e-12) + 1.0 / np.maximum(cap, 1e-12))
    scale = np.where(A > 1e-3, (1.0 - np.exp(-np.minimum(A, 50.0))) / np.maximum(A, 1e-12),
                     1.0 - 0.5 * A)
    return ex * scale, float(np.mean(scale[A > 0.0])) if np.any(A > 0.0) else 1.0


def floor_loss(P, cap, inside, factor):
    """Enthalpy the operator discards in capacity-floored cells [W].

    `SolidFvConduction.book_pass` divides by the FLOORED capacity (for explicit stability),
    so a cell whose raw capacity is below `factor * max(cap)` only stores cap_raw/cap_floor of
    the conduction heat it receives. The Q4 ledger cannot see this because it also measures
    stored enthalpy with the floored capacity; a budget built from the composition can.
    """
    if factor <= 0.0 or not inside.any():
        return 0.0, 0.0, 0
    cmax = float(cap[inside].max())
    floor = factor * cmax
    floored = inside & (cap < floor)
    if not floored.any():
        return 0.0, floor, 0
    heat_in = -P[floored]
    loss = float(((1.0 - cap[floored] / floor) * heat_in).sum())
    return loss, floor, int(floored.sum())


def report(name, a, b, P, R, V, radii, st, cap, prad=None, mass=None):
    dt = b["t"] - a["t"]
    if dt <= 0.0:
        raise SystemExit("NO TEETH: dt<=0 on " + name)
    inside = (a["S"] > 0.0) | (b["S"] > 0.0)
    if not inside.any():
        raise SystemExit("NO TEETH: no solid cells on " + name)
    stored = st * cap * (b["T"] - a["T"]) * V / dt
    ex = a["coef"] * a["surf"] * (a["Tf"] - a["T"]) * V
    ex_scale = 1.0
    if a.get("damp") is not None:
        ex, ex_scale = damp_exchange(a, ex, cap, *a["damp"])
    rad = a["rad"] * V
    if prad is None:
        prad = np.zeros_like(P)
    print("%s  window t=%.2f -> %.2f s (dt=%.2f)  sum P=%.4f W" % (name, a["t"], b["t"], dt, P.sum()))
    if ex_scale != 1.0:
        print("  exchange damping: mean factor %.4f" % ex_scale)
    print("  shell mm      P[W]     ex[W]    rad_raw    rad[W]    stored[W]  res[W]   res_rad[W]")
    for i in range(len(radii) - 1):
        m = inside & (R >= radii[i]) & (R < radii[i + 1])
        v = [P[m].sum(), ex[m].sum(), rad[m].sum(), prad[m].sum(), stored[m].sum()]
        print("  %4.1f-%4.1f  %+9.3f %+9.3f %+10.3e %+9.3f %+9.3f %+9.3f %+9.3f"
              % (1e3 * radii[i], 1e3 * radii[i + 1], v[0], v[1], v[2], v[3], v[4],
                 v[4] + v[0] - v[1], v[4] + v[0] - v[1] - v[3]))
    m = inside
    v = [P[m].sum(), ex[m].sum(), rad[m].sum(), prad[m].sum(), stored[m].sum()]
    print("  TOTAL     %+9.3f %+9.3f %+10.3e %+9.3f %+9.3f %+9.3f %+9.3f"
          % (v[0], v[1], v[2], v[3], v[4], v[4] + v[0] - v[1],
             v[4] + v[0] - v[1] - v[3]))
    shares = [rad[inside & (R >= radii[i]) & (R < radii[i + 1])].sum() for i in range(len(radii) - 1)]
    total = max(sum(shares), 1e-30)
    print("  rad share per shell: " + " ".join("%.3f" % (s / total) for s in shares))
    if mass is not None:
        mt = mass
        print("  mass term = sum(T dcap/dt): solid sensible enthalpy that leaves per second")
        print("  with the pyrolysed mass.  It cancels against the drop in sum(cap*T), so the")
        print("  reaction heat is the res_rad column above (stored uses the mid-window cap).")
        print("  shell mm    mass[W]  res_rad[W]")
        for i in range(len(radii) - 1):
            m = inside & (R >= radii[i]) & (R < radii[i + 1])
            w = [mt[m].sum(), stored[m].sum(), P[m].sum(), ex[m].sum(), prad[m].sum()]
            print("  %4.1f-%4.1f  %+9.3f  %+9.3f"
                  % (1e3 * radii[i], 1e3 * radii[i + 1], w[0],
                     w[1] + w[2] - w[3] - w[4]))
        m = inside
        w = [mt[m].sum(), stored[m].sum(), P[m].sum(), ex[m].sum(), prad[m].sum()]
        print("  TOTAL     %+9.3f  %+9.3f"
              % (w[0], w[1] + w[2] - w[3] - w[4]))
    if a.get("floor_factor"):
        inside = (a["S"] > 0.0) | (b["S"] > 0.0)
        loss, floor, nfl = floor_loss(P, cap, inside, a["floor_factor"])
        print("  capacity floor: %.1f J/(m3 K), %d cells floored, loss %+.3f W"
              % (floor, nfl, loss))
        print("  res_rad + floor loss = %+.3f W" % (v[4] + v[0] - v[1] - v[3] + loss))


def self_test():
    """Both stencils must report a hot cell as outflow (positive) and conserve."""
    T = np.full((7, 7, 7), 300.0)
    T[3, 3, 3] = 400.0
    k = np.full_like(T, 1.0)
    P, _ = div3d(T, k, 0.001)
    if not (P[3, 3, 3] > 0.0 and abs(P.sum()) < 1e-9):
        raise SystemExit("SELF-TEST FAILED: 3D hot cell P=%g sum=%g" % (P[3, 3, 3], P.sum()))
    T2 = np.full((7, 7), 300.0)
    T2[3, 3] = 400.0
    k2 = np.full_like(T2, 1.0)
    P2, _ = divax(T2, k2, 0.001, 0.001)
    if not (P2[3, 3] > 0.0 and abs(P2.sum()) < 1e-9):
        raise SystemExit("SELF-TEST FAILED: ax hot cell P=%g sum=%g" % (P2[3, 3], P2.sum()))
    print("SELF-TEST OK: hot-cell outflow 3d=%+.3f ax=%+.3f W, both sums zero"
          % (P[3, 3, 3], P2[3, 3]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="per-shell solid heat budget of a checkpoint leg")
    ap.add_argument("--leg", action="append", default=[],
                    help="DIR:3d|ax:DX:DZ:DT[:KS] (KS defaults to 0.2046 W/(m K))")
    ap.add_argument("--radii", default="0,0.003,0.006,0.009,0.0125",
                    help="shell edges in m, ascending")
    ap.add_argument("--k-mode", default="intrinsic", choices=["solid", "intrinsic"],
                    help="intrinsic = the operator _effective_solid_k (3D TS.conductivity divides by rhos, "
                         "which is the bed density, so both formats are intrinsic); solid = ks*solid")
    ap.add_argument("--cap-mode", default="const", choices=["const", "field"],
                    help="const = cp*rhos at the initial bed density; field = sum(cp*S) per cell, "
                         "i.e. what the adapter builds as cap_raw")
    ap.add_argument("--mass-term", action="store_true",
                    help="book sum(T dcap/dt) separately and use the mid-window capacity for "
                         "stored, so res_full is the reaction heat (needs a --cap-mode field leg)")
    ap.add_argument("--storage-mode", default="bed", choices=["bed", "solid"],
                    help="bed = cap=cp*rhos over the cell volume (what both adapters build as cap_raw); "
                         "solid = the same capacity scaled by solid")
    ap.add_argument("--rad", action="store_true",
                    help="also book the band radiation source (needs --tamb, --emissivity)")
    ap.add_argument("--tamb", type=float, default=783.0, help="furnace T for the radiation term [K]")
    ap.add_argument("--emissivity", type=float, default=1.0, help="solid emissivity")
    ap.add_argument("--rad-frame", default="a", choices=["a", "b"],
                    help="which frame supplies T and the rad field for the radiation term "
                         "(the two give the phase-uncertainty band)")
    ap.add_argument("--floor-loss", action="store_true",
                    help="report the enthalpy lost to the capacity floor")
    ap.add_argument("--floor-factor", type=float, default=3.0e-3,
                    help="solidConductionFloorFactor used by the leg")
    ap.add_argument("--ex-damp", action="store_true",
                    help="scale the linear exchange by the kernel analytic damping")
    ap.add_argument("--cp-fluid", type=float, default=1139.0, help="gas cp [J/(kg K)]")
    ap.add_argument("--p0", type=float, default=101325.0, help="absolute pressure [Pa]")
    ap.add_argument("--rs", type=float, default=296.8, help="gas constant [J/(kg K)]")
    ap.add_argument("--self-test", action="store_true",
                    help="check the sign convention and conservation of both stencils")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.leg:
        raise SystemExit("need at least one --leg DIR:FMT:DX:DZ:DT[:KS]")
    radii = [float(x) for x in args.radii.split(",")]
    for spec in args.leg:
        parts = spec.split(":")
        if len(parts) < 5:
            raise SystemExit("leg spec needs DIR:FMT:DX:DZ:DT[:KS], got " + spec)
        directory, fmt = parts[0], parts[1]
        dx, dz = float(parts[2]), float(parts[3])
        dtt = float(parts[4])
        if dtt <= 0.0 or dx <= 0.0 or dz <= 0.0:
            raise SystemExit("leg spec needs positive DX/DZ/DT: " + spec)
        ks = float(parts[5]) if len(parts) > 5 else 0.2046
        fr = frames(directory)
        if len(fr) < 2:
            raise SystemExit("NO TEETH: need two frames in " + directory)
        a, b = load(fr[-2][1]), load(fr[-1][1])
        if args.ex_damp:
            a["damp"] = (args.cp_fluid, args.p0, args.rs, dtt)
            b["damp"] = (args.cp_fluid, args.p0, args.rs, dtt)
        k = k_field(a, ks, args.k_mode)
        if fmt == "3d":
            P, R = div3d(a["T"], k, dx)
            V = np.full(a["T"].shape, dx ** 3)
        elif fmt == "ax":
            P, R = divax(a["T"], k, dx, dz)
            rc = (np.arange(a["T"].shape[0]) + 0.5) * dx
            V = 2.0 * np.pi * rc[:, None] * dx * dz * np.ones((1, a["T"].shape[1]))
        else:
            raise SystemExit("FMT must be 3d or ax, got " + fmt)
        st = a["S"] if args.storage_mode == "solid" else np.ones_like(a["S"])
        cap_a = cap_field(a, args.cap_mode)
        cap = cap_a
        mass = None
        if args.mass_term:
            dt_win = b["t"] - a["t"]
            if dt_win <= 0.0:
                raise SystemExit("NO TEETH: dt<=0 on " + directory)
            cap_b = cap_field(b, args.cap_mode)
            cap = 0.5 * (cap_a + cap_b)
            T_mid = 0.5 * (a["T"] + b["T"])
            mass = st * T_mid * (cap_b - cap_a) * V / dt_win
        if args.floor_loss:
            a["floor_factor"] = args.floor_factor
        prad = None
        if args.rad:
            fr = b if args.rad_frame == "b" else a
            dT = fr["T"] - args.tamb
            quartic = -dT * (fr["T"] + args.tamb) * (fr["T"] ** 2 + args.tamb ** 2)
            prad = args.emissivity * SIGMA * (fr["rad"] / dx) * quartic * V
        report(os.path.basename(directory.rstrip("/\\")), a, b, P, R, V, radii, st, cap, prad,
               mass)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
