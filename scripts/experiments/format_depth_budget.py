"""Depth-resolved heat budget of one pyrolysis leg (3D box or ax cylinder).

Role:
    Answer "where did the heat go" for a single checkpoint frame instead of
    "how much" -- the 783 K 3D and ax legs store comparable energy yet their
    solid temperature profiles differ by 145 K at 4-5 mm depth (audit 5.87).
    Per depth bin the tool prints the solid temperature, the volumetric
    gas->solid exchange power, the pore-gas speed, and the band-radiation share;
    it also integrates the advective enthalpy flux through the particle surface.
Callers:
    Manual diagnosis while comparing formats; the audit 5.87 tables are its
    output.  Reads checkpoint frames only, so it never perturbs a running leg.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

VREF = 250.0
VSCALE = 2050.0
TAU_EXCHANGE = 5.7          # (rho*cp)_solid / (coef*surf), s -- audit 5.84.2
RHO_CP_GAS = 513.6          # ideal gas at 783 K: rho = 0.451, cp = 1139 J/(kg K)


def _frame(directory, time, tol):
    frames = sorted(Path(directory).glob("step_*.npz"))
    best = None
    for path in frames:
        with np.load(path) as d:
            t = float(d["t"]) if "t" in d.files else float("nan")
        if not np.isfinite(t):
            continue
        err = abs(t - time)
        if err <= tol and (best is None or err < best[0]):
            best = (err, path, t)
    if best is None:
        raise SystemExit("NO TEETH: no frame within %g s of t=%g under %s" % (tol, time, directory))
    return best[1], best[2]


def _load(path):
    out = {}
    with np.load(path) as d:
        for key in d.files:
            try:
                out[key] = np.asarray(d[key], dtype=np.float64)
            except (TypeError, ValueError):
                continue          # e.g. the format tag stored as a string
    out["t"] = float(out["t"]) if "t" in out else float("nan")
    return out


def _solid_temp(f):
    return VREF + f["TS_S"] * VSCALE


def _fluid_temp(f):
    return VREF + f["TF_S"] * VSCALE


def _geometry(fmt, shape, dx, centre, radius):
    if fmt == "3d":
        nx, ny, nz = shape
        xs = (np.arange(nx) + 0.5) * dx - centre[0]
        ys = (np.arange(ny) + 0.5) * dx - centre[1]
        zs = (np.arange(nz) + 0.5) * dx - centre[2]
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        depth = radius - np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
        vol = np.full(shape, dx ** 3)
    else:
        nr, nz = shape
        rs = (np.arange(nr) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx - centre[2]
        Ra, Zb = np.meshgrid(rs, zs, indexing="ij")
        depth = radius - np.sqrt(Ra ** 2 + Zb ** 2)
        vol = np.broadcast_to(2.0 * np.pi * rs[:, None] * dx * dx, shape).copy()
    return depth, vol


def _speed(fmt, f, dx, dt):
    v = f["v"]
    if fmt == "3d":
        return np.sqrt((v[..., 0] * dx / dt) ** 2 + (v[..., 1] * dx / dt) ** 2
                       + (v[..., 2] * dx / dt) ** 2)
    return np.sqrt((v[..., 0] * dx / dt) ** 2 + (v[..., 1] * dx / dt) ** 2)


def _advective(fmt, f, dx, dt, centre, radius):
    """Net enthalpy flux through the particle surface; >0 = enthalpy leaves the solid."""
    solid = f["solid"]
    temp = _fluid_temp(f)
    v = f["v"]
    s1 = s2 = n_faces = 0.0
    if fmt == "3d":
        area = dx * dx
        for axis in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis] = slice(0, -1)
            hi[axis] = slice(1, None)
            a, b = solid[tuple(lo)], solid[tuple(hi)]
            face = (a > 0.0) != (b > 0.0)
            if not face.any():
                continue
            n_faces += float(face.sum())
            sign = np.where(a > 0.0, 1.0, -1.0)
            vf = 0.5 * (v[tuple(lo)][..., axis] + v[tuple(hi)][..., axis]) * dx / dt
            un = vf * sign
            gas = np.where(a > 0.0, temp[tuple(hi)], temp[tuple(lo)])
            s1 += float(un[face].sum()) * area
            s2 += float((gas[face] * un[face]).sum()) * area
    else:
        nr, nz = solid.shape
        a, b = solid[:-1, :], solid[1:, :]
        face = (a > 0.0) != (b > 0.0)
        if face.any():
            n_faces += float(face.sum())
            r_face = (np.arange(nr - 1) + 1.0) * dx
            area_r = np.broadcast_to(2.0 * np.pi * r_face[:, None] * dx, a.shape)
            sign = np.where(a > 0.0, 1.0, -1.0)
            vf = 0.5 * (v[:-1, :, 0] + v[1:, :, 0]) * dx / dt
            un = vf * sign
            gas = np.where(a > 0.0, temp[1:, :], temp[:-1, :])
            s1 += float((un * area_r)[face].sum())
            s2 += float((gas * un * area_r)[face].sum())
        a, b = solid[:, :-1], solid[:, 1:]
        face = (a > 0.0) != (b > 0.0)
        if face.any():
            n_faces += float(face.sum())
            r_lo = np.arange(nr) * dx
            ring = np.pi * ((r_lo + dx) ** 2 - r_lo ** 2)
            area_z = np.broadcast_to(ring[:, None], a.shape)
            sign = np.where(a > 0.0, 1.0, -1.0)
            vf = 0.5 * (v[:, :-1, 1] + v[:, 1:, 1]) * dx / dt
            un = vf * sign
            gas = np.where(a > 0.0, temp[:, 1:], temp[:, :-1])
            s1 += float((un * area_z)[face].sum())
            s2 += float((gas * un * area_z)[face].sum())
    return n_faces, s1, s2, s2 * RHO_CP_GAS


def _bin_table(depth, vol, values, bin_w, depth_max):
    edges = np.arange(0.0, depth_max + 1e-12, bin_w)
    rows = []
    for lo in edges[:-1]:
        hi = lo + bin_w
        m = (depth >= lo) & (depth < hi)
        n = int(m.sum())
        if n == 0:
            rows.append((lo, hi, 0, float("nan")))
            continue
        w = vol[m]
        rows.append((lo, hi, n, float((values[m] * w).sum() / w.sum())))
    return rows


def report(label, fmt, directory, dx, dt, time, tol, centre, radius, bin_w, depth_max):
    path, t = _frame(directory, time, tol)
    f = _load(path)
    solid = f["solid"]
    shape = solid.shape
    depth, vol = _geometry(fmt, shape, dx, centre, radius)
    temp_s = _solid_temp(f)
    temp_f = _fluid_temp(f)
    inside = (solid > 0.0) & (depth >= 0.0)
    coef = f["TS_exchangeCoef"] if "TS_exchangeCoef" in f else np.zeros(shape)
    surf = f["TS_exchangeSurface"] if "TS_exchangeSurface" in f else np.zeros(shape)
    q_vol = coef * surf * (temp_f - temp_s) * vol
    speed = _speed(fmt, f, dx, dt)
    rad = f["TS_radiation_surface"] if "TS_radiation_surface" in f else np.zeros(shape)
    rad_w = rad * vol
    q_total = float(q_vol[inside].sum())
    rad_total = float(rad_w.sum())
    n_faces, s1, s2, p_adv = _advective(fmt, f, dx, dt, centre, radius)
    print("== %s  fmt=%s  frame=%s  t=%.4f s  cells=%d" % (label, fmt, path.name, t, int(inside.sum())))
    print("   Q_vol(total) = %+.4f W   sum(rad*V) = %.6e   surface faces = %d" % (q_total, rad_total, int(n_faces)))
    print("   advective: S1 = %+.4e m3/s   S2 = %+.4e K m3/s   P = %+.4f W (>0 leaves the solid)"
          % (s1, s2, p_adv))
    gas_mean = float((temp_f[inside] * vol[inside]).sum() / vol[inside].sum()) if inside.any() else 0.0
    spurious = abs(s1) * RHO_CP_GAS * max(gas_mean, 1.0)
    if abs(p_adv) > 0.0 and spurious > 0.1 * abs(p_adv):
        print("   NOTE advective term is NOT a budget entry: a closed surface must integrate a"
              " zero volume flux,\n"
              "        but the staircase mask leaves S1 = %+.3e m3/s; |S1|*rho*cp*T_gas = %.3f W is"
              " %.0f%% of P" % (s1, spurious, 100.0 * spurious / abs(p_adv)))
    print("")
    print("   | depth [mm] | cells | Ts [K] | Ts-Tf [K] | Q_vol [W] | share | u_pore [m/s] | rad share |")
    print("   |---|---|---|---|---|---|---|---|")
    for lo, hi, n, ts in _bin_table(depth, vol, temp_s, bin_w, depth_max):
        if n == 0:
            continue
        m = inside & (depth >= lo) & (depth < hi)
        w = vol[m]
        q = float(q_vol[m].sum())
        d_t = float(((temp_s - temp_f)[m] * w).sum() / w.sum())
        u = float((speed[m] * w).sum() / w.sum())
        r = float(rad_w[m].sum())
        print("   | %.2f-%.2f | %d | %.2f | %+.2f | %+.4f | %5.1f%% | %.3e | %5.1f%% |"
              % (1e3 * lo, 1e3 * hi, n, ts, d_t, q,
                 100.0 * q / q_total if q_total else 0.0, u,
                 100.0 * r / rad_total if rad_total else 0.0))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:FMT:DX:DT (FMT = 3d | ax)")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--centre", type=float, nargs=3, default=[0.0265, 0.0265, 0.150])
    ap.add_argument("--radius", type=float, default=0.0125)
    ap.add_argument("--bin", type=float, default=1.0e-3)
    ap.add_argument("--depth-max", type=float, default=0.013)
    args = ap.parse_args(argv)
    rc = 0
    for spec in args.leg:
        label, sep, rest = spec.partition("=")
        parts = rest.split(":")
        if not sep or len(parts) != 4:
            raise SystemExit("--leg must be LABEL=DIR:FMT:DX:DT, got %r" % spec)
        directory, fmt, dx, dt = parts[0], parts[1], float(parts[2]), float(parts[3])
        if fmt not in ("3d", "ax"):
            raise SystemExit("FMT must be 3d or ax, got %r" % fmt)
        rc |= report(label, fmt, directory, dx, dt, args.time, args.tol,
                     args.centre, args.radius, args.bin, args.depth_max)
    return rc


if __name__ == "__main__":
    sys.exit(main())
