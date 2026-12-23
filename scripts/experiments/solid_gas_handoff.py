"""Cross-format hand-off probes for the solid heat budget (OI-16).

Role:
    Reads one 3D checkpoint and one axial checkpoint of the same macro-TGA case and compares
    the three links of the solid heat chain that OI-16 (audit 5.70) has to separate:
      exchange : the volumetric gas/solid exchange admittance ``sum(coef*surface*V)`` [W/K]
                 and the instantaneous power it carries ``sum(coef*surface*(TF-TS)*V)`` [W];
      profile  : solid/gas temperature and remaining wood mass fraction binned by DEPTH below
                 the particle surface (volume weighted, format agnostic -- no axis assumptions);
      iface    : the gas-side half-cell conduction power across every solid>=1 face
                 (hA = 2*k_g/dx * dx^2, the B1 channel and the OI-15 series-resistance site);
      flow     : gas speed inside the particle, outside it, and the OUTWARD radial component in a
                 shell just outside the surface -- the advective heat path that differs between
                 the box and the cylinder.
    Every probe refuses to print a verdict when the requested frame is missing (exit 2, NO
    TEETH): a silent empty table would read as "no difference".
Callers:
    ``python scripts/experiments/solid_gas_handoff.py profile --leg3d runs/_fv879/ckpt --legax
    runs/_axleak_fv150 --time 150``; named by docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md
    section 5.70 and docs/devlog/2026-11/2026-11-23.md.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
TWO_PI = 6.283185307179586


def _frames(directory):
    out = []
    for path in sorted(glob.glob(os.path.join(directory, "step_*.npz"))):
        with np.load(path) as z:
            t = float(np.asarray(z["t"]).reshape(-1)[0]) if "t" in z else float("nan")
        out.append((t, path))
    return out


def _frame(directory, want_t, tol):
    frames = _frames(directory)
    if not frames:
        raise SystemExit("NO TEETH: no step_*.npz under " + directory)
    t, path = min(frames, key=lambda f: abs(f[0] - want_t))
    if abs(t - want_t) > tol:
        raise SystemExit("NO TEETH: nearest frame %.4f s, wanted %.1f (tol %.1f)" % (t, want_t, tol))
    return t, path


def _phys(arr):
    return V_REF + V_SCALE * np.asarray(arr, dtype=np.float64)


def _ring_volumes(nr, nz, dr, dz):
    r_c = (np.arange(nr) + 0.5) * dr
    return (TWO_PI * r_c * dr * dz)[:, None] * np.ones((1, nz))


def _cell_geometry(fmt, shape, dx):
    """Physical volumes and cell-centre (r, z) or (x, y, z) coordinates, in metres."""
    if fmt == "3d":
        vol = np.full(shape, dx ** 3)
        axes = [(np.arange(n) + 0.5) * dx for n in shape]
        return vol, np.meshgrid(*axes, indexing="ij")
    vol = _ring_volumes(shape[0], shape[1], dx, dx)
    r_c = ((np.arange(shape[0]) + 0.5) * dx)[:, None] * np.ones((1, shape[1]))
    z_c = (np.arange(shape[1]) + 0.5) * dx
    return vol, (r_c, z_c)


def _depth(fmt, geom, shape, dx):
    """Distance below the particle surface [m] for every cell (centroid based)."""
    if fmt == "3d":
        x, y, z = geom
        return x, y, z
    raise SystemExit("internal: 3D only")


def _load(path, keys):
    with np.load(path) as z:
        missing = [k for k in keys if k not in z]
        if missing:
            raise SystemExit("NO TEETH: %s lacks %s" % (os.path.basename(path), ", ".join(missing)))
        return {k: np.asarray(z[k]) for k in keys}


def _exchange(fmt, path, dx, tag):
    d = _load(path, ("solid", "TF_S", "TS_S", "TS_exchangeCoef", "TS_exchangeSurface"))
    solid = d["solid"].astype(np.float64)
    vol, geom = _cell_geometry(fmt, solid.shape, dx)
    live = solid > 0.0
    g = (d["TS_exchangeCoef"].astype(np.float64) * d["TS_exchangeSurface"].astype(np.float64))
    dt = (_phys(d["TF_S"]) - _phys(d["TS_S"]))
    g_l, dt_l, v_l, m_l = g[live], dt[live], vol[live], (solid * vol)[live]
    g_total = float((g_l * v_l).sum())
    q_total = float((g_l * dt_l * v_l).sum())
    dt_mean = float((dt_l * m_l).sum() / m_l.sum()) if m_l.sum() else float("nan")
    print("EXCHANGE %s: live=%d  G=sum(coef*surf*V)=%.6e W/K  dT_mass_w=%.3f K  Qvol=%.6e W"
          % (tag, int(live.sum()), g_total, dt_mean, q_total))
    if g_total > 0.0:
        depth, r_out = _depth_field(fmt, solid, geom, solid * vol)
        dep = depth[live]
        gv = (g_l * v_l)
        print("   where the admittance lives (depth below the surface):")
        for b in range(7):
            m = (dep >= b * 1e-3) & (dep < (b + 1) * 1e-3)
            if not m.any():
                continue
            print("   %5.1f-%-5.1f mm  share %6.2f %%  of live mass %6.2f %%"
                  % (b, b + 1, 100.0 * float(gv[m].sum()) / g_total,
                     100.0 * float(m_l[m].sum()) / m_l.sum()))
    return g_total, q_total


def _depth_field(fmt, solid, geom, weight):
    """Distance below the particle surface [m] for every cell, plus the outer radius."""
    w = np.where(weight > 0.0, weight, 0.0)
    total = w.sum()
    if total <= 0.0:
        raise SystemExit("NO TEETH: no live cells with positive weight")
    if fmt == "3d":
        x, y, z = geom
        cx = float((x * w).sum() / total)
        cy = float((y * w).sum() / total)
        cz = float((z * w).sum() / total)
        rad = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
    else:
        r_c, _ = geom
        zz = np.broadcast_to(geom[1][None, :], solid.shape)
        z_cm = float((zz * w).sum() / total)
        rad = np.sqrt(r_c ** 2 + (zz - z_cm) ** 2)
    live = solid > 0.0
    return (float(rad[live].max()) - rad), float(rad[live].max())

def _profile(fmt, path, dx, tag, nbins, bin_w):
    d = _load(path, ("solid", "TF_S", "TS_S", "specie_wood_S", "rhos"))
    solid = d["solid"].astype(np.float64)
    vol, geom = _cell_geometry(fmt, solid.shape, dx)
    live = solid > 0.0
    w = (solid * vol)[live]
    ts = _phys(d["TS_S"])[live]
    tf = _phys(d["TF_S"])[live]
    rhos = np.maximum(d["rhos"].astype(np.float64)[live], 1e-30)
    wood = d["specie_wood_S"].astype(np.float64)[live] / rhos
    depth, r_out = _depth_field(fmt, solid, geom, solid * vol)
    depth = depth[live]
    print("PROFILE %s: live=%d  wall radius=%.4f m  wood mf mean=%.4f"
          % (tag, int(live.sum()), r_out, float((wood * w).sum() / w.sum())))
    print("   depth[mm]  mass[g]   TS_mean   TF_mean   wood_mf")
    for b in range(nbins):
        lo, hi = b * bin_w, (b + 1) * bin_w
        m = (depth >= lo) & (depth < hi)
        if not m.any():
            continue
        print("   %5.1f-%-5.1f  %7.3f  %8.2f  %8.2f  %7.4f"
              % (lo * 1e3, hi * 1e3, 1e3 * float(w[m].sum()),
                 float((ts[m] * w[m]).sum() / w[m].sum()),
                 float((tf[m] * w[m]).sum() / w[m].sum()),
                 float((wood[m] * w[m]).sum() / w[m].sum())))

def _flow(fmt, path, dx, tag):
    d = _load(path, ("solid", "v"))
    solid = d["solid"].astype(np.float64)
    vel = d["v"].astype(np.float64)
    speed = np.sqrt((vel ** 2).sum(axis=-1))
    vol, geom = _cell_geometry(fmt, solid.shape, dx)
    live = solid > 0.0
    gas = ~live
    print("FLOW %s (LU; u[m/s] = LU*dx/dt): |u| inside mean %.4e max %.4e | outside mean %.4e max %.4e"
          % (tag, float(speed[live].mean()), float(speed[live].max()),
             float(speed[gas].mean()), float(speed[gas].max())))
    if fmt == "3d":
        x, y, z = geom
        w = (solid * vol)
        cx = float((x * w).sum() / w.sum())
        cy = float((y * w).sum() / w.sum())
        cz = float((z * w).sum() / w.sum())
        rad = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        r_out = float(rad[live].max())
        for off in (1.5e-3, 3.5e-3):
            band = gas & (np.abs(rad - (r_out + off)) < 0.5 * dx)
            er = np.stack([(x - cx) / rad, (y - cy) / rad, (z - cz) / rad], axis=-1)
            un = (vel * er).sum(axis=-1)
            print("   3D shell r=%.2f mm (%.1f mm outside): n=%d  u_out_mean %+.4e LU"
                  % ((r_out + off) * 1e3, off * 1e3, int(band.sum()), float(un[band].mean())))
        return
    r_c, _ = geom
    z_cm = None
    w = (solid * vol)
    zz = np.broadcast_to(geom[1][None, :], solid.shape)
    z_cm = float((zz * w).sum() / w.sum())
    rad = np.sqrt(r_c ** 2 + (zz - z_cm) ** 2)
    r_out = float(rad[live].max())
    for off in (1.5e-3, 3.5e-3):
        band = gas & (np.abs(rad - (r_out + off)) < 0.5 * dx)
        print("   ax shell r=%.2f mm (%.1f mm outside): n=%d  u_r_mean %+.4e  u_z_mean %+.4e LU"
              % ((r_out + off) * 1e3, off * 1e3, int(band.sum()),
                 float(vel[..., 0][band].mean()), float(vel[..., 1][band].mean())))


def _penetration(fmt, directory, dx, tag, isotherms):
    """Depth of each isotherm per frame: the FV operator must spread heat like sqrt(alpha t)."""
    frames = _frames(directory)
    if not frames:
        raise SystemExit("NO TEETH: no step_*.npz under " + directory)
    print("PENETRATION %s: %d frames under %s" % (tag, len(frames), directory))
    print("   t[s]    " + "  ".join("T>=%dK" % v for v in isotherms))
    for t, path in frames:
        d = _load(path, ("solid", "TS_S"))
        solid = d["solid"].astype(np.float64)
        vol, geom = _cell_geometry(fmt, solid.shape, dx)
        live = solid > 0.0
        w = (solid * vol)
        ts = _phys(d["TS_S"])
        if fmt == "3d":
            x, y, z = geom
            cx = float((x * w).sum() / w.sum())
            cy = float((y * w).sum() / w.sum())
            cz = float((z * w).sum() / w.sum())
            rad = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        else:
            r_c, _ = geom
            zz = np.broadcast_to(geom[1][None, :], solid.shape)
            z_cm = float((zz * w).sum() / w.sum())
            rad = np.sqrt(r_c ** 2 + (zz - z_cm) ** 2)
        r_out = float(rad[live].max())
        depth = r_out - rad
        cells = "  ".join("%7.2f" % (1e3 * float(depth[live & (ts >= v)].max()))
                          if (live & (ts >= v)).any() else "      -" for v in isotherms)
        print("  %6.1f   %s" % (t, cells))


def _gasflux(fmt, path, dx, tag, dt, rho_cp, t_ref=305.0):
    """Advective gas enthalpy crossing the particle surface -- the path audit 5.72 isolates.

    The checkpoint stores ``v`` in LATTICE units: a case whose inlet is 0.01 m/s stores
    ``v_BC = 0.025`` at ``dt/dx = 2.5 s/m``, so ``u[m/s] = v * dx / dt``.  The enthalpy flux
    needs the gas volumetric heat capacity, which is a config-derived quantity the npz does not
    carry: pass ``--rho-cp`` and the printed header records the value used, so the watt figure
    can always be re-derived (qi).
    """
    d = _load(path, ("solid", "v", "TF_S"))
    solid = d["solid"].astype(np.float64)
    vel = d["v"].astype(np.float64) * (dx / dt)
    tf = _phys(d["TF_S"])
    live = solid > 0.0
    shape = solid.shape
    ndim = 3 if fmt == "3d" else 2
    r_c = (np.arange(shape[0]) + 0.5) * dx
    n_face = 0
    dv_out = dv_in = q_out = q_in = 0.0
    for axis in range(ndim):
        for sign in (1, -1):
            src = [slice(None)] * len(shape)
            dst = [slice(None)] * len(shape)
            if sign > 0:
                src[axis] = slice(1, None)
                dst[axis] = slice(0, -1)
            else:
                src[axis] = slice(0, -1)
                dst[axis] = slice(1, None)
            nb_solid = np.ones(shape)
            nb_tf = np.zeros(shape)
            nb_solid[tuple(dst)] = solid[tuple(src)]
            nb_tf[tuple(dst)] = tf[tuple(src)]
            valid = np.zeros(shape, dtype=bool)
            valid[tuple(dst)] = True
            face = live & valid & (nb_solid <= 0.0)
            if not face.any():
                continue
            if fmt == "3d":
                area = np.full(shape, dx * dx)
            elif axis == 0:
                area = (TWO_PI * (r_c + 0.5 * sign * dx) * dx)[:, None] * np.ones((1, shape[1]))
            else:
                area = (TWO_PI * r_c * dx)[:, None] * np.ones((1, shape[1]))
            dvol = sign * vel[..., axis] * area if fmt == "3d" else sign * vel[..., axis] * area
            out = face & (dvol > 0.0)
            inn = face & (dvol < 0.0)
            n_face += int(face.sum())
            dv_out += float(dvol[out].sum())
            dv_in += float(-dvol[inn].sum())
            q_out += float((dvol[out] * (nb_tf[out] - t_ref)).sum())
            q_in += float((-dvol[inn] * (nb_tf[inn] - t_ref)).sum())
    print("GASFLUX %s: %d surface faces  rho_cp=%.1f J/(m3K)  T_ref=%.1f K  dx/dt=%.4f s/m"
          % (tag, n_face, rho_cp, t_ref, dx / dt))
    print("   outward  dV=%+.4e m3/s  dT=%+.2f K  Q=%+.4f W"
          % (dv_out, q_out / dv_out if dv_out > 0 else 0.0, rho_cp * q_out))
    print("   inward   dV=%+.4e m3/s  dT=%+.2f K  Q=%+.4f W"
          % (dv_in, q_in / dv_in if dv_in > 0 else 0.0, rho_cp * q_in))
    print("   net into particle Q=%+.4f W   (exchange probe gives the gas->solid power)"
          % (rho_cp * (q_in - q_out)))
    net = dv_in - dv_out
    if dv_out > 0.0 and abs(net) > 0.2 * dv_out:
        print("   WARNING open surface: net %.3e vs outward %.3e (ratio %.2f) -- the field is not"
              " divergence free across the staircase, so this is NOT a pyrolysis outflow"
              % (net, dv_out, abs(net) / dv_out))

def _iface(fmt, path, dx, tag, k_gases=(0.04, 0.06, 0.08), t_ref=None):
    """Gas-side half-cell conduction power across the particle surface (audit B1 / OI-15).

    The solver couples a solid>=1 face to its gas neighbour with ``hA = 2*k_g/dx * dx^2``
    (``LBM3D/_evolution.py::_solid_face_heat``, ax ``_interface_exchange_energy``), i.e. the
    gas-side half cell only.  This probe rebuilds ``sum(A*(TF_gas - TS_solid))`` over exactly
    those faces so the watt figure can be checked against a booked budget without trusting
    the kernel, and prints it for a range of gas conductivities because ``k_g`` is a
    config-derived number the checkpoint does not carry (qi).
    """
    d = _load(path, ("solid", "TF_S", "TS_S"))
    solid = d["solid"].astype(np.float64)
    tf = _phys(d["TF_S"])
    ts = _phys(d["TS_S"])
    live = solid > 0.0
    shape = solid.shape
    ndim = 3 if fmt == "3d" else 2
    r_c = (np.arange(shape[0]) + 0.5) * dx
    n_face = 0
    area_sum = 0.0
    dt_pos = dt_neg = 0.0
    for axis in range(ndim):
        for sign in (1, -1):
            src = [slice(None)] * len(shape)
            dst = [slice(None)] * len(shape)
            if sign > 0:
                src[axis] = slice(1, None)
                dst[axis] = slice(0, -1)
            else:
                src[axis] = slice(0, -1)
                dst[axis] = slice(1, None)
            nb_solid = np.ones(shape)
            nb_tf = np.zeros(shape)
            nb_solid[tuple(dst)] = solid[tuple(src)]
            nb_tf[tuple(dst)] = tf[tuple(src)]
            valid = np.zeros(shape, dtype=bool)
            valid[tuple(dst)] = True
            face = live & valid & (nb_solid <= 0.0)
            if not face.any():
                continue
            if fmt == "3d":
                area = np.full(shape, dx * dx)
            elif axis == 0:
                area = (TWO_PI * (r_c + 0.5 * sign * dx) * dx)[:, None] * np.ones((1, shape[1]))
            else:
                area = (TWO_PI * r_c * dx)[:, None] * np.ones((1, shape[1]))
            dtemp = nb_tf - ts
            n_face += int(face.sum())
            area_sum += float(area[face].sum())
            dt_pos += float((area * dtemp)[face & (dtemp > 0.0)].sum())
            dt_neg += float((area * dtemp)[face & (dtemp < 0.0)].sum())
    net = dt_pos + dt_neg
    print("IFACE %s: %d solid>=1 faces  sum A=%.4e m2  h=2*k_g/dx" % (tag, n_face, area_sum))
    print("   gas hotter  sum A*dT=%+.4e K m2" % dt_pos)
    print("   gas colder  sum A*dT=%+.4e K m2" % dt_neg)
    print("   net         sum A*dT=%+.4e K m2   (sphere surface %.4e m2 analytic)"
          % (net, 4.0 * np.pi * 0.0127 ** 2))
    for k_g in k_gases:
        print("   k_g=%.3f W/(m K) -> P=%+.4f W   (upper bound: the kernel's two-capacity"
              " denominator also damps it)" % (k_g, 2.0 * k_g / dx * net))
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("probe", choices=("exchange", "profile", "flow", "gasflux", "iface", "penetration", "all"))
    ap.add_argument("--leg3d", help="directory with 3D step_*.npz")
    ap.add_argument("--legax", help="directory with axial step_*.npz")
    ap.add_argument("--dx", type=float, default=1.0e-3, help="cell size [m]")
    ap.add_argument("--time", type=float, default=150.0, help="physical time [s]")
    ap.add_argument("--tol", type=float, default=3.0, help="frame tolerance [s]")
    ap.add_argument("--dt", type=float, default=2.5e-3, help="time step [s] (v is stored in LU)")
    ap.add_argument("--rho-cp", type=float, default=1100.0, help="gas volumetric heat capacity [J/(m3 K)]")
    ap.add_argument("--bins", type=int, default=7, help="profile shells")
    ap.add_argument("--bin-width", type=float, default=1.0e-3, help="shell width [m]")
    args = ap.parse_args(argv)
    legs = []
    for tag, directory in (("3d", args.leg3d), ("ax", args.legax)):
        if directory:
            t, path = _frame(directory, args.time, args.tol)
            print("# %s leg %s t=%.4f s" % (tag, path, t))
            legs.append((tag, path))
    if not legs:
        raise SystemExit("NO TEETH: give --leg3d and/or --legax")
    legs = [(tag, os.path.dirname(path) or ".", path) for tag, path in legs]
    probes = (("exchange", "profile", "flow", "gasflux", "iface")
               if args.probe == "all" else (args.probe,))
    for probe in probes:
        for tag, directory, path in legs:
            if probe == "exchange":
                _exchange(tag, path, args.dx, tag)
            elif probe == "profile":
                _profile(tag, path, args.dx, tag, args.bins, args.bin_width)
            elif probe == "flow":
                _flow(tag, path, args.dx, tag)
            elif probe == "gasflux":
                _gasflux(tag, path, args.dx, tag, args.dt, args.rho_cp)
            elif probe == "iface":
                _iface(tag, path, args.dx, tag)
            else:
                _penetration(tag, directory, args.dx, tag, (350, 400, 500))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


