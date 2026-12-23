"""Role: split the solid-phase energy input of a parked pyrolysis leg into the
radiative band source and the LTNE gas exchange, at one checkpoint frame, in
total and (optionally) per depth band.

Callers: ``scripts/experiments/particle_delta_decomp.py`` users chasing a
cross-format heating-rate gap; audit 5.130.

The two channels below are the only external energy inputs to the solid phase in
park6 (no solid>=1 cells -> the interface half-cell channel of B1 never runs,
see audit 5.76.9):

    q_rad[i]  = eps * sigma * (rad_surface[i] / dx) * (Tamb^4 - T^4)      [W/m^3]
    P_exch    = sum_i  exchangeCoef[i] * exchangeSurface[i] * (Tf - Ts) * V[i]

``q_rad`` is exactly ``common/_thermal_base.py::solid_radiation`` (lines 339-357),
and the band dose is folded into ``rad_surface`` by ``app.py:2281-2304`` before it
is stored, so ``eps`` multiplies the whole solid energy input at once.  That is why
an ``eps = 0`` twin cannot isolate where the dose lands (audit 5.130.5), and why the
per-depth split below only quotes ``P_rad`` as the exogenous term: ``P_exch`` is the
``Tf - Ts`` feedback, so per-band ``net`` follows the temperature profile, not the
dose (audit 5.130.7).

The exchange column is the *undamped* product; the kernel damps it with
``analytic_exchange_heat`` (``common/_thermal_base.py:119``), so P_exch is an
upper bound on the magnitude.  Both formats share the damping, so the
cross-format difference is unaffected.

Usage:

    python scripts/experiments/solid_power_parts.py \
        --leg 3d1=runs/_chord783/ckpt/step_0060000.npz:3d:1.0e-3 \
        --leg ax1=runs/_axchord783/ckpt/step_0060000.npz:ax:1.0e-3 \
        --pair 3d1:ax1

    # per depth band (centre and radius come from the case geometry)
    python scripts/experiments/solid_power_parts.py \
        --leg 3d1=runs/_chord783/ckpt/step_0060000.npz:3d:1.0e-3 \
        --centre 0.0265,0.0265,0.150 --radius 0.0127 --depth-bins
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

V_REF = 250.0
V_SCALE = 2050.0
SIGMA = 5.670374419e-8
CP_SOLID = 1800.0      # J/(kg K), park6 wood (OF solidThermophysicalProperties)
RHO_MATRIX = 1050.0    # kg/m^3, single material (the bed density is rhos = solid*RHO_MATRIX)
C_SOLID = 1.134e6     # J/(m^3 K) at rhos = 630; kept for the depth table of the old book
TAMB = 783.0
DEFAULT_DEPTH_BINS = (0.0, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 6e-3, 9e-3, 12.5e-3)


def no_teeth(msg: str) -> None:
    print(f"NO TEETH: {msg}")
    raise SystemExit(2)


def volumes(fmt: str, shape: tuple[int, ...], dx: float) -> np.ndarray:
    if fmt == "3d":
        return np.full(shape, dx ** 3)
    if fmt != "ax":
        no_teeth(f"unknown format {fmt!r}; use 3d or ax")
    nr, nz = shape
    r = (np.arange(nr, dtype=float) + 0.5) * dx
    return (2.0 * np.pi * r * dx * dx)[:, None] * np.ones((nr, nz))


def radii(fmt: str, shape: tuple[int, ...], dx: float,
          centre: tuple[float, float, float]) -> np.ndarray:
    cx, cy, cz = centre
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx, dtype=float) + 0.5) * dx
        y = (np.arange(ny, dtype=float) + 0.5) * dx
        z = (np.arange(nz, dtype=float) + 0.5) * dx
        gx, gy, gz = np.meshgrid(x, y, z, indexing="ij")
        return np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2)
    nr, nz = shape
    r = (np.arange(nr, dtype=float) + 0.5) * dx
    z = (np.arange(nz, dtype=float) + 0.5) * dx
    return np.sqrt(r[:, None] ** 2 + (z[None, :] - cz) ** 2)


def parts(path: str, fmt: str, dx: float,
          depth_args: tuple[tuple[float, float, float], float, tuple[float, ...]] | None,
          tamb: float = TAMB, eps_udf: str | None = None
          ) -> dict[str, object]:
    d = np.load(path, allow_pickle=False)
    need = ("solid", "TS_S", "TF_S", "TS_radiation_surface", "TS_emissivity",
            "TS_exchangeCoef", "TS_exchangeSurface")
    missing = [k for k in need if k not in d.files]
    if missing:
        no_teeth(f"{path} misses {missing}")
    sol = np.asarray(d["solid"], dtype=float)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
    tf = V_REF + V_SCALE * np.asarray(d["TF_S"], dtype=float)
    rad = np.asarray(d["TS_radiation_surface"], dtype=float)
    emis = np.asarray(d["TS_emissivity"], dtype=float)
    coef = np.asarray(d["TS_exchangeCoef"], dtype=float)
    surf = np.asarray(d["TS_exchangeSurface"], dtype=float)
    # Emissivity source.  The axisymmetric chain applies epsilon as a UDF AT SOURCE TIME
    # (LBM_ax/_step_sources.py::_emissivity_local) and leaves TS_emissivity at its seed
    # value, while the 3D chain refreshes the FIELD each step -- so reading the field
    # gives eps = 1.0 on an ax frame whose case runs emissivityUdf.  That single
    # difference produced the phantom 7.4 % P_rad gap (audit 5.277 / OI-66).
    eps_src = "field"
    if eps_udf is not None:
        from LBM.common._udf import compile_expression

        _fn, np_fn = compile_expression(eps_udf, ["T"])
        raw = np.asarray(np_fn(ts), dtype=float)
        # a constant expression ("0.5") evaluates to a 0-d array; broadcast it so the
        # uniform-field warning and the per-band split keep working
        emis = np.full(ts.shape, float(raw)) if raw.ndim == 0 else raw
        eps_src = "udf:" + eps_udf
    elif (np.any(rad > 0)
          and float(np.ptp(emis[rad > 0])) < 1e-9
          and abs(float(emis[rad > 0].mean()) - 1.0) < 1e-9):
        print("WARN " + path + ": TS_emissivity is uniform 1.0 -- if this case runs "
              "emissivityUdf the ax chain applies eps(T) at source time and leaves the "
              "field at 1.0; pass --eps-udf EXPR or P_rad is read with eps = 1 "
              "(audit 5.277)", file=sys.stderr)
    vol = volumes(fmt, sol.shape, dx)
    # The stored excess enthalpy must use the BED capacity cp*rhos (the FV operator's
    # `cap_raw`).  A frame carries `rhos` = solid*rho_matrix, so the older
    # `C_SOLID*solid*vol` form understated every energy by 1/solid = 1.667 on park6
    # (audit 5.145: the early-time budget only closes after this correction).
    rho_s = (np.asarray(d["rhos"], dtype=float) if "rhos" in d.files
             else RHO_MATRIX * sol)
    q_rad = emis * SIGMA * (rad / dx) * (tamb ** 4 - ts ** 4)
    p_rad = q_rad * vol
    p_exch = coef * surf * (tf - ts) * vol
    w = rad * vol
    wsum = float(w.sum())
    out: dict[str, object] = {
        "t": float(d["t"]),
        "P_rad": float(p_rad.sum()),
        "P_exch": float(p_exch.sum()),
        "sum_radV": wsum,
        "T_rad": float((w * ts).sum() / wsum) if wsum > 0 else float("nan"),
        "E": float(np.sum(CP_SOLID * rho_s * vol * (ts - 305.0))),
        "mass": float(np.sum(rho_s * vol)),
        "C_tot": float(np.sum(CP_SOLID * rho_s * vol)),
        "eps_mean": float(emis[rad > 0].mean()) if np.any(rad > 0) else float("nan"),
        "eps_src": eps_src,
    }
    if depth_args is not None:
        centre, radius, bins = depth_args
        depth = radius - radii(fmt, sol.shape, dx, centre)
        net = p_rad + p_exch
        v_solid = sol * vol
        rows: list[tuple[str, int, float, float, float, float]] = []
        m = depth < 0.0
        rows.append(("<0 (partial/outside)", int(m.sum()), float(v_solid[m].sum()),
                     float(p_rad[m].sum()),
                     float(p_exch[m].sum()), float(net[m].sum())))
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (depth >= lo) & (depth < hi)
            if not np.any(m):
                continue
            rows.append((f"{lo * 1e3:.2f}-{hi * 1e3:.2f} mm", int(m.sum()),
                         float(v_solid[m].sum()), float(p_rad[m].sum()),
                         float(p_exch[m].sum()), float(net[m].sum())))
        out["depth_rows"] = rows
        out["depth_sum"] = float(sum(r[4] for r in rows))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=PATH:FMT:DX", help="checkpoint frame")
    ap.add_argument("--pair", action="append", default=[],
                    metavar="A:B", help="print the B - A difference")
    ap.add_argument("--centre", default=None,
                    metavar="X,Y,Z", help="particle centre [m], enables depth mode")
    ap.add_argument("--radius", type=float, default=None,
                    help="particle radius [m] for depth = radius - |x - centre|")
    ap.add_argument("--depth-bins", action="store_true",
                    help="also print the per depth band split")
    ap.add_argument("--tamb", type=float, default=TAMB,
                    help=f"furnace temperature [K] (default {TAMB}, the 783 K battery)")
    ap.add_argument("--eps-udf", default=None, metavar="EXPR",
                    help="emissivity formula of T (the case emissivityUdf); needed when "
                         "the frame TS_emissivity field is not maintained (ax)")
    args = ap.parse_args()
    depth_args = None
    if args.depth_bins:
        if args.centre is None or args.radius is None:
            no_teeth("--depth-bins needs --centre and --radius")
        try:
            centre = tuple(float(v) for v in args.centre.split(","))
        except ValueError:
            no_teeth(f"bad --centre {args.centre!r}")
        if len(centre) != 3:
            no_teeth("--centre needs three comma separated values")
        depth_args = (centre, float(args.radius), DEFAULT_DEPTH_BINS)
    out: dict[str, dict[str, object]] = {}
    for spec in args.leg:
        label, _, rest = spec.partition("=")
        if not _ or rest.count(":") != 2:
            no_teeth(f"--leg needs LABEL=PATH:FMT:DX, got {spec!r}")
        path, fmt, dxs = rest.split(":")
        try:
            dx = float(dxs)
        except ValueError:
            no_teeth(f"bad dx in {spec!r}")
        r = parts(path, fmt, dx, depth_args, tamb=args.tamb, eps_udf=args.eps_udf)
        out[label] = r
        print(f'{label:6s} t={r["t"]:8.4f} P_rad={r["P_rad"]:+8.4f} W '
              f'P_exch={r["P_exch"]:+8.4f} W '
              f'net={r["P_rad"] + r["P_exch"]:+8.4f} W '
              f'E={r["E"]:9.3f} J m_s={r["mass"]:.6e} kg C_tot={r["C_tot"]:.4f} J/K '
              f'sum_radV={r["sum_radV"]:.6e} T_rad={r["T_rad"]:7.2f} K '
              f'eps={r["eps_mean"]:.4f} [{r["eps_src"]}]')
        rows = r.get("depth_rows")
        if rows:
            print("  depth band            cells   V_solid [m3]  P_rad [W]  P_rad/V_s [W/m3]"
                  "  P_exch [W]   net [W]")
            for name, n, vs, pr, pe, pn in rows:
                dens = pr / vs if vs > 0 else float("nan")
                print(f"  {name:20s} {n:6d}  {vs:.4e}  {pr:+9.3f}  {dens:+11.3e}"
                      f"  {pe:+9.3f}  {pn:+9.3f}")
            print(f"  SUM of bins = {r['depth_sum']:+8.4f} W   "
                  f"(domain {r['P_rad'] + r['P_exch']:+8.4f} W)")
    for pair in args.pair:
        a, _, b = pair.partition(":")
        if a not in out or b not in out:
            no_teeth(f"--pair {pair!r} names an unknown leg")
        A, B = out[a], out[b]
        na = float(A["P_rad"]) + float(A["P_exch"])
        dnet = (float(B["P_rad"]) + float(B["P_exch"])) - na
        pct = 100.0 * dnet / na if na else float("nan")
        rad_pct = 100.0 * (float(B["P_rad"]) / float(A["P_rad"]) - 1.0) if A["P_rad"] else float("nan")
        e_pct = 100.0 * (float(B["E"]) / float(A["E"]) - 1.0)
        print(f'{a} vs {b}: dP_rad={float(B["P_rad"]) - float(A["P_rad"]):+.4f} W '
              f'({rad_pct:+.2f} %)  '
              f'dP_exch={float(B["P_exch"]) - float(A["P_exch"]):+.4f} W  '
              f'd(net)={dnet:+.4f} W ({pct:+.2f} %)  '
              f'dE={float(B["E"]) - float(A["E"]):+.3f} J ({e_pct:+.3f} %)  '
              f'dTrad={float(B["T_rad"]) - float(A["T_rad"]):+.2f} K')
    return 0


if __name__ == "__main__":
    sys.exit(main())
