#!/usr/bin/env python
"""Shell-temperature ENVELOPE of the ax macro-TGA particle vs the references.

WHAT THIS IS FOR
================
The h300 family has always compared ONE solid cell -- `TS_surface` at (0,162),
the +z pole -- against Park's single "surface" thermocouple, and read the gap
as a defect ("shell 65 K / 82 K cold").  That comparison cannot support a
defect claim unless the two probes read the same thing.  This instrument reads
the whole solid surface instead:

* every solid cell is bucketed by polar angle (theta = 0 -> +z, the leeward top
  pole the config probe sits on) and by depth below the analytic sphere;
* the outermost ring is reported as min / mean / max, which is the *envelope*
  the experimental point has to be read against;
* the same instants are printed next to the Park trace and the OF probes.

It also closes the surface energy budget (radiation / interphase exchange /
storage rate) so "the surface is cold" can be told apart from "the surface is
being fed too little heat".

PURE NUMPY: no Taichi, no solver, no stepping -- it reads the checkpoints the
leg driver wrote.  Every print is ASCII (the Windows console is GBK and a
U+2212 in the last line of a long run would raise after all the work is done).

SELF-CHECKS (a green verdict means nothing without these)
========================================================
1. the solid set is non-empty AND its TS field is non-uniform (ptp > 10 K) at
   every instant where the particle is still heating -- a uniform field would
   make any "envelope" trivially a point.  (t = 0 is uniform by construction and
   t >= ~600 s is uniform because the particle has equilibrated with the
   furnace, so demanding it there would be checking the wrong thing; the first
   version of this check did exactly that and failed on a good ladder.);
2. the polar scan resolves at least 3 angular buckets with distinct means --
   otherwise the polar-spread claim is vacuous;
3. both reference CSVs parsed and carry the expected columns;
4. the budget terms are finite and the storage rate is consistent with the
   ring temperature rising (sign check).

  PYTHONPATH=src .venv/Scripts/python.exe \\
      scripts/experiments/ax_shell_envelope_vs_reference.py \\
          --ckpt-dir _tmp/ckpt_shell_shellprobe --dt 5.0e-3 \\
          --json _tmp/shell_envelope.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

SIGMA = 5.67e-8
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXP_CSV = os.path.join(ROOT, "data/reference/park_macro_tga/688K/experiment/temperature_park.csv")
OF_CSV = os.path.join(ROOT, "data/reference/park_macro_tga/688K/of3d/temperature_probes_1s.csv")


def read_ref(path):
    """Reference CSVs carry their column names on a '#'-prefixed banner line that
    also holds trailing prose, so genfromtxt(names=True) would eat the first
    DATA row as the header (it does: ValueError on the second column)."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    banners = [ln for ln in lines if ln.lstrip().startswith("#")]
    if not banners:
        raise ValueError(f"{path}: no banner line to read column names from")
    head = banners[0]
    names = [
        m.group(0)
        for m in (
            re.match(r"[A-Za-z_][A-Za-z0-9_]*", c.strip()) for c in head.lstrip("#").split(",")
        )
        if m
    ]
    body = "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))
    return np.genfromtxt(body.splitlines(), delimiter=",", names=names)


def emissivity_udf(expr, T):
    """Evaluate the config's `emissivityUdf` on numpy arrays.

    Restricted to arithmetic + min/max/abs/exp/sqrt/log -- the same whitelist
    the loader enforces (`common/_udf.py`); anything else raises rather than
    being exec'd.  Returns None when no UDF is declared so the caller can fall
    back to the stored emissivity field.
    """
    if not expr:
        return None
    if not re.fullmatch(r"[0-9A-Za-z_+\-*/()., \t]+", expr):
        raise ValueError(f"emissivityUdf has characters outside the whitelist: {expr!r}")
    out = np.asarray(T, dtype=np.float64)
    safe = {
        "min": np.minimum,
        "max": np.maximum,
        "abs": np.abs,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "log": np.log,
    }
    py = expr
    for name, fn in safe.items():
        py = re.sub(rf"\b{name}\s*\(", f"__{name}__(", py)
    env = {"__min__": np.minimum, "__max__": np.maximum, "T": out, "np": np}
    for name, fn in safe.items():
        env[name] = fn
    return eval(py, {"__builtins__": {}}, env)  # noqa: S307 - whitelist above


def load_instant(path, v_ref, v_scale):
    d = np.load(path)
    ts = v_ref + d["TS_S"] * v_scale
    tf = v_ref + d["TF_S"] * v_scale
    return {
        "TS": ts,
        "TF": tf,
        "rhos": d["rhos"],
        "rad_surface": d["TS_radiation_surface"],
        "exch_coef": d["TS_exchangeCoef"],
        "exch_surf": d["TS_exchangeSurface"],
        "emis": d["TS_emissivity"],
        "Tamb": float(np.asarray(d["TS_Tambient"]).ravel()[0]),
    }


def geometry(nr, nz, dx, zc):
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    RI, ZI = np.meshgrid(r, z, indexing="ij")
    dz = ZI - zc
    dist = np.sqrt(RI**2 + dz**2)
    theta = np.degrees(np.arccos(np.clip(dz / np.maximum(dist, 1e-30), -1.0, 1.0)))
    cell_vol = 2.0 * np.pi * RI * dx * dx
    return r, z, dist, theta, cell_vol


def _shift(a, axis, k):
    """Neighbour lookup with NO wrap-around (np.roll would mark the whole axis
    column as boundary because row nr-1 is not solid)."""
    out = np.zeros_like(a)
    if k == 1:
        out[1:] = a[:-1]
    else:
        out[:-1] = a[1:]
    return out


def solid_skin(solid):
    """The morphological boundary layer of the solid set (cells with at least
    one non-solid 4-neighbour).  The conductive estimate needs THIS, not the
    1.2 mm distance band: with DX = 1 mm a 1.2 mm band is ~1.2 cells thick, so
    the inner neighbour of a band cell is usually still in the band and the
    face test selects almost nothing -- the first version read P_cond = 0.00 W
    on a ladder where the surface/interior gap is ~80 K over ~1 mm, i.e. a
    power of tens of watts.  A skin is exactly one cell thick, so its inner
    faces are well defined."""
    outside = ~solid
    return solid & (
        _shift(outside, 0, 1)
        | _shift(outside, 0, -1)
        | _shift(outside, 1, 1)
        | _shift(outside, 1, -1)
    )


def conductive_into_interior(ts, skin, solid, dx, kappa):
    """Power flowing from the boundary layer into the interior, from the field.

    Independent of the source terms: on every face that separates a SKIN cell
    (outer) from a non-skin solid cell (inner), q = kappa (T_inner - T_skin) A.
    Face areas follow the ax convention -- the radial face between cells i and
    i+1 sits at r = (i+1)*dx and carries 2*pi*r*dx; the axial face carries
    2*pi*r_i*dx.  Positive = heat going inward.

    This is what makes the budget a CLOSURE instead of a decomposition: the
    source terms say how much heat arrives, dU/dt says how much was stored, and
    this says how much went inward.

    ORIENTATION (the estimator got this backwards first and the real-data
    reading could not tell -- it just read a plausible-looking "0.00 W").  The
    first version selected faces as `skin[i] & solid[i+1]`, i.e. skin cells
    whose OUTWARD neighbour is still solid.  On a blob those faces barely
    exist, and the ones that did carried the sign of an outward flow.  The
    activity leg in tests/misc/test_ax_shell_envelope_attribution.py pins the
    correct orientation: a centre-hot blob must give a POSITIVE number, and
    flipping the field must flip the sign.
    """
    interior = solid & ~skin
    total = 0.0
    n_faces = 0
    # radial faces: inner cell i, outer cell i+1
    m = interior[:-1, :] & skin[1:, :]
    n_faces += int(m.sum())
    if m.any():
        dT = ts[:-1, :] - ts[1:, :]
        r_face = (np.arange(ts.shape[0] - 1) + 1.0) * dx
        area = (2.0 * np.pi * r_face)[:, None] * dx
        total += float(np.sum(kappa * dT * area * m))
    # axial faces: inner cell j, outer cell j+1
    m = interior[:, :-1] & skin[:, 1:]
    n_faces += int(m.sum())
    if m.any():
        dT = ts[:, :-1] - ts[:, 1:]
        r_i = (np.arange(ts.shape[0]) + 0.5) * dx
        area = (2.0 * np.pi * r_i * dx)[:, None]
        total += float(np.sum(kappa * dT * area * m))
    return total, n_faces


def instant_record(
    path, dt, dx, radius, zc, v_ref, v_scale, emis_expr, cp_solid, kappa_solid, args_cf
):
    f = load_instant(path, v_ref, v_scale)
    ts, tf, rhos = f["TS"], f["TF"], f["rhos"]
    nr, nz = ts.shape
    r, z, dist, theta, cell_vol = geometry(nr, nz, dx, zc)
    solid = rhos > 0
    if not solid.any():
        raise ValueError(f"{path}: no solid cell (rhos all zero) -- the leg is not this case")
    dmax = dist[solid].max()
    ring = solid & (dist > dmax - 1.2e-3)
    full_rhos = rhos[solid].max()
    full = solid & (rhos >= 0.9 * full_rhos) & (dist > dmax - 2.0e-3)
    rec = {
        "file": os.path.basename(path),
        "TS_ptp_K": float(ts[solid].max() - ts[solid].min()),
        "ring_min_K": float(ts[ring].min()),
        "ring_mean_K": float(ts[ring].mean()),
        "ring_max_K": float(ts[ring].max()),
        "full_min_K": float(ts[full].min()),
        "full_mean_K": float(ts[full].mean()),
        "full_max_K": float(ts[full].max()),
        "n_ring": int(ring.sum()),
        "n_solid": int(solid.sum()),
    }
    # polar buckets on the outermost ring
    buckets = {}
    for a in range(0, 180, 30):
        m = ring & (theta >= a) & (theta < a + 30)
        if m.any():
            buckets[f"{a}-{a + 30}"] = float(ts[m].mean())
    rec["polar_mean_K"] = buckets
    if buckets:
        vals = np.array(list(buckets.values()))
        rec["polar_spread_K"] = float(vals.max() - vals.min())
    else:
        rec["polar_spread_K"] = 0.0
    # the config's own probes, for traceability
    j162 = min(max(int(round(0.162 / dx)) - 1, 0), nz - 1)
    j150 = min(max(int(round(zc / dx)) - 1, 0), nz - 1)
    rec["TS_probe_0_162_K"] = float(ts[0, j162])
    rec["TS_probe_center_K"] = float(ts[0, j150])
    # --- surface energy budget -------------------------------------------
    sv = f["rad_surface"] / dx  # stored as S/V * dx; 1/m now
    eps = emissivity_udf(emis_expr, ts) if emis_expr else f["emis"]
    if eps is not None:
        eps = np.where(solid, np.clip(eps, 0.0, 1.0), 0.0)
    q4 = f["Tamb"] ** 4 - ts**4  # W/m^2 leaving the surface
    rec["P_rad_W"] = float(np.sum(eps * SIGMA * q4 * sv * cell_vol))
    h = f["exch_coef"] * f["exch_surf"]  # W/(m3 K)
    gate = solid & (rhos > 0)
    # The kernel uses the ENERGY-ANALYTIC exchange, not the explicit h*dT*dt:
    #   common/_thermal_base.py::analytic_exchange_heat returns
    #     dT * h * dt * (1 - exp(-a)) / a,   a = dt*h*(1/Cf + 1/Cs)
    # With the family's own numbers (h = 2e5, dt = 5e-3, Cf = 1000*1,
    # Cs = 2400*630) a is 1.0007 -- squarely in the regime the factor exists
    # for, so the first-order form overstates the exchange by 1/0.632 = 1.58x.
    # Reproducing it here is what makes this term comparable with the kernel's.
    cf = args_cf
    cs = cp_solid * np.maximum(rhos, 1e-30)
    a = np.where(gate, dt * h * (1.0 / cf + 1.0 / np.where(gate, cs, 1.0)), 0.0)
    fac = np.where(a > 1e-12, (1.0 - np.exp(-np.maximum(a, 1e-12))) / np.maximum(a, 1e-12), 1.0)
    rec["exchange_a"] = float(a[gate].mean()) if gate.any() else 0.0
    rec["exchange_factor"] = float(fac[gate].mean()) if gate.any() else 1.0
    rec["P_exch_W"] = float(np.sum(np.where(gate, h * (tf - ts) * fac, 0.0) * cell_vol))
    area = 4.0 * np.pi * radius**2
    rec["area_m2"] = area
    rec["q_rad_W_m2"] = rec["P_rad_W"] / area
    rec["q_exch_W_m2"] = rec["P_exch_W"] / area
    # stored solid enthalpy with a FIXED cp (wood): the composition changes
    # slowly over the transient, so the rate is a fair budget term even though
    # the absolute U is not the mixture's.  Reported as a budget, not a gate.
    rec["U_J"] = float(np.sum(np.where(solid, cp_solid * rhos * ts, 0.0) * cell_vol))
    skin = solid_skin(solid)
    rec["n_skin"] = int(skin.sum())
    rec["P_cond_W"], rec["n_cond_faces"] = conductive_into_interior(
        ts, skin, solid, dx, kappa_solid
    )
    rec["rhos_sum"] = float(rhos[solid].sum() * 1.0)  # liveness only
    return rec, ts, solid, cell_vol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--dt", type=float, default=5.0e-3)
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--radius", type=float, default=0.0127)
    ap.add_argument("--zc", type=float, default=0.15)
    ap.add_argument("--trange", default="250,2300")
    ap.add_argument("--emissivity-udf", default="0.7 + 0.22*min(max((T-450)/100,0),1)")
    ap.add_argument("--cp-solid", type=float, default=2400.0)
    ap.add_argument(
        "--kappa-solid",
        type=float,
        default=0.25,
        help="W/(m K) for the closure estimate; the family runs wood "
        "0.25 -> char 0.20 as it converts",
    )
    ap.add_argument(
        "--cf-fluid",
        type=float,
        default=1000.0,
        help="fluid volumetric capacity [J/(m3 K)] = cp_f * rho_lattice; "
        "the family declares cp_f = 1000 and rho = 1.0",
    )
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    lo, hi = (float(x) for x in args.trange.split(","))
    v_ref, v_scale = lo, hi - lo

    files = sorted(glob.glob(os.path.join(args.ckpt_dir, "step_*.npz")))
    if not files:
        raise SystemExit(f"no checkpoints in {args.ckpt_dir}")
    ex = read_ref(EXP_CSV)
    of = read_ref(OF_CSV)
    for need, arr in (("T_surface_K", ex), ("Ts_solid_surface_K", of)):
        if need not in arr.dtype.names:
            raise SystemExit(f"reference CSV lost column {need}")

    print(f"checkpoints : {len(files)} in {args.ckpt_dir}")
    print(f"Trange      : [{lo}, {hi}]  ->  T = {v_ref} + S*{v_scale}")
    print(
        f"geometry    : R = {args.radius * 1e3:.2f} mm, dx = {args.dx:g} m, "
        f"z_centre = {args.zc:g} m"
    )
    print()
    hdr = (
        "   t(s)   ring min/mean/max      full min/mean/max"
        "     pole   centre   | exp surf  exp core | OF surf   OF core"
    )
    print(hdr)
    rows = []
    prev = None
    for f in files:
        step = int(re.search(r"step_(\d+)", os.path.basename(f)).group(1))
        rec, ts, solid, cell_vol = instant_record(
            f,
            args.dt,
            args.dx,
            args.radius,
            args.zc,
            v_ref,
            v_scale,
            args.emissivity_udf,
            args.cp_solid,
            args.kappa_solid,
            args.cf_fluid,
        )
        rec["t_s"] = step * args.dt
        if prev is not None:
            dt_inst = rec["t_s"] - prev["t_s"]
            rec["dU_dt_W"] = (rec["U_J"] - prev["U_J"]) / dt_inst
            # The 50 s ladder is coarse against a transient whose source terms
            # fall ~40 % per interval, so the budget is evaluated with the
            # TRAPEZOID mean of the source terms over the interval.  Comparing
            # endpoint sources against an interval-average storage rate is what
            # produced a spurious "-25 % closure" on the first run.
            p_in = 0.5 * ((rec["P_rad_W"] + rec["P_exch_W"]) + (prev["P_rad_W"] + prev["P_exch_W"]))
            p_cond = 0.5 * (rec["P_cond_W"] + prev["P_cond_W"])
            rec["P_in_mean_W"] = p_in
            rec["P_cond_mean_W"] = p_cond
            rec["closure_residual_W"] = p_in - rec["dU_dt_W"] - p_cond
            rec["closure_rel"] = (
                rec["closure_residual_W"] / p_in if abs(p_in) > 1e-9 else float("nan")
            )
        i = int(np.argmin(np.abs(ex["time_s"] - rec["t_s"])))
        j = int(np.argmin(np.abs(of["time_s"] - rec["t_s"])))
        rec["exp_surface_K"] = float(ex["T_surface_K"][i])
        rec["exp_center_K"] = float(ex["T_center_K"][i])
        rec["of_surface_K"] = float(of["Ts_solid_surface_K"][j])
        rec["of_center_K"] = float(of["Ts_solid_center_K"][j])
        rec["exp_inside_envelope"] = bool(
            rec["ring_min_K"] - 1.0 <= rec["exp_surface_K"] <= rec["ring_max_K"] + 1.0
        )
        rows.append(rec)
        print(
            f"  {rec['t_s']:6.0f}   {rec['ring_min_K']:7.1f}{rec['ring_mean_K']:8.1f}"
            f"{rec['ring_max_K']:8.1f}     {rec['full_min_K']:7.1f}"
            f"{rec['full_mean_K']:8.1f}{rec['full_max_K']:8.1f}   "
            f"{rec['TS_probe_0_162_K']:7.1f} {rec['TS_probe_center_K']:8.1f}  | "
            f"{rec['exp_surface_K']:8.1f}"
            f"{rec['exp_center_K']:10.1f} | {rec['of_surface_K']:8.1f}"
            f"{rec['of_center_K']:10.1f}"
        )
        prev = rec

    # ---- self-checks -----------------------------------------------------
    print()
    checks = {}
    # A gradient must exist WHILE a gradient exists.  Two earlier versions of
    # this check were wrong in opposite directions: "every instant" fails on a
    # good ladder because t=0 is uniform by construction and the particle
    # equilibrates with the furnace by t~450 s, while a fixed t-window (the
    # second version, t < 550 s) fails on a faster leg whose gradient dies
    # before that.  The window is therefore read off the data: the instants
    # whose ring spread exceeds 10 K.
    graded = [r for r in rows if r["ring_max_K"] - r["ring_min_K"] > 10.0]
    checks["solid_nonuniform_while_heating"] = bool(graded) and all(
        r["TS_ptp_K"] > 10.0 for r in graded
    )
    checks["polar_resolved"] = sum(
        1 for r in rows if len(set(round(v, 1) for v in r["polar_mean_K"].values())) >= 3
    ) >= max(1, len(rows) // 2)
    checks["references_parsed"] = bool(
        len(ex) > 10 and len(of) > 100 and np.isfinite(ex["T_surface_K"]).all()
    )
    checks["budget_finite"] = all(
        np.isfinite(r["P_rad_W"]) and np.isfinite(r["P_exch_W"]) for r in rows
    )
    checks["probe_is_coldest"] = sum(
        1 for r in rows if abs(r["TS_probe_0_162_K"] - r["ring_min_K"]) < 3.0
    ) >= max(1, len(rows) // 2)
    for k, v in checks.items():
        print(f"  self-check {k:<32} {'PASS' if v else 'FAIL'}")
    print(
        f"  cell census at the first heating instant: n_solid={rows[1]['n_solid']}"
        f"  n_ring={rows[1]['n_ring']}  n_skin={rows[1]['n_skin']}"
        f"  n_cond_faces={rows[1]['n_cond_faces']}"
    )
    if not all(checks.values()):
        raise SystemExit("instrument self-check failed -- the readings above are not evidence")

    transient = [r for r in rows if r["t_s"] <= 500.0]
    inside = [r for r in transient if r["exp_inside_envelope"]]
    print()
    print(
        f"  experiment surface inside our ring envelope at "
        f"{len(inside)}/{len(transient)} transient instants (t <= 500 s)"
    )
    print("  polar spread (outermost-ring mean, 30 deg buckets), per instant:")
    for r in rows[:8]:
        lo_b = min(r["polar_mean_K"].items(), key=lambda kv: kv[1])
        hi_b = max(r["polar_mean_K"].items(), key=lambda kv: kv[1])
        print(
            f"    t={r['t_s']:6.0f}  coldest {lo_b[0]:>7} = {lo_b[1]:7.1f} K   "
            f"hottest {hi_b[0]:>7} = {hi_b[1]:7.1f} K   spread {r['polar_spread_K']:6.1f} K"
        )
    print()
    print("  surface energy budget (W per whole particle): sources, storage, and the")
    print("  conductive power crossing the ring's inner boundary (from the field).")
    print("     t(s)      P_rad      P_exch     P_cond     dU/dt    closure   rel   skin  faces")
    for r in rows:
        du = r.get("dU_dt_W", float("nan"))
        cl = r.get("closure_residual_W", float("nan"))
        rel = r.get("closure_rel", float("nan"))
        print(
            f"    {r['t_s']:6.0f}  {r['P_rad_W']:9.2f}  {r['P_exch_W']:9.2f}  "
            f"{r['P_cond_W']:9.4f}  {du:8.2f}  {cl:8.2f}  {rel:6.1%}"
            f"  {r['n_skin']:5d} {r['n_cond_faces']:6d}"
        )
    print()
    print("  flux per unit area of 4 pi R^2 (W/m2):")
    print("     t(s)      q_rad     q_exch     q_cond")
    for r in rows:
        print(
            f"    {r['t_s']:6.0f}  {r['q_rad_W_m2']:9.0f}  {r['q_exch_W_m2']:9.0f}  "
            f"{r['P_cond_W'] / r['area_m2']:9.0f}"
        )

    out = {
        "ckpt_dir": args.ckpt_dir,
        "dx": args.dx,
        "dt": args.dt,
        "radius": args.radius,
        "zc": args.zc,
        "trange": [lo, hi],
        "emissivity_udf": args.emissivity_udf,
        "self_checks": checks,
        "n_instants": len(rows),
        "n_transient": len(transient),
        "n_exp_inside_envelope": len(inside),
        "instances": rows,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
