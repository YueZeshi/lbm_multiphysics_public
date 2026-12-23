"""Per-channel heat budget for the park6 thick-particle legs (3D box vs ax annulus).

Why: the 150 s twins differ in conversion by up to 14 pp and the four candidate channels
(property evolution / radiation / heat transfer / reaction) all read the SAME closed-form
property functions on both formats.  This script turns "which channel carries the
difference" into a number, straight from the archived 25 s checkpoints, using the solver
arithmetic itself (same analytic_exchange_heat closure, same radiation algebra):

    E_stored = sum cp_s * rhos * dTs * V        (solid sensible enthalpy gain)
    Q_ex     = sum q_ex * dt * V               (gas->solid; analytic_exchange_heat)
    Q_rad    = sum eps*sigma*(S/V)/dx*(Ta^4-Ts^4) * dt * V
    Q_rxn     = E_stored - Q_ex - Q_rad        (residual; conduction nets to ~0 over
                                                the particle)

Cell selection is the solver gate: 0 < solid < 1 and rhos > tol (the particle has no
solid >= 1 cell, so 3D and ax cover the same set).  Absolute watts are NOT physical --
the cp convention is "kg-based with M = 1 implied" -- so only the SHARES and the
leg-to-leg RATIOS are read; both are immune to that scale.

Usage:
    python scripts/experiments/park6_channel_budget.py \
        --t3d runs/park6_six/T783_3d150 --tax runs/_axprobe/T783_ax150ck
"""

import argparse
import glob
import os

import numpy as np

DX = 0.001
DT = 2.5e-3
R_GAS = 8.31446261815324
SIGMA = 5.67e-8
V_REF = 250.0
# T = V_REF + S*V_SCALE, and normalize.Trange = [250, 2300] is the BAND, so the span is
# 2300 - 250 = 2050.  Setting V_SCALE to the upper bound instead reads every joule 12 % high.
V_SCALE = 2050.0
TOL = 1e-12
# Carrier gas the park6 twins declare (gasState referencePressure 1e5 Pa, inertSpecie N2).
P0 = 100000.0
R_SPECIFIC = 8314.46261815324 / 28.0134
CELL_FLOOR = 1e-30

# park6 spray geometry: 53 mm box, particle centre at the box centre; the ax leg is
# the same height, so only z is needed there.
CENTRE_3D = (0.0265, 0.0265, 0.15)
CENTRE_AX = (0.0, 0.15)
FLOOR_CONTACT = 1.0e-12

NASA = [
    [117.75364646919, 0.050270227819544, -1.4147586512169e-04, 2.0138647932775e-07,
     -8.7274661412039e-11, -36443.273576217, 141.01715607531],
    [104.47285941728, 0.053116722711274, -2.0293002634454e-05, 3.604346491322e-09,
     -2.4107569948667e-13, -32941.306660384, 213.48818779584],
]
NASA_SWITCH = 1000.0
CP_SOLID = {"wood": 1800.0, "intermediate": 1054.0, "char": 1054.0, "moisture": 1800.0}


def cp_fluid(T):
    lo = T < NASA_SWITCH
    c = np.where(lo, NASA[0][0], NASA[1][0])
    for k in range(1, 5):
        c = c + np.where(lo, NASA[0][k], NASA[1][k]) * np.power(T, k)
    return c * R_GAS


def exchange_heat(dT, hA, dt, c_f, c_s):
    """Mirror of LBM/common/_thermal_base.py::analytic_exchange_heat."""
    c_f = np.maximum(c_f, TOL)
    c_s = np.maximum(c_s, TOL)
    a = dt * hA * (1.0 / c_f + 1.0 / c_s)
    small = a <= 1e-3
    ratio_big = np.where(a > 1e-300, -np.expm1(-np.maximum(a, 1e-300)) / np.maximum(a, 1e-300), 1.0)
    ratio_small = 1.0 - a / 2.0 + a * a / 6.0
    return dT * hA * dt * np.where(small, ratio_small, ratio_big)


def cell_volume(shape, dx=DX):
    if len(shape) == 3:
        return np.full(shape, dx ** 3)
    r = (np.arange(shape[0]) + 0.5) * dx
    return np.broadcast_to((2.0 * np.pi * r * dx * dx)[:, None], shape)


def load(path):
    d = np.load(path, allow_pickle=False)
    out = {"t": float(np.asarray(d["t"], dtype=np.float64).ravel()[0])}
    for k in ("TF_S", "TS_S", "solid", "rhos", "rho", "TS_radiation_surface",
              "TS_emissivity", "TS_Tambient", "TS_exchangeSurface", "TS_exchangeCoef"):
        out[k] = np.asarray(d[k], dtype=np.float64)
    for name in CP_SOLID:
        key = "specie_%s_S" % name
        out[name] = np.asarray(d[key], dtype=np.float64) if key in d else None
    return out


def snapshot(st, dx=DX):
    Tf = V_REF + st["TF_S"] * V_SCALE
    Ts = V_REF + st["TS_S"] * V_SCALE
    V = cell_volume(Tf.shape, dx)
    cp_f = cp_fluid(Tf)
    num = np.zeros_like(Ts)
    den = np.zeros_like(Ts)
    for name, cp in CP_SOLID.items():
        if st[name] is None:
            continue
        num += cp * st[name]
        den += st[name]
    cp_s = np.where(den > TOL, num / np.maximum(den, TOL), 2000.0)
    solid = st["solid"]
    eps = np.clip(1.0 - solid, 0.0, 1.0)
    gate = (solid > 0.0) & (solid < 1.0) & (st["rhos"] > TOL)
    c_f = cp_f * st["rho"] * (305.0 / np.maximum(Tf, 1.0)) * eps  # P0/R cancels in ratios
    c_s = cp_s * st["rhos"]
    hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
    q_ex = np.where(gate, exchange_heat(Tf - Ts, hA, DT, c_f, c_s), 0.0)
    q_rad = np.where(gate, st["TS_emissivity"] * SIGMA
                     * (st["TS_radiation_surface"] / dx)
                     * (st["TS_Tambient"] ** 4 - np.power(Ts, 4)), 0.0)
    return {
        "t": st["t"], "Ts": Ts, "V": V, "C_s": np.where(gate, c_s, 0.0),
        "q_ex": q_ex * V, "q_rad": q_rad * V,
        "m_wood": float((st["wood"] * V).sum()) if st["wood"] is not None else float("nan"),
        "solid": solid, "rhos": st["rhos"],
    }


def window(a, b):
    dt = b["t"] - a["t"]
    C = 0.5 * (a["C_s"] + b["C_s"])
    E = float((C * (b["Ts"] - a["Ts"]) * a["V"]).sum())
    Qex = 0.5 * dt * float((a["q_ex"] + b["q_ex"]).sum())
    Qrad = 0.5 * dt * float((a["q_rad"] + b["q_rad"]).sum())
    return E, Qex, Qrad, E - Qex - Qrad, dt


def series(root, label, dx=DX):
    files = sorted(glob.glob(os.path.join(root, "ckpt", "*.npz")) +
                   glob.glob(os.path.join(root, "*.npz")))
    if not files:
        print("%-3s  (no checkpoints under %s)" % (label, root))
        return []
    out = [snapshot(load(f), dx) for f in files]
    print("%-3s  %d snapshots  %s .. %s" % (label, len(out),
                                            os.path.basename(files[0]),
                                            os.path.basename(files[-1])))
    return out


def rows(snaps):
    res = []
    if not snaps:
        return res
    x0 = snaps[0]["m_wood"]
    for a, b in zip(snaps, snaps[1:]):
        E, Qex, Qrad, Qrxn, dt = window(a, b)
        res.append(dict(t=b["t"], E=E, Qex=Qex, Qrad=Qrad, Qrxn=Qrxn,
                        X=1.0 - b["m_wood"] / x0 if x0 else float("nan"),
                        Ts_mean=float((b["solid"] > 0).sum())) )
    return res


def book(snaps):
    """Mesh-independent books: solid volume and initial wood mass.

    A checkpoint carries no dx, so a caller can silently hand the wrong cell size and
    scale every energy by (dx_wrong/dx_true)^2.  These two numbers are physical
    invariants of the particle: if the two legs disagree the comparison has no teeth.
    """
    if not snaps:
        return None
    first = snaps[0]
    return dict(v_solid=float((first["solid"] * first["V"]).sum()),
                m_wood=first["m_wood"])


def absolute(snaps, label, m0):
    """Absolute sensible energy of the solid at the last snapshot, vs 305 K.

    Unlike window() this needs ONE frame, so it survives a checkpoint set that has been
    pruned (the 3D 0.8 mm leg kept only its last two frames).  E is summed with each leg's
    own cell volumes, so the voxel-vs-annulus geometry差 shows up in V_solid as a real term
    instead of hiding inside a window ratio.
    """
    if not snaps:
        return None
    last = snaps[-1]
    C = last["C_s"]                      # cp_s * rhos, already gated by 0 < solid < 1
    V = last["V"]
    dT = last["Ts"] - 305.0
    C_tot = float((C * V).sum())
    E = float((C * dT * V).sum())
    ts_bar = float((C * last["Ts"] * V).sum() / C_tot) if C_tot > 0 else float("nan")
    out = dict(t=last["t"], V_solid=float((last["solid"] * V).sum()), C_tot=C_tot,
               E=E, Ts_bar=ts_bar, m0=m0)
    for s in snaps:
        Cs, Vs, dTs = s["C_s"], s["V"], s["Ts"] - 305.0
        ct = float((Cs * Vs).sum())
        e = float((Cs * dTs * Vs).sum())
        tb = float((Cs * s["Ts"] * Vs).sum() / ct) if ct > 0 else float("nan")
        print("%-3s t=%7.1f  V_solid=%.6e  C_tot=%.6e  E=%+.6e J  E/m0=%+.6e J/kg  Ts_bar=%.3f"
              % (label, s["t"], float((s["solid"] * Vs).sum()), ct, e,
                 e / m0 if m0 else float("nan"), tb))
    return out


def table(label, rs):
    if not rs:
        return
    print("")
    print("%-3s %8s %9s %8s %8s %8s" % (label, "t[s]", "X_wood", "Qex%", "Qrad%", "Qrxn%"))
    for r in rs:
        print("%-3s %8.1f %9.4f %8.2f %8.2f %8.2f" %
              (label, r["t"], r["X"], 100 * r["Qex"] / r["E"],
               100 * r["Qrad"] / r["E"], 100 * r["Qrxn"] / r["E"]))


def ratios(r3, ra):
    if not r3 or not ra:
        return
    print("")
    print("%8s %10s %10s %10s %10s" % ("t[s]", "X_3D-X_ax", "Qex 3D/ax", "Qrad 3D/ax",
                                       "E 3D/ax"))
    for b3, ba in zip(r3, ra):
        print("%8.1f %10.4f %10.3f %10.3f %10.3f" %
              (b3["t"], b3["X"] - ba["X"], b3["Qex"] / ba["Qex"] if ba["Qex"] else float("nan"),
               b3["Qrad"] / ba["Qrad"] if ba["Qrad"] else float("nan"),
               b3["E"] / ba["E"] if ba["E"] else float("nan")))


def solver_capacities(st, dx=DX):
    """The two heat capacities EXACTLY as the ax solver forms them (absolute joules).

    snapshot() divides the gas capacity by a 305/T ratio because ratios cancel; an absolute
    book does not, so this reads the physical density the solver reads
    (_rho_phys = rho*P0/(R*T), capacityDensity: physical) and multiplies the fluid
    capacity by max(1 - solid, 0) (fluidCapacityVolumetric: true).
    """
    Tf = V_REF + st["TF_S"] * V_SCALE
    Ts = V_REF + st["TS_S"] * V_SCALE
    V = cell_volume(Tf.shape, dx)
    num = np.zeros_like(Ts)
    den = np.zeros_like(Ts)
    for name, cp in CP_SOLID.items():
        if st[name] is None:
            continue
        num += cp * st[name]
        den += st[name]
    cp_s = np.where(den > TOL, num / np.maximum(den, TOL), 2000.0)
    eps = np.clip(1.0 - st["solid"], 0.0, 1.0)
    rho_phys = st["rho"] * P0 / (R_SPECIFIC * np.maximum(Tf, 1.0))
    c_f = cp_fluid(Tf) * np.maximum(rho_phys, CELL_FLOOR) * eps
    c_s = cp_s * np.maximum(st["rhos"], CELL_FLOOR)
    gate = (st["solid"] > 0.0) & (st["solid"] < 1.0) & (st["rhos"] > TOL)
    return Tf, Ts, V, gate, c_f, c_s


def dense(root, label, dx=DX, dt_step=DT, until=None):
    """Integrate the two modelled channels over EVERY frame in a dense-checkpoint leg.

    A 25 s checkpoint grid cannot see the start-up transient: the solid picks up most of
    its early enthalpy in the first few seconds, while a 25 s spacing only ever samples
    the settled gap (~1 K). That is why the archived share table read Q_ex = 0.02 %. A
    leg written at 0.1 s spacing closes the same algebra to tens of percent.
    Returns the parts, or None when the leg has fewer than two frames.
    """
    snaps = []
    for path in sorted(glob.glob(os.path.join(root, "*.npz")) +
                       glob.glob(os.path.join(root, "ckpt", "*.npz"))):
        snaps.append(load(path))
    if until is not None:
        snaps = [st for st in snaps if st["t"] <= until + 1e-9]
    if len(snaps) < 2:
        print("%-3s  (fewer than two frames under %s -- no dense window)" % (label, root))
        return None
    tot = dict(dE=0.0, qex=0.0, qrad=0.0, t0=snaps[0]["t"], t1=snaps[-1]["t"])
    prev = None
    for st in snaps:
        Tf, Ts, V, gate, c_f, c_s = solver_capacities(st, dx)
        e = float((c_s * (Ts - 305.0) * V * gate).sum())
        hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
        q_ex = np.where(gate, exchange_heat(Tf - Ts, hA, dt_step, c_f, c_s), 0.0)
        q_rad = np.where(gate, st["TS_emissivity"] * SIGMA
                         * (st["TS_radiation_surface"] / dx)
                         * (st["TS_Tambient"] ** 4 - np.power(Ts, 4)), 0.0)
        # UNIT TRAP: exchange_heat already carries dt (J/m^3 per STEP); the radiation
        # algebra does not (W/m^3).  Both are turned into a per-SECOND rate here so the
        # trapezoid over ``step`` seconds is dimensionally honest -- treating a per-step
        # joule as a rate under-reported the exchanger by 1/dt = 400.
        cur = dict(t=st["t"], e=e, qex=float((q_ex * V).sum()) / dt_step,
                   qrad=float((q_rad * V).sum()))
        if prev is not None:
            step = cur["t"] - prev["t"]
            if step > 0.0:
                tot["dE"] += cur["e"] - prev["e"]
                tot["qex"] += 0.5 * step * (cur["qex"] + prev["qex"])
                tot["qrad"] += 0.5 * step * (cur["qrad"] + prev["qrad"])
        prev = cur
    res = tot["dE"] - tot["qex"] - tot["qrad"]
    print("%-3s t=%6.2f..%6.2f s  dE=%+9.3f J  Qex=%+9.3f J  Qrad=%+9.3f J  resid=%+9.3f J"
          % (label, tot["t0"], tot["t1"], tot["dE"], tot["qex"], tot["qrad"], res))
    if abs(tot["dE"]) > 0.0:
        print("    shares of dE: Qex %+7.1f %%  Qrad %+7.1f %%  resid %+7.1f %%"
              % (100 * tot["qex"] / tot["dE"], 100 * tot["qrad"] / tot["dE"],
                 100 * res / tot["dE"]))
    tot["resid"] = res
    return tot

def sources(root, label, dx=DX, dt_step=DT):
    """Book the SOLVER-written solid source (TS_dS) against the two modelled channels.

    dense() integrates what the closure SAYS should enter; this reads what the solver
    actually wrote into TS.dS.  Rates are J/s (exchange divided by dt, radiation not).

    ``rest`` is NOT an error term.  ``TS_dS`` carries THREE channels, not two:
    volume exchange, radiation, and reaction heat (``_route_reaction_heat`` writes
    ``TS_dS += -dH_solid/(cp_s*rhos*v_scale)``, `src/LBM/LBM_ax/_chemical.py:470`).
    So ``rest`` is the reaction-heat (plus any other writer) column: at 879 K it is
    large and grows with temperature because pyrolysis is endothermic there, and
    reading it as "radiation shortfall" was wrong (audit 5.58).  The ``--windows``
    ``transport`` column carries the same caveat.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*.npz")) +
                       glob.glob(os.path.join(root, "ckpt", "*.npz"))):
        with np.load(path, allow_pickle=False) as d:
            if "TS_dS" not in d.files:
                print("%-3s  (no TS_dS in %s)" % (label, os.path.basename(path)))
                return rows
            ds = np.asarray(d["TS_dS"], dtype=np.float64)
            t = float(np.asarray(d["t"]).ravel()[0])
        st = load(path)
        Tf, Ts, V, gate, c_f, c_s = solver_capacities(st, dx)
        dside = float((c_s * ds * V_SCALE * V * gate).sum()) / dt_step
        hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
        q_ex = np.where(gate, exchange_heat(Tf - Ts, hA, dt_step, c_f, c_s), 0.0)
        e_ex = float((q_ex * V).sum()) / dt_step
        q_rad = np.where(gate, st["TS_emissivity"] * SIGMA
                         * (st["TS_radiation_surface"] / dx)
                         * (st["TS_Tambient"] ** 4 - np.power(Ts, 4)), 0.0)
        e_rad = float((q_rad * V).sum())
        rows.append(dict(t=t, dside=dside, qex=e_ex, qrad=e_rad,
                         rest=dside - e_ex - e_rad))
        print("%-3s t=%6.2f  dS-side %8.2f J/s  exchange %8.3f  radiation %8.2f  rest(rxn+) %8.2f"
              % (label, t, dside, e_ex, e_rad, dside - e_ex - e_rad))
    return rows


def _snaps(root):
    """Load every frame of a leg in time order."""
    return [load(path) for path in sorted(
        glob.glob(os.path.join(root, "*.npz")) + glob.glob(os.path.join(root, "ckpt", "*.npz")))]


def _rates(snaps, dx=DX, dt_step=DT):
    """Per-interval enthalpy ledger of an already-loaded snapshot list.

    The frame difference mixes two things: the enthalpy the material picked up (capacity
    at the OLD composition times dT) and the enthalpy that walks in or out because the
    capacity itself moved (wood -> char changes cp, pyrolysis removes rhos).  Only the
    first is an energy flow; the second is a bookkeeping term that reaches -159 J (ax) and
    -293 J (3D) in the last park6 window and by itself makes the transport share look like
    it decays with time.  Both are reported; ``transport_dt`` is the one to quote.
    """
    got = []
    prev = None
    for st in snaps:
        Tf, Ts, V, gate, c_f, c_s = solver_capacities(st, dx)
        e = float((c_s * (Ts - 305.0) * V * gate).sum())
        hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
        q_ex = np.where(gate, exchange_heat(Tf - Ts, hA, dt_step, c_f, c_s), 0.0)
        q_rad = np.where(gate, st["TS_emissivity"] * SIGMA
                         * (st["TS_radiation_surface"] / dx)
                         * (st["TS_Tambient"] ** 4 - np.power(Ts, 4)), 0.0)
        cur = dict(t=st["t"], e=e, qex=float((q_ex * V).sum()) / dt_step,
                   qrad=float((q_rad * V).sum()), gate=gate, c_s=c_s, ts=Ts, v=V)
        if prev is not None:
            step = cur["t"] - prev["t"]
            if step > 0.0:
                both = prev["gate"] & cur["gate"]
                d_temp = float((prev["c_s"] * (cur["ts"] - prev["ts"]) * prev["v"] * both).sum())
                d_cap = float(((cur["c_s"] - prev["c_s"]) * (cur["ts"] - 305.0)
                               * cur["v"] * both).sum())
                born = float((cur["c_s"] * (cur["ts"] - 305.0) * cur["v"]
                              * (cur["gate"] & (~prev["gate"]))).sum())
                drop = -float((prev["c_s"] * (prev["ts"] - 305.0) * prev["v"]
                               * (prev["gate"] & (~cur["gate"]))).sum())
                d_edt = (cur["e"] - prev["e"]) / step
                dside = 0.5 * (cur["qex"] + prev["qex"] + cur["qrad"] + prev["qrad"])
                transport = d_edt - dside
                transport_dt = d_temp / step - dside
                got.append(dict(t0=prev["t"], t1=cur["t"], d_edt=d_edt,
                                dside=dside, transport=transport,
                                share=(transport / d_edt if d_edt else float("nan")),
                                dbook=(d_cap + born + drop) / step,
                                transport_dt=transport_dt,
                                share_dt=(transport_dt / (d_temp / step)
                                          if d_temp else float("nan")),
                                resid=(d_temp + d_cap + born + drop) / step - d_edt))
        prev = cur
    return got

def _contact_faces(a, b, area):
    """Faces where exactly one side is a gate cell (0 < solid < 1) and the other is gas."""
    gate_a = (a > FLOOR_CONTACT) & (a < 1.0 - FLOOR_CONTACT)
    gate_b = (b > FLOOR_CONTACT) & (b < 1.0 - FLOOR_CONTACT)
    hit = (gate_a & (b <= FLOOR_CONTACT)) | (gate_b & (a <= FLOOR_CONTACT))
    return float((hit * area).sum())


def contact_area(solid, dx=DX, fmt="3d"):
    """Gate<->gas face area of a solid field [m^2], each face counted once.

    Same algebra as park6_interface_area.py:contact_area; the gate pins the two
    implementations to the same number, because the per-area rate below is only
    meaningful if both scripts mean the same area.
    """
    if fmt == "3d":
        area = dx * dx
        total = 0.0
        for axis in range(3):
            a = np.take(solid, range(solid.shape[axis] - 1), axis=axis)
            b = np.take(solid, range(1, solid.shape[axis]), axis=axis)
            total += _contact_faces(a, b, area)
        return total
    nr, nz = solid.shape
    total = 0.0
    if nr > 1:
        r_face = (np.arange(1, nr) * dx)[:, None]
        total += _contact_faces(solid[:-1, :], solid[1:, :], 2.0 * np.pi * r_face * dx)
    if nz > 1:
        r_c = ((np.arange(nr) + 0.5) * dx)[:, None]
        total += _contact_faces(solid[:, :-1], solid[:, 1:], 2.0 * np.pi * r_c * dx)
    return total


def per_area(root, label, dx=DX, dt_step=DT, fmt="3d"):
    """Transport rate per unit contact area, window by window [J/(s m^2)].

    The transport channel is the enthalpy the solid gains without TS_dS being written,
    i.e. what scalar diffusion across the gate<->gas face carries in.  Dividing it by
    the area a leg resolves is what turns "3D leaks more" into a falsifiable claim: at
    the same dx the two formats should agree here and differ only in contact area.
    """
    snaps = _snaps(root)
    if len(snaps) < 2:
        print("%-8s  (fewer than two frames under %s -- no per-area number)" % (label, root))
        return []
    got = _rates(snaps, dx, dt_step)
    areas = [contact_area(s["solid"], dx, fmt) for s in snaps]
    rows = []
    print("%-8s  %-15s %11s %10s %12s" % (label, "window [s]", "contact [m2]",
                                          "transport", "per-area"))
    for i, r in enumerate(got):
        area = areas[i]
        if area <= 0.0:
            continue
        rows.append(dict(t0=r["t0"], t1=r["t1"], area=area, rate=r["transport"],
                         per_area=r["transport"] / area))
        print("%-8s  %5.2f..%5.2f %11.4e %10.3f %12.1f"
              % (label, r["t0"], r["t1"], area, r["transport"], r["transport"] / area))
    return rows


def per_area_ratios(legs):
    """Cross-leg ratios; the first leg is the denominator (the P2 falsifier reads this)."""
    if len(legs) < 2:
        return

    def agg(rows):
        span = sum(r["t1"] - r["t0"] for r in rows)
        rate = sum(r["rate"] * (r["t1"] - r["t0"]) for r in rows) / span
        area = sum(r["area"] for r in rows) / len(rows)
        return rate, area, rate / area

    base_label, base_rows = legs[0]
    br, ba, bpa = agg(base_rows)
    print("ratios against %s:" % base_label)
    for label, rows in legs[1:]:
        r, a, pa = agg(rows)
        print("  %-8s transport x%.4f   contact x%.4f   per-area x%.4f"
              % (label, r / br, a / ba, pa / bpa))

def windows(root, label, dx=DX, dt_step=DT):
    """Split the loose-coupling residual into a per-interval rate (the transport channel).

    dense() reports one cumulative residual for the whole leg, which cannot tell a
    transport channel from a trapezoid error on a coarse 25 s grid.  Here every interval
    of the leg gets its own rate: dE/dt from the frame difference, the modelled channels
    from the midpoint of the two trapezoid legs, and the difference -- the enthalpy the
    solid picked up without any TS.dS being written, which is what scalar transport
    across the gas/solid face does.  Needs frames close enough that the solid rate is
    resolvable; a 25 s grid is marginal and says so in the header.
    """
    snaps = _snaps(root)
    if len(snaps) < 2:
        print("%-3s  (fewer than two frames under %s -- no window table)" % (label, root))
        return []
    got = _rates(snaps, dx, dt_step)
    print("%-3s  %-13s %9s %9s %9s %7s %9s %9s %7s" % (
        label, "window [s]", "dE/dt", "dS-side", "transport", "share",
        "dC/dt", "transp_dT", "share"))
    for r in got:
        print("%-3s  %5.2f..%5.2f %9.3f %9.3f %9.3f %6.1f %% %9.3f %9.3f %6.1f %% %s"
              % (label, r["t0"], r["t1"], r["d_edt"], r["dside"], r["transport"],
                 100.0 * r["share"], r["dbook"], r["transport_dt"],
                 100.0 * r["share_dt"],
                 "(need finer frames)" if (r["t1"] - r["t0"]) > 5.0 else ""))
    return got


def _distance(shape, dx, fmt, centre):
    """Distance from the particle centre [m], per cell, for either storage order."""
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx - centre[0]
        y = (np.arange(ny) + 0.5) * dx - centre[1]
        z = (np.arange(nz) + 0.5) * dx - centre[-1]
        return np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
    nr, nz = shape
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx - centre[-1]
    return np.sqrt(r[:, None] ** 2 + z[None, :] ** 2)


def bands(root, label, dx=DX, dt_step=DT, fmt="3d", centre=None, edges=None):
    """Where in the particle does the un-modelled interface transport land?

    dense() answers how much enters the solid through the operator channel; this bins the
    SAME algebra per cell and then by distance from the particle centre, so a format that
    leaks heat deeper into the pellet can be told apart from one that only wets the skin.
    Every frame is used with the same trapezoid as dense(), so the band sums reproduce that
    book (a first-to-last shortcut would use only the settled endpoint rates and under-count
    the start-up transient by a factor of ~2.5).
    """
    if centre is None:
        centre = CENTRE_3D if fmt == "3d" else CENTRE_AX
    if edges is None:
        edges = np.arange(0.0, 0.0141, 0.001)
    paths = sorted(glob.glob(os.path.join(root, "*.npz")) +
                   glob.glob(os.path.join(root, "ckpt", "*.npz")))
    if len(paths) < 2:
        print("%-8s (fewer than two frames under %s -- no band window)" % (label, root))
        return None
    nb = len(edges) - 1
    acc_e = np.zeros(nb)
    acc_s = np.zeros(nb)
    vol = None
    idx = None
    inside = None
    t0 = None
    t1 = None
    prev = None
    for path in paths:
        st = load(path)
        Tf, Ts, V, gate, c_f, c_s = solver_capacities(st, dx)
        if idx is None:
            dist = _distance(Ts.shape, dx, fmt, centre)
            idx = np.clip(np.digitize(dist, edges) - 1, 0, nb - 1)
            inside = (dist >= edges[0]) & (dist < edges[-1])
            vol = np.zeros(nb)
            for k in range(nb):
                vol[k] = float(V[(idx == k) & inside].sum())
            t0 = st["t"]
        t1 = st["t"]
        e = c_s * (Ts - 305.0) * V * gate
        hA = st["TS_exchangeCoef"] * st["TS_exchangeSurface"]
        q_ex = np.where(gate, exchange_heat(Tf - Ts, hA, dt_step, c_f, c_s), 0.0) / dt_step
        q_rad = np.where(gate, st["TS_emissivity"] * SIGMA
                         * (st["TS_radiation_surface"] / dx)
                         * (st["TS_Tambient"] ** 4 - np.power(Ts, 4)), 0.0)
        rate = (q_ex + q_rad) * V
        be = np.bincount(idx[inside], weights=e[inside], minlength=nb)
        br = np.bincount(idx[inside], weights=rate[inside], minlength=nb)
        if prev is not None:
            step = st["t"] - prev[2]
            if step > 0.0:
                acc_e += be - prev[0]
                acc_s += 0.5 * step * (br + prev[1])
        prev = (be, br, st["t"])
    print("%-8s t=%6.2f..%6.2f s   bands [mm]      dE [J]      dS [J]  transport [J]  J/cm3"
          % (label, t0, t1))
    rows = []
    for k in range(nb):
        e = float(acc_e[k])
        s = float(acc_s[k])
        per = 1e-6 * (e - s) / vol[k] if vol[k] > 0.0 else 0.0
        rows.append(dict(lo=edges[k], hi=edges[k + 1], dE=e, dS=s, transport=e - s,
                         vol=float(vol[k]), per_cm3=per))
        print("    %5.1f-%-5.1f        %+11.3f  %+11.3f    %+11.3f  %+10.1f"
              % (1000 * edges[k], 1000 * edges[k + 1], e, s, e - s, per))
    tot = dict(dE=float(acc_e.sum()), dS=float(acc_s.sum()))
    tot["transport"] = tot["dE"] - tot["dS"]
    print("    %-14s %+11.3f  %+11.3f    %+11.3f  %+10s"
          % ("total", tot["dE"], tot["dS"], tot["transport"], ""))
    return rows



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3d", default="runs/park6_six/T783_3d150")
    ap.add_argument("--tax", default="runs/_axprobe/T783_ax150ck")
    ap.add_argument("--dx3d", type=float, default=DX,
                    help="cell size of the --t3d leg [m]; a checkpoint does not carry dx")
    ap.add_argument("--dxax", type=float, default=DX,
                    help="cell size of the --tax leg [m]")
    ap.add_argument("--abs", action="store_true",
                    help="print the absolute solid sensible energy of the last frame instead "
                         "of window budgets (works when older frames were pruned)")
    ap.add_argument("--m0-3d", type=float, default=None,
                    help="initial wood mass of the --t3d leg [kg]; needed by --abs")
    ap.add_argument("--m0-ax", type=float, default=None,
                    help="initial wood mass of the --tax leg [kg]; needed by --abs")
    ap.add_argument("--dense", action="append", default=[],
                    help="LABEL=DIR:dx -- integrate Qex/Qrad over every frame of a dense"
                         " leg instead of the 25 s window table; repeatable (a second --dense"
                         " used to overwrite the first silently)")
    ap.add_argument("--until", type=float, default=None,
                    help="--dense only: drop frames past this many seconds, so a 300 s leg"
                         " can be trimmed to the 150 s window its twin was run on")
    ap.add_argument("--windows", action="append", default=[],
                    help="LABEL=DIR:dx -- per-interval dE/dt against the modelled channels,"
                         " i.e. the transport channel of each window")
    ap.add_argument("--bands", action="append", default=[],
                    help="LABEL=DIR:dx[:fmt] -- bin the transport channel by distance")
    ap.add_argument("--per-area", action="append", default=[],
                    help="LABEL=DIR:dx[:fmt] -- transport rate per unit contact area,"
                         " i.e. the same channel divided by a geometry number")
    ap.add_argument("--sources", action="append", default=[],
                    help="LABEL=DIR:dx (repeatable -- one leg per flag; a second flag"
                         " used to overwrite the first silently) -- book the"
                         " solver-written TS_dS against exchange + radiation")
    args = ap.parse_args()
    if args.windows:
        ok = True
        for spec in args.windows:
            label, rest = spec.split("=", 1)
            path, _, dx_s = rest.rpartition(":")
            ok = bool(windows(path, label, float(dx_s) if dx_s else DX)) and ok
        return 0 if ok else 2
    if args.sources:
        ok = True
        for spec in args.sources:
            label, rest = spec.split("=", 1)
            path, _, dx_s = rest.rpartition(":")
            ok = bool(sources(path, label, float(dx_s) if dx_s else DX)) and ok
        return 0 if ok else 2
    if args.per_area:
        legs = []
        for spec in args.per_area:
            label, rest = spec.split("=", 1)
            bits = rest.split(":")
            path = bits[0]
            d = float(bits[1]) if len(bits) > 1 and bits[1] else DX
            f = bits[2] if len(bits) > 2 else "3d"
            if f not in ("3d", "ax"):
                print("NO TEETH: unknown format %r (use 3d or ax)" % f)
                return 2
            rows = per_area(path, label, d, DT, f)
            if not rows:
                return 2
            legs.append((label, rows))
        per_area_ratios(legs)
        return 0
    if args.bands:
        for spec in args.bands:
            label, rest = spec.split("=", 1)
            bits = rest.split(":")
            path = bits[0]
            d = float(bits[1]) if len(bits) > 1 and bits[1] else DX
            f = bits[2] if len(bits) > 2 else "3d"
            if f not in ("3d", "ax"):
                print("NO TEETH: unknown format %r (use 3d or ax)" % f)
                return 2
            if bands(path, label, d, DT, f) is None:
                return 2
        return 0
    if args.dense:
        ok = True
        for spec in args.dense:
            label, rest = spec.split("=", 1)
            path, _, dx_s = rest.rpartition(":")
            got = dense(path, label, float(dx_s) if dx_s else DX, DT, args.until)
            ok = bool(got) and ok
        return 0 if ok else 2
    s3d = series(args.t3d, "3D", args.dx3d)
    sax = series(args.tax, "ax", args.dxax)
    b3, ba = book(s3d), book(sax)
    if b3 and ba:
        print("book: V_solid 3D=%.6e ax=%.6e (rel %.2e)   m_wood 3D=%.6e ax=%.6e (rel %.2e)"
              % (b3["v_solid"], ba["v_solid"], abs(b3["v_solid"] / ba["v_solid"] - 1.0),
                 b3["m_wood"], ba["m_wood"], abs(b3["m_wood"] / ba["m_wood"] - 1.0)))
        if abs(b3["v_solid"] / ba["v_solid"] - 1.0) > 0.05 or abs(b3["m_wood"] / ba["m_wood"] - 1.0) > 0.05:
            print("NO TEETH: the two legs disagree on the solid book by >5%% -- wrong --dx?")
            return 2
    if args.abs:
        a3 = absolute(s3d, "3D", args.m0_3d)
        aa = absolute(sax, "ax", args.m0_ax)
        if a3 and aa:
            print("")
            print("%-24s %12s %12s %10s" % ("ratio 3D/ax", "value", "ax", "3D/ax"))
            for key, unit in (("V_solid", "m3"), ("C_tot", "J/K"), ("E", "J"),
                              ("Ts_bar", "K")):
                v3, va = a3[key], aa[key]
                print("%-24s %12.6e %12.6e %10.4f" % (key + " [" + unit + "]", v3, va,
                                                       v3 / va if va else float("nan")))
            if args.m0_3d and args.m0_ax:
                e3, ea = a3["E"] / args.m0_3d, aa["E"] / args.m0_ax
                print("%-24s %12.6e %12.6e %10.4f" % ("E/m0 [J/kg]", e3, ea,
                                                       e3 / ea if ea else float("nan")))
        return 0
    r3 = rows(s3d)
    ra = rows(sax)
    table("3D", r3)
    table("ax", ra)
    ratios(r3, ra)
    print("")
    print("E_stored = sum cp_s*rhos*dTs*V; Qex = analytic_exchange_heat; Qrad = radiation;")
    print("Qrxn = residual (reaction heat + conduction net). Shares of E_stored.")


if __name__ == "__main__":
    main()
