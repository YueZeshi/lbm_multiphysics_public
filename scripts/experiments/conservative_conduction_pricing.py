"""Price the conservative (face-flux) conduction fix over a WHOLE archived leg, not one frame.

Role:
    Audit 5.50 measured that the temperature-form scalar operator invents 3.2-8.5 J/s on the real
    park6 field; audit 5.51 priced the capacity floor that makes the conservative (face-flux) form
    affordable (3e-3*C_max buys the 89 substeps back). Both were measured on SINGLE frames. This
    probe integrates the two identities over every archived frame pair of a leg, so the number that
    matters for acceptance -- how many joules the fix removes and how many it leaves -- is a leg
    total rather than an instantaneous rate:
      drift = sum over faces of A*flux_D*(C_a - C_b): the energy the temperature form moves without
              booking it (flux_D uses the harmonic mean of k/C, i.e. what BGK diffuses);
      leak  = sum over faces of A*flux_k*(C_a/Ceff_a - C_b/Ceff_b): the residual the floored
              conservative form leaves (flux_k uses the harmonic mean of k).
    Both are instantaneous rates [J/s] on the archived field; a window integrates them by the
    trapezoid of its two endpoints. The heat exposure of the floored cells is the share of
    sum(|TS_dS|*C*V) that sits in them, i.e. how much of the legacy source path sees the floor.
    --floor-k scales the conductivity by the same factor as the capacity (alpha unchanged), which
    answers whether the floor should be a pure inertia floor or an inertia-and-conduction floor.

Callers:
    pytest tests/core/test_conservative_conduction_pricing.py
    python scripts/experiments/conservative_conduction_pricing.py \
        --leg ax=runs/_axprobe/T783_ax150_eqdepth/ckpt:0.001:ax --gap ax=1173.93
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capacity_drift_on_real_field as cd

FLOOR_FACTOR = 3.0e-3
SMALL = cd.SMALL


def _pad3(arr):
    """ax checkpoints store (nr, nz); the face scan wants (nr, 1, nz)."""
    arr = np.asarray(arr)
    return arr[:, None, :] if arr.ndim == 2 else arr


def split_spec(spec):
    """LABEL=DIR:DX[:FMT]; the format token is the only non-numeric tail."""
    label, _, rest = spec.partition("=")
    parts = rest.split(":")
    if not label or len(parts) < 2:
        raise SystemExit(f"bad --leg {spec!r}: want LABEL=DIR:DX[:FMT]")
    fmt = "3d"
    try:
        dx = float(parts[-1])
    except ValueError:
        fmt = parts[-1]
        parts = parts[:-1]
        dx = float(parts[-1])
    folder = ":".join(parts[:-1])
    if not folder:
        raise SystemExit(f"bad --leg {spec!r}: want LABEL=DIR:DX[:FMT]")
    return label, folder, dx, fmt


def frame_paths(folder):
    p = Path(folder)
    if p.is_file():
        return [p]
    hits = sorted(p.glob("step_*.npz"))
    return hits or sorted(p.glob("*.npz"))


def load_frame(path, label, dx, fmt):
    """Same capacity/conductivity book as capacity_drift_on_real_field.load_leg, plus TS_dS."""
    d = dict(np.load(path, allow_pickle=False))
    ts_s = np.asarray(d["TS_S"], dtype=np.float64)
    solid = np.asarray(d["solid"], dtype=np.float64)
    rhos = np.asarray(d["rhos"], dtype=np.float64)
    total = np.zeros_like(solid)
    cp = np.zeros_like(solid)
    kk = np.zeros_like(solid)
    for name in cd.CP_SOLID:
        key = "specie_" + name + "_S"
        if key not in d:
            continue
        arr = np.asarray(d[key], dtype=np.float64)
        total += arr
        cp += arr * cd.CP_SOLID[name]
        kk += arr * cd.K_SOLID[name]
    safe = np.maximum(total, SMALL)
    ds = np.asarray(d["TS_dS"], dtype=np.float64) if "TS_dS" in d else np.zeros_like(solid)
    return {
        "label": label,
        "dx": dx,
        "fmt": fmt,
        "path": str(path),
        "t": float(np.asarray(d["t"]).ravel()[0]),
        "temp": cd.V_REF + cd.V_SCALE * ts_s,
        "cap": (cp / safe) * np.maximum(rhos, 0.0),
        "k": kk / safe,
        "active": solid > 0.0,
        "ds": ds,
    }


def floored_cap(leg, factor):
    cap = leg["cap"]
    act = leg["active"]
    if not act.any():
        return cap.copy(), np.zeros(cap.shape, dtype=bool)
    ref = float(cap[act].max())
    eff = np.maximum(cap, factor * ref) if factor > 0 else cap.copy()
    return eff, (eff > cap) & act


def substeps(leg, cap_eff, dt=cd.DT):
    act = leg["active"]
    if not act.any():
        return 1
    dmax = float((leg["k"][act] / np.maximum(cap_eff[act], SMALL)).max())
    return max(1, int(np.ceil(1.1 * 6.0 * dmax * dt / leg["dx"] ** 2)))


def _volume(leg, temp):
    leg2, temp2 = cd.pad(dict(leg, temp=temp))
    vol, _ = cd.geometry(leg2, temp2)
    return leg2, temp2, vol


def energy(leg):
    leg2, temp2, vol = _volume(leg, leg["temp"])
    act = leg2["active"]
    return float((leg2["cap"] * (temp2 - cd.V_REF) * vol * np.where(act, 1.0, 0.0)).sum())


def scan(leg, cap_eff, k_eff=None):
    """Return (drift, leak) in J/s: the exact unbooked energy of the temperature form and the
    residual of the floored conservative form, on the same face areas and volumes."""
    leg2, temp, vol = _volume(leg, leg["temp"])
    cond_own = _pad3(leg2["k"])
    dx = leg["dx"]
    _, areas = cd.geometry(leg2, temp)
    cap = _pad3(leg2["cap"])
    cond = cond_own if k_eff is None else _pad3(k_eff)
    act = leg2["active"]
    cap_eff = _pad3(cap_eff)
    drift = 0.0
    leak = 0.0
    for axis in range(3):
        if temp.shape[axis] < 2:
            continue
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        lo = tuple(lo)
        hi = tuple(hi)
        fs = [slice(None)] * 3
        fs[axis] = slice(1, -1)
        area = areas[axis][tuple(fs)]
        both = act[lo] & act[hi]
        gap = np.where(both, temp[hi] - temp[lo], 0.0)
        kl = cond[lo]
        kh = cond[hi]
        coef_k = 2.0 * kl * kh / np.maximum(kl + kh, SMALL)
        flux_k = np.where(both, coef_k * gap / dx, 0.0)
        dl = cond_own[lo] / np.maximum(cap[lo], SMALL)
        dh = cond_own[hi] / np.maximum(cap[hi], SMALL)
        coef_d = 2.0 * dl * dh / np.maximum(dl + dh, SMALL)
        flux_d = np.where(both, coef_d * gap / dx, 0.0)
        drift += float(np.where(both, area * flux_d * (cap[lo] - cap[hi]), 0.0).sum())
        ratio = np.where(both, cap[lo] / np.maximum(cap_eff[lo], SMALL)
                        - cap[hi] / np.maximum(cap_eff[hi], SMALL), 0.0)
        leak += float(np.where(both, area * flux_k * ratio, 0.0).sum())
    return drift, leak


def window_row(fa, fb, factor, floor_k):
    eff_a, raised_a = floored_cap(fa, factor)
    eff_b, raised_b = floored_cap(fb, factor)

    def k_eff(leg, eff):
        if not floor_k:
            return None
        return leg["k"] * eff / np.maximum(leg["cap"], SMALL)

    drift_a, leak_a = scan(fa, eff_a, k_eff(fa, eff_a))
    drift_b, leak_b = scan(fb, eff_b, k_eff(fb, eff_b))
    dt = fb["t"] - fa["t"]
    leg2, temp2, vol = _volume(fa, fa["temp"])
    act = leg2["active"]
    cap3 = _pad3(leg2["cap"])
    eff3 = _pad3(eff_a)
    raise3 = _pad3(raised_a)
    share = 100.0 * float(((eff3 - cap3) * vol)[act].sum()) / max(float((cap3 * vol)[act].sum()), SMALL)
    ds = np.abs(_pad3(leg2["ds"])) * cap3 * vol
    ds_tot = float(ds[act].sum())
    ds_raised = float(ds[raise3].sum())
    return {
        "t0": fa["t"],
        "t1": fb["t"],
        "dt": dt,
        "steps": int(round(dt / cd.DT)),
        "drift_rate": 0.5 * (drift_a + drift_b),
        "leak_rate": 0.5 * (leak_a + leak_b),
        "drift": 0.5 * (drift_a + drift_b) * dt,
        "leak": 0.5 * (leak_a + leak_b) * dt,
        "raised": int(raised_a.sum()),
        "share": share,
        "sub_before": substeps(fa, fa["cap"]),
        "sub_after": substeps(fa, eff_a),
        "ds_tot": ds_tot,
        "ds_raised": ds_raised,
    }


def probe(label, folder, dx, fmt, factor, floor_k):
    paths = frame_paths(folder)
    if len(paths) < 2:
        raise SystemExit(
            f"NO TEETH: leg {label} has {len(paths)} frame(s) under {folder}; a leg total needs 2"
        )
    frames = [load_frame(p, label, dx, fmt) for p in paths]
    out = {"label": label, "fmt": fmt, "dx": dx, "nframes": len(frames),
           "t0": frames[0]["t"], "t1": frames[-1]["t"], "rows": [],
           "drift": 0.0, "leak": 0.0, "ds_tot": 0.0, "ds_raised": 0.0,
           "raised": 0, "share": 0.0, "sub_before": 1, "sub_after": 1,
           "e0": energy(frames[0]), "e1": energy(frames[-1]),
           "cells": int(frames[-1]["active"].sum())}
    for fa, fb in zip(frames[:-1], frames[1:]):
        row = window_row(fa, fb, factor, floor_k)
        out["rows"].append(row)
        out["drift"] += row["drift"]
        out["leak"] += row["leak"]
        out["ds_tot"] += row["ds_tot"]
        out["ds_raised"] += row["ds_raised"]
        out["raised"] = max(out["raised"], row["raised"])
        out["share"] = max(out["share"], row["share"])
        out["sub_before"] = max(out["sub_before"], row["sub_before"])
        out["sub_after"] = max(out["sub_after"], row["sub_after"])
    return out


def format_report(row, gap=None):
    span = row["t1"] - row["t0"]
    lines = [f'leg {row["label"]} fmt={row["fmt"]} dx={row["dx"]:.4g} frames={row["nframes"]} '
             f't={row["t0"]:.3f}..{row["t1"]:.3f} s cells={row["cells"]} '
             f'E {row["e0"]:.4e} -> {row["e1"]:.4e} J']
    for r in row["rows"]:
        lines.append(f'  window {r["t0"]:7.2f}-{r["t1"]:7.2f} s ({r["steps"]:6d} steps): '
                     f'drift {r["drift"]:+10.3f} J ({r["drift_rate"]:+8.4f} J/s)  '
                     f'leak {r["leak"]:+9.4f} J  raised {r["raised"]:5d} cells  '
                     f'cap share {r["share"]:8.4f} %  substeps {r["sub_before"]:3d} -> {r["sub_after"]}')
    drift = row["drift"]
    leak = row["leak"]
    pct = 100.0 * leak / drift if drift else 0.0
    lines.append(f'  TOTAL drift {drift:+11.3f} J over {span:.3f} s ('
                 f'{drift / span if span else 0.0:+.4f} J/s); floored leak {leak:+11.4f} J = '
                 f'{pct:.3f} % of the drift')
    if gap:
        lines.append(f'  ledger gap {gap:+.3f} J -> the operator drift is {100.0 * drift / gap:.1f} % of it')
    expo = 100.0 * row["ds_raised"] / row["ds_tot"] if row["ds_tot"] else 0.0
    lines.append(f'  floored cells: <= {row["raised"]} cells, <= {row["share"]:.4f} % of the capacity, '
                 f'heat exposure {expo:.3f} % of sum(|TS_dS|*C*V)')
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", default=[], help="LABEL=DIR:DX[:FMT]")
    ap.add_argument("--factor", type=float, default=FLOOR_FACTOR)
    ap.add_argument("--floor-k", action="store_true", help="scale k by the same factor as C")
    ap.add_argument("--gap", action="append", default=[], help="LABEL=J from the enthalpy ledger")
    args = ap.parse_args(argv)
    if not args.leg:
        print("NO TEETH: needs at least one --leg LABEL=DIR:DX[:FMT]")
        return 2
    gaps = {}
    for item in args.gap:
        k, _, v = item.partition("=")
        gaps[k] = float(v)
    for spec in args.leg:
        label, folder, dx, fmt = split_spec(spec)
        row = probe(label, folder, dx, fmt, args.factor, args.floor_k)
        print(format_report(row, gaps.get(label)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
