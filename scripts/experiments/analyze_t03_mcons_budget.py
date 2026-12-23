"""Post-process T736_p3_mcons (fixed-source bookkeeping): mass budget + T05 closure.

Usage (from repo root, LBM venv python):
    python -X utf8 scripts/experiments/analyze_t03_mcons_budget.py
Writes _tmp/t03_mcons_report_mcons.json (gitignored scratch).
"""
import json, math, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = ROOT / "runs" / "cf_t03_2026-12-02"
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else "_mcons"
DX, DT = 0.001, 0.0025
NR, NZ = 54, 300
RGAS = 8.314462618 / (28.0134e-3)
P0, TREF = 100000.0, 305.0
LAM0 = P0 / (RGAS * TREF)
RROW = (np.arange(NR) + 0.5) * DX
RING = 2.0 * math.pi * RROW * DX * DX / DT

def csv_series(path):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#") or "t (s)" in line or not line.strip():
            continue
        rows.append([float(x) for x in line.split(",")])
    return np.asarray(rows)

def checkpoint_table(ckdir):
    out = []
    for p in sorted(ckdir.glob("step_*.npz")):
        m = re.search(r"step_(\d+)", p.name)
        if m:
            out.append((int(m.group(1)) * DT, p))
    return out

def face_fluxes(ckpt):
    z = np.load(ckpt)
    rho = z["rho"]; vz = z["v"][:, :, 1]
    inlet = float(np.sum(rho[:, 0] * np.maximum(vz[:, 0], 0.0) * RING))
    outlet = float(np.sum(rho[:, -1] * vz[:, -1] * RING))
    return inlet, outlet

def main():
    csvdir = BASE / ("T736_p3" + SUFFIX)
    ck = checkpoint_table(BASE / ("checkpoint_T736_p3" + SUFFIX))
    series = {f.stem: csv_series(f) for f in csvdir.glob("*.csv")}
    def mass(key):
        a = series[key]
        return {round(float(t), 3): float(v) for t, v in a[:, :2]}
    mg = mass("rho_global_integral")
    solid_keys = ["wood_S_global_integral", "intermediate_S_global_integral", "char_S_global_integral"]
    times = sorted(mg)
    ms = {t: sum(mass(k).get(t, 0.0) for k in solid_keys) for t in times}
    flux = [(t,) + face_fluxes(p) for t, p in ck]
    cin = [0.0]; cout = [0.0]
    for (t0, i0, o0), (t1, i1, o1) in zip(flux, flux[1:]):
        cin.append(cin[-1] + 0.5 * (i0 + i1) * (t1 - t0))
        cout.append(cout[-1] + 0.5 * (o0 + o1) * (t1 - t0))
    fin = {round(t, 3): v for (t, _, _), v in zip(flux, cin)}
    fout = {round(t, 3): v for (t, _, _), v in zip(flux, cout)}
    report = {"lam0": LAM0, "budget": [], "t05": [], "checkpoints": len(ck)}
    for t in times:
        tt = round(t, 3)
        fi, fo = fin.get(tt), fout.get(tt)
        if fi is None or fo is None:
            continue
        msi, mgi = ms[tt], mg[tt]
        m0 = ms[0.0] + mgi if 0.0 in mg else ms[times[0]] + mg[times[0]]
        d_lat = (msi + mgi) - (ms[0.0] + mg[0.0])
        net_lat = fi - fo
        d_phys = (msi + LAM0 * mgi) - (ms[0.0] + LAM0 * mg[0.0])
        net_phys = LAM0 * net_lat
        report["budget"].append({"t": tt, "dM_lat": d_lat, "Fnet_lat": net_lat,
            "res_lat": d_lat - net_lat, "dM_phys": d_phys, "Fnet_phys": net_phys,
            "res_phys": d_phys - net_phys,
            "rel_phys": abs(d_phys - net_phys) / abs(ms[0.0] + LAM0 * mg[0.0])})
    for t, p in ck:
        if any(abs(t - x) < 1.3 for x in (0, 60, 120, 400, 650)):
            z = np.load(p)
            rho = z["rho"]
            phi = {k: z[f"specie_{k}_S"] * rho for k in ("N2", "tar", "syngas")}
            raw = sum(z[f"specie_{k}_S"] for k in phi)
            tot = sum(phi.values())
            report["t05"].append({"t": t, "raw_sum_mean": float(raw.mean()),
                "raw_sum_min": float(raw.min()), "raw_sum_max": float(raw.max()),
                "closure_err_max": float(np.max(np.abs(tot / np.maximum(rho, 1e-30) - 1.0))),
                "phi_mean": {k: float(v.mean()) for k, v in phi.items()},
                "neg_cells": int(sum((v < 0).sum() for v in phi.values())),
                "over1_cells": int(sum((v / np.maximum(tot, 1e-30) > 1).sum() for v in phi.values()))})
    target = ROOT / "_tmp" / ("t03_mcons_report" + SUFFIX + ".json")
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", target, "lam0", LAM0, "checkpoints", len(ck))
    for row in report["budget"]:
        if row["t"] in (25.0, 125.0, 255.0, 400.0, 550.0, 650.0):
            print("BUDGET", row)
    for row in report["t05"]:
        print("T05", row)

if __name__ == "__main__":
    main()