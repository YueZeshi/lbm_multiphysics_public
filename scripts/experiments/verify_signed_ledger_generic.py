"""Generalized signed/clamped rho ledger audit for 5 s checkpoint legs.

Usage (LBM venv, repo root):
    python -X utf8 scripts/experiments/verify_signed_ledger_generic.py \
        --case <run-root> --ckpt <ckpt-dir> --csv <relative-rho-csv> \
        --steps-per-frame 2000 --json <out.json> --mark 280

Same algorithm as verify_t03_signed_ledger.py but case/checkpoint/CSV names are
arguments, so it can audit 633/879 K T08b legs without hard-coded T736 paths.
"""

import argparse, json, math, re
from pathlib import Path
import numpy as np

DX, DT = 0.001, 0.0025
NR, NZ = 54, 300
RGAS = 8.314462618 / 28.0134e-3
P0 = 100000.0
TF_REF, TF_SCALE = 250.0, 2050.0

def frame_values(path):
    z = np.load(path)
    rho = z["rho"]; drho = z["drho"]; vz = z["v"][:, :, 1]
    tf = TF_REF + z["TF_S"] * TF_SCALE
    r = (np.arange(NR) + 0.5) * DX
    vol = 2.0 * math.pi * r * DX * DX
    lam = P0 / (RGAS * tf)
    s_lat = float(np.sum(drho / (rho * lam) * vol[:, None]))
    flux_in_signed = float(np.sum(rho[:, 0] * vz[:, 0] * vol)) / DT
    flux_in_clamped = float(np.sum(rho[:, 0] * np.maximum(vz[:, 0], 0.0) * vol)) / DT
    flux_out = float(np.sum(rho[:, -1] * vz[:, -1] * vol)) / DT
    backflow = int(np.count_nonzero(vz[:, 0] < 0.0))
    return s_lat, flux_in_signed, flux_in_clamped, flux_out, backflow

def integrate(times, vals):
    out = [0.0]
    for i in range(1, len(times)):
        out.append(out[-1] + 0.5 * (vals[i - 1] + vals[i]) * (times[i] - times[i - 1]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--steps-per-frame", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--json", required=True)
    ap.add_argument("--mark", type=float, action="append", default=[])
    a = ap.parse_args()
    root = Path(a.case)
    ckdir = root / a.ckpt
    ck = []
    for p in ckdir.glob("step_*.npz"):
        m = re.search(r"step_(\d+)", p.name)
        if m:
            ck.append((int(m.group(1)) * a.dt, p))
    ck.sort()
    vals = [frame_values(p) for _, p in ck]
    times = [t for t, _ in ck]
    s_lat = []
    acc = 0.0
    for v in vals:
        acc += v[0] * a.steps_per_frame
        s_lat.append(acc)
    fnet_signed = integrate(times, [v[1] - v[3] for v in vals])
    fnet_clamped = integrate(times, [v[2] - v[3] for v in vals])
    mass = {}
    for line in (root / a.csv).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#") or "t (s)" in line or not line.strip():
            continue
        t, v = [float(x) for x in line.split(",")][:2]
        mass[round(t, 3)] = v
    m0 = mass[min(mass)]
    rows = []
    for i, t in enumerate(times):
        tt = round(t, 3)
        if tt not in mass:
            continue
        dmg = mass[tt] - m0
        rows.append(dict(t=tt, s_lat=s_lat[i], dmg=dmg,
                         fnet_signed=fnet_signed[i], fnet_clamped=fnet_clamped[i],
                         res_signed=dmg - (s_lat[i] + fnet_signed[i]),
                         res_clamped=dmg - (s_lat[i] + fnet_clamped[i]),
                         pct_signed=100.0 * abs(dmg - (s_lat[i] + fnet_signed[i])) / abs(m0),
                         pct_clamped=100.0 * abs(dmg - (s_lat[i] + fnet_clamped[i])) / abs(m0),
                         backflow_frames=sum(1 for v in vals[:i + 1] if v[4] > 0),
                         backflow_cells=sum(v[4] for v in vals[:i + 1])))
    out = Path(a.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(m0=m0, frames=len(ck), rows=rows), indent=2), encoding="utf-8")
    print("wrote", out, "frames", len(ck), "rows", len(rows))
    for row in rows:
        if row["t"] in a.mark:
            print(row["t"], "pct_signed", row["pct_signed"], "pct_clamped", row["pct_clamped"],
                  "res_signed", row["res_signed"], "backflow_cells", row["backflow_cells"])

if __name__ == "__main__":
    main()
