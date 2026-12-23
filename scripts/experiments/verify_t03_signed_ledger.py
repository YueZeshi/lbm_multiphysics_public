"""Reproduce the signed-flux T03 736 K mass ledger (zero-cut convention).

Usage (LBM venv, repo root):
    python -X utf8 scripts/experiments/verify_t03_signed_ledger.py \
        --case runs/cf_t03_2026-12-02 \
        --json _tmp/t03_signed_ledger.json

Companion to verify_t03_single_ledger.py. The only difference is the inlet
face flux: signed version uses sum(rho*vz) (full rho u.n), the clamped
version uses sum(rho*max(vz,0)) (inlet-only interpretation). See
reviews/2026-12-03_T03_flux_caliber_resolution.md in the doc repo.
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
    ap.add_argument("--case", default="runs/cf_t03_2026-12-02")
    ap.add_argument("--json", default="_tmp/t03_signed_ledger.json")
    a = ap.parse_args()
    root = Path(a.case)
    ck = []
    ckdir = root / "checkpoint_T736_p3" if (root / "checkpoint_T736_p3").is_dir() else root / "ckpt_T736_p3"
    for p in ckdir.glob("step_*.npz"):
        m = re.search(r"step_(\d+)", p.name)
        if m:
            ck.append((int(m.group(1)) * DT, p))
    ck.sort()
    vals = [frame_values(p) for _, p in ck]
    times = [t for t, _ in ck]
    s_lat = []
    acc = 0.0
    for v in vals:
        acc += v[0] * 2000.0  # per-frame drho is a per-step rate; 2000 steps per frame
        s_lat.append(acc)
    fnet_signed = integrate(times, [v[1] - v[3] for v in vals])
    fnet_clamped = integrate(times, [v[2] - v[3] for v in vals])
    mass = {}
    for line in (root / "T736_p3" / "rho_global_integral.csv").read_text(encoding="utf-8-sig").splitlines():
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
    print("wrote", out, "frames", len(ck))
    for row in rows:
        if row["t"] in (255.0, 400.0, 550.0, 650.0):
            print("T03", row["t"], "pct_signed", row["pct_signed"],
                  "pct_clamped", row["pct_clamped"],
                  "fnet_signed", row["fnet_signed"],
                  "fnet_clamped", row["fnet_clamped"],
                  "backflow_cells", row["backflow_cells"])

if __name__ == "__main__":
    main()