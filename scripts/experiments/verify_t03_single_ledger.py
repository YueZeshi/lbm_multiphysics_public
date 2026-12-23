"""Single-ledger verification of the T03 736 K p3 mass budget.

Usage (from repo root, LBM venv python):
    python -X utf8 scripts/experiments/verify_t03_single_ledger.py [_mcons]

Solid ledger: physical kg, S_phys = integral(drho) versus dM_s.
Gas ledger: lattice mass, S_lat = integral(drho/(rho_lat*P0/(R*T_f))) versus dM_g_lat,
with T_f from TF_S normalisation. Follows reviews/2026-12-02_T03_mass_closure_resolved.md.
Writes _tmp/t03_single_ledger<suffix>.json (gitignored scratch).
"""
import json, math, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
BASE = ROOT / "runs" / "cf_t03_2026-12-02"
SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""
DX, DT = 0.001, 0.0025
NR, NZ = 54, 300
RGAS = 8.314462618 / (28.0134e-3)
P0 = 100000.0
TF_REF, TF_SCALE = 250.0, 2050.0
RROW = (np.arange(NR) + 0.5) * DX
VRING = 2.0 * math.pi * RROW * DX * DX
RING_FLUX = VRING / DT
STEPS_PER_CKPT = int(round(5.0 / DT))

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

def source_integrals(z):
    drho = z["drho"]
    rho = z["rho"]
    tf = TF_REF + z["TF_S"] * TF_SCALE
    sphys = float(np.sum(drho * VRING[:, None]))
    conv = drho / (rho * (P0 / (RGAS * tf)))
    slat = float(np.sum(conv * VRING[:, None]))
    return sphys, slat

def face_flux(z):
    rho = z["rho"]; vz = z["v"][:, :, 1]
    inlet = float(np.sum(rho[:, 0] * np.maximum(vz[:, 0], 0.0) * RING_FLUX))
    outlet = float(np.sum(rho[:, -1] * vz[:, -1] * RING_FLUX))
    return inlet, outlet

def main():
    csvdir = BASE / ("T736_p3" + SUFFIX)
    ck = checkpoint_table(BASE / ("checkpoint_T736_p3" + SUFFIX))
    series = {f.stem: csv_series(f) for f in csvdir.glob("*.csv")}
    def mass(key):
        return {round(float(t), 3): float(v) for t, v in series[key][:, :2]}
    mg = mass("rho_global_integral")
    solid_keys = ["wood_S_global_integral", "intermediate_S_global_integral", "char_S_global_integral"]
    times = sorted(mg)
    ms = {t: sum(mass(k).get(t, 0.0) for k in solid_keys) for t in times}
    sphys = []; slat = []
    for t, p in ck:
        a, b = source_integrals(np.load(p))
        sphys.append(a); slat.append(b)
    cum_s = [0.0]; cum_l = [0.0]
    for i in range(1, len(ck)):
        n = STEPS_PER_CKPT
        cum_s.append(cum_s[-1] + 0.5 * (sphys[i-1] + sphys[i]) * n)
        cum_l.append(cum_l[-1] + 0.5 * (slat[i-1] + slat[i]) * n)
    flux = [(t,) + face_flux(np.load(p)) for t, p in ck]
    cin = [0.0]; cout = [0.0]
    for (t0, i0, o0), (t1, i1, o1) in zip(flux, flux[1:]):
        cin.append(cin[-1] + 0.5 * (i0 + i1) * (t1 - t0))
        cout.append(cout[-1] + 0.5 * (o0 + o1) * (t1 - t0))
    fin = {round(t, 3): v for (t, _, _), v in zip(flux, cin)}
    fout = {round(t, 3): v for (t, _, _), v in zip(flux, cout)}
    src_s = {round(t, 3): v for (t, v) in zip([x[0] for x in ck], cum_s)}
    src_l = {round(t, 3): v for (t, v) in zip([x[0] for x in ck], cum_l)}
    report = {"suffix": SUFFIX, "rgas": RGAS, "mg0": mg[times[0]], "ms0": ms[times[0]], "rows": []}
    for t in times:
        tt = round(t, 3)
        if tt not in fin or tt not in src_s:
            continue
        dms = ms[tt] - ms[times[0]]
        dmg = mg[tt] - mg[times[0]]
        net = fin[tt] - fout[tt]
        report["rows"].append({"t": tt,
            "solid_phys": {"S": src_s[tt], "dMs": dms, "res": dms + src_s[tt]},
            "gas_lat": {"S": src_l[tt], "Fnet": net, "dMg": dmg,
                        "res": dmg - (src_l[tt] + net),
                        "pct_of_Mg0": 100.0 * abs(dmg - (src_l[tt] + net)) / abs(mg[times[0]])}})
    target = ROOT / "_tmp" / ("t03_single_ledger" + SUFFIX + ".json")
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", target, "ckpts", len(ck))
    for row in report["rows"]:
        if row["t"] in (25.0, 125.0, 255.0, 400.0, 550.0, 650.0):
            g = row["gas_lat"]
            print("GAS", row["t"], "res", g["res"], "pct", g["pct_of_Mg0"],
                  "S", g["S"], "Fnet", g["Fnet"], "dMg", g["dMg"],
                  "solid_res", row["solid_phys"]["res"])

if __name__ == "__main__":
    main()
