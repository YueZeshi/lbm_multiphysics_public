"""Judge arm B1 (879 K, 1.0 mm, deposition depth 0.7 -> 2.0 mm).

Role: applies the four criteria registered in design 8.76.61.3 (B1-A, B1-B', B1-P3,
B1-S) plus P2a/P2b, for the arm configs/park6_3d_2026-11-01/parity/
T879_3d150_dx1p0_b1depth2p0.yaml against the b07 chain it was cut from.
Callers: operator (manual); no test imports it.

Every criterion is computed from data on disk, never from a constant quoted in a
document: the measurement anchor is re-derived from the 879 K experiment CSV with
the same 1D bound used for the legs, and P2b re-reads both 60 s checkpoint frames.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from radial_conduction_reference import read_series, solve  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
BASE = os.path.join(ROOT, "runs", "_t879wet21ea40kepsb07", "T879")
ARM = os.path.join(ROOT, "runs", "_b1depth", "T879")
BASE_CFG = os.path.join(ROOT, "configs", "park6_3d_2026-11-01", "parity",
                         "T879_3d150_dx1p0_wet21p4_ea40k_epsT_b0p7p29.yaml")
ARM_CFG = os.path.join(ROOT, "configs", "park6_3d_2026-11-01", "parity",
                        "T879_3d150_dx1p0_b1depth2p0.yaml")
EXP = os.path.join(ROOT, "data", "reference", "park_macro_tga", "879K",
                   "experiment", "temperature_park.csv")
BASE_CKPT = os.path.join(ROOT, "runs", "_t879wet21ea40kepsb07", "ckpt", "step_0024000.npz")
ARM_CKPT = os.path.join(ROOT, "runs", "_b1depth", "ckpt", "step_0024000.npz")

RADIUS = 12.7e-3
K_SOLID = 0.2046
RHOCP = 1.134e6
DX = 1.0e-3
CP_SOLID = 1800.0      # J/(kg K), park6 wood
RHO_MATRIX = 1050.0    # kg/m^3; bed density rhos = solid * RHO_MATRIX
V_REF, V_SCALE = 250.0, 2050.0
TIMES = (20.0, 40.0, 60.0, 90.0, 120.0, 150.0)

# thresholds, design 8.76.61.3
A_MIN = 20.0
B_LO, B_HI = 25.0, 55.0
P3_TOL = 10.0
P2B_TOL = 0.05


def no_teeth(msg: str) -> None:
    print(f"NO TEETH: {msg}")
    raise SystemExit(2)


def leg(path: str) -> dict[str, object]:
    surf = os.path.join(path, "TS_surface_point.csv")
    cent = os.path.join(path, "TS_center_point.csv")
    for p in (surf, cent):
        if not os.path.exists(p):
            no_teeth(f"missing {p}")
    t_s, T_s = read_series(surf, None)
    t_c, T_c = read_series(cent, None)
    if len(t_s) < 50 or len(t_c) < 50:
        no_teeth(f"{path}: only {len(t_s)}/{len(t_c)} samples")
    t_end = min(float(t_s[-1]), float(t_c[-1]))
    keep = t_s <= t_end
    t_bc, T_bc = t_s[keep], T_s[keep]
    t_m, c_m, _mean, _alpha = solve(RADIUS, K_SOLID, RHOCP, t_bc, T_bc)
    rows = {}
    for tt in TIMES:
        if tt > t_m[-1] + 1e-9:
            continue
        i = int(np.argmin(np.abs(t_m - tt)))
        j = int(np.argmin(np.abs(t_c - tt)))
        rows[tt] = {
            "surface": float(np.interp(t_m[i], t_bc, T_bc)),
            "centre": float(T_c[j]),
            "bound": float(c_m[i]),
            "excess": float(T_c[j] - c_m[i]),
        }
    return {"rows": rows, "t_end": t_end, "n_s": len(t_s), "n_c": len(t_c)}


def experiment() -> dict[float, dict[str, float]]:
    t_s, T_s = read_series(EXP, "1")
    t_c, T_c = read_series(EXP, "2")
    keep = t_s <= min(t_s[-1], t_c[-1])
    t_m, c_m, _mean, _alpha = solve(RADIUS, K_SOLID, RHOCP, t_s[keep], T_s[keep])
    rows = {}
    for tt in TIMES:
        if tt > t_m[-1] + 1e-9:
            continue
        i = int(np.argmin(np.abs(t_m - tt)))
        j = int(np.argmin(np.abs(t_c - tt)))
        rows[tt] = {
            "surface": float(np.interp(t_m[i], t_s[keep], T_s[keep])),
            "centre": float(T_c[j]),
            "excess": float(T_c[j] - c_m[i]),
        }
    return rows


def dose(cfg_path: str) -> tuple[float, float]:
    cfg = yaml.safe_load(io.open(cfg_path, encoding="utf-8"))
    rad = cfg["radiationProperties"]
    thr = float(rad["bandThickness"])
    kap = float(rad["bandAbsorption"])
    passes = float(rad.get("bandPasses", 1.0))
    return 1.0 - np.exp(-kap * thr), passes


def stored(path: str) -> tuple[float, int, float]:
    if not os.path.exists(path):
        no_teeth(f"missing frame {path}")
    d = np.load(path, allow_pickle=False)
    sol = np.asarray(d["solid"], dtype=float)
    ts = V_REF + V_SCALE * np.asarray(d["TS_S"], dtype=float)
    n_solid = int((sol > 1e-9).sum())
    if n_solid == 0:
        no_teeth(f"{path}: zero solid cells")
    e = float(np.sum(CP_SOLID * RHO_MATRIX * sol * DX ** 3 * (ts - 305.0)))
    return e, n_solid, float(sol.sum() * DX ** 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default=ARM)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--skip-p2b", action="store_true", help="skip the 60 s frame book")
    a = ap.parse_args(argv)

    if not os.path.isdir(a.arm):
        no_teeth(f"arm directory absent: {a.arm}")
    base = leg(a.base)
    arm = leg(a.arm)
    ref = experiment()
    print("# base=%s (%d/%d samples, t_end %.1f s)"
          % (a.base, base["n_s"], base["n_c"], base["t_end"]))
    print("# arm =%s (%d/%d samples, t_end %.1f s)"
          % (a.arm, arm["n_s"], arm["n_c"], arm["t_end"]))
    print("# measurement=%s" % EXP)
    print("#   t   | surf_meas surf_base surf_arm | cen_meas cen_base cen_arm | ex_meas ex_base ex_arm")
    for tt in TIMES:
        if tt not in arm["rows"] or tt not in ref:
            print("  %5.0f | (missing)" % tt)
            continue
        r, b, x = ref[tt], base["rows"][tt], arm["rows"][tt]
        print("  %5.0f | %8.2f %8.2f %8.2f | %7.2f %7.2f %7.2f | %+7.2f %+7.2f %+7.2f"
              % (tt, r["surface"], b["surface"], x["surface"],
                 r["centre"], b["centre"], x["centre"],
                 r["excess"], b["excess"], x["excess"]))

    if 60.0 not in arm["rows"] or 150.0 not in arm["rows"]:
        no_teeth("the arm does not reach 60 s and 150 s; judge nothing before it does")

    res: list[tuple[str, bool, str]] = []
    if 60.0 in arm["rows"] and 60.0 in ref:
        ex = arm["rows"][60.0]["excess"]
        res.append(("B1-A  60 s excess >= +%.0f K" % A_MIN, ex >= A_MIN, "%.2f K" % ex))
        ok = B_LO <= ex <= B_HI
        res.append(("B1-B' 60 s excess in [+%.0f, +%.0f] K toward measured %+.2f"
                    % (B_LO, B_HI, ref[60.0]["excess"]), ok, "%.2f K" % ex))
    if 150.0 in arm["rows"] and 150.0 in ref:
        c = arm["rows"][150.0]["centre"]
        res.append(("B1-P3 |centre(150) - measured| <= %.0f K" % P3_TOL,
                    abs(c - ref[150.0]["centre"]) <= P3_TOL,
                    "%.2f K vs measured %.2f" % (c, ref[150.0]["centre"])))
        d_arm = arm["rows"][150.0]["surface"] - ref[150.0]["surface"]
        d_base = base["rows"][150.0]["surface"] - ref[150.0]["surface"]
        res.append(("B1-S  surface(150) offset narrows vs base",
                    abs(d_arm) < abs(d_base),
                    "arm %+.2f vs base %+.2f" % (d_arm, d_base)))
    p_b, n_b = dose(BASE_CFG)
    p_a, n_a = dose(ARM_CFG)
    res.append(("P2a  kappa*t dose identical", abs(p_a - p_b) <= 1e-12 and abs(n_a - n_b) <= 1e-12,
                "p %.12f/%.12f passes %.2f/%.2f" % (p_b, p_a, n_b, n_a)))
    if not a.skip_p2b:
        e_b, nc_b, vol_b = stored(BASE_CKPT)
        e_a, nc_a, vol_a = stored(ARM_CKPT)
        rel = (e_a - e_b) / e_b if e_b else float("nan")
        res.append(("P2b  60 s stored solid energy within %.0f %%" % (100 * P2B_TOL),
                    abs(rel) <= P2B_TOL,
                    "%.1f vs %.1f J (%+.2f %%), solid cells %d/%d, vol %.4e/%.4e m3"
                    % (e_a, e_b, 100 * rel, nc_a, nc_b, vol_a, vol_b)))

    print("")
    bad = 0
    for name, ok, detail in res:
        print("%-58s %-4s  %s" % (name, "PASS" if ok else "FAIL", detail))
        bad += 0 if ok else 1
    print("")
    print("VERDICT: %s (%d/%d)" % ("ADOPTABLE" if bad == 0 else "NOT ADOPTABLE",
                                   len(res) - bad, len(res)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
