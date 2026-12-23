"""Role: A/B the two solid-conduction operators on chemistry-free legs (`Q8`).

Callers: manual campaign tooling (acceptance audit 5.76), no imports from src.

Compares two checkpoint directories that differ only by the `solidConduction` key and
prints, per common frame: TS mean/max, TF mean, the stored solid excess enthalpy
`sum(solid*(TS-305)*dx^3) * rho*cp`, the enthalpy difference between the two arms and
the power it implies, plus max|dTS| over solid cells and the solid integrals (a probe
liveness check: they must be equal on chemistry-free legs).

Exit codes: 0 = at least one common frame read, 2 = NO TEETH (no common frame).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
V_REF = 250.0
V_SCALE = 2050.0
CP_SOLID = 1800.0      # J/(kg K), park6 wood
RHO_MATRIX = 1050.0    # kg/m^3; the frame carries the BED density rhos = solid*RHO_MATRIX


def _stats(path: pathlib.Path, dx: float, rho_cp: float) -> dict:
    with np.load(path) as z:
        t = float(z["t"])
        solid = z["solid"]
        rho_s = (z["rhos"] if "rhos" in z.files else RHO_MATRIX * solid)
        ts = V_REF + V_SCALE * z["TS_S"]
        tf = V_REF + V_SCALE * z["TF_S"]
    env = solid > 0
    if not env.any():
        raise SystemExit("NO TEETH: no solid cells in %s" % path)
    vol = dx ** 3
    return {
        "t": t,
        "solid_sum": float(solid.sum()),
        # cp*rhos, not rho_cp*solid: rhos already is solid*RHO_MATRIX, so the old
        # form understated the stored enthalpy by 1/solid = 1.667 (audit 5.145).
        "excess": float((CP_SOLID * rho_s * (ts - 305.0) * vol).sum()),
        "mass": float((rho_s * vol).sum()),
        "ts_mean": float(ts[env].mean()),
        "ts_max": float(ts[env].max()),
        "tf_mean": float(tf[env].mean()),
        "ts": ts,
        "env": env,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg-a", required=True, help="directory with step_*.npz (arm A)")
    ap.add_argument("--leg-b", required=True, help="directory with step_*.npz (arm B)")
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--rho-cp", type=float, default=630.0 * 1800.0,
                   help="volumetric capacity of the solid material [J/(m3 K)]")
    args = ap.parse_args(argv)

    a_dir = pathlib.Path(args.leg_a)
    b_dir = pathlib.Path(args.leg_b)
    frames: list[tuple[pathlib.Path, pathlib.Path]] = []
    for pa in sorted(a_dir.glob("step_*.npz")):
        pb = b_dir / pa.name
        if pb.is_file():
            frames.append((pa, pb))
    if not frames:
        print("NO TEETH: no common frame name in %s and %s" % (a_dir, b_dir))
        return 2

    print("# A=%s  B=%s  rho*cp=%.4e J/(m3 K)" % (a_dir, b_dir, args.rho_cp))
    print("# %8s %9s %9s %9s %9s %12s %12s %10s %8s %9s %9s"
          % ("t[s]", "TSmeanA", "TSmeanB", "TSmaxA", "TSmaxB",
             "excA[J]", "excB[J]", "dE[J]", "P[W]", "solidA", "solidB"))
    for pa, pb in frames:
        a = _stats(pa, args.dx, args.rho_cp)
        b = _stats(pb, args.dx, args.rho_cp)
        if a["env"].shape != b["env"].shape:
            print("SKIP %s: shape mismatch" % pa.name)
            continue
        d_e = b["excess"] - a["excess"]
        d_t = float(np.abs(a["ts"] - b["ts"])[a["env"]].max())
        print("%10.3f %9.2f %9.2f %9.2f %9.2f %12.1f %12.1f %+10.1f %+8.2f %9.3f %9.3f  max|dT|=%6.2f"
              % (a["t"], a["ts_mean"], b["ts_mean"], a["ts_max"], b["ts_max"],
                 a["excess"], b["excess"], d_e, d_e / max(a["t"], 1e-9),
                 a["solid_sum"], b["solid_sum"], d_t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
