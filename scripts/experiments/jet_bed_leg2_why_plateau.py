"""Why is the leg-2 axial TF profile a flat ~527 K plateau from z=25 to z=250 mm?

The user spotted it from the figure and the arithmetic backs the suspicion:
    inlet velocity 0.02 m/s, 8000 steps * DT 6.5703e-5 = 0.526 s
    => the gas front has travelled 0.02 * 0.526 = 10.5 mm
    gas conduction, alpha_f 1e-4 m^2/s => sqrt(4 alpha t) = 14.5 mm
Neither reaches z = 50 mm, yet the profile is already ~527 K there and flat all
the way to z = 250 mm.  And it cannot be the solid: TS on the axis reads 300.00 K
at every station, so the gas is not equilibrating with a cold bed either.

Three candidates, and they are separable by reading at step 0:
  A. the INITIALISATION already put 527 K in the interior (not 300 K)
  B. my S -> T conversion is wrong, so "527 K" is an artefact of the readout
  C. the temperature really does spread that fast, i.e. something transports it
     at ~250 mm / 0.526 s = 0.475 m/s, 24x the gas velocity

Reads TF.S/TS.S at step 0 and at 10/100/1000/8000 steps, and prints both the raw
normalized S and the converted Kelvin, so A and B are distinguishable.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

CFG = ROOT / "configs" / "studies" / "jet_bed_ax_leg2.yaml"
STATIONS_MM = [2, 10, 20, 50, 95, 132, 175, 220, 260, 264]


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "why" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "why" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("why")
    log.addHandler(logging.NullHandler())
    r = SimulationRunner(cfg, log)
    r._load_all(False)
    r._load_initial(None)
    lb = r.lb
    lb.init_simulation()

    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    u = float(cfg["boundaryCondition"]["down"]["flow"]["velocity"][1])
    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    trs = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]
    lo_f, hi_f = float(trf[0]), float(trf[1])
    lo_s, hi_s = float(trs[0]), float(trs[1])

    print(f"lattice DX={dx:g} DT={dt:g} u={u} m/s;  "
          f"Trange fluid {trf} solid {trs}")
    print(f"gas front after N steps = {u}*N*{dt:g} m")
    print()
    js = {z: min(max(int(round(z * 1e-3 / dx)), 0), lb.nz - 1)
          for z in STATIONS_MM}

    hdr = f"{'step':>6} {'t[s]':>8} {'front[mm]':>10} "
    for z in STATIONS_MM:
        hdr += f"{('z' + str(z)):>8}"
    print("--- TF in K (axis row i=0) ---")
    print(hdr)

    for n in (0, 10, 100, 1000, 8000):
        if n:
            for _ in range(n if n > 10 else 1):
                lb.step()
            if n > 10:
                pass
        S = lb.TF.S.to_numpy().astype(np.float64)
        row = f"{n:>6} {n*dt:>8.4f} {u*n*dt*1e3:>10.2f} "
        for z in STATIONS_MM:
            row += f"{lo_f + S[0, js[z]]*(hi_f-lo_f):>8.2f}"
        print(row)
        if n == 0:
            print("     raw S at step 0:",
                  {z: round(float(S[0, js[z]]), 6) for z in STATIONS_MM[:5]})

    # step the remaining way to 8000 in one go if the loop above did not
    S = lb.TF.S.to_numpy().astype(np.float64)
    Sn = lb.TS.S.to_numpy().astype(np.float64)
    print()
    print("--- TS in K (axis row i=0) at the end ---")
    row = f"{'':>6} {'':>8} {'':>10} "
    for z in STATIONS_MM:
        row += f"{lo_s + Sn[0, js[z]]*(hi_s-lo_s):>8.2f}"
    print(row)
    print()
    print("full-field at the end:")
    Tf = lo_f + S * (hi_f - lo_f)
    Ts = lo_s + Sn * (hi_s - lo_s)
    print(f"  TF min={Tf.min():.2f} max={Tf.max():.2f} mean={Tf.mean():.2f} K")
    print(f"  TS min={Ts.min():.2f} max={Ts.max():.2f} mean={Ts.mean():.2f} K")
    # is TF uniform in z over the interior?  that is what the plateau means
    mid = Tf[:, int(30e-3/dx):int(240e-3/dx)]
    print(f"  TF interior (z 30..240 mm): min={mid.min():.2f} "
          f"max={mid.max():.2f}  peak-to-peak={mid.max()-mid.min():.3f} K")
    print(f"  TF radial variation at z=132 mm: "
          f"{Tf[:, js[132]].min():.2f}..{Tf[:, js[132]].max():.2f} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
