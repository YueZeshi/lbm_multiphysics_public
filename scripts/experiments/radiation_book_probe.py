"""Does the kernel-booked radiation match its own closed form, one step at a time?

Role:
    Discriminator for the 12.8 % shortfall found in round 48 (audit 5.57.4): the solver
    written TS_dS at 879 K books less radiation than eps*sigma*(S/V)*(Tamb^4 - T^4).
    A uniform 10^3 porous block with the exchange switched OFF isolates the radiation
    term: one step from a known temperature gives dS*v_scale directly comparable with
    q*dt/(cp_s*rhos), with no window, no trapezoid and no transport in the way.
Callers:
    manual diagnosis (scripts/experiments, not a gate); --all runs one arm per process
    because two Taichi solvers in one process can access-violate (R60).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import taichi as ti

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import (  # noqa: E402
    COLLISION_MODEL,
    RADIATION_MODEL,
    STREAMING_MODEL,
)

DX = 1.0e-3
DT = 2.5e-3
N = 10
CP_F = 1000.0
CP_S = 1800.0
RHO_S = 630.0
EPS = 0.5
SV = 500.0
EMIS = 1.0
SIGMA = 5.67e-8
TRANGE = [250.0, 2300.0]


def quartic(T, T_amb):
    return T_amb ** 4 - T ** 4


def build(t_solid, t_amb):
    s = LBM3DSolver(
        X=N * DX, Y=N * DX, Z=N * DX, dx=DX, dt=DT,
        name="radiation_book", isThermal=True, isChemical=False,
        isRadiation=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_capacity(CP_F)
    s.set_solid_capacity(CP_S)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.set_solid_thermal_diff(2.0e-7)
    s.set_heat_exchange_coef(0.0)
    s.set_heat_exchange_surface(0.0)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, t_amb)
    s.init_simulation()
    s.solid.fill(EPS)
    s.rhos.fill(RHO_S)
    if hasattr(s, "_seed_rhos_ref"):
        s._seed_rhos_ref()
    s.rho.fill(1.0)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((t_solid - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((t_solid - s.TS.v_ref) / s.TS.v_scale)
    s.init_kernel()
    if hasattr(s, "init_scalar_g_comp"):
        s.init_scalar_g_comp()
    mask = np.ones(tuple(s.TS.radiation_surface.shape), dtype=np.float64)
    s.set_radiation_surface(mask, SV, EMIS)
    return s


def one_step(t_solid, t_amb):
    s = build(t_solid, t_amb)
    t0 = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    s.step()
    t1 = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    ds = np.asarray(s.TS.dS.to_numpy(), dtype=np.float64)
    rad = np.asarray(s.TS.radiation_surface.to_numpy(), dtype=np.float64)
    emis = np.asarray(s.TS.emissivity.to_numpy(), dtype=np.float64)
    rhos = np.asarray(s.rhos.to_numpy(), dtype=np.float64)
    cap = CP_S * rhos
    d_temp_kernel = ds * s.TS.v_scale
    q_closed = emis * SIGMA * rad / DX * quartic(t1, t_amb)
    d_temp_closed = q_closed * DT / cap
    return {
        "t_set": t_solid,
        "t_amb": t_amb,
        "t_before": float(t0.mean()),
        "t_after": float(t1.mean()),
        "dT_kernel": float(d_temp_kernel.mean()),
        "dT_closed": float(d_temp_closed.mean()),
        "q_kernel": float((d_temp_kernel * cap / DT).mean()),
        "q_closed": float(q_closed.mean()),
        "rad_sv": float((rad / DX).mean()),
        "emis": float(emis.mean()),
        "cap": float(cap.mean()),
    }


def report(row):
    rel = 0.0
    if abs(row["dT_closed"]) > 0.0:
        rel = (row["dT_kernel"] - row["dT_closed"]) / abs(row["dT_closed"])
    print(
        "Ts %8.2f  Tamb %8.2f  T_after %9.3f  S/V %8.1f  emis %.3f"
        % (row["t_set"], row["t_amb"], row["t_after"], row["rad_sv"], row["emis"])
    )
    print(
        "  q    kernel %+.6e  closed %+.6e  W/m3"
        % (row["q_kernel"], row["q_closed"])
    )
    print(
        "  dT   kernel %+.6e  closed %+.6e  K/step  rel %+.3e"
        % (row["dT_kernel"], row["dT_closed"], rel)
    )
    return rel


ARMS = (
    (305.0, 1200.0),
    (900.0, 1200.0),
    (1200.0, 305.0),
    (880.0, 879.0),
)


def main(argv):
    ti.init(arch=ti.cpu, offline_cache=True)
    if not argv:
        print("NO TEETH: needs --arm TS:TAMB or --all")
        return 2
    if argv[0] == "--all":
        rc = 0
        for t_s, t_a in ARMS:
            cmd = [sys.executable, str(Path(__file__).resolve()),
                   "--arm", "%r:%r" % (t_s, t_a)]
            got = subprocess.run(cmd, cwd=str(REPO), capture_output=True,
                                 text=True, encoding="utf-8")
            print(got.stdout.strip())
            if got.returncode != 0:
                print(got.stderr.strip()[-800:])
                rc = got.returncode
        return rc
    spec = argv[1] if argv[0] == "--arm" and len(argv) > 1 else ""
    if ":" not in spec:
        print("NO TEETH: --arm needs TS:TAMB")
        return 2
    left, right = spec.split(":", 1)
    report(one_step(float(left), float(right)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
