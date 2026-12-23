"""Does the solid enthalpy rise in a 3D porous cell close on its own dS terms?

Role:
    Isolation fixture for OI-14 (audit 5.26/5.30): in park6 the solid enthalpy rise exceeds
    the integral of the two explicit sources (volume exchange + radiation) by 34-44 %, and the
    missing part is attributed to the scalar transport operator at the gas/solid interface.
    This probe removes every geometric complication -- uniform solid = 0.5, no flow, no
    radiation, no chemistry -- so a non-zero residual can only come from the operator itself.
Callers:
    manual diagnosis (scripts/experiments, not a gate); run with
    .venv/Scripts/python.exe scripts/experiments/interface_leak_uniform_porous.py

Why it exists: the park6 budget (park6_channel_budget.py --dense/--sources) books the solver
written TS_dS and finds it equal to exchange + radiation to the last digit, yet the frame
difference of cp*rhos*Ts is 34 % larger. Either the operator moves enthalpy without writing
dS, or the frame difference uses a different capacity than the solver. A uniform medium
separates the two: the capacity is the same everywhere, so any residual is transport.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

DX = 1.0e-3
DT = 1.0e-3
N = 10
STEPS = 20
T_GAS = 700.0
T_SOLID = 305.0
CP_F = 1000.0
CP_S = 1800.0
RHO_S = 600.0
EPS = 0.5
H_SURF = 1.0e3
H_COEF = 1.0
TRANGE = [250.0, 2300.0]


def build(volumetric_capacity, skin=False, prop_area=False, derived=False, h_mult=1.0,
          skin_solid=1.0e-6, cap_step=False, cap_ratio=10.0, grad=0.0, flip=False):
    s = LBM3DSolver(
        X=N * DX, Y=N * DX, Z=N * DX, dx=DX, dt=DT,
        name="uniform_porous", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_capacity(CP_F)
    s.set_solid_capacity(CP_S)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    if derived:
        s.set_solid_conductivity(0.25)
        s.set_solid_thermal_diff_derived()
    else:
        s.set_solid_thermal_diff(2.0e-7)
    s.set_heat_exchange_coef(H_COEF)
    s.set_heat_exchange_surface(H_SURF * h_mult)
    if volumetric_capacity and hasattr(s, "set_fluid_capacity_volumetric"):
        s.set_fluid_capacity_volumetric(True)
    s.init_simulation()
    # Closed fixture: the scalar faces are insulated.  Explicit, because TS defaults to
    # periodic and the face-flux path refuses periodic (a silent zero-gradient there would
    # change the shadow's physics).
    s.TS.set_BCs([BC.zeroGradient] * 6)
    # P4 (audit 5.60.4): conservative face-flux conduction is now unconditional for AB
    # thermal (AGENTS L23).  The old `face_flux` arm was just the setter call; it is gone,
    # and the arm name survives only as a CLI label in `run()`.
    if skin:
        # Half the domain porous, half "gas": solid = 1e-6 keeps the exchange gate (solid > 0)
        # OPEN in the gas half, exactly like park6's geometry-smoothing residue, while the
        # capacity cp*rhos there is a million times smaller.
        solid = np.full((s.nx, s.ny, s.nz), skin_solid)
        solid[: s.nx // 2, :, :] = EPS
        s.solid.from_numpy(solid)
        s.rhos.from_numpy(solid * RHO_S)
        if prop_area:
            # park6-faithful: the modelled exchange area is proportional to the solid fraction
            # (exchangeSurface = 1e5 * occupancy there), so dT = Q/C no longer saturates.
            s.TS.exchangeSurface.from_numpy(H_SURF * h_mult * solid)
    else:
        s.solid.fill(EPS)
        s.rhos.fill(RHO_S)
        if cap_step:
            # Closed domain, no exchange: the only difference from the uniform arm is the
            # capacity jump, so any drift of sum(cp*rhos*T) is the operator losing energy.
            arr = np.full(tuple(s.rhos.shape), RHO_S, dtype=np.float32)
            half = s.rhos.shape[2] // 2
            if flip:
                arr[:, :, half:] = RHO_S / cap_ratio
            else:
                arr[:, :, :half] = RHO_S / cap_ratio
            s.rhos.from_numpy(arr)
    # rhos_ref was frozen inside init_simulation (before the probe wrote solid/rhos), so the
    # derived-diffusivity arm would read the DEFAULT density, not the fixture's. Re-seed it.
    if hasattr(s, "_seed_rhos_ref"):
        s._seed_rhos_ref()
    s.rho.fill(1.0)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TF.S.fill((T_GAS - s.TF.v_ref) / s.TF.v_scale)
    s.TS.S.fill((T_SOLID - s.TS.v_ref) / s.TS.v_scale)
    if grad:
        zz = ((np.arange(s.nz) + 0.5) * DX)[None, None, :]
        prof = (T_SOLID + grad * zz - s.TS.v_ref) / s.TS.v_scale
        s.TS.S.from_numpy(np.ascontiguousarray(np.broadcast_to(prof, tuple(s.TS.S.shape))).astype(np.float32))
    s.init_kernel()
    if hasattr(s, "init_scalar_g_comp"):
        s.init_scalar_g_comp()
    return s


def energy(s):
    ts = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    rhos = np.asarray(s.rhos.to_numpy(), dtype=np.float64)
    cap = CP_S * rhos
    return float((cap * (ts - T_SOLID)).sum() * DX ** 3), float(ts.mean())


def run(volumetric_capacity, skin=False, prop_area=False, derived=False,
        h_mult=1.0, steps=STEPS, skin_solid=1.0e-6, cap_step=False, cap_ratio=10.0,
        grad=0.0, flip=False, face_flux=False):
    s = build(
        volumetric_capacity, skin, prop_area, derived, h_mult, skin_solid, cap_step, cap_ratio,
        grad, flip,
    )
    cap_s = CP_S * np.asarray(s.rhos.to_numpy(), dtype=np.float64)
    e0, t0 = energy(s)
    booked = 0.0
    for _ in range(steps):
        s.step()
        d = np.asarray(s.TS.dS.to_numpy(), dtype=np.float64)
        booked += float((d * cap_s).sum() * s.TS.v_scale * DX ** 3)
    e1, t1 = energy(s)
    d_e = e1 - e0
    print("volumetric_capacity=%s skin=%s prop_area=%s derived=%s h_mult=%.1f  steps=%d"
          "  skin_solid=%.2e  face_flux=%s  Ts %.3f -> %.3f K"
          % (volumetric_capacity, skin, prop_area, derived, h_mult, steps, skin_solid, face_flux,
             t0, t1))
    print("  dE     = %+.6e J" % d_e)
    print("  booked = %+.6e J  (sum of TS.dS * cp*rhos*V*scale)" % booked)
    ratio = d_e / booked if booked != 0.0 else float("nan")
    if hasattr(s, "rhos_ref"):
        ref = np.asarray(s.rhos_ref.to_numpy(), dtype=np.float64)
        print("  rhos_ref  min %.6e  max %.6e  mean %.6e" % (ref.min(), ref.max(), ref.mean()))
    print("  dE/booked = %.6f   transport share = %.2f %%"
          % (ratio, 100.0 * (d_e - booked) / d_e if d_e != 0.0 else float("nan")))
    return d_e, booked


def main(argv):
    # One arm per process (R60): two Taichi solvers in one process can abort on kernel launch.
    arm = (argv[1] if len(argv) > 1 else "off").lower()
    h_mult = 1.0
    steps = STEPS
    if "--h-mult" in argv:
        h_mult = float(argv[argv.index("--h-mult") + 1])
    if "--steps" in argv:
        steps = int(argv[argv.index("--steps") + 1])
    cap_ratio = 10.0
    if "--cap-ratio" in argv:
        cap_ratio = float(argv[argv.index("--cap-ratio") + 1])
    if "--skin-solid" in argv:
        skin_solid = float(argv[argv.index("--skin-solid") + 1])
    else:
        skin_solid = 1.0e-6
    face_flux = "--face-flux" in argv
    ti.init(arch=ti.cpu, offline_cache=True)
    # skin      = capacity step with a UNIFORM modelled area (the exchange saturates: dT -> full deltaT)
    # skin_prop = same step but area proportional to solid, i.e. the park6 arrangement
    # skin_prop_derived = as skin_prop, with D = k/(rhos_ref*cp) (the park6 thermalDiff: derived)
    if arm == "skin":
        run(True, True, h_mult=h_mult, steps=steps, face_flux=face_flux)
    elif arm == "skin_prop":
        run(True, True, True, h_mult=h_mult, steps=steps, skin_solid=skin_solid,
            face_flux=face_flux)
    elif arm == "capstep":
        run(False, h_mult=h_mult, steps=steps, cap_step=True, grad=2.0e4, cap_ratio=cap_ratio,
            face_flux=face_flux)
    elif arm == "capstep_hotlow":
        run(False, h_mult=h_mult, steps=steps, cap_step=True, grad=2.0e4,
            cap_ratio=cap_ratio, flip=True, face_flux=face_flux)
    elif arm == "grad":
        run(False, h_mult=h_mult, steps=steps, grad=2.0e4, face_flux=face_flux)
    elif arm == "capstep_derived":
        run(
            False, derived=True, h_mult=h_mult, steps=steps, cap_step=True,
            grad=2.0e4, cap_ratio=cap_ratio, face_flux=face_flux,
        )
    elif arm == "skin_prop_derived":
        run(True, True, True, True, h_mult=h_mult, steps=steps, skin_solid=skin_solid,
            face_flux=face_flux)
    else:
        run(arm == "on", h_mult=h_mult, steps=steps, face_flux=face_flux)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
