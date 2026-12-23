"""2D biomass pyrolysis particle stability + zeroGradient boundary probe.

Three sections, each case with its own Taichi runtime:
  A  closed box, zeroGradient species walls, no flow: mass must be conserved;
     a fixedValue wall is the positive control that must lose mass.
  B  channel, inlet fixedValue, outlet zeroGradient: a uniform species field
     must stay uniform (inflow replenishes exactly what advection removes); a
     fixedValue outlet is the positive control.
  C  the tracked thick-particle pyrolysis config (thick_particle_2d.yaml) run
     on CPU: finite fields and a closed gas+solid mass balance.

Run:
    .venv/Scripts/python.exe scripts/experiments/2d_pyrolysis_particle_zg_probe.py
"""
import os

import numpy as np
import taichi as ti

from LBM.util.flag import BC, BC_FLOW

DX, DT = 1e-3, 1e-4


def _ti_init():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)


def _species_mass(s, name):
    sp = s.species[s.specieName.index(name)]
    return float(sum(f.to_numpy().sum() for f in sp.g_comp))


def closed_box(fixed_face=None, steps=100):
    _ti_init()
    from LBM.LBM2D import LBM2DSolver

    n = 24
    s = LBM2DSolver(X=n * DX, Y=n * DX, Z=DX, dx=DX, dt=DT,
                    name="zg_box", isChemical=True)
    s.set_BCs([BC_FLOW.wall] * 4)
    s.add_species("A", fixed=False, molar_mass=1.0)
    s.add_species("N2", fixed=False, molar_mass=0.028)
    s.set_inert_specie("N2")
    s.set_specie_diff("A", 1e-4)
    s.set_specie_diff("N2", 1e-4)
    for face in range(4):
        s.set_specie_BC("A", face, BC.fixedValue if face == fixed_face else BC.zeroGradient)
        s.set_specie_BC("N2", face, BC.zeroGradient)
    s.set_species_diffusion_form("concentration")
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill(0)
    s.init_kernel()
    blob = np.zeros((s.nx, s.ny, s.nz), dtype=np.float32)
    blob[10:14, 10:14, :] = 0.5
    s.species[0].S.from_numpy(blob)
    s.init_kernel()
    if fixed_face is not None:
        s.set_specie_BC_value("A", fixed_face, 0.0)
    mass0 = _species_mass(s, "A")
    for _ in range(steps):
        s.step()
    mass1 = _species_mass(s, "A")
    rho = s.rho.to_numpy()
    vel = s.v.to_numpy()
    return mass0, mass1, np.isfinite(rho).all(), np.isfinite(vel).all()


def channel(outlet_bc, steps=500):
    _ti_init()
    from LBM.LBM2D import LBM2DSolver

    nx, ny = 40, 12
    s = LBM2DSolver(X=nx * DX, Y=ny * DX, Z=DX, dx=DX, dt=DT,
                    name="zg_channel", isChemical=True)
    s.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet_pressure, BC_FLOW.periodic, BC_FLOW.periodic])
    s.set_v_BC_value(0, [0.02, 0.0, 0.0])
    s.set_rho_BC_value(0, 1.0)
    s.set_rho_BC_value(1, 1.0)
    s.add_species("A", fixed=False, molar_mass=1.0)
    s.set_specie_diff("A", 1e-4)
    s.set_specie_BC("A", 0, BC.fixedValue)
    s.set_specie_BC("A", 1, outlet_bc)
    s.set_specie_BC("A", 2, BC.periodic)
    s.set_specie_BC("A", 3, BC.periodic)
    s.set_specie_BC_value("A", 0, 0.1)
    if outlet_bc == BC.fixedValue:
        s.set_specie_BC_value("A", 1, 0.0)
    s.set_species_diffusion_form("concentration")
    s.init_simulation()
    s.rho.fill(1.0)
    velocity = np.zeros((s.nx, s.ny, s.nz, 3), dtype=np.float32)
    velocity[..., 0] = 0.02
    s.v.from_numpy(velocity)
    s.init_kernel()
    s.species[0].S.fill(0.1)
    s.init_kernel()
    history = []
    for k in range(steps):
        s.step()
        if k % 100 == 99:
            history.append(_species_mass(s, "A"))
    return history


def pyrolysis_particle(steps=2000, check_every=200):
    from LBM.app import run_case
    from LBM.config import load_config

    cfg = load_config("configs/thick_particle_2d.yaml")
    cfg["basic"]["arch"] = "cpu"
    # 2D has a one-cell z extent: the cylinder must sit on that plane (the
    # tracked config centres it at z=0.15, which projects to nothing -- L15).
    cfg["geometry"]["wood_particle"]["center"][2] = 0.0
    if os.environ.get("PROBE_HOT"):
        # Hot start (wall temperature) to force reactions immediately.  Recorded
        # 2026-12-20: it goes NaN by step 200 on BOTH this tree and clean
        # origin/develop -- pre-existing explicit-chemistry stiffness, not the
        # species transport change.
        cfg["initialCondition"]["thermal"].update({"T": 873, "TF": 873, "TS": 873})
    if os.environ.get("PROBE_DT"):
        cfg["timeControl"]["DT"] = float(os.environ["PROBE_DT"])
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1e9
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    lb = run_case(cfg, steps=0)
    gas = [sp for sp in lb.species if not sp.fix]
    solid = [sp for sp in lb.species if sp.fix]
    steps = int(os.environ.get("PROBE_STEPS", str(steps)))
    rows = []
    for k in range(steps):
        lb.step()
        if k % check_every == check_every - 1:
            gas_mass = sum(float(sum(f.to_numpy().sum() for f in sp.g_comp)) for sp in gas)
            solid_mass = sum(float(sp.S.to_numpy().sum()) for sp in solid)
            values = [sp.S.to_numpy() for sp in lb.species]
            finite = all(np.isfinite(v).all() for v in values)
            centre = (lb.nx // 2, lb.ny // 2, 0)
            ts_centre = float(lb.TS.S[centre]) * lb.TS.v_scale + lb.TS.v_ref
            tf_centre = float(lb.TF.S[centre]) * lb.TF.v_scale + lb.TF.v_ref
            rows.append((k + 1, gas_mass, solid_mass, gas_mass + solid_mass,
                         min(float(v.min()) for v in values),
                         max(float(v.max()) for v in values), finite,
                         ts_centre, tf_centre))
    return rows


ONLY = os.environ.get("PROBE_ONLY", "")

if ONLY in ("", "A"):
    print("== A: closed box, zeroGradient walls (u=0, no reaction)")
    for tag, face in (("zeroGradient", None), ("fixedValue control", 0)):
        m0, m1, rho_ok, vel_ok = closed_box(fixed_face=face)
        print(f"{tag:22s} mass {m0:.9e} -> {m1:.9e}  rel drift {m1 / m0 - 1:+.3e}  "
              f"rho_finite={rho_ok} v_finite={vel_ok}")

if ONLY in ("", "B"):
    print("\n== B: channel, outlet BC (uniform S=0.1, inlet fixedValue 0.1)")
    for tag, bc in (("outlet zeroGradient", BC.zeroGradient),
                    ("outlet fixedValue=0", BC.fixedValue)):
        hist = channel(bc)
        print(f"{tag:22s} mass every 100 steps: " + " ".join(f"{m:.6e}" for m in hist))

if ONLY in ("", "C"):
    print("\n== C: thick_particle_2d pyrolysis (CPU, concentration + u_c)")
    rows = pyrolysis_particle()
    print(f"{'step':>5} {'gas':>12} {'solid':>12} {'total':>12} {'minS':>10} {'maxS':>10} "
          "finite TS_centre TF_centre")
    total0 = rows[0][3]
    for step, gas_m, sol_m, tot, smin, smax, finite, ts_c, tf_c in rows:
        print(f"{step:5d} {gas_m:12.6e} {sol_m:12.6e} {tot:12.6e} {smin:10.3e} "
              f"{smax:10.3e} {finite}  total/total0={tot / total0:.6f} "
              f"TS_c={ts_c:.1f}K TF_c={tf_c:.1f}K")
