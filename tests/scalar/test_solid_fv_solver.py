"""Gate: unconditional face-flux solid conduction keeps `sum(C*T)` in the 3D solver.

The operator itself is pinned by tests/scalar/test_solid_fv_conduction.py; this leg pins the
WIRING (audit 5.60.4, R85): every AB thermal 3D step owns its solid temperature with the
conservative operator, so a capacity step stops creating/destroying enthalpy in a closed
domain (the D3Q7 temperature form loses -4.00 J on the same kind of step, audit 5.45).
`set_solid_conduction_face_flux()` is a "was removed" tombstone and the archived
`solidConduction: temperature` value is rejected at the loader (R86), not here.
"""

import numpy as np
import pytest
import taichi as ti

from tests.harness import add_path

add_path("src")
from LBM import LBM3D  # noqa: E402,F401  (kept for parity with the other scalar gates)
from LBM.LBM3D import LBM3DSolver  # noqa: E402
from LBM.util.flag import BC, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

DX = 1.0e-3
DT = 2.5e-3
N = 10
CP_S = 1800.0
K_SOLID = 0.25
TRANGE = [250.0, 2300.0]
RHO_HOT = 630.0
RHO_COLD = 63.0
STEPS = 200


def _make_solver():
    s = LBM3DSolver(
        X=N * DX, Y=N * DX, Z=N * DX, dx=DX, dt=DT,
        name="solid_fv_solver", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_capacity(CP_S)
    s.set_solid_conductivity(K_SOLID)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.init_simulation()
    # Closed box: insulated scalar faces.  Explicit, because TS defaults to periodic and the
    # face-flux path refuses periodic rather than silently insulating it.
    s.TS.set_BCs([BC.zeroGradient] * 6)
    s.solid.fill(1.0)
    rhos = np.full((s.nx, s.ny, s.nz), RHO_HOT)
    rhos[: N // 2] = RHO_COLD          # 10x capacity step; nothing else differs
    s.rhos.from_numpy(rhos)
    s.rho.fill(1.0)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    temp = np.empty((s.nx, s.ny, s.nz))
    for i in range(s.nx):
        temp[i] = 305.0 + 10.0 * i      # a gradient across the step, so conduction works
    s.TS.S.from_numpy((temp - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.from_numpy((temp - s.TF.v_ref) / s.TF.v_scale)
    s.init_kernel()
    s.init_scalar_g_comp()
    return s


def _enthalpy(s, rhos, cp=CP_S, dx=DX):
    t = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    return float((cp * rhos * t).sum()) * dx ** 3


def test_the_wired_operator_conserves_enthalpy_across_a_capacity_step():
    ti.init(arch=ti.cpu)
    s = _make_solver()
    rhos = s.rhos.to_numpy().copy()
    t0 = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    e0 = _enthalpy(s, rhos)
    for _ in range(STEPS):
        s.step()
    t1 = s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale
    e1 = _enthalpy(s, rhos)
    drift = abs(e1 - e0) / abs(e0)
    moved = float(np.abs(t1 - t0).max())
    fv = s.solid_fv
    assert fv is not None, "the AB thermal solver never built its FV adapter"
    print(f"[fv-wired] E0={e0:.6e} J drift={drift:.3e} max|dT|={moved:.3f} K "
          f"n_sub={fv.n_sub} c_max={float(fv.op.c_max[None]):.3e}")
    assert drift < 1.0e-5, f"the wired operator lost {drift:.3e} of the enthalpy"
    assert moved > 1.0, "the field did not move -- the leg has no teeth"


def test_the_operator_reports_the_floored_substep_count():
    ti.init(arch=ti.cpu)
    s = _make_solver()
    s.step()
    fv = s.solid_fv
    cap = fv.op.cap.to_numpy()
    floor = float(fv.op.floor_factor) * float(fv.op.c_max[None])
    need = 1.1 * 6.0 * (K_SOLID / cap.max()) * DT / DX ** 2
    print(f"[fv-wired] floor={floor:.3e} cap_max={cap.max():.3e} need={need:.3e} n_sub={fv.n_sub}")
    assert fv.n_sub >= 1
    assert need <= fv.n_sub, "the sub-step count is below the explicit stability limit"


def test_a_fixed_wall_reservoir_heats_the_bed_instead_of_insulating_it():
    """A `fixedWall` cell is a reservoir, not a hole in the stencil.

    The first wiring marked them dead, so every face touching one carried zero flux and the
    bed next to a 400 K wall stayed at 305 K forever (a furnace that cannot heat).  Teeth: the
    old masks leave `max|dT|` at exactly 0 K, so the rise assertion is the discriminator.
    """
    ti.init(arch=ti.cpu)
    s = LBM3DSolver(
        X=N * DX, Y=N * DX, Z=N * DX, dx=DX, dt=DT,
        name="solid_fv_wall", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_solid_capacity(CP_S)
    s.set_solid_conductivity(K_SOLID)
    s.set_fluid_Trange(TRANGE)
    s.set_solid_Trange(TRANGE)
    s.init_simulation()
    s.TS.set_BCs([BC.zeroGradient] * 6)
    s.solid.fill(1.0)
    mask = np.zeros((s.nx, s.ny, s.nz))
    mask[N // 2] = 1.0
    n = s.set_fixed_wall_temperature(400.0, mask=mask)
    assert n > 0
    s.rhos.fill(RHO_HOT)
    s.rho.fill(1.0)
    s.v.fill(ti.Vector([0.0, 0.0, 0.0]))
    s.TS.S.fill((305.0 - s.TS.v_ref) / s.TS.v_scale)
    s.TF.S.fill((305.0 - s.TF.v_ref) / s.TF.v_scale)
    s.init_kernel()
    s.init_scalar_g_comp()

    def field():
        return s.TS.v_ref + s.TS.S.to_numpy() * s.TS.v_scale

    t0 = field()
    for _ in range(40):
        s.step()
    t1 = field()
    wall = t1[N // 2]
    rise_near = float((t1[N // 2 + 1] - 305.0).min())
    rise_far = float((t1[0] - 305.0).mean())
    print(f"[fv-wall] pinned={n} wall=[{wall.min():.4f}, {wall.max():.4f}] K "
          f"near=+{rise_near:.3f} K far=+{rise_far:.3f} K max|dT|={np.abs(t1 - t0).max():.3f} K")
    assert abs(float(wall.min()) - 400.0) < 1.0e-2 and abs(float(wall.max()) - 400.0) < 1.0e-2, \
        f"the reservoir drifted to [{wall.min():.4f}, {wall.max():.4f}] K"
    assert rise_near > 0.5, "the bed next to the wall did not heat -- the reservoir is a hole"
    assert rise_near > rise_far, "the profile did not decay away from the wall"


def test_the_removed_solid_conduction_value_is_rejected_by_the_loader():
    """R86: the archived temperature-form arm is gone; the config loader names it."""
    from LBM.app import run_case
    from LBM.config._case_factory import build_case

    cfg = build_case(
        dim=3, nx=4, ny=4, nz=4, dx=0.25, dt=0.25, name="solid_fv_removed_value",
        temperature=True, chemistry=False,
        bc=dict.fromkeys(("left", "right", "down", "up", "forward", "back"), "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["thermalPropertiesSolid"]["solidConduction"] = "temperature"
    with pytest.raises(ValueError, match="was removed"):
        run_case(cfg, steps=0)


def test_the_booked_ledger_matches_the_joules_that_land_in_the_field():
    """Q4 instrument: `booked_energy()` vs the enthalpy the operator actually stores.

    `dS` is a temperature increment, so the joules are `dS*v_scale*C_raw*dx^3`.  If that sum
    does not match the operator's own `sum(C*T*dx^3)` after the same call, one of the two
    volumes or capacities is wrong and every later "dE vs booked" number is meaningless.
    Teeth: a zero dS books nothing, so the booked > 0 assertion fails before the ratio matters,
    and conduction alone must not move either side.
    """
    ti.init(arch=ti.cpu)
    s = _make_solver()
    s.step()                          # build the lazily created adapter
    fv = s.solid_fv
    assert fv is not None, "the AB thermal solver never built its FV adapter"
    fv.seed()
    fv.refresh()
    fv.op.prepare()
    ds = np.zeros((s.nx, s.ny, s.nz), dtype=np.float32)
    ds[:, :, : N // 2] = 0.5          # half a normalised unit of booked heat
    s.TS.dS.from_numpy(ds)
    e0, b0 = fv.enthalpy(), fv.booked_energy()
    fv.apply_sources()
    de = fv.enthalpy() - e0
    booked = fv.booked_energy() - b0
    print(f"[fv-ledger] booked={booked:.6e} J dE={de:.6e} J rel={abs(de - booked) / abs(booked):.3e}")
    assert booked > 1.0, "nothing was booked -- the leg has no teeth"
    # Tolerance = the capacity floor's share: the field stores with the FLOORED `cap` while
    # the ledger books with `cap_raw` (on purpose -- the floor hands out more than it was
    # given, and that gap has to stay visible). Uniform fixture: measured 2.2e-6.
    assert abs(de - booked) / booked < 1.0e-5, "booked joules and stored joules disagree"
    for _ in range(50):
        fv.step()
    de2 = fv.enthalpy() - e0
    print(f"[fv-ledger] after 50 conduction-only steps dE={de2:.6e} J "
          f"rel={abs(de2 - booked) / abs(booked):.3e}")
    assert abs(de2 - booked) / booked < 1.0e-5, "conduction created or destroyed booked heat"
