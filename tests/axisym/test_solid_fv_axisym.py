"""Gate for the axisymmetric conservative face-flux solid conductor (audit 5.67 Q4).

Legs:

1. geometry: ring volumes integrate to the annulus volume, and the zero-area axis face
   contributes nothing -- one macro step from a hot inner ring must move that ring by
   exactly `-dt*F_r/(C*V)` with `F_r` the (non-zero) face between rings 0 and 1;
2. conservation + clock: a 10x capacity step with zero-gradient ends keeps `sum(C*T*V)`
   and reproduces the host reference that books `dt/n_sub` per sub-step (the buggy
   variant, which books the full `dt` per sub-step, runs `n_sub` times too fast);
3. series flux: the discrete steady profile of a radial gradient puts the SAME watts on
   every r-face, and that number matches the cylindrical-shell expression
   `Q = 2*pi*k*dz*(T1-T2)/ln(r2/r1)`.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax._solid_fv_ax import BC_FIXED_VALUE, SolidFvConductionAx

TWO_PI_NP = 2.0 * np.pi


def _ring_volume(nr, dr, dz):
    r_c = (np.arange(nr) + 0.5) * dr
    return TWO_PI_NP * r_c * dr * dz


def _temperature_form_step(temp, cap, cond, dr, dz, dt):
    """One explicit step of the temperature form the solver actually uses.

    Each ring relaxes with ITS OWN D_i = k_i/C_i and its own face areas (the scalar step
    does not pair cells), so the watts are not antisymmetric: with a capacity step the
    rings with large C*V move less than the rings that hand them heat, and sum(C*T*V)
    drifts.  Uniform k would hide the defect (the discrete Laplacian sums to zero), so the
    leg below also lowers k on the low-capacity side, as char does in park6.
    """
    nr, nz = temp.shape
    vol = _ring_volumes(nr, nz, dr, dz)
    diff = cond / cap
    out = temp.copy()
    r_f = np.arange(nr + 1) * dr
    r_c = (np.arange(nr) + 0.5) * dr
    for i in range(nr):
        hi = 0.0 if i == nr - 1 else diff[i] * TWO_PI_NP * r_f[i + 1] * dz * (temp[i + 1] - temp[i]) / dr
        lo = 0.0 if i == 0 else diff[i] * TWO_PI_NP * r_f[i] * dz * (temp[i - 1] - temp[i]) / dr
        out[i] += dt * (hi + lo) / vol[i]
    for j in range(nz):
        hi = 0.0 if j == nz - 1 else diff[:, j] * TWO_PI_NP * r_c * dr * (temp[:, j + 1] - temp[:, j]) / dz
        lo = 0.0 if j == 0 else diff[:, j] * TWO_PI_NP * r_c * dr * (temp[:, j - 1] - temp[:, j]) / dz
        out[:, j] += dt * (hi + lo) / vol[:, j]
    return out


def _ring_volumes(nr, nz, dr, dz):
    return _ring_volume(nr, dr, dz)[:, None] * np.ones((1, nz))


def _host_step(temp, cap, cond, dr, dz, dt):
    """Host twin of `SolidFvConductionAx` (float64): same faces, same harmonic mean."""
    nr, nz = temp.shape
    vol = _ring_volumes(nr, nz, dr, dz)
    out = temp.copy()
    for i in range(nr - 1):
        area = TWO_PI_NP * (i + 1) * dr * dz
        kf = 2.0 * cond[i] * cond[i + 1] / (cond[i] + cond[i + 1])
        flux = kf * area * (temp[i + 1] - temp[i]) / dr
        out[i] += dt * flux / (cap[i] * vol[i])
        out[i + 1] -= dt * flux / (cap[i + 1] * vol[i + 1])
    r_c = (np.arange(nr) + 0.5) * dr
    for j in range(nz - 1):
        area = TWO_PI_NP * r_c * dr
        kf = 2.0 * cond[:, j] * cond[:, j + 1] / (cond[:, j] + cond[:, j + 1])
        flux = kf * area * (temp[:, j + 1] - temp[:, j]) / dz
        out[:, j] += dt * flux / (cap[:, j] * vol[:, j])
        out[:, j + 1] -= dt * flux / (cap[:, j + 1] * vol[:, j + 1])
    return out


def _operator(nr, nz, dr, dz, dt, temp, cap, cond, floor=3.0e-3):
    ti.init(arch=ti.cpu, offline_cache=True)
    op = SolidFvConductionAx(nr, nz, dr, dz, dt, floor_factor=floor)
    op.load(temp.astype(np.float32), cap.astype(np.float32), cond.astype(np.float32))
    op.prepare()
    return op


def test_ring_volume_integrates_to_the_annulus_and_the_axis_is_dead():
    nr, nz, dr, dz = 8, 3, 1.0e-3, 2.0e-3
    vol = _ring_volume(nr, dr, dz)
    r_out = nr * dr
    exact = np.pi * r_out ** 2 * dz
    assert abs(vol.sum() - exact) / exact < 1e-12, (vol.sum(), exact)
    # a hot inner ring may only lose heat through its +r face: the -r face is the axis
    cap = np.full((nr, nz), 1.0e3)
    cond = np.full((nr, nz), 1.0)
    temp = np.full((nr, nz), 400.0)
    temp[0, :] = 900.0
    dt = 1.0e-9
    op = _operator(nr, nz, dr, dz, dt, temp, cap, cond)
    op.flux_pass()
    f_r0 = op.flux[0].to_numpy()[0, :]
    assert np.all(f_r0 < -1.0), f_r0  # losing heat to ring 1
    op.book_pass(dt)
    t1 = op.temperature()
    drop = t1[0, :] - temp[0, :]
    predicted = dt * f_r0 / (cap[0, :] * _ring_volume(nr, dr, dz)[0])
    print(f"[fv-ax-axis] face01 flux={f_r0[0]:.6e} W dT={drop[0]:.6e} K axis-free prediction={predicted[0]:.6e} K")
    assert np.allclose(drop, predicted, rtol=5e-2, atol=1e-9), (drop, predicted)


def test_capacity_step_conserves_enthalpy_and_one_macro_step_is_one_dt():
    nr, nz, dr, dz, dt = 6, 4, 1.0e-3, 1.0e-3, 2.0e-4
    rng = np.random.default_rng(7)
    temp0 = (350.0 + 250.0 * rng.random((nr, nz))).astype(np.float32)
    cap = np.full((nr, nz), 1.0e3, dtype=np.float32)
    cap[:, 1::2] = 1.0e4  # 10x capacity step along z, the park6 skin-vs-core ratio
    cond = np.full((nr, nz), 1.0, dtype=np.float32)
    cond[:, 1::2] = 0.45  # char: k drops with the capacity (park6: 0.2046 -> 0.0936)

    op = _operator(nr, nz, dr, dz, dt, temp0, cap, cond)
    h0 = op.total_enthalpy()
    steps = 200
    n_sub = op.recommended_substeps()
    assert n_sub > 1, f"this leg must exercise sub-stepping (n_sub={n_sub})"
    for _ in range(steps):
        op.step(n_sub)
    h1 = op.total_enthalpy()
    rel = abs(h1 - h0) / max(abs(h0), 1e-30)

    temp = temp0.astype(np.float64).copy()
    cap64 = cap.astype(np.float64)
    cond64 = cond.astype(np.float64)
    ref = temp.copy()
    for _ in range(steps):
        for _ in range(n_sub):
            ref = _host_step(ref, cap64, cond64, dr, dz, dt / n_sub)
    vol = _ring_volumes(nr, nz, dr, dz)
    h0f = float((cap64 * temp * vol).sum())
    h_ref = float((cap64 * ref * vol).sum())
    assert abs(h_ref - h0f) / abs(h0f) < 1e-12, "the host twin itself lost enthalpy"
    # same field, same arithmetic budget, but advanced by the per-cell temperature form
    tf = temp.copy()
    for _ in range(steps):
        for _ in range(n_sub):
            tf = _temperature_form_step(tf, cap64, cond64, dr, dz, dt / n_sub)
    h_tf = float((cap64 * tf * vol).sum())
    rel_form = abs(h_tf - h0f) / abs(h0f)
    # the buggy convention books the full `dt` per sub-step => n_sub macro steps at once
    one_ok = temp.copy()
    one_bad = temp.copy()
    for _ in range(n_sub):
        one_ok = _host_step(one_ok, cap64, cond64, dr, dz, dt / n_sub)
        one_bad = _host_step(one_bad, cap64, cond64, dr, dz, dt)
    moved = float(np.abs(one_ok - temp).max())
    clock_bug = float(np.abs(one_bad - one_ok).max()) / max(moved, 1e-30)

    got = op.temperature()
    print(f"[fv-ax-cons] n_sub={n_sub} H0={h0:.6e} J drift={rel:.3e} vs_host={np.abs(got - ref).max():.3e} K temp_form_drift={rel_form:.3e} full_dt_per_substep_dev={clock_bug:.3f}")
    assert rel < 1e-5, f"face-flux operator drifted {rel:.3e} of H0"
    assert np.abs(got - ref).max() < 0.2, "operator does not match its host twin"
    assert rel_form > 1e-5, f"temperature form only drifted {rel_form:.3e} (NO TEETH)"
    assert rel_form / max(rel, 1e-18) > 100.0, (
        f"the two arms are not separated: faceFlux={rel:.3e} temperature={rel_form:.3e}")
    assert clock_bug > 0.5, f"booking the full dt per sub-step looks the same ({clock_bug:.3f})"
    assert np.abs(got - temp0).max() > 1.0, "the field did not move -- the leg has no teeth"


def test_radial_series_flux_matches_cylindrical_shell():
    nr, nz, dr, dz = 12, 2, 1.0e-3, 1.0e-3
    k = 2.0
    t_hot, t_cold = 900.0, 300.0
    # discrete steady state: each r-face must carry the same watts, so T steps by
    # q*dr/(k*A_i) going inward; build that profile on the host, then let the operator
    # read its fluxes.
    faces = [(i + 1) * dr * dz for i in range(nr)]  # r_f * dz, the 2*pi is common
    res = np.array([dr / (k * TWO_PI_NP * a) for a in faces])
    q = (t_cold - t_hot) / res.sum()  # watts, negative: heat runs inward
    resist_to_cell = np.concatenate([[0.0], np.cumsum(res)[:-1]])
    temp = np.repeat((t_hot + q * resist_to_cell)[:, None], nz, axis=1)
    cap = np.full((nr, nz), 1.0e4)
    cond = np.full((nr, nz), k)
    op = _operator(nr, nz, dr, dz, 1.0e-6, temp, cap, cond)
    op.set_bc(1, BC_FIXED_VALUE, t_cold)
    op.flux_pass()
    series = op.flux[0].to_numpy()[:, 0]
    mean = float(series.mean())
    spread = float(series.max() - series.min()) / max(abs(mean), 1e-30)
    r2 = nr * dr
    analytic = TWO_PI_NP * k * dz * (t_cold - t_hot) / np.log(r2 / (0.5 * dr))
    print(f"[fv-ax-series] faces={nr} spread={spread:.3e} operator={mean:.6e} W analytic_ln={analytic:.6e} W ratio={mean/analytic:.4f}")
    assert spread < 1e-4, f"r-faces disagree by {spread:.3e} (flux is not steady)"
    assert 0.95 < mean / analytic < 1.05, mean / analytic
    assert mean < -1.0, "the series leg never carried any heat (NO TEETH)"


def _wired_solver(nr0=8, nz0=12, z_flow_bc=None, rhos=500.0, dx=1.0, dt=1.0):
    """8x12 axial solver with a hot inner half: the smallest case that moves.

    `dx`/`dt` default to the dimensionless 1/1 the flow legs use; the ledger leg runs a
    physical 1 mm grid because a ring volume missing one factor of `dr` is exactly invisible
    at dx = 1 (`2*pi*r_c*dr*dz == 2*pi*r_c*dz`), and Taichi bakes these floats into the kernel
    at compile time, so they cannot be changed once the adapter exists.
    """
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC as SBC
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    t_ref, t_scale = 300.0, 2000.0
    s = LBM2DAxialSolver(
        Lx=float(nr0) * dx, Ly=float(nz0) * dx, nz=nz0, dx=dx, dt=dt,
        isThermal=True, isChemical=False, isPoro=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    zbc = BC_FLOW.periodic if z_flow_bc is None else z_flow_bc
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, zbc, zbc]
    s.visco = 3.4e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([t_ref, t_ref + t_scale])
    s.set_fluid_Trange([t_ref, t_ref + t_scale])
    s.set_solid_thermal_diff(0.05)
    s.set_fluid_thermal_diff(0.05)
    s.TS_conductivity = 2.0
    s.TS_capacity = 1000.0
    for face in range(4):
        s.set_TS_BC(face, SBC.zeroGradient)
        s.set_TF_BC(face, SBC.zeroGradient)
    s.solid.fill(1.0)
    s.rhos.fill(rhos)
    temp = np.full((s.nr, s.nz), 600.0, dtype=np.float32)
    temp[: s.nr // 2] = 900.0
    s.TS_S.from_numpy(((temp - t_ref) / t_scale).astype(np.float32))
    s.init_field(s.TF_S, 0.0)
    s.init_simulation()
    return s, temp


def test_periodic_flow_face_is_refused_not_silently_insulated():
    """A periodic flow face has no FV stencil; the adapter must raise (R16)."""
    s, _ = _wired_solver()
    with pytest.raises(ValueError, match="periodic solid face"):
        s.step()


def test_adapter_conserves_enthalpy_inside_the_real_solver():
    """Leg 5: the adapter wired into `AxialEvolution.step`, not just the bare operator.

    The D2Q5 shadow still runs and still writes `TS_S` from its own kernel; the adapter must
    re-seed from its own `T`, so a zero-source field keeps `sum(C*T*V)` and `TS_S` stays
    bit-identical to the operator state.
    """
    from LBM.util.flag import BC_FLOW

    # rhos=5 (not 500): the fixture must actually move.  alpha=2/(1000*5)=4e-4 per step
    # moves the 300 K gradient ~5 K in 40 steps; the physical wood value moves 0.03 K and
    # would let a frozen field pass the conservation leg.
    s, temp = _wired_solver(z_flow_bc=BC_FLOW.wall, rhos=5.0)
    vol = _ring_volumes(s.nr, s.nz, s.dx, s.dx)

    def enthalpy():
        cap = s.solid_fv.op.cap.to_numpy()
        live = s.solid_fv.op.live.to_numpy() == 1
        return float((cap * s.solid_fv.op.T.to_numpy() * vol * live).sum())

    e0 = None
    for _ in range(40):
        s.step()
        if e0 is None:
            e0 = enthalpy()
    e1 = enthalpy()
    drift = abs(e1 - e0) / max(abs(e0), 1e-30)
    op_temp = s.solid_fv.op.T.to_numpy()
    t_ref, t_scale = 300.0, 2000.0
    back = float(np.abs(s.TS_S.to_numpy() * t_scale + t_ref - op_temp).max())
    moved = float(np.abs(op_temp - temp).max())
    print(
        f"[fv-ax-wired] n_sub={s.solid_fv.n_sub} cap00={s.solid_fv.op.cap.to_numpy()[0, 0]:.1f} "
        f"H0={e0:.6e} J drift={drift:.3e} TS_S_back={back:.3e} K moved={moved:.3f} K"
    )
    assert s.solid_fv is not None, "the AB thermal ax solver never built its FV adapter"
    assert drift < 1e-6, f"wired adapter drifted {drift:.3e} of sum(C*T*V)"
    assert back < 1e-3, f"TS_S and the operator state disagree by {back:.3e} K"
    assert moved > 1.0, "the wired field never moved (NO TEETH)"


def test_the_ax_booked_ledger_matches_the_stored_enthalpy():
    """Q4 instrument on the axial adapter: booked joules vs the ring enthalpy it stores.

    `TS_dS` is a temperature increment, so the joules are `dS*v_scale*C_raw*V` with the ring
    volume `V = 2*pi*r_c*dr*dz`.  A wrong volume (missing the 2*pi or the staggered radius)
    still conserves within the operator, so only this comparison can see it.
    """
    from LBM.util.flag import BC_FLOW

    # A physical 1 mm grid: at dx = 1 the missing-`dr` volume is arithmetically identical
    # to the correct one, so the ledger leg could not see it (measured 1/dr = 1e3 inflation
    # on the real park6 leg before the fix; audit 5.69).
    s, _ = _wired_solver(z_flow_bc=BC_FLOW.wall, rhos=5.0, dx=1.0e-3, dt=1.0e-3)
    s.step()                          # build + seed the adapter
    fv = s.solid_fv
    vol = _ring_volumes(s.nr, s.nz, s.dx, s.dx)
    ds = np.zeros((s.nr, s.nz), dtype=np.float32)
    ds[:, : s.nz // 2] = 0.5
    s.TS_dS.from_numpy(ds)
    cap_raw = fv.op.cap_raw.to_numpy()
    live = fv.op.live.to_numpy() == 1
    expected = float((cap_raw * vol * (0.5 * s.TS_v_scale) * live * (ds != 0)).sum())
    e0, b0 = fv.enthalpy(), fv.booked_energy()
    fv.apply_sources()
    de = fv.enthalpy() - e0
    booked = fv.booked_energy() - b0
    print(f"[fv-ax-ledger] booked={booked:.6e} J dE={de:.6e} J host={expected:.6e} J "
          f"rel={abs(de - booked) / abs(booked):.3e} booked/host={booked / expected:.6f}")
    assert booked > 1.0, "nothing was booked -- the leg has no teeth"
    assert abs(booked - expected) / expected < 1.0e-6, (
        "the booked joules do not use the operator's ring volume 2*pi*r_c*dr*dz")
    assert abs(de - booked) / booked < 1.0e-5, "booked joules and stored joules disagree"
    for _ in range(5):
        fv.step()
    de2 = fv.enthalpy() - e0
    print(f"[fv-ax-ledger] after 40 conduction-only steps dE={de2:.6e} J "
          f"rel={abs(de2 - booked) / abs(booked):.3e}")
    assert abs(de2 - booked) / booked < 1.0e-4, "conduction created or destroyed booked heat"


def test_face_flux_conductor_reads_the_mixture_table_and_never_runs_insulating():
    """Leg 6: the FV conductor must use the SAME k the D2Q5 diffusivity uses.

    park6 configures `conductivity.type: mixture` through the per-species table
    (`chemicalProperties.species.<name>.thermal.conductivity`, i.e. `solidCond`) and leaves
    `thermalPropertiesSolid.solidK` unset.  The adapter used to call `_effective_solid_k`,
    which is the solidK-only path: with `solidK` unset it returned the weighted table of
    three ZERO conductivities, so every axial face-flux leg ran with k == 0 (an insulating
    solid that still conserved enthalpy -- the ledger closed, only a shell budget saw it;
    audit 5.93).  Both directions are asserted here: the per-species table wins when solidK
    is unset, and solidK wins when it is armed (the D2Q5 path already did both).
    """
    from LBM.util.flag import BC_FLOW, CONDUCTIVITY_MODEL

    s, _ = _wired_solver(z_flow_bc=BC_FLOW.wall, rhos=5.0)
    # One synthetic solid FIX species: S = 1, table k = 0.5 W/mK, constant fallback 2.0.
    s.sp_FIX_S = [ti.field(float, shape=(s.nr, s.nz))]
    s.sp_FIX_S[0].fill(1.0)
    s.sp_fix_is_solid = [True]
    s._fix_cond = [0.5]
    s.TS_cond_model = CONDUCTIVITY_MODEL.MIXTURE
    s.TS_k_species_active = False
    s.TS_conductivity = 2.0
    s.step()
    cond = s.solid_fv.op.cond.to_numpy()
    live = s.solid_fv.op.live.to_numpy() == 1
    k_mix = float(cond[live].max())
    print(f"[fv-ax-k] mixture table k={k_mix:.6f} (table 0.5, constant 2.0, solidK unset)")
    assert live.any(), "no live solid cell -- the leg has no teeth"
    assert k_mix > 0.0, "the face-flux conductor ran with k == 0 (insulating solid)"
    assert abs(k_mix - 0.5) < 1e-6, f"mixture table ignored: k={k_mix}"

    # solidK armed: the matrix table must win over the per-species `solidCond` table.
    s._fix_name_idx = {"wood": 0, "intermediate": 0, "char": 0}
    s.TS_k_wood = 0.9
    s.TS_k_inter = 0.9
    s.TS_k_char = 0.9
    s.TS_k_species_active = True
    s.solid_fv = None   # force the lazy adapter to rebuild with the solidK table
    s.step()
    k_solidk = float(s.solid_fv.op.cond.to_numpy()[live].max())
    print(f"[fv-ax-k] solidK table k={k_solidk:.6f} (solidK 0.9)")
    assert abs(k_solidk - 0.9) < 1e-6, f"solidK did not win over the mixture table: {k_solidk}"
