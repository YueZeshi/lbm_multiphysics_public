"""Does a configured *state-dependent* diffusivity model reach the 2D scalar MRT
collision kernel?

Probe for the rate-baking defect class (LBM3D audit **H3**, fixed there by making
``mrt_collide_D3Q7`` use the local ``1/tau`` for its flux moments).  LBM2D's
``mrt_collide_D2Q5`` relaxed the D2Q5 flux moments (m1/m2) with ``s_mrt_q5[1..2]``,
which ``ScalarField._init_mrt_rates()`` bakes **once** from the init-time
``_D_phys``.  Three of the model setters never touch ``_D_phys`` and never
re-bake:

  * ``set_fluid_thermal_diff_derived`` / ``set_solid_thermal_diff_derived``
    -- TF/TS keep the construction default ``_D_phys = 3e-5``, so MRT diffused
    at 3e-5 no matter what kappa/(rho*cp) said;
  * ``set_fluid_Prandtl``              -- same stale 3e-5 bake;
  * ``set_specie_diff_Schmidt``        -- species leave ``_D_phys = 0.0``, so
    the bake takes its ``_D_phys <= 0`` branch and writes ``omega = 0.0``: the
    flux moments stop relaxing *towards equilibrium* entirely.  Note the sign
    of that failure is **not** "frozen field" -- measured here at 13x the
    configured rate -- because an undamped flux moment is free streaming, not
    no streaming.  (A first reading of this probe assumed zero diffusion; the
    blob leg disproved it.)

The BGK path was never affected -- it calls ``field.tau(i)``/``diff_coefficient(i)``
per cell, so it reads the model.  That asymmetry (BGK honours the model, MRT
silently replaces it with one init-time number) is what this probe measures:
{BGK, MRT-fixed, MRT-legacy} x {model leg}, judged by the variance growth rate
of a Gaussian blob, whose analytic slope is 2*D_lu per lattice step.

``MRT-legacy`` = the same tree with ``ScalarField._mrt_local_flux_rate`` forced
to ``False``, i.e. the pre-fix expression, so the A/B is one tree / one harness
and only the compile-time flag differs.

Reads what the *kernel* sees (baked rate array + compiled ``tau``/
``diff_coefficient`` + the resulting macroscopic field), not what
``description()`` prints.

Usage:
    .venv/Scripts/python.exe scripts/experiments/scalar_mrt_flux_rate_probe.py
    .venv/Scripts/python.exe scripts/experiments/scalar_mrt_flux_rate_probe.py rates
    .venv/Scripts/python.exe scripts/experiments/scalar_mrt_flux_rate_probe.py blob
    .venv/Scripts/python.exe scripts/experiments/scalar_mrt_flux_rate_probe.py const
"""
import contextlib
import hashlib
import logging
import sys

import numpy as np

sys.path.insert(0, "src")

import taichi as ti  # noqa: E402

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.LBM2D._scalarField import ScalarField  # noqa: E402
from LBM.util.flag import (
    BC,
    BC_FLOW,
    COLLISION_MODEL,
    DIFF_MODEL,
    STREAMING_MODEL,
    THERMAL_DIFF_MODEL,
)  # noqa: E402

logging.disable(logging.CRITICAL)

# ── magnitudes ────────────────────────────────────────────────────────
# dt/dx**2 = 1e3, so every leg targets D_lu = 0.05 -- above the 2D scalar
# omega floor (TAU_SCALAR_MIN => D_lu ~ 4.2735e-3, which would otherwise mask
# the difference) and small enough that a 300-step blob stays well inside the
# 64-cell periodic box (sigma: 4 -> ~6.8 cells).
NX, NY = 64, 3
DX, DT = 1e-3, 1e-3
SCALE = DT / DX**2
TARGET_DLU = 0.05
D_CONST = TARGET_DLU / SCALE          # 5e-5 m^2/s
KAPPA, CP = 0.2, 4000.0               # DERIVED: kappa/(rho=1*cp) = 5e-5
# PRANDTL: D_lu = nu_lu/Pr.  ``visco`` is a *physical* m^2/s number -- the
# kernel converts it with dt/dx^2, so pass TARGET_DLU*Pr/SCALE, not the LU value.
PR = 1.0
NU_PHYS = TARGET_DLU * PR / SCALE
SC = 0.7
VISC = D_CONST * SC                    # SCHMIDT: visco*SCALE/Sc = 0.05
STEPS = 300
SIGMA0 = 4.0                           # cells

LEGS = ("TF CONSTANT", "TF DERIVED", "TF PRANDTL", "SP CONSTANT", "SP SCHMIDT")

# The construction-default TF/TS diffusivity that a stale bake leaves behind.
STALE_TF_DLU = 3e-5 * SCALE

# Read the baked rate back as a diffusivity: that is the only form in which
# "stale" is a physical statement rather than a ulp comparison between two
# independently-rounded reciprocals.  The floor is the f32 quantisation of the
# baked array itself (measured readback error ~4e-9 on D_lu=0.05, i.e. ~2 ulp
# of f32) -- hence 1e-6, not an exact compare.  That quantisation is also why a
# CONSTANT leg routed through the f64 local rate need not be bit-identical.
BAKE_TOL = 1e-6


# ── flag forcing (A/B inside one tree) ───────────────────────────────
_ORIG_PROP = ScalarField.__dict__["_mrt_local_flux_rate"]


@contextlib.contextmanager
def forced_flag(value):
    """Override the compile-time flag for every scalar field in this process."""
    ScalarField._mrt_local_flux_rate = property(lambda self: value)
    try:
        yield
    finally:
        ScalarField._mrt_local_flux_rate = _ORIG_PROP


# ── solver construction ──────────────────────────────────────────────
def _configure(s, leg):
    """Apply one diffusivity-model leg to a freshly built solver."""
    s.visco[None] = NU_PHYS
    if leg.startswith("TF"):
        if leg.endswith("CONSTANT"):
            s.set_fluid_thermal_diff(D_CONST)
        elif leg.endswith("DERIVED"):
            s.set_fluid_conductivity(KAPPA)
            s.set_fluid_capacity(CP)
            s.set_fluid_thermal_diff_derived()
        else:
            s.set_fluid_Prandtl(PR)
    else:
        if leg.endswith("CONSTANT"):
            s.set_specie_diff("sp", D_CONST)
        else:
            s.set_specie_viscosity("sp", VISC)
            s.set_specie_diff_Schmidt("sp", SC)


def build(leg, collision):
    """Solver with the leg configured; blob seeded, all faces periodic.

    ``streaming_model=AB`` is pinned explicitly: MRT otherwise auto-selects AA
    (see the solver's warning), which would confound the BGK-vs-MRT comparison
    with a streaming change.

    Note: the compile-time flag is consumed when the *step* kernel traces, i.e.
    on the first ``step()`` -- so ``forced_flag`` has to wrap the stepping loop,
    not this construction.
    """
    thermal = leg.startswith("TF")
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT,
        name=f"mrtflux_{leg.replace(' ', '_')}_{collision.name}",
        isThermal=thermal, isChemical=not thermal,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=collision,
    )
    if thermal:
        s.set_solid_Trange([300.0, 1300.0])
        s.set_fluid_Trange([300.0, 1300.0])
    else:
        s.add_species("sp", fixed=False, molar_mass=28.0)
    _configure(s, leg)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4)
    for f in range(4):
        if thermal:
            s.set_TF_BC(f, BC.periodic)
            s.set_TS_BC(f, BC.periodic)
        else:
            s.set_specie_BC("sp", f, BC.periodic)
    field = s.TF if thermal else s.species[0]
    x = (np.arange(NX) - NX // 2) ** 2
    prof = np.exp(-x / (2.0 * SIGMA0**2))[:, None, None]
    field.S.from_numpy(np.broadcast_to(prof, (s.nx, s.ny, s.nz)).copy())
    s.init_kernel()
    if not thermal:
        field.init_g_from_S()
    return s, field


def field_np(field):
    return field.S.to_numpy()[..., 0][:, 0].astype(np.float64)


def measured_dlu(field, before):
    """Slope of the variance in cell^2/step; D_lu = slope/2 (2D, one gradient)."""
    p = field_np(field)
    total = p.sum()
    xbar = float((p * np.arange(len(p))).sum() / total)
    var = float((p * (np.arange(len(p)) - xbar) ** 2).sum() / total)
    return (var - before) / STEPS / 2.0, var


@ti.kernel
def read_kernel(field: ti.template(), out: ti.template(),
                x: ti.i32, y: ti.i32, z: ti.i32):
    i = ti.Vector([x, y, z])
    out[0] = field.diff_coefficient(i)
    out[1] = field.tau(i)


def rates(leg, collision):
    """Report baked rate vs what the kernel computes for this leg."""
    s, field = build(leg, collision)
    out = ti.field(float, shape=2)
    read_kernel(field, out, s.nx // 2, 0, 0)
    d_lu, tau = float(out[0]), float(out[1])
    baked = field.s_mrt_q5.to_numpy()
    omega_local = 1.0 / tau
    return {
        "flag": field._mrt_local_flux_rate,
        "model": _model_name(field),
        "D_lu": d_lu,
        "omega_local": omega_local,
        "baked_flux": float(baked[1]),
        "baked_ghost": float(baked[3]),
    }


def _model_name(field):
    tdm = getattr(field, "thermal_diff_model", None)
    if tdm is not None:
        return THERMAL_DIFF_MODEL(int(tdm)).name
    dm = getattr(field, "diff_model", None)
    if dm is not None:
        return DIFF_MODEL(int(dm)).name
    return "<none>"


# ── legs ─────────────────────────────────────────────────────────────
def leg_rates():
    print(f"dx={DX:g} dt={DT:g} (dt/dx**2={SCALE:g}); every leg targets "
          f"D_lu={TARGET_DLU}; stale TF/TS bake = {STALE_TF_DLU:g}")
    print(f"{'leg':<13} {'model':<9} {'local rate?':>11} {'D_lu(kernel)':>12} "
          f"{'omega(local)':>12} {'omega(baked m1)':>15} {'D_lu(baked)':>11}")
    print("-" * 92)
    fails = []
    for leg in LEGS:
        r = rates(leg, COLLISION_MODEL.MRT)
        print(f"{leg:<13} {r['model']:<9} {str(r['flag']):>11} "
              f"{r['D_lu']:>12.5f} {r['omega_local']:>12.5f} "
              f"{r['baked_flux']:>15.5f} "
              f"{(1.0 / r['baked_flux'] - 0.5) / 3.0 if r['baked_flux'] else 0.0:>11.5f}")
        want = leg not in ("TF CONSTANT", "SP CONSTANT")
        if bool(r["flag"]) is not want:
            fails.append(f"{leg}: compile-time flag is {r['flag']}, expected {want}")
        if abs(r["D_lu"] - TARGET_DLU) > 1e-9:
            fails.append(f"{leg}: kernel D_lu={r['D_lu']:.6f} != {TARGET_DLU}")
        # Read the baked rate back as a diffusivity: that is the only form in
        # which "stale" is a physical statement rather than a ulp comparison
        # between two independently-rounded reciprocals.
        baked_dlu = (1.0 / r["baked_flux"] - 0.5) / 3.0 if r["baked_flux"] else 0.0
        if not want:
            # CONSTANT: the bake already equals the local rate, so pinning the
            # flag to False is a no-op by construction (bit-identity itself is
            # proven by the `const` leg below).
            if abs(baked_dlu - TARGET_DLU) > BAKE_TOL:
                fails.append(f"{leg}: CONSTANT bake implies D_lu={baked_dlu:.9f}, "
                             f"not {TARGET_DLU} -- neutrality is not structural")
        elif abs(baked_dlu - TARGET_DLU) < BAKE_TOL:
            # The opposite reading is the informative one: the bake must be
            # *stale* on a model leg, else this probe measures nothing.
            fails.append(f"{leg}: model leg bake == the configured D_lu, so the "
                         "pre-fix path cannot be distinguished here")
        if want and leg.startswith("TF") and abs(baked_dlu - STALE_TF_DLU) > BAKE_TOL:
            fails.append(f"{leg}: TF bake implies D_lu={baked_dlu:.9f}, not the "
                         f"construction default {STALE_TF_DLU:.9f}")
        if leg == "SP SCHMIDT" and r["baked_flux"] != 0.0:
            fails.append(f"SP SCHMIDT: baked flux omega = {r['baked_flux']:.6f}, "
                         "expected the _D_phys<=0 'no relaxation' branch (0.0)")
    return fails


def leg_blob():
    print(f"blob diffusion, {NX}x{NY} periodic, {STEPS} steps, "
          f"sigma0={SIGMA0:g} cells; D_meas = d(variance)/dstep / 2")
    print(f"{'leg':<13} {'BGK':>9} {'MRT fixed':>10} {'MRT legacy':>11} "
          f"{'fixed/BGK':>10} {'legacy/BGK':>11} {'drift BGK/fx/lg':>22}")
    print("-" * 92)
    fails = []
    for leg in LEGS:
        d_bgk, m_bgk = _one_blob(leg, COLLISION_MODEL.BGK, None)
        d_mrt, m_mrt = _one_blob(leg, COLLISION_MODEL.MRT, None)
        d_leg, m_leg = _one_blob(leg, COLLISION_MODEL.MRT, False)
        rf, rl = d_mrt / d_bgk, d_leg / d_bgk
        print(f"{leg:<13} {d_bgk:>9.4f} {d_mrt:>10.4f} {d_leg:>11.4f} "
              f"{rf:>10.4f} {rl:>11.4f} "
              f"{m_bgk:>+8.2e}/{m_mrt:>+6.2e}/{m_leg:>+6.2e}")
        # Post-fix MRT must reproduce the model the BGK path already honoured.
        if not 0.9 < rf < 1.1:
            fails.append(f"{leg}: MRT/BGK = {rf:.3f} -- fixed MRT does not "
                         f"reproduce the model BGK does")
        # The legacy path has to be *materially* off, in either direction: a
        # stale rate under-diffuses (TF legs, 0.60x) and an unrelaxed flux
        # moment over-diffuses (SCHMIDT, free streaming).
        model = leg not in ("TF CONSTANT", "SP CONSTANT")
        if model and abs(rl - 1.0) < 0.25:
            fails.append(f"{leg}: legacy MRT/BGK = {rl:.3f} -- the pre-fix path "
                         "was expected to be materially off")
        if not model and abs(rl - 1.0) > 0.1:
            fails.append(f"{leg}: CONSTANT legacy MRT/BGK = {rl:.3f} -- the fix "
                         "changed a leg it must not touch")
        # Mass conservation: the fix must not make it worse.  Comparing the two
        # MRT paths only is deliberate -- MRT and BGK disagree on the sign of a
        # small systematic residual here (+2.24e-06 vs -1.36e-07 per 300 steps,
        # identical across all five legs and both flag settings), i.e. it is a
        # property of the D2Q5 MRT scalar path rather than of the flux-moment
        # rate.  That residual is registered as a NOTE (and carried to the
        # triage table), not charged to this fix.
        if abs(m_mrt) > abs(m_leg) + 1e-9:
            fails.append(f"{leg}: MRT fixed mass drift {m_mrt:+.2e} exceeds the "
                         f"pre-fix path's {m_leg:+.2e}")
        if abs(m_mrt - m_bgk) > 1e-6 and abs(m_mrt) > 10 * abs(m_bgk):
            notes.append(f"{leg}: MRT scalar mass drift {m_mrt:+.2e} vs BGK "
                         f"{m_bgk:+.2e} over {STEPS} steps -- pre-existing, "
                         "flag-independent (MRT scalar path, cf. the "
                         "M5-vs-S=sum(g) convention note in "
                         "tests/scalar/test_diffusion_accuracy.py)")
    return fails


def _one_blob(leg, collision, flag):
    """Return (measured D_lu, signed final mass ratio - 1)."""
    s, field = build(leg, collision)
    x = np.arange(NX)
    p0 = field_np(field)
    total = p0.sum()
    xbar = float((p0 * x).sum() / total)
    var0 = float((p0 * (x - xbar) ** 2).sum() / total)
    ctx = forced_flag(flag) if flag is not None else contextlib.nullcontext()
    with ctx:
        for _ in range(STEPS):
            s.step()
    d, _ = measured_dlu(field, var0)
    return d, float(field_np(field).sum() / total) - 1.0


def leg_constant():
    """CONSTANT legs must not move: that is why the switch is per-field rather
    than unconditional (mrt_collide_D2Q5 is shared with LBM_ax)."""
    print("CONSTANT neutrality: forcing local_flux_rate=True on a CONSTANT leg "
          "(archived-number guard)")
    print(f"{'leg':<13} {'max|dfield|':>12} {'rel':>10} {'SHA equal?':>11}")
    print("-" * 48)
    fails = []
    for leg in ("TF CONSTANT", "SP CONSTANT"):
        a = _final(leg, COLLISION_MODEL.MRT, None)
        b = _final(leg, COLLISION_MODEL.MRT, False)   # pre-fix == natural here
        c = _final(leg, COLLISION_MODEL.MRT, True)    # forced local rate
        sha_a = hashlib.sha256(a.tobytes()).hexdigest()[:12]
        sha_b = hashlib.sha256(b.tobytes()).hexdigest()[:12]
        sha_c = hashlib.sha256(c.tobytes()).hexdigest()[:12]
        rel = float(np.max(np.abs(c - a))) / float(np.max(np.abs(a)))
        print(f"{leg:<13} {float(np.max(np.abs(c - a))):>12.3e} {rel:>10.3e} "
              f"{str(sha_a == sha_c):>11}")
        print(f"{'':<13} SHA natural={sha_a} forcedFalse={sha_b} forcedTrue={sha_c}")
        if sha_a != sha_b:
            fails.append(f"{leg}: natural run != explicit-False run -- the "
                         "CONSTANT legs are not resolving to False")
        if sha_a == sha_c and rel == 0.0:
            print(f"{'':<13} note: forced True is bitwise identical here, so an "
                  "unconditional switch would also have been neutral")
        else:
            print(f"{'':<13} note: forced True MOVES this leg (rel {rel:.2e}) -- "
                  "the per-field flag is what keeps it archived-reproducible")
    return fails


def _final(leg, collision, flag):
    s, field = build(leg, collision)
    ctx = forced_flag(flag) if flag is not None else contextlib.nullcontext()
    with ctx:
        for _ in range(50):
            s.step()
    return field.S.to_numpy()


LEGS_BY_NAME = {"rates": leg_rates, "blob": leg_blob, "const": leg_constant}

# Side-findings: real observations this probe is not gating on.
notes = []


def main():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64,
            log_level=ti.ERROR)
    which = [a for a in sys.argv[1:] if a in LEGS_BY_NAME] or list(LEGS_BY_NAME)
    fails = []
    for name in which:
        print()
        print(f"=== {name} ===")
        fails += LEGS_BY_NAME[name]()
    print()
    if notes:
        print("NOTES (outside this probe's verdict):")
        for n in dict.fromkeys(notes):
            print("  " + n)
        print()
    if fails:
        print("FINDINGS:")
        for f in fails:
            print("  " + f)
        sys.exit(1)
    print("all legs clean: state-dependent models reach the MRT kernel, "
          "CONSTANT legs unmoved")


if __name__ == "__main__":
    main()
