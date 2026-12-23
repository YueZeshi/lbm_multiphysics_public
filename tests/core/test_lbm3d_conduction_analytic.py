"""Analytic solid-conduction gate for LBM3D (parity report section 12, item 1).

WHY THIS EXISTS.  ````
ended with an instruction rather than a conclusion: ax and 3D differ by 22.4 K at
the particle centre on the DT-matched thick-particle legs, and 3D's
shell-minus-centre gradient is weaker (6.6 K vs ax 10.5 K), but the report
REFUSES to call that "3D is wrong", because comparing two solvers against each
other is evidence about neither (section 12.4).  It names the cheapest
third-party ruler -- "解析导热门移植到 3D ... 这是最便宜、最锋利的一把尺" -- and
notes ax has had it since ladder item #4 while 3D had zero coverage.  This is
that gate.

The verdict it is built to deliver: if 3D reproduces the analytic slab transient
to the tolerance ax achieves, the thick-particle centre gap is NOT the solid
conduction operator, and the search moves to the asymmetries section 12.4 still
lists (Arrhenius LUT vs direct form; 3D's unconditional ``rho += drho``; the
inert-specie filter).  If 3D does not reproduce it, that is the defect, and it is
quantified against an oracle rather than against another solver.

PROTOCOL, shared verbatim with ``tests/axisym/test_ax_conduction_analytic.py`` so
the two RMS numbers are comparable and not merely similar: same band, same
T_I/T_1, same D_lu, same Fo, L = 48 cells (ax's own geometry), the same
cell-centre sampling grid, the same near-face mask, and the same reference series
-- imported from ``tests/conduction_oracle.py``, never re-typed.

Note on D_lu across formats: the relaxation differs (D2Q5 gives
omega = 1/(3*0.05+0.5) = 1.538, D3Q7 gives 1/(4*0.05+0.5) = 1.429), but the
lattice diffusivity -- the number the discrete PDE actually advances -- is 0.05
in both.  So this compares conduction operators, not diffusion coefficients.
0.05 also sits above the D3Q7 floor (1/1.8-0.5)/4 = 0.013889, so nothing here is
being clamped.
"""
import numpy as np
import pytest
import taichi as ti
from conduction_oracle import (
    profile_coordinates,
    reduced_temperature,
    rms_error,
    series_slab,
)

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

# Shared with the ax gate verbatim.
T_I, T_1 = 300.0, 873.0
T_REF, T_SCALE = 300.0, 1700.0
S1 = (T_1 - T_REF) / T_SCALE
S0 = (T_I - T_REF) / T_SCALE
ALPHA = 0.05
FO = 0.1

NX = NY = 6      # transverse extent; lateral periodicity keeps the field 1-D
NZ = 49          # L = 48, ax's own geometry, so its 0.012-0.025 is the reference

# Calibrated by scripts/experiments/lbm3d_slab_conduction_rms.py and
# lbm3d_solid_ts_diagnosis.py section E, on this tree:
#   declared_bc (production order, no host stamp) : RMS 0.01173 at Fo=0.1
#   stamp     (population rest-state each step)    : 0.02360 / 0.02119 / 0.01848
#                                                    at Fo 0.03 / 0.05 / 0.1
# The threshold is ax's OWN gate (0.06), deliberately not a fresh number: the
# point is that 3D clears the standard ax is held to, and both 3D protocols sit
# inside ax's measured band 0.012-0.025.  An inherited threshold needs no
# per-protocol recalibration -- that is what makes it a shared ruler.
GATE = 0.06


def build(nz: int = NZ, nx: int = NX, ny: int = NY, alpha: float = ALPHA,
          name: str = "cond3d", closure: str = "stamp") -> LBM3DSolver:
    """All-solid slab, heated from z-lo, insulated at z-hi, x/y periodic.

    Closure variants, because they are NOT all equivalent and the difference is
    itself the finding (scripts/experiments/lbm3d_solid_ts_diagnosis.py):

    ``"declared_bc"`` -- the gate's primary protocol: same geometry, no stamp.
        The hot face comes only from ``set_TS_BC(4, fixedValue)``, whose NEE
        reconstruction keeps the streamed outflow population and rebuilds just
        the missing characteristic.  More accurate than the stamp (0.01173 vs
        0.01848 at Fo=0.1) and it is the path a config reaches through the
        loader, so it is what this gate should be judging.

    ``"stamp"`` -- z flow faces `wall` (so the pure-solid TS streaming bounces =
        adiabatic back face) plus a per-step population-level rest-state stamp at
        the hot face, mirroring the ax gate, whose own comment reads "an S-only
        stamp never enters the transport".  Kept as a compared variant, not as
        the primary: the two agree, and the stamp is the cruder one.

    ``"adiabatic"`` -- no hot face at all (face 4 zeroGradient).  The negative
    control for the RMS.

    ``"wrapped"`` -- all six flow faces periodic, i.e. the geometry this gate
    was first built with.  Do NOT use it as a slab: the pure-solid TS
    out-of-bounds decision is taken from the FLOW BC
    (``_evolution.py:1666-1700`` reads ``self.bc[...]``, not the scalar field's
    own), so the populations wrap across the seam while the scalar closure also
    writes that face.  That protocol read RMS 0.176..1.144 and put the far face
    at theta 3.23 (T ~ -977 K) at *unchanged total enthalpy* -- the seam moves
    enthalpy rather than conducting it.

    The order of operations is the one proven in
    ``test_trange_linear_map_3d.py``: Trange is a compile-time constant so it is
    set before anything is seeded; ``solid`` is runtime data and
    ``default_init()`` zeroes it inside ``init_simulation``, so it goes after;
    ``init_kernel()`` then re-seeds the populations from the final ``S``.
    """
    s = LBM3DSolver(
        float(nx), float(ny), float(nz), 1.0, 1.0, name,
        isThermal=True, isChemical=False, isPoro=False, isRadiation=False,
        collision_model=COLLISION_MODEL.BGK, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.set_fluid_thermal_diff(alpha)
    s.set_solid_thermal_diff(alpha)
    s.set_viscosity(1e-5)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    if closure != "wrapped":
        # non-periodic z flow faces: the pure-solid TS transport bounces there,
        # which is what makes the back face adiabatic in the first place
        s.set_BC(4, BC_FLOW.wall)
        s.set_BC(5, BC_FLOW.wall)
    s.init_simulation()
    s.solid.fill(1.0)
    s.rhos.fill(1.0)
    s.TS.S.fill(S0)
    s.TF.S.fill(S0)
    if closure == "adiabatic":
        s.set_TS_BC(4, BC.zeroGradient)   # no hot face at all
    else:
        s.set_TS_BC(4, BC.fixedValue)
        s.set_TS_BC_value(4, T_1)
    s.set_TS_BC(5, BC.zeroGradient)
    for face in (0, 1, 2, 3):
        s.set_TS_BC(face, BC.periodic)
    s.init_kernel()
    return s


@ti.kernel
def _stamp_face_kernel(
    S: ti.template(),
    g0: ti.template(), g1: ti.template(), g2: ti.template(), g3: ti.template(),
    g4: ti.template(), g5: ti.template(), g6: ti.template(),
    G0: ti.template(), G1: ti.template(), G2: ti.template(), G3: ti.template(),
    G4: ti.template(), G5: ti.template(), G6: ti.template(),
    w0: ti.f32, w1: ti.f32, w2: ti.f32, w3: ti.f32,
    w4: ti.f32, w5: ti.f32, w6: ti.f32,
    nx: ti.i32, ny: ti.i32, s1: ti.f32,
):
    """Write the z-lo face's D3Q7 rest state at S1 on device, one launch.

    A separate kernel, never an insertion into the stepping kernels: this
    repository's hard rule for diagnostics is that touching a production
    kernel's statement sequence moves every field by ~1 ulp and a large-number
    cancellation at an axis can amplify that to parts per thousand.

    The populations arrive as 14 explicit arguments because a Python list is not
    a legal taichi template value (`TypeError: cannot create weak reference to
    'list' object`), and TS.g_comp / TS.G_comp are lists of fields.
    """
    for i, j in ti.ndrange(nx, ny):
        S[i, j, 0] = s1
        g0[i, j, 0] = w0 * s1
        g1[i, j, 0] = w1 * s1
        g2[i, j, 0] = w2 * s1
        g3[i, j, 0] = w3 * s1
        g4[i, j, 0] = w4 * s1
        g5[i, j, 0] = w5 * s1
        g6[i, j, 0] = w6 * s1
        G0[i, j, 0] = w0 * s1
        G1[i, j, 0] = w1 * s1
        G2[i, j, 0] = w2 * s1
        G3[i, j, 0] = w3 * s1
        G4[i, j, 0] = w4 * s1
        G5[i, j, 0] = w5 * s1
        G6[i, j, 0] = w6 * s1


def stamp_hot_face(solver: LBM3DSolver) -> None:
    """Impose the hot face at the POPULATION level (both AB buffers).

    Device-side, because the first version did it with 14 numpy round-trips per
    step and measured 0.205 s/step against the solver's own 0.0016 s/step --
    the stamp cost 128x the entire physics step, which would have made this
    gate a 55-minute test.  Same finding, same fix as the ax evolution-refresh
    move to a standalone device kernel (2.68x).

    Both g_comp and G_comp are written because the AB swap order makes either
    one alone a partial stamp.
    """
    if not hasattr(stamp_hot_face, "_w"):
        w7 = np.asarray(solver.w7.to_numpy(), dtype=np.float32)
        stamp_hot_face._w = tuple(float(v) for v in w7)
    w = stamp_hot_face._w
    nx, ny = int(solver.nx), int(solver.ny)
    gs, Gs = solver.TS.g_comp, solver.TS.G_comp
    _stamp_face_kernel(
        solver.TS.S,
        gs[0], gs[1], gs[2], gs[3], gs[4], gs[5], gs[6],
        Gs[0], Gs[1], Gs[2], Gs[3], Gs[4], Gs[5], Gs[6],
        w[0], w[1], w[2], w[3], w[4], w[5], w[6],
        nx, ny, np.float32(S1),
    )


def theta(solver: LBM3DSolver) -> np.ndarray:
    """Transverse-mean reduced temperature theta(z) -- the 1-D readout."""
    prof = solver.TS.S.to_numpy().astype(np.float64).mean(axis=(0, 1))
    return reduced_temperature(prof, S1, S0)


def advance(nz: int, steps: int, alpha: float = ALPHA,
            closure: str = "declared_bc", stamp: bool = True) -> np.ndarray:
    """Build the slab, run it for ``steps``, return theta(z).

    The face is re-stamped after every step: a population stamp is consumed by
    collision+streaming immediately, so one pre-run stamp would decay into a
    Neumann condition.
    """
    s = build(nz=nz, alpha=alpha, name=f"cond3d_nz{nz}_{closure}",
              closure=closure)
    for _ in range(steps):
        s.step()
        if closure == "stamp" and stamp:
            stamp_hot_face(s)
    return theta(s)


def run_rung(nz: int = NZ, fo: float = FO, alpha: float = ALPHA,
             closure: str = "declared_bc",
             stamp: bool = True) -> tuple[float, np.ndarray, int]:
    """One rung of the ladder: (RMS against the oracle, final theta(z), steps).

    The profile comes back too, because the wiring legs judge the shape and not
    only the number.  The CLI ladder in
    ``scripts/experiments/lbm3d_slab_conduction_rms.py`` calls this same
    function, so a printed number and an asserted one cannot disagree.
    """
    L = nz - 1
    steps = int(round(fo * L * L / alpha))
    end = advance(nz, steps, alpha, closure, stamp)
    return rms_error(end, profile_coordinates(nz, L), fo), end, steps


@pytest.fixture(scope="module")
def _ti():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1)


@pytest.fixture(scope="module")
def base(_ti):
    """The primary rung, computed once and read by the legs below."""
    rms, end, steps = run_rung()
    return {"rms": rms, "theta": end, "steps": steps,
            "zl": profile_coordinates(NZ, NZ - 1)}


class TestConductionWiring:
    """The legs that make the RMS number mean something.

    A Dirichlet face that never enters the transport leaves a flat profile, and a
    flat profile scored against a slowly-varying reference is the empty
    proposition this repository keeps paying for (AGENTS: the ``TS_surface``
    probe pinned at its 305 K initial value; the open-face closure legs that
    agreed only because the fixture carried no face velocity).  So the boundary
    must be shown to act before its RMS is read.
    """

    def test_initial_state_is_the_uniform_cold_slab(self, _ti):
        """Seeding honesty: before any step theta = 1 everywhere, including the
        face cell, because the stamp takes effect with the first step."""
        end = advance(NZ, 0)
        assert float(np.abs(end - 1.0).max()) < 1e-6, (
            f"pre-run theta spans {end.min():.4f}..{end.max():.4f} instead of the "
            "declared initial state -- the fixture is not what the legs assume"
        )

    def test_dirichlet_face_reaches_the_transport(self, base):
        assert abs(base["theta"][0]) < 0.05, (
            f"stamped face reads theta={base['theta'][0]:.4f} where the oracle "
            "says 0 -- the fixedValue stamp is not entering the solid transport, "
            "so every profile number from this fixture is unowned"
        )

    def test_insulated_back_face_stays_near_the_initial_state(self, base):
        end = base["theta"]
        oracle_back = float(series_slab(np.array([base["zl"][-1]]), FO)[0])
        assert abs(end[-1] - 1.0) < 0.15, (
            f"back face theta={end[-1]:.4f} (initial state 1, oracle "
            f"{oracle_back:.4f}) -- the 'insulated' face is leaking"
        )

    def test_profile_is_monotonic_cold_away_from_the_face(self, base):
        """theta rises away from the stamped face (theta=0 there, 1 = initial).

        Polarity note, because the first draft of this leg had it backwards and
        the probe's `monotonic=False` column is what caught it: theta is the
        REDUCED temperature (T - T_face)/(T_initial - T_face), so it grows with
        distance from the hot face.  "Shell hotter than centre" is the statement
        theta(centre) > theta(shell) -- parity-report section 12 settled the
        'inverted profile' question by checking exactly this on the same ray.
        """
        end = base["theta"]
        grad = np.diff(end)
        assert np.all(grad >= -1e-4), (
            f"theta must grow away from the stamped face; max fall "
            f"{grad.min():.2e} at cell {int(np.argmin(grad))}"
        )

    def test_the_ruler_has_teeth(self, _ti, base):
        """Negative control: no hot face anywhere -> the slab cannot move.

        With face 4 on zeroGradient and the z flow faces bouncing, the domain is
        adiabatic and initially uniform, so theta must stay exactly 1 and the RMS
        against a boundary-driven oracle must blow up.  If it did not, the RMS
        would be measuring something other than the transient it claims to
        sample.

        This replaced two failed formulations, both of which were the leg's
        fault rather than the solver's:
        * ``alpha = 1e-9`` -- that drives the scalar relaxation to
          omega = 1/(4e-9+0.5) = 2, the exactly-critical edge already recorded
          for D=0 scalars (3D leaves TF/TS uncapped by the ruling),
          and the field RINGS (theta 1.00/1.67/2.11/1.96/2.01) instead of
          freezing; "small diffusivity" is not "no motion" in LBM.
        * ``stamp=False`` -- the declared fixedValue heats the slab on its own,
          which is the point the agreement leg below now pins.
        """
        still = advance(NZ, base["steps"], closure="adiabatic")
        assert float(np.abs(still - 1.0).max()) < 1e-6, (
            f"an adiabatic slab drifted to {still.min():.6f}..{still.max():.6f}"
        )
        rms_still = rms_error(still, base["zl"], FO)
        assert rms_still > 0.3, (
            f"an adiabatic slab gives RMS {rms_still:.4f}: the readout is "
            "insensitive to the boundary, so the RMS it reports identifies "
            "nothing"
        )

    def test_the_population_stamp_variant_agrees_and_is_the_cruder_one(
            self, _ti, base):
        """The ax-style population stamp works in 3D too, but it is worse.

        Rewriting all seven face populations to the rest state each step is a
        cruder boundary than the solver's own NEE reconstruction, which keeps the
        already-streamed OUTFLOW population and rebuilds only the missing
        characteristic -- the same distinction this repository drew for the
        3D/ax open z faces (first-order rebuild vs second-order collision).
        Measured at Fo=0.1: declared 0.01173, stamped 0.01848.

        The bound asserted is the shared standard itself, not a hand-tuned
        epsilon: two ways of imposing one boundary must agree to within the
        tolerance either of them is judged by.  If they ever diverge beyond that,
        the discrepancy -- not the RMS -- is the finding.
        """
        rms_stamp, end_stamp, _steps = run_rung(closure="stamp")
        assert rms_stamp < GATE, (
            f"the stamped variant reads RMS {rms_stamp:.5f}, outside the shared "
            f"{GATE} standard"
        )
        assert abs(rms_stamp - base["rms"]) < GATE, (
            f"stamp RMS {rms_stamp:.5f} vs declared-BC RMS {base['rms']:.5f} "
            "disagree by more than the standard both are judged against"
        )
        assert abs(float(end_stamp[-1] - base["theta"][-1])) < 5e-3, (
            f"back face theta differs: stamp {end_stamp[-1]:.5f} vs declared "
            f"{base['theta'][-1]:.5f}"
        )


class TestConductionAccuracy:
    """The parity verdict itself, on ax's own scale."""

    def test_slab_conduction_rms(self, base):
        rms = base["rms"]
        print(f"3D slab conduction RMS = {rms:.5f} at Fo={FO}, L={NZ - 1}, "
              f"alpha={ALPHA}, steps={base['steps']} "
              f"(ax reference 0.012-0.025, gate 0.06)")
        assert GATE is not None, (
            "threshold not calibrated -- run scripts/experiments/"
            "lbm3d_slab_conduction_rms.py and set GATE from the measurement"
        )
        assert rms < GATE, f"3D slab conduction RMS {rms:.5f} exceeds {GATE}"

    def test_the_number_is_reproducible(self, _ti, base):
        """Determinism, so a later move in RMS means a code change and not the
        trajectory-splitting sensitivity this repository has recorded for
        host-side reads inside a stepping loop."""
        rms_again, _end, _steps = run_rung()
        assert rms_again == base["rms"], (
            f"same protocol gave {rms_again:.8f} then {base['rms']:.8f}"
        )

    def test_the_readout_responds_to_the_protocol(self, _ti, base):
        """Sensitivity with no predicted direction: which way the RMS moves with
        Fo is a measurement, and AGENTS A15 is exactly that a threshold may not
        be written as a guess."""
        rms_half, _end, _steps = run_rung(fo=FO / 2)
        assert abs(rms_half - base["rms"]) > 1e-6, (
            f"Fo={FO / 2} and Fo={FO} gave the same RMS {base['rms']:.6f} -- the "
            "readout does not respond to the transient it claims to sample"
        )
