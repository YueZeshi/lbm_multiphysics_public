"""The volume-source projection's TWO demands are different physics; pin both.

Why this module exists
----------------------
``basic.pyroVolumeProjection`` was armed-then-NaN at the pyrolysis family's own DT, and the
measurement (``) says
why: the archived demand ``d = drho - div(rho*u)`` asks the projection to remove the
divergence of the ALREADY-DEVELOPED field, which on a driven duct is ~470x larger than the
gas source it was built to carry.  An all-Neumann ``du`` cannot change the boundary flux
that produces it, so the BC stamp and the projection undo each other with gain > 1
(measured 198x-2400x per step) -- and that survives BOTH a converged solve and a made-
compatible RHS, so it is the formulation, not the iteration.

The new ``demand="source"`` arm instead carries only what this step injected, with the
potential held at ``phi = 0`` on the faces whose velocity the BC prescribes (so the gas has
somewhere to GO).  Same fixture, same DT: FINITE through 100 steps.

Thermal expansion enters here, as a DIVERGENCE demand
``rho*(1/T)DT/Dt`` -- the retracted ``delta rho = -rho*dT/T`` mass-source form was the
wrong ledger ( section 0/2),
and this is section 2(b)'s home for it.

Lane: default, one solver per leg (this machine access-violates past ~9 Taichi solizers in
a process).  The finiteness comparison is `slow`.
"""
import numpy as np
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 12, 10


def _solver(demand="source", expansion=False, faces="open", temperature=False,
            darcy=1.0):
    """A fresh solver with the projection armed, before any step is traced.

    `darcy` is set at CONSTRUCTION because `set_poro_Darcy` is per-zone MAX accumulation
    (`_io.py`: "plain whole-field replacement silently zeroed every earlier zone's drag"):
    calling it again with 0 after 1 leaves the field at 1.  The first version of the
    zero-drag leg below did exactly that and measured a capacity of 1/1.025 while believing
    it had switched the drag off.
    """
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=temperature, isChemical=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_viscosity(0.05)
    s.set_poro_Darcy(np.ones((NR, NZ)), darcy)
    if faces == "open":
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
    else:
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    if faces == "open":
        s.set_v_BC_value(2, [0.0, 0.02, 0.0])
    s.set_specie("wood", True, 18.0, is_solid=True)
    s.set_specie("N2", False, 28.0)
    s.set_inert_specie("N2")
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    if temperature:
        s.TF_S.fill(0.0)
    s.init_simulation()
    s.set_pyro_projection(True, iters=200, demand=demand, expansion=expansion)
    return s


class TestDefaultsAreTheArchivedForm:
    """Nothing archived moves because this file exists."""

    def test_construction_defaults(self):
        ti.init(arch=ti.cpu)
        s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                             isChemical=True)
        assert s._pyro_projection is False
        assert s._pyro_projection_demand == "residual", (
            "the default demand must stay the archived residual form; 'source' changes "
            "the flow trajectory and every leg in data/benchmark was recorded on residual"
        )
        assert s._pyro_expansion is False
        assert s._pyro_projection_mobility is False, (
            "the Darcy-capacity throttle changes the demand the projection solves for, so "
            "every armed reading taken before 2026-10-09 was recorded without it; promoting "
            "it is a re-archive event and must be a separate adjudication"
        )

    def test_armed_without_arguments_is_the_archived_path(self):
        s = _solver(demand="residual")
        assert s._pyro_projection_demand == "residual"
        assert s._pyro_expansion is False


class TestTheTwoDemandsAreDifferentThings:
    """The discriminator: source ignores the field, residual is dominated by it."""

    def test_source_demand_is_the_injected_volume_alone(self):
        s = _solver(demand="source")
        # a velocity field with a real divergence: the residual form would fold it in
        v = s.v.to_numpy().copy()
        v[:, :, 1] = 0.03
        s.v.from_numpy(v.astype(np.float32))
        s.drho.fill(0.0)
        band = np.zeros((NR, NZ), dtype=np.float32)
        band[:, 3:6] = 1.0e-4
        s.drho.from_numpy(band)
        s.flow.ab_pyro_projection_prepare_source()
        d = s._pyro_demand.to_numpy()
        assert np.allclose(d, band, rtol=0, atol=1e-12), (
            "with gasState OFF the source demand must EQUAL the injected lattice "
            f"increment exactly; got max deviation {np.abs(d - band).max():.3e}"
        )

    def test_residual_demand_actually_contains_the_field(self):
        """The same fixture under the archived form must NOT equal the source.

        Without this leg the two prepare kernels could be collapsed into one and every
        other assertion here would still pass -- this is the tooth that says the modes
        are genuinely two different questions asked of the solve.
        """
        s = _solver(demand="residual")
        v = s.v.to_numpy().copy()
        v[:, :, 1] = 0.03
        s.v.from_numpy(v.astype(np.float32))
        grad = np.zeros((NR, NZ), dtype=np.float32)
        grad[:, 1:] = 0.02
        s.v.from_numpy(np.stack([np.zeros((NR, NZ)), grad,
                                 np.zeros((NR, NZ))], axis=-1).astype(np.float32))
        s.drho.fill(0.0)
        band = np.zeros((NR, NZ), dtype=np.float32)
        band[:, 3:6] = 1.0e-4
        s.drho.from_numpy(band)
        s.flow.ab_pyro_projection_prepare()
        d = s._pyro_demand.to_numpy()
        assert not np.allclose(d, band, atol=1e-9), (
            "the residual form returned the source verbatim, i.e. it is not reading "
            "div(rho*u) -- the mode distinction has become decoration"
        )
        # and the source form, same state, is still exactly the source
        s.drho.from_numpy(band)
        s.flow.ab_pyro_projection_prepare_source()
        assert np.allclose(s._pyro_demand.to_numpy(), band, atol=1e-12)


class TestExpansionIsADivergenceNotAMassSink:
    """The retracted C3 must not come back through this door."""

    def test_expansion_refuses_the_residual_demand(self):
        """Expansion added to a measured-residual RHS would cancel itself."""
        s = _solver(demand="residual", temperature=True)
        with pytest.raises(ValueError, match="demand='source'"):
            s.set_pyro_projection(True, iters=64, demand="residual", expansion=True)

    def test_expansion_needs_a_temperature_channel(self):
        s = _solver(demand="source", temperature=False)
        with pytest.raises(ValueError, match="temperature"):
            s.set_pyro_projection(True, iters=64, demand="source", expansion=True)

    def test_isothermal_field_adds_exactly_zero(self):
        """Negative control: no DT => the expansion term is identically 0.

        Measured on the stability bench too (the demand was bit-identical with the knob
        armed on a uniform-T field).  An expansion term that fired without a temperature
        change would be a source from nothing.
        """
        s = _solver(demand="source", expansion=True, temperature=True)
        assert s.TF_S.to_numpy().max() == 0.0
        band = np.zeros((NR, NZ), dtype=np.float32)
        band[:, 3:6] = 1.0e-4
        s.drho.from_numpy(band)
        s.flow.ab_pyro_projection_prepare_source()
        assert np.allclose(s._pyro_demand.to_numpy(), band, atol=1e-12), (
            "an isothermal field must add nothing; the expansion term is not inert"
        )

    def test_heating_gives_the_closed_form_outflow(self):
        """Analytic oracle: a pore gas heated by DT in one step needs
        ``div(rho u) = rho*(1/T)DT/Dt``, added to the injected volume.

        Sign matters: heating must produce OUTWARD (positive) demand, never a mass sink --
        that is precisely the distinction the retracted C3 implementation got wrong.
        """
        s = _solver(demand="source", expansion=True, temperature=True)
        # Derive the expected value from the solver's OWN temperature mapping rather than
        # hardcoding a band: the first version of this leg assumed Trange [300, 1300] and
        # failed against the construction default (v_scale = 2000), which was the test's
        # error, not the kernel's.  `Trange` is an affine map (ruling), so
        # T = v_ref + S*v_scale and DT = DS*v_scale are exact.
        v_ref = float(s.TF_v_ref)
        v_scale = float(s.TF_v_scale)
        s._pyro_T_prev.fill(0.0)               # T_prev = v_ref
        s.TF_S.fill(0.015)                      # T = v_ref + 0.015*v_scale
        s.drho.fill(0.0)
        s.flow.ab_pyro_projection_prepare_source()
        d = s._pyro_demand.to_numpy()
        dT = 0.015 * v_scale
        T = v_ref + dT
        want = 1.0 * dT / T                     # rho * (1/T) DT/Dt, rho = 1
        assert np.allclose(d, want, rtol=2e-6), (
            f"expansion demand read {d[0, 0]:.6e}, closed form {want:.6e} "
            f"(rho*(1/T)DT/Dt with rho=1, T {v_ref:.0f} -> {T:.0f} K)"
        )
        assert (d > 0).all(), "heating must demand outflow, never a sink"
        # and the previous-temperature bookkeeping advanced, or the next step reuses it
        assert np.allclose(s._pyro_T_prev.to_numpy(), 0.015, atol=1e-7)

    def test_history_is_seeded_at_the_first_step_not_at_the_setter(self):
        """The loader arms the knob long BEFORE `initialCondition` stamps TF_S.

        Copying TF_S in the setter therefore stored a pre-IC field, and the first step's
        DT became the WHOLE temperature -- measured on the 688 K leg: `u_max = 0.30000`
        (the velocity-limiter ceiling) at step 0 and NaN by step 1000, against 0.05000
        (the inlet value) with the knob off.  Two readings from the same canary, same DT,
        same config, one knob.
        """
        s = _solver(demand="source", expansion=True, temperature=True)
        assert np.abs(s._pyro_T_prev.to_numpy()).max() == 0.0, (
            "the setter must not snapshot TF_S: the initial condition has not been applied "
            "at that point, and a stale snapshot becomes a fake temperature jump on step 1")
        s.drho.fill(0.0)
        s.step()
        assert np.allclose(s._pyro_T_prev.to_numpy(), s.TF_S.to_numpy(), atol=1e-7), (
            "after the first step the history must equal the field it just read")

    def test_expansion_refuses_a_checkpoint_without_its_history(self):
        """Restart is exactly where an unseeded time derivative comes back to bite."""
        import logging
        import os
        import tempfile

        s = _solver(demand="source", expansion=True, temperature=True)
        s.drho.fill(0.0)
        s.step()
        ckpt_dir = os.path.join(tempfile.gettempdir(), "ax_proj_ckpt_probe")
        os.makedirs(ckpt_dir, exist_ok=True)
        path = s.export_checkpoint(ckpt_dir)
        with np.load(path) as ck:
            assert "pyro_T_prev" in ck.files, (
                "the expansion history is solver state; an archive without it cannot "
                "restart this knob honestly")
            files = {k: ck[k] for k in ck.files}
        # what an older archive (or a run that had the knob off) leaves behind
        files.pop("pyro_T_prev")
        stale = os.path.join(ckpt_dir, "stale.npz")
        np.savez(stale, **files)
        with pytest.raises(ValueError, match="pyroVolumeExpansion"):
            s.import_checkpoint(stale, None, logging.getLogger("probe"))


class TestClosedDomainStaysSolvable:
    """No outlet => the uniform part of the source is NOT the projection's business.

    Before `ab_pyro_projection_drop_mode` existed, a sustained source on a closed domain
    was fed to an all-Neumann operator that has no answer for it (solvability needs
    `sum(r_i d_i) = 0`, while injection has `sum(r_i d_i) > 0` by construction).  The
    iterate then drifts instead of converging -- measured on this fixture before the fix:
    `max|phi|` 1.04e-2 at step 30 -> 4.99e-2 at step 100, growing linearly with no bound.
    """

    def test_demand_is_made_solvable_and_the_potential_stays_bounded(self):
        """A LOCALISED source in a closed box: the spatial part is projected, the
        volume-averaged part is left to the pressure carrier.

        (A uniform source here would be ENTIRELY the uniform mode, so the demand would
        vanish after the mean is dropped and this leg would assert nothing -- the first
        version of it did exactly that, and the failure was the tolerance dividing by the
        residue it had just zeroed.  A pellet-like source is the case that has both a
        solvable part and a part that must not be projected.)
        """
        s = _solver(demand="source", faces="closed")
        src = np.zeros((NR, NZ), dtype=np.float32)
        src[: NR // 3, :] = 2.0e-5          # a pellet sitting against the axis
        r = s.r_field.to_numpy().astype(np.float64)[:, None]
        scale = float((src * r).sum())      # ring-weighted injection per step
        phis = []
        for _ in range(120):
            s.drho.from_numpy(src)
            s.step()
            phis.append(float(np.abs(s._pyro_phi.to_numpy()).max()))
        d = s._pyro_demand.to_numpy().astype(np.float64)
        assert abs((d * r).sum()) < 1e-4 * scale, (
            f"the demand's ring-weighted mean is {abs((d * r).sum()):.3e} against an "
            f"injection of {scale:.3e} -- on a closed domain an all-Neumann solve cannot "
            "carry a net volume, so leaving the uniform part in makes the problem "
            "unsolvable (that is what made phi drift)")
        assert (np.abs(d)[NR // 3:] > 0).any() and (np.abs(d)[: NR // 3] > 0).any(), (
            "the post-drop demand is identically zero -- the mean removal swallowed the "
            "whole problem instead of just its uniform mode")
        late = max(phis[60:])
        assert late < 5e-3, (
            f"max|phi| reached {late:.3e} over 120 steps (first-window value "
            f"{phis[20]:.3e}); a drifting potential is the signature of an incompatible "
            "RHS -- before ab_pyro_projection_drop_mode this fixture measured "
            "1.04e-2 at step 30 growing to 4.99e-2 at step 100")
        assert max(phis) < 10 * phis[20], (
            f"phi grew {max(phis) / phis[20]:.1f}x across the run; boundedness is the "
            "whole point of dropping the uniform mode")


class TestOpenFacesCarryTheVolume:
    """phi = 0 on a BC-prescribed face is what gives the injected gas somewhere to go.

    Exercised through `ab_pyro_projection_jacobi_cyl`, the solve the source demand actually
    runs (the interim Cartesian version of this kernel was deleted once the cylindrical one
    landed, so pinning the old name here would test code nothing calls).
    """

    def test_potential_is_dirichlet_on_the_open_face(self):
        s = _solver(demand="source", faces="open")
        s._pyro_demand.fill(1.0e-4)
        s._pyro_phi.fill(0.0)
        s._pyro_open_zmin = True
        s._pyro_open_zmax = True
        for _ in range(40):
            s.flow.ab_pyro_projection_jacobi_cyl()
            s.flow.ab_pyro_projection_swap()
        phi = s._pyro_phi.to_numpy()
        assert np.allclose(phi[:, 0], 0.0, atol=1e-12), "inlet face is not Dirichlet"
        assert np.allclose(phi[:, -1], 0.0, atol=1e-12), "outlet face is not Dirichlet"
        assert np.abs(phi[:, 1:-1]).max() > 1e-6, (
            "the interior potential is zero too -- the solve did nothing, so these two "
            "assertions above would pass on an empty field"
        )

    def test_closed_box_keeps_the_neumann_faces(self):
        """With no directed face the flags must stay off and nothing is pinned to 0."""
        s = _solver(demand="source", faces="closed")
        s._pyro_demand.fill(1.0e-4)
        s._pyro_phi.fill(0.0)
        s._pyro_open_zmin = False
        s._pyro_open_zmax = False
        for _ in range(40):
            s.flow.ab_pyro_projection_jacobi_cyl()
            s.flow.ab_pyro_projection_swap()
        phi = s._pyro_phi.to_numpy()
        assert np.abs(phi).max() > 1e-6, "a fully-Neumann solve produced no potential"

    def test_the_solve_is_mass_neutral_under_either_demand(self):
        """The displacement adds velocity and never mass, whichever RHS fed it.

        This is the invariant that makes the projection safe to arm at all; re-asserted
        here for the new kernels rather than inherited from the residual-only gate.
        """
        for demand in ("source", "residual"):
            s = _solver(demand=demand)
            s.drho.fill(2.0e-4)
            s.flow.ab_pyro_projection_prepare_source() if demand == "source" \
                else s.flow.ab_pyro_projection_prepare()
            before = s.G_buffer.to_numpy().astype(np.float64).sum(axis=2)
            s.flow.ab_pyro_projection_solve_apply(64)
            after = s.G_buffer.to_numpy().astype(np.float64).sum(axis=2)
            scale = max(np.abs(after).max(), 1e-30)
            assert np.abs(after - before).max() < 1e-5 * scale, (
                f"demand={demand}: the apply changed the density sum, so it injects "
                "mass and not only velocity"
            )


@pytest.mark.slow
def test_source_demand_is_finite_where_the_archived_one_is_not():
    """The headline measurement, as a regression: same fixture, two demands.

    residual -> non-finite inside the window (this is the reading reproduced
    on a 21x40 duct at the family's DT); source -> finite over the same window.  Both
    legs run the shipped path, not an instrument's private copy of it.
    """
    nr, nz = 21, 40

    def leg(demand, steps=120):
        ti.init(arch=ti.cpu)
        s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                             isThermal=False, isChemical=True, isPoro=True,
                             streaming_model=STREAMING_MODEL.AB,
                             collision_model=COLLISION_MODEL.BGK)
        s.set_viscosity(0.05)
        s.set_poro_Darcy(np.ones((nr, nz)), 1.0)
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
        s.set_BCs(s.bc)
        s.set_v_BC_value(2, [0.0, 0.02, 0.0])
        s.set_specie("wood", True, 18.0, is_solid=True)
        s.set_specie("N2", False, 28.0)
        s.set_inert_specie("N2")
        s.rho.fill(1.0)
        s.v.fill(0.0)
        s.v_raw.fill(0.0)
        s.init_simulation()
        s.set_pyro_projection(True, iters=300, demand=demand)
        src = np.zeros((nr, nz), dtype=np.float32)
        src[:, nz // 3:2 * nz // 3] = 2.0e-5
        first_bad = None
        for k in range(1, steps + 1):
            s.drho.from_numpy(src)
            s.step()
            if not (np.isfinite(s.rho.to_numpy()).all()
                    and np.isfinite(s.v.to_numpy()).all()):
                first_bad = k
                break
        return first_bad

    assert leg("residual") is not None, (
        "the archived demand came out FINITE -- either it was fixed (then retire this leg "
        "and re-register the archived legs) or the fixture stopped exercising it"
    )
    assert leg("source") is None, "the source demand blew up inside the same window"


class TestTheSourceModeRunsTheCylindricalSolve:
    """Which kernel the product path launches, counted rather than inferred.

    The cylindrical operator is the whole point of §10.1, and a closed-form gate on a numpy
    helper does NOT prove the solver calls it -- the helper could be right while the kernel
    stays Cartesian.  So this counts dispatches, the way
    `test_ax_pyro_mass_source.py::test_the_post_stream_kernel_dispatches_only_on_strict`
    counts launches instead of trusting a mass number to reveal wiring.
    """

    # The kernels that exist NOW.  `ab_pyro_projection_jacobi_open` is deliberately absent:
    # it was written in this session and deleted in the same session, because the source
    # demand moved onto the cylindrical solve, which carries the Dirichlet faces itself
    # (`_pyro_open_zmin/_pyro_open_zmax` are compile-time flags).  Two kernels that both pin
    # phi on the open faces is the A38 shape -- a second copy of a rule, one of them
    # eventually untested.  A counter reaching for the retired name would be a reference to
    # a rule that no longer has a home, so this table is the live-kernel list.
    # tuple of pairs, not a dict: ruff RUF012 is right that a mutable class attribute is
    # shared state, and nothing here needs dict semantics (the labels are iterated, never keyed).
    _KERNELS = (
        ("cyl", "ab_pyro_projection_jacobi_cyl"),
        ("cart", "ab_pyro_projection_jacobi"),
    )

    def _counting(self, s):
        """Count which Jacobi kernel the step actually launches.

        Instance monkey-patching works because `ab_pyro_projection_solve_apply` is plain
        Python and looks the kernel up through `self.flow.` each step -- if that dispatch
        were ever inlined into a Taichi kernel this leg would read 0/0, and the
        `sum(calls.values()) > 0` self-check below is what catches that instead of letting
        every assertion here pass vacuously.
        """
        calls = {k: 0 for k, _ in self._KERNELS}
        real = {k: getattr(s.flow, name) for k, name in self._KERNELS}

        def wrap(key):
            def inner():
                calls[key] += 1
                real[key]()
            return inner

        for key, name in self._KERNELS:
            setattr(s.flow, name, wrap(key))
        s.drho.fill(2.0e-5)
        s.step()
        assert sum(calls.values()) > 0, (
            f"the counter saw NO projection launch at all ({calls}) -- the dispatch is not "
            "reachable from step(), so the assertions below would all pass vacuously")
        return calls

    def test_source_mode_uses_the_cylindrical_operator(self):
        s = _solver(demand="source", faces="open")
        calls = self._counting(s)
        assert calls["cyl"] > 0, (
            "the source demand did not launch ab_pyro_projection_jacobi_cyl -- the "
            "axisymmetric conservation form is not on the product path")
        assert calls["cart"] == 0, (
            "source mode still launches the Cartesian (index-space) Jacobi kernel; that "
            "operator books the radial divergence without the face radius, which is the "
            "defect §3.1/§10.1 removed")

    def test_archived_residual_mode_still_uses_the_cartesian_operator(self):
        """The archived arm must be untouched -- and this is what proves the leg above is a
        real discriminator rather than a counter that always reads zero for `cart`."""
        s = _solver(demand="residual")
        calls = self._counting(s)
        assert calls["cart"] > 0, (
            "residual mode no longer launches the archived Cartesian kernel; either the "
            "archived arm was moved onto the new operator (a re-archive obligation, not a "
            "no-op) or the wiring broke")
        assert calls["cyl"] == 0, (
            "residual mode picked up the new operator: the archived arm's trajectory "
            "changed, which is a re-archive event, not a silent switch")

    def test_the_dispatch_is_a_function_of_the_knob(self):
        """Each leg above asserts one half of a pair.  Read the pair in one place and a
        dispatch that ignored `demand` (say, always `cyl`) cannot hide: then one of the two
        polarity checks below must fail, instead of one leg passing and the other never
        having been written."""
        a = self._counting(_solver(demand="source", faces="open"))
        b = self._counting(_solver(demand="residual", faces="open"))
        assert (a["cyl"] > 0) != (b["cyl"] > 0), (
            f"the cylindrical launch does not depend on pyroVolumeProjectionDemand "
            f"(source {a} / residual {b})")
        assert (a["cart"] > 0) != (b["cart"] > 0), (
            f"the Cartesian launch does not depend on the knob (source {a} / residual {b})")

    def test_the_relaxation_reaches_the_cylindrical_arm_by_measurement(self):
        """Behavioural twin of `TestTheUnderRelaxationReachesBothArms`: the gain must actually
        move the cylindrical arm's displacement, not merely appear in its source.

        The repo rule from the SLBM force-weight gate applies here: a gate that matches formula
        against formula passes when both copies are wrong.  The AST leg proves the name is read;
        this leg proves the read is on the product path, by running the same
        `ab_pyro_projection_solve_apply` a step runs and measuring `max|delta G|`.  Their
        `test_relaxation_scales_the_applied_displacement` does exactly this for the archived
        Cartesian arm; without this leg the cylindrical arm's alpha is pinned only by a text
        check, which is what let the merge leave it unthreaded in the first place.
        """
        def displacement(alpha: float) -> float:
            s = _solver(demand="source", faces="open")
            s.set_pyro_projection(True, iters=100, demand="source")
            s._pyro_projection_alpha = alpha          # before the first trace, as the loader does
            demand = np.zeros((NR, NZ), dtype=np.float32)
            demand[0, :] = 1.0                        # concentrated at the axis -> real gradient
            s._pyro_demand.from_numpy(demand)
            before = s.G_buffer.to_numpy().copy()
            s.flow.ab_pyro_projection_solve_apply(iters=100)
            after = s.G_buffer.to_numpy()
            assert after.shape == before.shape, (
                f"shape drift {before.shape} -> {after.shape}: the snapshot and the field are "
                "not the same book, and a broadcasting subtraction would report a confident "
                "non-zero for a displacement of nothing")
            return float(np.abs(after - before).max())

        full = displacement(1.0)
        relaxed = displacement(0.1)
        assert full > 0.0, (
            "the cylindrical arm moved nothing at alpha = 1.0 -- the leg is vacuous, and a "
            "vacuous leg is how an unwired knob reads as verified")
        assert relaxed > 0.0, "alpha = 0.1 froze the correction instead of scaling it"
        assert relaxed < full, (
            f"the cylindrical displacement did not shrink with alpha ({relaxed:.6e} vs "
            f"{full:.6e}) -- `pyroVolumeProjectionRelaxation` is not reaching "
            "ab_pyro_projection_apply_cyl")


class TestTheDragCapacityThrottle:
    """`mobility` multiplies the demand by the local Darcy capacity 1/(1 + beta/2).

    WHY THIS EXISTS (report section 12).  With the cylindrical operator and the mode drop
    fixed, the expansion arm became FINITE but drove `u_max` to 0.285 against the velocity
    limiter's 0.3 ceiling and emptied the carrier-gas inventory to 75 %.  Reading it: the
    demand was ~16x the gas source in the heating stretch, and the projection has no
    pressure -- so it wrote the whole demanded divergence into the VELOCITY, in a pore where
    the Darcy rate says the correct response to a demanded divergence is a PRESSURE rise.
    The throttle hands the flow only what the drag can carry and leaves the rest as density,
    which is the pressure carrier's own job.

    Every leg here is against the OFF arm of the same fixture, so the relation is the knob's
    definition rather than a second implementation of it.
    """

    def _demand(self, mobility, darcy=1.0):
        s = _solver(demand="source", darcy=darcy)
        s.set_pyro_projection(True, iters=200, demand="source", mobility=mobility)
        s.drho.fill(0.0)
        band = np.zeros((NR, NZ), dtype=np.float32)
        band[:, 3:6] = 1.0e-4
        s.drho.from_numpy(band)
        s.flow.ab_pyro_projection_prepare_source()
        return s, s._pyro_demand.to_numpy().astype(np.float64), band.astype(np.float64)

    def test_mobility_refuses_the_residual_demand(self):
        """Throttling a demand that is not the injected volume would move the archived
        reading while throttling nothing physical -- refuse instead of reinterpreting."""
        s = _solver(demand="residual")
        with pytest.raises(ValueError, match="pyroVolumeProjectionMobility"):
            s.set_pyro_projection(True, demand="residual", mobility=True)

    def test_source_demand_accepts_the_throttle(self):
        """The accept twin of the refusal above (AGENTS: a raise leg needs an accept leg,
        otherwise 'only accepts the full specification' gets written as 'accepts the broken
        shape and rejects the working one')."""
        s = _solver(demand="source")
        s.set_pyro_projection(True, demand="source", mobility=True)
        assert s._pyro_projection_mobility is True

    def test_capacity_is_exactly_one_where_there_is_no_drag(self):
        """beta = 0 (coefDarcy 0) must leave the demand BITWISE alone.

        This is the arm that makes the knob inert on a transparent medium, and it is the
        leg that would fail if someone wrote the factor as e.g. `min(1, 2/beta)` with a
        floor instead of the capacity form.
        """
        s_off, d_off, band = self._demand(False, darcy=0.0)
        assert float(np.abs(s_off.coefDarcy.to_numpy()).max()) == 0.0, (
            "the fixture did not actually switch the Darcy resistance off -- then this leg "
            "measures a throttle that is armed against a live drag and proves nothing about "
            "the zero-drag limit. (`set_poro_Darcy` is per-zone MAX accumulation, so a "
            "second call with 0 cannot undo the first.)")
        _, d_on, _ = self._demand(True, darcy=0.0)
        assert np.array_equal(d_off, d_on), (
            "with zero Darcy resistance the throttle changed the demand -- capacity must be "
            "exactly 1 there, which is what makes arming this knob inert outside a porous "
            "region (max deviation "
            f"{np.abs(d_off - d_on).max():.3e})")
        assert np.array_equal(d_on, band), (
            "the demand is no longer the injected lattice increment even with no drag and "
            "no expansion -- the source form has grown an unexplained term")

    def test_demand_equals_the_solver_own_capacity_factor(self):
        """On the same fixture, ON == OFF / (1 + beta/2) with beta read from the solver's
        OWN fields (eps, nu_lu, coefDarcy) rather than a number typed into this file."""
        _, d_off, _ = self._demand(False)
        s, d_on, _ = self._demand(True)
        nu = float(s.visco)
        beta = (1.0 - s.solid.to_numpy().astype(np.float64)) * nu \
            * s.coefDarcy.to_numpy().astype(np.float64)
        cap = 1.0 / (1.0 + 0.5 * beta)
        inside = d_off != 0
        ratio = d_on[inside] / d_off[inside]
        assert np.allclose(ratio, cap[inside], rtol=1e-6, atol=0), (
            f"the throttled demand is not the demand times the Darcy capacity: worst "
            f"deviation {np.abs(ratio - cap[inside]).max():.3e} against a capacity of "
            f"{cap.min():.6f} -- the factor is being formed from something other than "
            "eps*nu_lu*coefDarcy")
        assert 0.9 < ratio.min() < 1.0, (
            f"capacity read {ratio.min():.6f} -- with beta = eps*nu*coefDarcy = "
            f"{beta.max():.4f} the expected value is {cap.min():.6f}; a ratio of exactly 1 "
            "would mean the throttle is not wired, and a ratio near 2/beta would mean it was "
            "written as the sustained-velocity factor instead of the one-step map")

    def test_a_checkpoint_records_and_refuses_a_different_throttle(self):
        """The capacity is applied WHILE the demand field is written, so an archive made
        under one convention cannot be continued under the other -- the stored demand would
        be on a different book."""
        import logging
        import os
        import tempfile

        s = _solver(demand="source")
        s.set_pyro_projection(True, demand="source", mobility=True)
        s.drho.fill(1.0e-4)
        s.step()
        ckpt_dir = os.path.join(tempfile.gettempdir(), "ax_proj_mobility_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        path = s.export_checkpoint(ckpt_dir)
        with np.load(path) as ck:
            assert "pyro_projection_state" in ck.files, (
                "the projection state must be exported whenever the projection is armed -- "
                "before 2026-10-09 that array was only written for the expansion arm, so a "
                "throttled run left no marker of the throttle behind")
            assert ck["pyro_projection_state"].shape[0] == 3, (
                "slot 2 is the mobility flag; a two-slot archive cannot carry it")
        # configured WITHOUT the throttle, archive written WITH it -> refuse
        s2 = _solver(demand="source")
        s2.set_pyro_projection(True, demand="source", mobility=False)
        with pytest.raises(ValueError, match="pyroVolumeProjectionMobility"):
            s2.import_checkpoint(path, None, logging.getLogger("probe"))
        # and the matching configuration must be accepted (the accept twin of the raise leg)
        s3 = _solver(demand="source")
        s3.set_pyro_projection(True, demand="source", mobility=True)
        s3.import_checkpoint(path, None, logging.getLogger("probe"))

    def test_a_checkpoint_refuses_a_different_demand_and_a_different_relaxation(self):
        """The demand picks the OPERATOR and the relaxation picks its gain, so both belong to
        the restart contract -- a raise leg plus its accept twin for each, per repo rule.

        Their stability result is `alpha x iters`-controlled on the production
        case; continuing such an archive under `alpha = 1.0` would apply a full correction to
        a demand field that only ever saw a tenth of one, and continuing a `source` archive
        under `residual` (or back) switches between the cylindrical and the Cartesian radial
        book -- the same reason the three flags are validated above.
        """
        import logging
        import os
        import tempfile

        s = _solver(demand="source")
        s.set_pyro_projection(True, demand="source", mobility=False)
        s._pyro_projection_alpha = 0.1              # before the first trace, as the loader does
        s.drho.fill(1.0e-4)
        s.step()
        ckpt_dir = os.path.join(tempfile.gettempdir(), "ax_proj_alpha_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        path = s.export_checkpoint(ckpt_dir)
        with np.load(path) as ck:
            assert "pyro_projection_demand" in ck.files and "pyro_projection_alpha" in ck.files
            assert float(ck["pyro_projection_alpha"][0]) == pytest.approx(0.1, abs=1e-7)
            # `allow_pickle=False` is how this reader opens every archive, so an object array
            # here would make the whole checkpoint unloadable -- measured, not predicted (the
            # first version of this export used `dtype=object` and every leg in this class died
            # on `ValueError: Object arrays cannot be loaded`).  The string must arrive as a
            # fixed-width unicode array, the way LBM3D stores `species_form`.
            assert ck["pyro_projection_demand"].dtype.kind != "O", (
                "pyro_projection_demand was written as an object array: np.load with "
                "allow_pickle=False refuses it, so no projection-armed checkpoint could be "
                "restarted at all.  Use np.array([str(...)]) (dtype `<U..`).")
            assert str(ck["pyro_projection_demand"].ravel()[0]) == "source"

        def _armed(demand, alpha):
            t = _solver(demand=demand)
            t.set_pyro_projection(True, demand=demand, mobility=False)
            t._pyro_projection_alpha = alpha
            return t

        with pytest.raises(ValueError, match="pyroVolumeProjectionRelaxation"):
            _armed("source", 1.0).import_checkpoint(path, None, logging.getLogger("probe"))
        with pytest.raises(ValueError, match="pyroVolumeProjectionDemand"):
            _armed("residual", 0.1).import_checkpoint(path, None, logging.getLogger("probe"))
        # accept twins: the identical configuration must restart, or the raises above prove nothing
        _armed("source", 0.1).import_checkpoint(path, None, logging.getLogger("probe"))

    def test_a_two_slot_archive_reads_as_unthrottled(self):
        """Backward compatibility, stated rather than assumed: archives written before the
        throttle exist with two slots.  They were by definition UNthrottled, so the import
        must read slot 2 as OFF (and accept an unthrottled run) instead of IndexErroring."""
        import logging
        import os
        import tempfile

        s = _solver(demand="source")
        s.set_pyro_projection(True, demand="source", mobility=False)
        s.drho.fill(1.0e-4)
        s.step()
        ckpt_dir = os.path.join(tempfile.gettempdir(), "ax_proj_mobility_legacy")
        os.makedirs(ckpt_dir, exist_ok=True)
        path = s.export_checkpoint(ckpt_dir)
        with np.load(path) as ck:
            files = {k: ck[k] for k in ck.files}
        files["pyro_projection_state"] = files["pyro_projection_state"][:2]
        # A pre- archive carries neither key, so drop them here too: leaving them
        # in place would make this leg exercise the CURRENT validation and report a green it
        # has not earned.
        for _k in ("pyro_projection_demand", "pyro_projection_alpha"):
            files.pop(_k, None)
        assert "pyro_projection_demand" not in files
        legacy = os.path.join(ckpt_dir, "legacy.npz")
        np.savez(legacy, **files)
        s2 = _solver(demand="source")
        s2.set_pyro_projection(True, demand="source", mobility=False)
        s2.import_checkpoint(legacy, None, logging.getLogger("probe"))
        # ... and an armed run must still be refused against it
        s3 = _solver(demand="source")
        s3.set_pyro_projection(True, demand="source", mobility=True)
        with pytest.raises(ValueError, match="pyroVolumeProjectionMobility"):
            s3.import_checkpoint(legacy, None, logging.getLogger("probe"))

    def test_an_archive_without_the_demand_key_warns_instead_of_claiming_a_match(
            self, caplog):
        """The scoping fix this leg exists to keep: an archive that DOES carry projection state
        must not be reported as "no projection marker", and a demand the archive cannot name
        must not be silently read as `residual`.

        Both halves are regressions that were live for one edit each:
        1. the first version hung the two new checks off the `ck_proj is None` `elif`, so a
           3-slot archive (state present, keys absent) fell into the pre- warning and
           told the user their archive had no marker at all -- a lying warning is exactly what
           the repo's "warnings must be honest" rule forbids;
        2. defaulting a missing demand to the construction value would have turned an unknown
           operator into a verified match, while `demand: source` archives from do
           exist and were written by the CYLINDRICAL operator.
        The alpha key may be defaulted (relaxation did not exist in either tree before, so its archive necessarily ran 1.0) -- but only with a warning when the
        restart asks for something else.
        """
        import logging
        import os
        import tempfile

        s = _solver(demand="source")
        s.set_pyro_projection(True, demand="source", mobility=False)
        s.drho.fill(1.0e-4)
        s.step()
        ckpt_dir = os.path.join(tempfile.gettempdir(), "ax_proj_no_demand_key")
        os.makedirs(ckpt_dir, exist_ok=True)
        path = s.export_checkpoint(ckpt_dir)
        with np.load(path) as ck:
            files = {k: ck[k] for k in ck.files}
        assert "pyro_projection_demand" in files and "pyro_projection_alpha" in files
        for _k in ("pyro_projection_demand", "pyro_projection_alpha"):
            files.pop(_k, None)
        stale = os.path.join(ckpt_dir, "stale.npz")
        np.savez(stale, **files)

        log = _solver(demand="source")
        log.set_pyro_projection(True, demand="source", mobility=False)
        with caplog.at_level(logging.WARNING, logger="LBM.LBM_ax._io"):
            log.import_checkpoint(stale, None, logging.getLogger("probe"))
        text = "\n".join(r.getMessage() for r in caplog.records)
        assert "pyroVolumeProjectionDemand" in text, (
            "an archive whose demand is unknown must SAY so; reading it as a match is the "
            "silent-degradation shape A8/A9")
        assert "no pyro_projection_state marker" not in text, (
            "this archive DOES carry the state marker -- the pre-2026-10-09 warning is a "
            "different condition and must not be printed here")

        # alpha: defaulted to the historical 1.0 silently when the restart agrees (the archive
        # necessarily ran 1.0), and warned about when it does not.
        caplog.clear()
        same = _solver(demand="source")
        same.set_pyro_projection(True, demand="source", mobility=False)
        with caplog.at_level(logging.WARNING, logger="LBM.LBM_ax._io"):
            same.import_checkpoint(stale, None, logging.getLogger("probe"))
        assert not [r for r in caplog.records if "Relaxation" in r.getMessage()], (
            "an alpha-1.0 restart of an alpha-1.0 archive is not a mismatch; warning here "
            "would train the reader to ignore it")

        caplog.clear()
        relaxed = _solver(demand="source")
        relaxed.set_pyro_projection(True, demand="source", mobility=False)
        relaxed._pyro_projection_alpha = 0.1
        with caplog.at_level(logging.WARNING, logger="LBM.LBM_ax._io"):
            relaxed.import_checkpoint(stale, None, logging.getLogger("probe"))
        assert [r for r in caplog.records if "Relaxation" in r.getMessage()], (
            "continuing a full-gain archive under a tenth gain changes the operator and must "
            "be said out loud (it is not a raise because 1.0 is derived, not unknown)")


def _substitute(node, binds):
    """Replace Name nodes that are locally bound, bottom-up."""
    import ast

    if isinstance(node, ast.Name) and node.id in binds and isinstance(node.ctx, ast.Load):
        return _substitute(binds[node.id], binds)
    new = {}
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            new[field] = [_substitute(v, binds) if isinstance(v, ast.AST) else v
                          for v in value]
        elif isinstance(value, ast.AST):
            new[field] = _substitute(value, binds)
        else:
            new[field] = value
    out = type(node)()
    for field, value in new.items():
        setattr(out, field, value)
    # fix_missing_locations, not a try/except around copy_location: a silent pass here would
    # hide a real normaliser bug, and ruff's S100/BLE001 finding was the smell of that.
    return ast.fix_missing_locations(out)


class TestTheDragRateIsOneBook:
    """Zero-JIT, AST-only: the beta inside the capacity must be the drag's own beta.

    `pyro_darcy_capacity` is the THIRD place in this module that forms
    `eps * mu_lu * coefDarcy`.  Folding it into a shared func was declined because that
    puts a call into the production collision path -- a statement-sequence change to a fused
    kernel, paid for by every archived leg, for a knob that is OFF by default.  The cheaper
    and stronger guard is to compare the expressions: if the drag rate is ever re-calibrated
    (as it was on when the kinematic caliber landed) and this copy is missed, the
    capacity silently stops meaning what the drag means.  A38 is this failure with the
    polarity reversed -- a second copy that nobody re-derives.
    """

    @staticmethod
    def _function_def(obj):
        """The FunctionDef node for a function object.

        `ti.func` hands back the plain Python function (verified: `type(f).__name__ ==
        'function'`, and it has NO `.body`), so the node has to come from its source.  A
        FunctionDef is returned unchanged so the planted-mutation leg can feed a parsed
        string through the same path.
        """
        import ast
        import inspect

        if isinstance(obj, ast.FunctionDef):
            return obj
        import textwrap

        # `ti.func` hands back the undecorated function, but getsource still reads the FILE
        # and starts at the `@ti.func` line -- which is indented (these are class methods), so
        # a bare ast.parse raises IndentationError.  Dedent, do not strip the decorator: the
        # decorator line is what tells a reader this is a kernel-side func.
        src = textwrap.dedent(inspect.getsource(obj))
        tree = ast.parse(src)
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        assert nodes, "no FunctionDef in this source"
        return nodes[0]

    @classmethod
    def _beta_expr(cls, func):
        """Normalised AST dump of the EFFECTIVE `beta = ...`, with the local single-name
        bindings that precede it substituted in (`nu = self._mu_lu(i, j)` then
        `beta = eps * nu * dc`).

        The assignment lives inside `if ti.static(self.LBM.poro):` in every one of the three
        sites, so the search is recursive and the binding map collects every simple
        `Name = expr` seen before the effective assignment in source order -- otherwise a
        three-step site like `_acceleration` and an inlined site like
        `pyro_darcy_capacity` could never compare equal for a reason that means nothing.

        "Effective" is the LAST `beta = ...` in SOURCE order (ast.walk is breadth-first,
        so the nodes are sorted): a `ti.static` branch may only REASSIGN an existing local,
        so `_acceleration` pre-assigns the SEEPAGE book (`beta = nu * dc`) and then
        reassigns the archived/current book (`beta = eps * nu * dc`) under
        `if ti.static(not self.LBM._porous_momentum_seepage):`.  Under the archived default
        (`_porous_momentum_seepage = False`, `LBM_ax/_core.py`) the last assignment is the
        one the flow feels; taking the first one compared the capacity against a book that
        is compiled out.  If that default ever flips, re-derive this leg (see
        `test_the_last_assignment_is_the_archived_book`).
        """
        import ast

        fn = cls._function_def(func)
        assigns = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
        ]
        assigns.sort(key=lambda n: (n.lineno, n.col_offset))
        beta = [n for n in assigns if n.targets[0].id == "beta"]
        assert beta, "no `beta = ...` assignment found in this function"
        eff = beta[-1]
        binds = {
            n.targets[0].id: n.value
            for n in assigns
            if n.targets[0].id != "beta"
            and (n.lineno, n.col_offset) < (eff.lineno, eff.col_offset)
        }
        node = eff.value
        dump = ast.dump(node)
        for _ in range(4):
            node = _substitute(node, binds)
            new_dump = ast.dump(node)
            if new_dump == dump:
                break
            dump = new_dump
        return dump

    def test_the_last_assignment_is_the_archived_book(self):
        """Why `_beta_expr` takes the LAST assignment: that is the book the flow feels.

        `_acceleration` pre-assigns the SEEPAGE book and reassigns the archived
        (current/superficial) book under `if ti.static(not _porous_momentum_seepage)`.
        The construction default is `False`, so the last assignment is exact.  If the
        default flips, the parity leg must be re-derived for the seepage book instead of
        being kept green against a compiled-out expression (R55: defaults come from code).
        """
        import pathlib
        import re

        core = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM_ax" / "_core.py"
        m = re.search(r"self\._porous_momentum_seepage\s*=\s*(\w+)",
                      core.read_text(encoding="utf-8"))
        assert m, "the porous-momentum book default is gone from LBM_ax/_core.py"
        assert m.group(1) == "False", (
            f"the porous-momentum book default is now {m.group(1)!r}; `_beta_expr` normalises "
            "the LAST `beta = ...` (the archived/current book).  For the seepage book the "
            "effective assignment is the FIRST one, so the parity leg would compare against "
            "a compiled-out expression -- re-derive this leg (and `pyro_darcy_capacity`) "
            "before trusting a green run")

    def test_the_capacity_beta_matches_both_drag_sites(self):
        from LBM.LBM_ax._flow import AxialFlowSolver

        mine = self._beta_expr(AxialFlowSolver.pyro_darcy_capacity)
        compared = []
        for site in ("_acceleration", "_acceleration_at_velocity"):
            theirs = self._beta_expr(getattr(AxialFlowSolver, site))
            assert mine == theirs, (
                f"the Darcy rate in `pyro_darcy_capacity` is not the same expression as in "
                f"`{site}` -- the capacity would then throttle by a drag the flow does not "
                "feel. (If the drag rate was deliberately re-calibrated, update this func "
                "and re-measure the armed legs; do not let the two drift apart.)")
            compared.append(site)
        assert len(compared) == 2, (
            f"the parity leg compared against {compared}; the ax flow layer has two "
            "production beta sites and a one-sided comparison is the A38 shape again")

    def test_the_normaliser_has_teeth(self):
        """A parity check that cannot tell `beta` from `2*beta` would also pass for a
        genuinely wrong capacity, so it is decoration.  Both directions are planted here,
        plus the pre-assign/reassign shape it must normalise to the REASSIGNMENT."""
        import ast

        src = (
            "def f(i, j):\n"
            "    eps = 1.0 - s[i, j]\n"
            "    nu = m(i, j)\n"
            "    beta = eps * nu * dc[i, j]\n"
            "    return beta\n"
        )
        bad = src.replace("beta = eps * nu * dc[i, j]", "beta = eps * nu * dc[i, j] * 2.0")
        good = self._beta_expr(ast.parse(src).body[0])
        assert good != self._beta_expr(ast.parse(bad).body[0]), (
            "the normaliser collapsed a doubled beta onto the right one")
        # and the substituted form must equal the inlined form, or the parity leg is a
        # comparison of two unrelated syntaxes that happen to differ
        inlined = ("def f(i, j):\n"
                   "    eps = 1.0 - s[i, j]\n"
                   "    beta = eps * m(i, j) * dc[i, j]\n"
                   "    return beta\n")
        assert good == self._beta_expr(ast.parse(inlined).body[0]), (
            "substitution did not normalise `nu = m(i, j)` into its use site -- then "
            "`_acceleration` (three-step) and `pyro_darcy_capacity` (inlined) could never "
            "compare equal and the parity leg would be red for a reason that means nothing")
        # The production shape: a seepage-book pre-assignment, then the archived-book
        # reassignment.  The normaliser must resolve to the LAST one...
        split = (
            "def f(i, j):\n"
            "    eps = 1.0 - s[i, j]\n"
            "    beta = m(i, j) * dc[i, j]\n"
            "    if c:\n"
            "        beta = eps * m(i, j) * dc[i, j]\n"
            "    return beta\n"
        )
        assert self._beta_expr(ast.parse(split).body[0]) == self._beta_expr(
            ast.parse(inlined).body[0]), (
            "the pre-assign/reassign pair did not normalise to the reassignment -- the "
            "parity leg would then compare against the compiled-out seepage book")
        # ...and mutating the reassignment must be caught (the leg is not just picking the
        # first assignment and ignoring the one production executes).
        split_bad = split.replace("beta = eps * m(i, j) * dc[i, j]",
                                  "beta = eps * m(i, j) * dc[i, j] * 2.0")
        assert self._beta_expr(ast.parse(split_bad).body[0]) != self._beta_expr(
            ast.parse(inlined).body[0]), (
            "a doubled REASSIGNMENT was not seen -- the normaliser is reading the "
            "pre-assignment, i.e. a book that is compiled out")
        # Mutating the pre-assignment alone must NOT move the normalised expression: that
        # is what "effective" means here, and it is the exact bug this leg fixed.
        split_first = split.replace("beta = m(i, j) * dc[i, j]",
                                    "beta = 7.0 * m(i, j) * dc[i, j]")
        assert self._beta_expr(ast.parse(split_first).body[0]) == self._beta_expr(
            ast.parse(inlined).body[0]), (
            "the normaliser is still reading the FIRST `beta = ...` (the seepage "
            "pre-assignment) -- this is the bug of 2026-11-01: it compared the capacity "
            "against a book compiled out of the archived default")

class TestTheUnderRelaxationReachesBothArms:
    """Zero-JIT, AST-only: BOTH displacement kernels must scale `du` by the relaxation.

    A merge fact, not a style preference.  `pyroVolumeProjectionRelaxation` (alpha) landed on
    the archived Cartesian arm `ab_pyro_projection_apply`; the source demand's arm
    `ab_pyro_projection_apply_cyl` is a SECOND, separately-written apply kernel that this
    branch added, and the merge that brought alpha in put it in the first kernel and left the
    second alone -- so a leg asking for `demand: source` + `alpha: 0.1`, which is exactly the
    combination the production stability result uses, silently ran the FULL
    correction.  Nothing in the behaviour suite sees that: the alpha legs of
    `test_ax_pyro_volume_projection.py` build the residual arm, and this module's own
    dispatch legs count kernel launches rather than read their arithmetic.

    The generic shape to keep in mind: one knob, two implementations of the same role, and a
    gate that only exercises one of them.  Same family as A38 (a second copy nobody re-derives)
    and the "error flag with no reader" family -- here the copy exists and is even launched, it
    just does not read the state the user set.
    """

    #: every kernel whose job is "write du = alpha * grad(phi) into the populations"
    ARMS = ("ab_pyro_projection_apply_cyl", "ab_pyro_projection_apply")

    @staticmethod
    def _function_def(obj):
        import ast
        import inspect
        import textwrap

        if isinstance(obj, ast.FunctionDef):
            return obj
        src = textwrap.dedent(inspect.getsource(obj))
        nodes = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)]
        assert nodes, "no FunctionDef in this source"
        return nodes[0]

    @classmethod
    def _reads_the_relaxation(cls, func):
        """Return (bound: bool, applied_to_every_component: bool).

        `bound` -- somewhere in the kernel `_alpha = self.LBM._pyro_projection_alpha`.
        `applied` -- the `du = ti.Vector([...])` carries `_alpha` in EVERY component other
        than an exact zero.  Reading the name once is not enough: `du = ti.Vector([du_r,
        _alpha * du_z, 0.0])` would relax the radial arm only, which is the same bug wearing
        a different hat.
        """
        import ast

        fn = cls._function_def(func)
        bound = False
        du_node = None
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            t = node.targets[0]
            if not isinstance(t, ast.Name):
                continue
            if t.id == "_alpha":
                if "_pyro_projection_alpha" in ast.dump(node.value):
                    bound = True
            elif t.id == "du":
                du_node = node.value
        assert du_node is not None, "no `du = ...` assignment found in this kernel"
        called = (isinstance(du_node, ast.Call) and du_node.args
                  and isinstance(du_node.args[0], ast.List))
        assert called, "du is not built by ti.Vector([...]) -- this gate's reading is stale"
        applied = True
        for elt in du_node.args[0].elts:
            is_zero_literal = isinstance(elt, ast.Constant) and elt.value == 0.0
            if is_zero_literal:
                continue
            if not any(isinstance(n, ast.Name) and n.id == "_alpha"
                       for n in ast.walk(elt)):
                applied = False
        return bound, applied

    def test_both_arms_scale_the_displacement(self):
        from LBM.LBM_ax._flow import AxialFlowSolver

        checked = []
        for name in self.ARMS:
            kernel = getattr(AxialFlowSolver, name, None)
            assert kernel is not None, f"the ax flow layer lost an apply kernel: {name}"
            bound, applied = self._reads_the_relaxation(kernel)
            assert bound and applied, (
                f"`{name}` does not apply `pyroVolumeProjectionRelaxation` to du"
                + ("" if bound else " (it never even reads `_pyro_projection_alpha`)")
                + " -- a leg on that arm would run the full correction no matter what the "
                "config asked for.  Add the `_alpha` multiply (default 1.0 is exactly "
                "inert in f32); do not widen this leg's exemption list.")
            checked.append(name)
        assert len(checked) == 2, (
            "the gate is supposed to cover both apply arms; a one-sided list is the blind "
            f"spot this class was written for (checked {checked})")

    def test_the_gate_has_teeth(self):
        """Planted: an unthrottled component and a missing binding must both be refused.

        Without this the leg could be green because `_reads_the_relaxation` silently returns
        True for a shape it does not understand.
        """
        import ast

        good = (
            "def k():\n"
            "    a = 1.0\n"
            "    du = V.Vector([_alpha * du_r, _alpha * du_z, 0.0])\n"
            "    _alpha = s.LBM._pyro_projection_alpha\n")
        half = good.replace("[_alpha * du_r, _alpha * du_z, 0.0]",
                            "[du_r, _alpha * du_z, 0.0]")
        unbound = good.replace("_alpha = s.LBM._pyro_projection_alpha",
                               "_alpha = s.LBM._something_else")
        assert self._reads_the_relaxation(ast.parse(good).body[0]) == (True, True)
        assert self._reads_the_relaxation(ast.parse(half).body[0]) == (True, False), (
            "a radially-unrelaxed du slipped through")
        assert self._reads_the_relaxation(ast.parse(unbound).body[0]) == (False, True), (
            "a binding to a different field passed as the relaxation")

class TestTheLoaderKeysReachTheSetter:
    """`basic.pyroVolumeProjection*` must reach `set_pyro_projection` with the right kwargs.

    Zero Taichi: the REAL `load_axis_closures` runs against a recording stub.  This closes the
    half of the contract the solver-side legs cannot see -- a key that is read from the wrong
    place, defaulted wrongly, or simply not passed is invisible to every leg above, and it is
    exactly the A40 shape (a key registered in `_BASIC_KEYS` that nothing consumes, or consumed
    from a name the YAML does not use).
    """

    class _Stub:
        """Only what `load_axis_closures` actually touches, recorded rather than emulated."""

        def __init__(self):
            from LBM.util.flag import FLUID_STATE_EQUATION, STREAMING_MODEL

            self.streaming_model = STREAMING_MODEL.AB
            self.eos = FLUID_STATE_EQUATION.COMPRESSIBLE
            self.strict_flow = True
            self._pyro_mass_enthalpy = True
            self._drag_seed_compensation = True
            self._wall_mass_projection = True
            self._drag_exact_expint = False
            self.calls = []

        def set_pyro_projection(self, enabled=True, **kw):
            # the loader calls it positionally (`set_pyro_projection(True, ...)`), so the stub
            # must take that first argument or the leg tests Python's arity instead of the wiring
            self.calls.append(("set_pyro_projection", dict(kw, enabled=enabled)))

        def set_drag_seed_compensation(self, enabled=True):
            self.calls.append(("set_drag_seed_compensation", {"enabled": enabled}))

        def set_wall_mass_projection(self, enabled=True):
            self.calls.append(("set_wall_mass_projection", {"enabled": enabled}))

        def set_pyro_mass_source(self, enabled=True):
            self.calls.append(("set_pyro_mass_source", {"enabled": enabled}))

        def set_pyro_mass_enthalpy(self, enabled=True):
            self.calls.append(("set_pyro_mass_enthalpy", {"enabled": enabled}))

        def set_drag_exact_integrator(self, enabled=True):
            self.calls.append(("set_drag_exact_integrator", {"enabled": enabled}))

    @staticmethod
    def _load(basic: dict):
        import logging

        from LBM.config._config_loader import load_axis_closures

        lb = TestTheLoaderKeysReachTheSetter._Stub()
        logger = logging.getLogger("test_loader_keys")
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False
        load_axis_closures({"basic": basic}, lb, logger)
        proj = [kw for name, kw in lb.calls if name == "set_pyro_projection"]
        return lb, proj

    def test_unset_keys_leave_the_projection_off(self):
        """The archived default: nothing armed, so no leg moves because this file exists."""
        _, proj = self._load({})
        assert proj == [], f"an unset basic block armed the projection: {proj}"

    def test_all_four_kinds_travel(self):
        _lb, proj = self._load({
            "pyroVolumeProjection": True,
            "pyroVolumeProjectionDemand": "source",
            "pyroVolumeExpansion": True,
            "pyroVolumeProjectionMobility": True,
            "pyroVolumeProjectionIters": 400,
        })
        assert len(proj) == 1, proj
        kw = proj[0]
        assert kw["demand"] == "source", kw
        assert kw["expansion"] is True, kw
        assert kw["mobility"] is True, kw
        assert kw["iters"] == 400, kw
        assert kw["enabled"] is True or "enabled" not in kw, kw

    def test_a_bad_demand_string_reaches_the_setter_unchanged(self):
        """The loader must FORWARD the value, not sanitize it.

        A loader that fell back to `residual` on an unrecognized string would turn a typo into
        the archived caliber with no complaint -- this repo's founding failure mode (A8/A9).
        The refusal itself is the SETTER's contract (see
        `TestDefaultsAreTheArchivedForm` / the `demand must be ...` leg above), and it is not
        restated here: a second copy of a rule is what A38 is about.  This leg only proves the
        string survives the trip, so the setter's shout is reachable from YAML.
        """
        _, proj = self._load({"pyroVolumeProjection": True,
                              "pyroVolumeProjectionDemand": "sourc"})
        assert proj and proj[0]["demand"] == "sourc", (
            f"the loader did not pass the declared demand through: {proj}")

    def test_mobility_is_forwarded_so_the_pairing_refusal_is_reachable_from_yaml(self):
        """Same reasoning: `mobility` with the archived `residual` demand must arrive as a real
        pairing for the setter to reject.  If the loader dropped the kwarg, every setter-side
        leg would stay green while no config could ever arm the throttle."""
        _, proj = self._load({"pyroVolumeProjection": True,
                              "pyroVolumeProjectionMobility": True})
        assert proj and proj[0]["mobility"] is True, (
            f"`pyroVolumeProjectionMobility` never reached the setter: {proj}")

    def test_an_orphan_expansion_key_raises_instead_of_silently_ignored(self):
        """A9 seal (ideal-gas ledger §3.3, fixed): `pyroVolumeExpansion`
        written while the projection main switch is absent used to be consumed by
        NOTHING -- the loader only reaches it inside `if pyro_proj:` -- so a case
        asking for thermal expansion ran without it and every finite-value check
        stayed green.  The key must now refuse loudly, naming the pairing.

        The teeth: the accept twin (`projection: true` + expansion) is
        `test_all_four_kinds_travel` above; flip the raise in
        `_config_loader.py` back to a silent `basic.get(...)` and this leg dies
        while nothing else in the suite moves."""
        with pytest.raises(ValueError, match="pyroVolumeExpansion"):
            self._load({"pyroVolumeExpansion": True})

        with pytest.raises(ValueError, match="pyroVolumeProjectionMobility"):
            self._load({"pyroVolumeProjectionMobility": True})

        # an explicitly false main switch is the same orphan shape
        with pytest.raises(ValueError, match="pyroVolumeExpansion"):
            self._load({"pyroVolumeProjection": False, "pyroVolumeExpansion": True})

    def test_explicit_false_subkeys_stay_accepted(self):
        """The repo pins whole key families OFF for documentation (R58 lineage:
        a leg must state its value rather than inherit).  `false` arms nothing,
        so it is not an orphan and must keep loading -- this is the accept twin
        that keeps the seal from swallowing the corpus."""
        _, proj = self._load({"pyroVolumeExpansion": False,
                              "pyroVolumeProjectionMobility": False})
        assert proj == [], "an explicit-false subkey must not arm the projection"
