"""Config-path regression for the removed ``basic.flowFormat`` key (R86 flip).

History: ``basic.flowFormat`` once selected the axial flow format and the strict
axisymmetric format was reachable **only** through the Python API
(``set_strict_flow``); the YAML config path always built the legacy volumetric
scheme, so the repo's own acceptance runs could not exercise it.  Wiring the key
up immediately exposed a units bug in the strict family:

* the strict geometrical terms ``1/(6r)`` (macro reconstruction, Guo 2009
  Eq.46) and ``(1/3)/r`` (cylindrical source, Eq.44) are written in **lattice**
  units, but they were fed the physical radius in metres;
* with ``DX = 5e-4`` those terms were 2000x too large, so the coupled pyrolysis
  case went ``rho ~ 1 -> 145 -> inf -> nan`` within one step.

Fix: all strict kernels convert ``r_lu = r / dx`` before applying the
geometrical terms (``_macro_local``, ``_source``, ``_source_from_raw``,
``_source_from_ghat``, ``_mrt_source_moments``).

Later the format zoo was retired: LBM_ax has exactly one flow format (the strict
transformed Guo 2009 family), the setter and the ``flow_format=`` build
parameter are gone, and ``basic.flowFormat`` is a REMOVED key: the loader raises
by name before Taichi starts.  This file keeps the decisive *scale invariance*
gate for that one format — the same lattice problem expressed at two unit
scales (``dx = dt = 1`` vs a non-power-of-two dx, with the physical viscosity
rescaled to keep ``nu_lu`` fixed) must follow the same trajectory — and pins
the removal side: no config value survives, and the factory no longer accepts
the parameter at all.
"""
import numpy as np
import pytest

from LBM.config._case_factory import build_case

_AX_BC = {"left": "symmetric", "right": "wall", "up": "periodic",
          "down": "periodic"}
"""Axis + halfway wall radially, periodic axially — the only axial layout the
(strict) format supports."""


def _ax_case(body_force=None, **kw):
    """Small closed-box axisymmetric case (no VTK output side effects)."""
    if body_force is None:
        body_force = [1e-6, 0.0, 0.0]
    cfg = build_case(
        dim=2, axisym=True, nx=24, ny=12, arch="cpu",
        bc=_AX_BC, body_force=body_force, **kw,
    )
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["log"]["interval"] = 1e9
    return cfg


def test_build_case_axisym_key():
    """The factory marks axisym cases and rejects axisym + dim=3.

    The factory also no longer has a ``flow_format`` parameter: a caller that
    still passes one gets a TypeError (the parameter was deleted together with
    the formats it selected), while the generated config carries no
    ``flowFormat`` key at all.
    """
    cfg = build_case(dim=2, nx=8, ny=8, axisym=True)
    assert cfg["basic"]["axisym"] is True
    assert len(cfg["spaceControl"]["geometry"]) == 2
    assert "flowFormat" not in cfg["basic"], (
        "the factory must not emit the removed key")
    with pytest.raises(ValueError):
        build_case(dim=3, nx=8, ny=8, nz=4, axisym=True)
    with pytest.raises(TypeError, match="flow_format"):
        build_case(dim=2, nx=8, ny=8, axisym=True, flow_format="guo2009")


@pytest.mark.slow
def test_config_path_runs_strict_and_is_bounded():
    """The one format is the config path's format: it runs finite and bounded.

    ``strict_flow`` is derived from the streaming model, so this leg also
    proves the constructor — not a keystroke — decides the format.
    """
    from LBM.app import run_case

    cfg = _ax_case(steps=3)
    lb = run_case(cfg, steps=3)
    assert lb.strict_flow is True
    v = lb.v.to_numpy()
    assert np.all(np.isfinite(v)), "non-finite velocity"
    assert float(lb.get_max_v()) < 1e-3, "runaway velocity"


def test_the_removed_flowformat_key_raises_on_every_axisym_path():
    """Any config that still carries ``basic.flowFormat`` must die by name.

    R86 flip: this leg used to pin value validation ("bogus is invalid") and the
    non-axisym guard ("strict needs axisym") — both layers existed only because
    the key did.  With the key deleted, the value no longer matters and the
    dimension no longer matters: the removal block in ``load_basic_config``
    fires first, names the key, and says how to fix the config.
    """
    import logging

    from LBM.config._config_loader import load_basic_config

    logger = logging.getLogger("test_flow_format_errors")
    logger.addHandler(logging.NullHandler())

    def _assert_removed(cfg):
        with pytest.raises(ValueError) as excinfo:
            load_basic_config(cfg, logger)
        msg = str(excinfo.value)
        assert "basic.flowFormat was removed" in msg, msg
        assert "Delete the basic.flowFormat key from the config." in msg, msg

    # every value — including the only one that used to be legal
    for value in ("strict", "guo2009", "bogus", "plain", "legacy", None, 1):
        cfg = _ax_case(steps=2)
        cfg["basic"]["flowFormat"] = value
        _assert_removed(cfg)

    # and on a non-axisym case too: the raise is about the key, not the solver
    cfg2 = build_case(dim=2, nx=8, ny=8, steps=2)
    cfg2["basic"]["flowFormat"] = "strict"
    _assert_removed(cfg2)

    # accept leg: the same case without the key reaches the solver-construction
    # return; the end-to-end run is pinned by the slow legs above via run_case().
    clean = _ax_case(steps=2)
    assert "flowFormat" not in clean["basic"]
    dim, _arch, _name, basic, _mod, streaming, collision = load_basic_config(
        clean, logger)
    assert dim == 2
    assert "flowFormat" not in basic
    assert streaming is not None and collision is not None


_NU_LU = 0.02
_FORCE_Z = [0.0, 1e-4, 0.0]
# dx values for which r_field = (i+0.5)*dx is bit-exact in f32 (powers of two).
_EXACT_DX = (1.0, 2.0, 2.0 ** -9)
# Every field is read immediately after its own run_case(): run_case() calls
# ti.reset() inside load_basic_config, which invalidates the previous solver.
_PIPE_STEPS = 400


def _centreline(lb):
    """Radial profile of the wall-parallel velocity at the mid-z row."""
    v = np.array(lb.v.to_numpy(), dtype=np.float64)
    return v[:, v.shape[1] // 2, 1]


def _run_pipe(dx):
    from LBM.app import run_case

    lb = run_case(_ax_case(dx=dx, dt=dx, viscosity=_NU_LU * dx,
                           steps=_PIPE_STEPS, body_force=_FORCE_Z,
                           name=f"pipe-dx{dx:g}"), steps=_PIPE_STEPS)
    return _centreline(lb), np.array(lb.rho.to_numpy(), dtype=np.float64)


@pytest.mark.slow
def test_body_force_is_lattice_scaled_exact_dx():
    """The (single) flow format must be invariant to the unit scale of dx.

    ``nu_lu = mu*dt/dx**2`` (set_viscosity) and ``ext_f`` is already a lattice
    acceleration, so with dt = dx, ``mu`` scaled by dx, fixed cell counts and a
    fixed ``ext_f`` the lattice problem is *dimensionless-identical* — the
    trajectories must coincide, not merely agree in trend.

    Two fixture properties make that assertion decidable (the predecessor of
    this test failed both and therefore tested nothing):

    * the drive is AXIAL.  A no-slip wall then turns ``ext_f`` into a real
      Poiseuille flow (U_max ~4e-2 LU here); the old RADIAL drive in a closed
      box only rings acoustically at ~1e-7, i.e. at the f32 response floor, so
      its rel<1e-2 gate was decided by rounding noise.  ``_FORCE_Z[1] = 1e-4``
      sits three decades above that floor;
    * the legs are exactly-representable powers of two.  A missing/extra ``dx``
      factor is systematic and amplitude-independent, so it must reproduce for
      any dx != 1 -- but so does <=1 ulp of float representation error in
      ``r_field``, which the geometrical ``1/r_lu`` terms amplify.  dx = 1, 2,
      2**-9 put r_field exactly on the f32 grid, so what is left here is the
      units bug itself (measured difference: bit-identical, hence the tight
      gate).  The residual at "messy" dx is pinned separately by
      :func:`test_body_force_physical_dx_is_bounded`.
    """
    ref, rho_ref = _run_pipe(1.0)
    assert float(np.abs(ref).max()) > 1e-6, \
        "strict: drive produced no resolvable motion (fixture below the f32 floor?)"
    for dx in _EXACT_DX[1:]:
        prof, rho = _run_pipe(dx)
        rel = float(np.abs(prof - ref).max() / np.abs(ref).max())
        assert rel < 1e-6, (
            f"strict: body-force flow is not lattice-scaled — U_max "
            f"{np.abs(ref).max():.6e} (dx=1) vs {np.abs(prof).max():.6e} "
            f"(dx={dx:g}) -> {rel:.3e} relative profile difference"
        )
        assert np.all(np.isfinite(prof)) and np.all(np.isfinite(rho))
        assert float(np.abs(rho - rho_ref).max()) < 1e-6


@pytest.mark.slow
def test_body_force_physical_dx_is_bounded():
    """A production-like dx = 2e-3 stays on the dx = 1 trajectory.

    Not bit-exact, and cannot be: r_field = (i+0.5)*dx is <=1 ulp off for a
    non-power-of-two dx, and the geometric ``1/r_lu`` terms amplify that
    (measured 1e-5...5e-4 relative -- see
    scripts/experiments/ax_force_lattice_scale_probe.py, whose exact/messy
    control is what separates that band from a units leak).  What this gate
    catches is the gross factor: feeding the metres radius to the geometrical
    terms at DX~1e-3 multiplies them by 1/dx, which before the fix sent rho
    1 -> 145 -> inf -> nan within one step.
    """
    ref, _ = _run_pipe(1.0)
    prof, rho = _run_pipe(2e-3)
    assert np.all(np.isfinite(prof)) and np.all(np.isfinite(rho))
    assert float(np.abs(rho - 1.0).max()) < 0.05
    rel = float(np.abs(prof - ref).max() / np.abs(ref).max())
    assert rel < 5e-2, (
        f"strict: dx=2e-3 diverged from the dx=1 trajectory by {rel:.3%} "
        "(a units factor, not float representation)"
    )
