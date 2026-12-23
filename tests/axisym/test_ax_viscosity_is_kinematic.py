"""ax's viscosity is KINEMATIC; a `/rho` on it is a category error.

WHY
---
``flowProperties.viscosity.value`` is documented (and validated) in **m2/s**,
and ``set_viscosity`` stores ``value*dt/dx**2``.  That factor is the kinematic
conversion and nothing else::

    [m^2/s] * [s] / [m^2] = dimensionless   == nu in units of dx^2/dt

Feed the same number a dynamic viscosity and the product carries kg/m^3 -- a
density, not a viscosity.  So the stored ``visco`` IS ``nu_lu`` and the D2Q9
relaxation is the textbook ``tau = 3*nu_lu + 0.5``.

Until the ax flow kernels formed ``3*visco/rho``: they read a
kinematic viscosity as if it were dynamic and divided by the lattice density.
Two things that needs no dimension argument at all:

* **ax disagreed with itself** -- ``_sync_mrt_shear_rates`` already built
  ``tau_col = 3.0*visco + 0.5`` for the MRT shear rates, so one solver relaxed
  BGK at ``3*nu_lu/rho_L`` and MRT at ``3*nu_lu`` for the same config;
* **ax disagreed with 2D/3D** -- ``LBM2D._flow.tau`` is
  ``3.0*kinetic_viscosity(i) + 0.5`` and LBM3D matches it.

MEASURED EFFECT (production 879 K leg, 120 s / 80 000 steps, DT=1.5e-3, DX=1e-3)
-----------------------------------------------------------------------------
Worst last-sample relative difference over 16 physics channels = **0.112 %**
(``char_center``); every other channel <= 0.10 %, temperatures <= 0.037 %.  That
is small because the lattice density on this leg spans only 0.982 .. 1.049, so
the two conventions nearly coincide -- the fix is justified on dimensional
grounds, not because it was expensive.

THE ONE `/rho` THAT MUST SURVIVE
--------------------------------
``_step_sources.py`` computes the fluid thermal diffusivity ``alpha = nu/Pr``.
There the division is required: alpha is kinematic viscosity over Pr, and Pr
already carries the density.  The gate below asserts that site still has it,
so "no `/rho` anywhere" cannot be satisfied by over-deleting.
"""
import ast
import inspect
import io

import LBM.LBM_ax._flow as ax_flow
import LBM.LBM_ax._slbm as ax_slbm
import LBM.LBM_ax._step_sources as ax_sources
from LBM.LBM_ax import _io as ax_io

# A viscosity may legitimately be divided by an expression that MENTIONS a
# density field.  Matching on the identifier rather than on a literal `/ rho`
# shape is what lets the negative control below see
# `lbm.visco / (ti.max(lbm.rho[i, j], EPS) * lbm.TF_Pr)`.
_DENSITY_TOKEN = "rho"
_VISCOSITY_NAMES = ("_mu_lu", "visco")


def _divided_by_density(tree, viscous):
    """[(lineno, unparsed)] for `viscosity / <something mentioning rho>`."""
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
            continue
        lhs = ast.unparse(node.left)
        if not any(v in lhs for v in viscous):
            continue
        if _DENSITY_TOKEN in ast.unparse(node.right):
            hits.append((node.lineno, ast.unparse(node)))
    return sorted(hits)


def _parse(module):
    with io.open(inspect.getfile(module), encoding="utf-8") as fh:
        return ast.parse(fh.read())


def test_no_ax_flow_or_slbm_kernel_divides_viscosity_by_density():
    """The regression itself: `3.0 * mu_lu(i,j) / rho` must not come back."""
    for module in (ax_flow, ax_slbm):
        hits = _divided_by_density(_parse(module), _VISCOSITY_NAMES)
        assert not hits, (
            f"{module.__name__}: the kinematic viscosity is divided by a "
            f"lattice density again: {hits}. `visco` is nu_lu (m2/s -> "
            f"dx^2/dt), so tau must be 3*nu_lu + 0.5."
        )


def test_the_thermal_diffusivity_site_still_divides_by_density():
    """Negative control: alpha = nu/Pr is a DIFFERENT quantity and needs rho.

    Without this leg the gate could be satisfied by deleting every `/rho` in
    the package, including one that is physically required.
    """
    hits = _divided_by_density(_parse(ax_sources), _VISCOSITY_NAMES)
    assert len(hits) == 1, (
        f"expected exactly one density division of a viscosity in "
        f"_step_sources.py (the fluid thermal diffusivity alpha = nu/Pr), "
        f"found {hits}"
    )
    with io.open(inspect.getfile(ax_sources), encoding="utf-8") as fh:
        src = fh.read()
    assert "TF_Pr" in hits[0][1], (
        f"the surviving density division is {hits[0][1]}, which no longer "
        f"looks like the alpha = nu/Pr site"
    )
    del src


def test_every_tau_site_is_the_three_nu_plus_half_form():
    """Every `tau` built from the solver viscosity must read `3*nu + 0.5`."""
    src = inspect.getsource(ax_slbm)
    assert src.count("tau = 3.0 * lbm.visco + 0.5") == 2, (
        "SLBM must form tau = 3.0*lbm.visco + 0.5 at both of its BGK sites"
    )
    ax_flow_src = inspect.getsource(ax_flow)
    assert "3.0 * self._mu_lu(i, j) /" not in ax_flow_src, (
        "a flow kernel still divides _mu_lu by something"
    )


def test_the_detector_has_teeth():
    """Plant the old form and prove the scanner above actually fires."""
    planted = ast.parse("tau = 3.0 * self._mu_lu(i, j) / rho\n")
    assert _divided_by_density(planted, _VISCOSITY_NAMES), (
        "the detector no longer recognises the historical defect -- the gate "
        "above would be green on the very code it exists to forbid"
    )
    benign = ast.parse("tau = 3.0 * self._mu_lu(i, j)\n")
    assert not _divided_by_density(benign, _VISCOSITY_NAMES)


def test_set_viscosity_docstring_states_the_unit():
    """The convention must be written where the number is stored, not only in
    the accessor -- `set_viscosity` is the first thing a reader opens."""
    doc = inspect.getdoc(ax_io.AxialInput.set_viscosity)
    assert "kinematic" in doc and "3*visco + 0.5" in doc, (
        "set_viscosity must document that visco is the kinematic lattice "
        "viscosity and that tau = 3*visco + 0.5"
    )


def test_the_mrt_shear_rate_sync_agrees_with_the_bgk_kernels():
    """ax must not disagree with itself.

    `_sync_mrt_shear_rates` is the one place that had the no-rho form all
    along; if a future edit puts a `/rho` back into BGK only, the two collide
    models silently use different relaxation times for one config.
    """
    src = inspect.getsource(ax_io.AxialInput._sync_mrt_shear_rates)
    assert "3.0 * visco + 0.5" in src, (
        "the MRT shear-rate sync no longer uses tau = 3*visco + 0.5"
    )
    assert "/ rho" not in src, "a `/rho` crept into the MRT shear-rate sync"
