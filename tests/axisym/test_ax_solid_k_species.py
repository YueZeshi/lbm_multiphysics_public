"""Composition-weighted solid conductivity (``thermalPropertiesSolid.solidK``).

porousGasificationFoam solves one energy equation PER solid phase with its own
K (wood 0.341, char1/char 0.156, each multiplied by (1−ε)), so its char shell
insulates the particle interior.  LBM_ax collapses the solid into one k, which
is why the ax radial profile stays ~12 % flatter than OF's through
devolatilisation -- the residual that §13.b of
 traces to the
solid-property compromise rather than to kinetics.

The knob is OFF by default (single-k history bit-identical) and refuses every
combination in which it could not take effect.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("taichi")

from LBM.LBM_ax._io import AxialInput  # noqa: E402
from LBM.util.constant import EPS  # noqa: E402
from LBM.util.flag import CONDUCTIVITY_MODEL, THERMAL_DIFF_MODEL  # noqa: E402


def _obj(**kw):
    ns = SimpleNamespace(TS_diff_model=THERMAL_DIFF_MODEL.DERIVED,
                         TS_cond_model=CONDUCTIVITY_MODEL.CONSTANT,
                         TF_diff_model=THERMAL_DIFF_MODEL.CONSTANT,
                         TS_conductivity=0.20487,
                         TS_k_species_active=False,
                         TS_k_wood=0.0, TS_k_inter=0.0, TS_k_char=0.0)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


K_OF = {"wood": 0.2046, "intermediate": 0.0936, "char": 0.0936}


def test_solid_k_setter_takes_effect_under_derived():
    ns = _obj()
    AxialInput.set_solid_k_species(ns, K_OF)
    assert ns.TS_k_species_active is True
    assert (ns.TS_k_wood, ns.TS_k_inter, ns.TS_k_char) == (0.2046, 0.0936, 0.0936)


@pytest.mark.parametrize(
    "bad,match",
    [
        ([0.2, 0.1, 0.1], "must be a mapping"),
        ({"wood": 0.2}, "missing \\['intermediate', 'char'\\]"),
        ({"wood": 0.2, "intermediate": 0.1, "char": 0.1, "ash": 0.05}, "unknown \\['ash'\\]"),
    ],
)
def test_solid_k_setter_rejects_bad_key_sets(bad, match):
    with pytest.raises(ValueError, match=match):
        AxialInput.set_solid_k_species(_obj(), bad)


def test_solid_k_setter_rejects_dead_knobs():
    """Constant diffusivity bypasses k entirely; polynomial k would be discarded."""
    with pytest.raises(ValueError, match="thermalDiff.type: derived"):
        AxialInput.set_solid_k_species(
            _obj(TS_diff_model=THERMAL_DIFF_MODEL.CONSTANT), K_OF)
    with pytest.raises(ValueError, match="conductivity.type: polynomial"):
        AxialInput.set_solid_k_species(
            _obj(TS_cond_model=CONDUCTIVITY_MODEL.POLYNOMIAL), K_OF)
    # PRANDTL (fluid-side model name reused on TS) likewise never reads k.
    with pytest.raises(ValueError, match="thermalDiff.type: derived"):
        AxialInput.set_solid_k_species(
            _obj(TS_diff_model=THERMAL_DIFF_MODEL.PRANDTL), K_OF)


def test_solid_k_keeps_ts_substep_bound_conservative():
    """d_lu for TS under DERIVED must use the LARGEST phase k, not TS_conductivity.

    Under-estimating it would silently drop the radial-FV substeps that keep the
    explicit closure inside its ``d_lu <= 1/4`` window.
    """
    ns = _obj(dt=1e-3, dx=5e-4, temperature=True, poro_evo=False,
              TS_rosseland_model=False, TS_v_ref=300.0, TS_v_scale=1000.0,
              TS_capacity_model=0, TS_capacity=1800.0,
              TS_cond_poly=None, TS_cm_poly=None)
    ns._min_solid_density = lambda: 630.0
    ns._reference_capacity = lambda tag, T: 1800.0
    ns._reference_conductivity = lambda tag, T: float(getattr(ns, f"{tag}_conductivity"))
    ft = ns.dt / ns.dx**2
    d_single = AxialInput._reference_runtime_dlu(ns)["TS"]
    assert d_single == pytest.approx(0.20487 / (1800.0 * 630.0) * ft, rel=1e-12)
    AxialInput.set_solid_k_species(ns, {"wood": 0.9, "intermediate": 0.1, "char": 0.1})
    d_weighted = AxialInput._reference_runtime_dlu(ns)["TS"]
    assert d_weighted == pytest.approx(0.9 / (1800.0 * 630.0) * ft, rel=1e-12)
    assert d_weighted > d_single


# ── JIT legs ────────────────────────────────────────────────────────────────

def _config(name, *, solid_k=None, frozen=False):
    """Small wood-particle conduction fixture (from test_ax_radiation_uniform).

    ``thermalDiff: derived`` so k is the only diffusivity input; ``solidK``
    optional.  305 K over 0.05 s makes every pyrolysis rate ~1e-15 1/s, so the
    composition stays pure wood and the weighting is analytically predictable.
    ``frozen`` arms §18.b's derivedRhos: initial (requires porosityEvolution).
    """
    solid = {
        "normalize": {"Trange": [300, 1300]},
        "thermalDiff": {"type": "derived"},
        "conductivity": {"type": "constant", "value": 0.20487},
        "capacity": {"type": "constant", "value": 1800},
    }
    if frozen:
        solid["thermalDiff"]["derivedK"] = "solidFraction"
    if solid_k is not None:
        solid["solidK"] = solid_k
    return {
        "basic": {
            "name": name,
            "dimension": 2, "axisym": True, "arch": "cpu",
            "type": "configuration", "collision": "bgk", "streaming": "ab",
        },
        "module": {
            "flow": True, "porous_media": True, "temperature": True,
            "chemistry": True, "radiation": False,
        },
        "spaceControl": {"geometry": [0.008, 0.008], "DX": 5e-4},
        "timeControl": {"startTime": 0, "endTime": 0.05, "DT": 1e-3},
        "flowProperties": {
            "eos": "incompressible",
            "viscosity": {"type": "constant", "value": 1.5e-5},
        },
        "thermalPropertiesFluid": {
            "normalize": {"Trange": [300, 1300]},
            "thermalDiff": {"type": "constant", "value": 1e-4},
            "conductivity": {"type": "constant", "value": 0.044},
            "capacity": {"type": "constant", "value": 1000},
        },
        "thermalPropertiesSolid": solid,
        "chemicalProperties": {
            "type": "input",
            "diffusionForm": "concentration",
            "inertSpecie": "N2",
            "species": {
                "N2": {"type": "fluid", "molemass": 28,
                       "diffusitivity": {"type": "constant", "value": 1e-5}},
                "wood": {"type": "solid", "molemass": 100},
                "intermediate": {"type": "solid", "molemass": 100},
                "char": {"type": "solid", "molemass": 100},
            },
        },
        "geometry": {
            "wood_particle": {
                "type": "sphere", "center": [0, 0.004, 0],
                "radius": 0.003, "volumeFraction": True,
            },
        },
        "initialCondition": {
            "solid": {"particle": {
                "zone": "wood_particle", "type": "poro", "rho": 630,
                "porosity": 0.4, "porousModel": "darcy", "darcy": 2.5e6,
                "exchangeSurface": 1.0e5, "exchangeCoef": 2.0, "emissivity": 0.6,
                **({"porosityEvolution": True} if frozen else {}),
            }},
            "flow": {"rho": 1.0, "velocity": [0, 0, 0]},
            "thermal": {"T": 305, "TF": 305, "TS": 305},
            "chemical": {
                "wood": {"zone": "wood_particle", "value": 630},
                "N2": {"zone": "ALL", "value": 1.0},
            },
        },
        "boundaryCondition": {
            "left": {"flow": {"type": "symmetric"},
                     "thermalFluid": {"type": "zeroGradient"},
                     "thermalSolid": {"type": "zeroGradient"},
                     "chemical": {"type": "zeroGradient"}},
            "right": {"flow": {"type": "wall"},
                      "thermalFluid": {"type": "fixedValue", "value": 688.0},
                      "thermalSolid": {"type": "none"},
                      "chemical": {"type": "zeroGradient"}},
            "down": {"flow": {"type": "wall"},
                     "thermalFluid": {"type": "fixedValue", "value": 688.0},
                     "thermalSolid": {"type": "none"},
                     "chemical": {"type": "zeroGradient"}},
            "up": {"flow": {"type": "wall"},
                   "thermalFluid": {"type": "fixedValue", "value": 688.0},
                   "thermalSolid": {"type": "none"},
                   "chemical": {"type": "zeroGradient"}},
        },
        "outputControl": {
            "vtk": {"interval": 100000, "path": "vtk_reg", "LOD": 1},
            "log": {"interval": 100000, "LOD": 1},
            "snapshot": {"interval": 100000, "path": "snapshot_reg.yaml"},
        },
    }


slow_jit = pytest.mark.slow


def _run(cfg, steps=50):
    import taichi as ti

    from LBM.app import run_case
    ti.init(arch=ti.cpu, offline_cache=True)
    return run_case(cfg, steps=steps, mode="verify")


def _snapshot(lb):
    """Read the fields back NOW: a later ``ti.init`` invalidates the previous
    runtime's field handles (their dtypes stop matching the live ones)."""
    return {"TS": lb.TS_S.to_numpy().copy(), "TF": lb.TF_S.to_numpy().copy()}


@slow_jit
def test_uniform_solidK_matches_single_k_to_weighting_rounding():
    """Arming ``solidK`` with three values equal to ``conductivity`` must leave the
    temperature field indistinguishable from the unarmed leg.

    Not bit-exact by construction: the weighted branch evaluates
    ``Σ k·S_p / ΣS`` in f32, which lands within a couple of ulps of ``k`` rather
    than on it, so the honest invariant is a per-cell k error of <=2 ulp and a
    50-step TS difference far below any physical resolution (<< 1 mK).  A real
    regression (wrong weight, wrong species, k swapped with alpha) breaks both.
    """
    import taichi as ti

    k = 0.20487
    off = _snapshot(_run(_config("ax_solidK_off")))
    lb = _run(_config("ax_solidK_uniform",
                      solid_k={"wood": k, "intermediate": k, "char": k}), steps=50)
    uniform = _snapshot(lb)

    assert abs(np.max(uniform["TS"] - off["TS"]) * lb.TS_v_scale) < 1e-3, (
        "uniform solidK moved TS — the weighted branch is not k-identity")
    assert abs(np.max(uniform["TF"] - off["TF"]) * lb.TF_v_scale) < 1e-3

    @ti.kernel
    def probe(scalar: ti.template(), out: ti.template()):
        for i, j in ti.ndrange(scalar.LBM.nr, scalar.LBM.nz):
            out[i, j] = scalar._effective_solid_k(i, j)

    got = ti.field(float, shape=(lb.nr, lb.nz))
    probe(lb.scalar, got)
    got = got.to_numpy()
    assert np.max(np.abs(got - np.float32(k))) <= 2 * np.spacing(np.float32(k))


@slow_jit
def test_effective_solid_k_is_composition_weighted():
    """``_effective_solid_k`` = Σ k_p·S_p / ΣS over the solid FIX species."""
    import taichi as ti

    lb = _run(_config("ax_solidK_weight", solid_k=K_OF), steps=5)
    scalar = lb.scalar

    @ti.kernel
    def probe(scalar: ti.template(), out: ti.template()):
        for i, j in ti.ndrange(scalar.LBM.nr, scalar.LBM.nz):
            out[i, j] = scalar._effective_solid_k(i, j)

    got = ti.field(float, shape=(lb.nr, lb.nz))
    probe(scalar, got)
    got = got.to_numpy()

    sw = lb.sp_FIX_S[lb._fix_name_idx["wood"]].to_numpy()
    si = lb.sp_FIX_S[lb._fix_name_idx["intermediate"]].to_numpy()
    sc = lb.sp_FIX_S[lb._fix_name_idx["char"]].to_numpy()
    tot = np.maximum(sw, 0.0) + np.maximum(si, 0.0) + np.maximum(sc, 0.0)
    expect = np.where(
        tot > EPS,
        (K_OF["wood"] * np.maximum(sw, 0.0) + K_OF["intermediate"] * np.maximum(si, 0.0)
         + K_OF["char"] * np.maximum(sc, 0.0)) / np.maximum(tot, EPS),
        lb.TS_conductivity,
    )
    # Virgin-wood cells dominate: the weighted value must be live somewhere, and
    # a cell with no solid falls back to the configured single k.
    assert np.any(tot > EPS), "fixture has no solid composition to weight over"
    assert np.allclose(got, expect, rtol=1e-6, atol=1e-9)
    assert np.isclose(got[tot > EPS][0], K_OF["wood"], rtol=1e-4)
    assert np.isclose(got[tot <= EPS][0], 0.20487, rtol=1e-6)


@slow_jit
def test_solidK_enters_the_solid_diffusivity_by_exactly_the_weight_factor():
    """Seeding intermediate mass in a cell must scale its TS diffusivity by the
    composition weight, with nothing else moving.

    Sign-and-magnitude check of the wiring (0.05 s is far shorter than the ~50 s
    a 3 mm shell needs to conduct), so this pins the plumbing rather than the
    benchmark outcome.
    """
    import taichi as ti

    lb = _run(_config("ax_solidK_char", solid_k=K_OF), steps=5)
    cell = (4, 8)

    @ti.kernel
    def alpha(scalar: ti.template(), out: ti.template()):
        for i, j in ti.ndrange(scalar.LBM.nr, scalar.LBM.nz):
            out[i, j] = scalar._solid_diffusivity(305.0, i, j)

    def probe():
        out = ti.field(float, shape=(lb.nr, lb.nz))
        alpha(lb.scalar, out)
        return out.to_numpy()

    before = probe()
    si_f = lb.sp_FIX_S[lb._fix_name_idx["intermediate"]]
    sw_arr = lb.sp_FIX_S[lb._fix_name_idx["wood"]].to_numpy()
    sc_arr = lb.sp_FIX_S[lb._fix_name_idx["char"]].to_numpy()
    si_arr = si_f.to_numpy()
    si_arr[cell] = 200.0
    si_f.from_numpy(si_arr)
    after = probe()

    s_w = max(float(sw_arr[cell]), 0.0)
    expect_k = (K_OF["wood"] * s_w + K_OF["intermediate"] * 200.0) / (s_w + 200.0)
    ratio_expect = expect_k / K_OF["wood"]
    assert s_w > 0.0, "fixture cell carries no wood to weight against"
    assert after[cell] == pytest.approx(before[cell] * ratio_expect, rel=1e-5)
    assert after[cell] < before[cell]
    # A cell with no solid keeps the configured single k untouched.
    empty = np.argwhere(
        np.maximum(sw_arr, 0.0) + np.maximum(si_arr, 0.0) + np.maximum(sc_arr, 0.0) <= EPS
    )[0]
    assert after[tuple(empty)] == pytest.approx(before[tuple(empty)], rel=0, abs=0)


# ── §18.b 结论②: frozen DERIVED-α denominator (derivedRhos: initial) ───────

def test_derived_k_solid_fraction_rejects_constant_diffusivity():
    """A constant diffusivity has no rhos denominator — dead knob, refused."""
    from LBM.util.flag import THERMAL_DIFF_MODEL

    ns = _obj(TS_diff_model=THERMAL_DIFF_MODEL.CONSTANT)
    ns.set_solid_derived_k_solid_fraction = (
        AxialInput.set_solid_derived_k_solid_fraction)
    with pytest.raises(ValueError, match="thermalDiff.type: derived"):
        AxialInput.set_solid_derived_k_solid_fraction(ns, True)


def test_derived_k_solid_fraction_requires_porosity_evolution_at_init():
    """rho_matrix is only populated by porosityEvolution; init_simulation
    must refuse the frozen mode without it (config-load order puts
    initialCondition AFTER thermalProperties, so the check lives at init)."""
    import taichi as ti

    ti.init(arch=ti.cpu, offline_cache=False)
    from LBM.LBM_ax import LBM2DAxialSolver

    s = LBM2DAxialSolver(Lx=8.0, Ly=8.0, nz=8, dx=1.0, dt=1.0, isChemical=True)
    s.TS_derived_k_solid_fraction = True  # simulate the loader key
    with pytest.raises(ValueError, match="porosityEvolution"):
        s.init_simulation()


@slow_jit
def test_derived_k_scaling_uses_frozen_reference_density():
    """The derived diffusivity keeps the t=0 apparent-density denominator."""
    import taichi as ti

    lb = _run(_config("ax_frozen_off"), steps=5)

    @ti.kernel
    def alpha(f: ti.template(), out: ti.template()):
        for i, j in ti.ndrange(f.LBM.nr, f.LBM.nz):
            out[i, j] = f._solid_diffusivity(305.0, i, j)

    out = ti.field(float, shape=(lb.nr, lb.nz))
    alpha(lb.scalar, out)
    cell = (4, 8)
    d_before = float(out.to_numpy()[cell])
    rho0 = float(lb.rhos.to_numpy()[cell])
    assert rho0 > 0, "fixture cell has no solid"
    assert float(lb.rhos_ref.to_numpy()[cell]) == pytest.approx(rho0, rel=1e-6), (
        "rhos_ref must be seeded from the t=0 apparent density")

    rhos_f = lb.rhos
    arr = rhos_f.to_numpy()
    arr[cell] *= 0.2  # burn out 80 % of the skeleton
    rhos_f.from_numpy(arr)
    alpha(lb.scalar, out)
    d_after = float(out.to_numpy()[cell])
    # POLARITY FLIPPED: this leg used to assert `d_after > 4.5*d_before`,
    # i.e. it pinned the defect that alpha follows the burn-out.  With the frozen
    # reference denominator the invariant is the other way round: mass leaving the
    # cell must not move alpha (only k and cp may).
    assert d_after == pytest.approx(d_before, rel=1e-6), (
        f"alpha followed the burn-out instead of the frozen reference density: "
        f"{d_before:.3e} -> {d_after:.3e}")
    del lb, out

    # armed leg (derivedK: solidFraction) is now a no-op by construction; it must
    # still agree with the (now frozen) unarmed leg at t=0 AND after burn-out.
    lb2 = _run(_config("ax_frozen_on", frozen=True), steps=5)
    out2 = ti.field(float, shape=(lb2.nr, lb2.nz))
    alpha(lb2.scalar, out2)
    d2_before = float(out2.to_numpy()[cell])
    assert d2_before == pytest.approx(d_before, rel=2e-3), (
        "armed leg changed t=0 alpha vs unarmed (scaling is unity at t=0)"
    )
    arr2 = lb2.rhos.to_numpy()
    arr2[cell] *= 0.2
    lb2.rhos.from_numpy(arr2)
    sol_f = lb2.solid
    sol = sol_f.to_numpy()
    sol[cell] *= 0.2  # physical burn-out: solid fraction falls with rhos
    sol_f.from_numpy(sol)
    alpha(lb2.scalar, out2)
    d2_after = float(out2.to_numpy()[cell])
    assert d2_after == pytest.approx(d2_before, rel=2e-3), (
        f"solid-fraction scaling did not hold alpha constant: "
        f"{d2_before:.3e} -> {d2_after:.3e}")
