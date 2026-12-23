"""Regression gates for the ``normalize.Trange`` band guard (§6.4).

**Update:** the clamp this module originally guarded is GONE from
2D and ax.  ``Trange`` is a **linear map**, not a physical limit: the macro
recovery stores the raw zeroth moment of the scalar distribution and lets it
extrapolate outside ``[0, 1]`` in both directions (ax adopted this on; LBM2D followed on).  **LBM3D's clamps are RESTORED**
as of pending the solid-radiation leak fixes
(```` — removing
them NaNs ``park_open_3d_fex`` via a rhos≈0 radiation divisor).  For 2D/ax
a band is therefore *not* a floor/ceiling any more — what survives is this
load-time policy gate, which refuses a declared *input* that normalizes
strictly outside the band.  The load-time guards below are unchanged and
still load-bearing.

Historically three sites let a case pick a band that silently destroyed its
own temperatures:

* ``_case_factory`` defaulted the band to ``[0, 1]`` while writing a 300 K IC
  (every config-driven thermal case ran at 1 K, and the finiteness-only tests
  stayed green);
* ``load_thermal_properties_*`` fell back to ``[0, 1]`` when a ``normalize:``
  section existed without ``Trange``;
* no loader site checked a declared temperature against the band at all.

Now: ``check_Trange`` rejects degenerate/inverted bands (it would divide by
zero or invert the map), the loader requires a usable band when
``module.temperature=true``, ``_check_T_in_band`` rejects a declared
temperature that normalizes **strictly** outside ``[0, 1]``, and
``check_ramp_rate`` rejects the ramp rates the stepper cannot integrate at all
(``val = min(start + rate*t, end)`` bounds an upward ramp only, so a negative
rate walks a thermal face off the band floor, linearly extrapolating the map
outside the declared band -- and a radiation face through zero into a
sign-flipped T^4 driver).

With ``start``/``end`` in band and ``rate >= 0`` the *whole runtime
trajectory* of a ramp is provably in band, which is what the load-time check on
the two endpoints was reaching for.

Every raise leg below is paired with the matching accept leg -- the repo rule
that a "raise 腿必须配 accept 腿" guard, because a guard written as "reject
incomplete, accept broken" looks identical until a real config walks into it.
Bounds are inclusive: 544 declarations over 122 tracked configs sit exactly on
``T_lo`` (ambient at a [300, ...] floor), and the park/studies furnace ramps sit
exactly on ``T_hi`` -- a strict-interior rule would raise on all of them.

Pure Python: no Taichi, no JIT.  Corpus neutrality is measured by
``scripts/experiments/lbm2d3d_trange_clamp_probe.py`` and re-asserted here by
``test_corpus_is_neutral_to_the_band_guard``.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from LBM.app import _check_T_in_band, _load_thermal_bc, _load_thermal_ic
from LBM.common._shared_io import check_ramp_rate, check_Trange
from LBM.config._config_loader import (
    _require_Trange,
    load_radiation_properties,
    load_thermal_properties_fluid,
    load_thermal_properties_solid,
)

BAND = (300.0, 1300.0)  # a normal furnace band


class _Logger:
    """Swallow the loaders' info/warning calls; a raise leg must not die on
    ``None.info`` before it reaches the guard under test."""

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


class _Field:
    """Just enough ``ScalarField`` for the band guard (2D/3D and the ax proxy
    both expose ``v_ref``/``v_scale``, so one stub covers all three formats)."""

    def __init__(self, v_ref, v_scale):
        self.v_ref = v_ref
        self.v_scale = v_scale
        # A per-field sentinel: _load_thermal_ic hands ``TF.S``/``TS.S`` to
        # ``init_field`` and the test keys the recording dict by ``id()`` -- two
        # ``None``s would collide and the second write would mask the first.
        self.S = object()

    def get_normalized_value(self, v_phys):
        return (v_phys - self.v_ref) / self.v_scale


class _Solver:
    """Recording stand-in for the thermal BC/IC calls the loaders make."""

    def __init__(self, TF, TS):
        self.TF = TF
        self.TS = TS
        self.tf_bc = {}
        self.ts_bc = {}
        self.tf_bc_value = {}
        self.ts_bc_value = {}
        self.inited = {}

    def set_TF_BC(self, i, btype):
        self.tf_bc[i] = btype

    def set_TS_BC(self, i, btype):
        self.ts_bc[i] = btype

    def set_TF_BC_value(self, i, value):
        self.tf_bc_value[i] = value

    def set_TS_BC_value(self, i, value):
        self.ts_bc_value[i] = value

    def init_field(self, field, value):
        self.inited[id(field)] = value


def _field(band=BAND):
    """A field carrying ``band`` as ``Trange`` (v_scale is the WIDTH, not the
    upper bound -- the confusion the guard exists to make impossible)."""
    lo, hi = band
    return _Field(lo, hi - lo)


def _solver(band=BAND):
    lo, hi = band
    scale = hi - lo
    return _Solver(_Field(lo, scale), _Field(lo, scale))


def _bc(**thermal):
    lb = _solver()
    ramps = []
    _load_thermal_bc(0, thermal, lb, None, ramps, face="left")
    return lb, ramps


# ═══════════════════════════════════════════════════════════════════
# _check_T_in_band: the predicate itself
# ═══════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("T", [300.0, 305.0, 800.0, 1299.0, 1300.0])
def test_in_band_and_both_bounds_are_accepted(T):
    """Accept leg -- inclusive bounds are what keeps the corpus neutral."""
    assert _check_T_in_band(_field(), T, "x") == pytest.approx(T)


@pytest.mark.parametrize("T", [299.999, 0.0, -300.0, 1300.001, 5000.0])
def test_strictly_out_of_band_raises(T):
    with pytest.raises(ValueError, match="strictly outside"):
        _check_T_in_band(_field(), T, "boundaryCondition.left.thermalFluid.value")


def test_raise_message_names_the_key_and_the_band():
    with pytest.raises(ValueError) as ei:
        _check_T_in_band(_field(), 1500.0, "initialCondition.thermal.TF")
    msg = str(ei.value)
    assert "initialCondition.thermal.TF" in msg
    assert "[300.0, 1300.0]" in msg
    # The message must state WHY the band matters.  Since the
    # linear-map decision (and the port of it to 2D/3D) the kernels do
    # NOT clamp, so the honest reason is band coverage / f32 resolution, not a
    # clamp.  Asserting the literal word "clamp" here pinned the pre-
    # behaviour and went stale the moment ax adopted the linear map; this leg
    # now pins the semantics the message actually implements.
    assert "linear map" in msg
    assert "extrapolate" in msg


def test_numeric_string_is_repaired_not_rejected():
    """YAML 1.1 reads ``1e3``-style scalars without a signed exponent as strings;
    the loader repairs those, so the guard must not turn a repairable scalar
    into a new failure mode."""
    assert _check_T_in_band(_field(), "800", "x") == 800.0


def test_non_numeric_raises_a_named_error():
    with pytest.raises(ValueError, match="not a number"):
        _check_T_in_band(_field(), "hot", "boundaryCondition.left.thermalFluid.value")


# ═══════════════════════════════════════════════════════════════════
# BC legs: fixedValue + ramp (start and end)
# ═══════════════════════════════════════════════════════════════════


def test_fixed_value_in_band_stamps_the_value():
    lb, ramps = _bc(thermalFluid={"type": "fixedValue", "value": 300.0})
    assert lb.tf_bc_value[0] == 300.0
    assert ramps == []


def test_fixed_value_out_of_band_raises():
    with pytest.raises(ValueError, match="strictly outside"):
        _bc(thermalFluid={"type": "fixedValue", "value": 1500.0})


def test_fixed_value_missing_its_key_still_works_for_a_zero_inclusive_band():
    """Accept leg for the loader's ``value`` default of 0.0: ``[0, 2000]`` (the
    factory/template band) contains 0, so the historical no-``value`` config
    keeps loading."""
    lb = _solver(band=(0.0, 2000.0))
    _load_thermal_bc(0, {"thermalFluid": {"type": "fixedValue"}}, lb, None, [], face="left")
    assert lb.tf_bc_value[0] == 0.0


def test_fixed_value_implicit_zero_raises_when_the_band_excludes_it():
    """The default ``value: 0.0`` against a furnace band means 0 K, i.e. a
    normalized −0.3: since the clamp removal the field would RUN at 0 K by
    linear extrapolation.  This is the single most common way to sit outside
    the band by accident."""
    with pytest.raises(ValueError, match="strictly outside"):
        _bc(thermalFluid={"type": "fixedValue"})


def test_ramp_start_and_end_are_both_checked_and_recorded():
    lb, ramps = _bc(
        thermalFluid={"type": "ramp", "start": 300.0, "rate": 2.0, "end": 1300.0}
    )
    assert ramps == [("TF", 0, 300.0, 2.0, 1300.0)]
    assert lb.tf_bc_value[0] == 300.0
    # the shipped defaults (start 300, end 2000) sit inside a [0, 2000] band
    lb2 = _solver(band=(0.0, 2000.0))
    ramps2 = []
    _load_thermal_bc(
        0, {"thermalFluid": {"type": "ramp", "rate": 1.0}}, lb2, None, ramps2, face="left"
    )
    assert ramps2 == [("TF", 0, 300.0, 1.0, 2000.0)]


def test_ramp_end_out_of_band_raises():
    """``start`` is stamped at load time but ``end`` is where the ramp
    plateaus -- outside the band, silently, if the band does not reach it.

    Ordering matters: all three declared values are checked **before** the BC
    is stamped, so a rejected ``end`` leaves no half-applied boundary behind
    (same contract as the rate guard's test below).
    """
    lb = _solver()
    ramps = []
    with pytest.raises(ValueError, match="thermalFluid.end"):
        _load_thermal_bc(
            0,
            {"thermalFluid": {"type": "ramp", "start": 300.0, "rate": 2.0,
                              "end": 1301.0}},
            lb,
            None,
            ramps,
            face="left",
        )
    assert lb.tf_bc == {} and lb.tf_bc_value == {} and ramps == []


# ═══════════════════════════════════════════════════════════════════
# Ramp rate: what the stepper can integrate at all
# ═══════════════════════════════════════════════════════════════════


def test_non_negative_ramp_rate_is_accepted():
    """Accept legs.  ``rate: 0`` is a flat ramp (the stepper holds ``start``)
    and a positive rate is what every shipped config declares; the K/min
    conversion must still apply *after* validation."""
    lb, ramps = _bc(
        thermalFluid={"type": "ramp", "start": 300.0, "rate": 0.0, "end": 1300.0}
    )
    assert ramps == [("TF", 0, 300.0, 0.0, 1300.0)]
    lb2, ramps2 = _bc(
        thermalSolid={
            "type": "ramp",
            "start": 300.0,
            "rate": 60.0,
            "unit": "K/min",
            "end": 1300.0,
        }
    )
    assert ramps2 == [("TS", 0, 300.0, 1.0, 1300.0)]


@pytest.mark.parametrize("rate", [-5.0, "-2", "-0.5"])
def test_negative_ramp_rate_raises(rate):
    """``val = min(start + rate*t, end)`` bounds an *upward* ramp only: with a
    negative rate the face descends past ``end`` forever, and on a thermal
    ramp it leaves the Trange floor and keeps descending, linearly
    extrapolating the normalization map."""
    for fld in ("thermalFluid", "thermalSolid"):
        with pytest.raises(ValueError, match=f"{fld}.rate"):
            _bc(**{fld: {"type": "ramp", "start": 300.0, "rate": rate, "end": 1300.0}})


def test_negative_rate_raises_before_the_bc_is_stamped():
    """Rejection must precede the BC mutation, so a rejected config leaves no
    half-applied boundary behind."""
    lb = _solver()
    ramps = []
    with pytest.raises(ValueError, match="thermalFluid.rate"):
        _load_thermal_bc(
            0,
            {"thermalFluid": {"type": "ramp", "start": 300.0, "rate": -1.0, "end": 1300.0}},
            lb,
            None,
            ramps,
            face="left",
        )
    assert lb.tf_bc == {} and lb.tf_bc_value == {} and ramps == []


def test_nan_ramp_rate_raises():
    """``not rate >= 0.0`` catches NaN, which ``rate < 0`` would wave through
    into an NaN-valued boundary."""
    with pytest.raises(ValueError, match="thermalFluid.rate"):
        _bc(thermalFluid={"type": "ramp", "start": 300.0, "rate": float("nan"), "end": 1300.0})


def test_check_ramp_rate_returns_a_float_and_names_the_key():
    assert check_ramp_rate("10") == 10.0
    with pytest.raises(ValueError, match="x.rate = -1"):
        check_ramp_rate(-1.0, "x.rate")


class _RadiationRecorder:
    def __init__(self):
        self.radiation = None

    def set_radiation(self, model, param):
        self.radiation = (model, param)


def test_radiation_ramp_rate_shares_the_rule():
    """The Tambient ramp runs through the same stepper (``min(val, end)``).
    Tambient is stored raw physical (``TS.Tambient[None] = val``), so the band
    guard does not apply to it -- but a negative rate would still drive it
    through zero and flip the sign of the radiative T^4 driver."""
    cfg = {"radiationProperties": {"type": "ramp", "start": 300.0, "rate": -3.0, "end": 800.0}}
    with pytest.raises(ValueError, match="radiationProperties.rate"):
        load_radiation_properties(cfg, _RadiationRecorder(), True, _Logger(), ramps=[])
    # accept leg: positive rate loads and registers the ramp
    ramps = []
    rec = _RadiationRecorder()
    load_radiation_properties(
        {"radiationProperties": {"type": "ramp", "start": 300.0, "rate": 3.0, "end": 800.0}},
        rec,
        True,
        _Logger(),
        ramps=ramps,
    )
    assert ramps == [("Tambient", None, 300.0, 3.0, 800.0)]
    assert rec.radiation[1] == 300.0


def test_solid_leg_is_checked_against_the_solid_band():
    """TF/TS have independent bands, so a value legal for one can be illegal
    for the other; the guard must key on the right one."""
    lo, hi = BAND
    lb = _Solver(_Field(lo, hi - lo), _Field(0.0, 100.0))  # TS band [0, 100]
    _load_thermal_bc(
        1,
        {
            "thermalFluid": {"type": "fixedValue", "value": 800.0},
            "thermalSolid": {"type": "fixedValue", "value": 50.0},
        },
        lb,
        None,
        [],
        face="right",
    )
    assert lb.tf_bc_value[1] == 800.0
    assert lb.ts_bc_value[1] == 50.0
    with pytest.raises(ValueError, match="thermalSolid.value"):
        _load_thermal_bc(
            1,
            {"thermalSolid": {"type": "fixedValue", "value": 800.0}},
            lb,
            None,
            [],
            face="right",
        )


def test_non_temperature_bc_types_are_untouched():
    """Accept leg: zeroGradient/periodic/none declare no temperature, so the
    guard must not require one."""
    lb, ramps = _bc(
        thermalFluid={"type": "zeroGradient"},
        thermalSolid={"type": "periodic"},
    )
    assert lb.tf_bc_value == {} and lb.ts_bc_value == {} and ramps == []


# ═══════════════════════════════════════════════════════════════════
# IC legs
# ═══════════════════════════════════════════════════════════════════


def _ic(thermal, band=BAND):
    lb = _solver(band=band)
    _load_thermal_ic({"thermal": thermal}, lb, _NullLogger())
    return lb


class _NullLogger:
    def warning(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass


def test_uniform_ic_T_is_checked_against_both_bands():
    lb = _ic({"T": 300.0})
    assert lb.inited[id(lb.TF.S)] == pytest.approx(0.0)
    assert lb.inited[id(lb.TS.S)] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="initialCondition.thermal.T"):
        _ic({"T": 1500.0})


def test_two_phase_ic_accept_leg():
    """``{TF, TS}`` with no ``T`` is a legitimate two-phase Dirichlet (the ax
    conservation fixture uses it) -- must load, and each phase must be judged
    against its own band."""
    lb = _ic({"TF": 800.0, "TS": 300.0})
    assert lb.inited[id(lb.TF.S)] == pytest.approx(0.5)
    assert lb.inited[id(lb.TS.S)] == pytest.approx(0.0)


def test_two_phase_ic_rejects_the_phase_that_is_outside():
    with pytest.raises(ValueError, match="initialCondition.thermal.TS"):
        _ic({"TF": 800.0, "TS": 200.0})


def test_pre_existing_ic_shape_guards_still_fire():
    """The band guard is added *after* the completeness guards; make sure it did
    not become the first thing to raise on an incomplete section."""
    with pytest.raises(ValueError, match="has TS but neither T nor TF"):
        _ic({"TS": 500.0})
    with pytest.raises(ValueError, match="needs a temperature"):
        _ic({})


# ═══════════════════════════════════════════════════════════════════
# check_Trange: degenerate bands are a divide-by-zero, not a typo
# ═══════════════════════════════════════════════════════════════════


def test_check_Trange_returns_ref_and_scale():
    assert check_Trange([300, 1300]) == (300.0, 1000.0)
    assert check_Trange((0.0, 2000.0), "thermalPropertiesFluid.normalize.Trange") == (
        0.0,
        2000.0,
    )


@pytest.mark.parametrize(
    "bad, why",
    [
        ([500, 500], "strictly increasing"),
        ([1300, 300], "strictly increasing"),
        ([300], r"must be \[T_lower, T_upper\]"),
        (None, r"must be \[T_lower, T_upper\]"),
        ("300,1300", r"must be \[T_lower, T_upper\]"),
        ([300, "hot"], "must hold two numbers"),
    ],
)
def test_check_Trange_rejects(bad, why):
    with pytest.raises(ValueError, match=why):
        check_Trange(bad)


def test_setters_route_through_check_Trange():
    """The validator lives in the setters, so a direct API call
    (``lb.set_fluid_Trange([500, 500])``) is as loud as the config path."""
    from LBM.common._shared_io import SharedIOMixin

    class _Holder(SharedIOMixin):
        def __init__(self):
            self.TF = SimpleNamespace(v_ref=None, v_scale=None)

    h = _Holder()
    h.set_fluid_Trange([300, 1300])  # accept leg
    assert (h.TF.v_ref, h.TF.v_scale) == (300.0, 1000.0)
    with pytest.raises(ValueError, match="thermalPropertiesFluid.normalize.Trange"):
        h.set_fluid_Trange([1300, 300])


# ═══════════════════════════════════════════════════════════════════
# Loader: a thermal run must declare a usable band
# ═══════════════════════════════════════════════════════════════════


class _Recorder:
    def __init__(self):
        self.trange = None

    def set_TF_delay(self, value):
        pass

    def set_TS_delay(self, value):
        pass

    def set_fluid_Trange(self, Trange):
        self.trange = ("TF", Trange)

    def set_solid_Trange(self, Trange):
        self.trange = ("TS", Trange)


@pytest.mark.parametrize("isThermal", [True, False])
def test_normalize_without_Trange_raises(isThermal):
    """Accept leg included: the raise is not conditional on ``isThermal``, so a
    non-thermal run cannot smuggle the same typo past the gate either."""
    cfg = {"thermalPropertiesFluid": {"normalize": {}},
           "thermalPropertiesSolid": {"normalize": {}}}
    for loader in (load_thermal_properties_fluid, load_thermal_properties_solid):
        with pytest.raises(ValueError, match="has no Trange"):
            loader(cfg, _Recorder(), isThermal, None)


def test_thermal_without_normalize_raises_and_with_it_is_accepted():
    sect = {"thermalPropertiesFluid": {}, "thermalPropertiesSolid": {}}
    for key, loader in (
        ("thermalPropertiesFluid", load_thermal_properties_fluid),
        ("thermalPropertiesSolid", load_thermal_properties_solid),
    ):
        with pytest.raises(ValueError, match=f"{key}.normalize.Trange is required"):
            loader(sect, _Recorder(), True, None)
        # accept legs
        rec = _Recorder()
        loader({key: {**sect[key], "normalize": {"Trange": [300, 1300]}}}, rec, True, None)
        assert rec.trange[1] == [300, 1300]
        loader(sect, rec, False, None)  # no band required when temperature is off


def test_require_Trange_passes_the_band_through():
    assert _require_Trange({"Trange": [300, 1300]}, "thermalPropertiesFluid") == [
        300,
        1300,
    ]


# ═══════════════════════════════════════════════════════════════════
# The factory default must bracket the IC the factory writes
# ═══════════════════════════════════════════════════════════════════


def test_factory_band_brackets_its_own_ic():
    """The bug this whole task started from: ``Trange: [0, 1]`` next to a 300 K
    IC, i.e. every config-driven thermal case ran pinned at 1 K."""
    from LBM.config._case_factory import build_case

    cfg = build_case(dim=2, nx=30, ny=15, name="t", temperature=True)
    ic = cfg["initialCondition"]["thermal"]
    for key in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
        lo, hi = cfg[key]["normalize"]["Trange"]
        assert hi > lo
        for name in ("T", "TF", "TS"):
            v = ic.get(name)
            if v is None:
                continue
            assert lo <= v <= hi, f"{key} band [{lo}, {hi}] excludes IC.{name}={v}"


# ═══════════════════════════════════════════════════════════════════
# Corpus neutrality (measured, not assumed)
# ═══════════════════════════════════════════════════════════════════


def _tracked_thermal_configs():
    import yaml

    paths = subprocess.check_output(
        ["git", "ls-files", "configs/*.yaml", "studies/**/*.yaml"], text=True
    ).split()
    out = []
    for path in sorted(set(paths)):
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
        except Exception:
            continue
        if isinstance(cfg, dict) and (cfg.get("module") or {}).get("temperature"):
            out.append((path, cfg))
    return out


def _band_of(cfg, section):
    tr = ((cfg.get(section) or {}).get("normalize") or {}).get("Trange")
    if not isinstance(tr, (list, tuple)) or len(tr) < 2:
        return None
    return (float(tr[0]), float(tr[1]))


def test_corpus_is_neutral_to_the_band_guard():
    """No tracked thermal config may start raising -- the guard's job is to
    catch *future* typos and the factory default, not to rewrite 163 archived
    numbers.  A red leg here means a shipped config declares a temperature the
    kernels would rectify, which is a finding in its own right (report §6.4)."""
    configs = _tracked_thermal_configs()
    assert len(configs) > 100, "corpus walk itself broke -- investigate, do not xfail"
    checked = 0
    for path, cfg in configs:
        bands = {
            "TF": _band_of(cfg, "thermalPropertiesFluid"),
            "TS": _band_of(cfg, "thermalPropertiesSolid"),
        }
        for key, band in bands.items():
            assert band is not None, f"{path}: thermalProperties{key} has no usable Trange"
            assert band[1] > band[0], f"{path}: degenerate Trange {band}"
        ic = (cfg.get("initialCondition") or {}).get("thermal") or {}
        declared = [(f"initialCondition.thermal.{k}", ic[k], ["TF", "TS"] if k == "T" else [k])
                    for k in ("T", "TF", "TS")
                    if isinstance(ic.get(k), (int, float, str))
                    and _is_num(ic.get(k))]
        for face, spec in (cfg.get("boundaryCondition") or {}).items():
            if not isinstance(spec, dict):
                continue
            for fld, bk in (("thermalFluid", "TF"), ("thermalSolid", "TS")):
                bb = spec.get(fld)
                if not isinstance(bb, dict):
                    continue
                for key in ("value", "start", "end"):
                    v = bb.get(key)
                    if _is_num(v):
                        declared.append((f"boundaryCondition.{face}.{fld}.{key}", v, [bk]))
        for name, v, keys in declared:
            for bk in keys:
                lo, hi = bands[bk]
                checked += 1
                assert 0.0 <= (float(v) - lo) / (hi - lo) <= 1.0, (
                    f"{path}: {name} = {v} lies outside Trange [{lo}, {hi}] of "
                    f"thermalProperties{bk} -- the run would extrapolate there"
                )
    assert checked > 1000, f"only {checked} declarations walked; the sweep is too shallow"


def _is_num(v):
    try:
        float(v)
    except (TypeError, ValueError):
        return False
    return True


def test_corpus_ramp_rates_are_integrable():
    """Neutrality for the rate guard, swept over **all** tracked yaml (a
    radiation-only config has no ``module.temperature`` and would escape the
    thermal sweep above).  Pins the census reading: 15 ramp blocks, every one
    of them ``rate: 10``, so rejecting negative rates rewrites no archived
    number.  ``found > 0`` is the liveness check -- a sweep that walks nothing
    would otherwise report neutrality forever."""
    import yaml

    paths = subprocess.check_output(
        ["git", "ls-files", "configs/*.yaml", "studies/**/*.yaml"], text=True
    ).split()
    found = 0
    for path in sorted(set(paths)):
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        spots = []
        for face, spec in (cfg.get("boundaryCondition") or {}).items():
            if not isinstance(spec, dict):
                continue
            for fld in ("thermalFluid", "thermalSolid"):
                bb = spec.get(fld)
                if isinstance(bb, dict) and bb.get("type") == "ramp":
                    spots.append((f"boundaryCondition.{face}.{fld}", bb))
        rad = cfg.get("radiationProperties")
        if isinstance(rad, dict) and rad.get("type") == "ramp":
            spots.append(("radiationProperties", rad))
        for where, block in spots:
            rate = block.get("rate", 1.0)  # the loader's own default
            found += 1
            assert _is_num(rate), f"{path}: {where}.rate = {rate!r} is not a number"
            assert float(rate) >= 0.0, (
                f"{path}: {where}.rate = {rate} -- the stepper's min(val, end) "
                "cannot integrate a descending ramp; this config would now raise"
            )
    assert found >= 15, f"only {found} ramp blocks walked; the sweep is too shallow"
