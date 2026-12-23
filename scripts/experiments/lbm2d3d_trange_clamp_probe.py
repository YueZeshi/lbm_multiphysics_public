"""Is the declared ``normalize.Trange`` a *normalization* band or a hard
temperature ceiling?  This probe measures that it is BOTH, then censuses how
much of the corpus is exposed.

Why this exists
---------------
The 2D/3D macro recovery writes the normalized temperature through a
clamping pair (`src/LBM/LBM2D/_step_sources.py`, `src/LBM/LBM3D/_evolution.py`):

    S = ti.min(ti.max(0.0, sum(g)), 1.0)

The clamp is applied to the **normalized** quantity, so the two numbers a case
declares under ``thermalProperties*.normalize.Trange = [T_lo, T_hi]`` are not
only the affine map between lattice and physical temperature -- ``S = 1.0``
*is* ``T_hi`` and ``S = 0.0`` *is* ``T_lo``, and anything outside is rectified
silently, every step, in both directions.  ax exhibits the same mechanism and
its reports already name it ("TF 轴行撞 1300 K 顶", "2000 K 钳制").

The trap is that the *default* band is ``[0, 1]`` in two places that matter:

* ``_case_factory._default_thermal`` -- ``build_case(temperature=True)`` emits
  ``Trange: [0, 1]`` AND an IC of 300 K, so normalized(300 K) = 300 and the
  first recovery clamps the whole thermal field to ``S = 1`` = **1 K**;
* ``_config_loader.load_thermal_properties_*`` -- ``Trange = normalize.get(
  "Trange", [0, 1])`` is the fallback when a ``normalize:`` section exists but
  omits the key.

Neither was loud: the config-driven thermal tests assert finiteness, and 1 K
is finite.  The `factory` and `fixed` legs below measure the difference; the
`census` leg measures how much of the yaml corpus the resulting load-time
guard would (and would not) touch, so the guard can be proved *neutral* on
every tracked config before it is trusted to be a regression gate.

Status (measured, after the guards shipped)
------------------------------------------------------
All three sites are fixed and three guards are in place (band validation in the
setters, a required ``Trange`` under ``module.temperature``, and a load-time
"declared temperature must normalize into [0, 1]" check on the thermal IC and
on every ``fixedValue`` / ``ramp`` face value including the implicit defaults).
Consequences for how to read the legs:

* `factory` now prints ``Trange=[0.0, 2000.0]`` and is the *witness that the
  default stayed healthy* -- the pre-fix reading it used to give (TF/TS pinned
  at the rails, physical max == 1 K, 300 K IC destroyed) is quoted from the
  saved run, it can no longer be produced from this band.
* `rail` re-applies the historical ``[0, 1]`` band on purpose.  Pre-guard this
  leg RAN and silently produced the 1 K field; post-guard it must REFUSE to
  load and name the offending key, which is the raise-side evidence for the
  guard on a real runner path (the unit gates in
  ``tests/core/test_trange_band_guard.py`` cover the same rule on stubs).
* `census` reproduces, unchanged, on the fixed tree: 163 temperature-enabled
  tracked configs, ZERO declarations strictly outside their band (the guard is
  neutral), six ramp ``end`` values sitting exactly on ``T_hi`` (allowed --
  deliberate clamp-as-ceiling, one config literally named ``_v2clamp``), zero
  ramp ``end`` outside, and 544 declarations hugging the LOWER bound across 122
  configs -- ambient temperatures within ``eps`` of a ``[300, ...]`` floor, i.e.
  any sub-ambient cooling in those runs is rectified to the floor.  The guard
  deliberately does NOT touch that class (bounds are inclusive; rejecting them
  would raise on the load-bearing majority of the corpus).

* A FOURTH guard shipped after the readings above were taken and is therefore
  NOT evidenced by this probe: ``check_ramp_rate`` (``common/_shared_io.py``,
  called from the TF/TS ramp loader and from the radiation ramp loader).  The
  stepper is ``val = min(start + rate*t, end)``, so ``end`` is a ceiling for an
  *upward* ramp only: ``rate < 0`` descends forever, past ``end`` and, on a
  thermal face, off the ``T_lo`` floor into the same silent rectification (on a
  Tambient ramp, through zero into a sign-flipped T^4 driver).  Its neutrality
  proof is the corpus census in ``tests/core/test_trange_band_guard.py``
  (``test_corpus_ramp_rates_are_integrable``): 15 ramp blocks, every one
  ``rate: 10``.  With endpoints in band and ``rate >= 0``, the whole runtime
  trajectory of a ramp is in band -- which is what the load-time check on the
  two endpoints was reaching for.

Pre-registered prediction (written BEFORE the first run)
-------------------------------------------------------------------
* `factory`: 3 steps of ``build_case(dim=2, temperature=True)`` leave TF/TS
  pinned at the rails -- ``S`` max == 1.0 exactly, physical max == ``T_hi``
  == 1 K, and the 300 K IC destroyed.  Expected: TS (no source) sits entirely
  at the clamp; TF grows its inlet ramp but cannot exceed 1 K.
* `fixed`: same case with ``Trange = [0, 2000]`` -- normalized 300 K = 0.15,
  far from both rails, so the field must stay at 300 K where nothing drives
  it and only rise where the BC drives it.
* `census`: the guard "raise iff a declared temperature normalizes STRICTLY
  outside [0, 1]" must fire on ZERO tracked configs, because every thermal
  config declares its own Trange and the corpus was built under the clamp.
  Readings exactly ON a bound must be counted and left alone (deliberate
  clamp-as-ceiling usage is in the corpus and named in a config).

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_trange_clamp_probe.py factory
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_trange_clamp_probe.py rail
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_trange_clamp_probe.py fixed
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_trange_clamp_probe.py census

The three solver legs import Taichi and JIT; `census` is host-only (yaml only,
safe to run beside a live solve).  Output is ASCII (dev console is GBK).
"""

from __future__ import annotations

import subprocess
import sys

BAND_RAIL = (0.0, 1.0)  # the historical factory/template/default band (the trap)
BAND_FIX = (0.0, 2000.0)  # brackets the factory's own 300 K IC
STEPS = 3


def _thermal_configs(band=None):
    """A minimal config-driven thermal case, optionally re-banded."""
    from LBM.config._case_factory import build_case

    cfg = build_case(
        dim=2, nx=30, ny=15, name="trange_probe", dt=1e-4, temperature=True
    )
    if band is not None:
        for sect in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
            cfg[sect]["normalize"]["Trange"] = [band[0], band[1]]
    return cfg


def _report(lb):
    """Read the clamped normalized field back out in both unit systems.

    NB: ``physical_value`` is a ``@ti.func`` -- it cannot be called from
    Python scope, hence the explicit affine map here.

    Also prints how many cells sit EXACTLY on each rail: a field that merely
    touches the bound is already being rectified there, and the count is what
    separates "one unlucky cell" from "the whole field lives on the clamp"
    (the historical ``Trange: [0, 1]`` factory case is the latter -- S max == 1
    over every cell, i.e. the 300 K IC is gone).
    """
    for tag, fld in (("TF", lb.TF), ("TS", lb.TS)):
        S = fld.S.to_numpy()
        lo = S.min() * fld.v_scale + fld.v_ref
        hi = S.max() * fld.v_scale + fld.v_ref
        on_lo = int((S <= 0.0).sum())
        on_hi = int((S >= 1.0).sum())
        n = int(S.size)
        print(
            f"  {tag}: v_ref={fld.v_ref:g} v_scale={fld.v_scale:g} "
            f"S min/max = {S.min():.6g}/{S.max():.6g} "
            f"phys min/max = {lo:.6g}/{hi:.6g} "
            f"cells at rails: floor {on_lo}/{n} ceiling {on_hi}/{n}"
        )


def leg_solver(band, expect_raise=False):
    import taichi as ti

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, advanced_optimization=False)
    from LBM.app import run_case

    cfg = _thermal_configs(band)
    tr = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    ic = cfg["initialCondition"]["thermal"]
    print(f"Trange={tr} IC={ic} steps={STEPS}")
    try:
        lb = run_case(cfg, steps=STEPS, mode="verify")
    except ValueError as exc:
        print(f"RAISED ValueError at load time:\n  {exc}")
        if not expect_raise:
            raise
        print("  -> expected: this is the historical default band carrying the "
              "factory's own 300 K IC; pre-guard it silently ran the whole "
              "field at 1 K (see the `factory` leg reading saved in the report).")
        return
    if expect_raise:
        raise SystemExit("expected a ValueError from the band guard, got none")
    _report(lb)


# ── census ────────────────────────────────────────────────────────────────


def _num(v):
    """Python float for anything the loader would accept as a number.

    Deliberately lenient in the same direction as
    ``_config_loader.normalise_numeric_strings``: a YAML scalar that parses as
    a float counts as a number (``1e-3`` without a signed exponent loads as a
    *string* under YAML 1.1 and the loader repairs it).
    """
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _band(cfg, section):
    sect = cfg.get(section) or {}
    tr = (sect.get("normalize") or {}).get("Trange")
    if not isinstance(tr, (list, tuple)) or len(tr) < 2:
        return None
    lo, hi = _num(tr[0]), _num(tr[1])
    if lo is None or hi is None or hi == lo:
        return None
    return (lo, hi)


def _norm(v, band):
    lo, hi = band
    return (v - lo) / (hi - lo)


def _tracked_configs():
    out = subprocess.check_output(
        ["git", "ls-files", "configs/*.yaml", "studies/**/*.yaml"], text=True
    )
    return sorted(set(out.split()))


def leg_census(eps=0.02):
    """Every declared temperature in every thermal config, in normalized units.

    Reports the categories a load-time clamp guard would act on, so the guard's
    neutrality is a measured fact rather than an assumption:
      * strictly outside [0, 1]  -> the guard RAISES (must be 0 for neutrality)
      * within `eps` of a bound  -> allowed, but named (hugging = at risk)
      * ramp `end` at the bound  -> allowed (bounds are inclusive), counted
        separately so this run reconciles with the "6 configs sit exactly on
        T_hi" reading that an unfiltered sweep gives (all six are
        park_micro/studies ramp `end: 1300` against Trange [300, 1300], i.e.
        deliberate clamp-as-ceiling, one of them literally named `_v2clamp`)
      * ramp `end` strictly outside -> ALSO guarded in the shipped loader: only
        `start` is stamped at load time, but an `end` beyond the band means the
        ramp plateaus on the ceiling mid-flight without ever being read as the
        furnace temperature it declares.  Counted here because the count has to
        be 0 for that guard to be neutral (measured: 0).
      * declared without a usable band -> the guard cannot judge (named)

    Denominators are *declarations* (a config can declare IC.T once per phase,
    plus one BC per face), not configs; the per-config count is printed too.
    """
    import yaml

    n_thermal = 0
    outside, upper_hug, lower_hug, no_band = [], [], [], []
    end_at_bound, end_outside = [], []
    hugged_lower = set()
    for path in _tracked_configs():
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        if not (cfg.get("module") or {}).get("temperature"):
            continue
        n_thermal += 1
        bands = {
            "TF": _band(cfg, "thermalPropertiesFluid"),
            "TS": _band(cfg, "thermalPropertiesSolid"),
        }
        declared = []  # (name, value, band-key list, runtime-only?)

        ic = (cfg.get("initialCondition") or {}).get("thermal") or {}
        for k in ("T", "TF", "TS"):
            v = _num(ic.get(k))
            if v is None:
                continue
            declared.append((f"IC.{k}", v, ["TF", "TS"] if k == "T" else [k], False))

        for face, spec in (cfg.get("boundaryCondition") or {}).items():
            if not isinstance(spec, dict):
                continue
            for fld, key in (("thermalFluid", "TF"), ("thermalSolid", "TS")):
                bb = spec.get(fld)
                if not isinstance(bb, dict):
                    continue
                btype = bb.get("type")
                if btype == "fixedValue":
                    # loader default when `value` is absent is 0.0 -> 0 K
                    v = _num(bb.get("value", 0.0))
                    if v is not None:
                        declared.append((f"{face}.{fld}.fixedValue", v, [key], False))
                elif btype == "ramp":
                    # Both `start` and `end` are band-guarded in the shipped
                    # loader; `end` is counted separately because only `start`
                    # is *stamped* at load time -- `end` is reached gradually at
                    # runtime, so it needs its own neutrality reading.
                    v = _num(bb.get("start"))
                    if v is not None:
                        declared.append((f"{face}.{fld}.ramp.start", v, [key], False))
                    ve = _num(bb.get("end"))
                    if ve is not None:
                        declared.append((f"{face}.{fld}.ramp.end", ve, [key], True))

        for name, v, keys, is_ramp_end in declared:
            for bk in keys:
                band = bands[bk]
                if band is None:
                    no_band.append((path, name, v, bk))
                    continue
                n = _norm(v, band)
                item = (path, name, v, round(n, 4), band)
                if is_ramp_end:
                    if n < 0.0 or n > 1.0:
                        end_outside.append(item)
                    elif n >= 1.0:
                        end_at_bound.append(item)
                    continue
                if n < 0.0 or n > 1.0:
                    outside.append(item)
                elif n >= 1.0 - eps:
                    upper_hug.append(item)
                elif n <= eps:
                    lower_hug.append(item)
                    hugged_lower.add(path)

    print(f"temperature-enabled tracked configs: {n_thermal}")
    print(f"declared temperatures STRICTLY outside the band (guard would raise): {len(outside)}")
    for r in outside[:20]:
        print("    ", r)
    print(f"guarded declarations within {eps:g} of the UPPER bound (== at the clamp, allowed): {len(upper_hug)}")
    for r in upper_hug[:10]:
        print("    ", r)
    print(f"ramp `end` AT the upper bound (allowed; reached only at runtime): {len(end_at_bound)}")
    for r in end_at_bound[:10]:
        print("    ", r)
    print(f"ramp `end` STRICTLY outside the band (guard would raise; plateau on the clamp): {len(end_outside)}")
    for r in end_outside[:10]:
        print("    ", r)
    print(f"guarded declarations within {eps:g} of the LOWER bound (sub-band cooling rectified): {len(lower_hug)}")
    print(f"    ... spread over {len(hugged_lower)} configs; first 5:")
    for r in lower_hug[:5]:
        print("    ", r)
    print(f"declared temperature with no usable Trange to judge it against: {len(no_band)}")
    for r in no_band[:10]:
        print("    ", r)


def main(argv):
    leg = argv[1] if len(argv) > 1 else "census"
    if leg == "factory":
        # Post-fix: the factory's own band brackets its own IC, so this leg is
        # the regression witness that the default stayed healthy.
        leg_solver(None)
    elif leg == "rail":
        # The historical default (Trange [0, 1] + the factory's 300 K IC).
        # Before the guard set shipped, this leg RAN: TF/TS came back pinned at
        # the rails (S max == 1.0, physical max == 1 K).  It must now refuse to
        # load, naming the key and the bound.
        leg_solver(BAND_RAIL, expect_raise=True)
    elif leg == "fixed":
        leg_solver(BAND_FIX)
    elif leg == "census":
        leg_census()
    else:
        raise SystemExit(f"unknown leg {leg!r}; use factory | rail | fixed | census")


if __name__ == "__main__":
    main(sys.argv)
