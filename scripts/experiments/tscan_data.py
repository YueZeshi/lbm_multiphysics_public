"""Single loader for the Park macro-TGA temperature-scan comparison.

Three sources, three conventions, deliberately NOT reconciled here -- each reader
returns the source's own numbers and the plotting layer decides what to overlay:

  experiment  data/reference/park_macro_tga/<T>K/experiment/
                temperature_park.csv       (time_s, T_surface_K, T_center_K)
                massdrop_<T>K_column.csv   (time_s, m_over_m0)
              633 / 688 / 879 only.
  experiment  data/reference/park_macro_tga/fig3/park_fig3_T<T>_{center,surface}.csv
              783 / 831 -- digitised from Park Fig. 3 (see the manifest there).
  experiment  docs/comsol/pyrolysis_wood_experimental_data_T_{center,middle,surface}.txt
              736 only, and the only level with a THIRD radial record.
  OF          data/reference/park_macro_tga/<T>K/ofax/
                temperature_probes_1s.csv  cols 4/6 = Ts_solid centre/surface
                mass_yields.csv            col 5 m_total_m0, col 8 m_char_m0
  LBM (ours)  sampling_ofcp_T<T>_paperprop/  TS_center / TS_ofs, and the global
              solid integrals.  Read through `sweep_leg_guard.read_series`, so a
              directory that was overwritten by another leg is REFUSED rather
              than averaged in.

The column order of `mass_yields.csv` is easy to get wrong and was: reading 9
instead of 8 draws m_gas_plus_tar_m0, i.e. the complement of the char it claims
to show.  Keep the numbers in the comments above the accessors.

ASCII-only prints.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

# Where the sampling directories live.  Since the workspace tidy every
# run output is written under the single git-ignored `runs/` directory, so that is
# the default here.  `LBM_SAMPLING_ROOT` lets a fully-run family be read from the
# directory it was archived into instead, so an archived leg stays reproducible in
# place:
#
#   $env:LBM_SAMPLING_ROOT="_archive\park6_comsol__0543"
#   .venv/Scripts/python.exe scripts/experiments/park5_overheat_shape.py --scheme park6 --levels 736
#
# Only the leg directories follow this; the reference data (`REF`, `COMSOL`) and the
# output directory (`OUT`) always resolve against the repository root.
SAMPLING_ROOT = Path(os.environ.get("LBM_SAMPLING_ROOT") or ROOT / "runs").resolve()

REF = ROOT / "data" / "reference" / "park_macro_tga"
OUT = ROOT / "_viz_flow_attribution" / "sweep"
COMSOL = ROOT / "docs" / "comsol"
FIG3 = REF / "fig3"

# level -> (our sampling dir, our run name, canonical endTime, experiment temp file?)
LEVELS = [
    (633, SAMPLING_ROOT / "sampling_ofcp_T633_paperprop", "ax_ofcp_T633_paperprop_radfix", 1500.0, True),
    (688, SAMPLING_ROOT / "sampling_ofcp_T688_paperprop", "ax_ofcp_T688_paperprop_radfix", 1200.0, True),
    (736, SAMPLING_ROOT / "sampling_ofcp_T736_paperprop", "ax_ofcp_T736_paperprop_radfix", 800.0, True),
    (783, SAMPLING_ROOT / "sampling_ofcp_T783_paperprop", "ax_ofcp_T783_paperprop_radfix", 600.0, False),
    (831, SAMPLING_ROOT / "sampling_ofcp_T831_paperprop", "ax_ofcp_T831_paperprop_radfix", 600.0, False),
    (879, SAMPLING_ROOT / "sampling_ofcp_T879_paperprop", "ax_ofcp_T879_paperprop_radfix", 500.0, False),
]

# The park5 family (Park 2010 Table 3, model-1 five reactions).  Same levels, same
# canonical end times and the same experiment references -- only the scheme, the run
# name and the sampling directory differ; the legs are built by
# `build_park5_tscan.py` and driven by `run_park5_tscan.py`.
LEVELS_PARK5 = [
    (T, SAMPLING_ROOT / f"sampling_ofcp_T{T}_park5", f"ax_ofcp_T{T}_park5", end, hasexp)
    for T, _d, _r, end, hasexp in LEVELS
]

# The park6 family (Park 2010 Table 10, "proposed" six reactions).  Same levels,
# same canonical end times and the same experiment references again -- the park6
# legs are generated from the park5 ones, so only the scheme, run name and sampling
# directory differ.  Built by `build_park6_tscan.py`, driven by
# `run_park5_tscan.py --scheme park6`.
LEVELS_PARK6 = [
    (T, SAMPLING_ROOT / f"sampling_ofcp_T{T}_park6", f"ax_ofcp_T{T}_park6", end, hasexp)
    for T, _d, _r, end, hasexp in LEVELS
]

# The park6comsol family (the SAME six-reaction topology at the COMSOL model's
# parameter-estimation INITIAL values -- the three wood routes +50 kJ/kg instead of
# Table 10's +80, intermediate->char -200 instead of -300, and
# A(wood->intermediate) 1.0e7 instead of 3.75e6).  Built by
# `build_park6comsol_tscan.py`, driven by `run_park5_tscan.py --scheme park6comsol`.
# Deliberately a SEPARATE scheme name: a single 736 K leg of this parameterisation was
# already run on 05:43 under the name `park6`, and the two parameterisations
# must never share a run name or an output directory (that leg is preserved at
# `_archive/park6_comsol__0543/`).
LEVELS_PARK6COMSOL = [
    (T, SAMPLING_ROOT / f"sampling_ofcp_T{T}_park6comsol", f"ax_ofcp_T{T}_park6comsol", end, hasexp)
    for T, _d, _r, end, hasexp in LEVELS
]

SCHEMES = {"m3": LEVELS, "park5": LEVELS_PARK5, "park6": LEVELS_PARK6,
           "park6comsol": LEVELS_PARK6COMSOL}


def levels(scheme: str = "m3"):
    """Level table of a scheme.  `m3` = the model-3 family (the default, and the
    only one that existed before)."""
    if scheme not in SCHEMES:
        raise KeyError(f"unknown scheme {scheme!r}; have {sorted(SCHEMES)}")
    return SCHEMES[scheme]


C_EXP, C_OF, C_US = "k", "#1f77b4", "#d62728"
# The experiment is drawn as a thick plain line, so only the other two need a style.
LS_OF, LS_US = "--", "-"


def csv_rows(p):
    """Data rows only: the exporters stamp `#` provenance lines above the header."""
    return [r for r in csv.reader(Path(p).open(encoding="utf-8-sig"))
            if r and not r[0].startswith("#")]


def arr2(p):
    a = np.array([[float(x) for x in r] for r in csv_rows(p)])
    return a[:, 0], a


def ours(d, stem, run):
    """One sampling series with the leg-identity guard armed, or (None, None)."""
    if not d.exists():
        return None, None
    try:
        t, v = read_series(d, stem, expect_run=run)
    except Exception as exc:                                  # noqa: BLE001
        print(f"    {d.name}/{stem}: REFUSED ({exc})")
        return None, None
    if t is None:
        return None, None
    t = np.array(t, float)
    v = np.array(v, float)
    o = np.argsort(t, kind="stable")                          # restart appends duplicates
    t, v = t[o], v[o]
    k = np.concatenate(([True], np.diff(t) > 0))
    return t[k], v[k]


def at(t, v, q):
    if t is None or len(t) == 0:
        return float("nan")
    return float(np.interp(q, t, v))


def leg_status(t_end, end):
    """(complete, partial).  `end` is the canonical endTime for the level.

    COMPLETENESS GATE.  A leg that has just started still has a sampling
    directory with a CSV in it, so "the file exists" is not "the leg ran": an
    early version read t = 0..50 s of a fresh leg and reported a -323 K hot spot
    and a terminal 1.000 as if they were results.
    """
    if t_end is None:
        return False, False
    return (float(t_end) >= 0.98 * end), (float(t_end) < 0.98 * end)


def of_temp(T, col):
    """OF solid-temperature probe: 0 time, 1 gas_c, 2 gas_m, 3 gas_s, 4 Ts_c, 5 Ts_m, 6 Ts_s."""
    p = REF / f"{T}K" / "ofax" / "temperature_probes_1s.csv"
    t, a = arr2(p)
    return t, a[:, col]


def of_mass(T, col):
    """OF mass_yields.csv: 5 m_total_m0, **8 m_char_m0** (9 is gas+tar, not char)."""
    p = REF / f"{T}K" / "ofax" / "mass_yields.csv"
    t, a = arr2(p)
    return t, a[:, col]


def exp_temp(T):
    p = REF / f"{T}K" / "experiment" / "temperature_park.csv"
    if not p.exists():
        return None, None, None
    t, a = arr2(p)
    return t, a[:, 1], a[:, 2]


def _comsol_col(name):
    p = COMSOL / f"pyrolysis_wood_experimental_data_T_{name}.txt"
    if not p.exists():
        return None, None
    rows = []
    for ln in p.read_text(encoding="utf-8-sig").splitlines():
        parts = ln.split(";")
        if ln.strip() and len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))
    a = np.array(rows, float)
    return a[:, 0], a[:, 1]


def exp_temp_comsol():
    """The 736 K level's three radial records, or None.

    (t_center, T_center, t_middle, T_middle, t_surface, T_surface).  The initial
    gradient runs the way physics says -- SURFACE hottest (320.92 K), centre
    coldest (305.88) -- against this function's own argument order.
    """
    tc, vc = _comsol_col("center")
    tm, vm = _comsol_col("middle")
    ts, vs = _comsol_col("surface")
    if tc is None or tm is None or ts is None:
        return None
    return tc, vc, tm, vm, ts, vs


def exp_temp_fig3(T):
    """The digitised Park Fig. 3 pair (783, 831), or None.

    Validated four ways against independent records, all within 0.5 K: 633
    centre 636.92 K / t=960 s vs 637.00 / 940; 688 centre 722.42 / 719.9 vs
    722.00 / 720; 736 centre 794.40 / 434.9 vs COMSOL 794.57 / 433.7; 879 centre
    862.58 / 354 vs 863.00 / 335.
    """
    out = []
    for kind in ("center", "surface"):
        p = FIG3 / f"park_fig3_T{T}_{kind}.csv"
        if not p.exists():
            return None
        rows = [r for r in csv_rows(p) if not r[0].lower().startswith("time")]
        a = np.array([[float(x) for x in r] for r in rows])
        out.append((a[:, 0], a[:, 1]))
    return out[0][0], out[0][1], out[1][0], out[1][1]


def exp_centre(T):
    """The experiment's centre curve for any of the six levels, from whichever
    source that level actually has, or (None, None)."""
    t, _s, c = exp_temp(T)
    if t is not None:
        return t, c
    if T == 736:
        cc = exp_temp_comsol()
        if cc is not None:
            return cc[0], cc[1]
    f3 = exp_temp_fig3(T)
    if f3 is not None:
        return f3[0], f3[1]
    return None, None


def exp_mass(T):
    p = REF / f"{T}K" / "experiment" / f"massdrop_{T}K_column.csv"
    if not p.exists():
        return None, None
    t, a = arr2(p)
    return t, a[:, 1]


def our_mass(d, run):
    """(t, (wood+inter+char)/m0, char/m0) -- m0 is the t=0 total."""
    if not d.exists():
        return None, None, None
    tw, w = ours(d, "wood_S_global_integral", run)
    if tw is None:
        return None, None, None
    _, ic = ours(d, "intermediate_S_global_integral", run)
    _, ch = ours(d, "char_S_global_integral", run)
    m0 = w[0]
    return tw, (w + ic + ch) / m0, ch / m0


def scan_state(scheme: str = "m3"):
    """[(T, dir, run, end, hasexp, ok, partial, t_end)] for the six levels."""
    out = []
    for T, d, run, end, hasexp in levels(scheme):
        tw, _um, _uc = our_mass(d, run)
        t_end = float(tw[-1]) if tw is not None else None
        ok, partial = leg_status(t_end, end)
        out.append(dict(T=T, d=d, run=run, end=end, hasexp=hasexp,
                        ok=ok, partial=partial, t_end=t_end))
    return out
