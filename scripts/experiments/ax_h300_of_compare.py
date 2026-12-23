#!/usr/bin/env python
"""Read the ax h300 furnace sweep and compare it to the Park/OF anchors.

Pure post-processing (no JIT, no solver import): it reads this repository's own
sampling CSVs under `_tmp/sampling_matrix_<tag>/` and the入库 OpenFOAM / Park
experiment series under `data/reference/park_macro_tga/`, and puts them on one
caliber.

Two caliber rules drive the design:

1. **Matched times.**  OF's runs stop at different moments per level (500 s at
   879 K, 1500 s at 633 K) and its char/y_solid anchors are read *at its own
   t_end*, so comparing our 1200 s end state against OF's 500 s end state would
   repeat the family's old "te=591 s was a Y_char=1 figure reading" mismatch.
   Every yield / T_eff reading here is taken at one instant per level,
   `t_match = min(each leg's own end)`, and that instant is printed.  te50/te10
   are crossing times, so they need no such alignment.

2. **te<p> = wood has FALLEN TO p % of m0**, identical to OF's `te_wood_0XX`
   anchor columns, and the crossing uses `of_macro_tga_anchors.crossing` itself
   (imported, not re-implemented) so the two sides cannot drift apart.

Char yield is the extrapolated终值 `char + 0.65*char1` (report §25.1): a leg
whose char1 tail has not burned out is unfinished, not low-yield.  The
产率温度计 inversion is the family's documented one:

    s       = char/0.65 + char1                  (invariant under further char1 decay)
    k1/k2   = (A1/A2) * exp(-(E1-E2)/(R*T)) = 796.81 * exp(-3728.65/T)
    s       = 1/(1 + k1/k2)   =>   T_eff = (E1-E2)/R / ln((A1/A2)*s/(1-s))

T_eff is what makes a temperature *sweep* worth running: §25 established that
the 178 mm family's problem is not an offset but dT_eff/dT_furnace = 0.20 K/K
against Park's 0.368 K/K -- our conversion front only half-tracks the furnace.
This script refits that slope for the h300+ofalign physics, for the Eq.15
emissivity branch, and for OF's own legs, on identical calibers.

    PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_h300_of_compare.py [--levels 688 736] [--json out.json]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "reference" / "park_macro_tga"
ARCHIVE_DIR = ROOT / "data" / "benchmark" / "ax_macro_tga_legs" / "h300_furnace_sweep_2026-09-30"
OF_SOURCES = ("of3d", "ofax")

# Park Table 5 / Zuk Table 5 mass-based kinetics of the two parallel wood
# branches; the ratio is all the inversion needs (report §25).
A1_OVER_A2 = 2.0e10 / 2.51e7            # 796.81
DELTAR = (148000.0 - 117000.0) / 8.314   # (E1-E2)/R = 3728.65 K
CHAR_FRACTION = 0.65                    # intermediate -> 0.65 char + 0.35 gas

LEVELS = (633, 688, 736, 783, 831, 879)

# The four levels report §25.2 actually fitted -- the set on which its
# "ours 0.2015 vs Park 0.368" comparison was made.  Re-fitting a different set
# and quoting it against that sentence is how the family got two slopes for one
# claim before (six-point here: 0.23 / 0.38).
POINTS_25 = (688, 736, 783, 879)

# Park's experimental FINAL char yields (report §13 / §25.1).  Quoted, not
# recomputable from anchors.csv -- whose y_solid_end is a window end rather
# than a burnout value.  Feeds the reference slope line.
PARK_CHAR_YIELD = {633: 0.31, 688: 0.27, 736: 0.23, 783: 0.21, 831: 0.19, 879: 0.17}

# The predecessor geometry: report §25.1's four point-endpoint (char, char1)
# yields of the 178 mm `*_asphere_dry` family (flat eps=0.6, capped source, single
# cp).  Quoted because those legs' sampling directories were never archived --
# only the table in the report is.  Putting them through this same inversion is
# what reproduces §25.2's dT_eff/dT_furnace = 0.2015 K/K, so the new sweep's
# slope has a reference line computed on an identical caliber rather than a
# number copied out of prose.
LEGACY_178MM_YIELD = {688: (0.187, 0.062), 736: (0.189, 0.031),
                      783: (0.196, 0.000), 879: (0.177, 0.000)}

_SERIES_STEMS = {
    "wood": "wood_S_global_integral",
    "char1": "intermediate_S_global_integral",
    "char": "char_S_global_integral",
    "tar": "tar_S_global_integral",
    "TS_center": "TS_center_point",
}

# Optional: only the ax legs with an open outlet face sample these.  The
# export-closure column is the sweep-wide check of the openZScalarBC
# fix, whose 98.9 % closure reading was previously established at 688 K only.
_OPTIONAL_STEMS = {
    "tar_outlet": "tar_outlet_outlet_flux",
    "syngas_outlet": "syngas_outlet_outlet_flux",
}


_CROSSING = None


def _load_crossing():
    """Use the OF side's own crossing function so both sides share one definition.

    Lazy: importing that module reconfigures `sys.stdout` for the cp936 console,
    which must not happen as a side effect of importing this one (tests import
    it).  A gate asserts the delegation actually holds.
    """
    spec = importlib.util.spec_from_file_location(
        "_of_anchors", ROOT / "scripts" / "cases" / "of_macro_tga_anchors.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.crossing


def crossing(t, y, thr):
    global _CROSSING
    if _CROSSING is None:
        _CROSSING = _load_crossing()
    return _CROSSING(t, y, thr)


def _is_numeric_row(line: str) -> bool:
    try:
        [float(p) for p in line.split(",")]
        return True
    except ValueError:
        return False


def read_csv(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """One reader for the two shapes this repository actually has.

    Our sampler writes `#,"LBM simulation: ..."` banners and then a real header
    row; the入库 OF series keeps its header *inside* a '#' comment line.  So the
    header is whatever the first non-comment line is -- unless that line parses
    entirely as numbers, in which case it is a data row and the names come from
    the first comment line that has letters in it.
    """
    lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines()
             if ln.strip()]
    data = [ln for ln in lines if not ln.startswith("#")]
    if _is_numeric_row(data[0]):
        header = next(ln.lstrip("#").strip() for ln in lines
                      if ln.startswith("#") and any(ch.isalpha() for ch in ln))
        data = [header] + data
    rows = list(csv.DictReader(io.StringIO("\n".join(data))))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    names = [k.strip() for k in rows[0] if k]
    cols = {n: np.empty(len(rows)) for n in names}
    for i, r in enumerate(rows):
        for n in names:
            v = next((r[k] for k in r if k and k.strip() == n), None)
            try:
                cols[n][i] = float(v)
            except (TypeError, ValueError):
                cols[n][i] = np.nan
    tname = next((n for n in names if n.lower() in ("t", "time", "time_s", "timestep")),
                 next(n for n in names if n.lower().startswith("t")))
    return cols.pop(tname), cols


def leg_dirs(tag: str) -> list[Path]:
    """Places a finished leg may live: the scratch run dir first, then the
    archived sweep.  Archiving into version control is only worth doing if the
    instrument can still read the archive -- otherwise 're-runnable' means
    're-run 4 machine-hours of solver'."""
    return [ROOT / "_tmp", ARCHIVE_DIR]


def leg_series(tag: str) -> dict | None:
    """Our sampling directory -> {t, wood, char1, char, m0, TS_center}.

    A leg counts as data only once the harness wrote `leg_<tag>.json` next to
    it: the sampler appends CSVs while the run is in flight, and reading one of
    those would silently pull `t_match` down to the moment the probe last
    flushed -- a mixed-instant comparison, which is the one thing this
    instrument exists to prevent.
    """
    d = None
    for base in leg_dirs(tag):
        if (base / f"leg_{tag}.json").exists() and (base / f"sampling_matrix_{tag}").is_dir():
            d = base / f"sampling_matrix_{tag}"
            break
    if d is None:
        return None
    out: dict = {}
    for name, stem in _SERIES_STEMS.items():
        hits = sorted(d.glob(f"{stem}*.csv"))
        if not hits:
            return None
        t, cols = read_csv(hits[0])
        out[f"{name}_t"] = t
        out[name] = next(iter(cols.values()))
    for name, stem in _OPTIONAL_STEMS.items():
        hits = sorted(d.glob(f"{stem}*.csv"))
        if hits:
            t, cols = read_csv(hits[0])
            out[f"{name}_t"] = t
            out[name] = next(iter(cols.values()))
    out["t"] = out["wood_t"]          # one shared sampler time axis
    out["m0"] = float(out["wood"][0])
    return out


def of_series(level_k: int, source: str) -> dict | None:
    path = REF / f"{level_k}K" / source / "mass_yields.csv"
    if not path.exists():
        return None
    t, cols = read_csv(path)
    return {"t": t, "m0": float(cols["m_total_kg"][0]),
            "wood": cols["m_wood_kg"], "char1": cols["m_char1_kg"],
            "char": cols["m_char_kg"]}


def teff_from_s(s: float) -> float | None:
    """Invert the isothermal branch-fraction law for the effective front T."""
    if not (0.0 < s < 1.0):
        return None
    return DELTAR / math.log(A1_OVER_A2 * s / (1.0 - s))


def s_invariant(char_frac: float, char1_frac: float) -> float:
    """char/0.65 + char1 == (char + 0.65 char1)/0.65: unchanged when a further
    unit of char1 decays (char gains 0.65, char1 loses 1)."""
    return char_frac / CHAR_FRACTION + char1_frac


def _at(t: np.ndarray, v: np.ndarray, t_eval: float) -> float:
    return float(np.interp(t_eval, t, v))


def row_from(name: str, t: np.ndarray, wood: np.ndarray, char1: np.ndarray,
             char: np.ndarray, m0: float, t_eval: float,
             ts: np.ndarray | None = None, outlet: dict | None = None) -> dict:
    frac = wood / m0
    r = {
        "leg": name,
        "te50_s": crossing(t, frac, 0.50),
        "te10_s": crossing(t, frac, 0.10),
        "te90_s": crossing(t, frac, 0.90),
    }
    cf = _at(t, char, t_eval) / m0
    c1 = _at(t, char1, t_eval) / m0
    r["char_frac"] = cf
    r["char1_frac"] = c1
    r["char_final_extrap"] = cf + CHAR_FRACTION * c1
    r["s"] = s_invariant(cf, c1)
    r["T_eff_K"] = teff_from_s(r["s"])
    if ts is not None:
        r["TS_center_peak_K"] = float(np.nanmax(ts[t <= t_eval]))
    if outlet is not None:
        # Mass-conservation caliber (report §20 style): what actually left
        # through the open face, over the gas the solid net-produced, both up
        # to the same t_eval.  This is the sweep-wide check of the
        # openZScalarBC fix, whose 98.9 % reading existed only at 688 K.
        lost = m0 - _at(t, wood, t_eval)
        denom = lost - (_at(t, char, t_eval) + _at(t, char1, t_eval))
        exported = 0.0
        for key in ("tar_outlet", "syngas_outlet"):
            v, tt = outlet.get(key), outlet.get(f"{key}_t")
            if v is None or tt is None:
                continue
            keep = tt <= t_eval
            if int(keep.sum()) > 1:
                exported += float(np.trapezoid(np.nan_to_num(v[keep]), tt[keep]))
        r["exported_cum_kg"] = exported
        r["export_closure"] = exported / denom if denom > 0 else None
    return r


def build_levels(levels, branches) -> list[dict]:
    entries = []
    for level in levels:
        legs = {}
        for b in branches:
            s = leg_series(f"h300T{level:g}{b}")
            if s is not None:
                legs[b] = s
        ofs = {src: of_series(level, src) for src in OF_SOURCES}
        ofs = {k: v for k, v in ofs.items() if v is not None}
        if not ofs:
            entries.append({"level_K": level, "t_match_s": None, "rows": [],
                            "no_legs": not legs})
            continue
        # matched instant: the shortest window among everything on the table
        t_match = min([float(L["t"][-1]) for L in legs.values()]
                      + [float(o["t"][-1]) for o in ofs.values()])
        rows = [row_from(f"OF/{src}", o["t"], o["wood"], o["char1"], o["char"],
                         o["m0"], t_match) for src, o in sorted(ofs.items())]
        rows += [row_from(f"LBM/{b}", L["t"], L["wood"], L["char1"], L["char"],
                          L["m0"], t_match, L.get("TS_center"), outlet=L)
                 for b, L in sorted(legs.items())]
        park_s = s_invariant(PARK_CHAR_YIELD[level], 0.0)
        rows.append({"leg": "Park/exp", "char_final_extrap": PARK_CHAR_YIELD[level],
                     "s": park_s, "T_eff_K": teff_from_s(park_s)})
        if level in LEGACY_178MM_YIELD:
            ch, c1 = LEGACY_178MM_YIELD[level]
            ls = s_invariant(ch, c1)
            rows.append({"leg": "LBM/178mm", "char_frac": ch, "char1_frac": c1,
                         "char_final_extrap": ch + CHAR_FRACTION * c1, "s": ls,
                         "T_eff_K": teff_from_s(ls)})
        entries.append({"level_K": level, "t_match_s": t_match, "rows": rows})
    return entries


def fit_slope(pairs: list[tuple[float, float]]) -> dict | None:
    if len(pairs) < 3:
        return None
    x = np.array([p[0] for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=float)
    k, c = np.polyfit(x, y, 1)
    resid = np.abs(y - (k * x + c))
    return {"slope_K_per_K": round(float(k), 4), "intercept_K": round(float(c), 1),
            "n": len(pairs), "max_abs_resid_K": round(float(resid.max()), 1)}


def _fmt(v, w=7, d=1):
    return "     --" if v is None else f"{v:{w}.{d}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="*", default=list(LEVELS))
    ap.add_argument("--branches", nargs="*", default=["base", "eq15"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    entries = build_levels(args.levels, args.branches)
    print("ax h300 furnace sweep vs Park/OF -- te<p> = wood fallen to p% of m0 "
          "(= OF te_wood_0XX caliber); yields normalized by each leg's own m0;\n"
          "char_end = char+0.65*char1 and T_eff read at the matched instant.")
    for e in entries:
        if not e["rows"]:
            print(f"\n### furnace {e['level_K']} K -- NO DATA (leg or OF series missing)")
            continue
        print(f"\n### furnace {e['level_K']} K   (t_match = {e['t_match_s']:.0f} s)")
        print(f"{'leg':12s} {'te90':>7s} {'te50':>7s} {'te10':>7s} "
              f"{'char_end':>9s} {'s':>7s} {'T_eff':>7s} {'dT_eff':>7s} "
              f"{'TS_c_pk':>8s} {'expcl':>7s}")
        ref = next((r for r in e["rows"] if r["leg"] == "OF/of3d"), None)
        park = next((r for r in e["rows"] if r["leg"] == "Park/exp"), None)
        for r in e["rows"]:
            dteff = None
            if r.get("T_eff_K"):
                base = (park if r["leg"].startswith("LBM") else
                        (ref if r["leg"] == "OF/ofax" else None))
                if base and base.get("T_eff_K"):
                    dteff = r["T_eff_K"] - base["T_eff_K"]
            print(f"{r['leg']:12s} {_fmt(r.get('te90_s'))} {_fmt(r.get('te50_s'))} "
                  f"{_fmt(r.get('te10_s'))} {_fmt(r.get('char_final_extrap'), 9, 4)} "
                  f"{_fmt(r.get('s'), 7, 4)} {_fmt(r.get('T_eff_K'))} "
                  f"{_fmt(dteff, 7, 1)} {_fmt(r.get('TS_center_peak_K'), 8)} "
                  f"{_fmt(r.get('export_closure'), 7, 3)}")
        # te ratio rows, only meaningful once both sides crossed
        for r in e["rows"]:
            if r["leg"].startswith("LBM") and ref and r.get("te10_s") and ref.get("te10_s"):
                print(f"    {r['leg']}: te10={r['te10_s']:.1f}s vs of3d "
                      f"{ref['te10_s']:.1f}s = {r['te10_s'] / ref['te10_s']:.3f}x   "
                      f"te50 ratio = {r['te50_s'] / ref['te50_s']:.3f}x")

    print("\n### dT_eff/dT_furnace")
    print("    §25.2's claim (ours 0.2015 vs Park 0.368) is a fit over the four "
          "levels 688/736/783/879, so that set is printed as the comparable one. "
          "The six-level fit sits next to it because T_eff(T_furnace) is NOT "
          "linear -- it steepens below ~736 K -- and the two differ by ~0.04 K/K.")
    keys = ("OF/of3d", "OF/ofax", "LBM/178mm", "LBM/base", "LBM/eq15", "Park/exp")
    by_leg: dict[str, dict[int, float]] = {k: {} for k in keys}
    for ent in entries:
        for r in ent["rows"]:
            if r["leg"] in by_leg and r.get("T_eff_K"):
                by_leg[r["leg"]][ent["level_K"]] = r["T_eff_K"]
    slopes = {}
    for key in keys:
        pts = sorted(by_leg[key].items())
        f4 = fit_slope([(lvl, te) for lvl, te in pts if lvl in POINTS_25])
        f6 = fit_slope(pts)
        slopes[key] = {"four_point_25": f4, "all_levels": f6}
        print(f"  {key:10s} "
              + (f"4pt slope={f4['slope_K_per_K']:.4f} int={f4['intercept_K']:.1f} "
                 f"n={f4['n']} resid<={f4['max_abs_resid_K']}K   " if f4
                 else "4pt (n<3, not fittable)             ")
              + (f"| all-level slope={f6['slope_K_per_K']:.4f} "
                 f"int={f6['intercept_K']:.1f} n={f6['n']} "
                 f"resid<={f6['max_abs_resid_K']}K" if f6 else ""))

    print("\n### local dT_eff between neighbouring levels (curvature, no fit)")
    heads = [k for k in keys if by_leg[k]]
    print("  pair" + "".join(f"{k:>12s}" for k in heads))
    seen = sorted({(lo, hi) for k in heads
                   for lo, hi in zip(sorted(by_leg[k]), list(sorted(by_leg[k]))[1:], strict=False)})
    for lo, hi in seen:
        line = f"  {lo:g}->{hi:g}"
        for k in heads:
            v = ((by_leg[k][hi] - by_leg[k][lo]) / (hi - lo)
                 if lo in by_leg[k] and hi in by_leg[k] else None)
            line += _fmt(v, 12, 3)
        print(line)

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"levels": entries, "slopes": slopes}, indent=2, default=float),
            encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
