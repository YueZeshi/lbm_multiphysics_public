#!/usr/bin/env python
"""Post-process ax pyrolysis legs into the family's benchmark anchors.

Kept separate from `ax_thermochem_leg_matrix.py` on purpose: a leg writes CSVs
and nothing else, so anchors can be recomputed from any sampling directory at
any time — including after the anchor *definition* is corrected, which is
exactly what happened here.

CONVENTION WARNING (this is the second time the family has been bitten by an
anchor-caliber mismatch, cf. report §17 "591 s was a Y_char=1 figure reading,
not wood<=10 %"): te<p> here means **wood inventory has fallen to p % of its
initial mass**, i.e. te10 is the ~90 %-burned moment.  It is NOT "p % burned".
A first version of the extractor computed te10 as `1 - p/100` burned and
therefore reported the flagship's te10 as 156 s where the archive says 403 s
(= 2.6x apart, entirely a definition error — the same script's te50 reproduced
the archived 276.5 s to three decimals, which is what caught it).

Anchors emitted per leg:
  te10_s / te50_s / te90_s   wood <= 10/50/90 % of m0            [s]
  m0_wood_kg                 first sampled wood integral          [kg]
  char_final_kg              max char inventory over the window   [kg]
  inter_final_kg             max intermediate inventory           [kg]
  tar_final_kg / gas_final   peak gas-phase inventories           [kg]
  tar_outlet_cum_kg          trapezoid of the tar outlet flux     [kg]
  export_closure             outlet cum / (wood lost - solid gain)[-]  (§20 style)
  TS_center_peak_K           max particle-centre solid temperature
  window_s                   last sampled time (a leg shorter than te10
                             reports te10_s = None, never an extrapolation)

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_thermochem_leg_anchors.py \
        _tmp/sampling_vel_with _tmp/sampling_vel_without ...
    --compare    print a side-by-side table instead of one block per leg
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# (anchor key, sampling csv stem, column to use when a file has several)
_SERIES = {
    "wood": "wood_S_global_integral",
    "char": "char_S_global_integral",
    "inter": "intermediate_S_global_integral",
    "tar": "tar_S_global_integral",
    "syngas": "syngas_S_global_integral",
    "TS_center": "TS_center_point",
    "tar_outlet": "tar_outlet_outlet_flux",
    "syngas_outlet": "syngas_outlet_outlet_flux",
}


def _read(sampling_dir: Path, stem: str):
    hits = sorted(sampling_dir.glob(f"{stem}*.csv"))
    if not hits:
        return None, None
    # The writer prepends a `#,"LBM simulation: ..."` banner; as a header line
    # it silently shifts every column (first attempt read m0 = NaN).
    body = "\n".join(l for l in hits[0].read_text(encoding="utf-8-sig").splitlines()
                     if not l.startswith("#"))
    rows = list(csv.DictReader(io.StringIO(body)))
    if not rows:
        return None, None
    cols = [c for c in rows[0] if c]
    tcol = next((c for c in cols if c.lower().startswith("t")), cols[0])
    vcol = next((c for c in cols if c != tcol), None)
    def f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return math.nan
    return np.array([f(r[tcol]) for r in rows]), np.array([f(r[vcol]) for r in rows])


def _crossing(t, series, threshold):
    """First time `series` falls to/at `threshold`, linearly interpolated."""
    ok = np.isfinite(series)
    t2, s2 = t[ok], series[ok]
    if s2.size == 0:
        return None
    idx = np.where(s2 <= threshold)[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(t2[0])
    a, b = s2[i - 1], s2[i]
    w = (a - threshold) / (a - b) if a != b else 1.0
    return float(t2[i - 1] + w * (t2[i] - t2[i - 1]))


def anchors(sampling_dir: Path) -> dict:
    data = {k: _read(sampling_dir, stem) for k, stem in _SERIES.items()}
    tw, wood = data["wood"]
    out: dict = {"sampling_dir": str(sampling_dir)}
    if tw is None or wood is None or not np.isfinite(wood).any():
        out["error"] = "no wood inventory series — leg did not sample chemistry"
        return out
    m0 = float(wood[np.isfinite(wood)][0])
    out["m0_wood_kg"] = m0
    out["window_s"] = float(tw[-1])
    # te<p> = wood <= p % of m0 (family convention, see module docstring).
    for p in (10, 50, 90):
        te = _crossing(tw, wood, m0 * p / 100.0) if m0 > 0 else None
        out[f"te{p}_s"] = te
    for name in ("char", "inter", "tar", "syngas"):
        t, v = data[name]
        if v is not None and np.isfinite(v).any():
            # `*_end_kg` is the last sample, NOT the running maximum: the
            # material closure below divides by an increment, and using a max
            # for the solid gain double-counted the intermediate that had not
            # yet converted — the first version reported closure = 1.50 on the
            # baseline leg, which is arithmetically impossible.  With end
            # values the same leg gives 0.9889, i.e. the archived "98.9 %".
            out[f"{name}_end_kg"] = float(v[np.isfinite(v)][-1])
            out[f"{name}_peak_kg"] = float(np.nanmax(v))
    gas = 0.0
    for name in ("tar", "syngas"):
        t, v = data[name]
        if v is not None:
            gas += float(np.nanmax(v))
    out["gas_peak_kg"] = gas
    t, v = data["TS_center"]
    if v is not None and np.isfinite(v).any():
        out["TS_center_peak_K"] = float(np.nanmax(v))
    exported = 0.0
    for name in ("tar_outlet", "syngas_outlet"):
        t, v = data[name]
        if t is not None and v is not None and np.isfinite(v).any():
            cum = float(np.trapezoid(np.nan_to_num(v), t))
            out[f"{name}_cum_kg"] = cum
            exported += cum
    out["exported_cum_kg"] = exported
    # §20-style material closure: cumulative outlet export over the gas the
    # solid actually produced = (wood lost) - (solid products, at the same time).
    lost = m0 - float(wood[np.isfinite(wood)][-1])
    solid_gain = out.get("char_end_kg", 0.0) + out.get("inter_end_kg", 0.0)
    denom = lost - solid_gain
    out["wood_lost_kg"] = lost
    out["solid_gain_kg"] = solid_gain
    out["gas_produced_kg"] = denom
    out["export_closure"] = (exported / denom) if denom > 0 else None
    out["char_yield"] = (out.get("char_end_kg", 0.0) / m0) if m0 > 0 else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rows = []
    for d in args.dirs:
        p = Path(d)
        if not p.is_absolute():
            p = ROOT / p
        a = anchors(p)
        a["tag"] = p.name.replace("sampling_", "").replace("matrix_", "")
        rows.append(a)

    if args.compare:
        keys = ["m0_wood_kg", "window_s", "te10_s", "te50_s", "te90_s",
                "TS_center_peak_K", "char_end_kg", "char_yield", "inter_end_kg",
                "tar_end_kg", "gas_produced_kg", "exported_cum_kg",
                "export_closure"]
        # OpenFOAM reference anchors for this geometry, read from
        # data/reference/park_macro_tga/anchors.csv (688 K rows, verified
        # against the file, not from prose): ofax = wedge-fine
        # (m0 5.34141e-3), of3d = full3D (m0 5.42606e-3).  te10/te50 are the
        # same wood-based judgment this tool computes; char is the end yield.
        OF = {"ofax": {"te10_s": 361.7, "te50_s": 252.9, "char_yield": 0.230092},
              "of3d": {"te10_s": 369.7, "te50_s": 262.9, "char_yield": 0.230177}}
        head = [r["tag"] for r in rows]
        w = max(14, max(len(h) for h in head) + 1)
        print(f"{'anchor':20s}" + "".join(f"{h:>{w}s}" for h in head))
        for k in keys:
            line = f"{k:20s}"
            for r in rows:
                v = r.get(k)
                line += f"{('-' if v is None else (f'{v:.5g}' if isinstance(v, float) else str(v))):>{w}s}"
            print(line)
        print("\nratios vs the OF reference anchors (closer to 1.00 is better):")
        print(f"{'leg':20s}{'te10/ofax':>11s}{'te10/of3d':>11s}"
              f"{'te50/ofax':>11s}{'char/ofax':>11s}{'char/of3d':>11s}")
        for r in rows:
            def rel(k, ref):
                a, b = r.get(k), OF[ref].get(k)
                return f"{a / b:.3f}" if a and b else "-"
            print(f"{r['tag']:20s}{rel('te10_s','ofax'):>11s}{rel('te10_s','of3d'):>11s}"
                  f"{rel('te50_s','ofax'):>11s}{rel('char_yield','ofax'):>11s}"
                  f"{rel('char_yield','of3d'):>11s}")
    else:
        for r in rows:
            print(json.dumps(r, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
