#!/usr/bin/env python3
"""Summarise macro-TGA legs (Park model-3 / Zuk 2022) from their sampling dirs.

Usage:
  python scripts/compare_macro_legs.py sampling_ax_688_plic_paper [...]
  python scripts/compare_macro_legs.py --glob 'sampling_ax_*_plic_dry*'

Reads the ``*_global_integral.csv`` (inventory) and ``*_outlet_flux.csv``
(distribution-ledger flux) files written by the ``sampling`` config section and
reports conversion time, char/volatile yields normalised by the initial solid
wood mass, the species mass closure, and the centre temperature.  A wall
temperature parsed out of the directory name is matched against
``data/reference/park2010_yields.csv`` (digitised Park 2010 Figs. 10/12).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys

YIELD_REF = os.path.join("data", "reference", "park2010_yields.csv")
SOLID = ("wood_S", "intermediate_S", "char_S")
FLUID = ("tar_S", "syngas_S")
# "Y_char = 1" is an asymptotic statement, so the paper's te is read at a
# tolerance; report both so the number is not threshold-laundered.
CENTER_THRESHOLDS = (0.99, 0.999)


def _series(path: str, col: int = 1) -> dict[float, float]:
    """Column ``col`` of a sampling CSV as {t: value}; header lines start with '#'."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows = [r for r in csv.reader(open(path, encoding="utf-8")) if r and not r[0].startswith("#")]
    return {float(r[0]): float(r[col]) for r in rows[1:]}


def _park_yields() -> dict[int, tuple[float, float]] | None:
    """Digitised Park 2010 yields as {wall temp K: (char, tar)}; None if absent.

    Gas is left out: our 'syngas' inventory is not yet all escaped the sample,
    so only the two condensed-phase yields compare cleanly at intermediate times.
    """
    if not os.path.isfile(YIELD_REF):
        return None
    out = {}
    for row in csv.DictReader(open(YIELD_REF, encoding="utf-8")):
        out[int(float(row["temp_k"]))] = (float(row["char_mf"]), float(row["tar_mf"]))
    return out


def summarize(sampling_dir: str) -> dict:
    # Keep the wall temperature in the label: several temperatures sit in one
    # table, and the yield row to compare against is selected by it.
    leg = os.path.basename(sampling_dir.rstrip("/\\")).replace("sampling_ax_", "")
    wood = _series(os.path.join(sampling_dir, "wood_S_global_integral.csv"))
    w0 = wood[min(wood)]
    ts = sorted(wood)
    t_end = ts[-1]

    def te(threshold: float) -> float | None:
        return next((t for t in ts if wood[t] <= threshold * w0), None)

    inv = {c: _series(os.path.join(sampling_dir, f"{c}_global_integral.csv")) for c in SOLID + FLUID}
    end = {c: inv[c].get(t_end, inv[c][max(inv[c])]) for c in inv}
    solid_yield = sum(end[c] for c in SOLID) / w0
    closure = sum(end[c] for c in inv) / w0

    # Zuk §5.5 defines te as "the first time Y_char = 1" — i.e. the instant the
    # intermediate (Park's char1) is exhausted and char stops growing.  That is
    # NOT the wood-depletion time: k3 (char1 -> char) lags k1/k2, so te(Y_char)
    # > te(wood) by the char1 lifetime (~120 s at 688 K).  Both are reported.
    inter = inv["intermediate_S"]
    ipk = max(inter.values())
    t_pk = max(inter, key=inter.get)
    te_char = next(
        (t for t in sorted(inter) if t >= t_pk and inter[t] <= 0.10 * ipk), None,
    )

    # The paper's own diagnostic is *local*: Fig. 10 plots the solid composition
    # at the sphere centre and te is read there, so the inventory version above
    # is only a proxy.  With the centre point probes the real definition becomes
    # computable — Y_char(centre) = char / (wood + char1 + char).
    te_center = {thr: None for thr in CENTER_THRESHOLDS}
    y_char_center = None
    try:
        probes = {c: _series(os.path.join(sampling_dir, f"{c}_center_point.csv"))
                  for c in ("wood", "inter", "char")}
    except FileNotFoundError:
        probes = None
    if probes is not None:
        tc = sorted(set(probes["wood"]) & set(probes["inter"]) & set(probes["char"]))
        y_curve = {}
        for t in tc:
            tot = probes["wood"][t] + probes["inter"][t] + probes["char"][t]
            y_curve[t] = probes["char"][t] / tot if tot > 0 else 0.0
        for thr in CENTER_THRESHOLDS:
            te_center[thr] = next((t for t in tc if y_curve[t] >= thr), None)
        y_char_center = y_curve[tc[-1]] if tc else None

    ts_center = tf_center = None
    for name, key in (("TS_center_point", "ts_center"), ("TF_center_point", "tf_center")):
        try:
            s = _series(os.path.join(sampling_dir, f"{name}.csv"))
        except FileNotFoundError:
            continue
        if key == "ts_center":
            ts_center = s[max(s)]
        else:
            tf_center = s[max(s)]

    escaped = {}
    for sp in FLUID:
        try:
            flux = _series(os.path.join(sampling_dir, f"{sp.split('_')[0]}_outlet_outlet_flux.csv"))
        except FileNotFoundError:
            continue
        pts = sorted(flux)
        escaped[sp] = sum(
            0.5 * (flux[b] + flux[a]) * (b - a) for a, b in zip(pts, pts[1:])
        ) / w0

    match = re.search(r"ax_(\d{3})_plic", sampling_dir)
    return {
        "leg": leg,
        "t_end": t_end,
        "te90": te(0.10),
        "te50": te(0.50),
        "te_char": te_char,
        "te_center99": te_center.get(0.99),
        "te_center999": te_center.get(0.999),
        "y_char_center": y_char_center,
        "char": end["char_S"] / w0,
        "inter": end["intermediate_S"] / w0,
        "wood": end["wood_S"] / w0,
        "tar": end["tar_S"] / w0,
        "syngas": end["syngas_S"] / w0,
        "solid_yield": solid_yield,
        "closure": closure,
        "ts_center": ts_center,
        "tf_center": tf_center,
        "escaped": escaped,
        "wall_k": int(match.group(1)) if match else None,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="*", help="sampling_* directories (one per leg)")
    ap.add_argument("--glob", help="shell glob selecting sampling directories")
    args = ap.parse_args(argv)

    dirs = list(args.dirs)
    if args.glob:
        dirs += sorted(glob.glob(args.glob))
    if not dirs:
        ap.error("no sampling directories given (positional or --glob)")

    park = _park_yields()
    print(f"{'leg':<14} {'t_end':>6} {'te50':>6} {'te90':>6} {'teY':>5} {'tec':>6} {'tec999':>7} {'Yc_c':>6} "
          f"{'char':>6} {'inter':>6} {'tar':>6} {'syn':>6} {'Y_solid':>7} {'closure':>7} "
          f"{'TS_c':>7} {'wall':>5} {'PkCh':>5} {'PkTar':>5}")
    for d in dirs:
        try:
            r = summarize(d)
        except FileNotFoundError as e:
            print(f"{d:<14} missing: {e.filename}")
            continue
        park_y = park.get(r["wall_k"]) if park else None
        fmt = lambda v, w=6, p=0: ("-" if v is None else f"{v:{w}.{p}f}")
        print(f"{r['leg']:<14} {fmt(r['t_end'])} {fmt(r['te50'])} {fmt(r['te90'])} "
              f"{fmt(r['te_char'], 5)} "
              f"{fmt(r['te_center99'])} {fmt(r['te_center999'], 7)} "
              f"{fmt(r['y_char_center'], 6, 3)} "
              f"{fmt(r['char'], 6, 3)} {fmt(r['inter'], 6, 3)} {fmt(r['tar'], 6, 3)} "
              f"{fmt(r['syngas'], 6, 3)} {fmt(r['solid_yield'], 7, 3)} {fmt(r['closure'], 7, 3)} "
              f"{fmt(r['ts_center'], 7, 1)} {fmt(r['wall_k'])} "
              f"{fmt(park_y[0] if park_y else None, 5, 2)} "
              f"{fmt(park_y[1] if park_y else None, 5, 2)}")
    print("\nte50/te90 = global wood inventory <= 50 %/10 % of initial (this repo's historical metric).")
    print("tec99/tec999 = PAPER definition (Zuk §5.5): first time the CENTRE solid Y_char reaches "
          "0.99/0.999. Yc_c = centre Y_char at t_end. Requires wood/inter/char *_center_point probes.")
    print("teY = global char1(intermediate) <= 10 % of its own peak, the inventory proxy for tec.")
    print("OF/porousGasificationFoam: te=591 s & char 0.27 @688 K; te=280 s & char 0.17 @879 K "
          "=> compare against tec99, NOT te90.")
    print("PkCh/PkTar = Park 2010 isothermal yields at that wall temperature (digitised Figs. 10/12). "
          "Only comparable once Yc_c=1: our 'char'/'tar' are in-sample inventories, and tar that has "
          "not escaped yet cannot have cracked on into gas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
