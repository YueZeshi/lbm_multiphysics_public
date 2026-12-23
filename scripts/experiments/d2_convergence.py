"""Role: judge the D2 mesh-convergence pre-registration (design doc Sec 6) from
per-leg sampling CSVs and print PASS / PARTIAL / H-BAND-REJECTED / VOID.

Callers: nothing in src/ imports this; it is an evidence instrument run by hand,
e.g. `python scripts/experiments/d2_convergence.py --leg d10=runs/_fv783/T783:1.0
--leg d08=runs/_fv783dx08/T783:0.80 --leg d066=runs/_fv783dx066/T783:0.66
--time 150`.

The observables are the ones written down before the legs ran
(`docs/design/acceptance_rescoping_2026-11-23.md` Sec 6.1): X, TS_surface,
TS_center and the surface deficit d = T_furnace - TS_surface. The verdicts are
the pre-registered ones (Sec 6.3) and are printed together with the numbers that
decide them, so the arithmetic can be checked without opening the CSVs.
X uses the first row of wood_S_global_integral.csv as its t0 baseline.
NO TEETH (exit 2) when fewer than two legs are readable or two legs share a dx.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys

FURNACE = 783.0
AX_DEFICIT = 149.800
RICHARDSON_TOL = 30.0
BAND_REJECT_DK = 10.0
PARTIAL_MAX_DEFICIT = 200.0


def _read(path: pathlib.Path) -> tuple[list[float], list[float]]:
    rows = [r for r in csv.reader(path.read_text(encoding="utf-8").splitlines())
            if r and not r[0].lstrip().startswith("#")]
    if len(rows) < 2:
        raise SystemExit(f"NO TEETH: {path} holds no data rows")
    times, vals = [], []
    for r in rows[1:]:
        try:
            times.append(float(r[0]))
            vals.append(float(r[1]))
        except (ValueError, IndexError) as exc:
            raise SystemExit(f"NO TEETH: unparsable row {r!r} in {path} ({exc})")
    return times, vals


def _find(directory: pathlib.Path, stem: str) -> pathlib.Path:
    direct = directory / stem
    if direct.is_file():
        return direct
    hits = sorted(directory.glob(f"*/{stem}"))
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"NO TEETH: {stem} not found under {directory}")


def _at(times: list[float], vals: list[float], t: float, tol: float) -> float:
    best, dist = None, float("inf")
    for tt, vv in zip(times, vals):
        if abs(tt - t) < dist:
            best, dist = vv, abs(tt - t)
    if best is None or dist > tol:
        raise SystemExit(
            f"NO TEETH: no sample within {tol:g} s of t={t:g} (closest {dist:g} s)")
    return best


def _leg(spec: str, t: float, tol: float, tamb: float) -> dict[str, float | str]:
    label, _, rest = spec.partition("=")
    if not rest:
        raise SystemExit(f"--leg needs LABEL=DIR:DX_MM, got {spec!r}")
    directory, _, dx_text = rest.rpartition(":")
    if not dx_text or not dx_text.replace(".", "", 1).isdigit():
        raise SystemExit(
            f"--leg {label}: missing :DX_MM (dx is what the verdicts order by)")
    root = pathlib.Path(directory)
    if not root.is_dir():
        raise SystemExit(f"NO TEETH: {root} is not a directory")
    ts = _at(*_read(_find(root, "TS_surface_point.csv")), t, tol)
    tc = _at(*_read(_find(root, "TS_center_point.csv")), t, tol)
    ft, fv = _read(_find(root, "wood_S_global_integral.csv"))
    w_t = _at(ft, fv, t, tol)
    w0 = fv[0]
    if not w0:
        raise SystemExit(f"NO TEETH: {root} has a zero wood baseline")
    return {"label": label, "dx": float(dx_text), "ts": ts, "tc": tc,
            "x": 100.0 * (1.0 - w_t / w0), "d": tamb - ts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    help="LABEL=DIR:DX_MM; repeat for each mesh")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--tamb", type=float, default=FURNACE)
    ap.add_argument("--ax-deficit", type=float, default=AX_DEFICIT)
    ap.add_argument("--richardson-tol", type=float, default=RICHARDSON_TOL)
    args = ap.parse_args(argv)

    legs = [_leg(s, args.time, args.tol, args.tamb) for s in args.leg]
    legs.sort(key=lambda L: -L["dx"])  # coarsest first: legs[0] is 1.0 mm
    for L in legs:
        print(f"LEG {L['label']:>6s} dx={L['dx']:.3f} mm t={args.time:g} s "
              f"X={L['x']:7.3f} % TS_surface={L['ts']:8.3f} K "
              f"TS_center={L['tc']:8.3f} K deficit={L['d']:8.3f} K")

    dxs = [L["dx"] for L in legs]
    if len(set(dxs)) != len(dxs):
        print("NO TEETH: two legs share a dx, nothing to converge on")
        return 2
    if len(legs) < 2:
        print("NO TEETH: need at least two meshes")
        return 2
    if any(not math.isfinite(float(L["x"])) or float(L["x"]) < 0.0 for L in legs):
        print("VOID: a leg reports a non-finite or negative X "
              "(design doc Sec 6.3 rule 5)")
        return 3

    coarse, fine = legs[-2], legs[-1]
    r = float(fine["dx"]) / float(coarse["dx"])
    r3 = r ** 3
    if abs(1.0 - r3) < 1e-9:
        print("NO TEETH: meshes are too close for a Richardson extrapolation")
        return 2
    d2, d3 = float(coarse["d"]), float(fine["d"])
    d_ext = d3 + (d3 - d2) * r3 / (1.0 - r3)
    print(f"RICHARDSON dx={fine['dx']:.3f}/{coarse['dx']:.3f} mm r={r:.4f} "
          f"d_fine={d3:.3f} d_coarse={d2:.3f} d_ext={d_ext:.3f} K")
    gap = abs(d_ext - args.ax_deficit)
    print(f"  |d_ext - ax({args.ax_deficit:.3f})| = {gap:.3f} K "
          f"(tol {args.richardson_tol:g} K)")
    span = abs(d3 - float(legs[0]["d"]))
    print(f"  deficit span across {len(legs)} meshes = {span:.3f} K "
          f"(band-reject threshold {BAND_REJECT_DK:g} K)")
    if span < BAND_REJECT_DK:
        print("VERDICT H-BAND-REJECTED: the deficit does not move with dx; the "
              "throughflow-topology attribution stands (Sec 6.3 rule 4)")
        return 0
    if gap <= args.richardson_tol:
        print("VERDICT D2-PASS: extrapolated deficit meets the ax deficit; C1/C3 "
              "may be rebuilt on D2 (Sec 6.3 rule 2)")
        return 0
    if d3 < PARTIAL_MAX_DEFICIT and d3 < float(legs[0]["d"]):
        print("VERDICT D2-PARTIAL: the mesh explains part of the deficit, topology "
              "stays the main cause; D1/D3 remain primary (Sec 6.3 rule 3)")
        return 0
    print("VERDICT D2-FAIL: neither mesh convergence nor topology alone explains "
          "the deficit; escalate to OI-20 bookkeeping (Sec 6.3)")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as exc:
        # SystemExit("message") would exit 1; NO TEETH must be its own code.
        if isinstance(exc.code, str):
            print(exc.code)
            sys.exit(2)
        raise
