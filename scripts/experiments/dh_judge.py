"""Role: judge the deltaH arm of design 8.74 (reference reaction enthalpies, k untouched).

Callers: docs/design/acceptance_rescoping_2026-11-23.md 8.74.4,
         docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.212,
         tests/core/test_arm_judge_teeth.py (static contract only).

Arithmetic: d = ours - reference for the surface legs against the 783 K OF
reference; DELTA = arm - base (both in K, arm minus base). Surface is cb_judge.surface_point
(equatorial nearest solid cell at r = 12.2 mm, the primary convention of 8.24.1);
centre is the TS_center_point.csv probe of each leg.
Criteria (8.74.3):
  DH-P0  the arm changes only the three deltaH lines + name + four paths, AND the
         20 s TS field is bitwise identical to co05 (no chemistry before ~60 s)
  DH-P1  |d20| <= 0.5 K
  DH-P2  |d50| <= 1.5 K
  DH-P3  record 150 s surface / centre / X_mass with direction
  DH-P4  record char / m0 against the reference 14.35 %
Refutation legs:
  A  20 s not bitwise identical -> the arm is contaminated (or 5.194 is wrong)
  B  |d_centre(150)| > 10 K    -> the enthalpy axis cannot stand alone
  C  |dX_mass| > 3 pp          -> selectivity moves with enthalpy, must move with k
"""

from __future__ import annotations

import argparse
import difflib
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cb_judge  # noqa: E402
from field_bitwise_diff import load_scalar  # noqa: E402
from ref_shape_judge import center_csv, frame_root, read_sampling  # noqa: E402
from surface_depth_profile import find_frame, parse_leg  # noqa: E402

REF_CENTRE = 532.08
REF_X_MASS = cb_judge.REF_X_MASS_PP
REF_CHAR_PCT = 14.348
D20_K = 0.5
D50_K = 1.5
CENTRE_K = 10.0
XMASS_PP = 3.0

ALLOWED_PREFIXES = ("name:", "path:", "output_dir:")
DELTAH_TOKENS = ("deltaH: 110000", "deltaH: 80000", "deltaH: 0.0", "deltaH: -210000")


def no_teeth(message):
    print(f"NO TEETH: {message}")
    sys.exit(2)


def char_pct(base):
    """char mass at the last sample, as % of the leg t = 0 wood mass."""
    base = Path(base)
    wood = base / "wood_S_global_integral.csv"
    char = base / "char_S_global_integral.csv"
    if not wood.exists() or not char.exists():
        return None
    series = {}
    for name, path in (("wood", wood), ("char", char)):
        rows = [ln for ln in io.open(path, encoding="utf-8", errors="replace").read().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        pairs = []
        for ln in rows[1:]:
            parts = ln.split(",")
            try:
                pairs.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue
        if not pairs:
            return None
        series[name] = sorted(pairs)
    m0 = series["wood"][0][1]
    if m0 <= 0:
        return None
    return 100.0 * series["char"][-1][1] / m0


def centre_at(base, t, tol):
    """Centre probe temperature at t, from the leg sampler (physical K)."""
    series = read_sampling(center_csv(base))
    if not series:
        return None
    best = min(series, key=lambda pair: abs(pair[0] - t))
    if abs(best[0] - t) > tol:
        return None
    return float(best[1])


def config_diff(arm_path, base_path):
    a = io.open(arm_path, encoding="utf-8").read().splitlines()
    b = io.open(base_path, encoding="utf-8").read().splitlines()
    return [ln for ln in difflib.unified_diff(b, a, "base", "arm", n=0, lineterm="")
            if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]


def judge_surgery(arm_path, base_path):
    changes = config_diff(arm_path, base_path)
    outside = []
    added = [ln for ln in changes if ln.startswith("+")]
    for ln in added:
        body = ln[1:].strip()
        if body.startswith(ALLOWED_PREFIXES):
            continue
        if any(tok in body for tok in DELTAH_TOKENS):
            continue
        outside.append(ln)
    print(f"surgery: {len(changes)} changed lines ({len(added)} added), {len(outside)} outside the allowed set")
    for ln in outside[:12]:
        print(f"    {ln}")
    return len(outside) == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default="DH=runs/_dh:3d:1e-3:2.5e-3")
    ap.add_argument("--base", default="CO5=runs/_co05:3d:1e-3:2.5e-3")
    ap.add_argument("--sampling", action="append", default=None,
                    help="LABEL=DIR (sampler directory holding *_S_global_integral.csv)")
    ap.add_argument("--config", default="configs/park6_3d_2026-11-01/parity/T783_dh_ref_3d150_fv.yaml")
    ap.add_argument("--base-config", default="configs/park6_3d_2026-11-01/parity/T783_co05_3d150_fv.yaml")
    ap.add_argument("--tol", type=float, default=0.6)
    ap.add_argument("--centre-z", type=float, default=0.150)
    args = ap.parse_args(argv)

    arm = parse_leg(args.arm)
    base = parse_leg(args.base)
    if arm["fmt"] != "3d" or base["fmt"] != "3d":
        no_teeth("this judge is 3D only")
    if abs(arm["dx"] - base["dx"]) > 1e-12:
        no_teeth(f"dx differs: {arm['dx']} vs {base['dx']}")

    sampling = {}
    for spec in args.sampling or []:
        label, _, path = spec.partition("=")
        sampling[label.strip()] = path.strip()
    arm_sampler = sampling.get(arm["label"], str(Path(arm["dir"]) / "T783"))
    base_sampler = sampling.get(base["label"], str(Path(base["dir"]) / "T783"))

    try:
        pa, _ = find_frame(frame_root(arm), 20.0, arm["dt"], args.tol)
        pb, _ = find_frame(frame_root(base), 20.0, base["dt"], args.tol)
    except SystemExit:
        no_teeth("no 20 s frame in one of the legs")
    _ka, a20 = load_scalar(pa, "TS")
    _kb, b20 = load_scalar(pb, "TS")
    bit = float(np.abs(a20 - b20).max())
    nonzero = int(np.count_nonzero(a20 - b20))

    d = {}
    for t, key in ((20.0, "d20"), (50.0, "d50"), (150.0, "d150")):
        sa = cb_judge.surface_point(arm, t, args)
        sb = cb_judge.surface_point(base, t, args)
        if sa is None or sb is None:
            no_teeth(f"surface missing at t = {t:.0f} s (arm {sa}, base {sb})")
        d[key] = sa - sb
    c_arm = centre_at(arm_sampler, 150.0, args.tol)
    c_base = centre_at(base_sampler, 150.0, args.tol)
    if c_arm is None or c_base is None:
        no_teeth(f"centre probe missing at 150 s (arm {c_arm}, base {c_base})")
    d["centre"] = c_arm - c_base

    ma = cb_judge.frame_mass(arm, 150.0, args)[0]
    mb = cb_judge.frame_mass(base, 150.0, args)[0]
    m0a = cb_judge.frame_mass(arm, 0.0, args)[0]
    m0b = cb_judge.frame_mass(base, 0.0, args)[0]
    if None in (ma, mb, m0a, m0b):
        no_teeth("solid mass missing at 0 s or 150 s")
    xa = 100.0 * (1.0 - ma / m0a)
    xb = 100.0 * (1.0 - mb / m0b)
    d["x_mass"] = xa - xb

    ca = char_pct(arm_sampler)
    cb_ = char_pct(base_sampler)

    print(f"legs: {arm['label']} {arm['dir']} vs {base['label']} {base['dir']}  dx {arm['dx']:.1e} m")
    print(f"DELTA = arm - base: d20 {d['d20']:+.3f} / d50 {d['d50']:+.3f} / d150 {d['d150']:+.3f} K")
    print(f"                    centre {d['centre']:+.3f} K / X_mass {d['x_mass']:+.3f} pp"
          f" (arm {xa:.3f} %, base {xb:.3f} %, reference {REF_X_MASS:.2f} %)")
    print(f"                    centre arm {c_arm:.3f} K vs reference {REF_CENTRE:.2f} K")
    if ca is not None and cb_ is not None:
        print(f"char % of m0: arm {ca:.3f} / base {cb_:.3f} (reference {REF_CHAR_PCT:.3f})")
    else:
        print("char % of m0: not readable from the sampler (P4 recorded as UNKNOWN)")
    print(f"20 s bitwise: max|dTS| = {bit:.6e} over {nonzero} cells")

    ok_surgery = judge_surgery(args.config, args.base_config)
    p0 = ok_surgery and bit == 0.0
    p1 = abs(d["d20"]) <= D20_K
    p2 = abs(d["d50"]) <= D50_K
    print("")
    print(f"DH-P0 {'PASS' if p0 else 'FAIL'} (surgery {ok_surgery}, bitwise {bit == 0.0})")
    print(f"DH-P1 {'PASS' if p1 else 'FAIL'} (|d20| {abs(d['d20']):.3f} <= {D20_K} K)")
    print(f"DH-P2 {'PASS' if p2 else 'FAIL'} (|d50| {abs(d['d50']):.3f} <= {D50_K} K)")
    print(f"DH-P3 RECORD d150 {d['d150']:+.3f} K, centre {d['centre']:+.3f} K, X_mass {d['x_mass']:+.3f} pp")
    char_txt = f"{ca:.3f} %" if ca is not None else "unknown"
    gap_txt = f"{ca - REF_CHAR_PCT:+.3f} pp" if ca is not None else "n/a"
    print(f"DH-P4 RECORD char {char_txt} (reference {REF_CHAR_PCT:.3f} %, gap {gap_txt})")

    leg_a = not p0
    leg_b = abs(d["centre"]) > CENTRE_K
    leg_c = abs(d["x_mass"]) > XMASS_PP
    print("")
    print(f"refutation A (20 s bitwise): {'TRIGGERED' if leg_a else 'clear'}")
    print(f"refutation B (|d_centre| {abs(d['centre']):.3f} > {CENTRE_K}): {'TRIGGERED' if leg_b else 'clear'}")
    print(f"refutation C (|dX_mass| {abs(d['x_mass']):.3f} > {XMASS_PP}): {'TRIGGERED' if leg_c else 'clear'}")
    verdict = "CONTAMINATED" if leg_a else ("COUPLED" if (leg_b or leg_c) else "ISOLATED")
    print(f"VERDICT {verdict}")
    return 0 if p0 else 1


if __name__ == "__main__":
    sys.exit(main())