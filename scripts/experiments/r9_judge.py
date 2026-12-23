"""Role: judge the R9 arm of design 8.76 - 879 K ax with the dose raised to the GA level.

Sign conventions: d = ours - reference for R9-P4 (both the of3d and the ofax column),
and DELTA = arm - base for the refutation legs; both are printed alongside the
numbers so no reader has to guess which way a sign runs.

Callers: docs/design/acceptance_rescoping_2026-11-23.md 8.76.5 / 8.77.6,
         docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.207 / 5.213,
         tests/core/test_arm_judge_teeth.py.

Arithmetic: d = ours - reference.  The R9 leg is ax 1.0 mm at 879 K with
bandPasses 3.25 -> 12.5 on top of the same 1.5 mm / 180 1/m band, i.e. the gain
goes 1 - (1 - s)^3.25 = 0.5844 to 1 - (1 - s)^12.5 = 0.9658 with
s = 1 - exp(-180 * 1.5e-3) = 0.23660.  The OF 4 sigma border model is equivalent
to 0.946 (audit 5.159), so R9 is the first 879 K leg whose dose matches.

Criteria (8.76.3):
  R9-P0  the config carries bandPasses 12.5 and the gain recomputed from that same
         config lands in 0.966 +- 0.003
  R9-P1  surface at 150 s in [835, 875] K
  R9-P2  X_wood >= 70 %
  R9-P3  record centre / mid / char
  R9-P4  record the distance to both 879 K references (of3d and ofax; 8.77.6 makes
         ofax the primary column at 879 K because of3d's surface violates the wall)
Refutation legs:
  A  |surface - 799.055| <= 10 K -> the dose is not the lever at 879 K
  B  X_wood > 88.6 %            -> the dose overshoots
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ref_shape_judge import read_sampling  # noqa: E402

REF_OF3D = {"surface": 887.5574, "centre": 597.3964, "x_wood": 85.628, "char": 17.425}
REF_OFAX = {"surface": 666.2246, "centre": 574.3128, "mid": 594.5360, "x_wood": 74.4102, "char": 16.829}
BASE_SURF = 799.055
BASE_X_WOOD = 62.19
GAIN_TARGET = 0.966
GAIN_TOL = 0.003
SURF_LO = 835.0
SURF_HI = 875.0
X_WOOD_MIN = 70.0
LEG_A_K = 10.0
LEG_B_PCT = 88.6


def no_teeth(message):
    print(f"NO TEETH: {message}")
    sys.exit(2)


def find_csv(base, name):
    base = Path(base)
    direct = base / name
    if direct.exists():
        return direct
    nested = sorted(base.glob("*/" + name))
    return nested[0] if nested else direct


def value_at(base, name, t, tol):
    series = read_sampling(find_csv(base, name))
    if not series:
        return None
    best = min(series, key=lambda pair: abs(pair[0] - t))
    if abs(best[0] - t) > tol:
        return None
    return float(best[1])


def read_cfg(cfg_path):
    text = io.open(cfg_path, encoding="utf-8").read()
    out = {}
    for key in ("bandThickness", "bandAbsorption", "bandPasses"):
        for ln in text.splitlines():
            stripped = ln.strip()
            if stripped.startswith(key + ":"):
                out[key] = float(stripped.split(":", 1)[1].split("#")[0].strip())
                break
    return out


def gain_of(cfg):
    thick = cfg.get("bandThickness")
    absorb = cfg.get("bandAbsorption")
    passes = cfg.get("bandPasses")
    if None in (thick, absorb, passes):
        return None, None
    single = 1.0 - math.exp(-absorb * thick)
    return single, 1.0 - (1.0 - single) ** passes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leg", default="runs/_r9ax")
    ap.add_argument("--config", default="configs/park6_3d_2026-11-01/parity/T879_r9_ax150_fv_dx1p0_dt125.yaml")
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--tol", type=float, default=0.6)
    args = ap.parse_args(argv)

    cfg = read_cfg(args.config)
    single, gain = gain_of(cfg)
    if gain is None:
        no_teeth(f"config {args.config} does not carry bandThickness/bandAbsorption/bandPasses")
    surf = value_at(args.leg, "TS_surface_point.csv", args.t, args.tol)
    cent = value_at(args.leg, "TS_center_point.csv", args.t, args.tol)
    mid = value_at(args.leg, "TS_mid_point.csv", args.t, args.tol)
    wood0 = value_at(args.leg, "wood_S_global_integral.csv", 0.0, args.tol)
    wood = value_at(args.leg, "wood_S_global_integral.csv", args.t, args.tol)
    char = value_at(args.leg, "char_S_global_integral.csv", args.t, args.tol)
    if surf is None or cent is None or wood is None or wood0 in (None, 0.0):
        no_teeth(f"sampler {args.leg} does not reach t = {args.t:.0f} s (surface {surf}, centre {cent})")
    x_wood = 100.0 * (1.0 - wood / wood0)
    char_pct = 100.0 * char / wood0 if char is not None else None

    print(f"R9 leg {args.leg}: band {cfg['bandThickness']:.4g} m / {cfg['bandAbsorption']:.4g} 1/m"
          f" / {cfg['bandPasses']:.3g} passes")
    print(f"single-pass absorption {single:.5f} -> gain {gain:.5f} (OF 4 sigma equivalent 0.946, audit 5.159)")
    print(f"t = {args.t:.0f} s: surface {surf:.3f} K / centre {cent:.3f} K"
          + (f" / mid {mid:.3f} K" if mid is not None else ""))
    print(f"           X_wood {x_wood:.3f} %" + (f" / char {char_pct:.3f} %" if char_pct is not None else ""))
    print(f"d vs of3d: surface {surf - REF_OF3D['surface']:+.3f} / centre {cent - REF_OF3D['centre']:+.3f}"
          f" / X_wood {x_wood - REF_OF3D['x_wood']:+.3f} pp  (of3d surface violates the 879 K wall, 5.209)")
    print(f"d vs ofax: surface {surf - REF_OFAX['surface']:+.3f} / centre {cent - REF_OFAX['centre']:+.3f}"
          f" / X_wood {x_wood - REF_OFAX['x_wood']:+.3f} pp  (primary column at 879 K, 8.77.6)")

    p0 = abs(cfg.get("bandPasses", 0.0) - 12.5) < 1e-9 and abs(gain - GAIN_TARGET) <= GAIN_TOL
    p1 = SURF_LO <= surf <= SURF_HI
    p2 = x_wood >= X_WOOD_MIN
    print("")
    print(f"R9-P0 {'PASS' if p0 else 'FAIL'} (bandPasses {cfg.get('bandPasses')}, gain {gain:.4f} vs {GAIN_TARGET} +- {GAIN_TOL})")
    print(f"R9-P1 {'PASS' if p1 else 'FAIL'} (surface {surf:.3f} in [{SURF_LO:.0f}, {SURF_HI:.0f}] K)")
    print(f"R9-P2 {'PASS' if p2 else 'FAIL'} (X_wood {x_wood:.2f} >= {X_WOOD_MIN:.0f} %)")
    char_txt = f"{char_pct:.3f} %" if char_pct is not None else "unknown"
    mid_txt = f"{mid:.3f} K" if mid is not None else "n/a (ax sampler has no mid probe)"
    print(f"R9-P3 RECORD centre {cent:.3f} K, mid {mid_txt}, char {char_txt}")

    leg_a = abs(surf - BASE_SURF) <= LEG_A_K
    leg_b = x_wood > LEG_B_PCT
    print("")
    print(f"refutation A (|surface - {BASE_SURF:.3f}| {abs(surf - BASE_SURF):.3f} <= {LEG_A_K:.0f}):"
          f" {'TRIGGERED' if leg_a else 'clear'}")
    print(f"refutation B (X_wood {x_wood:.2f} > {LEG_B_PCT}): {'TRIGGERED' if leg_b else 'clear'}")
    verdict = "NOT CONFIRMED" if leg_a else ("OVERSHOOT" if leg_b else "CONFIRMED")
    print(f"VERDICT {verdict}")
    return 0 if (p0 and p1) else 1


if __name__ == "__main__":
    sys.exit(main())