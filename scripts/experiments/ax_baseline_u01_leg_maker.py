"""Build the baseline pyrolysis family (ax, AB, BGK) from the corr legs.

Why this file exists
--------------------
The ``corr_u01`` family already carries the three account-book corrections
(dynamic viscosity, physical gas heat capacity, pore-volume capacity book) and
``DT = 2.5e-3``.  What it does NOT carry is the remaining set of
OpenFOAM-consistent transport/radiation choices, so its numbers still mix a
corrected mass book with an old radiation calibration and a constant species
diffusivity:

1. ``thermalPropertiesFluid.thermalDiff``: **unchanged** (the inherited
   ``derived`` arm).  The first cut switched it to ``Prandtl`` with
   ``Pr = 0.694`` to mirror OF's ``alphaEff = kappa/Cp``; the physics was
   right, but that arm is ~100x slower per step in this solver (measured on
   the 879 K leg: 100 steps = 16.5 s with ``derived`` vs 104.6 s with
   ``Prandtl``) because the memoised substep book cannot bound a
   temperature-dependent alpha.  ``derived`` already reproduces OF's alpha to
   -2.5 %/+0.7 % at 879/736 K, so nothing physical is lost; the Prandtl cost is
   filed as a performance defect, not a modelling choice.
2. ``*diffusitivity``: the old constants (1e-5 and 1.15e-4) -> the ``Sc = 1``
   value at the leg temperature, ``D = nu_OF(T)``.  OF's species equation is
   ``-laplacian(muEff, Yi)``, i.e. ``rho*D = mu`` and ``Sc == 1``; the old
   constant D was 10.7x too slow at 879 K.  ``type: Schmidt`` in ``LBM_ax``
   needs per-species viscosity records and raises without them, and a per-cell
   Sc = 1 needs a kernel branch that does not exist yet, so the closest
   faithful expression is one constant D frozen at the plateau temperature
   where the reaction zone sits.
3. ``emissivity``: 0.54 (fitted on the old lattice capacity book) -> 0.2366, the
   surface-absorptivity equivalent of OF's P1 ``borderAs = 180 1/m`` over
   ``borderL = 1.5e-3 m`` (``1 - exp(-0.27)``). decision: do not fit
   epsilon, use the OF-equivalent value (the fitted number had been absorbing
   the late-time pyrolysis defect).

Everything else is inherited verbatim from ``corr_u01``: Park M3 kinetics
(identical to OF ``solidReactions``), solid bulk k/Cp (0.2046/1800,
0.0936/1054), ``darcy 6e10`` on the darcy-high lane, inlet 0.010 m/s, NASA7
mass-basis cp, ``capacityDensity: physical``, ``fluidCapacityVolumetric: true``,
``DX = 1e-3``, ``DT = 2.5e-3``.

Usage
-----
    python scripts/experiments/ax_baseline_u01_leg_maker.py           # write
    python scripts/experiments/ax_baseline_u01_leg_maker.py --check   # idempotent
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "benchmarks" / "park3_ax" / "corr_u01_2026-10-24"
DST = ROOT / "benchmarks" / "park3_ax" / "baseline_u01_2026-10-24"
LEVELS = (633, 688, 736, 783, 831, 879)
END_TIME = {633: 1500.0, 688: 1200.0, 736: 800.0, 783: 800.0, 831: 600.0, 879: 500.0}

PR = 0.694
EPSILON_OF = 0.2366

# OF ``const/thermo.compressibleGas``: Sutherland ``As 1.67212e-06; Ts 170.672;``
# (dynamic, Pa s) on every species with molWeight 28.0134, N2-like.
SUTHERLAND_AS = 1.67212e-06
SUTHERLAND_TS = 170.672
R_GAS = 8.314462618 / 0.0280134  # 296.8031 J/(kg K)
P0 = 101325.0


def nu_of(temp: float) -> float:
    """OF kinematic viscosity at ``temp``: nu = mu(T)/rho with rho = P0/(R T)."""
    mu = SUTHERLAND_AS * temp**1.5 / (temp + SUTHERLAND_TS)
    rho = P0 / (R_GAS * temp)
    return mu / rho


def replace_once(text: str, old: str, new: str, what: str) -> str:
    hits = text.count(old)
    if hits != 1:
        raise SystemExit(f"anchor {what!r}: expected 1 hit, found {hits}")
    return text.replace(old, new, 1)


def replace_many(text: str, old: str, new: str, what: str, least: int = 1) -> str:
    hits = text.count(old)
    if hits < least:
        raise SystemExit(f"anchor {what!r}: expected >= {least} hits, found {hits}")
    return text.replace(old, new)


def build(level: int) -> str:
    src = SRC / f"ax_T{level}_corr_u01.yaml"
    text = src.read_text(encoding="utf-8")
    old_name = f"ax_T{level}_corr_u01"
    new_name = f"ax_T{level}_baseline_u01"

    # --- identity + output paths -------------------------------------------
    text = replace_many(text, old_name, new_name, "name/paths", least=5)

    # --- 1. thermal diffusion: keep the inherited ``derived`` arm. -----------
    #: the first cut of this family switched the fluid channel to
    # ``Prandtl`` (alpha = nu/Pr).  The physics was fine but the armed model is
    # ~100x slower per step in this solver (measured: 100 steps of the 879 K
    # leg = 16.5 s with ``derived`` vs 104.6 s with ``Prandtl``; the memoised
    # substep book cannot bound a temperature-dependent alpha and falls back to
    # a per-step host recompute).  ``derived`` already reproduces OF's alpha to
    # -2.5 %/+0.7 % at 879/736 K, so nothing physical is lost by keeping it.
    # The Prandtl cost is filed as a performance defect, not a modelling choice.

    # --- 2. species diffusivity: Sc = 1 value at the leg temperature ---------
    # OF solves ``-laplacian(muEff, Yi)``, i.e. rho*D = mu and Sc == 1, so
    # D = nu(T).  The ax scalar-diffusivity channel can only take one constant
    # D per species (``type: Schmidt`` needs per-species viscosity records and
    # ``LBM_ax`` raises without them; a per-cell Sc = 1 needs a kernel branch
    # that does not exist yet).  We therefore freeze D at the leg's plateau
    # temperature, which is where the reaction zone sits.
    d_of = nu_of(level)
    for value, tag in (("1e-5", "1e-5"), ("1.15e-4", "H2O 1.15e-4")):
        old = f"      diffusitivity:\n        type: constant\n        value: {value}"
        new = (
            "      diffusitivity:\n"
            "        type: constant\n"
            f"        value: {d_of:.6e}   # Sc = 1 at T = {float(level):.1f} K: "
            "D = nu_OF(T) = mu(T)*R*T/P0"
        )
        text = replace_many(text, old, new, f"species diffusivity {tag}")

    # --- 3. emissivity: OF-equivalent surface absorptivity -------------------
    text = replace_once(
        text,
        "      emissivity: 0.54",
        f"      emissivity: {EPSILON_OF}",
        "emissivity 0.54 -> OF equivalent",
    )

    # --- header note --------------------------------------------------------
    banner = (
        "# ============================================================================\n"
        f"# BASELINE 2026-10-24 (ax + AB + BGK): {new_name}\n"
        "# ----------------------------------------------------------------------------\n"
        "# Frozen reference family for future iterations.  Relative to corr_u01:\n"
        "#   1. thermalPropertiesFluid.thermalDiff: unchanged (inherited derived).\n"
        "#      Prandtl (Pr = 0.694) reproduces OF's alpha too, but costs ~100x per\n"
        "#      step in this solver; derived already lands within -2.5 %/+0.7 % of\n"
        "#      OF at 879/736 K.\n"
        "#   2. species diffusitivity: the old constants (1e-5 / 1.15e-4) -> the\n"
        "#      Sc = 1 value at this leg's temperature, D = nu_OF(T) [m2/s]\n"
        "#      (OF YEqn.H: laplacian(muEff, Yi) => rho*D = mu, i.e. Sc == 1).\n"
        "#      One constant D per species is the closest the ax channel can\n"
        "#      express; a per-cell Sc = 1 needs a kernel branch (ticket).\n"
        f"#   3. emissivity: 0.54 (fitted) -> {EPSILON_OF} = 1 - exp(-borderAs*borderL)\n"
        "#      of the OF P1 case (borderAs = 180 1/m, borderL = 1.5e-3 m).\n"
        "# Inherited verbatim: Park M3 kinetics (== OF solidReactions), solid bulk\n"
        "# k/Cp 0.2046/1800 and 0.0936/1054, darcy 6e10 (== OF Df) on the darcy-high\n"
        "# lane, inlet 0.010 m/s (== OF save<Level>/U), NASA7 mass-basis cp,\n"
        "# capacityDensity: physical, fluidCapacityVolumetric: true, DX 1e-3, DT 2.5e-3.\n"
        "# Do NOT re-fit epsilon against the experiment on this family: the\n"
        "# arithmetic books are the reference, the radiation model is a\n"
        "# surface-equivalent of OF's volumetric P1, not a calibrated knob.\n"
        "# ============================================================================\n"
    )
    return banner + text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare against disk, write nothing")
    args = ap.parse_args(argv)

    DST.mkdir(parents=True, exist_ok=True)
    failures = 0
    for level in LEVELS:
        text = build(level)
        target = DST / f"ax_T{level}_baseline_u01.yaml"
        if args.check:
            if not target.exists():
                print(f"T{level}: MISSING {target.name}")
                failures += 1
                continue
            same = target.read_text(encoding="utf-8") == text
            print(f"T{level}: {'OK' if same else 'STALE'}")
            failures += 0 if same else 1
        else:
            target.write_text(text, encoding="utf-8", newline="\n")
            print(f"T{level}: wrote {target.relative_to(ROOT)} ({len(text.splitlines())} lines)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
