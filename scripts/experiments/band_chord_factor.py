#!/usr/bin/env python
"""Directionally averaged absorption of a convex particle's absorbing shell.

Role:
    The band radiation book deposits on a shell of thickness `bandThickness` and takes the
    absorbed fraction as the slab value 1 - exp(-kappa*L) (one pass, normal incidence).  A
    convex particle is hit from every direction, so the chord through the shell is longer
    than L on average; this tool integrates the chord over the projected area and reports
    (a) the directional gain, (b) the mean chord in units of L and (c) the `bandPasses`
    value that reproduces that gain through the existing exponential book.
Callers:
    docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md (section 5.98) and the
    pre-registered discrimination in docs/design/acceptance_rescoping_2026-11-23.md
    section 9.  No production code calls it.
"""

from __future__ import annotations

import argparse
import math

import numpy as np


def chords(radius, thickness, n=200001):
    """Impact parameter, chord length through the absorbing shell, and the area weight."""
    b = np.linspace(0.0, radius, n)
    inner = max(radius - thickness, 0.0)
    outer = np.sqrt(np.maximum(radius ** 2 - b ** 2, 0.0))
    if inner > 0.0:
        inner_chord = np.sqrt(np.maximum(inner ** 2 - b ** 2, 0.0))
        path = np.where(b <= inner, 2.0 * (outer - inner_chord), 2.0 * outer)
    else:
        path = 2.0 * outer
    return b, path, 2.0 * np.pi * b


def directional_gain(radius, thickness, kappa, n=200001):
    """Absorbed fraction for an isotropic field hitting a sphere of the given shell."""
    b, path, weight = chords(radius, thickness, n)
    absorbed = 1.0 - np.exp(-kappa * path)
    return float(np.trapezoid(absorbed * weight, b) / (np.pi * radius ** 2)), float(
        np.trapezoid(path * weight, b) / np.trapezoid(weight, b)
    )


def equivalent_passes(gain, kappa, thickness):
    """bandPasses that reproduces `gain` through the existing 1-exp(-passes*kappa*L) book."""
    tau = kappa * thickness
    if gain <= 0.0:
        return 1.0
    if gain >= 1.0:
        return math.inf
    return -math.log(1.0 - gain) / tau


def _self_test():
    """Activity probes: thin shell shrinks the chord deficit, full absorption -> 4R/3."""
    radius = 0.0125
    # optically thin: the gain must equal kappa * <chord> (the linear regime)
    thin_gain, thin_chord = directional_gain(radius, 1.5e-3, 1.0e-3)
    assert abs(thin_gain - 1.0e-3 * thin_chord) < 1.0e-9, (thin_gain, thin_chord)
    # a convex shell always beats the normal-incidence slab book
    slab = 1.0 - math.exp(-180.0 * 1.5e-3)
    convex, _ = directional_gain(radius, 1.5e-3, 180.0)
    assert convex > 2.0 * slab, (convex, slab)
    full_gain, full_chord = directional_gain(radius, radius, 1.0e4)
    assert full_gain > 0.999, full_gain
    exact = 4.0 * radius / 3.0
    assert abs(full_chord - exact) / exact < 5.0e-3, (full_chord, exact)
    prev = 0.0
    for thickness in (1.0e-3, 1.5e-3, 2.0e-3, 3.0e-3):
        gain, _ = directional_gain(radius, thickness, 180.0)
        assert gain > prev, (thickness, gain, prev)
        prev = gain
    print(f"SELF-TEST OK: thin-shell chord={thin_chord * 1e3:.3f} mm gain={thin_gain:.6f}; "
          f"full-absorption chord={full_chord * 1e3:.4f} mm (exact 4R/3={exact * 1e3:.4f})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=float, default=0.0125, help="particle radius [m]")
    parser.add_argument("--thickness", type=float, default=1.5e-3, help="absorbing shell [m]")
    parser.add_argument("--kappa", type=float, default=180.0, help="absorption [1/m]")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    if not (0.0 < args.thickness <= args.radius):
        raise SystemExit("NO TEETH: need 0 < thickness <= radius")
    gain, chord = directional_gain(args.radius, args.thickness, args.kappa)
    slab = 1.0 - math.exp(-args.kappa * args.thickness)
    passes = equivalent_passes(gain, args.kappa, args.thickness)
    print(
        f"radius={args.radius * 1e3:.3f} mm thickness={args.thickness * 1e3:.3f} mm "
        f"kappa={args.kappa:.1f} 1/m  optical depth per pass={args.kappa * args.thickness:.4f}"
    )
    print(f"  slab (one normal pass) gain={slab:.4f}")
    print(f"  directional average   gain={gain:.4f}  mean chord={chord * 1e3:.4f} mm "
          f"({chord / args.thickness:.3f} x thickness)")
    print(f"  bandPasses reproducing the directional gain = {passes:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
