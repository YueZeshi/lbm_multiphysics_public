"""Role:
    Map particle diameter (and an optional morphology aspect ratio) to a 2D packing occupancy.
Callers:
    scripts/experiments/generate_packed_bed_particle_size_variants.py and its gate.

Why this exists
---------------
Monodisperse-disk RSA is scale invariant: changing the diameter alone does not change the
attainable projected fraction.  Any diameter or shape dependence is therefore an EMPIRICAL
stand-in for what the idealised disk model omits -- interparticle friction, agglomeration,
polydispersity, surface roughness and particle morphology.  The models here are explicit,
parameterised hypotheses meant to be calibrated against measured packings; they are not
derived from the disk geometry.  With the neutral defaults (``matched``, exponent 0,
aspect exponent 0) the previous matched-fraction behaviour is reproduced exactly.
"""
from __future__ import annotations

import math

# Practical RSA ceiling used by the disk generators (random_disk_rsa.py / _disk_packing.py).
RSA_PRACTICAL_MAX = 0.38
MIN_PROJECTED_FRACTION = 0.02


def _validate_fraction(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive finite")
    return value


def _interp_loglog(table: list[tuple[float, float]], diameter_m: float) -> float:
    """Piecewise log-log interpolation of projected fraction against diameter.

    Outside the tabulated diameter range this raises instead of extrapolating: an
    uncalibrated extrapolation would silently invent packing behaviour.
    """
    points = sorted((_validate_fraction(d, "table diameter"), _validate_fraction(f, "table fraction")) for d, f in table)
    if len(points) < 2:
        raise ValueError("porosity table needs at least two diameter/fraction points")
    for (d0, _), (d1, _) in zip(points[:-1], points[1:]):
        if d1 <= d0:
            raise ValueError("porosity table diameters must be strictly increasing")
    if not points[0][0] <= diameter_m <= points[-1][0]:
        raise ValueError(
            f"diameter {diameter_m:g} m is outside the calibrated table "
            f"[{points[0][0]:g}, {points[-1][0]:g}] m; extend the table instead of extrapolating"
        )
    for (d0, f0), (d1, f1) in zip(points[:-1], points[1:]):
        if diameter_m <= d1:
            w = (math.log(diameter_m) - math.log(d0)) / (math.log(d1) - math.log(d0))
            return math.exp(math.log(f0) + w * (math.log(f1) - math.log(f0)))
    return points[-1][1]


def projected_fraction(diameter_m: float, *, reference_diameter_m: float, reference_fraction: float,
                       model: str = "matched", exponent: float = 0.0,
                       table: list[tuple[float, float]] | None = None,
                       aspect_ratio: float = 1.0, aspect_exponent: float = 0.0,
                       maximum: float = RSA_PRACTICAL_MAX,
                       minimum: float = MIN_PROJECTED_FRACTION) -> float:
    """Target 2D projected (solid area) fraction for a diameter and morphology descriptor.

    Parameters
    ----------
    diameter_m : particle diameter [m].
    reference_diameter_m, reference_fraction : the packing the model is anchored to.
    model : ``matched`` (scale-invariant reference), ``power`` (O = O_ref (d_ref/d)**exponent)
        or ``table`` (log-log interpolation of measured diameter/fraction points).
    exponent : power-model exponent; >0 makes smaller particles denser, 0 is neutral.
    table : measured ``[(diameter_m, projected_fraction), ...]`` for ``model='table'``.
    aspect_ratio : particle length/diameter-like morphology descriptor; 1.0 is the disk.
    aspect_exponent : >0 makes elongated particles looser (O multiplied by AR**(-beta));
        0.0 is neutral.  Only the porosity model knows this parameter -- the current disk
        generator cannot place non-circular particles, so a non-unit aspect ratio is a
        bookkeeping hypothesis until a fibre/capsule packer exists.
    maximum, minimum : clipping bounds of the projected fraction.

    Returns
    -------
    float : requested projected fraction, clipped to ``[minimum, maximum]``.
    """
    diameter = _validate_fraction(diameter_m, "diameter")
    d_ref = _validate_fraction(reference_diameter_m, "reference diameter")
    f_ref = _validate_fraction(reference_fraction, "reference fraction")
    if not math.isfinite(maximum) or not math.isfinite(minimum) or not 0.0 < minimum < maximum:
        raise ValueError("maximum/minimum projected-fraction bounds must be finite with 0 < minimum < maximum")
    if model == "matched":
        fraction = f_ref
    elif model == "power":
        if not math.isfinite(exponent):
            raise ValueError("porosity exponent must be finite")
        fraction = f_ref * (d_ref / diameter) ** float(exponent)
    elif model == "table":
        if table is None:
            raise ValueError("model='table' requires a diameter/fraction table")
        fraction = _interp_loglog(table, diameter)
    else:
        raise ValueError(f"unknown porosity model {model!r}; use matched, power or table")
    aspect = _validate_fraction(aspect_ratio, "aspect ratio")
    if not math.isfinite(aspect_exponent):
        raise ValueError("aspect exponent must be finite")
    fraction = fraction * aspect ** (-float(aspect_exponent))
    return float(min(maximum, max(minimum, fraction)))
