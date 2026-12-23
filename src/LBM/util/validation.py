"""validation.py — shared defensive-check primitives for loader/setter inputs.

Each helper raises ValueError naming the dotted path of the offending key.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "require_path",
    "require_number",
    "require_choice",
    "require_bool",
    "require_mapping",
    "require_unit_interval",
    "require_fraction_on_active",
    "require_temperature_segments",
]

MAX_TEMPERATURE_SEGMENTS = 16


def require_path(config, dotted):
    """Return the value at a dotted path, or raise "<deepest path> missing."."""
    node = config
    walked = []
    for key in str(dotted).split("."):
        walked.append(key)
        if not isinstance(node, dict) or node.get(key) is None:
            raise ValueError(f"{'.'.join(walked)} missing.")
        node = node[key]
    return node


def require_number(where, value, *, positive=False):
    """Return value as float; bool is rejected (``DX: true`` must not become 1.0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{where} must be a number, got {type(value).__name__} ({value!r})"
        )
    number = float(value)
    if positive:
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"{where} must be a positive finite number, got {value!r}")
    elif not math.isfinite(number):
        raise ValueError(f"{where} must be finite, got {value!r}")
    return number


def require_choice(where, value, allowed, *, hint=""):
    options = " | ".join(str(item) for item in allowed)
    if value not in allowed:
        raise ValueError(f"{where}={value!r} unrecognized (expected: {options}){hint}")
    return value


def require_bool(where, value):
    if not isinstance(value, bool):
        raise ValueError(f"{where} must be a bool, got {type(value).__name__} ({value!r})")
    return value


def require_mapping(where, value):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__} ({value!r})")
    return value


def require_unit_interval(where, values):
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError(f"{where} must be in [0, 1]")
    return values


def require_temperature_segments(segments):
    """Validate a piecewise-linear temperature segment list; return its length."""
    if not segments:
        raise ValueError("segments must not be empty")
    if any(segments[i][0] <= segments[i - 1][0] for i in range(1, len(segments))):
        raise ValueError("segment end times must be strictly increasing")
    if len(segments) > MAX_TEMPERATURE_SEGMENTS:
        raise ValueError(
            f"At most {MAX_TEMPERATURE_SEGMENTS} segments supported, got {len(segments)}"
        )
    return len(segments)


def require_fraction_on_active(where, symbol, values, active):
    """Raise unless values is finite everywhere and (0, 1] on active cells (solid cells exempt)."""
    if (not np.isfinite(values).all() or np.any(values[active] <= 0.0)
            or np.any(values[active] > 1.0)):
        raise ValueError(f"{where} must satisfy 0<{symbol}<=1 on active cells")
    return values


def require_zero_net_reaction(where, nets):
    for net in nets:
        if net != 0.0:
            raise ValueError(f"{where} must have zero net reaction coefficient")
