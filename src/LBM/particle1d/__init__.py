"""Role: Offline 1D spherical intra-particle pyrolysis model (``P0``, pure NumPy).

Callers: ``scripts/experiments/particle1d_park_sweep.py``; tests under ``tests/particle1d``.

The package builds no Taichi objects (no solver, no kernel, no field): it is the offline
oracle that the online DPM thermal model (``P1``) is checked against, so it must be
runnable from a plain Python process (``.venv/Scripts/python.exe -m pytest
tests/particle1d``).  The only Taichi-adjacent import is ``LBM.util.constant`` (``R``,
``SIGMA``, R19).
"""

from .io import load_npz, read_chemical_properties, save_npz
from .kinetics import KineticsScheme, ReactionSpec, SpeciesSpec, parse_equation
from .model import (
    BatchedParticle1D,
    Particle1D,
    Particle1DConfig,
    Particle1DState,
    RadialGrid,
    radial_grid,
)

__all__ = [
    "BatchedParticle1D",
    "KineticsScheme",
    "Particle1D",
    "Particle1DConfig",
    "Particle1DState",
    "RadialGrid",
    "ReactionSpec",
    "SpeciesSpec",
    "load_npz",
    "parse_equation",
    "radial_grid",
    "read_chemical_properties",
    "save_npz",
]
