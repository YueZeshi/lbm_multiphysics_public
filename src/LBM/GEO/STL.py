"""STL geometry helpers (compatibility entry).

``StlGenerator`` / ``StlReader`` keep their historical import path; the
implementations live in ``stl_generator`` / ``stl_reader`` / ``_strict_geometry``
/ ``_mesh_measures`` / ``_plic`` / ``_surface_area`` / ``_volume_fraction``.
"""

from .stl_generator import StlGenerator
from .stl_reader import StlReader

__all__ = ["StlGenerator", "StlReader"]

