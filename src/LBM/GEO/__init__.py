"""GEO — 几何生成与 STL 工具。"""

from ._surface_area import (
    linear_axisymmetric_interface_area,
    linear_cube_interface_area,
    linear_square_interface_length,
    renormalize_interface_area,
)
from .STL import StlGenerator, StlReader

__all__ = [
    "StlGenerator",
    "StlReader",
    "linear_axisymmetric_interface_area",
    "linear_cube_interface_area",
    "linear_square_interface_length",
    "renormalize_interface_area",
]
# Distance field: the Taichi parallel version (Ericson point-triangle + AABB
# pruning) is 7.7-8.1x faster than the serial VTK one and agrees to 4e-8 (f32);
# remaining work is the sign test (select_enclosed_points ray semantics).
