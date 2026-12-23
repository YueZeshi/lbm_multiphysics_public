"""Shared ScalarField base — Python-layer methods for 2D and 3D scalar transport.

Shared: ``get_physical_value``/``get_normalized_value`` and the ``@ti.func``
``normalized_value``/``physical_value``, ``set_BC``/``set_BCs``,
``set_s_BC_value(s)_value`` and ``set_s_BC(s)_flux``.  Lattice-specific parts
(geq5/geq7, ``_init_mrt_rates``, ``default_init``, ``boundary_condition_*``) stay in the
format subclass.
"""
import warnings

import taichi as ti

from LBM.util.flag import BC as _BC


class ScalarBaseField:
    """Shared Python-layer ScalarField methods.

    Subclasses add ``__init__`` (lattice field allocation), ``_init_mrt_rates``
    (format-specific cs²), ``geq5``/``geq7`` and kernel code; set ``n_face`` in the
    subclass ``__init__`` (4 for D2Q5, 6 for D3Q7)."""

    n_face: int = 4  # overridden in 3D


    def get_physical_value(self, v):
        v_phys = v * self.v_scale + self.v_ref
        return v_phys

    def get_normalized_value(self, v_phys):
        v = (v_phys - self.v_ref) / self.v_scale
        return v

    @ti.func
    def normalized_value(self, v_phys):
        v = (v_phys - self.v_ref) / self.v_scale
        return v

    @ti.func
    def physical_value(self, v):
        v_phys = v * self.v_scale + self.v_ref
        return v_phys


    def set_BC(self, index_boundary, BC):
        # No scalar handler implements a true convective outlet; kernels fall back to
        # zeroGradient (pure advective outflow).  Warn once per field so it is visible.
        if (not self.fix and int(BC) == int(_BC.convective)
                and not getattr(self, "_convective_warned", False)):
            self._convective_warned = True
            warnings.warn(
                f"{type(self).__name__}: scalar BC.convective (face "
                f"{index_boundary}) is not implemented; falling back to "
                "zeroGradient (pure advective outflow).",
                RuntimeWarning,
            )
        if not self.fix:
            self.BC[index_boundary] = BC

    def set_BCs(self, BCs):
        for i in range(self.n_face):
            self.set_BC(i, BCs[i])

    def set_s_BC_value(self, index, s):
        if not self.fix:
            self.s_BC[index] = self.get_normalized_value(s)

    def set_s_BCs_value(self, s):
        for i in range(self.n_face):
            self.set_s_BC_value(i, s[i])

    def set_s_BC_flux(self, index, f):
        """Set scalar flux boundary value for one face.

        Known limitation: no D2Q5/D3Q7 kernel reads ``flux_BC`` (2D, 3D, ax) — a
        configured Neumann flux is a silent no-op and the face keeps its ``BC`` type.
        Warn once per field, mirroring the convective-outlet downgrade in ``set_BC``."""
        if not getattr(self, "_flux_warned", False):
            self._flux_warned = True
            warnings.warn(
                f"{type(self).__name__}: set_s_BC_flux(face {index}) stored "
                f"{f} but no scalar kernel implements a flux (Neumann) BC "
                "yet — the value is inert and the face keeps its configured "
                "BC type.",
                RuntimeWarning,
            )
        self.flux_BC[index] = f

    def set_s_BCs_flux(self, f):
        for i in range(self.n_face):
            self.set_s_BC_flux(i, f[i])
