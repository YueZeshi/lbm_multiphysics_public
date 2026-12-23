"""
Axisymmetric LBM Solver — Volumetric Formulation (Reis-Phillips / Li et al.)

Role:
    Package entry point. Owns LBM2DAxialSolver, the composite class assembled
    from the mixins in _evolution / _io / _info / _core, and builds the chemistry
    manager (solver.reactions). No module below this file imports it. The three
    kernel workers (self.flow / self.scalar / self.slbm) are NOT bases here --
    AxialEvolution composes them.
Callers:
    LBM.config._config_loader (basic.axisym: true), LBM.app, LBM.DPM and the
    scripts/ + tests/ harnesses, always via
    `from LBM.LBM_ax import LBM2DAxialSolver`.

Storage: a VOLUMETRIC distribution G = r·f (r in metres) absorbs the 1/r term of
the cylindrical Boltzmann equation, so G evolves in Cartesian form with
G^eq = r·f^eq plus a body force r·F; the residual geometric terms live in an
explicit distribution source and in the velocity reconstruction (strict
Guo2009/Rong2010, the only flowing format). Authoritative sites:
``_flow.py::_geq`` (equilibrium), ``_flow.py::_source`` (source),
``_flow.py::_macro_local`` (moment recovery) -- read those, not prose.

Two contracts there that are easy to break:
  * the equilibrium's ε factor multiplies the WHOLE second-order term, so the
    equilibrium carries the superficial-velocity stress ρ·uu/ε; that 1/ε
    amplification is the documented root cause of the porous-advective blow-up,
    hence the opt-out (`set_porous_eq_superficial`, default keeps it for archived
    parity). It is NOT the shared `common/_eq.equilibrium_cs3`.
  * there is no `F_cyl` field and none may be added: G = r·f absorbs the
    convective curvature exactly, so a macroscopic cylindrical correction
    (-ρ·u_r²/r etc.) double-counts it. The geometric 1/r in the source is a
    LATTICE expression (r_lu = r/dx) while the volumetric factor r is physical,
    so the two coincide only at dx = 1. The radial velocity is the paper's
    reconstruction (1/(6 r_lu) seed compensation + r/(r + τ/3) damping), and the
    drag must act on that reconstructed velocity, not on the raw moment.

Grid and BC Conventions
-----------------------
- Grid: (i=0..nr-1, j=0..nz-1) -> (r, z); arrays shaped (nr, nz).
- r-axis: CELL-CENTRED, r_i = (i + 0.5)·dx (`_core.py::r_field`). The axis of
  symmetry is the LEFT FACE of row 0 (row 0 sits at r = dx/2 and carries its own
  nonzero G); i=nr-1 is the wall row, its face at R = nr·dx. r = 0 symmetry is
  enforced by the axis-face BC, never by a zero-volume column.
- z-axis: no z_field is materialized -- j is a plain index with spacing dx.
  Physical extents come from `spaceControl.geometry: [Lx, Ly]` = (nr, nz)·dx.
- r=0 (axis face): `set_axis_bc("specular")` (default) or "bb".
- r=R (wall): `set_wall_bc(mode)` in {nees (default), bb, neen, neebn}. Do not add
  ghost-radius variants ("nee"/"neeb"): they mix ghost and node radii into a
  per-step mass source.
- z faces: periodic or wall handled inside the fused kernel; directed
  inlet/outlet/convective faces are stamped after streaming by
  `flow.apply_flow_BC()` (Zou-He missing-population closure -- the only
  closure; incoming populations only).
- Scalars (TF/TS/species): `set_TF_BC` / `set_TF_BC_value` / `set_specie_BC` /
  `set_specie_BC_value`; fixedValue faces take PHYSICAL temperatures and
  concentrations, not normalized ones.

AB streaming (the production path — `_evolution.py::_step_ab`)
-------------------------------------------------------------
Two buffers (G_comp, G_buffer) as in LBM2D AB mode, but fluid collide + stream +
axis/wall/periodic-face work is ONE fused kernel, not four passes. Per user step:
  1. IBM pre-collision force (no-op unless enable_ibm).
  2. First step only: `_seed_scalars_from_S()` + `_seed_flow()`.
  3. `flow.ab_step_fluid()`: BGK/MRT collide on G + Guo source, stream into
     G_buffer, axis/wall/periodic z-face closure.
  4. Directed z faces only: `flow.apply_flow_BC()`.
  5. `flow.ab_inject_pyro_mass()`: post-stream, pre-macro gas source (reads and
     clears `drho`, one-step vintage lag).
  6. Scalars: `_prepare_scalar_substeps()` -> `reset_scalar_G()` ->
     `step_ab_scalar_sources()` -> `step_radial_substeps()` (radial-FV closure
     substeps when a scalar is outside the explicit-CFL window).
  7. `flow.ab_macro_from_G()`: flow moments.
  8. Scalars: `step_ab_macro_scalar()` (clears the scalar sources in its own
     per-cell scope) -> `apply_scalar_BC()`.
  9. `flow.swap_G()` / `scalar.swap_scalar_G()` / `sync_scalar_g_at_boundary()`,
     then IBM particle integration.

References: Reis & Phillips, J. Comput. Phys. (2007); Li et al., Phys. Rev. E
(2010); Huang & Lu, Commun. Comput. Phys. (2014).
"""

import taichi as ti

from ._core import AxialLBMBase
from ._evolution import AxialEvolution
from ._info import AxialInfo
from ._io import AxialInput, AxialOutput
from ._pressure import AxialPressure


@ti.data_oriented
class LBM2DAxialSolver(
    AxialEvolution,
    AxialInput,
    AxialOutput,
    AxialInfo,
    AxialPressure,
    AxialLBMBase,
):
    """Axisymmetric volumetric LBM solver (G_i = r·f_i).

    Solves the axisymmetric Navier-Stokes equations on an (r, z) grid. Lx / Ly are
    the radial / axial domain lengths [m], nz the number of axial cells, dx / dt
    the grid spacing and time step.
    """

    def __init__(
        self,
        Lx: float,
        Ly: float,
        nz: int = 20,
        dx: float = 1.0,
        dt: float = 1.0,
        name: str = "axisym",
        isThermal: bool = False,
        isChemical: bool = False,
        isPoro: bool = False,
        isRadiation: bool = False,
        streaming_model=None,
        collision_model: int = 0,
        single_buffer_aa: bool | None = None,
    ):
        AxialLBMBase.__init__(self, Lx, Ly, nz, dx, dt, name=name,
                              streaming_model=streaming_model,
                              collision_model=collision_model,
                              single_buffer_aa=single_buffer_aa)
        AxialEvolution.__init__(self)
        AxialOutput.__init__(self)

        self.temperature = bool(isThermal) if isThermal is not None else False
        self.chemistry = bool(isChemical) if isChemical is not None else False
        self.poro = bool(isPoro) if isPoro is not None else False
        self.radiation = (bool(isRadiation) if isRadiation is not None else False) and self.temperature

        if isChemical:
            from ._chemical import ReactionsAxial
            self.reactions = ReactionsAxial(self)

        # Allocate scalar fields for temperature/chemistry
        self.allocate_scalar_fields()

        # Time
        self.tLattice = 0
        self.dt = dt
        # Host mirrors: the step used to read-modify-write these 0-D fields
        # (a read is a device sync, ~120 us on site). Same rounding, same values.
        self._t_host = 0.0
        self._even_step_host = False
        self._chem_counter_host = 0


# Backward-compat alias — some scripts/tests import the solver as `AxialLBM`.
AxialLBM = LBM2DAxialSolver

__all__ = ["LBM2DAxialSolver", "AxialLBM"]
