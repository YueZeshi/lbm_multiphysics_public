"""Structural typing protocols for the cross-format solver interface.

``app.py`` and ``run/runner.py`` consume LBM2D, LBM3D and LBM_ax polymorphically through
string-keyed config and a shared run loop; these ``typing.Protocol`` definitions make that
surface explicit so mypy and ``isinstance`` (``@runtime_checkable``) can check it.

Conformance is locked by ``tests/core/test_solver_protocol.py`` (all three formats conform to
``SolverInterface``/``RunnableSolverInterface``; LBM_ax gained the run-loop surface on its
``AxialOutput``).  ``TS.<attr>``/``TF.<attr>`` keys resolve against this surface directly; the
former ``lb.TS_<attr>`` fallback was removed (R10).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ScalarFieldAPI(Protocol):
    """Minimal scalar-field surface shared by all formats.

    Implemented by ``ScalarField`` (via ``ScalarBaseField``) and ``_ScalarFieldProxy``
    (LBM_ax): the raw lattice field ``S`` plus physical<->normalized conversion."""

    S: Any  # ti.field holding the scalar values

    def get_normalized_value(self, v_phys: float) -> float:
        ...

    def get_physical_value(self, v: float) -> float:
        ...


@runtime_checkable
class SolidTemperatureAPI(ScalarFieldAPI, Protocol):
    """Solid temperature field: adds ``Tambient``, a 0-d ti.field written by the app.py
    ramp loop (``target == "Tambient"``).  Provided by ``TemperatureSolid`` (radiation
    on) and ``_ScalarFieldProxy.Tambient`` (LBM_ax), retiring the ``TS_Tambient`` probe."""

    Tambient: Any  # 0-d ti.field


@runtime_checkable
class SolverInterface(Protocol):

    name: str
    dt: float
    dx: float
    tLattice: int
    specieName: Any  # list of registered species names (all formats)
    TF: ScalarFieldAPI
    TS: ScalarFieldAPI

    def step(self) -> None:
        ...

    def set_TF_BC_value(self, i: int, T: float) -> None:
        ...

    def set_TS_BC_value(self, i: int, T: float) -> None:
        ...

    def check_valid(self) -> None:
        ...


@runtime_checkable
class RunnableSolverInterface(SolverInterface, Protocol):
    """Full run-loop surface required by ``run/runner.py`` (all three formats; the
    conformance test locks LBM2D, LBM3D and LBM_ax)."""

    def log_info(self) -> str:
        """Return a one-line physical-state summary for the log interval."""
        ...

    def check_python(self) -> None:
        """Debug-mode consistency check invoked by the run loop."""
        ...

    def export_VTK_pyvista(self) -> None:
        """Export the current state as VTK."""
        ...

    def export_snapshot(self, config: Any) -> None:
        """Export a lightweight snapshot described by ``config``."""
        ...

    def export_checkpoint(self, path: str) -> None:
        """Write a restart checkpoint to ``path``."""
        ...
