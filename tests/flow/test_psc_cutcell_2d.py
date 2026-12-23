"""PSC 2D cut-cell geometry: exact disc-cell overlap bookkeeping."""

import numpy as np
import taichi as ti

from LBM.common._psc import disc_cell_area
from LBM.LBM2D import LBM2DSolver


def _solver(nx=32, ny=32):
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR, random_seed=42)
    s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0, name="psc_cutcell")
    s.enable_psc()
    s.init_python()
    return s


def _field(s):
    return s.psc.b.to_numpy().astype(np.float64)


@ti.kernel
def _area_probe(cx: ti.f32, cy: ti.f32, radius: ti.f32,
                x0: ti.f32, x1: ti.f32, y0: ti.f32, y1: ti.f32) -> ti.f32:
    return disc_cell_area(cx, cy, radius, x0, x1, y0, y1)


def _reference_area(cx, cy, radius, x0, x1, y0, y1, sub=400):
    """Independent midpoint integration of the chord length."""
    xs = np.linspace(x0, x1, sub + 1)
    mid = 0.5 * (xs[:-1] + xs[1:])
    chord = np.sqrt(np.maximum(radius * radius - (mid - cx) ** 2, 0.0))
    upper = np.minimum(y1 - cy, chord)
    lower = np.maximum(y0 - cy, -chord)
    return float(np.sum(np.maximum(upper - lower, 0.0)) * (x1 - x0) / sub)


class TestPscCutcell2D:
    def test_total_area_is_pi_r2(self):
        s = _solver()
        cx, cy, radius = 15.3, 14.7, 4.6
        s.psc.add_body([cx, cy], radius, moving=False)
        s.psc.initialise_b()
        b = _field(s)
        assert abs(b.sum() - np.pi * radius**2) < 1e-4 * np.pi * radius**2, (
            f"area {b.sum():.8f} != pi r^2 {np.pi * radius**2:.8f}"
        )

    def test_symmetry_full_and_empty(self):
        s = _solver()
        cx, cy, radius = 16.0, 16.0, 5.4
        s.psc.add_body([cx, cy], radius, moving=False)
        s.psc.initialise_b()
        b = _field(s)
        assert b[16, 16] == 1.0
        assert b[0, 0] == 0.0
        for d in range(1, 8):
            assert b[16 + d, 16] == b[16 - d, 16], f"x mirror broken at d={d}"
            assert b[16, 16 + d] == b[16, 16 - d], f"y mirror broken at d={d}"
            # x and y are integrated along different axes: allow the f32
            # storage roundoff, not a model asymmetry.
            assert abs(b[16 + d, 16] - b[16, 16 + d]) < 1e-6, (
                f"x/y symmetry broken at d={d}: "
                f"{b[16 + d, 16]!r} vs {b[16, 16 + d]!r}"
            )

    def test_cut_cells_match_independent_integration(self):
        s = _solver()
        cx, cy, radius = 15.3, 14.7, 4.6
        s.psc.add_body([cx, cy], radius, moving=False)
        s.psc.initialise_b()
        b = _field(s)
        cut = np.argwhere((b > 0.0) & (b < 1.0))
        assert len(cut) > 0, "no cut cells: the fixture is not straddling the interface"
        worst = 0.0
        for i, j in cut:
            ref = _reference_area(
                cx, cy, radius, i - 0.5, i + 0.5, j - 0.5, j + 0.5
            )
            worst = max(worst, abs(b[i, j] - ref))
        assert worst < 5e-3, f"worst cut-cell error {worst:.3e} vs midpoint reference"

    def test_disc_cell_area_closed_forms(self):
        # Fully inside / fully outside / half cell, checked against exact values.
        assert abs(_area_probe(0.0, 0.0, 10.0, -0.5, 0.5, -0.5, 0.5) - 1.0) < 1e-6
        assert _area_probe(0.0, 0.0, 1.0, 2.5, 3.5, 2.5, 3.5) == 0.0
        half = _area_probe(0.0, 0.0, 1.0, -0.5, 0.5, 0.0, 0.5)
        assert 0.0 < half < 1.0
