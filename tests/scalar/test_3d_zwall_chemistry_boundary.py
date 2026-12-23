"""test_3d_zwall_chemistry_boundary.py — update_dS 3D z-wall boundary zeroing.

Regression for the shared `_is_wall_boundary` gap: the common update_dS only
checked bc[0..3] (x/y faces). LBM3D has a 6-element bc list — z-faces (bc[4]/bc[5])
were silently missed, so reactions ran on z-wall boundary cells (spurious
source/heat at physical walls). With the fix, reaction sources at z-wall
boundary cells are zeroed while the interior stays active.
"""

from __future__ import annotations

import numpy as np
import pytest

from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow


def _make_solver():
    s = LBM3DSolver(
        X=0.006, Y=0.004, Z=0.004, dx=0.001, dt=1e-5,
        name="zwall_chem", isThermal=True, isChemical=True,
        streaming_model=STREAMING_MODEL.SLBM, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4 + [BC_FLOW.wall, BC_FLOW.wall])
    s.solid.fill(0.9)
    s.TS.S.fill((500.0 - 300.0) / 1000.0)
    s.TF.S.fill((500.0 - 300.0) / 1000.0)
    s.init_kernel()
    s.add_reaction("Wood => 1.0 Char", A=5e5, Ea=15000, b=1.0, Tmin=300.0)
    # Activate the reaction: Wood must be present so the interior dS is nonzero.
    s.species[s.specieName.index("Wood")].S.fill(1.0)
    s.species[s.specieName.index("Char")].S.fill(0.0)
    return s


class Test3DZWallReactionBoundary:
    """update_dS must zero reaction sources on z-wall boundary cells (3D)."""

    def test_z_wall_species_dS_zeroed(self):
        s = _make_solver()
        s.step()
        wood = s.species[s.specieName.index("Wood")]
        dS = wood.dS.to_numpy()
        nz = s.nz
        # z-wall boundary layers: reaction source must be exactly zero
        assert np.all(dS[..., 0] == 0.0), "z=0 wall: Wood dS not zeroed"
        assert np.all(dS[..., nz - 1] == 0.0), "z=nz-1 wall: Wood dS not zeroed"
        # interior: reaction must be active (Wood is consumed)
        assert np.any(dS[..., nz // 2] != 0.0), "interior: Wood dS unexpectedly zero"
        # x/y faces stay periodic → no zeroing required there (consistency check)
        assert np.any(dS[0, :, :] != 0.0) or np.any(dS[-1, :, :] != 0.0), (
            "periodic x-faces must NOT be zeroed (only physical walls are)"
        )

    def test_z_wall_runs_finite(self):
        s = _make_solver()
        for _ in range(5):
            s.step()
        wood = s.species[s.specieName.index("Wood")]
        assert np.all(np.isfinite(s.rho.to_numpy()))
        assert np.all(np.isfinite(s.v.to_numpy()))
        assert np.all(np.isfinite(wood.S.to_numpy()))
