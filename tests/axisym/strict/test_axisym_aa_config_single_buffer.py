"""Config path preserves the invariant AA == one full D2Q9 lattice."""

import logging

from LBM.config._config_loader import initialize_lbm_solver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL


def test_axisym_config_aa_allocates_single_flow_lattice():
    s = initialize_lbm_solver(
        LBM2DAxialSolver, 7.0, 8.0, 1, 1.0, 1.0, "aa-config",
        False, False, False, False,
        STREAMING_MODEL.AA, COLLISION_MODEL.BGK,
        logging.getLogger("aa-config"),
    )
    assert s.streaming_model == STREAMING_MODEL.AA
    assert s.G_comp.shape == (8, 8)
    assert s.G_buffer.shape == (1, 1)
    assert s.G_buffer2.shape == (1, 1)


def test_axisym_config_ab_allocates_two_flow_lattices():
    s = initialize_lbm_solver(
        LBM2DAxialSolver, 7.0, 8.0, 1, 1.0, 1.0, "ab-config",
        False, False, False, False,
        STREAMING_MODEL.AB, COLLISION_MODEL.BGK,
        logging.getLogger("ab-config"),
    )
    assert s.G_comp.shape == (8, 8)
    assert s.G_buffer.shape == (8, 8)
