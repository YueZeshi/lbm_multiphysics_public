"""Quantitative AB/AA parity for porous BGK and exact-source MRT."""

import numpy as np
import pytest
from test_guo2009_porous_darcy import _mean_uz, _solver

from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

_WIP_REASON = ("WIP: ax 非 AB+BGK 组合（AA/MRT/SLBM）暂不支持"
                "—— 2026-09-20 决策，仅 AB+BGK 为受支持组合，见 CONTRIBUTING.md")
pytestmark = [pytest.mark.slow, pytest.mark.skip(reason=_WIP_REASON)]


@pytest.mark.parametrize("collision", [COLLISION_MODEL.BGK, COLLISION_MODEL.MRT])
def test_porous_ab_aa_long_time_macroscopic_parity(collision):
    ab = _solver(STREAMING_MODEL.AB, collision, 0.3)
    aa = _solver(STREAMING_MODEL.AA, collision, 0.3)
    for _ in range(2000):
        ab.step()
        aa.step()

    uz_ab = _mean_uz(ab)
    uz_aa = _mean_uz(aa)
    velocity_tol = 3.0e-3 if collision == COLLISION_MODEL.BGK else 5.0e-4
    density_tol = 3.0e-3 if collision == COLLISION_MODEL.BGK else 1.2e-3
    assert abs(uz_aa / uz_ab - 1.0) < velocity_tol
    np.testing.assert_allclose(
        aa.rho.to_numpy(), ab.rho.to_numpy(), atol=density_tol, rtol=0.0
    )
    assert aa.G_buffer.shape == (1, 1)
    assert np.isfinite(aa.v_raw.to_numpy()).all()
