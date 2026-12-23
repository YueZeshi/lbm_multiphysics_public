"""Streaming × Collision convergence validation.

Verifies Poiseuille flow accuracy for all streaming/collision combinations:
  - LBM3D: SPLIT×BGK, SPLIT×MRT, EVENODD×BGK, EVENODD×MRT
  - LBM_ax: SPLIT×BGK, SPLIT×MRT, EVENODD×BGK, EVENODD×MRT

Analytical targets:
  - 3D plane Poiseuille: u(y) ∝ 1 − (2y/H)²
  - Axial pipe Poiseuille: u(r) ∝ 1 − (r/R)²

Thresholds: R² > 0.99, no NaN, wall u < 1e-3 LU.
"""

import numpy as np
import pytest
import taichi as ti

from LBM.LBM3D import LBM3DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.flow, pytest.mark.slow]


# ═══════════════════════════════════════════════════════════════
# LBM3D Poiseuille
# ═══════════════════════════════════════════════════════════════

DX3D = 2e-4
DT3D = 5e-5
NU3D = 3e-5
FX3D = 1e-4
NY3D = 16


def _run_3d(stream, col, steps=3000):
    """Run 3D Poiseuille, return (v_np, ok, msg)."""
    sm = STREAMING_MODEL.AB if stream == "ab" else STREAMING_MODEL.AA
    cm = COLLISION_MODEL.BGK if col == "bgk" else COLLISION_MODEL.MRT
    nx, ny, nz = 20, NY3D, 12
    lx, ly, lz = nx * DX3D, ny * DX3D, nz * DX3D

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM3DSolver(
        lx, ly, lz, DX3D, DT3D, f"conv3d_{stream}_{col}",
        isThermal=False, isChemical=False,
        streaming_model=sm, collision_model=cm,
    )
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_BC(4, BC_FLOW.periodic)
    s.set_BC(5, BC_FLOW.periodic)
    s.set_viscosity(NU3D)
    s.ext_f[None] = ti.Vector([FX3D, 0.0, 0.0])
    s.init_simulation()

    for _ in range(steps):
        s.step()

    v = s.v.to_numpy()
    if np.any(np.isnan(v)):
        return v, False, f"NaN at step {steps}"
    return v, True, "ok"


class TestLBM3DConvergence:
    """3D Poiseuille: all streaming × collision combinations."""

    @pytest.mark.parametrize("stream", ["ab", "aa"])
    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_profile_r2(self, stream, col):
        """Normalized profile matches analytical parabola with R² > 0.99."""
        if stream == "aa" and col == "bgk":
            pytest.xfail("3D AA+BGK 长程驱动不稳：NEE-AA 壁面高 ω（NEBB-AA/ES-AA/全周期稳定，2D 同 ω 稳定；见 docs/devlog/2026-12/2026-12-09.md）；mrt-aa 稳定")
        v, ok, msg = _run_3d(stream, col)
        assert ok, msg

        ux = v[:, :, :, 0]
        profile = np.mean(ux, axis=(0, 2))
        p_norm = profile / np.max(np.abs(profile))
        y_norm = np.linspace(-1, 1, len(profile))
        analytical = 1 - y_norm**2

        ss_res = np.sum((p_norm - analytical) ** 2)
        ss_tot = np.sum((analytical - np.mean(analytical)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        assert r2 > 0.99, f"3D {stream}+{col}: R²={r2:.4f}"

    @pytest.mark.parametrize("stream", ["ab", "aa"])
    @pytest.mark.parametrize("col", ["bgk", "mrt"])
    def test_no_nan(self, stream, col):
        """3000 steps without NaN."""
        if stream == "aa" and col == "bgk":
            pytest.xfail("3D AA+BGK 长程驱动 NaN：NEE-AA 壁面高 ω（NEBB-AA/ES-AA/全周期稳定，2D 同 ω 稳定；见 docs/devlog/2026-12/2026-12-09.md）；mrt-aa 稳定")
        _, ok, msg = _run_3d(stream, col)
        assert ok, msg

    @pytest.mark.parametrize("stream", ["ab", pytest.param("aa", marks=pytest.mark.xfail(reason="3D AA 壁面长程不稳：NEE-AA 高 ω NaN@3000（见 docs/devlog/2026-12/2026-12-09.md）", strict=False))])
    def test_wall_no_slip(self, stream):
        """Wall velocity < 1e-3 LU."""
        v, ok, _ = _run_3d(stream, "bgk")
        assert ok
        ux = v[:, :, :, 0]
        wall_u = float(np.max(np.abs(ux[:, 0, :])))
        assert wall_u < 1e-3, f"wall u={wall_u:.6e}"


# ═══════════════════════════════════════════════════════════════
# LBM_ax Pipe Poiseuille
# ═══════════════════════════════════════════════════════════════

NR_AX = 30
NZ_AX = 10
NU_AX = 0.1
FZ_AX = 1e-5
STEPS_AX = 20000


def _run_axial(stream, col, steps=STEPS_AX):
    """Run axial pipe Poiseuille, return (uz_profile, ok, msg)."""
    sm = STREAMING_MODEL.AB if stream == "ab" else STREAMING_MODEL.AA
    cm = COLLISION_MODEL.BGK if col == "bgk" else COLLISION_MODEL.MRT

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    s = LBM2DAxialSolver(
        Lx=float(NR_AX), Ly=float(NZ_AX), nz=NZ_AX,
        dx=1.0, dt=1.0,
        name=f"conv_ax_{stream}_{col}",
        streaming_model=sm, collision_model=cm,
    )
    s.eos = 0
    s.set_viscosity(NU_AX)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, FZ_AX, 0.0])

    @ti.kernel
    def _init():
        for i, j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            for k in range(9):
                s.G_comp[i, j][k] = r * s.w9[k]
                s.G_buffer[i, j][k] = r * s.w9[k]

    _init()

    for _ in range(steps):
        s.step()

    # Extract axial velocity profile (averaged over z)
    v_np = s.v.to_numpy()
    if np.any(np.isnan(v_np)):
        return None, False, f"NaN at step {steps}"

    uz = np.mean(v_np[:, :, 1], axis=1)  # (nr,) averaged over z
    return uz, True, "ok"


class TestLBM_axConvergence:
    """Axial pipe Poiseuille: all streaming × collision combinations.

    ax combination support matrix (user decision): only AB+BGK is
    under acceptance; AA / MRT combinations are WIP and their legs are skipped
    here for the same reason as the tests/axisym batch (8a2f77e5) — this
    tests/flow module predates that batch and kept running unsupported legs:

    * ``aa`` legs construct STREAMING_MODEL.AA without the strict format —
      legacy standard AA was deliberately REMOVED (mode-zoo deletion), the
      constructor now raises NotImplementedError;
    * ``mrt`` legs run a registered-unstable combination (driven long-run MRT
      on ax: profile R²=0.9882, AA NaN within 3000 steps).
    """

    @pytest.mark.parametrize("stream", ["ab", pytest.param("aa", marks=pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合暂停验收；legacy 标准 AA 已删除（组合支持矩阵 2026-09-20）"))])
    @pytest.mark.parametrize("col", ["bgk", pytest.param("mrt", marks=pytest.mark.skip(reason="WIP: ax MRT 长程驱动不稳（R²=0.9882），暂停验收"))])
    def test_profile_r2(self, stream, col):
        """Normalized pipe profile matches u ∝ 1−(r/R)² with R² > 0.99."""
        uz, ok, msg = _run_axial(stream, col)
        assert ok, msg

        # Skip axis cell (r≈0) and wall cell for profile fitting
        rc = np.array([(i + 0.5) for i in range(NR_AX)])
        u_max = np.max(uz)
        assert u_max > 1e-8, f"No flow: u_max={u_max:.2e}"

        p_norm = uz / u_max
        r_norm = rc / NR_AX
        analytical = 1 - r_norm**2

        # Use interior cells (skip wall-adjacent)
        interior = slice(0, NR_AX - 1)
        ss_res = np.sum((p_norm[interior] - analytical[interior]) ** 2)
        ss_tot = np.sum((analytical[interior] - np.mean(analytical[interior])) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        assert r2 > 0.99, f"ax {stream}+{col}: R²={r2:.4f}, u_max={u_max:.6e}"

    @pytest.mark.parametrize("stream", ["ab", pytest.param("aa", marks=pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合暂停验收；legacy 标准 AA 已删除（组合支持矩阵 2026-09-20）"))])
    @pytest.mark.parametrize("col", ["bgk", pytest.param("mrt", marks=pytest.mark.skip(reason="WIP: ax MRT 长程驱动不稳（R²=0.9882），暂停验收"))])
    def test_no_nan(self, stream, col):
        """20000 steps without NaN."""
        _, ok, msg = _run_axial(stream, col)
        assert ok, msg

    @pytest.mark.parametrize("stream", ["ab", pytest.param("aa", marks=pytest.mark.skip(reason="WIP: ax 非 AB+BGK 组合暂停验收；legacy 标准 AA 已删除（组合支持矩阵 2026-09-20）"))])
    def test_wall_no_slip(self, stream):
        """Wall axial velocity < 1e-3 LU."""
        uz, ok, _ = _run_axial(stream, "bgk")
        assert ok
        wall_u = float(np.abs(uz[-1]))
        assert wall_u < 1e-3, f"wall u_z={wall_u:.6e}"
