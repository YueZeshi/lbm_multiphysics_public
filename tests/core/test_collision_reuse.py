"""Test that bgk_collide_D2Q5 can be called from SPLIT-mode kernels."""

import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.scalar


def _init_cpu():
    ti.init(arch=ti.cpu, log_level=ti.WARN)


class TestBgkCollideD2Q5:
    """Verify that collision.bgk_collide_D2Q5 works in kernels."""

    def test_bgk_collide_in_kernel(self):
        """Call bgk_collide_D2Q5 directly in a minimal kernel."""
        _init_cpu()
        from src.LBM.LBM2D import _collision as collision

        # Use the same field types as the real solver
        w5 = ti.field(float, shape=(5))
        w5.from_numpy(np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=np.float32))
        e5 = ti.Vector.field(3, ti.i32, shape=(5))
        e5.from_numpy(
            np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                ],
                dtype=np.int32,
            )
        )

        @ti.kernel
        def test_kernel() -> ti.f32:
            g_local = ti.Vector([1.5, 2.0, 0.5, 0.8, 0.3])
            S_val = 0.5
            tau = 1.0
            dS = 0.1
            u = ti.Vector([0.01, 0.0, 0.0])
            result = collision.bgk_collide_D2Q5(g_local, S_val, u, tau, dS, w5, e5)
            return result[0]

        r = test_kernel()
        print(f"bgk_collide_D2Q5[0] = {r:.6f}")
        assert abs(r) < 10.0, f"Unexpected collision result: {r}"

    def test_bgk_collide_source_matches_old(self):
        """Verify that library bgk_collide_D2Q5 source term
        is consistent with old inline formula w5 * dS * (1+3eu)
        at low Mach (O(u²) ≈ 1e-4 relative difference)."""
        _init_cpu()
        from src.LBM.LBM2D import _collision as collision

        w5 = ti.field(float, shape=(5))
        w5.from_numpy(np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=np.float32))
        e5 = ti.Vector.field(3, ti.i32, shape=(5))
        e5.from_numpy(
            np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                ],
                dtype=np.int32,
            )
        )

        @ti.kernel
        def compare_source() -> ti.f32:
            # Low Mach: u=0.01 → u²=1e-4
            u = ti.Vector([0.01, 0.005, 0.0])
            S_val = 0.0  # don't care, looking at source difference
            dS = 1.0  # unit source
            tau = 1.0
            g_zero = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0])

            # Library: bgk_collide_D2Q5 with S=0, dS=1
            g_lib = collision.bgk_collide_D2Q5(g_zero, S_val, u, tau, dS, w5, e5)

            # Old inline with full geq5 (including O(u²) terms; cs²=1/3 for D2Q5)
            uv = u.dot(u)
            max_rel_diff = 0.0
            for k in ti.static(range(5)):
                eu = e5[k].dot(u) if k > 0 else 0.0
                # D2Q5 uses cs²=1/3 → coefficients: 1/cs²=3, 1/(2cs⁴)=4.5, 1/(2cs²)=1.5
                g_old = w5[k] * dS * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
                diff = ti.abs(g_lib[k] - g_old)
                max_rel_diff = ti.max(max_rel_diff, diff / max(g_old, 1e-12))
            return max_rel_diff

        max_diff = compare_source()
        print(f"Max relative diff between source formulas: {max_diff:.6e}")
        # Full geq5 (with uv) used in both paths → should be exact (machine epsilon)
        assert max_diff < 1e-5, f"Source term mismatch too large: {max_diff:.2e}"

    def test_species_bgk_collide_against_old_inline(self):
        """Verify the new collision returns same result as old inline
        code for a species-like case (S=0.5, dS=0.01, u=0.01)."""
        _init_cpu()
        from src.LBM.LBM2D import _collision as collision

        w5 = ti.field(float, shape=(5))
        w5.from_numpy(np.array([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=np.float32))
        e5 = ti.Vector.field(3, ti.i32, shape=(5))
        e5.from_numpy(
            np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                ],
                dtype=np.int32,
            )
        )

        @ti.kernel
        def compare_all() -> ti.float32:
            # Inputs: typical species cell values
            g_local = ti.Vector([0.3, 0.2, 0.15, 0.2, 0.15])  # Σ = 1.0
            S_val = 0.5  # mass fraction
            dS = 0.01  # source (mass)
            tau = 0.8  # relaxation
            u = ti.Vector([0.02, -0.005, 0.0])
            omega = 1.0 / tau

            uv = u.dot(u)

            # Old inline with full geq5 (including O(u²) terms; cs²=1/3 for D2Q5)
            g_old = ti.Vector([0.0] * 5)
            for k in ti.static(range(5)):
                eu = e5[k].dot(u)
                # D2Q5 uses cs²=1/3 → coefficients: 1/cs²=3, 1/(2cs⁴)=4.5, 1/(2cs²)=1.5
                geq = w5[k] * S_val * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)
                g_old[k] = g_local[k] - omega * (g_local[k] - geq)
                g_old[k] += w5[k] * dS * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uv)

            # New: library function
            g_new = collision.bgk_collide_D2Q5(g_local, S_val, u, tau, dS, w5, e5)

            # Compare
            max_diff = 0.0
            for k in ti.static(range(5)):
                diff = ti.abs(g_old[k] - g_new[k])
                max_diff = ti.max(max_diff, diff)
            return max_diff

        max_diff = compare_all()
        print(f"Max absolute diff between old/new collision: {max_diff:.6e}")
        # Full geq5 in both paths → should be exact (machine epsilon)
        assert max_diff < 1e-6, f"Collision result mismatch: max_diff={max_diff:.2e}"
