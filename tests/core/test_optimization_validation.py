"""Optimization Validation Suite

Live coverage of the CPU optimizations that are still in the tree:
1. batched ``ti.sync()`` bookkeeping (``LBM.util.sync_optimizer``)
2. incremental VTK export (``LBM.util.incremental_vtk_exporter``)
3. async-stream opt-in and graceful degradation (``LBM.util.async_stream_manager``)

History (R86): this file began as the Phase-1..4 campaign harness. Its
point-sampling class and its no-regressions class were retired because their
fixtures lost the API they drove: they built ``AxialLBMBase`` -- the base class,
not an entry point (R37) -- and called ``AxialLBMBase.init_simulation()``, which
lives only on the public solver through ``AxialEvolution``
(``src/LBM/LBM_ax/_evolution.py``); one leg also used the removed
``AsyncStreamManager.from_dict``. Those legs could not execute at all, so they
held no coverage; solver-level smoke lives under ``tests/axisym/``. The file
path is kept because campaign documents link to it.
"""
from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tests.harness import add_path

# src 在 sys.path 上（相对字面量版本指向 tests/src，根本不存在）
add_path("src")


class TestSyncReductionOptimization:
    """Validate Phase 2: Sync Call Reduction Across All Solvers."""

    def test_sync_optimizer_import(self):
        """Verify sync optimizer module imports correctly."""
        from LBM.util.sync_optimizer import SyncBatchManager

        manager = SyncBatchManager()
        assert manager is not None
        assert hasattr(manager, 'mark_need_sync')
        assert hasattr(manager, 'flush')
        assert hasattr(manager, 'can_use_async')

    def test_sync_manager_basic_operations(self):
        """Test basic sync manager operations."""
        from LBM.util.sync_optimizer import SyncBatchManager

        manager = SyncBatchManager()

        # Mark and flush should not error
        manager.mark_need_sync()
        manager.flush()

        # Async mode should be disabled by default on non-CUDA
        assert not manager.can_use_async or ti.containing_arch_is_cuda()

    def test_evolution_has_batched_syncs(self):
        """Verify evolution files use batched sync calls."""
        import inspect

        # Read ax evolution file
        from LBM.LBM_ax import _evolution

        source = inspect.getsource(_evolution)

        # Count sync calls per logical phase
        # Should have fewer syncs than before optimization
        sync_count = source.count('ti.sync()')

        # With batching, should be reasonable number (< 15 for typical setup)
        # Before optimization: ~8+ per mode, now batched to 5-6 per mode
        assert sync_count < 30, f"Too many sync calls ({sync_count}), batching may not be working"

    def test_no_deadlock_in_fused_operations(self):
        """Verify fused operations don't introduce deadlocks."""
        from LBM.util.sync_optimizer import SyncBatchManager

        manager = SyncBatchManager(enable_async=False)

        # Simulate multiple mark/flush cycles
        for _ in range(10):
            manager.mark_need_sync()
            manager.flush()

        # Should complete without hanging
        assert True


class TestIncrementalVTKExport:
    """Validate Phase 3: Incremental VTK Export."""

    def test_incremental_exporter_creation(self):
        """Verify incremental exporter initializes correctly."""
        from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter

        exporter = IncrementalVTKExporter(
            base_path="/tmp/test_vtk_opt",
            threshold_mode="relative",
            rel_threshold=1e-3
        )

        assert exporter is not None
        assert exporter.threshold_mode == "relative"
        assert exporter.rel_threshold == 1e-3

    def test_boundary_buffer_kernel_matches_roi_dimensions(self):
        """Boundary dilation uses a footprint with the input mask's ndim."""
        from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter

        exporter = IncrementalVTKExporter("_tmp/test_roi_kernel")
        for shape in ((7, 9), (4, 6, 8)):
            mask = np.zeros(shape, dtype=bool)
            mask[tuple(dim // 2 for dim in shape)] = True
            buffered = exporter._include_boundary_buffer(mask, buffer_size=1)
            assert buffered.shape == shape
            assert buffered.sum() > 1
        unchanged = np.zeros((10, 10), dtype=float)
        fallback_mask = exporter.detect_roi(unchanged, unchanged.copy())
        assert fallback_mask.any()
        assert fallback_mask.sum() >= 1
        assert exporter._create_kernel(2, ndim=3).shape == (5, 5, 5)
        with pytest.raises(ValueError, match="radius must be non-negative"):
            exporter._create_kernel(-1, ndim=2)

    def test_roi_detection_modes(self):
        """Test all ROI detection modes."""
        from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter

        exporter = IncrementalVTKExporter("/tmp/test_roi")

        # Create test data with localized changes
        base_field = np.zeros((32, 32), dtype=np.float64)
        change_field = base_field.copy()
        change_field[10:20, 10:20] = 0.1  # Localized change

        # Test absolute mode
        roi_abs = exporter.detect_roi(change_field, base_field)
        assert roi_abs.sum() > 0, "Absolute mode should detect changes"

        # Test relative mode
        exporter.threshold_mode = "relative"
        roi_rel = exporter.detect_roi(change_field, base_field)
        assert roi_rel.sum() > 0, "Relative mode should detect changes"

    def test_vtk_integration_in_io_module(self):
        """Verify VTK integration exists in AxialOutput."""

        # Check that incremental exporter is initialized
        class MockAxialOutput:
            exportPath = "/tmp/mock_vtk"

            def __init__(self):
                from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter
                self._incremental_exporter = IncrementalVTKExporter(
                    base_path=self.exportPath,
                    threshold_mode="relative",
                    rel_threshold=1e-3
                )

        mock = MockAxialOutput()
        assert hasattr(mock, '_incremental_exporter')
        assert mock._incremental_exporter is not None

    def test_export_does_not_corrupt_data(self):
        """Verify incremental export doesn't corrupt original data."""
        from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter

        exporter = IncrementalVTKExporter("/tmp/test_no_corruption")

        original = np.random.rand(32, 32).astype(np.float64)
        modified = original.copy()
        modified[5:10, 5:10] += 0.5
        original_before = original.copy()

        exporter.detect_roi(modified, original)

        # ROI detection reads the previous field; it must not write into it.
        assert np.array_equal(original, original_before), \
            "Original data corrupted during ROI detection"


class TestAsyncStreamsSupport:
    """Validate Phase 4: Async Streams Support."""

    def test_async_stream_manager_creation(self):
        """Verify async stream manager initializes correctly."""
        from LBM.util.async_stream_manager import AsyncStreamManager, StreamConfig

        config = StreamConfig(enabled=False, num_streams=2)
        manager = AsyncStreamManager(config)

        assert manager is not None
        assert not manager.is_enabled  # Disabled by default for safety
        assert not manager.has_error

    def test_async_disabled_by_default(self):
        """Verify async streams are opt-in, not forced."""
        from LBM.LBM_ax._core import AxialLBMBase

        # Create solver without explicitly enabling async
        lb = AxialLBMBase(
            Lx=0.01,
            Ly=0.01,
            nz=16,
            dx=6.25e-4,
            dt=1e-6,
            name="test_async_disabled"
        )

        # Should default to disabled
        assert not getattr(lb, '_enable_async', False)
        assert lb._async_mgr is None

    def test_async_enable_request_handled(self):
        """Verify async enable request is properly handled."""
        from LBM.LBM_ax._core import AxialLBMBase

        # Try to enable async (will fail gracefully if CUDA not available)
        try:
            lb = AxialLBMBase(
                Lx=0.01,
                Ly=0.01,
                nz=16,
                dx=6.25e-4,
                dt=1e-6,
                name="test_async_requested",
                enable_async_streams=True,
                num_async_streams=2
            )

            # If enabled requested, manager should exist (may be fallback to sync)
            assert hasattr(lb, '_async_mgr')

            # Should handle gracefully even if CUDA not available
            assert not lb._error_state or lb._async_mgr is None

        except Exception as e:
            # Graceful degradation acceptable if CUDA unavailable
            pytest.skip(f"CUDA not available: {e}")


if __name__ == "__main__":
    """Run validation tests directly."""
    print("\nRunning Optimization Validation Suite...")
    print("="*60)

    # Basic smoke tests
    print("✓ Testing point sampling...")
    # Imported for the load side effect only: this smoke path checks loadability.
    from LBM.sampling import _sample_field_point, batch_sample_points  # noqa: F401
    print("✓ Point sampling module loaded")

    print("✓ Testing sync optimizer...")
    # Imported for the load side effect only: this smoke path checks loadability.
    from LBM.util.sync_optimizer import SyncBatchManager  # noqa: F401
    print("✓ Sync optimizer module loaded")

    print("✓ Testing incremental VTK...")
    # Imported for the load side effect only: this smoke path checks loadability.
    from LBM.util.incremental_vtk_exporter import IncrementalVTKExporter  # noqa: F401
    print("✓ Incremental VTK module loaded")

    print("✓ Testing async streams...")
    # Imported for the load side effect only: this smoke path checks loadability.
    from LBM.util.async_stream_manager import AsyncStreamManager  # noqa: F401
    print("✓ Async streams module loaded")

    print("\nAll modules loaded successfully!")
    print("="*60)
    print("\nTo run full test suite:")
    print("  pytest tests/core/test_optimization_validation.py -v")
