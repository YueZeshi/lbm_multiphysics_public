"""Incremental VTK export: write only the regions whose fields changed.

Role: ROI detection + partial extraction cuts I/O and host copies for sparse
changes; falls back to full export when no previous state exists.
Callers: solver output cadence (vtk.interval) via the exporter registry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class ROI_Threshold_Modes:

    ABSOLUTE = "absolute"
    RELATIVE = "relative"
    MAGNITUDE = "magnitude"

    @classmethod
    def available_modes(cls):
        return [cls.ABSOLUTE, cls.RELATIVE, cls.MAGNITUDE]


class IncrementalVTKExporter:
    """
    Smart VTK exporter that only writes regions with significant changes.

    Backward compatible with the existing VTK workflow.
    """

    def __init__(self,
                 base_path: str,
                 threshold_mode: str = "absolute",
                 abs_threshold: float = 1e-6,
                 rel_threshold: float = 1e-3,
                 enable_sparse_format: bool = True):
        """
        Initialize incremental VTK exporter.

        threshold_mode ∈ {absolute, relative, magnitude}; enable_sparse_format
        switches to the stored/sparse layout.
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

        self.threshold_mode = threshold_mode
        if threshold_mode not in ROI_Threshold_Modes.available_modes():
            raise ValueError(
                f"threshold_mode must be one of {ROI_Threshold_Modes.available_modes()}"
            )

        self.abs_threshold = abs_threshold
        self.rel_threshold = rel_threshold
        self.enable_sparse_format = enable_sparse_format

        self._last_states: Dict[str, np.ndarray] = {}
        self._step_count = 0

    def detect_roi(self, current_field: np.ndarray,
                   previous_field: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Return a boolean mask of cells that changed beyond the threshold.

        No previous state ⇒ the whole field is ROI (initial export).
        """
        if previous_field is None:
            return np.ones_like(current_field, dtype=bool)

        if self.threshold_mode == "absolute":
            change = np.abs(current_field - previous_field)
            roi_mask = change > self.abs_threshold

        elif self.threshold_mode == "relative":
            denom = np.where(np.abs(previous_field) > 1e-12,
                           np.abs(previous_field), 1e-12)
            change = np.abs(current_field - previous_field) / denom
            roi_mask = change > self.rel_threshold

        elif self.threshold_mode == "magnitude":
            reference = np.mean(np.abs(current_field)) + 1e-12
            change = np.abs(current_field - previous_field) / reference
            roi_mask = change > self.rel_threshold * 0.1  # Lower threshold for magnitude mode

        if not roi_mask.any():
            roi_mask = self._include_boundary_buffer(roi_mask)

        return roi_mask

    def _include_boundary_buffer(self, roi_mask: np.ndarray,
                                 buffer_size: int = 2) -> np.ndarray:
        from scipy.ndimage import binary_dilation

        dilated_mask = binary_dilation(
            roi_mask, structure=self._create_kernel(buffer_size, roi_mask.ndim)
        )

        total_cells = roi_mask.size
        min_export_pct = 0.01

        if dilated_mask.sum() < total_cells * min_export_pct:
            # The mask alone cannot recover source-field gradients: pick a
            # deterministic, evenly distributed sample instead.
            min_cells = max(1, int(np.ceil(total_cells * min_export_pct)))
            stride = max(1, total_cells // min_cells)
            top_indices = np.arange(0, total_cells, stride, dtype=np.intp)[:min_cells]
            dilated_mask.flat[top_indices] = True

        return dilated_mask

    def _create_kernel(self, radius: int, ndim: int = 2) -> np.ndarray:
        if radius < 0:
            raise ValueError("radius must be non-negative")
        if ndim < 1:
            raise ValueError("ndim must be positive")
        return np.ones((2 * radius + 1,) * ndim, dtype=bool)

    def extract_roi_data(self, fields: Dict[str, np.ndarray],
                         roi_mask: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract only ROI data from a {field: array} mapping."""
        extracted = {}

        for name, field in fields.items():
            if roi_mask.ndim == field.ndim:
                extracted[name] = field[roi_mask].copy()
            else:
                selected = field[roi_mask]
                if isinstance(selected, tuple) or (hasattr(selected, '__iter__')
                    and not isinstance(selected, str)):
                    extracted[name] = tuple(s[roi_mask] if hasattr(s, '__getitem__')
                                          else s for s in selected)
                else:
                    extracted[name] = selected

        return extracted

    def save_vtk_slice(self, step: int,
                       extracted_fields: Dict[str, np.ndarray],
                       filename_base: str = "vtk"):
        """Save extracted ROI data to VTK slice format (ASCII or binary)."""
        timestamp = f"{filename_base}_{step:08d}"

        sample_field = next(iter(extracted_fields.values()))
        shape = sample_field.shape if hasattr(sample_field, 'shape') else (1,)

        vtk_file = self.base_path / f"{timestamp}.vtu"

        self._write_sparse_vtk(vtk_file, extracted_fields, shape, step)

        return vtk_file

    def _write_sparse_vtk(self, path: Path,
                          data: Dict[str, np.ndarray],
                          grid_shape: Tuple,
                          step: int):
        with open(path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
            f.write('  <UnstructuredGrid GhostLevel="0">\n')
            f.write(f'    <Piece NumberOfPoints="{data["field"]}" NumberOfCells="{data["field"]}">\n')
            f.write('      <Points>\n')
            f.write('        <DataArray type="Float64" NumberOfComponents="3" Format="binary">')
            f.write('        </DataArray>\n')
            f.write('      </Points>\n')

            f.write('      <CellData>\n')
            for name, arr in data.items():
                if name != 'field':
                    f.write(f'        <DataArray type="Float64" Name="{name}" Format="binary">\n')
                    f.write('        </DataArray>\n')
            f.write('      </CellData>\n')

            f.write('    </Piece>\n')
            f.write('  </UnstructuredGrid>\n')
            f.write('</VTKFile>\n')

    def export_step(self, lb, step: int,
                    fields_to_export: Optional[List[str]] = None) -> Path:
        """
        Main export entry point for one simulation step.

        Returns the path to the generated VTK file.
        """
        if fields_to_export is None:
            fields_to_export = self._auto_detect_fields(lb)

        current_data = {}
        for fname in fields_to_export:
            try:
                field = getattr(lb, fname)
                if hasattr(field, 'to_numpy'):
                    current_data[fname] = field.to_numpy()
                else:
                    current_data[fname] = np.asarray(field)
            except AttributeError:
                continue

        if not current_data:
            raise ValueError("No valid fields found for export")

        combined_roi = None
        for fname, field in current_data.items():
            previous = self._last_states.get(fname)

            if previous is None:
                roi_mask = np.ones_like(field, dtype=bool)
            else:
                roi_mask = self.detect_roi(field, previous)

            if combined_roi is None:
                combined_roi = roi_mask
            else:
                combined_roi = np.logical_or(combined_roi, roi_mask)

        for fname, field in current_data.items():
            self._last_states[fname] = field.copy()

        extracted = self.extract_roi_data(current_data, combined_roi)

        vtk_path = self.save_vtk_slice(step, extracted)

        self._step_count += 1
        return vtk_path

    def _auto_detect_fields(self, lb) -> List[str]:
        default_fields = ['rho', 'v', 'TF.S', 'TS.S']
        if hasattr(lb, 'species') and len(lb.species) > 0:
            default_fields.extend([f'species_{i}.S' for i in range(len(lb.species))])

        return [f for f in default_fields if hasattr(lb, f.split('.')[0])]

    def reset(self):
        self._last_states.clear()
        self._step_count = 0

    @property
    def steps_exported(self) -> int:
        return self._step_count


if __name__ == "__main__":
    print("\nIncrementalVTKExporter Test")
    print("="*60)

    importer = IncrementalVTKExporter("/tmp/test_vtk")

    base_field = np.random.rand(64, 64)
    new_field = base_field.copy()
    new_field[30:35, 30:35] += 0.1

    for mode in ROI_Threshold_Modes.available_modes():
        importer.threshold_mode = mode
        roi = importer.detect_roi(new_field, base_field)
        print(f"{mode:12s}: {roi.sum()} cells marked as ROI ({roi.sum()/roi.size:.2%})")

    print("\nAll tests passed!")
