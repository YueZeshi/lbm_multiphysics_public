# Multi-format fixed-grid AMR: 2D / 3D / ax (2026-12-06)

## Scope

Tree: `develop` at `c1b84f9cb` plus the multi-format work in this task.
Taichi 1.7.4, Python 3.12.12, Windows, `ti.cpu` with one thread.
Static patches only — no regridding.

## What changed

- `src/LBM/amr/_layout_exchange.py`: format-agnostic `LayoutExchange`.
  Holds cached Taichi index maps and pre/post coarse snapshots; `restrict()`
  averages fine children into the parent, `overlay(alpha)` writes halo DDFs,
  both on device. Scalar D2Q9/D3Q19 use a tuple of fields; the axisymmetric
  `G_comp` (a `ti.Vector.field(9)`) uses a scalar staging kernel plus
  `from_numpy(np.moveaxis(...))` to dodge a Taichi 1.7.4 access violation.
  Per-cell `scale` carries `f = G / r_cell` for the axisymmetric format.
- `src/LBM/amr/_fixed_3d.py`: `Region3D`, `FixedAMR3D` (D3Q19, AB forced,
  BGK/MRT, r=2/3/4).
- `src/LBM/amr/_fixed_ax.py`: `AxialRegion`, `FixedAMRAxial` (strict Guo 2009,
  `G = r f`, cell-centred `r_field` rewritten to the coarse frame per R29).
- `src/LBM/amr/__init__.py` exports all drivers.

## Defects found and fixed

1. Restriction used parent indices to address fine children → separate
   parent/child index maps, one entry per coarse cell, r-stride inside kernel.
2. Writing components of a `ti.Vector.field` inside a Taichi kernel crashed on
   Windows/Taichi 1.7.4 → scalar staging + one `from_numpy` per snapshot.
3. `_copy_f_3d` allocated parent snapshots with child shape → out-of-bounds
   `(0,18,0,0)` under `debug=True` and access violations; parent shape fixed.
4. Axisymmetric fine `r_field` had an extra `(r-1)/2` shift → removed;
   fine radii are `(i0*r + a - halo + 0.5)*dx/r`.
5. `FixedAMR3D.mass()` treated fine-cell `rho` sums as coarse-volume mass,
   missing the `(1/r)^3` factor (2D/nested/ax already had their area/ring
   scaling right) → divide the inner sum by `r**3`; add `sync_ab()` for parent
   and child buffers plus an end-of-step restriction.

`debug=True` was essential: release-mode OOB silently produced plausible
numbers, while debug mode named the exact kernel and index.

## Readings

- 3D uniform flow, r=2, 8 coarse steps: mass drift 0, all finite.
- 3D r=3 uniform flow: passes the same conservation gate.
- 3D Gaussian pulse, 6 coarse steps: finite, mass drift 1.16e-4 after the
  volume-scaling fix (was 5.39e-3 with the wrong mass book).
- ax uniform flow, r=2, 10 coarse steps: mass drift 6.68e-4 (see limits).
- ax fine-grid radius: cell-centred at `(i+0.5)*dx/r` in the coarse frame.
- 2D regression: `tests/amr/test_fixed_amr_2d.py` 9 passed,
  `test_nested_amr_2d.py` 7 passed after the shared exchange refactor.

## Limits

- **AB buffer sync**: `LayoutExchange.sync_ab()` now copies `f_comp → F_comp`
  (and `G_comp → G_buffer` through a staging kernel) after every overlay and
  after the end-of-step restriction, so the alternating buffers stay in phase.
  The earlier 5.4e-3 drift was a mass-unit bug, not an AB mismatch. Residual
  ~1e-4 drift comes from linear time interpolation of halo DDFs between the
  coarse pre/post snapshots.
- **ax radial periodic faces on an interior patch**: `G = r f` moves between
  cells with different r, so `rho = G/r` jumps ±2 % at the patch boundary;
  10-step drift 6.7e-4, gate canary 1e-3.
- SLBM carries extra per-cell state (u_slbm, drho) and is not supported.
- AA has a global even/odd phase that cannot be aligned across subcycled
  levels; AMR forces AB.
- Static patches only; no dynamic regridding, no non-equilibrium halo
  extrapolation (see `amr_accuracy_cost_2026-12-06/report.md`).
