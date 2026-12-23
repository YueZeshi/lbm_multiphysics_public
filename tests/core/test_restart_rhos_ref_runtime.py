"""Role: gate -- 2D and ax must survive an export/import round-trip with rhos_ref intact.

Callers: pytest -m slow tests/core/test_restart_rhos_ref_runtime.py.

Why: tests/core/test_restart_rhos_ref_archive.py proves the code writes and reads the key
(AST only). This module proves the value actually comes back, and that an archive written
before 2026-11-21 (no key) falls back to the density the poro block restored instead of
freezing at 0 -- the defect that made solid conduction stand still on a restart.

3D has its own runtime leg (tests/core/test_restart_continuity_3d.py); 2D and ax are cheap
enough to run here directly.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np
import pytest

from LBM.LBM2D import LBM2DSolver
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

pytestmark = [pytest.mark.slow]


def _logger():
    lg = logging.getLogger("rhos_ref_runtime")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    lg.addHandler(logging.NullHandler())
    return lg


def _strip_key(path: str, key: str, tmp_path: Path) -> str:
    """Copy an archive without one key (simulates a pre-2026-11-21 checkpoint)."""
    src = np.load(path, allow_pickle=False)
    data = {k: src[k] for k in src.files if k != key}
    src.close()
    out = str(tmp_path / "legacy.npz")
    np.savez_compressed(out, **data)
    assert zipfile.is_zipfile(out)
    return out


def _center_mask(solver):
    """Mask over the two middle rows of the first axis, shaped like the solver fields."""
    shape = tuple(int(d) for d in solver.solid.shape)
    m = np.zeros(shape, dtype=np.float32)
    mid = shape[0] // 2
    m[mid - 1 : mid + 1, ...] = 1.0
    return m


KW2D = dict(
    X=0.004, Y=0.004, Z=0.001, dx=0.001, dt=1e-4,
    name="rhosref2d", isThermal=True, isChemical=False, isPoro=True,
    collision_model=COLLISION_MODEL.BGK,
    streaming_model=STREAMING_MODEL.AB,
)


def test_2d_restart_restores_rhos_ref(tmp_path):
    s = LBM2DSolver(**KW2D)
    s.set_porous_solid(_center_mask(s), porosity=0.4, rhos=630.0)
    s.init_simulation()
    for _ in range(2):
        s.step()

    before = s.rhos_ref.to_numpy().copy()
    assert before.max() > 0.0, "fixture never seeded rhos_ref (no teeth)"

    path = s.export_checkpoint(str(tmp_path / "ckpt"))
    archived = np.load(path, allow_pickle=False)
    assert "rhos_ref" in archived.files
    assert float(np.asarray(archived["rhos_ref"]).max()) == pytest.approx(before.max())
    archived.close()


    s2 = LBM2DSolver(**KW2D)
    s2.rhos_ref.from_numpy(np.zeros_like(before))
    s2.import_checkpoint(path, None, _logger())
    assert np.allclose(s2.rhos_ref.to_numpy(), before)

    for tag, sc in (("TF", s.TF), ("TS", s.TS)):
        for k in range(5):
            want = sc.g_comp[k].to_numpy()
            if tag == "TF":
                got = s2.TF.g_comp[k].to_numpy()
            else:
                got = s2.TS.g_comp[k].to_numpy()
            assert np.allclose(got, want), f"{tag} g_comp[{k}] not archived"

    legacy = _strip_key(path, "rhos_ref", tmp_path)
    s3 = LBM2DSolver(**KW2D)
    s3.rhos_ref.from_numpy(np.zeros_like(before))
    s3.import_checkpoint(legacy, None, _logger())
    fallback = s3.rhos_ref.to_numpy()
    assert np.allclose(fallback, s3.rhos.to_numpy()), "legacy fallback did not freeze on rhos"
    assert fallback.max() > 0.0, "legacy fallback froze at 0"


KWAX = dict(
    Lx=0.004, Ly=0.004, nz=4, dx=0.001, dt=1e-4,
    name="rhosrefax", isThermal=True, isChemical=False, isPoro=True,
    collision_model=COLLISION_MODEL.BGK,
    streaming_model=STREAMING_MODEL.AB,
)


def test_ax_restart_restores_rhos_ref(tmp_path):
    s = LBM2DAxialSolver(**KWAX)  # ax fields are (nr, nz)
    s.set_porous_solid(_center_mask(s), porosity=0.4, rhos=630.0)
    s.set_initial_temperature(350.0)
    s.set_rho_unity()
    for _ in range(2):
        s.step()

    before = s.rhos_ref.to_numpy().copy()
    assert before.max() > 0.0, "fixture never seeded rhos_ref (no teeth)"

    path = s.export_checkpoint(str(tmp_path / "ckpt_ax"))
    archived = np.load(path, allow_pickle=False)
    assert "rhos_ref" in archived.files
    assert float(np.asarray(archived["rhos_ref"]).max()) == pytest.approx(before.max())
    archived.close()

    s2 = LBM2DAxialSolver(**KWAX)
    s2.rhos_ref.from_numpy(np.zeros_like(before))
    s2.import_checkpoint(path, None, _logger())
    assert np.allclose(s2.rhos_ref.to_numpy(), before)

    legacy = _strip_key(path, "rhos_ref", tmp_path)
    s3 = LBM2DAxialSolver(**KWAX)
    s3.rhos_ref.from_numpy(np.zeros_like(before))
    s3.import_checkpoint(legacy, None, _logger())
    fallback = s3.rhos_ref.to_numpy()
    assert np.allclose(fallback, s3.rhos.to_numpy()), "legacy fallback did not freeze on rhos"
    assert fallback.max() > 0.0, "legacy fallback froze at 0"


def test_2d_legacy_scalar_slice_still_loads(tmp_path):
    """Pre-2026-11-21 2D archives stored a (nx, ny, nz) mirror slice per direction.

    Those archives must still load: the live SOA field is 2-D per direction, so the
    importer squeezes the trailing singleton axis (values are zeros -- the mirror was
    a per-step snapshot -- but the shape must not raise)."""
    s = LBM2DSolver(**KW2D)
    s.set_porous_solid(_center_mask(s), porosity=0.4, rhos=630.0)
    s.init_simulation()
    s.step()

    path = s.export_checkpoint(str(tmp_path / "ckpt_legacy_shape"))
    src = np.load(path, allow_pickle=False)
    data = {k: src[k] for k in src.files}
    src.close()
    for tag in ("TF", "TS"):
        for k in range(5):
            for pref in ("g_", "G_"):
                key = f"{tag}_{pref}{k}"
                if key in data:
                    data[key] = np.ascontiguousarray(data[key][..., None])
    assert data["TF_g_0"].ndim == 3
    legacy = str(tmp_path / "legacy_shape.npz")
    np.savez_compressed(legacy, **data)

    s2 = LBM2DSolver(**KW2D)
    s2.import_checkpoint(legacy, None, _logger())
    assert np.isfinite(s2.TF.S.to_numpy()).all()
    s2.step()
