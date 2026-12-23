"""LBM2D checkpoints must carry the constitutive fingerprint .

LBM3D (``_io.py:775`` / ``:893``) and LBM_ax (``_io.py:2756``) have stored two
compile-time markers in their checkpoint archives; LBM2D did not:

  * ``poro_model`` — selects the ``ti.static`` branch in ``_flow.py``'s
    ``darcy_force`` and in the SLBM drag.  A restart session whose config has
    no ``porousMedia`` section never derives it (``load_porous_config`` returns
    early) and keeps the SPHERICAL default, so the archive's Darcy /
    Darcy-Forchheimer / Ergun resistance is silently replaced by spherical.
  * ``species_form`` — ``concentration`` stores ``g = S`` while
    ``mass_fraction`` stores ``g = rho*Y`` **in the same arrays**, so a
    cross-form restart re-reads every population at the wrong capacity.

Both are compile-time facts that cannot be recovered from the restored state
fields.  Legacy archives without the keys stay loadable, but the porous one now
warns instead of proceeding in silence.

The checkpoint tests live in ``tests/core/test_checkpoint_restart.py``, which is
one of the modules this machine cannot run (its ``tmp_path`` fixture dies in
setup with a ``%TEMP%`` PermissionError).  This module therefore writes under a
workspace-relative directory instead of ``tmp_path`` so it runs everywhere.
"""
from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from LBM.LBM2D import LBM2DSolver
from LBM.util.flag import COLLISION_MODEL, PORO_MODEL, STREAMING_MODEL

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKDIR = REPO_ROOT / "_tmp" / "ckpt_fingerprint_2d"


class _Logger:
    """Minimal logger stub matching what import_checkpoint calls."""

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


@pytest.fixture(scope="module")
def workdir():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, offline_cache=False)
    if WORKDIR.exists():
        shutil.rmtree(WORKDIR)
    WORKDIR.mkdir(parents=True, exist_ok=True)
    yield WORKDIR
    shutil.rmtree(WORKDIR, ignore_errors=True)


def _make(name: str, *, poro: bool, form: str, darcy: bool = False) -> LBM2DSolver:
    """Solver fixture.

    ``darcy=False`` leaves ``poro_model`` at the SPHERICAL default from
    ``_core.py:157`` — which is exactly the state of a restart session whose
    config has no ``porousMedia`` section, i.e. the case the archive has to be
    trusted for.
    """
    s = LBM2DSolver(
        X=0.004, Y=0.004, Z=1e-4, dx=0.001, dt=1e-4,
        name=name, isThermal=False, isChemical=True, isPoro=poro,
        collision_model=COLLISION_MODEL.BGK, streaming_model=STREAMING_MODEL.AB,
    )
    s.add_species("N2")
    s.add_species("A")
    s.set_inert_specie("N2")
    if form != "concentration":
        s.set_species_diffusion_form(form)
    if poro and darcy:
        s.set_poro_Darcy(1.0, 1.0e5)
    s.init_simulation()
    return s


def test_both_markers_are_written(workdir):
    """The export must actually carry them — otherwise the checks below are
    vacuously satisfied by an archive that has no markers at all."""
    s = _make("fp_export", poro=True, form="concentration", darcy=True)
    path = s.export_checkpoint(str(workdir / "both"))
    with np.load(path) as ck:
        assert "species_form" in ck.files, "no species_form marker in the archive"
        assert "poro_model" in ck.files, "no poro_model marker in the archive"
        assert str(ck["species_form"][0]) == "concentration"
        assert int(ck["poro_model"][0]) == int(PORO_MODEL.DARCY)


def test_species_form_conflict_raises(workdir):
    """A mass_fraction archive must not restart into a concentration solver."""
    s = _make("fp_form_src", poro=False, form="mass_fraction")
    path = s.export_checkpoint(str(workdir / "form"))
    s2 = _make("fp_form_dst", poro=False, form="concentration")
    with pytest.raises(ValueError, match="diffusionForm"):
        s2.import_checkpoint(path, None, _Logger())


def test_species_form_legacy_archive_is_still_accepted(workdir):
    """No marker = pre- archive: loadable, unchanged behaviour."""
    s = _make("fp_form_legacy", poro=False, form="mass_fraction")
    path = s.export_checkpoint(str(workdir / "form_legacy"))
    legacy = workdir / "form_legacy" / "step_legacy.npz"
    with np.load(path) as ck:
        payload = {k: ck[k] for k in ck.files if k != "species_form"}
    np.savez(legacy, **payload)
    s2 = _make("fp_form_legacy_dst", poro=False, form="concentration")
    s2.import_checkpoint(str(legacy), None, _Logger())          # must not raise
    assert np.all(np.isfinite(s2.rho.to_numpy()))


def test_poro_model_conflict_raises(workdir):
    """An explicit configured model must not be silently switched."""
    s = _make("fp_poro_src", poro=True, form="concentration", darcy=True)   # DARCY
    path = s.export_checkpoint(str(workdir / "poro"))
    s2 = _make("fp_poro_dst", poro=True, form="concentration")
    s2.set_poro_Darcy_Forchheimer(1.0, 1.0e5, 1.0e2)         # explicit conflict
    with pytest.raises(ValueError, match="porous model"):
        s2.import_checkpoint(path, None, _Logger())


def test_poro_model_adopted_when_session_never_derived_one(workdir):
    """No porousMedia in config -> SPHERICAL default -> trust the archive."""
    s = _make("fp_poro_adopt", poro=True, form="concentration", darcy=True)   # DARCY
    path = s.export_checkpoint(str(workdir / "poro_adopt"))
    s2 = _make("fp_poro_adopt_dst", poro=True, form="concentration")
    # The "session never derived a model from config" state: a plain solver
    # keeps the SPHERICAL default from _core.py:157 (no porousMedia section).
    assert int(s2.poro_model) == int(PORO_MODEL.SPHERICAL)
    s2.import_checkpoint(path, None, _Logger())
    assert int(s2.poro_model) == int(PORO_MODEL.DARCY), (
        "restart session at the SPHERICAL default must adopt the archived "
        f"model, got {s2.poro_model}"
    )


def test_poro_model_legacy_archive_warns(workdir):
    """Missing marker must be loud, not silent — the 3D policy (audit S1)."""
    s = _make("fp_poro_legacy", poro=True, form="concentration", darcy=True)
    path = s.export_checkpoint(str(workdir / "poro_legacy"))
    legacy = workdir / "poro_legacy" / "step_legacy.npz"
    with np.load(path) as ck:
        payload = {k: ck[k] for k in ck.files if k != "poro_model"}
    np.savez(legacy, **payload)
    s2 = _make("fp_poro_legacy_dst", poro=True, form="concentration")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s2.import_checkpoint(str(legacy), None, _Logger())
    assert any("poro_model" in str(w.message) for w in caught), (
        "loading a marker-less porous archive produced no warning — the model "
        "may silently differ from the one that wrote it"
    )


def test_markers_survive_a_clean_round_trip(workdir):
    """The happy path must stay silent and unchanged."""
    s = _make("fp_roundtrip", poro=True, form="concentration", darcy=True)
    path = s.export_checkpoint(str(workdir / "rt"))
    s2 = _make("fp_roundtrip_dst", poro=True, form="concentration", darcy=True)
    s2.import_checkpoint(path, None, _Logger())
    assert int(s2.poro_model) == int(s.poro_model)
    for _ in range(2):
        s2.step()
    assert np.all(np.isfinite(s2.rho.to_numpy()))
